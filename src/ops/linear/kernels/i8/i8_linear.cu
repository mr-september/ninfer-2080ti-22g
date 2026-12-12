#include "ops/linear/kernels/i8/i8_linear.h"

#include "ops/linear/kernels/i8/i8_mma.cuh"

#include "core/device.h"
#include "core/layout.h"

#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

struct PlainRows {
    __device__ __forceinline__ int weight_row(int by, int r) const { return by * I8Config::BN + r; }
};

template <class Format, bool Add>
__global__ void __launch_bounds__(I8Config::THREADS, 1)
    i8_linear_kernel(I8Args a, __nv_bfloat16* __restrict__ out, std::int32_t rows) {
    using C = I8Config;
    const int m0 = static_cast<int>(blockIdx.x) * C::BM, by = static_cast<int>(blockIdx.y);
    float acc[C::MI][C::NI][2];
    i8_mainloop(a, Format{}, PlainRows{}, m0, by, acc);

    const int lane = threadIdx.x & 31, gid = lane >> 2, tid4 = lane & 3, warp = threadIdx.x >> 5;
    const int wm0 = (warp / C::WARPS_N) * (C::BM / C::WARPS_M);
    const int wn0 = (warp % C::WARPS_N) * (C::BN / C::WARPS_N);
#pragma unroll
    for (int i = 0; i < C::MI; ++i) {
        const int token = m0 + wm0 + i * 8 + gid;
        if (token >= a.tokens) { continue; }
#pragma unroll
        for (int j = 0; j < C::NI; ++j) {
            const int row = by * C::BN + wn0 + j * 8 + 2 * tid4;
            __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(out + static_cast<std::int64_t>(token) * rows + row);
            const __nv_bfloat162 product = __floats2bfloat162_rn(acc[i][j][0], acc[i][j][1]);
            if constexpr (Add) {
                const __nv_bfloat162 residual = *dst;
                *dst = __floats2bfloat162_rn(__low2float(residual) + __low2float(product),
                                             __high2float(residual) + __high2float(product));
            } else {
                *dst = product;
            }
        }
    }
}

struct GroupedJobs {
    I8GroupedJob job[kI8MaxGroupedJobs];
    std::int32_t tiles[kI8MaxGroupedJobs];
    std::int32_t count;
};

__global__ void __launch_bounds__(I8Config::THREADS, 1)
    i8_grouped_kernel(I8Args base, GroupedJobs jobs) {
    using C = I8Config;
    const int m0 = static_cast<int>(blockIdx.x) * C::BM;
    int tile = static_cast<int>(blockIdx.y), j = 0;
    while (j + 1 < jobs.count && tile >= jobs.tiles[j]) {
        tile -= jobs.tiles[j];
        ++j;
    }
    const I8GroupedJob& job = jobs.job[j];
    I8Args a   = base;
    a.codes    = job.codes;
    a.high     = job.high;
    a.scales   = job.scales;
    float acc[C::MI][C::NI][2];
    i8_mainloop(a, MixedI8Format{job.high != nullptr}, PlainRows{}, m0, tile, acc);

    const int lane = threadIdx.x & 31, gid = lane >> 2, tid4 = lane & 3, warp = threadIdx.x >> 5;
    const int wm0 = (warp / C::WARPS_N) * (C::BM / C::WARPS_M);
    const int wn0 = (warp % C::WARPS_N) * (C::BN / C::WARPS_N);
#pragma unroll
    for (int i = 0; i < C::MI; ++i) {
        const int token = m0 + wm0 + i * 8 + gid;
        if (token >= a.tokens) { continue; }
#pragma unroll
        for (int jn = 0; jn < C::NI; ++jn) {
            const int row = tile * C::BN + wn0 + jn * 8 + 2 * tid4;
            *reinterpret_cast<__nv_bfloat162*>(job.out + static_cast<std::int64_t>(token) * job.ld +
                                               job.out_row_offset + row) =
                __floats2bfloat162_rn(acc[i][jn][0], acc[i][jn][1]);
        }
    }
}

} // namespace

bool i8_grouped_supported(std::span<const I8GroupedJob> jobs, int k, int tokens, LinearPolicy policy) {
    if (policy != LinearPolicy::AllowA8Int || tokens < kI8MinTokens || k % 64 != 0 || jobs.empty() ||
        jobs.size() > kI8MaxGroupedJobs) {
        return false;
    }
    for (const auto& job : jobs) {
        if (job.rows <= 0 || job.rows % I8Config::BN != 0 || job.out_row_offset % 2 != 0 || job.ld % 2 != 0) {
            return false;
        }
    }
    return true;
}

void launch_i8_grouped(const Tensor& x, std::span<const I8GroupedJob> jobs, std::int32_t weight_groups,
                       const I8Activations& act, cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1], k = x.ne[0];
    launch_quantize_activations_g64(static_cast<const __nv_bfloat16*>(x.data), tokens, k, act, stream);
    GroupedJobs packed{};
    packed.count = static_cast<std::int32_t>(jobs.size());
    unsigned tiles = 0;
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        packed.job[i]   = jobs[i];
        packed.tiles[i] = jobs[i].rows / I8Config::BN;
        tiles += static_cast<unsigned>(packed.tiles[i]);
    }
    const I8Args base{nullptr, nullptr, nullptr, act, tokens, k, weight_groups};
    const dim3 grid(static_cast<unsigned>((tokens + I8Config::BM - 1) / I8Config::BM), tiles);
    i8_grouped_kernel<<<grid, I8Config::THREADS, I8Config::kSharedBytes, stream>>>(base, packed);
    CUDA_CHECK(cudaGetLastError());
}

bool i8_linear_shape_supported(QType qtype, int rows, int k) {
    return (qtype == QType::Q4_G64_FP16 || qtype == QType::Q5_G64_FP16) && rows % I8Config::BN == 0 &&
           k % 64 == 0;
}

bool i8_linear_eligible(const Weight& w, int tokens, LinearPolicy policy) {
    return policy == LinearPolicy::AllowA8Int && tokens >= kI8MinTokens && w.plane_slot == nullptr &&
           i8_linear_shape_supported(w.qtype, w.n, w.k);
}

std::size_t i8_linear_workspace_bytes(int tokens, int k) {
    WorkspaceLayoutBuilder layout;
    (void)alloc_i8_activations(layout, tokens, k);
    return layout.peak_bytes(1);
}

void launch_i8_linear(const Tensor& x, const Weight& w, Tensor& out, bool add, const I8Activations& act,
                      cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1], k = x.ne[0];
    launch_quantize_activations_g64(static_cast<const __nv_bfloat16*>(x.data), tokens, k, act, stream);
    const I8Args args{static_cast<const std::uint8_t*>(w.qdata), static_cast<const std::uint8_t*>(w.qhigh),
                      static_cast<const std::uint8_t*>(w.scales), act, tokens, k, w.padded_shape[1] >> 6};
    const dim3 grid(static_cast<unsigned>((tokens + I8Config::BM - 1) / I8Config::BM),
                    static_cast<unsigned>(w.n / I8Config::BN));
    auto* out_data = static_cast<__nv_bfloat16*>(out.data);
    if (w.qtype == QType::Q4_G64_FP16) {
        if (add) {
            i8_linear_kernel<Q4I8Format, true><<<grid, I8Config::THREADS, I8Config::kSharedBytes, stream>>>(args, out_data, w.n);
        } else {
            i8_linear_kernel<Q4I8Format, false><<<grid, I8Config::THREADS, I8Config::kSharedBytes, stream>>>(args, out_data, w.n);
        }
    } else if (w.qtype == QType::Q5_G64_FP16) {
        if (add) {
            i8_linear_kernel<Q5I8Format, true><<<grid, I8Config::THREADS, I8Config::kSharedBytes, stream>>>(args, out_data, w.n);
        } else {
            i8_linear_kernel<Q5I8Format, false><<<grid, I8Config::THREADS, I8Config::kSharedBytes, stream>>>(args, out_data, w.n);
        }
    } else {
        throw std::invalid_argument("i8 linear: unsupported weight format");
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
