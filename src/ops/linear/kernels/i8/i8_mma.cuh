#pragma once

// Q4/Q5-G64 weights against integer-quantized activations on the INT8 tensor cores (sm_75, m8n8k16).
//
// One CTA computes 128 tokens x 128 weight rows (8 warps, each 64 tokens x 32 rows) and walks K one
// weight group (64) at a time. A group's integer dot product is accumulated exactly in int32 over
// four k16 MMAs; at the group boundary it is converted to FP32 and scaled by weight_scale *
// activation_scale, accumulated in increasing group order. A b-bit code is fed as the unsigned value
// u ^ 2^(b-1) (Q4: 0..15, Q5: 0..31) and the bias is removed with 2^(b-1) * sum(activation codes of the
// group), which is exact in int32.
//
// A tile of the next group is loaded into registers before the current group's MMAs and stored to the
// other shared buffer after them (Turing has no cp.async).

#include "ops/linear/kernels/i8/i8_activation.h"

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {

struct I8Config {
    static constexpr int BM = 128; // tokens per CTA
    static constexpr int BN = 128; // weight rows per CTA
    static constexpr int WARPS_M = 2, WARPS_N = 4;
    static constexpr int THREADS = WARPS_M * WARPS_N * 32;
    static constexpr int MI = BM / WARPS_M / 8; // m8 tiles per warp (token rows)
    static constexpr int NI = BN / WARPS_N / 8; // n8 tiles per warp (weight rows)
    static constexpr int STRIDE = 80;           // shared row stride in bytes (64 + 16 pad)
    // Two buffers of (BM + BN) rows, then per buffer the activation scale and sum of each token and the
    // weight scale of each row, each laid out so that a lane's eight values are contiguous (the token of
    // (warp row group g, lane row r, tile i) at (g * 8 + r) * 8 + i; the weight row of (warp column group
    // q, lane column c, tile j, element e) at ((q * 4 + c) * 4 + j) * 2 + e). Dynamic shared memory: with
    // relocatable device code static shared arrays of the helper accumulate across the kernels that
    // share it.
    static constexpr int kTileBytes   = 2 * (BM + BN) * STRIDE;
    static constexpr int kScaleBytes  = 2 * (BM + BM + BN) * 4;
    static constexpr int kSharedBytes = kTileBytes + kScaleBytes;
};

// Weight formats: the base plane holds the low four bits of two lanes per byte (lane 2j in the low
// nibble); Q5 adds one high bit per lane (lane i of a group in bit i of the group's 8 high bytes).
// A format is passed by value to the main loop; MixedI8Format decides Q4 or Q5 at run time (a CTA's weight
// rows all belong to one tensor, so the branch is uniform).
struct Q4I8Format {
    __device__ __forceinline__ static constexpr int bias() { return 8; }
    __device__ __forceinline__ static constexpr bool has_high() { return false; }
    __device__ __forceinline__ unsigned load_high(const std::uint8_t*, std::int64_t, int) const { return 0u; }
    // The 8 lanes of source word i as two words of bytes (lanes 0 2 4 6, then 1 3 5 7).
    __device__ __forceinline__ void expand(unsigned w, unsigned, int, unsigned& even, unsigned& odd) const {
        even = (w & 0x0f0f0f0fu) ^ 0x08080808u;
        odd  = ((w >> 4) & 0x0f0f0f0fu) ^ 0x08080808u;
    }
};

struct Q5I8Format {
    __device__ __forceinline__ static constexpr int bias() { return 16; }
    __device__ __forceinline__ static constexpr bool has_high() { return true; }
    // The 4 high bytes (32 lanes) of this thread's half group.
    __device__ __forceinline__ unsigned load_high(const std::uint8_t* high, std::int64_t group, int part) const {
        return *reinterpret_cast<const unsigned*>(high + group * 8 + part * 4);
    }
    // bit 2k of the byte to bit 4 of byte k (k = 0..3): the product has each wanted bit exactly once, and the
    // carries of the three coinciding cross terms land on other bits.
    __device__ __forceinline__ static unsigned spread(unsigned bits) { return ((bits & 0x55u) * 0x00410410u) & 0x10101010u; }
    __device__ __forceinline__ void expand(unsigned w, unsigned high, int i, unsigned& even, unsigned& odd) const {
        const unsigned hb = (high >> (8 * i)) & 0xffu;
        even = (((w & 0x0f0f0f0fu) | spread(hb)) ^ 0x10101010u);
        odd  = ((((w >> 4) & 0x0f0f0f0fu) | spread(hb >> 1)) ^ 0x10101010u);
    }
};

struct MixedI8Format {
    bool q5;
    __device__ __forceinline__ int bias() const { return q5 ? 16 : 8; }
    __device__ __forceinline__ bool has_high() const { return q5; }
    __device__ __forceinline__ unsigned load_high(const std::uint8_t* high, std::int64_t group, int part) const {
        return q5 ? Q5I8Format{}.load_high(high, group, part) : 0u;
    }
    __device__ __forceinline__ void expand(unsigned w, unsigned high, int i, unsigned& even, unsigned& odd) const {
        if (q5) { Q5I8Format{}.expand(w, high, i, even, odd); } else { Q4I8Format{}.expand(w, high, i, even, odd); }
    }
};

struct I8Args {
    const std::uint8_t* codes;   // weight base plane
    const std::uint8_t* high;    // weight high-bit plane (Q5) or null
    const std::uint8_t* scales;  // weight FP16 scales
    I8Activations act;
    std::int32_t tokens;
    std::int32_t k;              // logical K, multiple of 64
    std::int32_t weight_groups;  // groups per weight row (padded_k / 64)
};

// Shared-memory slot of token `t` (0..BM-1) and of weight row `r` (0..BN-1) in the scale arrays.
__device__ __forceinline__ int scale_slot_token(int t) {
    const int group = t / (I8Config::BM / I8Config::WARPS_M);
    const int local = t % (I8Config::BM / I8Config::WARPS_M);
    return (group * 8 + (local & 7)) * 8 + (local >> 3);
}

__device__ __forceinline__ int scale_slot_row(int r) {
    constexpr int per = I8Config::BN / I8Config::WARPS_N;
    const int group   = r / per;
    const int local   = r % per;
    const int j = local >> 3, c = (local & 7) >> 1, e = local & 1;
    return ((group * 4 + c) * 4 + j) * 2 + e;
}

// Mainloop: returns acc[i][j][e] = sum over groups of scale_w * scale_a * (int dot product) for token
// m0 + wm0 + 8 i + gid and weight row (tile row index) wn0 + 8 j + 2 tid4 + e.
template <class Format, class Rows>
__device__ __forceinline__ void i8_mainloop(const I8Args& a, const Format& fmt, const Rows& rows, int m0, int by,
                                               float (&acc)[I8Config::MI][I8Config::NI][2]) {
    using C = I8Config;
    constexpr int NT = C::THREADS, MI = C::MI, NI = C::NI, STRIDE = C::STRIDE;
    extern __shared__ __align__(16) unsigned char i8_shared[];
    auto& As = *reinterpret_cast<std::int8_t(*)[2][C::BM * STRIDE]>(i8_shared);
    auto& Ws = *reinterpret_cast<std::int8_t(*)[2][C::BN * STRIDE]>(i8_shared + 2 * C::BM * STRIDE);
    auto& sA = *reinterpret_cast<float(*)[2][C::BM]>(i8_shared + C::kTileBytes);
    auto& sW = *reinterpret_cast<float(*)[2][C::BN]>(i8_shared + C::kTileBytes + 2 * C::BM * 4);
    auto& sS = *reinterpret_cast<int(*)[2][C::BM]>(i8_shared + C::kTileBytes + 2 * C::BM * 4 + 2 * C::BN * 4);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    const int wm0 = (warp / C::WARPS_N) * (C::BM / C::WARPS_M);
    const int wn0 = (warp % C::WARPS_N) * (C::BN / C::WARPS_N);
    const int groups = a.k >> 6;

#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NI; ++j) { acc[i][j][0] = 0.0f; acc[i][j][1] = 0.0f; }

    // This thread's global sources: 2 activation chunks (16 B), 1 weight chunk (16 B, half a group's codes).
    int a_row[2], a_part[2];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int chunk = tid + c * NT;
        a_row[c]  = chunk >> 2;
        a_part[c] = chunk & 3;
    }
    const int w_row  = tid >> 1, w_part = tid & 1; // threads 0..255 only (BN * 2 chunks)
    const std::int64_t w_base =
        static_cast<std::int64_t>(rows.weight_row(by, w_row)) * a.weight_groups;
    const std::int64_t s_base_w = (tid >= C::BM && tid < C::BM + C::BN)
                                      ? static_cast<std::int64_t>(rows.weight_row(by, tid - C::BM)) * a.weight_groups
                                      : 0;

    uint4 ra[2], rw = make_uint4(0, 0, 0, 0);
    unsigned rh = 0;
    float rsa = 0.0f;
    int rss   = 0;
    float rsw = 0.0f;
    auto load_global = [&](int g) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int token = m0 + a_row[c];
            ra[c] = token < a.tokens
                        ? *reinterpret_cast<const uint4*>(a.act.codes + static_cast<std::int64_t>(token) * a.k +
                                                          g * 64 + a_part[c] * 16)
                        : make_uint4(0, 0, 0, 0);
        }
        rw = *reinterpret_cast<const uint4*>(a.codes + (w_base + g) * 32 + w_part * 16);
        if (fmt.has_high()) { rh = fmt.load_high(a.high, w_base + g, w_part); }
        if (tid < C::BM) {
            const int token = m0 + tid;
            rsa = token < a.tokens ? a.act.scales[static_cast<std::int64_t>(token) * groups + g] : 0.0f;
            rss = token < a.tokens ? a.act.sums[static_cast<std::int64_t>(token) * groups + g] : 0;
        } else if (tid < C::BM + C::BN) {
            rsw = __half2float(*reinterpret_cast<const __half*>(a.scales + (s_base_w + g) * 2));
        }
    };
    auto store_shared = [&](int buf) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            *reinterpret_cast<uint4*>(&As[buf][a_row[c] * STRIDE + a_part[c] * 16]) = ra[c];
        }
        const unsigned w[4] = {rw.x, rw.y, rw.z, rw.w};
        unsigned o[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) { fmt.expand(w[i], rh, i, o[2 * i], o[2 * i + 1]); }
        uint4* d = reinterpret_cast<uint4*>(&Ws[buf][w_row * STRIDE + w_part * 32]);
        d[0]     = make_uint4(o[0], o[1], o[2], o[3]);
        d[1]     = make_uint4(o[4], o[5], o[6], o[7]);
        if (tid < C::BM) {
            const int slot = scale_slot_token(tid);
            sA[buf][slot]  = rsa;
            sS[buf][slot]  = rss;
        } else if (tid < C::BM + C::BN) {
            sW[buf][scale_slot_row(tid - C::BM)] = rsw;
        }
    };

    load_global(0);
    store_shared(0);
    __syncthreads();
    for (int g = 0; g < groups; ++g) {
        const int buf = g & 1;
        if (g + 1 < groups) { load_global(g + 1); }
        int ic[MI][NI][2];
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < NI; ++j) { ic[i][j][0] = 0; ic[i][j][1] = 0; }
#pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) {
            unsigned fa[MI], fb[NI];
            // ldmatrix: matrix q of a x4 load is the 8 rows (16 bytes each) addressed by lanes 8q..8q+7.
#pragma unroll
            for (int i = 0; i < MI; i += 4) {
                common::ldmatrix_x4(fa[i], fa[i + 1], fa[i + 2], fa[i + 3],
                                    common::smem_addr(&As[buf][(wm0 + (i + (lane >> 3)) * 8 + (lane & 7)) * STRIDE + k16 * 16]));
            }
#pragma unroll
            for (int j = 0; j < NI; j += 4) {
                common::ldmatrix_x4(fb[j], fb[j + 1], fb[j + 2], fb[j + 3],
                                    common::smem_addr(&Ws[buf][(wn0 + (j + (lane >> 3)) * 8 + (lane & 7)) * STRIDE + k16 * 16]));
            }
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < NI; ++j) { common::mma_s8_m8n8k16(ic[i][j][0], ic[i][j][1], fa[i], fb[j]); }
        }
        float fsa[MI];
        int off[MI];
        float fsw[NI][2];
        {
            const int a_base = ((wm0 / (C::BM / C::WARPS_M)) * 8 + gid) * 8;
            const float4 a0 = *reinterpret_cast<const float4*>(&sA[buf][a_base]);
            const float4 a1 = *reinterpret_cast<const float4*>(&sA[buf][a_base + 4]);
            const int4 s0   = *reinterpret_cast<const int4*>(&sS[buf][a_base]);
            const int4 s1   = *reinterpret_cast<const int4*>(&sS[buf][a_base + 4]);
            const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const int sv[8]   = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                fsa[i] = av[i];
                off[i] = 0x4B400000 - fmt.bias() * sv[i];
            }
            const int w_base = ((wn0 / (C::BN / C::WARPS_N)) * 4 + tid4) * 8;
            const float4 w0  = *reinterpret_cast<const float4*>(&sW[buf][w_base]);
            const float4 w1  = *reinterpret_cast<const float4*>(&sW[buf][w_base + 4]);
            fsw[0][0] = w0.x; fsw[0][1] = w0.y; fsw[1][0] = w0.z; fsw[1][1] = w0.w;
            fsw[2][0] = w1.x; fsw[2][1] = w1.y; fsw[3][0] = w1.z; fsw[3][1] = w1.w;
        }
        // (int) -> float through the 2^23 + 2^22 magic number: exact for |x| < 2^22, and unlike I2F it is
        // not quarter-rate on sm_75.
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < NI; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float scale = __fmul_rn(fsw[j][e], fsa[i]);
                    acc[i][j][e] = __fmaf_rn(scale, __int_as_float(ic[i][j][e] + off[i]) - 12582912.0f, acc[i][j][e]);
                }
        if (g + 1 < groups) { store_shared(buf ^ 1); }
        __syncthreads();
    }
}

} // namespace ninfer::ops::detail
