// Inkling-2 decode executor: the 48-visit loop, one token at a time.
//
// Mirrors the reference executor's visit() call-for-call (port/m3/visit-flow.md is the
// authoritative transcription); GGUF-side storage plumbing is replaced by engine linear and
// per-session planes. Prompt chunks come later; this path is T=1 decode.
#include "models/inkling2/execution/executor.h"

#include "models/inkling2/kernels.h"  // vendored (vendor/ is first on this target's include path)

#include "core/arena.h"
#include "core/buffer.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight_view.h"
#include "models/common/bindings.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/weight_input.h"
#include "ops/linear/gguf/gguf_linear.h"  // graft: vendored donor GGUF reader backend (M5)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ninfer::models::inkling2::execution {

namespace kern = kernels;
namespace kv128 = ops::kv128;

namespace {

constexpr int kHistory = 4;  // conv-history slots per site (reference Executor::kHistory)
constexpr int kHead    = 128;
constexpr int kTaps    = 4;

[[nodiscard]] kv128::KvPlaneView f16_plane(const __half* base, std::int64_t head_stride) {
    kv128::KvPlaneView p;
    p.codes     = const_cast<std::uint8_t*>(reinterpret_cast<const std::uint8_t*>(base));  // read-only window
    p.code_row  = kHead * 2;  // one 128-element F16 slot
    p.code_head = head_stride * 2;
    p.coding    = kv128::KvCoding::F16;
    return p;
}

// One prepared matrix: engine linear admission (the binder's recorded policy) for the port's
// row-split formats, or — for GGUF block-format parents (M5) — a donor-shaped Weight read
// through the vendored ggml reader backend. Fill recipe mirrors the donor's
// calibration/device_calibration.cu (block geometry from gguf_block_shape).
struct Mat {
    ops::SingleProjectionWeight w;
    Weight block{};             // valid iff is_block
    bool   is_block = false;

    Mat() = default;
    explicit Mat(const ops::WeightInput& input) {
        const auto& wv = input.weight;
        if (wv.parts.size() == 1 &&
            wv.parts[0].parent->geometry.layout == QuantLayout::GgufBlocks) {
            const auto& g   = wv.parts[0].parent->geometry;
            const auto  blk = gguf_block_shape(g.format);
            is_block              = true;
            block.device          = wv.parts[0].parent->device;
            block.qtype           = g.format;
            block.shape[0]        = static_cast<std::int32_t>(wv.shape[0]);
            block.shape[1]        = static_cast<std::int32_t>(wv.shape[1]);
            block.padded_shape[0] = block.shape[0];
            block.padded_shape[1] = block.shape[1];
            block.ndim            = 2;
            // Part ranges are logical element spans; block bytes scale linearly with whole
            // blocks, so the device byte offset is (elements / block.elements) * block.bytes.
            // Row-aligned expert slices (1152 rows = 72 q4_k blocks) are exact.
            if (wv.parts[0].begin % blk.elements || wv.parts[0].end % blk.elements) {
                throw std::invalid_argument("GgufBlocks part is not block-aligned");
            }
            block.qdata = wv.parts[0].parent->data +
                          (wv.parts[0].begin / blk.elements) * std::uint64_t(blk.bytes);
            block.n               = block.shape[0];
            block.k               = block.shape[1];
            block.group           = static_cast<std::int32_t>(blk.elements);
            block.layout          = QuantLayout::GgufBlocks;
            block.scale_dtype     = DType::FP16;
            return;
        }
        w = ops::prepare_linear_weight(input);
    }
};

struct LPlan {
    bool full = false, loops = false;
    const float *input_norm = nullptr, *residual_query = nullptr, *loop_queries = nullptr,
                *ffn_residual_query = nullptr, *ffn_norm = nullptr, *query_norm = nullptr,
                *key_norm = nullptr, *value_norm = nullptr, *query_clip = nullptr,
                *relative_clip = nullptr, *distances = nullptr, *key_conv = nullptr,
                *value_conv = nullptr, *output_conv = nullptr, *ffn_conv = nullptr,
                *router = nullptr, *router_bias = nullptr, *sink = nullptr;
    const float *key_taps = nullptr, *value_taps = nullptr;
    const float* query_mix = nullptr;           // 3 distinct rows for full layers (pre-tiled in artifact)
    Mat query, gate, relative, key, value, output;
    std::array<const float*, 3> ctrl_down{}, ctrl_gain{}, ctrl_forget{};  // [q|k|v]
    const float *ffn_down = nullptr, *ffn_gain = nullptr, *ffn_forget = nullptr;
    // Routed experts as the fused decode path reads them: device tables [experts] of each
    // expert's block-run base, gate|up as one 2*width-row run and down.
    const void* const* gate_up_tab = nullptr;
    const void* const* down_tab    = nullptr;
    ops::gguf::GgmlType gate_up_type{}, down_type{};
    std::int64_t gate_up_row_bytes = 0, down_row_bytes = 0;
    bool gate_up_aligned16 = true, down_aligned16 = true;
    // Per-expert FP32 scales of NVFP4 banks (value = block decode * scale[e]); null for banks
    // stored with their scale in the blocks (build_experts checks this against the bank type).
    const float *gate_up_scale = nullptr, *down_scale = nullptr;
    int query_rows = 0;
};

struct VPlan {
    std::uint32_t layer = 0, pass = 0;
    bool save_prelude = false, restart = false, control = false, start = false;
};

} // namespace

// ---- Session -------------------------------------------------------------------------------

struct Session::Storage {
    DeviceBuffer kv_planes;         // all visits' K|V planes (F16)
    DeviceBuffer history;           // per visit: sites 0..3 rings
    std::vector<__half*> kp, vp;    // per visit
    std::vector<std::int64_t> head_stride{};
    std::vector<int> ring{};        // 0 full, window sliding
    std::vector<float*> site{};     // per visit base
    // MXFP8 run (donor kv_post/attention planes): a full visit's K/V live here instead of the
    // F16 planes; sliding visits stay F16 (donor kv_format.h).
    DeviceBuffer kv_quant;
    std::vector<kv128::KvPlaneView> kq, vq;  // coding Mxfp8 on a full visit of an mxfp8 run
};

std::vector<std::uint32_t> visit_layers(const Config& cfg) {
    // Donor flow (validated by the qualified reference, which reproduces the
    // engine's anchor tokens): the looped region [loop.start, loop.end) fires
    // `loop.count` times IN PLACE when the stream reaches it; the tail layers
    // after loop.end run once, after the last pass.  A pass-first schedule
    // (all layers, then the region again) runs the tail mid-stream and takes
    // logits at the wrong place — the M4 PPL defect's structural component.
    std::vector<std::uint32_t> out;
    for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        if (!cfg.loop.loops(l)) {
            out.push_back(l);
        } else if (l == cfg.loop.start) {
            for (std::uint32_t pass = 0; pass < cfg.loop.count; ++pass) {
                for (std::uint32_t k = cfg.loop.start; k < cfg.loop.end; ++k) {
                    out.push_back(k);
                }
            }
        }
    }
    return out;
}

Session::Session(const Config& cfg, Device device, std::size_t visit_count,
                 std::uint32_t max_context, bool mxfp8_kv)
    : id_([] { static std::uint64_t next = 0; return ++next; }()),
      store(std::make_unique<Storage>()) {
    const auto layers = visit_layers(cfg);
    const int kvd = int(cfg.key_width()), window = int(cfg.sliding_window), hidden = int(cfg.hidden_size);
    std::size_t kv_elems = 0, hist_floats = 0;
    store->kp.resize(visit_count);
    store->vp.resize(visit_count);
    store->head_stride.resize(visit_count);
    store->ring.resize(visit_count);
    store->site.resize(visit_count);
    for (std::size_t v = 0; v < visit_count; ++v) {
        const bool full  = cfg.is_full_attention(layers[v]);
        const int  slots = full ? int(max_context) : window;
        kv_elems    += 2 * std::size_t(cfg.num_key_value_heads) * slots * kHead;
        hist_floats += 2 * std::size_t(kHistory) * kvd + 2 * std::size_t(kHistory) * hidden;
    }
    store->kv_planes = DeviceBuffer(device, kv_elems * sizeof(__half));
    store->history   = DeviceBuffer(device, hist_floats * sizeof(float));
    cudaMemset(store->kv_planes.data(), 0, store->kv_planes.size());
    cudaMemset(store->history.data(),   0, store->history.size());
    auto* kv = static_cast<__half*>(store->kv_planes.data());
    auto* hi = static_cast<float*>(store->history.data());
    for (std::size_t v = 0; v < visit_count; ++v) {
        const bool full  = cfg.is_full_attention(layers[v]);
        const int  slots = full ? int(max_context) : window;
        store->ring[v] = full ? 0 : window;
        store->head_stride[v] = std::int64_t(slots) * kHead;
        store->kp[v] = kv;
        store->vp[v] = kv + std::size_t(cfg.num_key_value_heads) * slots * kHead;
        kv += 2 * std::size_t(cfg.num_key_value_heads) * slots * kHead;
        store->site[v] = hi;
        hi += 2 * std::size_t(kHistory) * kvd + 2 * std::size_t(kHistory) * hidden;
    }
    if (!mxfp8_kv) { return; }
    constexpr auto kCoding = kv128::KvCoding::Mxfp8;
    const std::size_t code_row = kv128::kv_code_bytes(kCoding), scale_row = kv128::kv_scale_bytes(kCoding);
    const std::size_t heads = cfg.num_key_value_heads;
    std::size_t bytes = 0;
    for (std::size_t v = 0; v < visit_count; ++v) {
        if (cfg.is_full_attention(layers[v])) { bytes += 2 * heads * std::size_t(max_context) * (code_row + scale_row); }
    }
    store->kv_quant = DeviceBuffer(device, bytes);
    cudaMemset(store->kv_quant.data(), 0, store->kv_quant.size());
    store->kq.resize(visit_count);
    store->vq.resize(visit_count);
    auto* q = static_cast<std::uint8_t*>(store->kv_quant.data());
    for (std::size_t v = 0; v < visit_count; ++v) {
        if (!cfg.is_full_attention(layers[v])) { continue; }
        for (auto* out : {&store->kq[v], &store->vq[v]}) {
            kv128::KvPlaneView plane;
            plane.codes      = q;
            plane.code_row   = std::int64_t(code_row);
            plane.code_head  = std::int64_t(max_context) * std::int64_t(code_row);
            plane.code_seq   = plane.code_head * std::int64_t(heads);
            q += std::size_t(plane.code_seq);
            plane.scales     = q;
            plane.scale_row  = std::int64_t(scale_row);
            plane.scale_head = std::int64_t(max_context) * std::int64_t(scale_row);
            plane.scale_seq  = plane.scale_head * std::int64_t(heads);
            q += std::size_t(plane.scale_seq);
            plane.coding     = kCoding;
            *out             = plane;
        }
    }
}

Session::~Session() = default;

// ---- Executor ------------------------------------------------------------------------------

struct Executor::Impl {
    const Config&                config;
    std::span<const BoundWeight> bound;
    cudaStream_t                 stream;
    Device                       dev;
    CudaExecutionView            view;
    int hidden, q_heads, head_dim, kv_heads, kvd, rel, window, vocab, unpadded, experts, top_k, width;
    float eps, softcap, scale;
    std::uint32_t max_ctx;
    bool mxfp8_kv;
    std::vector<LPlan> layers;
    std::vector<VPlan> visits;
    Mat head_mat;
    Weight embed_table;
    const float *f_embed_norm = nullptr, *f_final_query = nullptr, *f_final_norm = nullptr;

    DeviceBuffer states;                    // kMaxStates × [hidden] f32
    DeviceBuffer messages, in_f32, ffn_f32;
    DeviceBuffer in_bf16, ffn_bf16;
    DeviceBuffer stage;                     // u32 token | i32 position
    DeviceBuffer identity;                  // i32[8] 0..7 (bf16_rows_f32 row ids)
    DeviceBuffer logits_f32, logits_bf16;
    DeviceBuffer arena_backing;
    MemoryArena  arena;

    // Per-visit scratch reused across visits (T=1).
    DeviceBuffer qgr, kv_rows, taps_rows;
    DeviceBuffer q_flat, r_flat, sinks;
    DeviceBuffer attn_bf16;
    DeviceBuffer raw_attn, raw_ffn;               // controller layers' raw mix planes
    DeviceBuffer ctrl_state, ctrl_fg, ctrl_concat;
    DeviceBuffer attn_f32, gu_f32, mid_bf16;
    DeviceBuffer mix_split;                 // kern::mix_split_floats scratch: one-warp-block depth mixes
    DeviceBuffer route_scratch;             // ids[i32 top_k] | weights[f32] | logits[f32 experts] | pair scales
    // Fused decode MoE (donor sizing, T=1: pairs = top_k): the call's pairs grouped by expert
    // (moe_routing_bytes), the q8_1 forms of the MoE input and of the middles, and the 2^-32
    // fixed-point sum the down products accumulate into.
    DeviceBuffer moe_routing, moe_act_in, moe_act_mid, moe_fixed;
    ops::gguf::MoeRouting moe_routes;

    // CUDA-graph decode path: capture one full 48-visit step of a session, replay it for that
    // session's later steps. Routing and expert selection are device-side, so the step contains
    // no host sync. The graph bakes the session's planes, so another session re-captures.
    DecodeGraphDefinition graph_def;
    DecodeGraphExecutable graph_exec;
    bool graphs_enabled = false, graph_ready = false;
    std::uint64_t graph_session = 0;
    int  step_calls     = 0;
    std::vector<DeviceBuffer> expert_tables;  // owned; LPlan::gate_up_tab / down_tab view them

    // M5: GGUF block Mats read through the vendored donor backend. gguf_shapes holds the distinct
    // (qtype, k) of every block product (the workspace formula is per-K); gguf_ws is the plan-owned
    // scratch the donor reader quantizes activations into. Fixed address => CUDA-graph capture-safe.
    std::vector<ops::detail::GgufShape> gguf_shapes;
    std::unique_ptr<WorkspaceArena>     gguf_ws;

    bool inputs_ready = false;              // reference Session::inputs_ready

    struct StateBook {
        std::vector<int> blocks, prelude_blocks, bank;
        int cur = -1, prelude_cur = -1, bank_last = -1;
        [[nodiscard]] bool used(int i) const {
            const auto in = [i](const std::vector<int>& l) {
                return std::find(l.begin(), l.end(), i) != l.end();
            };
            return i == cur || i == prelude_cur || i == bank_last || in(blocks) ||
                   in(prelude_blocks) || in(bank);
        }
        [[nodiscard]] int acquire() const {
            for (int i = 0; i < kern::kMaxStates; ++i) { if (!used(i)) { return i; } }
            throw std::logic_error("inkling2: residual state pool exhausted");
        }
    } st;

    Impl(const Config& cfg, std::span<const BoundWeight> weights, DeviceContext& device,
         cudaStream_t s, std::uint32_t max_context, bool mxfp8)
        : config(cfg), bound(weights), stream(s), dev(device.device()),
          view(device.execution_view()),
          hidden(int(cfg.hidden_size)), q_heads(int(cfg.num_attention_heads)),
          head_dim(int(cfg.head_dim)), kv_heads(int(cfg.num_key_value_heads)),
          rel(int(cfg.attention.relative_taps)), window(int(cfg.sliding_window)),
          vocab(int(cfg.vocab_size)), unpadded(int(cfg.unpadded_vocab_size)), experts(int(cfg.moe.num_experts)),
          top_k(int(cfg.moe.num_experts_per_tok)), width(int(cfg.moe.intermediate_size)),
          eps(cfg.rms_norm_eps), softcap(cfg.final_logit_softcapping),
          scale(1.0f / std::sqrt(float(cfg.head_dim))), max_ctx(max_context), mxfp8_kv(mxfp8),
          arena_backing(dev, 32u << 20),
          arena(MemorySpan{arena_backing.data(), arena_backing.size(), dev}) {
        kvd = kv_heads * head_dim;

        const auto vlayers = visit_layers(cfg);
        visits.resize(vlayers.size());
        for (std::size_t v = 0; v < vlayers.size(); ++v) {
            VPlan& vp = visits[v];
            vp.layer  = vlayers[v];
            // Instance index in the in-place loop schedule (0 for tail layers).
            vp.pass = static_cast<std::uint32_t>(
                std::count(vlayers.begin(), vlayers.begin() + v, vlayers[v]));
            const bool looped = cfg.loop.loops(vp.layer);
            vp.save_prelude = looped && vp.layer == cfg.loop.start && vp.pass == 0;
            vp.restart      = looped && vp.layer == cfg.loop.start && vp.pass > 0;
            vp.control      = looped && vp.pass > 0;
            vp.start        = vp.layer % cfg.attn_res_block_size == 0;
        }

        // Persistent scratch.
        states      = DeviceBuffer(dev, std::size_t(kern::kMaxStates) * hidden * 4);
        messages    = DeviceBuffer(dev, std::size_t(4) * hidden * 4);
        raw_attn    = DeviceBuffer(dev, std::size_t(3) * hidden * 4);
        raw_ffn     = DeviceBuffer(dev, std::size_t(hidden) * 4);
        in_f32      = DeviceBuffer(dev, std::size_t(3) * hidden * 4);
        ffn_f32     = DeviceBuffer(dev, std::size_t(hidden) * 4);
        in_bf16     = DeviceBuffer(dev, std::size_t(3) * hidden * 2);
        ffn_bf16    = DeviceBuffer(dev, std::size_t(hidden) * 2);
        stage       = DeviceBuffer(dev, 64);
        logits_f32  = DeviceBuffer(dev, std::size_t(vocab) * 4);
        logits_bf16 = DeviceBuffer(dev, std::size_t(vocab) * 2);

        const int qrows = 2 * q_heads * head_dim + q_heads * rel;
        qgr        = DeviceBuffer(dev, std::size_t(qrows) * 4);
        kv_rows    = DeviceBuffer(dev, std::size_t(2) * kvd * 4);
        taps_rows  = DeviceBuffer(dev, std::size_t(2) * kv_heads * kTaps * 4);
        q_flat     = DeviceBuffer(dev, std::size_t(q_heads) * head_dim * 4);
        r_flat     = DeviceBuffer(dev, std::size_t(q_heads) * rel * 4);
        sinks      = DeviceBuffer(dev, std::size_t(q_heads) * 4 + 256);
        attn_bf16  = DeviceBuffer(dev, std::size_t(q_heads) * head_dim * 2);
        ctrl_state = DeviceBuffer(dev, std::size_t(3) * cfg.loop.controller_rank * 4 + 256);
        ctrl_fg    = DeviceBuffer(dev, std::size_t(6) * hidden * 4);
        ctrl_concat= DeviceBuffer(dev, std::size_t(3) * 2 * hidden * 4);
        attn_f32   = DeviceBuffer(dev, std::size_t(hidden) * 4);
        gu_f32     = DeviceBuffer(dev, std::size_t(top_k) * 2 * width * 4);
        mid_bf16   = DeviceBuffer(dev, std::size_t(top_k) * width * 2);
        mix_split  = DeviceBuffer(dev, kern::mix_split_floats(1, hidden) * 4);
        route_scratch = DeviceBuffer(dev, (std::size_t(top_k) * 3 + experts) * 4 + 256);
        if (experts > kern::kSortedRouteExperts) {
            throw std::invalid_argument("inkling2: expert count exceeds the sorted-route limit");
        }
        moe_routing = DeviceBuffer(dev, ops::gguf::moe_routing_bytes(experts, top_k));
        moe_act_in  = DeviceBuffer(dev, ops::gguf::vector_activation_bytes(hidden, 1));
        moe_act_mid = DeviceBuffer(dev, ops::gguf::vector_activation_bytes(width, top_k));
        moe_fixed   = DeviceBuffer(dev, std::size_t(hidden) * 8);
        moe_routes  = ops::gguf::moe_sorted_routes(moe_routing.data(), top_k, experts);
        // Garbage in any buffer a kernel may read (partial fills, slot rings)
        // leaks nondeterministically into logits; zero the persistent scratch.
        for (DeviceBuffer* b : {&states, &messages, &raw_attn, &raw_ffn, &in_f32,
                                &ffn_f32, &in_bf16, &ffn_bf16, &stage, &logits_f32,
                                &logits_bf16, &qgr, &kv_rows, &taps_rows, &q_flat,
                                &r_flat, &sinks, &attn_bf16, &ctrl_state, &ctrl_fg,
                                &ctrl_concat, &attn_f32, &gu_f32, &mid_bf16,
                                &route_scratch, &moe_routing, &moe_act_in, &moe_act_mid,
                                &moe_fixed, &mix_split})
            cudaMemset(b->data(), 0, b->size());

        std::vector<std::int32_t> id(8);
        for (int i = 0; i < 8; ++i) { id[i] = i; }
        identity = DeviceBuffer(dev, id.size() * 4);
        cudaMemcpy(identity.data(), id.data(), id.size() * 4, cudaMemcpyHostToDevice);

        graphs_enabled = std::getenv("INK2_NO_GRAPHS") == nullptr &&
                         std::getenv("INK2_EXEC_DEBUG") == nullptr;
        if (s != view.stream()) { graphs_enabled = false; }  // capture requires one stream
        expert_tables.reserve(2 * std::size_t(config.num_hidden_layers));

        build_plans();
        embed_table  = native_weight(find("text/token_embedding").view);
        head_mat     = mat("text/output_head");  // via mat(): its geometry must join gguf_shapes
        f_embed_norm = f32("text/embedding_norm");
        f_final_query = f32("text/final_residual_query");
        f_final_norm  = f32("text/final_norm");
        // M5: size the donor reader's scratch LAST — over every block product registered by
        // build_plans() AND by the globals above (embed_table/head_mat join gguf_shapes here).
        // Every gguf_linear call is a single product carving the arena from its base, so the
        // arena must cover the WORST single product at any width this path reaches. This
        // executor is T=1 decode (prompt chunks come later); the 1..8 band covers decode plus
        // the graph-verify path. When the prompt-chunk path lands, raise the cap accordingly.
        if (!gguf_shapes.empty()) {
            const std::int32_t width_cap = 8;
            std::size_t bytes = 0;
            for (const auto& s : gguf_shapes) {
                const ops::detail::GgufShape single[] = {s};
                bytes = std::max(bytes, ops::detail::gguf_project_workspace_bytes(
                    std::span<const ops::detail::GgufShape>{single, 1}, 1, width_cap));
            }
            gguf_ws = std::make_unique<WorkspaceArena>(bytes);
            if (std::getenv("INK2_EXEC_DEBUG") != nullptr) {
                printf("ws bytes=%zu shapes=%zu\n", bytes, gguf_shapes.size());
                for (const auto& s : gguf_shapes) {
                    printf("shape qt=%d rows=%d k=%d\n", int(s.qtype), s.rows, s.k);
                }
                fflush(stdout);
            }
        }
        st.cur = 0;  // the embedding lands in buffer 0 (reference embed)
    }

    [[nodiscard]] const BoundWeight& find(std::string_view name) const {
        for (const auto& bw : bound) { if (bw.name == name) { return bw; } }
        throw std::invalid_argument(std::string("inkling2: missing weight ") + std::string(name));
    }

    // The binder records one mathematical use per binding; adopt its policy verbatim.
    [[nodiscard]] static ops::WeightInput winput(const BoundWeight& bw) {
        const auto& use = bw.uses.at(0);
        return {bw.view, use.policy, use.activation_input_divisor};
    }

    // Optional direct FP32 tensor: per-stream QKV input norms exist only on full-attention
    // layers (measured: artifact ships them for layers 5/11/17/23 only); sliding layers
    // fall back to input_norm at use sites.
    [[nodiscard]] const float* f32_opt(std::string_view name) const {
        for (const auto& bw : bound) { if (bw.name == name) { return f32(name); } }
        return nullptr;
    }

    // Direct FP32 tensor payload (norms, biases, small f32 tensors).
    [[nodiscard]] const float* f32(std::string_view name) const {
        const Tensor t = parameter_tensor(find(name));
        if (t.dtype != DType::FP32) {
            throw std::invalid_argument(std::string("inkling2: not fp32: ") + std::string(name));
        }
        return static_cast<const float*>(t.data);
    }

    Mat mat(std::string_view name) {
        Mat m{winput(find(name))};
        if (m.is_block) {
            for (auto& s : gguf_shapes) {
                if (s.qtype == m.block.qtype && s.k == m.block.k) {
                    s.rows = std::max(s.rows, m.block.n);
                    return m;
                }
            }
            gguf_shapes.push_back(ops::detail::GgufShape{m.block.qtype, m.block.n, m.block.k});
        }
        return m;
    }

    // The layer's routed experts for the fused decode path: every expert's gate rows are followed
    // by its up rows in one block run, so a single table entry per expert addresses both.
    void build_experts(LPlan& p, const std::string& mp) {
        const std::string ep = mp + "experts/";
        const std::size_t n = config.moe.num_experts;
        std::vector<const void*> gate_up(n), down(n);
        const auto row_bytes = [](const Weight& w) {
            const auto blk = gguf_block_shape(w.qtype);
            return std::int64_t(w.k / blk.elements) * blk.bytes;
        };
        for (std::size_t x = 0; x < n; ++x) {
            const std::string base = ep + std::to_string(x);
            const Mat g{winput(find(base + "/gate"))}, u{winput(find(base + "/up"))},
                      d{winput(find(base + "/down"))};
            if (!g.is_block || !u.is_block || !d.is_block) {
                throw std::invalid_argument("inkling2: routed experts must be GGUF block weights");
            }
            if (x == 0) {
                p.gate_up_type      = ops::detail::gguf_type(g.block.qtype);
                p.down_type         = ops::detail::gguf_type(d.block.qtype);
                p.gate_up_row_bytes = row_bytes(g.block);
                p.down_row_bytes    = row_bytes(d.block);
            }
            if (u.block.qtype != g.block.qtype ||
                ops::detail::gguf_type(g.block.qtype) != p.gate_up_type ||
                ops::detail::gguf_type(d.block.qtype) != p.down_type ||
                row_bytes(g.block) != p.gate_up_row_bytes || row_bytes(d.block) != p.down_row_bytes ||
                u.block.qdata != static_cast<const char*>(g.block.qdata) +
                                     std::int64_t(width) * p.gate_up_row_bytes) {
                throw std::invalid_argument(
                    "inkling2: " + base + ": gate/up must be adjacent and block types uniform");
            }
            gate_up[x] = g.block.qdata;
            down[x]    = d.block.qdata;
            p.gate_up_aligned16 = p.gate_up_aligned16 &&
                                  reinterpret_cast<std::uintptr_t>(g.block.qdata) % 16 == 0 &&
                                  reinterpret_cast<std::uintptr_t>(u.block.qdata) % 16 == 0;
            p.down_aligned16    = p.down_aligned16 &&
                                  reinterpret_cast<std::uintptr_t>(d.block.qdata) % 16 == 0;
        }
        for (const auto* host : {&gate_up, &down}) {
            expert_tables.emplace_back(dev, n * sizeof(void*));
            cudaMemcpy(expert_tables.back().data(), host->data(), n * sizeof(void*),
                       cudaMemcpyHostToDevice);
        }
        p.gate_up_tab = static_cast<const void* const*>(expert_tables[expert_tables.size() - 2].data());
        p.down_tab    = static_cast<const void* const*>(expert_tables.back().data());

        // NVFP4 banks decode to block values in units of amax/2688, which the artifact stores per
        // expert beside the blocks; no other bank type has such a scale. Per layer, both
        // directions of that rule are enforced here rather than defaulting a missing scale to 1.
        const bool nvfp4 = p.gate_up_type == ops::gguf::GgmlType::NVFP4;
        if (nvfp4 != (p.down_type == ops::gguf::GgmlType::NVFP4)) {
            throw std::invalid_argument("inkling2: " + mp + ": gate_up and down must both be NVFP4 or neither");
        }
        p.gate_up_scale = f32_opt(mp + "gate_up_scale");
        p.down_scale    = f32_opt(mp + "down_scale");
        if (nvfp4 != (p.gate_up_scale != nullptr) || nvfp4 != (p.down_scale != nullptr)) {
            throw std::invalid_argument("inkling2: " + mp + ": per-expert scales must be present exactly for NVFP4 banks");
        }
    }

    void build_plans() {
        layers.resize(config.num_hidden_layers);
        for (std::uint32_t l = 0; l < config.num_hidden_layers; ++l) {
            LPlan& p = layers[l];
            p.full   = config.is_full_attention(l);
            p.loops  = config.loop.loops(l);
            const std::string lp = "text/layers/" + std::to_string(l);
            const std::string ap = lp + "/attention/";
            const std::string cp = lp + "/controller/";

            p.query    = mat(ap + "query");
            p.gate     = mat(ap + "gate");
            p.relative = mat(ap + "relative_projection");
            p.key      = mat(ap + "key");
            p.value    = mat(ap + "value");
            p.output   = mat(ap + "output");
            p.query_rows  = 2 * q_heads * head_dim + q_heads * rel;

            p.query_norm = f32_opt(ap + "query_input_norm");
            p.key_norm   = f32_opt(ap + "key_input_norm");
            p.value_norm = f32_opt(ap + "value_input_norm");
            // input_norm is absent on the 4 full layers (artifact: 20 layers); full
            // layers norm via the q/k/v *_input_norm rows, so null is never read there.
            p.input_norm = f32_opt(lp + "/input_norm");
            p.query_clip    = f32(ap + "query_clip");
            p.relative_clip = f32(ap + "relative_clip");
            p.distances     = f32(ap + "relative_bias");
            p.key_conv    = f32(ap + "key_convolution");
            p.value_conv  = f32(ap + "value_convolution");
            p.output_conv = f32(ap + "post_convolution");
            p.ffn_conv    = f32(lp + "/ffn_post_convolution");
            p.ffn_norm    = f32(lp + "/post_attention_norm");
            p.key_taps    = f32_opt(ap + "key_convolution_projection");
            p.value_taps  = f32_opt(ap + "value_convolution_projection");
            // Layer 0 has no residual_query (artifact: layers 1..23 only); its
            // attention input is the normed embedding, so the pointer stays null.
            p.residual_query     = f32_opt(lp + "/residual_query");
            p.ffn_residual_query = f32(lp + "/ffn_residual_query");
            p.router      = f32(lp + "/moe/router");
            p.router_bias = f32(lp + "/moe/router_bias");
            p.sink        = f32(ap + "sink_projection");

            if (p.loops) {
                p.loop_queries = f32(cp + "message_query");
                static constexpr const char* kQKV[3] = {"q", "k", "v"};
                for (int i = 0; i < 3; ++i) {
                    const std::string s = kQKV[i];
                    p.ctrl_down[i]   = f32(cp + s + "_down");
                    p.ctrl_gain[i]   = f32(cp + s + "_gain");
                    p.ctrl_forget[i] = f32(cp + s + "_forget");
                }
                p.ffn_down   = f32(cp + "ffn_down");
                p.ffn_gain   = f32(cp + "ffn_gain");
                p.ffn_forget = f32(cp + "ffn_forget");
            }
            build_experts(p, lp + "/moe/");

            // The artifact ships residual_query pre-tiled to [3][hidden] for full
            // layers with three DISTINCT rows (measured 2026-11-25, weight/000170);
            // no engine-side replication.
            p.query_mix = p.residual_query;
        }
    }

    // The MoE input's q8_1 rows, written by the kernel that produces the FFN input from its FP32
    // row (the donor's ffn_q), not requantized from a BF16 copy.
    [[nodiscard]] kern::Q8Rows moe_input_q8() {
        auto* base = static_cast<std::uint8_t*>(moe_act_in.data());
        return {reinterpret_cast<std::int8_t*>(base),
                reinterpret_cast<half2*>(base + ops::gguf::vector_activation_scales_offset(hidden, 1))};
    }

    [[nodiscard]] Tensor vbf16(void* p, std::initializer_list<std::int32_t> s) const {
        return Tensor(p, dev, DType::BF16, s);
    }

    void linear(const Mat& m, const Tensor& x, Tensor& y, MemoryArena& a) {
        static const bool lin_debug = std::getenv("INK2_EXEC_DEBUG") != nullptr;
        if (lin_debug) {
            printf("lin blk=%d qt=%d n=%d k=%d out=[%d,%d] x=%p y=%p qd=%p ws=%p\n",
                   int(m.is_block), int(m.block.qtype), m.block.n, m.block.k,
                   y.ne[0], y.ne[1], x.data, y.data, m.block.qdata, gguf_ws.get());
            fflush(stdout);
        }
        if (m.is_block) {
            // M5: donor ggml reader backend (vec kernels at decode width). Scratch is the
            // plan-owned, fixed-address workspace — capture-safe inside the decode graph.
            ops::detail::gguf_linear(x, m.block, y, *gguf_ws, stream);
            if (lin_debug) {
                cudaError_t e = cudaStreamSynchronize(stream);
                printf("lin ret err=%d %s\n", int(e), cudaGetErrorString(e));
                fflush(stdout);
            }
            return;
        }
        ops::linear(x, m.w.weight, y, m.w.policy, a, view);
    }

    // Convert one bf16 row (k wide) into f32 at out (row distance out_stride).
    void row_to_f32(const void* bf, int k, float* out, std::int64_t out_stride) {
        kern::bf16_rows_f32(static_cast<const __nv_bfloat16*>(bf), k,
                            static_cast<const std::int32_t*>(identity.data()), 1,
                            out, out_stride, stream);
    }

    // History site for visit v: o = 0 K, 1 V, 2 attention output, 3 MoE output.
    [[nodiscard]] kern::History site(Session& s, std::size_t v, int o) {
        kern::History h;
        float* base = s.store->site[v];
        const std::size_t off =
            o < 2 ? std::size_t(o) * kHistory * kvd
                  : std::size_t(2) * kHistory * kvd + std::size_t(o - 2) * kHistory * hidden;
        h.ring        = base + off;
        h.seq_stride  = 0;
        h.slot_stride = o < 2 ? kvd : hidden;
        h.slots       = kHistory;
        return h;
    }

    // MixArgs over the live residual states (cur last), as the reference mix_args.
    kern::MixArgs mix_args(const float* queries, int query_count) {
        kern::MixArgs m;
        float* S = static_cast<float*>(states.data());
        int n = 0;
        for (int b : st.blocks) { m.states[n++] = S + std::size_t(b) * hidden; }
        m.states[n++] = S + std::size_t(st.cur) * hidden;
        m.count        = n;
        m.queries      = queries;
        m.query_count  = query_count;
        m.tokens       = 1;
        m.hidden       = hidden;
        m.eps          = eps;
        m.query_stride = hidden;
        m.split        = static_cast<float*>(mix_split.data());
        return m;
    }

    // The next attention input mix (raw into the controller plane for controlled visits;
    // normed otherwise). Outputs are left unset for the fused (residual) form; callers set them.
    kern::MixArgs attention_mix(const LPlan& np, bool ctl) {
        kern::MixArgs m = mix_args(np.query_mix, np.full ? 3 : 1);
        if (ctl) {
            m.raw = static_cast<float*>(raw_attn.data());
        } else if (np.full) {
            m.norm[0] = np.query_norm; m.norm[1] = np.key_norm; m.norm[2] = np.value_norm;
        } else {
            m.norm[0] = m.norm[1] = m.norm[2] = np.input_norm;
        }
        return m;
    }

    kern::MixArgs ffn_mix(const LPlan& np, bool ctl) {
        kern::MixArgs m = mix_args(np.ffn_residual_query, 1);
        if (ctl) { m.raw = static_cast<float*>(raw_ffn.data()); return m; }
        m.norm[0] = np.ffn_norm;
        return m;
    }

    kern::MixArgs output_mix() {
        kern::MixArgs m = mix_args(f_final_query, 1);
        m.norm[0] = f_final_norm;
        return m;
    }

    // The controllers of `count` inputs, as the reference control(): concat the rms-normed
    // x/message, run the low-rank state, apply forget/gain, norm into the outputs.
    void control(std::int32_t count, const float* const x[3], const float* const message[3],
                 const float* const norm[3], const float* const down[3], const float* const gain[3],
                 const float* const forget[3], __nv_bfloat16* out_bf16, float* out_f32,
                 kern::Q8Rows out_q = {}) {
        const int rank = int(config.loop.controller_rank);
        kern::ControlInputs ci;
        for (int i = 0; i < count; ++i) { ci.x[i] = x[i]; ci.message[i] = message[i]; }
        ci.count = count; ci.tokens = 1; ci.hidden = hidden;
        ci.concat = static_cast<float*>(ctrl_concat.data());
        kern::control_inputs(ci, stream);

        float* state = static_cast<float*>(ctrl_state.data());
        kern::GemvBatch b1;
        for (int i = 0; i < count; ++i) {
            b1.w[i]   = down[i];
            b1.x[i]   = ci.concat + std::size_t(i) * 2 * hidden;
            b1.out[i] = state + std::size_t(i) * rank;
        }
        b1.count = count;
        kern::gemm_f32_batch(rank, 1, 2 * hidden, b1, stream);

        float* fg = static_cast<float*>(ctrl_fg.data());
        kern::GemvBatch b2;
        int j = 0;
        for (int i = 0; i < count; ++i) {
            b2.w[j] = forget[i]; b2.x[j] = state + std::size_t(i) * rank;
            b2.out[j] = fg + std::size_t(j) * hidden; ++j;
            b2.w[j] = gain[i];   b2.x[j] = state + std::size_t(i) * rank;
            b2.out[j] = fg + std::size_t(j) * hidden; ++j;
        }
        b2.count = j;
        kern::gemm_f32_batch(hidden, 1, rank, b2, stream);

        kern::ControlApply ca;
        for (int i = 0; i < count; ++i) {
            ca.x[i] = x[i]; ca.message[i] = message[i];
            ca.forget[i] = fg + std::size_t(2 * i) * hidden;
            ca.gain[i]   = fg + std::size_t(2 * i + 1) * hidden;
            ca.norm[i]   = norm[i];
        }
        ca.count = count; ca.tokens = 1; ca.hidden = hidden; ca.eps = eps;
        ca.query_stride = hidden;
        ca.out = out_bf16; ca.f32 = out_f32; ca.out_q = out_q;
        kern::control_apply(ca, stream);
    }

    void visit(Session& session, std::size_t v, const kern::Rows& rows);
};

// ---- visit: the 18 steps, in the reference order ----------------------------------------------

void Executor::Impl::visit(Session& session, std::size_t v, const kern::Rows& rows) {
    const VPlan& vp = visits[v];
    const LPlan& p  = layers[vp.layer];
    const bool ctl  = vp.control;
    float* S   = static_cast<float*>(states.data());
    float* MSG = static_cast<float*>(messages.data());

    // 1. State machine around the loop entry.
    if (vp.save_prelude) {
        st.prelude_blocks = st.blocks;
        st.prelude_cur    = st.cur;
    }
    if (vp.restart) {
        st.bank.assign(st.blocks.begin() + std::ptrdiff_t(st.prelude_blocks.size() + 1),
                       st.blocks.end());
        st.bank_last = st.cur;
        st.blocks    = st.prelude_blocks;
        st.cur       = st.prelude_cur;
        inputs_ready = false;
    }

    // 2. The controller mixes stored states into the visit's messages (loop layers only).
    if (ctl) {
        kern::MixArgs m;
        int n = 0;
        for (int b : st.bank) { m.states[n++] = S + std::size_t(b) * hidden; }
        m.states[n++] = S + std::size_t(st.bank_last) * hidden;
        m.count        = n;
        m.queries      = p.loop_queries;      // [4][hidden]
        m.query_count  = 4;
        m.tokens       = 1;
        m.hidden       = hidden;
        m.eps          = eps;
        m.query_stride = hidden;
        m.raw          = MSG;                 // messages in, refreshed messages out
        m.split        = static_cast<float*>(mix_split.data());
        kern::mix(m, stream);
    }

    // 3. Attention input: layer 0 uses the (already normed) embedding; else the depth mix.
    const bool layer0 = vp.layer == 0;
    if (layer0) {
        kern::rms_norm(S + std::size_t(st.cur) * hidden, p.input_norm, hidden, 1, eps,
                       static_cast<__nv_bfloat16*>(in_bf16.data()), stream, {},
                       static_cast<float*>(in_f32.data()));
    } else if (!inputs_ready) {
        kern::MixArgs m = attention_mix(p, ctl);
        if (!ctl) {
            m.out = static_cast<__nv_bfloat16*>(in_bf16.data());
            m.f32 = static_cast<float*>(in_f32.data());
        }
        kern::mix(m, stream);
    }
    inputs_ready = false;

    // 4. The controller on the attention input (3 inputs), overwriting the input planes.
    int distinct = p.full ? 3 : 1;
    if (ctl) {
        const float* xf[3]; const float* msg[3]; const float* nm[3];
        const float* qkv_norm[3] = { p.query_norm, p.key_norm, p.value_norm };
        const float* rawp = static_cast<float*>(raw_attn.data());
        for (int i = 0; i < 3; ++i) {
            xf[i]  = p.full ? rawp + std::size_t(i) * hidden : rawp;
            msg[i] = MSG + std::size_t(i) * hidden;
            nm[i]  = p.full ? qkv_norm[i] : p.input_norm;
        }
        control(3, xf, msg, nm, p.ctrl_down.data(), p.ctrl_gain.data(), p.ctrl_forget.data(),
                static_cast<__nv_bfloat16*>(in_bf16.data()), static_cast<float*>(in_f32.data()));
        distinct = 3;
    }
    const int ki = distinct == 3 ? 1 : 0;
    const int vi = distinct == 3 ? 2 : 0;

    auto scope = arena.scope();
    float* qgr  = static_cast<float*>(this->qgr.data());
    float* kvr  = static_cast<float*>(kv_rows.data());
    float* taps = static_cast<float*>(taps_rows.data());

    // 5. Projections into the packed row buffers (engine linear replaces the GGUF product()).
    {
        const Tensor xq = vbf16(in_bf16.data(), {hidden, 1});
        const Tensor xk = vbf16(static_cast<__nv_bfloat16*>(in_bf16.data()) +
                                std::size_t(ki) * hidden, {hidden, 1});
        const Tensor xv = vbf16(static_cast<__nv_bfloat16*>(in_bf16.data()) +
                                std::size_t(vi) * hidden, {hidden, 1});
        Tensor y = arena.alloc(DType::BF16, {q_heads * head_dim, 1});
        linear(p.query, xq, y, arena);
        row_to_f32(y.data, q_heads * head_dim, qgr, p.query_rows);
        y = arena.alloc(DType::BF16, {q_heads * head_dim, 1});
        linear(p.gate, xq, y, arena);
        row_to_f32(y.data, q_heads * head_dim, qgr + q_heads * head_dim, p.query_rows);
        y = arena.alloc(DType::BF16, {q_heads * rel, 1});
        linear(p.relative, xq, y, arena);
        row_to_f32(y.data, q_heads * rel, qgr + 2 * q_heads * head_dim, p.query_rows);
        y = arena.alloc(DType::BF16, {kvd, 1});
        linear(p.key, xk, y, arena);
        row_to_f32(y.data, kvd, kvr, 2 * kvd);
        y = arena.alloc(DType::BF16, {kvd, 1});
        linear(p.value, xv, y, arena);
        row_to_f32(y.data, kvd, kvr + kvd, 2 * kvd);
        // Sinks are a direct FP32 tensor: keep the donor's FP32 path (gemm_f32), not bf16 linear.
        kern::gemm_f32(q_heads, 1, hidden, p.sink,
                       static_cast<float*>(in_f32.data()), static_cast<float*>(sinks.data()),
                       stream, 0, 0);
    }
    if (p.key_taps) {
        kern::gemm_f32(kv_heads * kTaps, 1, hidden, p.key_taps,
                       static_cast<float*>(in_f32.data()) + std::size_t(ki) * hidden, taps,
                       stream, 0, 0);
        kern::gemm_f32(kv_heads * kTaps, 1, hidden, p.value_taps,
                       static_cast<float*>(in_f32.data()) + std::size_t(vi) * hidden,
                       taps + kv_heads * kTaps, stream, 0, 0);
    }

    // 6. Q and the relative feature.
    kern::QueryArgs qa;
    qa.qgr = qgr; qa.stride = p.query_rows; qa.relative_column = 2 * q_heads * head_dim;
    qa.tokens = 1; qa.heads = q_heads;
    qa.query_clip = p.query_clip; qa.relative_clip = p.relative_clip;
    qa.qk_clip = config.attention.qk_clip; qa.rel_clip = config.attention.relative_clip;
    qa.log_scale = p.full;
    qa.alpha = config.attention.log_scale_alpha; qa.floor = config.attention.log_scale_floor;
    qa.positions = rows.positions;
    qa.q_out = static_cast<float*>(q_flat.data());
    qa.r_out = static_cast<float*>(r_flat.data());
    kern::query_post(qa, stream);

    // 7. K/V: convolutions (+ dynamic taps), clip/norm, into the cache slot and history.
    const std::size_t pi = v;
    const bool mx_plane = !session.store->kq.empty() &&
                          session.store->kq[pi].coding == kv128::KvCoding::Mxfp8;
    kern::KvArgs ka;
    ka.rows  = rows;
    ka.kv    = kvr; ka.kv_stride = 2 * kvd;
    ka.k_taps = p.key_taps ? taps : nullptr;
    ka.v_taps = p.key_taps ? taps + kv_heads * kTaps : nullptr;
    ka.taps_stride = 2 * kv_heads * kTaps;
    ka.k_conv = p.key_conv; ka.v_conv = p.value_conv;
    ka.k_history = site(session, pi, 0);
    ka.v_history = site(session, pi, 1);
    ka.keep = true;
    ka.kv_heads = kv_heads;
    ka.qk_clip = config.attention.qk_clip; ka.eps = eps;
    ka.k_cache = session.store->kp[pi];
    ka.v_cache = session.store->vp[pi];
    ka.head_stride = session.store->head_stride[pi];
    ka.ring = session.store->ring[pi];
    if (mx_plane) { ka.k_plane = session.store->kq[pi]; ka.v_plane = session.store->vq[pi]; }
    kern::kv_post(ka, stream);

    // 8. Attention.
    kern::AttentionArgs aa;
    aa.rows = rows;
    aa.q = static_cast<float*>(q_flat.data());
    aa.r = static_cast<float*>(r_flat.data());
    aa.sinks = static_cast<float*>(sinks.data());
    aa.table = p.distances;
    aa.extent = p.full ? int(config.attention.relative_extent) : window;
    aa.k_cache = session.store->kp[pi];
    aa.v_cache = session.store->vp[pi];
    aa.head_stride = session.store->head_stride[pi];
    aa.k_plane = mx_plane ? session.store->kq[pi] : f16_plane(aa.k_cache, aa.head_stride);
    aa.v_plane = mx_plane ? session.store->vq[pi] : f16_plane(aa.v_cache, aa.head_stride);
    aa.ring   = session.store->ring[pi];
    aa.window = p.full ? 0 : window;
    aa.query_heads = q_heads; aa.kv_heads = kv_heads;
    aa.scale  = scale;
    aa.gate   = qgr + q_heads * head_dim; aa.gate_stride = p.query_rows;
    aa.out    = static_cast<__nv_bfloat16*>(attn_bf16.data());
    kern::attention(aa, stream);

    // 9. Output projection; the residual update with the fused FFN mix.
    {
        static const bool stage_attn = std::getenv("INK2_STAGE_DEBUG") != nullptr;
        if (stage_attn && vp.layer < 4) {
            std::vector<float> qh(q_heads * head_dim), sh(q_heads), gh(q_heads * head_dim),
                ah(q_heads * head_dim);
            cudaMemcpy(qh.data(), q_flat.data(), qh.size() * sizeof(float),
                       cudaMemcpyDeviceToHost);
            cudaMemcpy(sh.data(), sinks.data(), sh.size() * sizeof(float),
                       cudaMemcpyDeviceToHost);
            cudaMemcpy(gh.data(), qgr + q_heads * head_dim, gh.size() * sizeof(float),
                       cudaMemcpyDeviceToHost);
            std::vector<__nv_bfloat16> bh(ah.size());
            cudaMemcpy(bh.data(), attn_bf16.data(), bh.size() * sizeof(__nv_bfloat16),
                       cudaMemcpyDeviceToHost);
            for (std::size_t i = 0; i < ah.size(); ++i) ah[i] = __bfloat162float(bh[i]);
            auto rms_v = [](const auto& v) {
                double s = 0.0;
                for (auto f : v) s += double(f) * double(f);
                return std::sqrt(s / double(v.size()));
            };
            printf("[stage] L%02d q=%.4f sinks=%.4f gate=%.4f attn_gated=%.4f", vp.layer,
                   rms_v(qh), rms_v(sh), rms_v(gh), rms_v(ah));
            for (int hd = 0; hd < q_heads; hd += 8) {
                printf(" h%d=%.4f", hd, rms_v(std::vector<float>(
                    ah.begin() + hd * head_dim, ah.begin() + (hd + 1) * head_dim)));
            }
            printf("\n");
            fflush(stdout);
        }
        const Tensor xa = vbf16(attn_bf16.data(), {q_heads * head_dim, 1});
        Tensor y = arena.alloc(DType::BF16, {hidden, 1});
        linear(p.output, xa, y, arena);
        // (the product y lands in ffn-site order after conv; residual reads f32 rows)
        float* yf = static_cast<float*>(attn_f32.data());
        row_to_f32(y.data, hidden, yf, hidden);
        if (vp.start) {
            st.blocks.push_back(st.cur);
            st.cur = st.acquire();
        }
        kern::ResidualArgs ra;
        ra.rows    = rows;
        ra.y       = yf;
        ra.conv    = p.output_conv;
        ra.history = site(session, pi, 2);
        ra.keep    = true;
        ra.start   = vp.start;  // a block start: cur takes y as a fresh row, not an addend
        ra.cur     = S + std::size_t(st.cur) * hidden;
        ra.hidden  = hidden;
        ra.mix = ffn_mix(p, ctl);
        if (!ctl) {
            ra.mix.out_q = moe_input_q8();
            ra.mix.f32   = static_cast<float*>(ffn_f32.data());
        }
        kern::residual(ra, stream);
        static const bool stage_on = std::getenv("INK2_STAGE_DEBUG") != nullptr;
        if (stage_on) {
            // Mirror of reference probe seams (conv rows/out + cur) for L00 bisection.
            auto rms_host = [&](const float* p_, std::size_t n) {
                double s = 0.0;
                for (std::size_t i = 0; i < n; ++i) s += double(p_[i]) * double(p_[i]);
                return std::sqrt(s / double(n));
            };
            std::vector<float> h(hidden), yh(hidden), mix_h(hidden);
            cudaMemcpy(yh.data(), yf, hidden * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(mix_h.data(), ffn_f32.data(), hidden * sizeof(float),
                       cudaMemcpyDeviceToHost);
            cudaMemcpy(h.data(), ra.cur, hidden * sizeof(float), cudaMemcpyDeviceToHost);
            printf("[stage] L%02d post-attn pre_conv=%.4f cur=%.4f ffn_mix_raw=%.4f\n",
                   vp.layer, rms_host(yh.data(), hidden), rms_host(h.data(), hidden),
                   rms_host(mix_h.data(), hidden));
            fflush(stdout);
        }
    }

    // 10. FFN-side controller (loop layers), overwriting the FFN planes.
    if (ctl) {
        const float* xf[1]  = { static_cast<float*>(raw_ffn.data()) };
        const float* msg[1] = { MSG + std::size_t(3) * hidden };
        const float* nm[1]  = { p.ffn_norm };
        const float* dn[1]  = { p.ffn_down };
        const float* gn[1]  = { p.ffn_gain };
        const float* fk[1]  = { p.ffn_forget };
        control(1, xf, msg, nm, dn, gn, fk, nullptr, static_cast<float*>(ffn_f32.data()),
                moe_input_q8());
    }

    // 11. Router, route, experts: the donor's fused decode path. The route kernel also groups the
    // pairs by expert; both products read the experts through device tables, so nothing in the
    // step depends on the host and the whole decode step is graph-capturable.
    float* ff  = static_cast<float*>(ffn_f32.data());
    auto* rid  = static_cast<std::int32_t*>(route_scratch.data());
    float* rw  = reinterpret_cast<float*>(rid + top_k);
    float* rl  = rw + top_k;   // [experts] logits
    float* ps  = rl + experts; // [top_k] gate_up pair scale
    {  // router gemm feeds route(), which only reads the logits
        kern::gemm_f32(experts, 1, hidden, p.router, ff, rl, stream);
        kern::RouteArgs rt;
        rt.x = ff; rt.hidden = hidden; rt.tokens = 1;
        rt.router = p.router; rt.bias = p.router_bias;
        rt.experts = experts; rt.top_k = top_k; rt.scale = config.moe.router_scale;
        rt.logits = rl; rt.ids = rid; rt.weights = rw; rt.pair_scale = ps;
        rt.gate_up_scale = p.gate_up_scale; rt.down_scale = p.down_scale;
        rt.sorted = {const_cast<std::int32_t*>(moe_routes.bounds),
                     const_cast<std::int32_t*>(moe_routes.sorted),
                     const_cast<std::int32_t*>(moe_routes.active),
                     const_cast<std::int32_t*>(moe_routes.active_count),
                     const_cast<std::int32_t*>(moe_routes.tile_count),
                     const_cast<std::int32_t*>(moe_routes.tiles), moe_routes.tile_capacity};
        kern::route(rt, stream);
    }
    {
        float* gu   = static_cast<float*>(gu_f32.data());
        auto* fixed = static_cast<unsigned long long*>(moe_fixed.data());
        const int active = std::min(top_k, experts);
        cudaMemsetAsync(fixed, 0, moe_fixed.size(), stream);
        ops::gguf::MoeOutput rows;
        rows.f32 = gu;
        ops::gguf::moe_vector_product(
            p.gate_up_type,
            {p.gate_up_tab, p.gate_up_row_bytes, 2 * width, hidden, p.gate_up_aligned16},
            moe_routes, active, top_k, top_k, moe_act_in.data(), 1, rows, 1, stream);
        kern::situ_rows(gu, 2 * width, top_k, width, ps, config.moe.situ_beta,
                        config.moe.situ_linear_beta,
                        static_cast<__nv_bfloat16*>(mid_bf16.data()), stream);
        ops::gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(mid_bf16.data()),
                                              width, top_k, nullptr, moe_act_mid.data(), stream);
        ops::gguf::MoeOutput sum;
        sum.weighted = fixed;
        sum.weights  = rw;
        ops::gguf::moe_vector_product(
            p.down_type, {p.down_tab, p.down_row_bytes, hidden, width, p.down_aligned16},
            moe_routes, active, 1, top_k, moe_act_mid.data(), top_k, sum, 1, stream);
    }

    // 12. Residual with the MoE output and the next visit's mix (or the output mix).
    {
        kern::ResidualArgs ra;
        ra.rows        = rows;
        ra.fixed       = static_cast<const unsigned long long*>(moe_fixed.data());
        ra.conv        = p.ffn_conv;
        ra.history     = site(session, pi, 3);
        ra.keep        = true;
        ra.cur         = S + std::size_t(st.cur) * hidden;
        ra.hidden      = hidden;
        ra.mix.split   = static_cast<float*>(mix_split.data());  // a mix-less update spreads its rows too
        const bool last = v + 1 == visits.size();
        if (last) {
            ra.mix = output_mix();
            ra.mix.out = static_cast<__nv_bfloat16*>(ffn_bf16.data());
        } else if (v + 1 < visits.size() && !visits[v + 1].restart && visits[v + 1].layer > 0) {
            const bool next_ctl = visits[v + 1].control;
            ra.mix = attention_mix(layers[visits[v + 1].layer], next_ctl);
            if (!next_ctl) {
                ra.mix.out = static_cast<__nv_bfloat16*>(in_bf16.data());
                ra.mix.f32 = static_cast<float*>(in_f32.data());
            }
            inputs_ready = true;
        }
        kern::residual(ra, stream);
        static const bool stage_on = std::getenv("INK2_STAGE_DEBUG") != nullptr;
        if (stage_on) {
            std::vector<float> rwv(top_k);
            cudaMemcpy(rwv.data(), rw, std::size_t(top_k) * sizeof(float), cudaMemcpyDeviceToHost);
            if (vp.pass == 0 || vp.layer >= 6) {  // routing parity dump (one line per MoE visit)
                std::vector<std::int32_t> ridv(top_k);
                std::vector<float> rlv(experts), blv(experts);
                cudaMemcpy(ridv.data(), rid, top_k * sizeof(std::int32_t), cudaMemcpyDeviceToHost);
                cudaMemcpy(rlv.data(), rl, rlv.size() * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(blv.data(), p.router_bias, blv.size() * sizeof(float),
                           cudaMemcpyDeviceToHost);
                printf("[route] L%02dp%d ids=", vp.layer, vp.pass);
                for (int t = 0; t < top_k; ++t) printf("%d ", ridv[t]);
                printf("w=");
                for (int t = 0; t < top_k; ++t) printf("%.4f ", rwv[t]);
                std::vector<float> srt(experts);
                for (int e = 0; e < experts; ++e)
                    srt[e] = 1.f / (1.f + std::exp(-rlv[e])) + blv[e];
                std::sort(srt.begin(), srt.end(), [](float a, float b) { return a > b; });
                printf("logit_top1=%.4f top%d_vs_top%d_gap=%.4f\n", srt[0], top_k, top_k + 1,
                       srt[top_k - 1] - srt[top_k]);
            }
        }
    }
}

// ---- public API ------------------------------------------------------------------------------

Executor::Executor(const Config& cfg, std::span<const BoundWeight> weights,
                   DeviceContext& device, cudaStream_t stream, std::uint32_t max_context,
                   bool mxfp8_kv)
    : impl(std::make_unique<Impl>(cfg, weights, device, stream, max_context, mxfp8_kv)) {}

Executor::~Executor() = default;

std::unique_ptr<Session> Executor::make_session() const {
    return std::make_unique<Session>(impl->config, impl->dev, impl->visits.size(), impl->max_ctx,
                                     impl->mxfp8_kv);
}

void Executor::decode_step(Session& session, std::uint32_t token, std::int64_t position) {
    Impl& im = *impl;
    auto scope = im.arena.scope();

    // A fresh call: the reference builds new Call states per forward. The embedding lands in
    // buffer 0; residual bookkeeping and the fused-input flag are per-call.
    im.st = Impl::StateBook{};
    im.st.cur = 0;
    im.inputs_ready = false;

    // Embedding row into state 0, then the embedding norm (reference embed()).
    std::int32_t pos32 = std::int32_t(position);
    std::int32_t tok32 = std::int32_t(token);
    cudaMemcpyAsync(im.stage.data(), &tok32, 4, cudaMemcpyHostToDevice, im.stream);
    cudaMemcpyAsync(static_cast<char*>(im.stage.data()) + 4, &pos32, 4,
                    cudaMemcpyHostToDevice, im.stream);

    // Token and position landed in the fixed stage buffer; the step reads them device-side, so
    // one captured graph serves every step (values are never baked into kernel arguments).
    ++im.step_calls;
    if (im.graph_ready && im.graph_session != session.id()) { im.graph_ready = false; }
    if (im.graph_ready) {
        im.graph_exec.launch(im.stream);
        session.advance(1);
        return;
    }

    auto body = [&] {
    const Tensor ids = Tensor(im.stage.data(), im.dev, DType::I32, {1});
    Tensor emb = im.arena.alloc(DType::BF16, {im.hidden, 1});  // ops::embedding wants [d,T]
    ops::embedding(ids, im.embed_table, emb, im.view);
    im.row_to_f32(emb.data, im.hidden, static_cast<float*>(im.states.data()), im.hidden);
    kern::rms_norm(static_cast<float*>(im.states.data()), im.f_embed_norm,
                   im.hidden, 1, im.eps, nullptr, im.stream, {},
                   static_cast<float*>(im.states.data()));

    kern::Rows rows;
    rows.tokens   = 1;
    rows.chunk    = false;
    rows.sequence = 0;
    rows.positions = reinterpret_cast<const std::int32_t*>(static_cast<char*>(im.stage.data()) + 4);

    static const bool exec_debug = std::getenv("INK2_EXEC_DEBUG") != nullptr;
    for (std::size_t v = 0; v < im.visits.size(); ++v) {
        if (exec_debug) {
            // Mirror of reference INK2_DEBUG: rms of current state row at visit start.
            std::vector<float> h(im.hidden);
            cudaMemcpy(h.data(), static_cast<float*>(im.states.data()) +
                                    std::size_t(im.st.cur) * im.hidden,
                       im.hidden * sizeof(float), cudaMemcpyDeviceToHost);
            double s = 0.0;
            for (float f : h) s += double(f) * double(f);
            printf("v%03zu L%02up%u rms=%.6f blocks=%zu\n", v,
                   im.visits[v].layer, im.visits[v].pass,
                   std::sqrt(s / double(im.hidden)), im.st.blocks.size());
            fflush(stdout);
        }
        im.visit(session, v, rows);
    }

    // Head: the final mix landed in ffn_bf16 (step 12 of the last visit).
    {
        const Tensor x = im.vbf16(im.ffn_bf16.data(), {im.hidden, 1});
        Tensor y = im.arena.alloc(DType::BF16, {im.vocab, 1});
        im.linear(im.head_mat, x, y, im.arena);
        // Donor semantics: the head is cut to the unpadded vocabulary — padded rows are never
        // scored, so they cannot enter the softmax denominator or win an argmax (graft does the
        // same by setting vocab = config.unpadded_vocab_size before projection).
        im.row_to_f32(y.data, im.unpadded, static_cast<float*>(im.logits_f32.data()), im.vocab);
        kern::softcap_bf16(static_cast<const float*>(im.logits_f32.data()),
                           static_cast<__nv_bfloat16*>(im.logits_bf16.data()), im.unpadded,
                           im.softcap, im.stream);
    }
    };

    // Capture from the second call on (the first warms allocator, routes, and scratch); capture
    // does not execute, so the replay below runs this step.
    if (im.graphs_enabled && im.step_calls >= 2) {
        {
            DecodeGraphCapture capture(im.stream);
            body();
            im.graph_def = capture.finish();
        }
        im.graph_exec.instantiate(im.graph_def);
        im.graph_ready   = true;
        im.graph_session = session.id();
        // Capture only records; the replay executes this step, so body() must not run again
        // (a second pass would re-consume the per-step residual state pool).
        im.graph_exec.launch(im.stream);
        session.advance(1);
        return;
    }
    body();
    session.advance(1);
}

const void* Executor::logits() const noexcept { return impl->logits_bf16.data(); }

} // namespace ninfer::models::inkling2::execution
