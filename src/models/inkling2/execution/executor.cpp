// Inkling-2 decode executor: the 48-visit loop, one token at a time.
//
// Mirrors the reference executor's visit() call-for-call (port/m3/visit-flow.md is the
// authoritative transcription); GGUF-side storage plumbing is replaced by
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
#include "ninfer/ops/weight_input.h"
#include "ops/linear/gguf/gguf_linear.h"  // graft: vendored donor GGUF reader backend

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

constexpr int kHistory = int(kVerifyRows) + 3;  // conv-history slots per site (see executor.h)
constexpr int kHead    = 128;
constexpr int kTaps    = 4;
constexpr int kSplitsSliding = 16;  // a sliding visit's key splits (donor decode_splits_sliding)
constexpr int kConvBack      = 3;   // positions before a row that a short convolution reads
constexpr int kSparkSplits   = 4;   // a drafter sliding layer's key splits (donor)
constexpr int kHeadRows      = 64;  // LM-head columns per FP32 plane pass of a prefill call

[[nodiscard]] std::size_t round_up(std::size_t value, std::size_t to) { return (value + to - 1) / to * to; }

// Bytes of one row of a GGUF block weight.
[[nodiscard]] std::int64_t block_row_bytes(const Weight& w) {
    const auto blk = gguf_block_shape(w.qtype);
    return std::int64_t(w.k / blk.elements) * blk.bytes;
}

[[nodiscard]] kv128::KvPlaneView f16_plane(const __half* base, std::int64_t head_stride) {
    kv128::KvPlaneView p;
    p.codes     = const_cast<std::uint8_t*>(reinterpret_cast<const std::uint8_t*>(base));  // read-only window
    p.code_row  = kHead * 2;  // one 128-element F16 slot
    p.code_head = head_stride * 2;
    p.coding    = kv128::KvCoding::F16;
    return p;
}

// One prepared matrix: a donor-shaped Weight over a GGUF block-format parent, read through the
// vendored ggml vector kernels. Fill recipe mirrors the donor's calibration/device_calibration.cu
// (block geometry from gguf_block_shape).
struct Mat {
    Weight block{};

    Mat() = default;
    explicit Mat(const ops::WeightInput& input) {
        const auto& wv = input.weight;
        if (wv.parts.size() != 1 ||
            wv.parts[0].parent->geometry.layout != QuantLayout::GgufBlocks) {
            throw std::invalid_argument("inkling2: a matrix must be one GGUF block weight");
        }
        const auto& g   = wv.parts[0].parent->geometry;
        const auto  blk = gguf_block_shape(g.format);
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

// A DSpark drafter block: its matrices (GGUF blocks, one object each) and vectors.
struct SparkLayer {
    Mat query, key, value, output, context_key, context_value, gate, up, down;
    const float *context_norm = nullptr, *attention_norm = nullptr, *ffn_norm = nullptr,
                *query_norm = nullptr, *key_norm = nullptr, *context_key_norm = nullptr;
    bool full = false;
};

// A drafter layer's cache slots: a full layer holds every position, a sliding one its window and the
// kHistory positions past it (a block's eight rows are written while its keys, the last row's
// window + block, are still read).
[[nodiscard]] int spark_slots(const DSparkConfig& dc, std::size_t layer, std::uint32_t max_context) {
    return dc.full_attention[layer] ? int(max_context)
                                    : int(round_up(dc.sliding_window + kHistory, 16));
}

[[nodiscard]] std::size_t spark_cache_elems(const Config& cfg, std::uint32_t max_context) {
    std::size_t elems = 0;
    for (std::size_t l = 0; l < cfg.dspark->num_hidden_layers; ++l) {
        elems += 2 * std::size_t(cfg.dspark->num_key_value_heads) *
                 spark_slots(*cfg.dspark, l, max_context) * kHead;
    }
    return elems;
}

// The recurrent head's context rows: kHistory FP32 rows of the last positions.
[[nodiscard]] std::size_t spark_context_floats(const Config& cfg) {
    return std::size_t(kHistory) * cfg.hidden_size;
}

} // namespace

// ---- Session -------------------------------------------------------------------------------

struct Session::Storage {
    DeviceBuffer kv_planes;         // F16 K|V planes: every visit, or the sliding ones of an MXFP8 run
    DeviceBuffer history;           // per visit: sites 0..3 rings
    std::vector<__half*> kp, vp;    // per visit
    std::vector<std::int64_t> head_stride{};
    std::vector<int> ring{};        // 0 full, window sliding
    std::vector<float*> site{};     // per visit base
    // MXFP8 run (donor kv_post/attention planes): a full visit's K/V live here and it has no F16
    // planes (kp/vp null); sliding visits stay F16 (donor kv_format.h).
    DeviceBuffer kv_quant;
    std::vector<kv128::KvPlaneView> kq, vq;  // coding Mxfp8 on a full visit of an mxfp8 run
    // The DSpark drafter's state (Config::dspark): per layer K then V halves [kv heads][slots][128]
    // and the recurrent head's context rows.
    DeviceBuffer spark_kv, spark_contexts;
    std::vector<__half*> spark_k, spark_v;
    std::vector<int> spark_ring;            // 0 full, else the slots of a sliding layer
    std::vector<std::int64_t> spark_head_stride;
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
                 std::uint32_t max_context, bool mxfp8_kv, std::uint32_t max_rows)
    : id_([] { static std::uint64_t next = 0; return ++next; }()),
      store(std::make_unique<Storage>()) {
    const auto layers = visit_layers(cfg);
    const int kvd = int(cfg.key_width()), hidden = int(cfg.hidden_size);
    const int ring_slots = int(cfg.sliding_window) + int(max_rows);  // a sliding visit's ring
    std::size_t kv_elems = 0, hist_floats = 0;
    store->kp.resize(visit_count);
    store->vp.resize(visit_count);
    store->head_stride.resize(visit_count);
    store->ring.resize(visit_count);
    store->site.resize(visit_count);
    for (std::size_t v = 0; v < visit_count; ++v) {
        const bool full  = cfg.is_full_attention(layers[v]);
        const int  slots = full ? int(max_context) : ring_slots;
        if (!(full && mxfp8_kv)) { kv_elems += 2 * std::size_t(cfg.num_key_value_heads) * slots * kHead; }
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
        const int  slots = full ? int(max_context) : ring_slots;
        store->ring[v] = full ? 0 : ring_slots;
        store->head_stride[v] = std::int64_t(slots) * kHead;
        if (!(full && mxfp8_kv)) {  // a full visit of an MXFP8 run uses its quantized planes only
            store->kp[v] = kv;
            store->vp[v] = kv + std::size_t(cfg.num_key_value_heads) * slots * kHead;
            kv += 2 * std::size_t(cfg.num_key_value_heads) * slots * kHead;
        }
        store->site[v] = hi;
        hi += 2 * std::size_t(kHistory) * kvd + 2 * std::size_t(kHistory) * hidden;
    }
    if (cfg.dspark) {
        const DSparkConfig& dc = *cfg.dspark;
        store->spark_kv       = DeviceBuffer(device, spark_cache_elems(cfg, max_context) * sizeof(__half));
        store->spark_contexts = DeviceBuffer(device, spark_context_floats(cfg) * sizeof(float));
        cudaMemset(store->spark_kv.data(), 0, store->spark_kv.size());
        cudaMemset(store->spark_contexts.data(), 0, store->spark_contexts.size());
        auto* cache = static_cast<__half*>(store->spark_kv.data());
        for (std::size_t l = 0; l < dc.num_hidden_layers; ++l) {
            const int slots = spark_slots(dc, l, max_context);
            const std::size_t plane = std::size_t(dc.num_key_value_heads) * slots * kHead;
            store->spark_k.push_back(cache);
            store->spark_v.push_back(cache + plane);
            store->spark_ring.push_back(dc.full_attention[l] ? 0 : slots);
            store->spark_head_stride.push_back(std::int64_t(slots) * kHead);
            cache += 2 * plane;
        }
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

std::size_t Session::device_bytes() const noexcept {
    return store->kv_planes.size() + store->history.size() + store->kv_quant.size() +
           store->spark_kv.size() + store->spark_contexts.size();
}

std::size_t session_device_bytes(const Config& cfg, std::uint32_t max_context, bool mxfp8_kv,
                                 std::uint32_t max_rows) {
    const auto layers = visit_layers(cfg);
    const std::size_t kvd = cfg.key_width(), hidden = cfg.hidden_size;
    const std::size_t ring_slots = std::size_t(cfg.sliding_window) + max_rows;
    std::size_t kv_elems = 0, hist_floats = 0, quant = 0;
    for (std::size_t v = 0; v < layers.size(); ++v) {
        const bool full = cfg.is_full_attention(layers[v]);
        if (!(full && mxfp8_kv)) {
            kv_elems += 2 * std::size_t(cfg.num_key_value_heads) * (full ? max_context : ring_slots) * kHead;
        }
        hist_floats += 2 * std::size_t(kHistory) * kvd + 2 * std::size_t(kHistory) * hidden;
        if (mxfp8_kv && full) {
            constexpr auto kCoding = kv128::KvCoding::Mxfp8;
            quant += 2 * std::size_t(cfg.num_key_value_heads) * max_context *
                     (kv128::kv_code_bytes(kCoding) + kv128::kv_scale_bytes(kCoding));
        }
    }
    std::size_t spark = 0;
    if (cfg.dspark) {
        spark = spark_cache_elems(cfg, max_context) * sizeof(__half) +
                spark_context_floats(cfg) * sizeof(float);
    }
    return kv_elems * sizeof(__half) + hist_floats * sizeof(float) + quant + spark;
}

// ---- Executor ------------------------------------------------------------------------------

struct Executor::Impl {
    const Config&                config;
    std::span<const BoundWeight> bound;
    cudaStream_t                 stream;
    Device                       dev;
    CudaExecutionView            view;
    std::int64_t in_q_stride = 0;
    int hidden, q_heads, head_dim, kv_heads, kvd, rel, window, vocab, unpadded, experts, top_k, width;
    float eps, softcap, scale;
    std::uint32_t max_ctx;
    bool mxfp8_kv;
    std::uint32_t max_rows;
    std::vector<LPlan> layers;
    std::vector<VPlan> visits;
    Mat head_mat;
    Weight embed_table;
    const float *f_embed_norm = nullptr, *f_final_query = nullptr, *f_final_norm = nullptr;

    DeviceBuffer states;                    // kMaxStates × [hidden] f32
    DeviceBuffer messages, in_f32, ffn_f32;
    DeviceBuffer in_q;                      // the attention inputs' q8_1 forms, in_q_stride bytes apart
    DeviceBuffer stage;                     // u32 token | i32 position
    DeviceBuffer identity;                  // i32[8] 0..7 (bf16_rows_f32 row ids)
    DeviceBuffer logits_f32, logits_bf16;
    DeviceBuffer arena_backing;
    MemoryArena  arena;

    // Per-visit scratch reused across visits (T=1).
    DeviceBuffer qgr, kv_rows, taps_rows;
    DeviceBuffer q_flat, r_flat, sinks;
    DeviceBuffer attn_q;                    // the attention output's q8_1 form (the output product's input)
    DeviceBuffer raw_attn, raw_ffn;               // controller layers' raw mix planes
    DeviceBuffer ctrl_state, ctrl_fg, ctrl_concat;
    DeviceBuffer attn_f32, gu_f32, mid_bf16;
    DeviceBuffer attn_partial;              // the split attention's per-split partial rows and (m, l)
    int splits_full = 1;                    // a full visit's key splits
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

    bool inputs_ready = false;              // reference Session::inputs_ready

    // ---- multi-row (chunk) route: scratch owned for the executor's life, sized for max_rows ----
    DeviceBuffer chunk_backing;             // the arena's storage
    std::optional<DeviceArena> chunk_ws;    // per-call and per-visit scratch of a prefill call
    DeviceBuffer chunk_rows;                // i32 tokens[max_rows] | positions[max_rows]
    DeviceBuffer chunk_logits;              // bf16 [kHeadRows][unpadded] head batch
    std::vector<std::int32_t> host_rows;    // staging for chunk_rows
    Weight head_tiles;                      // head_mat over whole 128-row tiles (the matrix kernel's)
    bool moe_matrix_ok = true;              // every layer's expert banks have a matrix kernel

    // The DSpark drafter (Config::dspark). The drafter's per-session caches live in the Session.
    struct Spark {
        const DSparkConfig* dc = nullptr;
        std::vector<SparkLayer> layers;
        const float *fuse = nullptr, *context_norm = nullptr, *final_norm = nullptr,
                    *mask_embedding = nullptr, *joint = nullptr, *joint_bias = nullptr,
                    *hidden_out = nullptr, *hidden_out_bias = nullptr;
        const __nv_bfloat16* markov_embed = nullptr;   // [unpadded][rank]
        std::vector<int> tap_after;  // per visit: the stored tap its output is, or -1
        int taps = 0, block = 0;     // taps incl. the final hidden; rows of a draft block
        // The target head folded through the drafter's output: M = head hidden_out (BF16
        // [unpadded][rank]) and c = head hidden_out_bias (FP32 [unpadded]), computed once.
        DeviceBuffer table_m, table_c;
        DeviceBuffer tap_rows;       // a decode step's stored taps [taps - 1][hidden]
        DeviceBuffer inject_q, inject_kv;  // a decode step's context mixes (q8_1) and K/V rows
        DeviceBuffer stage;          // a draft call's i32 tokens | positions | sequences [block]
        DeviceBuffer state, prev, drafts, confidence;
        std::vector<std::int32_t> host;  // staging of stage
    };
    std::unique_ptr<Spark> spark;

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
         cudaStream_t s, std::uint32_t max_context, bool mxfp8, std::uint32_t rows)
        : config(cfg), bound(weights), stream(s), dev(device.device()),
          view(device.execution_view()),
          hidden(int(cfg.hidden_size)), q_heads(int(cfg.num_attention_heads)),
          head_dim(int(cfg.head_dim)), kv_heads(int(cfg.num_key_value_heads)),
          rel(int(cfg.attention.relative_taps)), window(int(cfg.sliding_window)),
          vocab(int(cfg.vocab_size)), unpadded(int(cfg.unpadded_vocab_size)), experts(int(cfg.moe.num_experts)),
          top_k(int(cfg.moe.num_experts_per_tok)), width(int(cfg.moe.intermediate_size)),
          eps(cfg.rms_norm_eps), softcap(cfg.final_logit_softcapping),
          scale(1.0f / std::sqrt(float(cfg.head_dim))), max_ctx(max_context), mxfp8_kv(mxfp8),
          max_rows(rows),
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
        in_q_stride = std::int64_t(ops::gguf::vector_activation_bytes(hidden, 1));
        in_q        = DeviceBuffer(dev, std::size_t(3 * in_q_stride));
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
        attn_q     = DeviceBuffer(dev, ops::gguf::vector_activation_bytes(q_heads * head_dim, 1));
        ctrl_state = DeviceBuffer(dev, std::size_t(3) * cfg.loop.controller_rank * 4 + 256);
        ctrl_fg    = DeviceBuffer(dev, std::size_t(6) * hidden * 4);
        ctrl_concat= DeviceBuffer(dev, std::size_t(3) * 2 * hidden * 4);
        attn_f32   = DeviceBuffer(dev, std::size_t(hidden) * 4);
        gu_f32     = DeviceBuffer(dev, std::size_t(top_k) * 2 * width * 4);
        mid_bf16   = DeviceBuffer(dev, std::size_t(top_k) * width * 2);
        mix_split  = DeviceBuffer(dev, kern::mix_split_floats(1, hidden) * 4);
        // A full visit's decode row splits its keys so that its blocks number about 32 per
        // multiprocessor, at most 512 (the combine's capacity); the kernel uses fewer while the
        // keys are short. A sliding visit's window is short: 16 (donor decode_splits_*).
        splits_full = std::clamp((32 * view.multiprocessor_count() + kv_heads - 1) / kv_heads, 1, 512);
        attn_partial = DeviceBuffer(dev, kern::attention_workspace_floats(
                                             1, q_heads, std::max(splits_full, kSplitsSliding)) * 4);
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
                                &ffn_f32, &in_q, &stage, &logits_f32,
                                &logits_bf16, &qgr, &kv_rows, &taps_rows, &q_flat,
                                &r_flat, &sinks, &attn_q, &ctrl_state, &ctrl_fg,
                                &ctrl_concat, &attn_f32, &gu_f32, &mid_bf16,
                                &route_scratch, &moe_routing, &moe_act_in, &moe_act_mid,
                                &moe_fixed, &mix_split, &attn_partial})
            cudaMemset(b->data(), 0, b->size());

        std::vector<std::int32_t> id(std::max<std::size_t>(8, max_rows));
        for (std::size_t i = 0; i < id.size(); ++i) { id[i] = std::int32_t(i); }
        identity = DeviceBuffer(dev, id.size() * 4);
        cudaMemcpy(identity.data(), id.data(), id.size() * 4, cudaMemcpyHostToDevice);

        graphs_enabled = std::getenv("INK2_NO_GRAPHS") == nullptr &&
                         std::getenv("INK2_EXEC_DEBUG") == nullptr;
        if (s != view.stream()) { graphs_enabled = false; }  // capture requires one stream
        expert_tables.reserve(2 * std::size_t(config.num_hidden_layers));

        build_plans();
        embed_table  = native_weight(find("text/token_embedding").view);
        head_mat     = mat("text/output_head");
        f_embed_norm = f32("text/embedding_norm");
        f_final_query = f32("text/final_residual_query");
        f_final_norm  = f32("text/final_norm");
        st.cur = 0;  // the embedding lands in buffer 0 (reference embed)
        if (config.dspark) { plan_spark(); }
        plan_chunk_space();
        if (spark) { fold_head_into_table(); }
    }

    // The prefill route's scratch. Sizes are the sum of everything one chunk and one visit hold at
    // once (the arena is a stack; this is the pessimistic total, exceeded only by a defect, which
    // the arena reports).
    void plan_chunk_space() {
        const std::size_t T = max_rows, plane = T * hidden, pairs = T * top_k;
        const std::size_t head_n = round_up(std::size_t(unpadded), 128);
        head_tiles   = head_mat.block;
        head_tiles.n = std::int32_t(head_n);
        const std::size_t hb = std::min<std::size_t>(kHeadRows, T);
        std::size_t sum = 0;
        const auto add = [&](std::size_t bytes) { sum += round_up(bytes, 256) + 256; };
        // the call's
        add(std::size_t(kern::kMaxStates) * plane * 4);
        add(4 * plane * 4); add(3 * plane * 4); add(plane * 4);
        add(3 * plane * 2); add(3 * plane * 4); add(plane * 2); add(plane * 4);
        add(plane * 2);                                          // embedding rows
        // a visit's
        const std::size_t rank = config.loop.controller_rank;
        add(3 * T * 2 * hidden * 4); add(3 * T * rank * 4); add(2 * 3 * plane * 4);
        add(T * std::size_t(2 * q_heads * head_dim + q_heads * rel) * 4);
        add(T * 2 * kvd * 4); add(T * q_heads * 4); add(T * 2 * kv_heads * kTaps * 4);
        add(T * q_heads * head_dim * 4); add(T * q_heads * rel * 4); add(T * q_heads * head_dim * 2);
        add(kern::attention_workspace_floats(int(T), q_heads, 1) * 4);
        add(plane * 4);
        add(3 * pairs * 4); add(T * experts * 4);
        add(ops::gguf::moe_routing_bytes(experts, int(pairs)));
        add(pairs * width * 2); add(pairs * 2 * width * 4);
        add(ops::gguf::moe_matrix_activation_bytes(hidden, int(pairs)));
        add(ops::gguf::moe_matrix_activation_bytes(width, int(pairs)));
        add(pairs * hidden * 4);
        if (spark) {
            // a call's drafter injection: the stored taps, the context mixes, their K/V rows
            const DSparkConfig& dc = *spark->dc;
            const std::size_t taps = std::size_t(spark->taps), layer_count = dc.num_hidden_layers;
            add((taps - 1) * plane * 4);
            add(layer_count * plane * 2);
            add(T * 2 * kvd * 4);
            // a draft block's pass over b rows
            const std::size_t b = std::size_t(spark->block), dq = std::size_t(q_heads) * head_dim,
                              w = dc.intermediate_size;
            add(b * hidden * 4); add(ops::gguf::vector_activation_bytes(hidden, int(b)));
            add(b * dq * 4); add(b * 2 * kvd * 4); add(ops::gguf::vector_activation_bytes(int(dq), int(b)));
            add(b * hidden * 4); add(b * 2 * w * 4); add(b * w * 2);
            add(ops::gguf::vector_activation_bytes(int(w), int(b)));
            add(kern::attention_workspace_floats(int(b), q_heads, std::max(splits_full, kSparkSplits)) * 4);
            add(b * hidden * 4); add(b * unpadded * 4);
            add(ops::gguf::vector_activation_bytes(hidden, int(b) - 1));
            add(kern::spark_step_floats(unpadded) * 4);
            add(hidden * 2);
        }
        // the widest projection call (products sharing one activation) and the head batch
        std::size_t project = 0;
        const auto shape = [](const Mat& m) {
            return ops::detail::GgufShape{m.block.qtype, m.block.n, m.block.k};
        };
        const ops::detail::GgufShape head_shape{head_tiles.qtype, head_tiles.n, head_tiles.k};
        const auto widest = [&](std::initializer_list<ops::detail::GgufShape> shapes, int t) {
            const std::vector<ops::detail::GgufShape> v(shapes);
            project = std::max(project, ops::detail::gguf_project_workspace_bytes(v, 1, t));
        };
        for (const LPlan& p : layers) {
            widest({shape(p.query), shape(p.gate), shape(p.relative)}, int(T));
            widest({shape(p.key), shape(p.value)}, int(T));
            widest({shape(p.output)}, int(T));
        }
        widest({head_shape}, int(hb));
        if (spark) {
            for (const SparkLayer& l : spark->layers) {
                widest({shape(l.context_key), shape(l.context_value)}, int(T));
            }
        }
        add(project);
        add(hb * head_n * 4);
        chunk_backing = DeviceBuffer(dev, sum);
        cudaMemset(chunk_backing.data(), 0, chunk_backing.size());
        chunk_ws.emplace(DeviceSpan{chunk_backing.data(), chunk_backing.size()});
        chunk_rows   = DeviceBuffer(dev, 2 * T * 4);
        chunk_logits = DeviceBuffer(dev, hb * std::size_t(unpadded) * 2);
        host_rows.resize(2 * T);
        for (const LPlan& p : layers) {
            moe_matrix_ok = moe_matrix_ok &&
                ops::gguf::moe_matrix_supported(p.gate_up_type, 2 * width, hidden, true) &&
                ops::gguf::moe_matrix_supported(p.down_type, hidden, width, true);
        }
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

    Mat mat(std::string_view name) { return Mat{winput(find(name))}; }

    // The layer's routed experts for the fused decode path: every expert's gate rows are followed
    // by its up rows in one block run, so a single table entry per expert addresses both.
    void build_experts(LPlan& p, const std::string& mp) {
        const std::string ep = mp + "experts/";
        const std::size_t n = config.moe.num_experts;
        std::vector<const void*> gate_up(n), down(n);
        for (std::size_t x = 0; x < n; ++x) {
            const std::string base = ep + std::to_string(x);
            const Mat g{winput(find(base + "/gate"))}, u{winput(find(base + "/up"))},
                      d{winput(find(base + "/down"))};
            if (x == 0) {
                p.gate_up_type      = ops::detail::gguf_type(g.block.qtype);
                p.down_type         = ops::detail::gguf_type(d.block.qtype);
                p.gate_up_row_bytes = block_row_bytes(g.block);
                p.down_row_bytes    = block_row_bytes(d.block);
            }
            if (u.block.qtype != g.block.qtype ||
                ops::detail::gguf_type(g.block.qtype) != p.gate_up_type ||
                ops::detail::gguf_type(d.block.qtype) != p.down_type ||
                block_row_bytes(g.block) != p.gate_up_row_bytes || block_row_bytes(d.block) != p.down_row_bytes ||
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

    // One q8_1 activation of k values at `base` (values then scales).
    [[nodiscard]] static kern::Q8Rows q8_rows(void* base, int k) {
        auto* b = static_cast<std::uint8_t*>(base);
        return {reinterpret_cast<std::int8_t*>(b),
                reinterpret_cast<half2*>(b + ops::gguf::vector_activation_scales_offset(k, 1))};
    }
    // The MoE input's q8_1 rows (the donor's ffn_q), written by the kernel that produces the FFN
    // input from its FP32 row; the head's input after the last visit.
    [[nodiscard]] kern::Q8Rows moe_input_q8() { return q8_rows(moe_act_in.data(), hidden); }
    [[nodiscard]] const void* in_q_at(int i) const {
        return static_cast<const std::uint8_t*>(in_q.data()) + std::size_t(i) * in_q_stride;
    }

    // out = W x for the q8_1 activation xq (one column), FP32, `rows` rows of the matrix (0: all).
    void project(const Mat& m, const void* xq, float* out, int rows = 0) {
        const int n = rows != 0 ? rows : m.block.n;
        ops::gguf::VectorOutput o;
        o.f32           = out;
        o.column_stride = n;
        ops::gguf::vector_product(ops::detail::gguf_type(m.block.qtype), m.block.qdata,
                                  block_row_bytes(m.block), n, m.block.k, xq, 1, o, stream);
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

    // The next attention input mix: raw into the controller plane for controlled visits; normed
    // into the q8_1 and FP32 input planes otherwise.
    kern::MixArgs attention_mix(const LPlan& np, bool ctl) {
        kern::MixArgs m = mix_args(np.query_mix, np.full ? 3 : 1);
        if (ctl) {
            m.raw = static_cast<float*>(raw_attn.data());
            return m;
        }
        if (np.full) {
            m.norm[0] = np.query_norm; m.norm[1] = np.key_norm; m.norm[2] = np.value_norm;
        } else {
            m.norm[0] = m.norm[1] = m.norm[2] = np.input_norm;
        }
        m.out_q     = q8_rows(in_q.data(), hidden);
        m.q8_stride = in_q_stride;
        m.f32       = static_cast<float*>(in_f32.data());
        return m;
    }

    kern::MixArgs ffn_mix(const LPlan& np, bool ctl) {
        kern::MixArgs m = mix_args(np.ffn_residual_query, 1);
        if (ctl) { m.raw = static_cast<float*>(raw_ffn.data()); return m; }
        m.norm[0] = np.ffn_norm;
        m.out_q   = moe_input_q8();
        m.f32     = static_cast<float*>(ffn_f32.data());
        return m;
    }

    kern::MixArgs output_mix() {
        kern::MixArgs m = mix_args(f_final_query, 1);
        m.norm[0] = f_final_norm;
        m.out_q   = moe_input_q8();
        if (spark) { m.f32 = static_cast<float*>(ffn_f32.data()); }  // the drafter's last tap
        return m;
    }

    // The controllers of `count` inputs, as the reference control(): concat the rms-normed
    // x/message, run the low-rank state, apply forget/gain, norm into the outputs.
    void control(std::int32_t count, const float* const x[3], const float* const message[3],
                 const float* const norm[3], const float* const down[3], const float* const gain[3],
                 const float* const forget[3], kern::Q8Rows out_q, std::int64_t q8_stride,
                 float* out_f32) {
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
        ca.out_q = out_q; ca.q8_stride = q8_stride; ca.f32 = out_f32;
        kern::control_apply(ca, stream);
    }

    // ---- The DSpark drafter --------------------------------------------------------------------

    [[nodiscard]] static kern::Q8Rows q8_columns(void* base, int k, int columns) {
        auto* b = static_cast<std::uint8_t*>(base);
        return {reinterpret_cast<std::int8_t*>(b),
                reinterpret_cast<half2*>(b + ops::gguf::vector_activation_scales_offset(k, columns))};
    }

    // out[:, c] = W x_c for `columns` (at most eight) q8_1 columns x: FP32 columns `column_stride`
    // apart from row `row`; `rows` rows of the matrix (0: all).
    void vector_f32(const Mat& m, const void* xq, int columns, float* out, int column_stride,
                    int row = 0, int rows = 0) {
        ops::gguf::VectorOutput o;
        o.f32           = out + row;
        o.column_stride = column_stride;
        ops::gguf::vector_product(ops::detail::gguf_type(m.block.qtype), m.block.qdata,
                                  block_row_bytes(m.block), rows != 0 ? rows : m.block.n,
                                  m.block.k, xq, columns, o, stream);
    }

    void plan_spark() {
        const DSparkConfig& dc = *config.dspark;
        if (int(dc.num_key_value_heads) != kv_heads || int(dc.head_dim) != head_dim ||
            int(dc.num_attention_heads) != q_heads ||
            dc.target_visits.size() > std::size_t(kern::kMaxSparkTaps) ||
            dc.num_hidden_layers + 1 > std::uint32_t(kern::kMaxSparkMixes) ||
            dc.block_size > kVerifyRows) {
            throw std::invalid_argument(
                "inkling2: a drafter geometry outside the target's caches and kernels");
        }
        auto d   = std::make_unique<Spark>();
        d->dc    = &dc;
        d->block = int(dc.block_size);
        d->taps  = int(dc.target_visits.size());
        d->tap_after.assign(visits.size(), -1);
        for (int j = 0; j + 1 < d->taps; ++j) {
            const std::uint32_t v = dc.target_visits[std::size_t(j)];
            // A visit's input is the state the visit before it leaves, unless the visit restarts the
            // core from the prelude's output.
            if (v == 0 || v >= visits.size() || visits[v].restart) {
                throw std::invalid_argument("inkling2: a drafter tap outside the implemented visits");
            }
            d->tap_after[v - 1] = j;
        }
        d->fuse            = f32("dspark/fuse");
        d->context_norm    = f32("dspark/context_norm");
        d->final_norm      = f32("dspark/final_norm");
        d->mask_embedding  = f32("dspark/mask_embedding");
        d->joint           = f32("dspark/joint");
        d->joint_bias      = f32("dspark/joint_bias");
        d->hidden_out      = f32("dspark/hidden_out");
        d->hidden_out_bias = f32("dspark/hidden_out_bias");
        const Tensor embed = parameter_tensor(find("dspark/markov_embed"));
        if (embed.dtype != DType::BF16) {
            throw std::invalid_argument("inkling2: the drafter's Markov embedding must be BF16");
        }
        d->markov_embed = static_cast<const __nv_bfloat16*>(embed.data);
        for (std::uint32_t i = 0; i < dc.num_hidden_layers; ++i) {
            const std::string p = "dspark/layers/" + std::to_string(i) + "/", a = p + "attention/";
            SparkLayer l;
            l.query         = mat(a + "query");
            l.key           = mat(a + "key");
            l.value         = mat(a + "value");
            l.output        = mat(a + "output");
            l.context_key   = mat(a + "context_key");
            l.context_value = mat(a + "context_value");
            l.gate          = mat(p + "mlp/gate");
            l.up            = mat(p + "mlp/up");
            l.down          = mat(p + "mlp/down");
            l.context_norm     = f32(p + "context_norm");
            l.attention_norm   = f32(p + "attention_norm");
            l.ffn_norm         = f32(p + "ffn_norm");
            l.query_norm       = f32(a + "query_norm");
            l.key_norm         = f32(a + "key_norm");
            l.context_key_norm = f32(a + "context_key_norm");
            l.full             = dc.full_attention[i];
            d->layers.push_back(std::move(l));
        }
        const std::size_t rank = dc.markov_rank, q8 = ops::gguf::vector_activation_bytes(hidden, 1);
        d->table_m    = DeviceBuffer(dev, std::size_t(unpadded) * rank * 2);
        d->table_c    = DeviceBuffer(dev, std::size_t(unpadded) * 4);
        d->tap_rows   = DeviceBuffer(dev, std::size_t(d->taps - 1) * hidden * 4);
        d->inject_q   = DeviceBuffer(dev, dc.num_hidden_layers * q8);
        d->inject_kv  = DeviceBuffer(dev, std::size_t(2) * kvd * 4);
        d->stage      = DeviceBuffer(dev, std::size_t(3) * d->block * 4);
        d->state      = DeviceBuffer(dev, rank * 4);
        d->prev       = DeviceBuffer(dev, 4);
        d->drafts     = DeviceBuffer(dev, std::size_t(d->block) * 4);
        d->confidence = DeviceBuffer(dev, std::size_t(d->block) * 4);
        d->host.resize(std::size_t(3) * d->block);
        for (DeviceBuffer* b : {&d->table_m, &d->table_c, &d->tap_rows, &d->inject_q, &d->inject_kv,
                                &d->stage, &d->state, &d->prev, &d->drafts, &d->confidence}) {
            cudaMemset(b->data(), 0, b->size());
        }
        spark = std::move(d);
    }

    // The head's products of the recurrent correction, once: M = head hidden_out and c = head
    // hidden_out_bias, from the head's rows decoded to FP32, in chunks of 1024 rows through
    // transient buffers.
    void fold_head_into_table() {
        Spark& d       = *spark;
        const int rank = int(d.dc->markov_rank), cols = rank + 1, chunk = 1024;
        DeviceBuffer inputs(dev, std::size_t(cols) * hidden * 4), ids(dev, std::size_t(chunk) * 4),
            rows(dev, std::size_t(chunk) * hidden * 4), out(dev, std::size_t(chunk) * cols * 4);
        kern::spark_head_inputs(d.hidden_out, d.hidden_out_bias, hidden, rank,
                                static_cast<float*>(inputs.data()), stream);
        std::vector<std::int32_t> host(chunk);
        for (int first = 0; first < unpadded; first += chunk) {
            const int n = std::min(chunk, unpadded - first);
            for (int i = 0; i < n; ++i) { host[i] = first + i; }
            cudaMemcpyAsync(ids.data(), host.data(), std::size_t(n) * 4, cudaMemcpyHostToDevice, stream);
            ops::gguf::dequantize_rows(ops::detail::gguf_type(head_mat.block.qtype),
                                       head_mat.block.qdata, block_row_bytes(head_mat.block),
                                       head_mat.block.k, static_cast<const std::int32_t*>(ids.data()), n,
                                       static_cast<float*>(rows.data()), hidden, stream);
            kern::gemm_f32(cols, n, hidden, static_cast<const float*>(inputs.data()),
                           static_cast<const float*>(rows.data()), static_cast<float*>(out.data()),
                           stream);
            kern::spark_table(static_cast<const float*>(out.data()), n,
                              static_cast<__nv_bfloat16*>(d.table_m.data()) + std::int64_t(first) * rank,
                              static_cast<float*>(d.table_c.data()) + first, stream);
            cudaStreamSynchronize(stream);  // before the host staging and the transient buffers go
        }
    }

    // The mixes of a call's rows [0, n): taps -> the drafter's context mixes (BF16 rows `out` or q8_1
    // rows `out_q`, layer by layer) and the recurrent head's context rows, into the session.
    void spark_mix_taps(Session& session, const kern::Rows& rows, int n, const float* const* taps,
                        const float* final_tap, __nv_bfloat16* out, kern::Q8Rows out_q,
                        std::int64_t q8_stride) {
        const Spark& d   = *spark;
        const int layers = int(d.layers.size());
        kern::SparkMixArgs ma;
        ma.rows = rows;
        for (int j = 0; j + 1 < d.taps; ++j) { ma.taps[j] = taps[j]; }
        ma.taps[d.taps - 1] = final_tap;
        ma.tap_count        = d.taps;
        ma.fuse             = d.fuse;
        for (int l = 0; l < layers; ++l) { ma.norm[l] = d.layers[l].context_norm; }
        ma.norm[layers]  = d.context_norm;
        ma.context_count = layers;
        ma.hidden        = hidden;
        ma.begin         = 0;
        ma.end           = n;
        ma.ring_begin    = std::max(0, n - kHistory);
        ma.eps           = d.dc->rms_norm_eps;
        ma.out           = out;
        ma.out_q         = out_q;
        ma.q8_stride     = q8_stride;
        ma.ring          = static_cast<float*>(session.store->spark_contexts.data());
        ma.seq_stride    = std::int64_t(kHistory) * hidden;
        ma.slots         = kHistory;
        kern::spark_mix(ma, stream);
    }

    // Layer `l`'s context keys and values of rows [0, n) (FP32 rows `kv`, [K; V] 2 * kvd wide) normed,
    // rotated and stored at the rows' positions in the session's cache.
    void spark_store_context(Session& session, std::size_t l, const kern::Rows& rows, int n, float* kv) {
        const Spark& d = *spark;
        kern::SparkRotateArgs ra;
        ra.rows        = rows;
        ra.x           = kv;
        ra.stride      = 2 * kvd;
        ra.heads       = kv_heads;
        ra.begin       = d.layers[l].full ? 0 : std::max(0, n - int(d.dc->sliding_window));
        ra.end         = n;
        ra.norm        = d.layers[l].context_key_norm;
        ra.eps         = d.dc->rms_norm_eps;
        ra.theta       = d.dc->rope_theta;
        ra.k_cache     = session.store->spark_k[l];
        ra.v_cache     = session.store->spark_v[l];
        ra.head_stride = session.store->spark_head_stride[l];
        ra.seq_stride  = ra.head_stride * kv_heads;
        ra.ring        = session.store->spark_ring[l];
        kern::spark_rotate(ra, stream);
    }

    // After a decode step: its row's taps (stored by the visits, the final hidden in ffn_f32) into the
    // drafter's context keys and values and the head's context.
    void spark_inject_row(Session& session, const kern::Rows& rows) {
        Spark& d                     = *spark;
        const int layers             = int(d.layers.size());
        const std::int64_t q8_stride = std::int64_t(ops::gguf::vector_activation_bytes(hidden, 1));
        const float* taps[kern::kMaxSparkTaps] = {};
        for (int j = 0; j + 1 < d.taps; ++j) {
            taps[j] = static_cast<const float*>(d.tap_rows.data()) + std::size_t(j) * hidden;
        }
        spark_mix_taps(session, rows, 1, taps, static_cast<const float*>(ffn_f32.data()), nullptr,
                       q8_rows(d.inject_q.data(), hidden), q8_stride);
        auto* kv = static_cast<float*>(d.inject_kv.data());
        for (int l = 0; l < layers; ++l) {
            const void* x =
                static_cast<const std::uint8_t*>(d.inject_q.data()) + std::size_t(l) * q8_stride;
            vector_f32(d.layers[l].context_key, x, 1, kv, 2 * kvd, 0);
            vector_f32(d.layers[l].context_value, x, 1, kv, 2 * kvd, kvd);
            spark_store_context(session, std::size_t(l), rows, 1, kv);
        }
    }

    // One draft block over the staged rows (the anchor, then masks, at the next positions): the
    // drafter's layers over the context and the block (every row seeing the anchor's window and the
    // whole block), the final norm, the head's products of rows 1..k, then k steps of the recurrent
    // head.
    void spark_pass(Session& session, int k) {
        Spark& d               = *spark;
        const DSparkConfig& dc = *d.dc;
        const int b = d.block, q = q_heads * head_dim, w = int(dc.intermediate_size);
        const float deps = dc.rms_norm_eps;
        auto scope       = chunk_ws->scope();
        auto* tokens     = static_cast<std::int32_t*>(d.stage.data());
        auto* positions  = tokens + b;
        auto* sequences  = positions + b;
        float* h         = ws_f32(std::size_t(b) * hidden);
        {
            const Tensor ids(tokens, dev, DType::I32, {1});
            __nv_bfloat16* emb_data = ws_bf16(hidden);
            Tensor emb(emb_data, dev, DType::BF16, {hidden, 1});
            ops::embedding(ids, embed_table, emb, view);
            row_to_f32(emb_data, hidden, h, hidden);
            kern::rms_norm(h, f_embed_norm, hidden, 1, eps, nullptr, stream, {}, h);
        }
        for (int i = 1; i < b; ++i) {
            cudaMemcpyAsync(h + std::int64_t(i) * hidden, d.mask_embedding, std::size_t(hidden) * 4,
                            cudaMemcpyDeviceToDevice, stream);
        }
        kern::Rows rows;
        rows.positions = positions;
        rows.sequences = sequences;
        rows.tokens    = b;
        void* x_base          = chunk_ws->alloc_bytes(ops::gguf::vector_activation_bytes(hidden, b)).data;
        const kern::Q8Rows x  = q8_columns(x_base, hidden, b);
        float* qv             = ws_f32(std::size_t(b) * q);
        float* kv             = ws_f32(std::size_t(b) * 2 * kvd);
        void* attn_base       = chunk_ws->alloc_bytes(ops::gguf::vector_activation_bytes(q, b)).data;
        const kern::Q8Rows attn = q8_columns(attn_base, q, b);
        float* y              = ws_f32(std::size_t(b) * hidden);
        float* gu             = ws_f32(std::size_t(b) * 2 * w);
        __nv_bfloat16* mid    = ws_bf16(std::size_t(b) * w);
        void* act             = chunk_ws->alloc_bytes(ops::gguf::vector_activation_bytes(w, b)).data;
        float* partial        = ws_f32(kern::attention_workspace_floats(
            b, q_heads, std::max(splits_full, kSparkSplits)));
        for (std::size_t l = 0; l < d.layers.size(); ++l) {
            const SparkLayer& sl = d.layers[l];
            kern::rms_norm(h, sl.attention_norm, hidden, b, deps, nullptr, stream, x);
            vector_f32(sl.query, x_base, b, qv, q);
            vector_f32(sl.key, x_base, b, kv, 2 * kvd, 0);
            vector_f32(sl.value, x_base, b, kv, 2 * kvd, kvd);
            kern::SparkRotateArgs ra;
            ra.rows   = rows;
            ra.x      = qv;
            ra.stride = q;
            ra.heads  = q_heads;
            ra.end    = b;
            ra.norm   = sl.query_norm;
            ra.eps    = deps;
            ra.theta  = dc.rope_theta;
            kern::spark_rotate(ra, stream);
            ra.x           = kv;
            ra.stride      = 2 * kvd;
            ra.heads       = kv_heads;
            ra.norm        = sl.key_norm;
            ra.k_cache     = session.store->spark_k[l];
            ra.v_cache     = session.store->spark_v[l];
            ra.head_stride = session.store->spark_head_stride[l];
            ra.seq_stride  = ra.head_stride * kv_heads;
            ra.ring        = session.store->spark_ring[l];
            kern::spark_rotate(ra, stream);
            kern::AttentionArgs aa;
            aa.rows        = rows;
            aa.q           = qv;
            aa.k_cache     = session.store->spark_k[l];
            aa.v_cache     = session.store->spark_v[l];
            aa.head_stride = session.store->spark_head_stride[l];
            aa.seq_stride  = aa.head_stride * kv_heads;
            aa.ring        = session.store->spark_ring[l];
            aa.window      = sl.full ? 0 : int(dc.sliding_window) + b;
            aa.query_heads = q_heads;
            aa.kv_heads    = kv_heads;
            aa.scale       = scale;
            aa.splits      = sl.full ? splits_full : kSparkSplits;
            aa.uniform     = true;
            aa.partial     = partial;
            aa.out_q       = attn;
            kern::attention(aa, stream);
            vector_f32(sl.output, attn_base, b, y, hidden);
            kern::add_rows(h, y, hidden, hidden, b, stream);
            kern::rms_norm(h, sl.ffn_norm, hidden, b, deps, nullptr, stream, x);
            vector_f32(sl.gate, x_base, b, gu, 2 * w, 0);
            vector_f32(sl.up, x_base, b, gu, 2 * w, w);
            kern::silu_mul(gu, w, b, mid, stream);
            ops::gguf::quantize_vector_activation(mid, w, b, nullptr, act, stream);
            vector_f32(sl.down, act, b, y, hidden);
            kern::add_rows(h, y, hidden, hidden, b, stream);
        }
        float* final_rows = ws_f32(std::size_t(b) * hidden);
        kern::rms_norm(h, d.final_norm, hidden, b, deps, nullptr, stream, {}, final_rows);
        // The head's products of the rows the k steps read (1..k), into their rows of `base`.
        float* base        = ws_f32(std::size_t(b) * unpadded);
        void* head_in_base = chunk_ws->alloc_bytes(ops::gguf::vector_activation_bytes(hidden, b - 1)).data;
        kern::rms_norm(h + hidden, d.final_norm, hidden, k, deps, nullptr, stream,
                       q8_columns(head_in_base, hidden, k));
        vector_f32(head_mat, head_in_base, k, base + unpadded, unpadded, 0, unpadded);
        float* scratch = ws_f32(kern::spark_step_floats(unpadded));
        cudaMemsetAsync(d.state.data(), 0, d.state.size(), stream);
        cudaMemcpyAsync(d.prev.data(), tokens, 4, cudaMemcpyDeviceToDevice, stream);
        kern::SparkStepArgs sa;
        sa.weight       = d.joint;
        sa.bias         = d.joint_bias;
        sa.embed        = d.markov_embed;
        sa.hidden       = final_rows;
        sa.ring         = static_cast<const float*>(session.store->spark_contexts.data());
        sa.seq_stride   = std::int64_t(kHistory) * hidden;
        sa.slots        = kHistory;
        sa.positions    = positions;
        sa.sequences    = sequences;
        sa.base         = base;
        sa.vocab_stride = unpadded;
        sa.m            = static_cast<const __nv_bfloat16*>(d.table_m.data());
        sa.c            = static_cast<const float*>(d.table_c.data());
        sa.vocab        = unpadded;
        sa.hidden_size  = hidden;
        sa.cap          = softcap;
        sa.state        = static_cast<float*>(d.state.data());
        sa.prev         = static_cast<std::int32_t*>(d.prev.data());
        sa.drafts       = static_cast<std::int32_t*>(d.drafts.data());
        sa.confidence   = static_cast<float*>(d.confidence.data());
        sa.joint        = scratch;
        sa.logits       = scratch + 3 * dc.markov_rank;
        sa.partials     = sa.logits + unpadded;
        for (int i = 1; i <= k; ++i) {
            sa.row = i;
            kern::spark_step(sa, stream);
        }
    }

    void visit(Session& session, std::size_t v, const kern::Rows& rows);

    // ---- multi-row (chunk) route -------------------------------------------------------------

    // One prefill chunk: its rows and the buffers that live across its visits (activations are
    // token-major planes of `plane` elements; projection inputs BF16 rows).
    struct Chunk {
        int t = 0, first = 0;
        std::int64_t plane = 0;
        std::array<float*, kern::kMaxStates> state{};
        float *messages = nullptr, *raw_attn = nullptr, *raw_ffn = nullptr, *in_f32 = nullptr,
              *ffn_f32 = nullptr;
        __nv_bfloat16 *in_bf16 = nullptr, *ffn_bf16 = nullptr;
        kern::Rows rows;
    };

    [[nodiscard]] float* ws_f32(std::size_t n) {
        return static_cast<float*>(chunk_ws->alloc_bytes(n * 4).data);
    }
    [[nodiscard]] __nv_bfloat16* ws_bf16(std::size_t n) {
        return static_cast<__nv_bfloat16*>(chunk_ws->alloc_bytes(n * 2).data);
    }

    // Products of one BF16 activation x [k, t], one quantization of x for all of them.
    void project_rows(const __nv_bfloat16* x, int k, int t,
                      std::initializer_list<ops::detail::GgufProduct> products) {
        const std::vector<ops::detail::GgufProduct> list(products);
        ops::detail::gguf_project(Tensor(const_cast<__nv_bfloat16*>(x), dev, DType::BF16, {k, t}),
                                  list, *chunk_ws, stream);
    }
    [[nodiscard]] static ops::detail::GgufProduct plane_product(const Weight& w, float* out,
                                                                int plane_rows, int row = 0) {
        ops::detail::GgufProduct p;
        p.weight   = &w;
        p.f32      = out;
        p.f32_rows = plane_rows;
        p.row      = row;
        return p;
    }

    kern::MixArgs mix_args_c(const Chunk& c, const float* queries, int query_count) {
        kern::MixArgs m;
        int n = 0;
        for (int b : st.blocks) { m.states[n++] = c.state[b]; }
        m.states[n++]  = c.state[st.cur];
        m.count        = n;
        m.queries      = queries;
        m.query_count  = query_count;
        m.tokens       = c.t;
        m.hidden       = hidden;
        m.eps          = eps;
        m.query_stride = c.plane;
        return m;
    }
    kern::MixArgs attention_mix_c(const Chunk& c, const LPlan& np, bool ctl) {
        kern::MixArgs m = mix_args_c(c, np.query_mix, np.full ? 3 : 1);
        if (ctl) { m.raw = c.raw_attn; return m; }
        if (np.full) {
            m.norm[0] = np.query_norm; m.norm[1] = np.key_norm; m.norm[2] = np.value_norm;
        } else {
            m.norm[0] = m.norm[1] = m.norm[2] = np.input_norm;
        }
        m.out = c.in_bf16;
        m.f32 = c.in_f32;
        return m;
    }
    kern::MixArgs ffn_mix_c(const Chunk& c, const LPlan& np, bool ctl) {
        kern::MixArgs m = mix_args_c(c, np.ffn_residual_query, 1);
        if (ctl) { m.raw = c.raw_ffn; return m; }
        m.norm[0] = np.ffn_norm;
        m.out     = c.ffn_bf16;
        m.f32     = c.ffn_f32;
        return m;
    }
    kern::MixArgs output_mix_c(const Chunk& c) {
        kern::MixArgs m = mix_args_c(c, f_final_query, 1);
        m.norm[0] = f_final_norm;
        m.out     = c.ffn_bf16;
        if (spark) { m.f32 = c.ffn_f32; }  // the drafter's last tap
        return m;
    }

    // control() over the chunk's rows: outputs normed into BF16 rows and FP32 rows.
    void control_c(const Chunk& c, int count, const float* const x[3], const float* const message[3],
                   const float* const norm[3], const float* const down[3], const float* const gain[3],
                   const float* const forget[3], __nv_bfloat16* out_bf16, float* out_f32) {
        auto scope     = chunk_ws->scope();
        const int rank = int(config.loop.controller_rank), t = c.t;
        float* concat  = ws_f32(std::size_t(count) * t * 2 * hidden);
        float* state   = ws_f32(std::size_t(count) * t * rank);
        float* forgets = ws_f32(std::size_t(count) * c.plane);
        float* gains   = ws_f32(std::size_t(count) * c.plane);
        kern::ControlInputs ci;
        kern::ControlApply ca;
        kern::GemvBatch down_b, up_b;
        for (int i = 0; i < count; ++i) {
            ci.x[i] = ca.x[i] = x[i];
            ci.message[i] = ca.message[i] = message[i];
            float* f = forgets + std::size_t(i) * c.plane;
            float* g = gains + std::size_t(i) * c.plane;
            ca.forget[i] = f;
            ca.gain[i]   = g;
            ca.norm[i]   = norm[i];
            float* h        = state + std::size_t(i) * t * rank;
            down_b.w[i]     = down[i];
            down_b.x[i]     = concat + std::size_t(i) * t * 2 * hidden;
            down_b.out[i]   = h;
            up_b.w[2 * i]       = forget[i];
            up_b.x[2 * i]       = h;
            up_b.out[2 * i]     = f;
            up_b.w[2 * i + 1]   = gain[i];
            up_b.x[2 * i + 1]   = h;
            up_b.out[2 * i + 1] = g;
        }
        ci.count = ca.count = count;
        ci.tokens = ca.tokens = t;
        ci.hidden = ca.hidden = hidden;
        ci.concat = concat;
        kern::control_inputs(ci, stream);
        down_b.count = count;
        up_b.count   = 2 * count;
        kern::gemm_f32_batch(rank, t, 2 * hidden, down_b, stream);
        kern::gemm_f32_batch(hidden, t, rank, up_b, stream);
        ca.eps          = eps;
        ca.query_stride = c.plane;
        ca.out          = out_bf16;
        ca.f32          = out_f32;
        kern::control_apply(ca, stream);
    }

    void visit_chunk(Session& session, std::size_t v, Chunk& c);
    void experts_chunk(const LPlan& p, const Chunk& c, kern::ResidualArgs& ra);
    void head_chunk(const Chunk& c, int from, std::size_t base_row, bool last_chunk,
                    const LogitSink& sink);
    void spark_inject_chunk(Session& session, const Chunk& c, const float* taps);
    void run_chunk(Session& session, std::span<const std::uint32_t> tokens, std::int64_t first,
                   std::size_t logits_from, std::size_t base_row, bool last_chunk,
                   const LogitSink& sink);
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
        kern::rms_norm(S + std::size_t(st.cur) * hidden, p.input_norm, hidden, 1, eps, nullptr,
                       stream, q8_rows(in_q.data(), hidden), static_cast<float*>(in_f32.data()));
    } else if (!inputs_ready) {
        kern::mix(attention_mix(p, ctl), stream);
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
                q8_rows(in_q.data(), hidden), in_q_stride, static_cast<float*>(in_f32.data()));
        distinct = 3;
    }
    const int ki = distinct == 3 ? 1 : 0;
    const int vi = distinct == 3 ? 2 : 0;

    auto scope = arena.scope();
    float* qgr  = static_cast<float*>(this->qgr.data());
    float* kvr  = static_cast<float*>(kv_rows.data());
    float* taps = static_cast<float*>(taps_rows.data());

    // 5. Projections into the packed row buffers: the q8_1 inputs are quantized once by the mix that
    // produces them and shared by every product reading them; the vector kernels write FP32.
    {
        project(p.query,    in_q_at(0),  qgr);
        project(p.gate,     in_q_at(0),  qgr + q_heads * head_dim);
        project(p.relative, in_q_at(0),  qgr + 2 * q_heads * head_dim);
        project(p.key,      in_q_at(ki), kvr);
        project(p.value,    in_q_at(vi), kvr + kvd);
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
    aa.splits  = p.full ? splits_full : kSplitsSliding;
    aa.partial = static_cast<float*>(attn_partial.data());
    aa.gate   = qgr + q_heads * head_dim; aa.gate_stride = p.query_rows;
    aa.out_q  = q8_rows(attn_q.data(), q_heads * head_dim);
    kern::attention(aa, stream);

    // 9. Output projection; the residual update with the fused FFN mix.
    {
        // (the product y lands in ffn-site order after conv; residual reads f32 rows)
        float* yf = static_cast<float*>(attn_f32.data());
        project(p.output, attn_q.data(), yf);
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
        control(1, xf, msg, nm, dn, gn, fk, moe_input_q8(), 0, static_cast<float*>(ffn_f32.data()));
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
        } else if (v + 1 < visits.size() && !visits[v + 1].restart && visits[v + 1].layer > 0) {
            const bool next_ctl = visits[v + 1].control;
            ra.mix = attention_mix(layers[visits[v + 1].layer], next_ctl);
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

// ---- multi-row (chunk) route ------------------------------------------------------------------
//
// The same 18 steps as visit(), over the rows of one prompt chunk (rows.chunk: physical position
// first + t). Differences: activations are BF16 rows through the matrix routes (mmq, moe_matrix),
// K/V write straight into the session's rings (window + max_rows slots, so no staging copy), and a
// chunk keeps only its last kConvBack rows of convolution history, after the chunk's own kernels
// have read the ring.

void Executor::Impl::visit_chunk(Session& session, std::size_t v, Chunk& c) {
    const VPlan& vp = visits[v];
    const LPlan& p  = layers[vp.layer];
    const bool ctl  = vp.control;
    const int t     = c.t;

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

    // 2. Messages of the previous pass's states (loop layers).
    if (ctl) {
        kern::MixArgs m;
        int n = 0;
        for (int b : st.bank) { m.states[n++] = c.state[b]; }
        m.states[n++]  = c.state[st.bank_last];
        m.count        = n;
        m.queries      = p.loop_queries;
        m.query_count  = 4;
        m.tokens       = t;
        m.hidden       = hidden;
        m.eps          = eps;
        m.query_stride = c.plane;
        m.raw          = c.messages;
        kern::mix(m, stream);
    }

    // 3. Attention input.
    if (vp.layer == 0) {
        kern::rms_norm(c.state[st.cur], p.input_norm, hidden, t, eps, c.in_bf16, stream, {},
                       c.in_f32);
    } else if (!inputs_ready) {
        kern::mix(attention_mix_c(c, p, ctl), stream);
    }
    inputs_ready = false;

    // 4. Controller on the attention input.
    int distinct = p.full ? 3 : 1;
    if (ctl) {
        const float* xf[3]; const float* msg[3]; const float* nm[3];
        const float* qkv_norm[3] = {p.query_norm, p.key_norm, p.value_norm};
        for (int i = 0; i < 3; ++i) {
            xf[i]  = p.full ? c.raw_attn + std::size_t(i) * c.plane : c.raw_attn;
            msg[i] = c.messages + std::size_t(i) * c.plane;
            nm[i]  = p.full ? qkv_norm[i] : p.input_norm;
        }
        control_c(c, 3, xf, msg, nm, p.ctrl_down.data(), p.ctrl_gain.data(), p.ctrl_forget.data(),
                  c.in_bf16, c.in_f32);
        distinct = 3;
    }
    const int ki = distinct == 3 ? 1 : 0;
    const int vi = distinct == 3 ? 2 : 0;
    const auto in_bf16 = [&](int i) { return c.in_bf16 + std::size_t(i) * c.plane; };
    const auto in_f32  = [&](int i) { return c.in_f32 + std::size_t(i) * c.plane; };

    auto scope = chunk_ws->scope();

    // 5. Projections. Sinks and taps are direct FP32 tensors: the donor's gemm_f32, not a GGUF read.
    const int q_floats = q_heads * head_dim, tap_columns = 2 * kv_heads * kTaps;
    float* qgr  = ws_f32(std::size_t(t) * p.query_rows);
    float* kvr  = ws_f32(std::size_t(t) * 2 * kvd);
    float* sink = ws_f32(std::size_t(t) * q_heads);
    float* taps = p.key_taps ? ws_f32(std::size_t(t) * tap_columns) : nullptr;
    project_rows(in_bf16(0), hidden, t,
                 {plane_product(p.query.block, qgr, p.query_rows),
                  plane_product(p.gate.block, qgr, p.query_rows, q_floats),
                  plane_product(p.relative.block, qgr, p.query_rows, 2 * q_floats)});
    if (ki == vi) {
        project_rows(in_bf16(ki), hidden, t,
                     {plane_product(p.key.block, kvr, 2 * kvd),
                      plane_product(p.value.block, kvr, 2 * kvd, kvd)});
    } else {
        project_rows(in_bf16(ki), hidden, t, {plane_product(p.key.block, kvr, 2 * kvd)});
        project_rows(in_bf16(vi), hidden, t, {plane_product(p.value.block, kvr, 2 * kvd, kvd)});
    }
    kern::gemm_f32(q_heads, t, hidden, p.sink, in_f32(0), sink, stream);
    if (taps) {
        kern::gemm_f32(kv_heads * kTaps, t, hidden, p.key_taps, in_f32(ki), taps, stream, 0,
                       tap_columns);
        kern::gemm_f32(kv_heads * kTaps, t, hidden, p.value_taps, in_f32(vi), taps + kv_heads * kTaps,
                       stream, 0, tap_columns);
    }

    // 6. Q and the relative feature.
    float* q_flat = ws_f32(std::size_t(t) * q_floats);
    float* r_flat = ws_f32(std::size_t(t) * q_heads * rel);
    {
        kern::QueryArgs qa;
        qa.qgr = qgr; qa.stride = p.query_rows; qa.relative_column = 2 * q_floats;
        qa.tokens = t; qa.heads = q_heads;
        qa.query_clip = p.query_clip; qa.relative_clip = p.relative_clip;
        qa.qk_clip = config.attention.qk_clip; qa.rel_clip = config.attention.relative_clip;
        qa.log_scale = p.full;
        qa.alpha = config.attention.log_scale_alpha; qa.floor = config.attention.log_scale_floor;
        qa.positions = c.rows.positions;
        qa.q_out = q_flat;
        qa.r_out = r_flat;
        kern::query_post(qa, stream);
    }

    // 7. K/V: convolutions (+ taps on full layers), clip/norm, into the rings; then the history.
    const std::size_t pi = v;
    const bool mx_plane = !session.store->kq.empty() &&
                          session.store->kq[pi].coding == kv128::KvCoding::Mxfp8;
    {
        kern::KvArgs ka;
        ka.rows      = c.rows;
        ka.kv        = kvr; ka.kv_stride = 2 * kvd;
        ka.k_taps    = taps;
        ka.v_taps    = taps ? taps + kv_heads * kTaps : nullptr;
        ka.taps_stride = tap_columns;
        ka.k_conv = p.key_conv; ka.v_conv = p.value_conv;
        ka.k_history = site(session, pi, 0);
        ka.v_history = site(session, pi, 1);
        ka.keep      = false;  // a chunk keeps its last rows after its kernels, below
        ka.kv_heads  = kv_heads;
        ka.qk_clip   = config.attention.qk_clip; ka.eps = eps;
        ka.k_cache = session.store->kp[pi];
        ka.v_cache = session.store->vp[pi];
        ka.head_stride = session.store->head_stride[pi];
        ka.ring = session.store->ring[pi];
        if (mx_plane) { ka.k_plane = session.store->kq[pi]; ka.v_plane = session.store->vq[pi]; }
        kern::kv_post(ka, stream);
    }
    const int keep_begin = std::max(0, t - kConvBack);
    kern::keep_history(kvr, 2 * kvd, kvd, c.rows.positions, keep_begin, t, site(session, pi, 0), 0,
                       stream);
    kern::keep_history(kvr + kvd, 2 * kvd, kvd, c.rows.positions, keep_begin, t,
                       site(session, pi, 1), 0, stream);

    // 8. Attention: every row of the chunk against the keys it sees, one pass.
    __nv_bfloat16* attn = ws_bf16(std::size_t(t) * q_floats);
    {
        kern::AttentionArgs aa;
        aa.rows        = c.rows;
        aa.q = q_flat; aa.r = r_flat;
        aa.sinks       = sink;
        aa.sink_stride = q_heads;
        aa.table       = p.distances;
        aa.extent      = p.full ? int(config.attention.relative_extent) : window;
        aa.k_cache     = session.store->kp[pi];
        aa.v_cache     = session.store->vp[pi];
        aa.head_stride = session.store->head_stride[pi];
        aa.k_plane = mx_plane ? session.store->kq[pi] : f16_plane(aa.k_cache, aa.head_stride);
        aa.v_plane = mx_plane ? session.store->vq[pi] : f16_plane(aa.v_cache, aa.head_stride);
        aa.ring        = session.store->ring[pi];
        aa.window      = p.full ? 0 : window;
        aa.query_heads = q_heads; aa.kv_heads = kv_heads;
        aa.scale       = scale;
        aa.splits      = 1;
        // A chunk far enough into a full visit runs the far field of its keys on tensor cores.
        if (p.full && c.first > int(config.attention.relative_extent)) {
            aa.far = ws_f32(kern::attention_workspace_floats(t, q_heads, 1));
        }
        aa.gate        = qgr + q_floats; aa.gate_stride = p.query_rows;
        aa.out         = attn;
        kern::attention(aa, stream);
    }

    // 9. Output projection; the residual update with the FFN mix.
    float* y = ws_f32(std::size_t(c.plane));
    project_rows(attn, q_floats, t, {plane_product(p.output.block, y, hidden)});
    if (vp.start) {
        st.blocks.push_back(st.cur);
        st.cur = st.acquire();
    }
    {
        kern::ResidualArgs ra;
        ra.rows    = c.rows;
        ra.y       = y;
        ra.conv    = p.output_conv;
        ra.history = site(session, pi, 2);
        ra.keep    = false;
        ra.start   = vp.start;
        ra.cur     = c.state[st.cur];
        ra.hidden  = hidden;
        ra.mix     = ffn_mix_c(c, p, ctl);
        kern::residual(ra, stream);
        kern::keep_products(ra, keep_begin, t, stream);
    }

    // 10. FFN-side controller (loop layers).
    if (ctl) {
        const float* xf[1]  = {c.raw_ffn};
        const float* msg[1] = {c.messages + std::size_t(3) * c.plane};
        const float* nm[1]  = {p.ffn_norm};
        const float* dn[1]  = {p.ffn_down};
        const float* gn[1]  = {p.ffn_gain};
        const float* fk[1]  = {p.ffn_forget};
        control_c(c, 1, xf, msg, nm, dn, gn, fk, c.ffn_bf16, c.ffn_f32);
    }

    // 11-12. Routed experts, their residual update and the next visit's mix (or the output mix).
    {
        kern::ResidualArgs ra;
        ra.rows    = c.rows;
        ra.conv    = p.ffn_conv;
        ra.history = site(session, pi, 3);
        ra.keep    = false;
        ra.cur     = c.state[st.cur];
        ra.hidden  = hidden;
        experts_chunk(p, c, ra);
        const bool last = v + 1 == visits.size();
        if (last) {
            ra.mix = output_mix_c(c);
        } else if (!visits[v + 1].restart && visits[v + 1].layer > 0) {
            ra.mix = attention_mix_c(c, layers[visits[v + 1].layer], visits[v + 1].control);
            inputs_ready = true;
        }
        kern::residual(ra, stream);
        kern::keep_products(ra, keep_begin, t, stream);
    }
}

// The routed experts of the chunk: router, route, then the matrix kernel over the pairs grouped by
// expert; the product lands where the residual update `ra` reads it (per-pair rows, weighted there).
void Executor::Impl::experts_chunk(const LPlan& p, const Chunk& c, kern::ResidualArgs& ra) {
    const int t = c.t, pairs = t * top_k;
    auto* ids = static_cast<std::int32_t*>(chunk_ws->alloc_bytes(std::size_t(pairs) * 4).data);
    float* rw = ws_f32(std::size_t(pairs));
    float* ps = ws_f32(std::size_t(pairs));
    float* rl = ws_f32(std::size_t(t) * experts);
    kern::gemm_f32(experts, t, hidden, p.router, c.ffn_f32, rl, stream);
    kern::RouteArgs rt;
    rt.x = c.ffn_f32; rt.hidden = hidden; rt.tokens = t;
    rt.router = p.router; rt.bias = p.router_bias;
    rt.experts = experts; rt.top_k = top_k; rt.scale = config.moe.router_scale;
    rt.logits = rl; rt.ids = ids; rt.weights = rw; rt.pair_scale = ps;
    rt.gate_up_scale = p.gate_up_scale; rt.down_scale = p.down_scale;
    kern::route(rt, stream);
    void* routing_space = chunk_ws->alloc_bytes(ops::gguf::moe_routing_bytes(experts, pairs)).data;
    const ops::gguf::MoeRouting routing =
        ops::gguf::moe_sort_routes(ids, pairs, experts, routing_space, stream);
    const int max_active = std::min(pairs, experts);
    const ops::gguf::MoeTable gate_up{p.gate_up_tab, p.gate_up_row_bytes, 2 * width, hidden,
                                      p.gate_up_aligned16};
    const ops::gguf::MoeTable down{p.down_tab, p.down_row_bytes, hidden, width, p.down_aligned16};
    __nv_bfloat16* middle = ws_bf16(std::size_t(pairs) * width);
    float* gu             = ws_f32(std::size_t(pairs) * 2 * width);
    void* act = chunk_ws->alloc_bytes(ops::gguf::moe_matrix_activation_bytes(hidden, pairs)).data;
    ops::gguf::quantize_moe_matrix_activation(p.gate_up_type, c.ffn_bf16, hidden, routing, pairs,
                                              top_k, act, stream);
    ops::gguf::moe_matrix_product(p.gate_up_type, gate_up, routing, max_active, pairs, true, act, gu,
                                  stream);
    kern::situ_rows(gu, 2 * width, pairs, width, ps, config.moe.situ_beta,
                    config.moe.situ_linear_beta, middle, stream);
    void* act2 = chunk_ws->alloc_bytes(ops::gguf::moe_matrix_activation_bytes(width, pairs)).data;
    ops::gguf::quantize_moe_matrix_activation(p.down_type, middle, width, routing, pairs, 1, act2,
                                              stream);
    float* rows = ws_f32(std::size_t(pairs) * hidden);
    ops::gguf::moe_matrix_product(p.down_type, down, routing, max_active, pairs, true, act2, rows,
                                  stream);
    ra.moe_rows    = rows;
    ra.moe_weights = rw;
    ra.top_k       = top_k;
}

// The head of the chunk's final-normed BF16 rows [from, t) in kHeadRows passes. `base_row` is the
// chunk's first row within the prefill call's tokens.
void Executor::Impl::head_chunk(const Chunk& c, int from, std::size_t base_row, bool last_chunk,
                                const LogitSink& sink) {
    const int head_n = head_tiles.n;
    for (int at = from; at < c.t; at += kHeadRows) {
        const int n  = std::min(kHeadRows, c.t - at);
        auto scope   = chunk_ws->scope();
        float* plane = ws_f32(std::size_t(n) * head_n);
        ops::detail::GgufProduct product;
        product.weight   = &head_tiles;
        product.f32      = plane;
        product.f32_rows = head_n;
        project_rows(c.ffn_bf16 + std::size_t(at) * hidden, hidden, n, {product});
        auto* out = static_cast<__nv_bfloat16*>(chunk_logits.data());
        kern::softcap_bf16(plane, head_n, out, unpadded, unpadded, n, softcap, stream);
        if (last_chunk && at + n == c.t) {  // the call's last row is also the decode path's logits()
            cudaMemcpyAsync(logits_bf16.data(), out + std::size_t(n - 1) * unpadded,
                            std::size_t(unpadded) * 2, cudaMemcpyDeviceToDevice, stream);
        }
        if (sink) {
            cudaStreamSynchronize(stream);
            sink(base_row + std::size_t(at), std::size_t(n), out);
        }
    }
}

// The drafter's caches from a chunk's taps (the stored ones in `taps`, the final hidden in
// c.ffn_f32): every row's context keys and values, and the head's context of the last rows.
void Executor::Impl::spark_inject_chunk(Session& session, const Chunk& c, const float* taps) {
    const Spark& d   = *spark;
    const int n      = c.t, layers = int(d.layers.size());
    auto scope       = chunk_ws->scope();
    __nv_bfloat16* xb = ws_bf16(std::size_t(layers) * c.plane);
    const float* rows_of_tap[kern::kMaxSparkTaps] = {};
    for (int j = 0; j + 1 < d.taps; ++j) { rows_of_tap[j] = taps + std::size_t(j) * c.plane; }
    spark_mix_taps(session, c.rows, n, rows_of_tap, c.ffn_f32, xb, {}, 0);
    float* kv = ws_f32(std::size_t(n) * 2 * kvd);
    for (int l = 0; l < layers; ++l) {
        project_rows(xb + std::size_t(l) * c.plane, hidden, n,
                     {plane_product(d.layers[l].context_key.block, kv, 2 * kvd),
                      plane_product(d.layers[l].context_value.block, kv, 2 * kvd, kvd)});
        spark_store_context(session, std::size_t(l), c.rows, n, kv);
    }
}

void Executor::Impl::run_chunk(Session& session, std::span<const std::uint32_t> tokens,
                               std::int64_t first, std::size_t logits_from, std::size_t base_row,
                               bool last_chunk, const LogitSink& sink) {
    const int t = int(tokens.size());
    auto scope  = chunk_ws->scope();
    st          = StateBook{};
    st.cur      = 0;
    inputs_ready = false;

    for (int i = 0; i < t; ++i) {
        host_rows[i]            = std::int32_t(tokens[i]);
        host_rows[max_rows + i] = std::int32_t(first + i);
    }
    auto* d_tokens    = static_cast<std::int32_t*>(chunk_rows.data());
    auto* d_positions = d_tokens + max_rows;
    cudaMemcpyAsync(d_tokens, host_rows.data(), std::size_t(t) * 4, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_positions, host_rows.data() + max_rows, std::size_t(t) * 4,
                    cudaMemcpyHostToDevice, stream);

    Chunk c;
    c.t     = t;
    c.first = int(first);
    c.plane = std::int64_t(t) * hidden;
    for (auto& s : c.state) { s = ws_f32(std::size_t(c.plane)); }
    c.messages = ws_f32(std::size_t(4) * c.plane);
    c.raw_attn = ws_f32(std::size_t(3) * c.plane);
    c.raw_ffn  = ws_f32(std::size_t(c.plane));
    c.in_f32   = ws_f32(std::size_t(3) * c.plane);
    c.ffn_f32  = ws_f32(std::size_t(c.plane));
    c.in_bf16  = ws_bf16(std::size_t(3) * c.plane);
    c.ffn_bf16 = ws_bf16(std::size_t(c.plane));
    c.rows.positions = d_positions;
    c.rows.sequence  = 0;
    c.rows.tokens    = t;
    c.rows.chunk     = true;
    c.rows.first     = int(first);

    // Embedding rows into state 0, then the embedding norm.
    {
        const Tensor ids = Tensor(d_tokens, dev, DType::I32, {t});
        __nv_bfloat16* emb_data = ws_bf16(std::size_t(c.plane));
        Tensor emb = Tensor(emb_data, dev, DType::BF16, {hidden, t});
        ops::embedding(ids, embed_table, emb, view);
        kern::bf16_rows_f32(emb_data, hidden, static_cast<const std::int32_t*>(identity.data()), t,
                            c.state[0], hidden, stream);
        kern::rms_norm(c.state[0], f_embed_norm, hidden, t, eps, nullptr, stream, {}, c.state[0]);
    }
    float* taps = spark ? ws_f32(std::size_t(spark->taps - 1) * std::size_t(c.plane)) : nullptr;
    for (std::size_t v = 0; v < visits.size(); ++v) {
        visit_chunk(session, v, c);
        if (spark && spark->tap_after[v] >= 0) {  // the state this visit leaves, a drafter tap
            cudaMemcpyAsync(taps + std::size_t(spark->tap_after[v]) * std::size_t(c.plane),
                            c.state[st.cur], std::size_t(c.plane) * 4, cudaMemcpyDeviceToDevice,
                            stream);
        }
    }
    if (spark) { spark_inject_chunk(session, c, taps); }

    if (logits_from < std::size_t(t) + base_row) {
        head_chunk(c, int(std::max<std::size_t>(logits_from, base_row) - base_row), base_row,
                   last_chunk, sink);
    }
}

// ---- public API ------------------------------------------------------------------------------

Executor::Executor(const Config& cfg, std::span<const BoundWeight> weights,
                   DeviceContext& device, cudaStream_t stream, std::uint32_t max_context,
                   bool mxfp8_kv, std::uint32_t max_rows)
    : impl(std::make_unique<Impl>(cfg, weights, device, stream, max_context, mxfp8_kv, max_rows)) {}

Executor::~Executor() = default;

std::unique_ptr<Session> Executor::make_session() const {
    return std::make_unique<Session>(impl->config, impl->dev, impl->visits.size(), impl->max_ctx,
                                     impl->mxfp8_kv, impl->max_rows);
}

void Executor::reset(Session& session) {
    Session::Storage& store = *session.store;
    // The state a new Session starts from: every plane and history zero. The planes, and so the
    // captured decode graph that addresses them, stay.
    for (DeviceBuffer* buffer : {&store.kv_planes, &store.history, &store.kv_quant, &store.spark_kv,
                                 &store.spark_contexts}) {
        if (buffer->size() != 0) {
            cudaMemsetAsync(buffer->data(), 0, buffer->size(), impl->stream);
        }
    }
    session.length_ = 0;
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
        if (im.spark && im.spark->tap_after[v] >= 0) {  // the state this visit leaves, a drafter tap
            cudaMemcpyAsync(static_cast<float*>(im.spark->tap_rows.data()) +
                                std::size_t(im.spark->tap_after[v]) * im.hidden,
                            static_cast<float*>(im.states.data()) + std::size_t(im.st.cur) * im.hidden,
                            std::size_t(im.hidden) * 4, cudaMemcpyDeviceToDevice, im.stream);
        }
    }

    // Head: the final mix landed in moe_act_in as q8_1 (step 12 of the last visit).
    {
        // Donor semantics: the head is cut to the unpadded vocabulary — padded rows are never
        // scored, so they cannot enter the softmax denominator or win an argmax.
        im.project(im.head_mat, im.moe_act_in.data(), static_cast<float*>(im.logits_f32.data()),
                   im.unpadded);
        kern::softcap_bf16(static_cast<const float*>(im.logits_f32.data()),
                           static_cast<__nv_bfloat16*>(im.logits_bf16.data()), im.unpadded,
                           im.softcap, im.stream);
    }
    if (im.spark) { im.spark_inject_row(session, rows); }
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

void Executor::prefill(Session& session, std::span<const std::uint32_t> tokens,
                       std::int64_t start_pos, std::size_t logits_from, const LogitSink& sink) {
    Impl& im            = *impl;
    const std::size_t n = tokens.size();
    if (n == 0) { throw std::invalid_argument("inkling2 prefill: no tokens"); }
    if (!im.moe_matrix_ok) {
        throw std::invalid_argument("inkling2 prefill: an expert bank has no matrix kernel");
    }
    if (start_pos != std::int64_t(session.length())) {
        throw std::invalid_argument("inkling2 prefill: start_pos must equal the session length");
    }
    if (std::uint64_t(start_pos) + n > im.max_ctx) {
        throw std::invalid_argument("inkling2 prefill: context capacity exceeded");
    }
    if (logits_from == kLastRow) { logits_from = n - 1; }
    if (logits_from > n || (logits_from + 1 < n && !sink)) {
        throw std::invalid_argument("inkling2 prefill: rows beyond the last need a sink");
    }
    for (std::size_t at = 0; at < n; at += im.max_rows) {
        const std::size_t rows = std::min<std::size_t>(im.max_rows, n - at);
        im.run_chunk(session, tokens.subspan(at, rows), start_pos + std::int64_t(at), logits_from, at,
                     at + rows == n, sink);
        session.advance(std::uint32_t(rows));
    }
}

const void* Executor::logits() const noexcept { return impl->logits_bf16.data(); }

std::uint32_t Executor::draft_width() const noexcept {
    return impl->spark ? std::uint32_t(impl->spark->block - 1) : 0;
}

void Executor::draft(Session& session, std::int32_t anchor, std::span<std::int32_t> drafts,
                     std::span<float> confidence) {
    Impl& im = *impl;
    if (!im.spark) { throw std::logic_error("inkling2: an executor without the DSpark drafter"); }
    Impl::Spark& d = *im.spark;
    const int b = d.block, k = int(drafts.size());
    if (k < 1 || k > b - 1 || confidence.size() != drafts.size()) {
        throw std::invalid_argument("inkling2 draft: 1 to block - 1 drafts and their confidences");
    }
    if (anchor < 0 || anchor >= im.unpadded) {
        throw std::invalid_argument("inkling2 draft: the anchor is outside the vocabulary");
    }
    const std::uint32_t first = session.length();
    if (first == 0 || first + std::uint32_t(b) > im.max_ctx) {
        throw std::invalid_argument(
            "inkling2 draft: a block needs a committed token before it and room in the context");
    }
    for (int i = 0; i < b; ++i) {
        d.host[std::size_t(i)]         = i == 0 ? anchor : 0;
        d.host[std::size_t(b + i)]     = std::int32_t(first) + i;
        d.host[std::size_t(2 * b + i)] = 0;
    }
    cudaMemcpyAsync(d.stage.data(), d.host.data(), d.host.size() * 4, cudaMemcpyHostToDevice,
                    im.stream);
    im.spark_pass(session, k);
    cudaMemcpyAsync(drafts.data(), d.drafts.data(), std::size_t(k) * 4, cudaMemcpyDeviceToHost,
                    im.stream);
    cudaMemcpyAsync(confidence.data(), d.confidence.data(), std::size_t(k) * 4,
                    cudaMemcpyDeviceToHost, im.stream);
    cudaStreamSynchronize(im.stream);
}

} // namespace ninfer::models::inkling2::execution
