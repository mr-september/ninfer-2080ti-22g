// Inkling-2 executor: the 48-visit loop over a call's rows (a decode step, a speculative
// verification of up to eight rows, or a prompt chunk).
//
// Mirrors the reference executor's visit() call-for-call (port/m3/visit-flow.md is the
// authoritative transcription); GGUF-side storage plumbing is replaced by per-session planes.
#include "models/inkling2/execution/executor.h"

#include "models/inkling2/execution/vision.h"

#include "models/inkling2/kernels.h"  // vendored (vendor/ is first on this target's include path)

#include "core/arena.h"
#include "core/buffer.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight_view.h"
#include "models/common/bindings.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/weight_input.h"
#include "ops/linear/gguf/gguf_linear.h"  // the ggml-derived block-quant reader (bridge/)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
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

std::size_t vision_scratch_bytes(const VisionConfig& vc, std::uint32_t max_patches) {
    const std::size_t cells = std::size_t(max_patches) / (vc.merge_size * vc.merge_size);
    // The tower's workspace, the patches and the rows it makes.
    return round_up(VisionTower::workspace_bytes(vc, max_patches), 256) +
           round_up(std::size_t(max_patches) * vc.patch_features() * 2, 256) +
           round_up(cells * vc.text_hidden_size * 2, 256);
}

std::size_t vision_stage_bytes(const VisionConfig& vc, std::uint32_t max_rows) {
    return round_up(std::size_t(max_rows) * vc.text_hidden_size * 2, 256);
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

    DeviceBuffer identity;                  // i32[max(8, max_rows)] 0, 1, 2, ... (bf16_rows_f32 row ids)
    // The last decode or verification call's logits, rows [kVerifyRows][unpadded] (row stride
    // `unpadded`), and its rows' greedy tokens.
    DeviceBuffer logits_f32, logits_bf16, argmax_rows;
    int splits_full = 1;                    // a full visit's key splits

    // CUDA-graph decode path: a decode step (one row) or a verification (rows, with the greedy tokens)
    // of a session is captured once and replayed for that session's later calls. Routing and expert
    // selection are device-side, so a call contains no host sync, and its tokens and positions come
    // from the fixed chunk_rows staging. A graph bakes the session's planes, so another session
    // re-captures.
    struct Graph {
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
        bool ready = false;
        std::uint64_t session = 0;
        int calls = 0;
    };
    std::array<Graph, 2 * kVerifyRows> graphs;  // decode rows 1..kVerifyRows, then verification rows
    bool graphs_enabled = false;
    std::vector<DeviceBuffer> expert_tables;  // owned; LPlan::gate_up_tab / down_tab view them

    bool inputs_ready = false;              // reference Session::inputs_ready

    // The rows of the last verification, not yet committed (0: none), and its session.
    std::uint32_t verified_rows = 0;
    std::uint64_t verified_session = 0;

    // ---- the workspace of every call: scratch owned for the executor's life, sized for max_rows ----
    DeviceBuffer chunk_backing;             // the arena's storage
    std::optional<DeviceArena> chunk_ws;    // per-call and per-visit scratch of every call (prompt chunks, decode and verification rows)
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
        DeviceBuffer stage;          // a draft call's i32 tokens | positions | sequences [block]
        DeviceBuffer state, prev, drafts, confidence;
        std::vector<std::int32_t> host;  // staging of stage
    };
    std::unique_ptr<Spark> spark;

    // Images (vision_capacity > 0, the most patches one image may have): the staging of an image
    // piece on its way into a chunk's states lives as long as the executor; the tower (over weights
    // its caller lent) and the per-request scratch, an arena for its workspace, the patches and the
    // rows it makes, are bound and acquired by the caller and released by it.
    std::uint32_t vision_capacity = 0;
    DeviceBuffer d_image_rows;
    std::unique_ptr<VisionTower> tower;
    struct VisionScratch {
        DeviceBuffer backing, patches, rows;
        std::optional<DeviceArena> workspace;
        std::uint32_t capacity = 0;
    };
    std::optional<VisionScratch> vision_scratch;

    // The rank-1 edit (null: none), its directions on the device, the entry each visit applies at
    // the residual site and at the attention output (-1: none), and the state probe.
    std::shared_ptr<const ResidualEdit> edit;
    DeviceBuffer edit_directions;
    std::vector<int> edit_at, attn_edit_at;
    StateProbe state_probe;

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
         cudaStream_t s, std::uint32_t max_context, bool mxfp8, std::uint32_t rows,
         std::shared_ptr<const ResidualEdit> residual_edit, std::uint32_t vision_max_patches)
        : config(cfg), bound(weights), stream(s), dev(device.device()),
          view(device.execution_view()),
          hidden(int(cfg.hidden_size)), q_heads(int(cfg.num_attention_heads)),
          head_dim(int(cfg.head_dim)), kv_heads(int(cfg.num_key_value_heads)),
          rel(int(cfg.attention.relative_taps)), window(int(cfg.sliding_window)),
          vocab(int(cfg.vocab_size)), unpadded(int(cfg.unpadded_vocab_size)), experts(int(cfg.moe.num_experts)),
          top_k(int(cfg.moe.num_experts_per_tok)), width(int(cfg.moe.intermediate_size)),
          eps(cfg.rms_norm_eps), softcap(cfg.final_logit_softcapping),
          scale(1.0f / std::sqrt(float(cfg.head_dim))), max_ctx(max_context), mxfp8_kv(mxfp8),
          max_rows(rows), edit(std::move(residual_edit)) {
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

        if (edit) {
            if (edit->hidden != std::uint32_t(hidden) || edit->entries() == 0 ||
                edit->directions.size() != edit->entries() * std::size_t(hidden) ||
                edit->scales.size() != edit->entries() || edit->offsets.size() != edit->entries() ||
                edit->sites.size() != edit->entries() || edit->caps.size() != edit->entries() ||
                *std::max_element(edit->visits.begin(), edit->visits.end()) >= visits.size()) {
                throw std::invalid_argument("inkling2: the residual edit does not fit the model");
            }
            edit_at.assign(visits.size(), -1);
            attn_edit_at.assign(visits.size(), -1);
            for (std::size_t e = 0; e < edit->entries(); ++e) {
                (edit->sites[e] == EditSite::AttnOut ? attn_edit_at : edit_at)[edit->visits[e]] = int(e);
            }
            edit_directions = DeviceBuffer(dev, edit->directions.size() * 4);
            cudaMemcpy(edit_directions.data(), edit->directions.data(), edit->directions.size() * 4,
                       cudaMemcpyHostToDevice);
        }

        logits_f32  = DeviceBuffer(dev, std::size_t(kVerifyRows) * unpadded * 4);
        logits_bf16 = DeviceBuffer(dev, std::size_t(kVerifyRows) * unpadded * 2);
        argmax_rows = DeviceBuffer(dev, std::size_t(kVerifyRows) * 4);
        // A full visit's decode row splits its keys so that its blocks number about 32 per
        // multiprocessor, at most 512 (the combine's capacity); the kernel uses fewer while the
        // keys are short. A sliding visit's window is short: 16 (donor decode_splits_*). A call of
        // several rows splits each as a call of one does, so its rows equal the single rows.
        splits_full = std::clamp((32 * view.multiprocessor_count() + kv_heads - 1) / kv_heads, 1, 512);
        if (experts > kern::kSortedRouteExperts) {
            throw std::invalid_argument("inkling2: expert count exceeds the sorted-route limit");
        }
        // Garbage in any buffer a kernel may read (partial fills, slot rings) leaks nondeterministically
        // into logits; zero the persistent scratch.
        for (DeviceBuffer* b : {&logits_f32, &logits_bf16, &argmax_rows}) {
            cudaMemset(b->data(), 0, b->size());
        }

        std::vector<std::int32_t> id(std::max<std::size_t>(8, max_rows));
        for (std::size_t i = 0; i < id.size(); ++i) { id[i] = std::int32_t(i); }
        identity = DeviceBuffer(dev, id.size() * 4);
        cudaMemcpy(identity.data(), id.data(), id.size() * 4, cudaMemcpyHostToDevice);

        graphs_enabled = std::getenv("INK2_NO_GRAPHS") == nullptr;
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
        if (vision_max_patches > 0) {
            if (!config.vision) {
                throw std::invalid_argument("inkling2 executor: images need the model's vision tower");
            }
            vision_capacity = vision_max_patches;
            d_image_rows    = DeviceBuffer(dev, vision_stage_bytes(*config.vision, max_rows));
        }
    }

    // ---- The vision tower: bound over lent weights, scratch acquired per request ----------------

    void bind_vision(std::span<const BoundWeight> weights) {
        if (vision_capacity == 0) { throw std::logic_error("inkling2 executor: no vision capacity"); }
        if (tower) { throw std::logic_error("inkling2 executor: the vision tower is bound"); }
        tower = std::make_unique<VisionTower>(*config.vision, weights, vision_capacity);
    }

    // The caller has finished every call that uses the tower's weights; the scratch goes first.
    void unbind_vision() noexcept {
        if (tower || vision_scratch) { cudaStreamSynchronize(stream); }
        vision_scratch.reset();
        tower.reset();
    }

    void acquire_vision_scratch(std::uint32_t patches) {
        if (vision_capacity == 0 || patches == 0 || patches > vision_capacity) {
            throw std::invalid_argument("inkling2 vision scratch: patches outside the capacity");
        }
        if (vision_scratch) { throw std::logic_error("inkling2 executor: vision scratch is held"); }
        const VisionConfig& vc = *config.vision;
        const std::size_t cells = std::size_t(patches) / (vc.merge_size * vc.merge_size);
        try {
            auto& s = vision_scratch.emplace();
            s.backing  = DeviceBuffer(dev, VisionTower::workspace_bytes(vc, patches));
            s.patches  = DeviceBuffer(dev, std::size_t(patches) * vc.patch_features() * 2);
            s.rows     = DeviceBuffer(dev, cells * vc.text_hidden_size * 2);
            s.capacity = patches;
            s.workspace.emplace(DeviceSpan{s.backing.data(), s.backing.size()});
        } catch (...) {
            vision_scratch.reset();
            throw;
        }
    }

    void release_vision_scratch() noexcept {
        if (vision_scratch) { cudaStreamSynchronize(stream); }
        vision_scratch.reset();
    }

    std::uint32_t encode_image(std::span<const std::uint16_t> patches, int grid_w, int grid_h,
                               std::span<std::uint16_t> rows) {
        if (!tower) { throw std::invalid_argument("inkling2 encode_image: the vision tower is not bound"); }
        if (!vision_scratch) { throw std::invalid_argument("inkling2 encode_image: no vision scratch"); }
        const VisionConfig& vc   = *config.vision;
        const std::uint32_t span = VisionTower::span_rows(grid_w, grid_h);
        if (grid_w <= 0 || grid_h <= 0 || grid_w % 2 != 0 || grid_h % 2 != 0 ||
            std::uint64_t(grid_w) * std::uint64_t(grid_h) > vision_scratch->capacity ||
            patches.size() != std::size_t(grid_w) * grid_h * vc.patch_features() ||
            span > vc.max_image_tokens || rows.size() < std::size_t(span) * hidden) {
            throw std::invalid_argument("inkling2 encode_image: invalid image");
        }
        VisionScratch& s = *vision_scratch;
        CUDA_CHECK(cudaMemcpyAsync(s.patches.data(), patches.data(), patches.size() * 2,
                                   cudaMemcpyHostToDevice, stream));
        s.workspace->reset();
        tower->encode(static_cast<const __nv_bfloat16*>(s.patches.data()), grid_w, grid_h,
                      static_cast<__nv_bfloat16*>(s.rows.data()), *s.workspace, stream);
        CUDA_CHECK(cudaMemcpyAsync(rows.data(), s.rows.data(), std::size_t(span) * hidden * 2,
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return span;
    }

    // Checks a call's images against its t rows.
    void check_images(std::span<const ImageRows> images, int t) const {
        std::size_t next = 0;
        for (const ImageRows& piece : images) {
            const std::size_t count = piece.embeddings.size() / std::size_t(hidden);
            if (count == 0 || piece.embeddings.size() % std::size_t(hidden) != 0 || piece.row < next ||
                piece.row + count > std::size_t(t) || count > std::max<std::size_t>(max_rows, 1)) {
                throw std::invalid_argument("inkling2 prefill: image rows outside the call, out of "
                                            "order, or more than a chunk");
            }
            next = piece.row + count;
        }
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
        // decode and verification rows (at most kVerifyRows): the q8_1 forms and the key splits'
        // partial rows (every row splits as a row of one does, so the workspace is not smaller)
        const std::size_t vt = std::min<std::size_t>(T, kVerifyRows);
        add(3 * ops::gguf::vector_activation_bytes(hidden, int(vt)));
        add(ops::gguf::vector_activation_bytes(hidden, int(vt)));
        add(kern::mix_split_floats(int(vt), hidden) * 4);
        add(ops::gguf::vector_activation_bytes(q_heads * head_dim, int(vt)));
        add(kern::attention_workspace_floats(int(vt), q_heads, std::max(splits_full, kSplitsSliding)) * 4);
        add(ops::gguf::vector_activation_bytes(width, int(vt * top_k)));
        add(vt * hidden * 8);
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

    // A call's rows and the buffers that live across its visits (a stack of the workspace for the
    // length of the call). Activations are token-major planes of `plane` elements. A prompt chunk
    // takes BF16 rows through the matrix routes (mmq, moe_matrix); decode and verification rows
    // (at most kVerifyRows) take q8_1 columns through the vector kernels, which compute each column
    // as a call of one does.
    struct Call {
        int t = 0, first = 0;           // rows; a prompt chunk's first position
        bool chunk = false;
        int row_group = 1;              // a verification's rows a full visit's attention block takes
        std::int64_t plane = 0;
        std::array<float*, kern::kMaxStates> state{};
        float *messages = nullptr, *raw_attn = nullptr, *raw_ffn = nullptr, *in_f32 = nullptr,
              *ffn_f32 = nullptr;
        __nv_bfloat16 *in_bf16 = nullptr, *ffn_bf16 = nullptr;  // a prompt chunk's projection inputs
        // Decode and verification rows': the three attention inputs and the MoE input in q8_1 form,
        // q8_stride bytes apart, and the split depth mixes' scratch.
        void *in_q = nullptr, *ffn_q = nullptr;
        std::size_t q8_stride = 0;
        float* split = nullptr;
        kern::Rows rows;
    };

    // Where a mix, a controller or a norm puts its normed rows: BF16 rows or q8_1 columns (as the
    // call's projections read them), and FP32 rows.
    struct Forms {
        __nv_bfloat16* bf16 = nullptr;
        kern::Q8Rows q8;
        std::int64_t q8_stride = 0;
        float* f32 = nullptr;
    };
    [[nodiscard]] Forms attention_forms(const Call& c) const {
        Forms f;
        f.f32 = c.in_f32;
        if (c.chunk) {
            f.bf16 = c.in_bf16;
        } else {
            f.q8        = q8_columns(c.in_q, hidden, c.t);
            f.q8_stride = std::int64_t(c.q8_stride);
        }
        return f;
    }
    [[nodiscard]] Forms ffn_forms(const Call& c) const {
        Forms f;
        f.f32 = c.ffn_f32;
        if (c.chunk) { f.bf16 = c.ffn_bf16; } else { f.q8 = q8_columns(c.ffn_q, hidden, c.t); }
        return f;
    }
    static void apply(const Forms& f, __nv_bfloat16*& out, kern::Q8Rows& out_q, std::int64_t& q8_stride,
                      float*& f32) {
        out       = f.bf16;
        out_q     = f.q8;
        q8_stride = f.q8_stride;
        f32       = f.f32;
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
    kern::MixArgs mix_args(const Call& c, const float* queries, int query_count) {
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
        m.split        = c.split;
        return m;
    }

    // The next attention input mix: raw into the controller plane for controlled visits; normed
    // into the input planes otherwise.
    kern::MixArgs attention_mix(const Call& c, const LPlan& np, bool ctl) {
        kern::MixArgs m = mix_args(c, np.query_mix, np.full ? 3 : 1);
        if (ctl) {
            m.raw = c.raw_attn;
            return m;
        }
        if (np.full) {
            m.norm[0] = np.query_norm; m.norm[1] = np.key_norm; m.norm[2] = np.value_norm;
        } else {
            m.norm[0] = m.norm[1] = m.norm[2] = np.input_norm;
        }
        apply(attention_forms(c), m.out, m.out_q, m.q8_stride, m.f32);
        return m;
    }

    kern::MixArgs ffn_mix(const Call& c, const LPlan& np, bool ctl) {
        kern::MixArgs m = mix_args(c, np.ffn_residual_query, 1);
        if (ctl) { m.raw = c.raw_ffn; return m; }
        m.norm[0] = np.ffn_norm;
        apply(ffn_forms(c), m.out, m.out_q, m.q8_stride, m.f32);
        return m;
    }

    kern::MixArgs output_mix(const Call& c) {
        kern::MixArgs m = mix_args(c, f_final_query, 1);
        m.norm[0] = f_final_norm;
        Forms f   = ffn_forms(c);
        if (!spark) { f.f32 = nullptr; }  // the drafter's last tap
        apply(f, m.out, m.out_q, m.q8_stride, m.f32);
        return m;
    }

    // The controllers of `count` inputs, as the reference control(): concat the rms-normed
    // x/message, run the low-rank state, apply forget/gain, norm into `out`.
    void control(const Call& c, int count, const float* const x[3], const float* const message[3],
                 const float* const norm[3], const float* const down[3], const float* const gain[3],
                 const float* const forget[3], const Forms& out) {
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
        apply(out, ca.out, ca.out_q, ca.q8_stride, ca.f32);
        kern::control_apply(ca, stream);
    }

    [[nodiscard]] static kern::Q8Rows q8_columns(void* base, int k, int columns) {
        auto* b = static_cast<std::uint8_t*>(base);
        return {reinterpret_cast<std::int8_t*>(b),
                reinterpret_cast<half2*>(b + ops::gguf::vector_activation_scales_offset(k, columns))};
    }

    // One product: the matrix `mat` of the activation into FP32 rows `stride` apart from column `row`.
    struct Product {
        const Mat* mat;
        float* out;
        int stride;
        int row = 0;
    };

    // Products of one activation x of the call's rows: BF16 [k, t] rows of a prompt chunk (matrix
    // route, one quantization of x for all the products), or the q8_1 columns of decode and
    // verification rows (vector route).
    void project(const Call& c, const void* x, int k, std::initializer_list<Product> products) {
        if (c.chunk) {
            std::vector<ops::detail::GgufProduct> list;
            for (const Product& p : products) {
                list.push_back(plane_product(p.mat->block, p.out, p.stride, p.row));
            }
            ops::detail::gguf_project(
                Tensor(const_cast<void*>(x), dev, DType::BF16, {k, c.t}), list, *chunk_ws, stream);
            return;
        }
        for (const Product& p : products) { vector_f32(*p.mat, x, c.t, p.out, p.stride, p.row); }
    }
    // The activation of input i of the call's attention inputs / of its i-th plane of `base`.
    [[nodiscard]] const void* input_at(const Call& c, int i) const {
        return c.chunk ? static_cast<const void*>(c.in_bf16 + std::size_t(i) * c.plane)
                       : static_cast<const void*>(static_cast<const std::uint8_t*>(c.in_q) +
                                                  std::size_t(i) * c.q8_stride);
    }


    // ---- The DSpark drafter --------------------------------------------------------------------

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
        const std::size_t rank = dc.markov_rank;
        d->table_m    = DeviceBuffer(dev, std::size_t(unpadded) * rank * 2);
        d->table_c    = DeviceBuffer(dev, std::size_t(unpadded) * 4);
        d->stage      = DeviceBuffer(dev, std::size_t(3) * d->block * 4);
        d->state      = DeviceBuffer(dev, rank * 4);
        d->prev       = DeviceBuffer(dev, 4);
        d->drafts     = DeviceBuffer(dev, std::size_t(d->block) * 4);
        d->confidence = DeviceBuffer(dev, std::size_t(d->block) * 4);
        d->host.resize(std::size_t(3) * d->block);
        for (DeviceBuffer* b : {&d->table_m, &d->table_c, &d->stage,
                                &d->state, &d->prev, &d->drafts, &d->confidence}) {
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

    // After a call: its rows' taps (the stored ones in `taps`, planes apart; the final hidden in
    // c.ffn_f32) into the drafter's context keys and values at the rows' positions and the head's
    // context rows. Position-indexed writes: rows a later call over the same positions rewrites
    // (a verification's rejected rows) leave nothing to undo.
    void spark_inject(Session& session, const Call& c, const float* taps) {
        const Spark& d   = *spark;
        const int n      = c.t, layers = int(d.layers.size());
        auto scope       = chunk_ws->scope();
        const std::size_t q8_bytes = ops::gguf::vector_activation_bytes(hidden, n);
        __nv_bfloat16* xb = c.chunk ? ws_bf16(std::size_t(layers) * c.plane) : nullptr;
        auto* xq = c.chunk ? nullptr
                           : static_cast<std::uint8_t*>(
                                 chunk_ws->alloc_bytes(std::size_t(layers) * q8_bytes).data);
        const float* rows_of_tap[kern::kMaxSparkTaps] = {};
        for (int j = 0; j + 1 < d.taps; ++j) { rows_of_tap[j] = taps + std::size_t(j) * c.plane; }
        spark_mix_taps(session, c.rows, n, rows_of_tap, c.ffn_f32, xb,
                       c.chunk ? kern::Q8Rows{} : q8_columns(xq, hidden, n),
                       c.chunk ? 0 : std::int64_t(q8_bytes));
        float* kv = ws_f32(std::size_t(n) * 2 * kvd);
        for (int l = 0; l < layers; ++l) {
            const void* x = c.chunk ? static_cast<const void*>(xb + std::size_t(l) * c.plane)
                                    : static_cast<const void*>(xq + std::size_t(l) * q8_bytes);
            project(c, x, hidden,
                    {{&d.layers[l].context_key, kv, 2 * kvd, 0},
                     {&d.layers[l].context_value, kv, 2 * kvd, kvd}});
            spark_store_context(session, std::size_t(l), c.rows, n, kv);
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

    void visit(Session& session, std::size_t v, Call& c);
    void experts_vector(const LPlan& p, const Call& c, kern::ResidualArgs& ra);
    void experts_chunk(const LPlan& p, const Call& c, kern::ResidualArgs& ra);
    void head_chunk(const Call& c, int from, std::size_t base_row, bool last_chunk,
                    const LogitSink& sink);
    void head_rows(const Call& c, bool with_argmax);
    void begin_call(Call& c, int t, bool chunk, int first);
    void stage_rows(std::span<const std::uint32_t> tokens, std::int64_t first);
    void run_call(Session& session, Call& c, std::span<const ImageRows> images = {});
    void run_chunk(Session& session, std::span<const std::uint32_t> tokens, std::int64_t first,
                   std::size_t logits_from, std::size_t base_row, bool last_chunk,
                   const LogitSink& sink, std::span<const ImageRows> images = {});
    void decode_body(Session& session, int t, bool with_argmax);
    void run_rows(Session& session, std::span<const std::uint32_t> tokens, std::int64_t first,
                  bool with_argmax);
};

// ---- visit: the 18 steps, in the reference order ----------------------------------------------
//
// One path for every call (Call): the rows of a prompt chunk (rows.chunk: physical position first +
// t) through the matrix routes, decode and verification rows through the vector kernels. The
// kernels that read a row's neighbours and the position-indexed state are shared: K/V write straight
// into the session's rings (window + max_rows slots, so no staging copy); a decode or verification
// call keeps every row's convolution history inside the kernels that read it (a verification's
// rejected rows write slots that a later call over those positions rewrites, and that no row it
// keeps reads), a chunk keeps only its last kConvBack rows, after its own kernels have read the ring.

void Executor::Impl::visit(Session& session, std::size_t v, Call& c) {
    const VPlan& vp  = visits[v];
    const LPlan& p   = layers[vp.layer];
    const bool ctl   = vp.control;
    const bool chunk = c.chunk;
    const int t      = c.t;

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
        for (int b : st.bank) { m.states[n++] = c.state[b]; }
        m.states[n++]  = c.state[st.bank_last];
        m.count        = n;
        m.queries      = p.loop_queries;      // [4][hidden]
        m.query_count  = 4;
        m.tokens       = t;
        m.hidden       = hidden;
        m.eps          = eps;
        m.query_stride = c.plane;
        m.raw          = c.messages;          // messages in, refreshed messages out
        m.split        = c.split;
        kern::mix(m, stream);
    }

    // 3. Attention input: layer 0 uses the (already normed) embedding; else the depth mix.
    const Forms in = attention_forms(c);
    if (vp.layer == 0) {
        kern::rms_norm(c.state[st.cur], p.input_norm, hidden, t, eps, in.bf16, stream, in.q8, in.f32);
    } else if (!inputs_ready) {
        kern::mix(attention_mix(c, p, ctl), stream);
    }
    inputs_ready = false;

    // 4. The controller on the attention input (3 inputs), overwriting the input planes.
    int distinct = p.full ? 3 : 1;
    if (ctl) {
        const float* xf[3]; const float* msg[3]; const float* nm[3];
        const float* qkv_norm[3] = {p.query_norm, p.key_norm, p.value_norm};
        for (int i = 0; i < 3; ++i) {
            xf[i]  = p.full ? c.raw_attn + std::size_t(i) * c.plane : c.raw_attn;
            msg[i] = c.messages + std::size_t(i) * c.plane;
            nm[i]  = p.full ? qkv_norm[i] : p.input_norm;
        }
        control(c, 3, xf, msg, nm, p.ctrl_down.data(), p.ctrl_gain.data(), p.ctrl_forget.data(), in);
        distinct = 3;
    }
    const int ki = distinct == 3 ? 1 : 0;
    const int vi = distinct == 3 ? 2 : 0;
    const auto in_f32 = [&](int i) { return c.in_f32 + std::size_t(i) * c.plane; };

    auto scope = chunk_ws->scope();

    // 5. Projections into the packed row buffers. Sinks and taps are direct FP32 tensors: the donor's
    // gemm_f32, not a GGUF read.
    const int q_floats = q_heads * head_dim, tap_columns = 2 * kv_heads * kTaps;
    float* qgr  = ws_f32(std::size_t(t) * p.query_rows);
    float* kvr  = ws_f32(std::size_t(t) * 2 * kvd);
    float* sink = ws_f32(std::size_t(t) * q_heads);
    float* taps = p.key_taps ? ws_f32(std::size_t(t) * tap_columns) : nullptr;
    project(c, input_at(c, 0), hidden,
            {{&p.query, qgr, p.query_rows, 0},
             {&p.gate, qgr, p.query_rows, q_floats},
             {&p.relative, qgr, p.query_rows, 2 * q_floats}});
    if (ki == vi) {
        project(c, input_at(c, ki), hidden,
                {{&p.key, kvr, 2 * kvd, 0}, {&p.value, kvr, 2 * kvd, kvd}});
    } else {
        project(c, input_at(c, ki), hidden, {{&p.key, kvr, 2 * kvd, 0}});
        project(c, input_at(c, vi), hidden, {{&p.value, kvr, 2 * kvd, kvd}});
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

    // 7. K/V: convolutions (+ dynamic taps), clip/norm, into the cache slot and history.
    const std::size_t pi = v;
    const bool mx_plane = !session.store->kq.empty() &&
                          session.store->kq[pi].coding == kv128::KvCoding::Mxfp8;
    const int keep_begin = std::max(0, t - kConvBack);
    {
        kern::KvArgs ka;
        ka.rows  = c.rows;
        ka.kv    = kvr; ka.kv_stride = 2 * kvd;
        ka.k_taps = taps;
        ka.v_taps = taps ? taps + kv_heads * kTaps : nullptr;
        ka.taps_stride = tap_columns;
        ka.k_conv = p.key_conv; ka.v_conv = p.value_conv;
        ka.k_history = site(session, pi, 0);
        ka.v_history = site(session, pi, 1);
        ka.keep = !chunk;
        ka.kv_heads = kv_heads;
        ka.qk_clip = config.attention.qk_clip; ka.eps = eps;
        ka.k_cache = session.store->kp[pi];
        ka.v_cache = session.store->vp[pi];
        ka.head_stride = session.store->head_stride[pi];
        ka.ring = session.store->ring[pi];
        if (mx_plane) { ka.k_plane = session.store->kq[pi]; ka.v_plane = session.store->vq[pi]; }
        kern::kv_post(ka, stream);
    }
    if (chunk) {
        kern::keep_history(kvr, 2 * kvd, kvd, c.rows.positions, keep_begin, t, site(session, pi, 0), 0,
                           stream);
        kern::keep_history(kvr + kvd, 2 * kvd, kvd, c.rows.positions, keep_begin, t,
                           site(session, pi, 1), 0, stream);
    }

    // 8. Attention: every row against the keys it sees. A prompt chunk in one pass; decode and
    // verification rows split their keys as a call of one row does.
    __nv_bfloat16* attn = chunk ? ws_bf16(std::size_t(t) * q_floats) : nullptr;
    void* attn_q = chunk ? nullptr
                         : chunk_ws->alloc_bytes(ops::gguf::vector_activation_bytes(q_floats, t)).data;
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
        if (chunk) {
            aa.splits = 1;
            // A chunk far enough into a full visit runs the far field of its keys on tensor cores.
            if (p.full && c.first > int(config.attention.relative_extent)) {
                aa.far = ws_f32(kern::attention_workspace_floats(t, q_heads, 1));
            }
            aa.out = attn;
        } else {
            aa.splits  = p.full ? splits_full : kSplitsSliding;
            aa.partial = ws_f32(kern::attention_workspace_floats(t, q_heads, aa.splits));
            // A full visit's rows share their key tiles in groups of up to row_group rows.
            if (p.full && c.row_group > 1) {
                aa.row_group  = c.row_group;
                aa.row_groups = (t + c.row_group - 1) / c.row_group;
            }
            aa.out_q = q8_columns(attn_q, q_floats, t);
        }
        aa.gate        = qgr + q_floats; aa.gate_stride = p.query_rows;
        kern::attention(aa, stream);
    }

    // 9. Output projection; the residual update with the fused FFN mix.
    float* y = ws_f32(std::size_t(c.plane));
    project(c, chunk ? static_cast<const void*>(attn) : attn_q, q_floats, {{&p.output, y, hidden, 0}});
    if (const int entry = edit ? attn_edit_at[v] : -1; entry >= 0) {
        // The output-space edit of the projection, before the post-convolution and the residual add.
        kern::project_out(y,
                          static_cast<const float*>(edit_directions.data()) +
                              std::size_t(entry) * std::size_t(hidden),
                          edit->scales[std::size_t(entry)], 0.0f, false, t, hidden, stream);
    }
    if (state_probe) {
        cudaStreamSynchronize(stream);
        state_probe(EditSite::AttnOut, v, y, std::size_t(t));
    }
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
        ra.keep    = !chunk;
        ra.start   = vp.start;  // a block start: cur takes y as a fresh row, not an addend
        ra.cur     = c.state[st.cur];
        ra.hidden  = hidden;
        ra.mix     = ffn_mix(c, p, ctl);
        kern::residual(ra, stream);
        if (chunk) { kern::keep_products(ra, keep_begin, t, stream); }
    }

    // 10. FFN-side controller (loop layers), overwriting the FFN planes.
    if (ctl) {
        const float* xf[1]  = {c.raw_ffn};
        const float* msg[1] = {c.messages + std::size_t(3) * c.plane};
        const float* nm[1]  = {p.ffn_norm};
        const float* dn[1]  = {p.ffn_down};
        const float* gn[1]  = {p.ffn_gain};
        const float* fk[1]  = {p.ffn_forget};
        control(c, 1, xf, msg, nm, dn, gn, fk, ffn_forms(c));
    }

    // 11-12. Routed experts, their residual update and the next visit's mix (or the output mix).
    {
        kern::ResidualArgs ra;
        ra.rows      = c.rows;
        ra.conv      = p.ffn_conv;
        ra.history   = site(session, pi, 3);
        ra.keep      = !chunk;
        ra.cur       = c.state[st.cur];
        ra.hidden    = hidden;
        ra.mix.split = c.split;  // a mix-less update spreads its rows too
        if (chunk) { experts_chunk(p, c, ra); } else { experts_vector(p, c, ra); }
        const bool last = v + 1 == visits.size();
        kern::MixArgs next;  // the mix that follows the update: the output mix, or the next visit's
        bool mixed = false;
        if (last) {
            next  = output_mix(c);
            mixed = true;
        } else if (!visits[v + 1].restart && visits[v + 1].layer > 0) {
            next  = attention_mix(c, layers[visits[v + 1].layer], visits[v + 1].control);
            mixed = true;
            inputs_ready = true;
        }
        // The residual edit takes the state the visit leaves before anything mixes it, so the
        // update and the mix run apart; without an edit they stay one fused call.
        const int entry   = edit ? edit_at[v] : -1;
        const bool edited = entry >= 0;
        if (mixed && !edited) { ra.mix = next; }
        kern::residual(ra, stream);
        if (chunk) { kern::keep_products(ra, keep_begin, t, stream); }
        if (edited) {
            kern::project_out(c.state[st.cur],
                              static_cast<const float*>(edit_directions.data()) +
                                  std::size_t(entry) * std::size_t(hidden),
                              edit->scales[std::size_t(entry)], edit->offsets[std::size_t(entry)],
                              edit->caps[std::size_t(entry)] != 0, t, hidden, stream);
            if (mixed) { kern::mix(next, stream); }
        }
    }
}

// The routed experts of decode and verification rows: the donor's fused vector path. The route
// kernel also groups the pairs by expert; both products read the experts through device tables, so
// nothing in the call depends on the host and it is graph-capturable. The weighted products of the
// down projections accumulate in 2^-32 fixed point, so each row's sum does not depend on the order
// the experts finish in.
void Executor::Impl::experts_vector(const LPlan& p, const Call& c, kern::ResidualArgs& ra) {
    const int t = c.t, pairs = t * top_k;
    auto* rid  = static_cast<std::int32_t*>(chunk_ws->alloc_bytes(std::size_t(pairs) * 4).data);
    float* rw  = ws_f32(std::size_t(pairs));
    float* ps  = ws_f32(std::size_t(pairs));  // the pairs' gate_up scale
    float* rl  = ws_f32(std::size_t(t) * experts);
    void* routing_space = chunk_ws->alloc_bytes(ops::gguf::moe_routing_bytes(experts, pairs)).data;
    const ops::gguf::MoeRouting routes = ops::gguf::moe_sorted_routes(routing_space, pairs, experts);
    {  // router gemm feeds route(), which only reads the logits
        kern::gemm_f32(experts, t, hidden, p.router, c.ffn_f32, rl, stream);
        kern::RouteArgs rt;
        rt.x = c.ffn_f32; rt.hidden = hidden; rt.tokens = t;
        rt.router = p.router; rt.bias = p.router_bias;
        rt.experts = experts; rt.top_k = top_k; rt.scale = config.moe.router_scale;
        rt.logits = rl; rt.ids = rid; rt.weights = rw; rt.pair_scale = ps;
        rt.gate_up_scale = p.gate_up_scale; rt.down_scale = p.down_scale;
        rt.sorted = {const_cast<std::int32_t*>(routes.bounds),
                     const_cast<std::int32_t*>(routes.sorted),
                     const_cast<std::int32_t*>(routes.active),
                     const_cast<std::int32_t*>(routes.active_count),
                     const_cast<std::int32_t*>(routes.tile_count),
                     const_cast<std::int32_t*>(routes.tiles), routes.tile_capacity};
        kern::route(rt, stream);
    }
    {
        float* gu    = ws_f32(std::size_t(pairs) * 2 * width);
        auto* middle = ws_bf16(std::size_t(pairs) * width);
        void* act2   = chunk_ws->alloc_bytes(ops::gguf::vector_activation_bytes(width, pairs)).data;
        auto* fixed  = static_cast<unsigned long long*>(
            chunk_ws->alloc_bytes(std::size_t(t) * hidden * 8).data);
        const int active = std::min(pairs, experts);
        // An expert's columns per pass over its rows. Rows route to mostly different experts (one or
        // two columns each), and the wider passes (4, 8) cost registers and occupancy for columns
        // that are not there: verification of 5 to 8 rows ran 4 to 6 ms faster at 2 than at 8.
        // Experts with more columns take further passes; every column's arithmetic is the same.
        const int chunk = t <= 1 ? 1 : 2;
        cudaMemsetAsync(fixed, 0, std::size_t(t) * hidden * 8, stream);
        ops::gguf::MoeOutput rows;
        rows.f32 = gu;
        ops::gguf::moe_vector_product(
            p.gate_up_type,
            {p.gate_up_tab, p.gate_up_row_bytes, 2 * width, hidden, p.gate_up_aligned16},
            routes, active, top_k, top_k, c.ffn_q, t, rows, chunk, stream);
        kern::situ_rows(gu, 2 * width, pairs, width, ps, config.moe.situ_beta,
                        config.moe.situ_linear_beta, middle, stream);
        ops::gguf::quantize_vector_activation(middle, width, pairs, nullptr, act2, stream);
        ops::gguf::MoeOutput sum;
        sum.weighted = fixed;
        sum.weights  = rw;
        ops::gguf::moe_vector_product(
            p.down_type, {p.down_tab, p.down_row_bytes, hidden, width, p.down_aligned16},
            routes, active, 1, top_k, act2, pairs, sum, chunk, stream);
        ra.fixed = fixed;
    }
}

// The routed experts of a prompt chunk: router, route, then the matrix kernel over the pairs grouped
// by expert; the product lands where the residual update `ra` reads it (per-pair rows, weighted there).
void Executor::Impl::experts_chunk(const LPlan& p, const Call& c, kern::ResidualArgs& ra) {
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
void Executor::Impl::head_chunk(const Call& c, int from, std::size_t base_row, bool last_chunk,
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

// The head of decode and verification rows: the final mix landed in c.ffn_q as q8_1 columns.
// Donor semantics: the head is cut to the unpadded vocabulary, padded rows are never scored, so
// they cannot enter the softmax denominator or win an argmax.
void Executor::Impl::head_rows(const Call& c, bool with_argmax) {
    vector_f32(head_mat, c.ffn_q, c.t, static_cast<float*>(logits_f32.data()), unpadded, 0, unpadded);
    kern::softcap_bf16(static_cast<const float*>(logits_f32.data()),
                       static_cast<__nv_bfloat16*>(logits_bf16.data()),
                       std::int64_t(c.t) * unpadded, softcap, stream);
    if (with_argmax) {
        const Tensor logits(logits_bf16.data(), dev, DType::BF16, {unpadded, c.t});
        Tensor out(argmax_rows.data(), dev, DType::I32, {c.t});
        ops::argmax(logits, out, unpadded, view);
    }
}

// A call's rows and buffers from the workspace (the caller holds the scope).
void Executor::Impl::begin_call(Call& c, int t, bool chunk, int first) {
    c.t     = t;
    c.chunk = chunk;
    c.first = first;
    c.plane = std::int64_t(t) * hidden;
    for (auto& s : c.state) { s = ws_f32(std::size_t(c.plane)); }
    c.messages = ws_f32(std::size_t(4) * c.plane);
    c.raw_attn = ws_f32(std::size_t(3) * c.plane);
    c.raw_ffn  = ws_f32(std::size_t(c.plane));
    c.in_f32   = ws_f32(std::size_t(3) * c.plane);
    c.ffn_f32  = ws_f32(std::size_t(c.plane));
    if (chunk) {
        c.in_bf16  = ws_bf16(std::size_t(3) * c.plane);
        c.ffn_bf16 = ws_bf16(std::size_t(c.plane));
    } else {
        c.q8_stride = ops::gguf::vector_activation_bytes(hidden, t);
        c.in_q      = chunk_ws->alloc_bytes(3 * c.q8_stride).data;
        c.ffn_q     = chunk_ws->alloc_bytes(c.q8_stride).data;
        if (t <= kern::kSplitRows) { c.split = ws_f32(kern::mix_split_floats(t, hidden)); }
        c.row_group = std::min(t, kern::kMaxRowGroup);
    }
    c.rows.positions = static_cast<const std::int32_t*>(chunk_rows.data()) + max_rows;
    c.rows.sequence  = 0;
    c.rows.tokens    = t;
    c.rows.chunk     = chunk;
    c.rows.first     = first;
}

// The call's tokens and positions into the fixed device staging that its embedding and kernels read
// (never baked into kernel arguments, so one captured graph serves every call of its rows).
void Executor::Impl::stage_rows(std::span<const std::uint32_t> tokens, std::int64_t first) {
    const std::size_t t = tokens.size();
    for (std::size_t i = 0; i < t; ++i) {
        host_rows[i]            = std::int32_t(tokens[i]);
        host_rows[max_rows + i] = std::int32_t(first + std::int64_t(i));
    }
    auto* d_tokens    = static_cast<std::int32_t*>(chunk_rows.data());
    auto* d_positions = d_tokens + max_rows;
    cudaMemcpyAsync(d_tokens, host_rows.data(), t * 4, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_positions, host_rows.data() + max_rows, t * 4, cudaMemcpyHostToDevice, stream);
}

// The embedding rows of the staged tokens into state 0, the visits, and the drafter's caches from
// the rows' taps.
void Executor::Impl::run_call(Session& session, Call& c, std::span<const ImageRows> images) {
    const int t = c.t;
    st          = StateBook{};
    st.cur      = 0;
    inputs_ready = false;
    {
        const Tensor ids(chunk_rows.data(), dev, DType::I32, {t});
        __nv_bfloat16* emb_data = ws_bf16(std::size_t(c.plane));
        Tensor emb(emb_data, dev, DType::BF16, {hidden, t});  // ops::embedding wants [d,T]
        ops::embedding(ids, embed_table, emb, view);
        kern::bf16_rows_f32(emb_data, hidden, static_cast<const std::int32_t*>(identity.data()), t,
                            c.state[0], hidden, stream);
        kern::rms_norm(c.state[0], f_embed_norm, hidden, t, eps, nullptr, stream, {}, c.state[0]);
        // An image's rows take the place of their tokens' rows as the tower made them, without the
        // norm, a piece at a time through the device rows (each copy ordered after the placement
        // before it).
        for (const ImageRows& piece : images) {
            const int count = int(piece.embeddings.size() / std::size_t(hidden));
            CUDA_CHECK(cudaMemcpyAsync(d_image_rows.data(), piece.embeddings.data(),
                                       piece.embeddings.size() * 2, cudaMemcpyHostToDevice, stream));
            kern::place_rows(static_cast<const __nv_bfloat16*>(d_image_rows.data()), count, hidden,
                             c.state[0] + std::int64_t(piece.row) * hidden, stream);
        }
    }
    float* taps = spark ? ws_f32(std::size_t(spark->taps - 1) * std::size_t(c.plane)) : nullptr;
    for (std::size_t v = 0; v < visits.size(); ++v) {
        visit(session, v, c);
        if (state_probe) {
            cudaStreamSynchronize(stream);
            state_probe(EditSite::Residual, v, c.state[st.cur], std::size_t(t));
        }
        if (spark && spark->tap_after[v] >= 0) {  // the state this visit leaves, a drafter tap
            cudaMemcpyAsync(taps + std::size_t(spark->tap_after[v]) * std::size_t(c.plane),
                            c.state[st.cur], std::size_t(c.plane) * 4, cudaMemcpyDeviceToDevice,
                            stream);
        }
    }
    if (spark) { spark_inject(session, c, taps); }
}

void Executor::Impl::run_chunk(Session& session, std::span<const std::uint32_t> tokens,
                               std::int64_t first, std::size_t logits_from, std::size_t base_row,
                               bool last_chunk, const LogitSink& sink,
                               std::span<const ImageRows> images) {
    const int t = int(tokens.size());
    auto scope  = chunk_ws->scope();
    stage_rows(tokens, first);
    Call c;
    begin_call(c, t, true, int(first));
    run_call(session, c, images);
    if (logits_from < std::size_t(t) + base_row) {
        head_chunk(c, int(std::max<std::size_t>(logits_from, base_row) - base_row), base_row,
                   last_chunk, sink);
    }
}

// One call of decode or verification rows over the staged tokens: logits rows (and, for a
// verification, each row's greedy token).
void Executor::Impl::decode_body(Session& session, int t, bool with_argmax) {
    auto scope = chunk_ws->scope();
    Call c;
    begin_call(c, t, false, 0);
    run_call(session, c);
    head_rows(c, with_argmax);
}

// A graph per row count and kind: captured by the second call of its kind (the first warms the
// allocator, routes and scratch), replayed after; capture does not execute, so the launch that
// follows it runs that call.
void Executor::Impl::run_rows(Session& session, std::span<const std::uint32_t> tokens,
                              std::int64_t first, bool with_argmax) {
    const int t = int(tokens.size());
    stage_rows(tokens, first);
    Graph& graph = graphs[std::size_t(t - 1) + (with_argmax ? kVerifyRows : 0)];
    ++graph.calls;
    if (graph.ready && graph.session != session.id()) { graph.ready = false; }
    if (graph.ready) {
        graph.executable.launch(stream);
        return;
    }
    if (graphs_enabled && graph.calls >= 2) {
        {
            DecodeGraphCapture capture(stream);
            decode_body(session, t, with_argmax);
            graph.definition = capture.finish();
        }
        graph.executable.instantiate(graph.definition);
        graph.ready   = true;
        graph.session = session.id();
        graph.executable.launch(stream);
        return;
    }
    decode_body(session, t, with_argmax);
}

// ---- public API ------------------------------------------------------------------------------

Executor::Executor(const Config& cfg, std::span<const BoundWeight> weights,
                   DeviceContext& device, cudaStream_t stream, std::uint32_t max_context,
                   bool mxfp8_kv, std::uint32_t max_rows,
                   std::shared_ptr<const ResidualEdit> residual_edit,
                   std::uint32_t vision_max_patches)
    : impl(std::make_unique<Impl>(cfg, weights, device, stream, max_context, mxfp8_kv, max_rows,
                                  std::move(residual_edit), vision_max_patches)) {}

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
    impl->verified_rows = 0;
}

void Executor::decode_step(Session& session, std::uint32_t token, std::int64_t position) {
    impl->verified_rows = 0;
    const std::uint32_t tokens[1] = {token};
    impl->run_rows(session, tokens, position, false);
    session.advance(1);
}

void Executor::verify(Session& session, std::span<const std::uint32_t> tokens, std::int64_t start_pos,
                      std::span<std::int32_t> greedy) {
    Impl& im            = *impl;
    const std::size_t n = tokens.size();
    if (n == 0 || n > std::min<std::size_t>(kVerifyRows, im.max_rows)) {
        throw std::invalid_argument("inkling2 verify: 1 to kVerifyRows rows (within max_rows)");
    }
    if (greedy.size() != n) { throw std::invalid_argument("inkling2 verify: one greedy slot per row"); }
    if (start_pos != std::int64_t(session.length())) {
        throw std::invalid_argument("inkling2 verify: start_pos must equal the session length");
    }
    if (std::uint64_t(start_pos) + n > im.max_ctx) {
        throw std::invalid_argument("inkling2 verify: context capacity exceeded");
    }
    for (const std::uint32_t token : tokens) {
        if (token >= std::uint32_t(im.unpadded)) {
            throw std::invalid_argument("inkling2 verify: a token outside the vocabulary");
        }
    }
    im.run_rows(session, tokens, start_pos, true);
    cudaMemcpyAsync(greedy.data(), im.argmax_rows.data(), n * 4, cudaMemcpyDeviceToHost, im.stream);
    cudaStreamSynchronize(im.stream);
    im.verified_rows    = std::uint32_t(n);
    im.verified_session = session.id();
}

void Executor::commit(Session& session, std::size_t accepted_rows) {
    Impl& im = *impl;
    if (im.verified_rows == 0 || im.verified_session != session.id()) {
        throw std::logic_error("inkling2 commit: no verification of this session to commit");
    }
    if (accepted_rows < 1 || accepted_rows > im.verified_rows) {
        throw std::invalid_argument("inkling2 commit: 1 to the verified rows");
    }
    // Everything a call writes is indexed by position and overwritten by the next call over those
    // positions: the committed rows are already where decode steps would have left them, the rest
    // are rewritten by the rounds that follow. The commit is the length.
    session.advance(std::uint32_t(accepted_rows));
    im.verified_rows = 0;
}

void Executor::prefill(Session& session, std::span<const std::uint32_t> tokens,
                       std::int64_t start_pos, std::size_t logits_from, const LogitSink& sink,
                       std::span<const ImageRows> images) {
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
    if (!images.empty() && im.vision_capacity == 0) {
        throw std::invalid_argument("inkling2 prefill: images need the vision tower");
    }
    std::size_t image_end = 0;
    for (const ImageRows& piece : images) {
        const std::size_t count = piece.embeddings.size() / std::size_t(im.hidden);
        if (count == 0 || piece.embeddings.size() % std::size_t(im.hidden) != 0 ||
            piece.row < image_end || piece.row + count > n) {
            throw std::invalid_argument("inkling2 prefill: image rows outside the prompt or out of order");
        }
        image_end = piece.row + count;
    }
    im.verified_rows = 0;
    std::vector<ImageRows> in_chunk;
    for (std::size_t at = 0; at < n; at += im.max_rows) {
        const std::size_t rows = std::min<std::size_t>(im.max_rows, n - at);
        // The pieces of images that fall inside this chunk, rows relative to it.
        in_chunk.clear();
        for (const ImageRows& piece : images) {
            const std::size_t count = piece.embeddings.size() / std::size_t(im.hidden);
            const std::size_t from = std::max<std::size_t>(piece.row, at);
            const std::size_t to   = std::min<std::size_t>(piece.row + count, at + rows);
            if (from < to) {
                in_chunk.push_back({std::uint32_t(from - at),
                                    piece.embeddings.subspan((from - piece.row) * std::size_t(im.hidden),
                                                             (to - from) * std::size_t(im.hidden))});
            }
        }
        im.check_images(in_chunk, int(rows));
        im.run_chunk(session, tokens.subspan(at, rows), start_pos + std::int64_t(at), logits_from, at,
                     at + rows == n, sink, in_chunk);
        session.advance(std::uint32_t(rows));
    }
}

bool Executor::vision() const noexcept { return impl->vision_capacity != 0; }

bool Executor::vision_bound() const noexcept { return impl->tower != nullptr; }

void Executor::bind_vision(std::span<const BoundWeight> weights) { impl->bind_vision(weights); }

void Executor::unbind_vision() noexcept { impl->unbind_vision(); }

void Executor::acquire_vision_scratch(std::uint32_t patches) {
    impl->acquire_vision_scratch(patches);
}

void Executor::release_vision_scratch() noexcept { impl->release_vision_scratch(); }

std::uint32_t Executor::encode_image(std::span<const std::uint16_t> patches, int grid_w, int grid_h,
                                     std::span<std::uint16_t> rows) {
    return impl->encode_image(patches, grid_w, grid_h, rows);
}

const void* Executor::logits(std::size_t row) const noexcept {
    return static_cast<const char*>(impl->logits_bf16.data()) + row * std::size_t(impl->unpadded) * 2;
}

void Executor::set_state_probe(StateProbe probe) { impl->state_probe = std::move(probe); }

std::uint32_t Executor::visit_layer(std::size_t visit) const { return impl->visits.at(visit).layer; }

std::size_t Executor::visit_count() const noexcept { return impl->visits.size(); }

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
