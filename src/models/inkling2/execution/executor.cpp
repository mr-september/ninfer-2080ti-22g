// Inkling-2 executor: the 48-visit loop over a call's rows (a decode step, a speculative
// verification of up to eight rows, or a prompt chunk).
//
// Mirrors the reference executor's visit() call-for-call (port/m3/visit-flow.md is the
// authoritative transcription); GGUF-side storage plumbing is replaced by per-session planes.
#include "models/inkling2/execution/executor.h"

#include "models/inkling2/execution/common.h"
#include "models/inkling2/execution/drafter.h"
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
#include <optional>
#include <stdexcept>
#include <vector>

namespace ninfer::models::inkling2::execution {

namespace kern = kernels;
namespace kv128 = ops::kv128;

namespace {

constexpr int kTaps    = 4;
constexpr int kSplitsSliding = 16;  // a sliding visit's key splits (donor decode_splits_sliding)
constexpr int kConvBack      = 3;   // positions before a row that a short convolution reads
constexpr int kHeadRows      = 64;  // LM-head columns per FP32 plane pass of a prefill call

[[nodiscard]] kv128::KvPlaneView f16_plane(const __half* base, std::int64_t head_stride) {
    kv128::KvPlaneView p;
    p.codes     = const_cast<std::uint8_t*>(reinterpret_cast<const std::uint8_t*>(base));  // read-only window
    p.code_row  = kHead * 2;  // one 128-element F16 slot
    p.code_head = head_stride * 2;
    p.coding    = kv128::KvCoding::F16;
    return p;
}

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

kv128::KvCoding coding_of(KvEncoding format) {
    switch (format) {
    case KvEncoding::Mxfp8: return kv128::KvCoding::Mxfp8;
    case KvEncoding::Int8:  return kv128::KvCoding::Int8G64;
    case KvEncoding::F16:   break;
    }
    throw std::logic_error("inkling2: an F16 KV format has no quantized coding");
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
    // Quantized-KV run (donor kv_post/attention planes): a full visit's K/V live here and it has no F16
    // planes (kp/vp null); sliding visits stay F16 (donor kv_format.h).
    DeviceBuffer kv_quant;
    std::vector<kv128::KvPlaneView> kq, vq;  // the run's quantized coding on a full visit, F16 on a sliding one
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
                 std::uint32_t max_context, KvEncoding kv_encoding, std::uint32_t max_rows,
                 bool drafter_local)
    : id_([] { static std::uint64_t next = 0; return ++next; }()),
      store(std::make_unique<Storage>()), draft_local_(drafter_local) {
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
        if (!(full && kv_encoding != KvEncoding::F16)) { kv_elems += 2 * std::size_t(cfg.num_key_value_heads) * slots * kHead; }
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
        if (!(full && kv_encoding != KvEncoding::F16)) {  // a full visit of an MXFP8 run uses its quantized planes only
            store->kp[v] = kv;
            store->vp[v] = kv + std::size_t(cfg.num_key_value_heads) * slots * kHead;
            kv += 2 * std::size_t(cfg.num_key_value_heads) * slots * kHead;
        }
        store->site[v] = hi;
        hi += 2 * std::size_t(kHistory) * kvd + 2 * std::size_t(kHistory) * hidden;
    }
    if (cfg.dspark && drafter_local) {
        draft_ = std::make_unique<DraftSession>(cfg, device, max_context);
    }
    if (kv_encoding == KvEncoding::F16) { return; }
    const auto kCoding = coding_of(kv_encoding);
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
           (draft_ && draft_local_ ? draft_->device_bytes() : 0);
}

std::size_t Session::draft_bytes() const noexcept { return draft_ ? draft_->device_bytes() : 0; }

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

std::size_t session_device_bytes(const Config& cfg, std::uint32_t max_context, KvEncoding kv_encoding,
                                 std::uint32_t max_rows, bool with_drafter) {
    const auto layers = visit_layers(cfg);
    const std::size_t kvd = cfg.key_width(), hidden = cfg.hidden_size;
    const std::size_t ring_slots = std::size_t(cfg.sliding_window) + max_rows;
    std::size_t kv_elems = 0, hist_floats = 0, quant = 0;
    for (std::size_t v = 0; v < layers.size(); ++v) {
        const bool full = cfg.is_full_attention(layers[v]);
        if (!(full && kv_encoding != KvEncoding::F16)) {
            kv_elems += 2 * std::size_t(cfg.num_key_value_heads) * (full ? max_context : ring_slots) * kHead;
        }
        hist_floats += 2 * std::size_t(kHistory) * kvd + 2 * std::size_t(kHistory) * hidden;
        if (kv_encoding != KvEncoding::F16 && full) {
            const auto kCoding = coding_of(kv_encoding);
            quant += 2 * std::size_t(cfg.num_key_value_heads) * max_context *
                     (kv128::kv_code_bytes(kCoding) + kv128::kv_scale_bytes(kCoding));
        }
    }
    const std::size_t spark = cfg.dspark && with_drafter ? DraftSession::bytes_for(cfg, max_context) : 0;
    return kv_elems * sizeof(__half) + hist_floats * sizeof(float) + quant + spark;
}

// ---- SessionCheckpoint ---------------------------------------------------------------------

namespace {

constexpr std::size_t kCheckpointAlign = 256;

[[nodiscard]] std::size_t aligned(std::size_t bytes) { return round_up(bytes, kCheckpointAlign); }

// The positions of a sliding visit's ring that a checkpoint keeps. A row at position q sees the keys of
// [q - window + 1, q] (kernels.cu: distance < window), so after a checkpoint at p only [p - window + 1, p)
// is read; kVerifyRows more are kept as a margin. The ring holds window + max_rows slots, position p in
// slot p % slots, so the copy is about half of it at the server's chunk.
[[nodiscard]] std::size_t kept_ring_positions(const Config& cfg, std::uint32_t max_rows) {
    return std::min<std::size_t>(std::size_t(cfg.sliding_window) + kVerifyRows,
                                 std::size_t(cfg.sliding_window) + max_rows);
}

// The target's regions a checkpoint copies, as Session::Storage holds them: the convolution histories,
// then K and V of every sliding visit's ring, kept positions only (packed [kv head][kept][128] halves).
// Offsets in the checkpoint's buffer follow this order.
std::vector<std::size_t> target_checkpoint_sizes(const Config& cfg, std::uint32_t max_rows) {
    const auto layers          = visit_layers(cfg);
    const std::size_t kvd      = cfg.key_width(), hidden = cfg.hidden_size;
    const std::size_t ring_bytes = std::size_t(cfg.num_key_value_heads) *
                                   kept_ring_positions(cfg, max_rows) * kHead * sizeof(__half);
    std::vector<std::size_t> sizes{layers.size() * (2 * std::size_t(kHistory) * kvd +
                                                    2 * std::size_t(kHistory) * hidden) * sizeof(float)};
    for (const std::uint32_t layer : layers) {
        if (!cfg.is_full_attention(layer)) {
            sizes.push_back(ring_bytes);
            sizes.push_back(ring_bytes);
        }
    }
    return sizes;
}

// The drafter's regions: the head's context rows, then K and V of every sliding layer's ring.
std::vector<std::size_t> draft_checkpoint_sizes(const Config& cfg) {
    const DSparkConfig& dc = *cfg.dspark;
    std::vector<std::size_t> sizes{std::size_t(kHistory) * cfg.hidden_size * sizeof(float)};
    for (std::size_t l = 0; l < dc.num_hidden_layers; ++l) {
        if (dc.full_attention[l]) { continue; }
        const std::size_t ring = std::size_t(dc.num_key_value_heads) *
                                 std::size_t(draft_slots(dc, l, 0)) * kHead * sizeof(__half);
        sizes.push_back(ring);
        sizes.push_back(ring);
    }
    return sizes;
}

[[nodiscard]] std::size_t aligned_total(const std::vector<std::size_t>& sizes) {
    std::size_t total = 0;
    for (const std::size_t bytes : sizes) { total += aligned(bytes); }
    return total;
}

} // namespace

std::size_t checkpoint_host_bytes(const Config& cfg, std::uint32_t max_rows) {
    return aligned_total(target_checkpoint_sizes(cfg, max_rows)) + draft_checkpoint_bytes(cfg);
}

std::size_t draft_checkpoint_bytes(const Config& cfg) {
    return cfg.dspark ? aligned_total(draft_checkpoint_sizes(cfg)) : 0;
}

struct SessionCheckpoint::Storage {
    PinnedHostBuffer target;   // the executor's part
    PinnedHostBuffer drafter;  // the drafter's part
};

SessionCheckpoint::SessionCheckpoint() : store(std::make_unique<Storage>()) {}
SessionCheckpoint::~SessionCheckpoint() = default;

std::size_t SessionCheckpoint::host_bytes() const noexcept {
    return store->target.size() + store->drafter.size();
}

RemoteDrafterPlan remote_drafter_plan(const Config& cfg, std::uint32_t max_context, std::uint32_t chunk) {
    if (!cfg.dspark) { throw std::invalid_argument("inkling2: a remote drafter needs the DSpark component"); }
    const DSparkConfig& dc   = *cfg.dspark;
    const std::size_t vocab  = cfg.unpadded_vocab_size, rank = dc.markov_rank, block = dc.block_size;
    RemoteDrafterPlan out;
    out.tables     = vocab * rank * 2 + vocab * 4;
    out.session    = DraftSession::bytes_for(cfg, max_context);
    // splits: a full visit's key splits are at most 512 (the combine's capacity)
    out.workspace  = drafter_workspace_bytes(cfg, chunk, 512) +
                     round_up(drafter_projection_estimate(cfg, chunk), 256) + 256;
    out.slot_bytes = dc.target_visits.size() * std::size_t(chunk) * cfg.hidden_size * 4;
    out.receive    = std::size_t(kTapSlots) * out.slot_bytes;
    out.export_bytes = std::size_t(kTapSlots) * out.slot_bytes;
    out.other      = std::max<std::size_t>(8, chunk) * 4 * 2 + 3 * block * 4 + rank * 4 + 4 +
                     2 * block * 4;
    return out;
}

std::size_t local_drafter_workspace_bytes(const Config& cfg, std::uint32_t chunk) {
    return cfg.dspark ? drafter_workspace_bytes(cfg, chunk, 1) : 0;
}

// ---- Executor ------------------------------------------------------------------------------

struct Executor::Impl {
    const Config&                config;
    WeightTable                  table;
    cudaStream_t                 stream;
    Device                       dev;
    CudaExecutionView            view;
    // The vision tower's device context when it is not this executor's device (null: the same), its
    // device and the stream its work is ordered on.
    DeviceContext*               vctx;
    Device                       vdev;
    cudaStream_t                 vstream;
    std::int64_t in_q_stride = 0;
    int hidden, q_heads, head_dim, kv_heads, kvd, rel, window, vocab, unpadded, experts, top_k, width;
    float eps, softcap, scale;
    std::uint32_t max_ctx;
    KvEncoding kv_encoding;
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

    // The drafter's side when it runs on another device (RemoteDrafter): that device and stream, the
    // weights it reads there, its arena, the row ids and positions it needs, and the link its taps
    // travel over, with the slots they are exported into (this device) and land in (that one).
    struct Remote {
        DeviceContext* ctx = nullptr;
        Device dev;
        cudaStream_t stream = nullptr;
        WeightTable table;
        Weight embed_table;
        Mat head_mat;
        const float* embed_norm = nullptr;
        DeviceBuffer identity, positions;     // drafter device: row ids, the injected rows' positions
        DeviceBuffer backing;                 // the drafter's arena
        std::optional<DeviceArena> ws;
        std::array<DeviceBuffer, kTapSlots> exported;  // this device: [taps][plane] f32 of a call
        std::array<DeviceBuffer, kTapSlots> received;  // drafter device: the same, after the link
        std::unique_ptr<DeviceLink> link;
        int slot = 0;                          // the slot the call being built exports into
        int prefill_slot = 0;                  // the slot the next prompt chunk takes
    };
    std::unique_ptr<Remote> remote;

    // The DSpark drafter (Config::dspark): local, on this device and stream, taking its scratch from
    // chunk_ws, or on the remote device (`remote`) with its own arena. Its per-session caches live in
    // the Session (DraftSession), on the drafter's device.
    std::unique_ptr<Drafter> drafter;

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
         cudaStream_t s, std::uint32_t max_context, KvEncoding format, std::uint32_t rows,
         std::shared_ptr<const ResidualEdit> residual_edit, std::uint32_t vision_max_patches,
         DeviceContext* vision_device, const RemoteDrafter* remote_drafter)
        : config(cfg), table{weights}, stream(s), dev(device.device()),
          view(device.execution_view()), vctx(vision_device),
          vdev(vision_device ? vision_device->device() : device.device()),
          vstream(vision_device ? vision_device->stream() : s),
          hidden(int(cfg.hidden_size)), q_heads(int(cfg.num_attention_heads)),
          head_dim(int(cfg.head_dim)), kv_heads(int(cfg.num_key_value_heads)),
          rel(int(cfg.attention.relative_taps)), window(int(cfg.sliding_window)),
          vocab(int(cfg.vocab_size)), unpadded(int(cfg.unpadded_vocab_size)), experts(int(cfg.moe.num_experts)),
          top_k(int(cfg.moe.num_experts_per_tok)), width(int(cfg.moe.intermediate_size)),
          eps(cfg.rms_norm_eps), softcap(cfg.final_logit_softcapping),
          scale(1.0f / std::sqrt(float(cfg.head_dim))), max_ctx(max_context), kv_encoding(format),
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
        if (config.dspark) { make_drafter(remote_drafter); }
        plan_chunk_space();
        if (drafter && !remote) { drafter->attach(*chunk_ws); }
        if (vision_max_patches > 0) {
            if (!config.vision) {
                throw std::invalid_argument("inkling2 executor: images need the model's vision tower");
            }
            vision_capacity = vision_max_patches;
            d_image_rows    = DeviceBuffer(dev, vision_stage_bytes(*config.vision, max_rows));
        }
    }

    ~Impl() {
        if (!remote) { return; }
        try {
            cudaStreamSynchronize(stream);
            CudaDeviceScope scope(remote->dev);
            cudaStreamSynchronize(remote->stream);
            if (remote->link) { remote->link->synchronize(); }
        } catch (...) {}
    }

    // ---- The vision tower: bound over lent weights, scratch acquired per request ----------------

    // Selects the vision device for the scope's duration when it is not the thread's.
    [[nodiscard]] std::optional<CudaDeviceScope> vision_scope() const {
        if (vctx == nullptr) { return std::nullopt; }
        return std::optional<CudaDeviceScope>(std::in_place, vdev);
    }

    void bind_vision(std::span<const BoundWeight> weights) {
        if (vision_capacity == 0) { throw std::logic_error("inkling2 executor: no vision capacity"); }
        if (tower) { throw std::logic_error("inkling2 executor: the vision tower is bound"); }
        const auto scope = vision_scope();
        tower = std::make_unique<VisionTower>(*config.vision, weights, vision_capacity);
    }

    // The caller has finished every call that uses the tower's weights; the scratch goes first.
    void unbind_vision() noexcept {
        try {
            const auto scope = vision_scope();
            if (tower || vision_scratch) { cudaStreamSynchronize(vstream); }
            vision_scratch.reset();
            tower.reset();
        } catch (...) {
            vision_scratch.reset();
            tower.reset();
        }
    }

    void acquire_vision_scratch(std::uint32_t patches) {
        if (vision_capacity == 0 || patches == 0 || patches > vision_capacity) {
            throw std::invalid_argument("inkling2 vision scratch: patches outside the capacity");
        }
        if (vision_scratch) { throw std::logic_error("inkling2 executor: vision scratch is held"); }
        const auto scope = vision_scope();
        const VisionConfig& vc = *config.vision;
        const std::size_t cells = std::size_t(patches) / (vc.merge_size * vc.merge_size);
        try {
            auto& s = vision_scratch.emplace();
            s.backing  = DeviceBuffer(vdev, VisionTower::workspace_bytes(vc, patches));
            s.patches  = DeviceBuffer(vdev, std::size_t(patches) * vc.patch_features() * 2);
            s.rows     = DeviceBuffer(vdev, cells * vc.text_hidden_size * 2);
            s.capacity = patches;
            s.workspace.emplace(DeviceSpan{s.backing.data(), s.backing.size()});
        } catch (...) {
            vision_scratch.reset();
            throw;
        }
    }

    void release_vision_scratch() noexcept {
        try {
            const auto scope = vision_scope();
            if (vision_scratch) { cudaStreamSynchronize(vstream); }
            vision_scratch.reset();
        } catch (...) {
            vision_scratch.reset();
        }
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
        const auto scope = vision_scope();
        VisionScratch& s = *vision_scratch;
        CUDA_CHECK(cudaMemcpyAsync(s.patches.data(), patches.data(), patches.size() * 2,
                                   cudaMemcpyHostToDevice, vstream));
        s.workspace->reset();
        tower->encode(static_cast<const __nv_bfloat16*>(s.patches.data()), grid_w, grid_h,
                      static_cast<__nv_bfloat16*>(s.rows.data()), *s.workspace, vstream);
        CUDA_CHECK(cudaMemcpyAsync(rows.data(), s.rows.data(), std::size_t(span) * hidden * 2,
                                   cudaMemcpyDeviceToHost, vstream));
        CUDA_CHECK(cudaStreamSynchronize(vstream));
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
        if (drafter && !remote) { sum += drafter->workspace_bytes(T); }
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
        if (drafter && !remote) { project = std::max(project, drafter->projection_bytes(T)); }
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

    [[nodiscard]] const BoundWeight& find(std::string_view name) const { return table.find(name); }

    [[nodiscard]] static ops::WeightInput winput(const BoundWeight& bw) {
        return WeightTable::winput(bw);
    }

    // Optional direct FP32 tensor: per-stream QKV input norms exist only on full-attention
    // layers (measured: artifact ships them for layers 5/11/17/23 only); sliding layers
    // fall back to input_norm at use sites.
    [[nodiscard]] const float* f32_opt(std::string_view name) const {
        for (const auto& bw : table.bound) { if (bw.name == name) { return f32(name); } }
        return nullptr;
    }

    // Direct FP32 tensor payload (norms, biases, small f32 tensors).
    [[nodiscard]] const float* f32(std::string_view name) const { return table.f32(name); }

    Mat mat(std::string_view name) { return table.mat(name); }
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
        if (!drafter) { f.f32 = nullptr; }  // the drafter's last tap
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


    // out[:, c] = W x_c for `columns` (at most eight) q8_1 columns x: FP32 columns `column_stride`
    // apart from row `row`; `rows` rows of the matrix (0: all).
    void vector_f32(const Mat& m, const void* xq, int columns, float* out, int column_stride,
                    int row = 0, int rows = 0) {
        vector_product_f32(m, xq, columns, out, column_stride, stream, row, rows);
    }

    // ---- The DSpark drafter: local, on this device and stream ----------------------------------

    void make_drafter(const RemoteDrafter* spec) {
        DrafterTarget target;
        target.embed_table = &embed_table;
        target.head_mat    = &head_mat;
        target.embed_norm  = f_embed_norm;
        target.visits      = visits.size();
        for (const VPlan& vp : visits) { target.visit_restarts.push_back(vp.restart); }
        target.hidden      = hidden;
        target.q_heads     = q_heads;
        target.head_dim    = head_dim;
        target.kv_heads    = kv_heads;
        target.unpadded    = unpadded;
        target.eps         = eps;
        target.softcap     = softcap;
        target.splits_full = splits_full;
        target.max_context = max_ctx;
        if (spec != nullptr) {
            make_remote_drafter(*spec, std::move(target));
            return;
        }
        drafter = std::make_unique<Drafter>(
            config, table, std::move(target),
            DrafterRuntime{dev, view, stream, static_cast<const std::int32_t*>(identity.data())});
    }

    // The drafter on its own device: weights lent by the Program, its own arena, row ids and
    // positions, and the link with the slots the taps cross it in. Runs under the drafter's device
    // scope; everything allocated there is owned by `remote` or the Drafter.
    void make_remote_drafter(const RemoteDrafter& spec, DrafterTarget target) {
        if (spec.device == nullptr || spec.weights.empty()) {
            throw std::invalid_argument("inkling2 executor: a remote drafter needs its device and weights");
        }
        if (spec.device->stream() == stream) {
            throw std::invalid_argument(
                "inkling2 executor: a remote drafter has its own context and stream");
        }
        remote = std::make_unique<Remote>();
        Remote& r  = *remote;
        r.ctx      = spec.device;
        r.dev      = spec.device->device();
        r.stream   = spec.device->stream();
        CudaDeviceScope scope(r.dev);
        r.table       = WeightTable{spec.weights};
        r.embed_table = native_weight(r.table.find("text/token_embedding").view);
        r.head_mat    = r.table.mat("text/output_head");
        r.embed_norm  = r.table.f32("text/embedding_norm");
        std::vector<std::int32_t> id(std::max<std::size_t>(8, max_rows));
        for (std::size_t i = 0; i < id.size(); ++i) { id[i] = std::int32_t(i); }
        r.identity  = DeviceBuffer(r.dev, id.size() * 4);
        r.positions = DeviceBuffer(r.dev, std::max<std::size_t>(8, max_rows) * 4);
        cudaMemcpy(r.identity.data(), id.data(), id.size() * 4, cudaMemcpyHostToDevice);
        cudaMemset(r.positions.data(), 0, r.positions.size());
        target.embed_table = &r.embed_table;
        target.head_mat    = &r.head_mat;
        target.embed_norm  = r.embed_norm;
        drafter = std::make_unique<Drafter>(
            config, r.table, std::move(target),
            DrafterRuntime{r.dev, r.ctx->execution_view(), r.stream,
                           static_cast<const std::int32_t*>(r.identity.data())});
        // The drafter's arena: the sum of its pieces, as the primary's sums them for a local drafter.
        std::size_t arena = drafter->workspace_bytes(max_rows);
        arena += round_up(drafter->projection_bytes(max_rows), 256) + 256;
        r.backing = DeviceBuffer(r.dev, arena);
        cudaMemset(r.backing.data(), 0, r.backing.size());
        r.ws.emplace(DeviceSpan{r.backing.data(), r.backing.size()});
        drafter->attach(*r.ws);
        const std::size_t slot_bytes = std::size_t(drafter->taps()) * max_rows * hidden * 4;
        for (int s = 0; s < kTapSlots; ++s) {
            r.received[std::size_t(s)] = DeviceBuffer(r.dev, slot_bytes);
        }
        for (int s = 0; s < kTapSlots; ++s) {
            r.exported[std::size_t(s)] = DeviceBuffer(dev, slot_bytes);
            r.exported[std::size_t(s)].fill(0);  // this device's memory: not memset under the drafter's device scope
        }
        r.link = std::make_unique<DeviceLink>(spec.backend, DeviceLink::Endpoint{dev, stream},
                                              DeviceLink::Endpoint{r.dev, r.stream}, slot_bytes,
                                              kTapSlots);
    }

    // Before a call whose taps are exported: the slot it exports into, once the slot's previous send
    // has read it. Outside any graph capture.
    void remote_begin(int slot) {
        remote->slot = slot;
        remote->link->acquire(slot);
    }

    // After a call's work is enqueued on the stream (outside any capture): its positions to the
    // drafter's device, its taps over the link, and the injection on the drafter's stream.
    void remote_send(Session& session, int t, bool chunk, int first) {
        Remote& r = *remote;
        const std::size_t plane = std::size_t(t) * hidden;
        const int taps          = drafter->taps();
        {
            CudaDeviceScope scope(r.dev);
            CUDA_CHECK(cudaMemcpyAsync(r.positions.data(), host_rows.data() + max_rows,
                                       std::size_t(t) * 4, cudaMemcpyHostToDevice, r.stream));
        }
        r.link->send(r.slot, r.exported[std::size_t(r.slot)].data(),
                     r.received[std::size_t(r.slot)].data(), std::size_t(taps) * plane * 4);
        CudaDeviceScope scope(r.dev);
        kern::Rows rows;
        rows.positions = static_cast<const std::int32_t*>(r.positions.data());
        rows.tokens    = t;
        rows.chunk     = chunk;
        rows.first     = first;
        const auto* received = static_cast<const float*>(r.received[std::size_t(r.slot)].data());
        drafter->inject(*session.draft_,
                        {&rows, t, chunk, std::int64_t(plane), received,
                         received + std::size_t(taps - 1) * plane});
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
    const bool q_plane = !session.store->kq.empty() &&
                          session.store->kq[pi].coding != kv128::KvCoding::F16;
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
        if (q_plane) { ka.k_plane = session.store->kq[pi]; ka.v_plane = session.store->vq[pi]; }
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
        aa.k_plane = q_plane ? session.store->kq[pi] : f16_plane(aa.k_cache, aa.head_stride);
        aa.v_plane = q_plane ? session.store->vq[pi] : f16_plane(aa.v_cache, aa.head_stride);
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
    // A drafter's taps: workspace for a local one, the call's export slot for a remote one.
    float* taps = nullptr;
    if (drafter) {
        taps = remote ? static_cast<float*>(remote->exported[std::size_t(remote->slot)].data())
                      : ws_f32(std::size_t(drafter->taps() - 1) * std::size_t(c.plane));
    }
    for (std::size_t v = 0; v < visits.size(); ++v) {
        visit(session, v, c);
        if (state_probe) {
            cudaStreamSynchronize(stream);
            state_probe(EditSite::Residual, v, c.state[st.cur], std::size_t(t));
        }
        if (drafter && drafter->tap_after(v) >= 0) {  // the state this visit leaves, a drafter tap
            cudaMemcpyAsync(taps + std::size_t(drafter->tap_after(v)) * std::size_t(c.plane),
                            c.state[st.cur], std::size_t(c.plane) * 4, cudaMemcpyDeviceToDevice,
                            stream);
        }
    }
    if (drafter && remote) {  // the final hidden state, the last tap, after the stored ones
        cudaMemcpyAsync(taps + std::size_t(drafter->taps() - 1) * std::size_t(c.plane), c.ffn_f32,
                        std::size_t(c.plane) * 4, cudaMemcpyDeviceToDevice, stream);
    } else if (drafter) {
        drafter->inject(*session.draft_, {&c.rows, c.t, c.chunk, c.plane, taps, c.ffn_f32});
    }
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
    if (remote) {
        remote_begin(remote->prefill_slot);
        remote->prefill_slot = (remote->prefill_slot + 1) % kTapSlots;
    }
    run_call(session, c, images);
    if (remote) { remote_send(session, t, true, int(first)); }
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
    // A remote drafter's taps are exported into slot 0 (baked into a captured graph) and sent after it.
    if (remote) { remote_begin(0); }
    if (graph.ready && graph.session != session.id()) { graph.ready = false; }
    if (graph.ready) {
        graph.executable.launch(stream);
        if (remote) { remote_send(session, t, false, 0); }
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
        if (remote) { remote_send(session, t, false, 0); }
        return;
    }
    decode_body(session, t, with_argmax);
    if (remote) { remote_send(session, t, false, 0); }
}

// ---- public API ------------------------------------------------------------------------------

Executor::Executor(const Config& cfg, std::span<const BoundWeight> weights,
                   DeviceContext& device, cudaStream_t stream, std::uint32_t max_context,
                   KvEncoding kv_encoding, std::uint32_t max_rows,
                   std::shared_ptr<const ResidualEdit> residual_edit,
                   std::uint32_t vision_max_patches, DeviceContext* vision_device,
                   const RemoteDrafter* remote_drafter)
    : impl(std::make_unique<Impl>(cfg, weights, device, stream, max_context, kv_encoding, max_rows,
                                  std::move(residual_edit), vision_max_patches, vision_device,
                                  remote_drafter)) {}

Executor::~Executor() = default;

std::unique_ptr<Session> Executor::make_session() const {
    Impl& im     = *impl;
    auto session = std::make_unique<Session>(im.config, im.dev, im.visits.size(), im.max_ctx,
                                             im.kv_encoding, im.max_rows, !im.remote);
    if (im.remote) {
        CudaDeviceScope scope(im.remote->dev);
        session->draft_ = std::make_unique<DraftSession>(im.config, im.remote->dev, im.max_ctx);
    }
    return session;
}

void Executor::reset(Session& session) {
    Session::Storage& store = *session.store;
    // The state a new Session starts from: every plane and history zero. The planes, and so the
    // captured decode graph that addresses them, stay.
    for (DeviceBuffer* buffer : {&store.kv_planes, &store.history, &store.kv_quant}) {
        if (buffer->size() != 0) {
            cudaMemsetAsync(buffer->data(), 0, buffer->size(), impl->stream);
        }
    }
    if (session.draft_ && impl->remote) {
        CudaDeviceScope scope(impl->remote->dev);
        session.draft_->reset(impl->remote->stream);
    } else if (session.draft_) {
        session.draft_->reset(impl->stream);
    }
    session.length_ = 0;
    impl->verified_rows = 0;
}

namespace {

struct Region {
    void* ptr         = nullptr;
    std::size_t bytes = 0;
};

} // namespace

// Copies the last `kept` positions before `position` of one ring plane ([heads][slots][128] halves, position p
// in slot p % slots) into (to_buffer) or out of `packed` ([heads][kept][128]), as one or two runs of slots.
static void copy_ring(__half* plane, int slots, std::int64_t head_stride, std::size_t heads, std::size_t kept,
               std::uint32_t position, char* packed, bool to_buffer, cudaStream_t stream) {
    const std::size_t count = std::min<std::size_t>(position, kept);
    if (count == 0) { return; }
    const std::size_t first     = (position - count) % std::size_t(slots);
    const std::size_t head_run  = std::min<std::size_t>(count, std::size_t(slots) - first);
    const std::size_t row_bytes = kHead * sizeof(__half);
    const std::size_t pack_pitch = kept * row_bytes, plane_pitch = std::size_t(head_stride) * sizeof(__half);
    const auto copy = [&](std::size_t slot, std::size_t index, std::size_t run) {
        char* in_plane = reinterpret_cast<char*>(plane + slot * kHead);
        char* in_pack  = packed + index * row_bytes;
        CUDA_CHECK(to_buffer ? cudaMemcpy2DAsync(in_pack, pack_pitch, in_plane, plane_pitch, run * row_bytes, heads,
                                                 cudaMemcpyDeviceToHost, stream)
                             : cudaMemcpy2DAsync(in_plane, plane_pitch, in_pack, pack_pitch, run * row_bytes, heads,
                                                 cudaMemcpyHostToDevice, stream));
    };
    copy(first, 0, head_run);
    if (head_run < count) { copy(0, head_run, count - head_run); }
}

// The access the checkpoint has to a Session's and a DraftSession's storage.
struct CheckpointRegions {
    // Copies the target's part of the Session into (to_buffer) or out of `buffer`, laid out as
    // target_checkpoint_sizes(): the histories whole, each sliding ring's kept positions packed.
    static void copy_target(const Config& cfg, const Session& session, PinnedHostBuffer& buffer, std::uint32_t position,
                            std::uint32_t max_rows, bool to_buffer, cudaStream_t stream) {
        Session::Storage& store = *session.store;
        const auto sizes        = target_checkpoint_sizes(cfg, max_rows);
        char* const base        = static_cast<char*>(buffer.data());
        char* at                = base;
        std::size_t next        = 0;
        const auto take         = [&] {
            char* out = at;
            at += aligned(sizes[next++]);
            return out;
        };
        char* const history = take();
        CUDA_CHECK(cudaMemcpyAsync(to_buffer ? history : static_cast<char*>(store.history.data()),
                                   to_buffer ? static_cast<char*>(store.history.data()) : history, sizes[0],
                                   to_buffer ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, stream));
        const std::size_t kept  = kept_ring_positions(cfg, max_rows);
        const std::size_t heads = cfg.num_key_value_heads;
        for (std::size_t v = 0; v < store.ring.size(); ++v) {
            if (store.ring[v] == 0) { continue; }
            for (__half* plane : {store.kp[v], store.vp[v]}) {
                copy_ring(plane, store.ring[v], store.head_stride[v], heads, kept, position, take(), to_buffer, stream);
            }
        }
        if (next != sizes.size() || std::size_t(at - base) != buffer.size()) {
            throw std::logic_error("inkling2 checkpoint: target regions differ from their plan");
        }
    }

    static std::vector<Region> draft(const Config& cfg, DraftSession& draft) {
        const auto sizes = draft_checkpoint_sizes(cfg);
        std::vector<Region> out{{draft.contexts_.data(), sizes[0]}};
        std::size_t next = 1;
        for (std::size_t l = 0; l < draft.ring_.size(); ++l) {
            if (draft.ring_[l] == 0) { continue; }
            out.push_back({draft.k_[l], sizes[next++]});
            out.push_back({draft.v_[l], sizes[next++]});
        }
        if (next != sizes.size()) { throw std::logic_error("inkling2 checkpoint: drafter regions differ from their plan"); }
        return out;
    }
};

namespace {

// Copies the regions into (to_buffer) or out of (!to_buffer) `buffer` in their order, on `stream`.
void copy_regions(const std::vector<Region>& regions, PinnedHostBuffer& buffer, bool to_buffer,
                  cudaStream_t stream) {
    std::size_t offset = 0;
    for (const Region& r : regions) {
        void* inside = static_cast<char*>(buffer.data()) + offset;
        CUDA_CHECK(cudaMemcpyAsync(to_buffer ? inside : r.ptr, to_buffer ? r.ptr : inside, r.bytes,
                                   to_buffer ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, stream));
        offset += aligned(r.bytes);
    }
    if (offset != buffer.size()) { throw std::logic_error("inkling2 checkpoint: buffer differs from its regions"); }
}

} // namespace

std::unique_ptr<SessionCheckpoint> Executor::make_checkpoint(const Session& session) const {
    Impl& im = *impl;
    if (session.store->kv_quant.size() == 0) {
        throw std::logic_error("inkling2 checkpoint: needs a quantized KV encoding");
    }
    std::unique_ptr<SessionCheckpoint> out(new SessionCheckpoint());
    out->store->target = PinnedHostBuffer(aligned_total(target_checkpoint_sizes(im.config, im.max_rows)));
    if (session.draft_) { out->store->drafter = PinnedHostBuffer(draft_checkpoint_bytes(im.config)); }
    return out;
}

void Executor::save(const Session& session, SessionCheckpoint& checkpoint) {
    Impl& im = *impl;
    synchronize_drafter();
    CUDA_CHECK(cudaStreamSynchronize(im.stream));
    CheckpointRegions::copy_target(im.config, session, checkpoint.store->target, session.length(),
                                   im.max_rows, true, im.stream);
    CUDA_CHECK(cudaStreamSynchronize(im.stream));
    if (session.draft_) {
        if (im.remote) {
            CudaDeviceScope scope(im.remote->dev);
            copy_regions(CheckpointRegions::draft(im.config, *session.draft_), checkpoint.store->drafter, true,
                         im.remote->stream);
            CUDA_CHECK(cudaStreamSynchronize(im.remote->stream));
        } else {
            copy_regions(CheckpointRegions::draft(im.config, *session.draft_), checkpoint.store->drafter, true, im.stream);
            CUDA_CHECK(cudaStreamSynchronize(im.stream));
        }
    }
    checkpoint.position_ = session.length();
}

void Executor::restore(Session& session, const SessionCheckpoint& checkpoint) {
    Impl& im                 = *impl;
    const std::uint32_t at   = checkpoint.position_;
    if (at == 0 || at > im.max_ctx) { throw std::invalid_argument("inkling2 restore: checkpoint position is outside the context"); }
    synchronize_drafter();
    CUDA_CHECK(cudaStreamSynchronize(im.stream));
    Session::Storage& store = *session.store;
    CheckpointRegions::copy_target(im.config, session, checkpoint.store->target, at, im.max_rows, false, im.stream);
    // The full visits' planes hold every position: keep [0, at), zero the rest, as reset() leaves them.
    const std::size_t heads = im.config.num_key_value_heads;
    const std::size_t rest  = std::size_t(im.max_ctx - at);
    for (std::size_t v = 0; v < im.visits.size(); ++v) {
        if (store.ring[v] != 0 || rest == 0) { continue; }
        for (const kv128::KvPlaneView* plane : {&store.kq[v], &store.vq[v]}) {
            CUDA_CHECK(cudaMemset2DAsync(plane->codes + std::size_t(at) * std::size_t(plane->code_row),
                                         std::size_t(plane->code_head), 0, rest * std::size_t(plane->code_row),
                                         heads, im.stream));
            CUDA_CHECK(cudaMemset2DAsync(plane->scales + std::size_t(at) * std::size_t(plane->scale_row),
                                         std::size_t(plane->scale_head), 0, rest * std::size_t(plane->scale_row),
                                         heads, im.stream));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(im.stream));
    if (session.draft_) {
        const auto restore_draft = [&](cudaStream_t stream) {
            DraftSession& draft = *session.draft_;
            copy_regions(CheckpointRegions::draft(im.config, draft), checkpoint.store->drafter,
                         false, stream);
            for (std::size_t l = 0; l < draft.ring_.size(); ++l) {
                if (draft.ring_[l] != 0 || rest == 0) { continue; }
                for (__half* plane : {draft.k_[l], draft.v_[l]}) {
                    CUDA_CHECK(cudaMemset2DAsync(plane + std::size_t(at) * kHead,
                                                 std::size_t(draft.head_stride_[l]) * sizeof(__half), 0,
                                                 rest * kHead * sizeof(__half),
                                                 im.config.dspark->num_key_value_heads, stream));
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
        };
        if (im.remote) {
            CudaDeviceScope scope(im.remote->dev);
            restore_draft(im.remote->stream);
        } else {
            restore_draft(im.stream);
        }
    }
    session.length_     = at;
    im.verified_rows    = 0;
}

// ---- Host copies of a prefix ---------------------------------------------------------------

namespace {

// One strided piece of a full visit's plane (or of a drafter layer's): `heads` rows of `width` bytes at
// `device` pitch `pitch`, stored packed at `offset` in the host copy.
struct PlanePiece {
    char* device        = nullptr;
    std::size_t pitch   = 0;
    std::size_t width   = 0;
    std::size_t heads   = 0;
    std::size_t offset  = 0;
    bool drafter        = false;
};

} // namespace

struct PrefixPieces {
    // The pieces after `offset` bytes of checkpoint buffers, in the order prefix_host_bytes() counts them.
    static std::vector<PlanePiece> of(const Config& cfg, KvEncoding encoding, const Session& session,
                                      std::uint32_t end, std::size_t offset) {
        std::vector<PlanePiece> out;
        const auto add = [&](char* device, std::size_t pitch, std::size_t row, std::size_t heads, bool drafter) {
            PlanePiece piece{device, pitch, std::size_t(end) * row, heads, offset, drafter};
            offset += aligned(piece.width * heads);
            out.push_back(piece);
        };
        Session::Storage& store = *session.store;
        const std::size_t heads = cfg.num_key_value_heads;
        for (std::size_t v = 0; v < store.ring.size(); ++v) {
            if (store.ring[v] != 0) { continue; }
            for (const kv128::KvPlaneView* plane : {&store.kq[v], &store.vq[v]}) {
                add(reinterpret_cast<char*>(plane->codes), std::size_t(plane->code_head), std::size_t(plane->code_row), heads, false);
                add(reinterpret_cast<char*>(plane->scales), std::size_t(plane->scale_head), std::size_t(plane->scale_row), heads, false);
            }
        }
        if (session.draft_) {
            DraftSession& draft = *session.draft_;
            for (std::size_t l = 0; l < draft.ring_.size(); ++l) {
                if (draft.ring_[l] != 0) { continue; }
                for (__half* plane : {draft.k_[l], draft.v_[l]}) {
                    add(reinterpret_cast<char*>(plane), std::size_t(draft.head_stride_[l]) * sizeof(__half),
                        kHead * sizeof(__half), cfg.dspark->num_key_value_heads, true);
                }
            }
        }
        (void)encoding;
        return out;
    }
};

std::size_t Executor::prefix_host_bytes(std::size_t slots, std::uint32_t end) const {
    const Impl& im = *impl;
    const Config& cfg = im.config;
    std::size_t total = slots * (aligned_total(target_checkpoint_sizes(cfg, im.max_rows)) +
                                 (cfg.dspark ? draft_checkpoint_bytes(cfg) : 0));
    const auto coding = coding_of(im.kv_encoding);
    const std::size_t code_row = kv128::kv_code_bytes(coding), scale_row = kv128::kv_scale_bytes(coding);
    const std::size_t heads = cfg.num_key_value_heads;
    for (const std::uint32_t layer : visit_layers(cfg)) {
        if (!cfg.is_full_attention(layer)) { continue; }
        total += 2 * (aligned(heads * end * code_row) + aligned(heads * end * scale_row));
    }
    if (cfg.dspark) {
        for (std::size_t l = 0; l < cfg.dspark->num_hidden_layers; ++l) {
            if (!cfg.dspark->full_attention[l]) { continue; }
            total += 2 * aligned(std::size_t(cfg.dspark->num_key_value_heads) * end * kHead * sizeof(__half));
        }
    }
    return total;
}

void Executor::spill(const Session& session, std::span<SessionCheckpoint* const> slots, std::uint32_t end,
                     std::byte* host, std::size_t host_bytes) {
    Impl& im = *impl;
    if (host_bytes != prefix_host_bytes(slots.size(), end) || end > im.max_ctx) {
        throw std::invalid_argument("inkling2 spill: host copy size does not match the prefix");
    }
    synchronize_drafter();
    CUDA_CHECK(cudaStreamSynchronize(im.stream));
    std::size_t offset = 0;
    const auto drafter_stream = [&]() { return im.remote ? im.remote->stream : im.stream; };
    for (SessionCheckpoint* slot : slots) {
        std::memcpy(host + offset, slot->store->target.data(), slot->store->target.size());
        offset += aligned(slot->store->target.size());
        if (slot->store->drafter.size() != 0) {
            std::memcpy(host + offset, slot->store->drafter.data(), slot->store->drafter.size());
            offset += aligned(slot->store->drafter.size());
        }
    }
    const auto pieces = PrefixPieces::of(im.config, im.kv_encoding, session, end, offset);
    for (const PlanePiece& piece : pieces) {
        if (piece.width == 0) { continue; }
        std::optional<CudaDeviceScope> scope;
        if (piece.drafter && im.remote) { scope.emplace(im.remote->dev); }
        CUDA_CHECK(cudaMemcpy2DAsync(host + piece.offset, piece.width, piece.device, piece.pitch, piece.width,
                                     piece.heads, cudaMemcpyDeviceToHost,
                                     piece.drafter ? drafter_stream() : im.stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(im.stream));
    if (im.remote) {
        CudaDeviceScope scope(im.remote->dev);
        CUDA_CHECK(cudaStreamSynchronize(im.remote->stream));
    }
}

void Executor::unspill(Session& session, std::span<SessionCheckpoint* const> slots,
                       std::span<const std::uint32_t> positions, std::uint32_t end, const std::byte* host,
                       std::size_t host_bytes) {
    Impl& im = *impl;
    if (host_bytes != prefix_host_bytes(slots.size(), end) || end > im.max_ctx || positions.size() != slots.size()) {
        throw std::invalid_argument("inkling2 unspill: host copy size does not match the prefix");
    }
    synchronize_drafter();
    CUDA_CHECK(cudaStreamSynchronize(im.stream));
    std::size_t offset = 0;
    const auto drafter_stream = [&]() { return im.remote ? im.remote->stream : im.stream; };
    for (std::size_t i = 0; i < slots.size(); ++i) {
        SessionCheckpoint* slot = slots[i];
        std::memcpy(slot->store->target.data(), host + offset, slot->store->target.size());
        offset += aligned(slot->store->target.size());
        if (slot->store->drafter.size() != 0) {
            std::memcpy(slot->store->drafter.data(), host + offset, slot->store->drafter.size());
            offset += aligned(slot->store->drafter.size());
        }
        slot->position_ = positions[i];
    }
    const auto pieces = PrefixPieces::of(im.config, im.kv_encoding, session, end, offset);
    for (const PlanePiece& piece : pieces) {
        if (piece.width == 0) { continue; }
        std::optional<CudaDeviceScope> scope;
        if (piece.drafter && im.remote) { scope.emplace(im.remote->dev); }
        CUDA_CHECK(cudaMemcpy2DAsync(piece.device, piece.pitch, host + piece.offset, piece.width, piece.width,
                                     piece.heads, cudaMemcpyHostToDevice,
                                     piece.drafter ? drafter_stream() : im.stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(im.stream));
    if (im.remote) {
        CudaDeviceScope scope(im.remote->dev);
        CUDA_CHECK(cudaStreamSynchronize(im.remote->stream));
    }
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
    return impl->drafter ? impl->drafter->draft_width() : 0;
}

void Executor::draft(Session& session, std::int32_t anchor, std::span<std::int32_t> drafts,
                     std::span<float> confidence) {
    Impl& im = *impl;
    if (!im.drafter) { throw std::logic_error("inkling2: an executor without the DSpark drafter"); }
    if (im.remote) {
        CudaDeviceScope scope(im.remote->dev);
        im.drafter->draft(*session.draft_, anchor, session.length(), drafts, confidence);
        return;
    }
    im.drafter->draft(*session.draft_, anchor, session.length(), drafts, confidence);
}

bool Executor::drafter_remote() const noexcept { return impl->remote != nullptr; }

void Executor::synchronize_drafter() {
    Impl& im = *impl;
    if (!im.remote) { return; }
    im.remote->link->synchronize();
    CudaDeviceScope scope(im.remote->dev);
    const cudaError_t error = cudaStreamSynchronize(im.remote->stream);
    if (error != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error("the DSpark drafter failed on device " +
                                 std::to_string(im.remote->dev.index()) + ": " + cudaGetErrorName(error) +
                                 ": " + cudaGetErrorString(error));
    }
}

} // namespace ninfer::models::inkling2::execution
