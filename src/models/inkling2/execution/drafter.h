#pragma once

// The DSpark drafter of Inkling-2-Mini: its weights (bound objects of the artifact's `dspark`
// component), its per-sequence state (DraftSession: the layers' context K/V and the recurrent head's
// context rows), the workspace it plans and the two device passes: `inject` writes a call's tapped
// target states into the drafter's context, `draft` proposes a block of tokens.
//
// A Drafter runs on the device and stream of the DrafterRuntime it is given and takes its scratch
// from the arena it is lent. The target's embedding table and LM head (DrafterTarget) are read, not
// owned; the folded head tables are the Drafter's own.

#include "core/arena.h"
#include "core/buffer.h"
#include "core/device.h"
#include "models/inkling2/execution/common.h"
#include "models/inkling2/port_config.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::inkling2::execution {

// The drafter's cache slots: a full layer holds every position, a sliding one its window and the
// kHistory positions past it (a block's eight rows are written while its keys, the last row's
// window + block, are still read).
[[nodiscard]] int draft_slots(const DSparkConfig& dc, std::size_t layer, std::uint32_t max_context);

// The scratch of a call's injection and of a draft block, for calls of up to `rows` rows, as the sum of
// the executor's per-piece rounding (`round_up(bytes, 256) + 256` per piece); `splits_full` is a full
// visit's key split count. A function of the config alone, so a plan can size it before anything is
// loaded. `drafter_projection_estimate` is the most a layer's context projection holds at once, for
// Q8_0 matrices (the converter's drafter tier); Drafter::projection_bytes is the exact value.
[[nodiscard]] std::size_t drafter_workspace_bytes(const Config&, std::size_t rows, int splits_full);
[[nodiscard]] std::size_t drafter_projection_estimate(const Config&, std::size_t rows);

struct CheckpointRegions;
struct PrefixPieces;

// The state of one sequence in the drafter: per layer K then V halves [kv heads][slots][128] and
// the recurrent head's kHistory FP32 context rows.
class DraftSession {
public:
    DraftSession(const Config&, Device, std::uint32_t max_context);

    // Device bytes of a DraftSession of these parameters (equal to device_bytes()).
    [[nodiscard]] static std::size_t bytes_for(const Config&, std::uint32_t max_context);

    [[nodiscard]] std::size_t device_bytes() const noexcept { return kv_.size() + contexts_.size(); }

    // Zeroes both buffers asynchronously on `stream`.
    void reset(cudaStream_t stream);

private:
    friend class Drafter;
    friend class Executor;
    friend struct CheckpointRegions;
    friend struct PrefixPieces;
    DeviceBuffer kv_, contexts_;
    std::vector<__half*> k_, v_;
    std::vector<int> ring_;                 // 0 full, else the slots of a sliding layer
    std::vector<std::int64_t> head_stride_;
};

// What the drafter reads of the target model. Pointers refer to objects the target owns and that
// outlive the Drafter.
struct DrafterTarget {
    const Weight* embed_table = nullptr;   // the target's token embedding
    const Mat*    head_mat    = nullptr;   // the target's LM head
    const float*  embed_norm  = nullptr;   // the target's embedding norm
    std::size_t   visits      = 0;         // target visits
    std::vector<bool> visit_restarts;      // per visit: it restarts the core from the prelude's output
    int hidden = 0, q_heads = 0, head_dim = 0, kv_heads = 0, unpadded = 0;
    float eps = 0.0f, softcap = 0.0f;
    int splits_full = 1;                   // a full visit's key splits
    std::uint32_t max_context = 0;
};

// Where the drafter runs: its device, the stream its work is ordered on, and the identity row ids
// (i32 0, 1, 2, ...) its BF16 to FP32 conversions read.
struct DrafterRuntime {
    Device dev;
    CudaExecutionView view;
    cudaStream_t stream = nullptr;
    const std::int32_t* identity = nullptr;
};

// The target states of a call's rows that the drafter injects: `rows` (positions of the call),
// the stored taps (planes of `plane` floats apart; `taps + j * plane`) and the final hidden state.
struct DraftInject {
    const kern::Rows* rows = nullptr;
    int n = 0;
    bool chunk = false;                    // a prompt chunk (matrix route) or decode and verification rows
    std::int64_t plane = 0;
    const float* taps = nullptr;
    const float* final_tap = nullptr;
};

class Drafter {
public:
    Drafter(const Config&, const WeightTable&, DrafterTarget, DrafterRuntime);

    // The scratch of a call's injection and of a draft block, as the sum of the executor's per-piece
    // rounding (`round_up(bytes, 256) + 256` per piece) for calls of up to `rows` rows, and the most
    // the drafter's projection calls hold at once.
    [[nodiscard]] std::size_t workspace_bytes(std::size_t rows) const;
    [[nodiscard]] std::size_t projection_bytes(std::size_t rows) const;

    // Lends the arena the passes take their scratch from and builds the folded head tables, which
    // read the target's head; call once, after the weights are resident.
    void attach(DeviceArena& workspace);

    [[nodiscard]] int taps() const noexcept { return taps_; }                 // incl. the final hidden
    [[nodiscard]] int tap_after(std::size_t visit) const { return tap_after_[visit]; }
    [[nodiscard]] std::uint32_t draft_width() const noexcept { return std::uint32_t(block_ - 1); }

    // After a call: its rows' taps into the drafter's context K/V at the rows' positions and the
    // head's context rows. Position-indexed writes: rows a later call over the same positions
    // rewrites (a verification's rejected rows) leave nothing to undo.
    void inject(DraftSession&, const DraftInject&);

    // Proposes drafts.size() tokens (1..draft_width()) after `anchor`, the token at `first_position`
    // that no call has run yet, with each draft's probability; returns once they are on the host.
    // Throws std::runtime_error naming the device when its stream reports an error.
    void draft(DraftSession&, std::int32_t anchor, std::uint32_t first_position,
               std::span<std::int32_t> drafts, std::span<float> confidence);

private:
    struct Layer {
        Mat query, key, value, output, context_key, context_value, gate, up, down;
        const float *context_norm = nullptr, *attention_norm = nullptr, *ffn_norm = nullptr,
                    *query_norm = nullptr, *key_norm = nullptr, *context_key_norm = nullptr;
        bool full = false;
    };

    void fold_head_into_table();
    void mix_taps(DraftSession&, const kern::Rows&, int n, const float* const* taps,
                  const float* final_tap, __nv_bfloat16* out, kern::Q8Rows out_q,
                  std::int64_t q8_stride);
    void store_context(DraftSession&, std::size_t l, const kern::Rows&, int n, float* kv);
    void pass(DraftSession&, int k);
    // Layer l's context key and value rows of the n activation rows x (BF16 [hidden, n] or q8_1
    // columns) into the FP32 rows `kv`, [K; V] 2 * kvd wide.
    void project_context(bool chunk, int n, const void* x, const Layer& l, float* kv);
    void vector_f32(const Mat& m, const void* xq, int columns, float* out, int column_stride,
                    int row = 0, int rows = 0);
    void row_to_f32(const void* bf, int k, float* out, std::int64_t out_stride);
    [[nodiscard]] float* ws_f32(std::size_t n);
    [[nodiscard]] __nv_bfloat16* ws_bf16(std::size_t n);

    const Config* cfg_       = nullptr;
    const DSparkConfig* dc_ = nullptr;
    DrafterTarget target_;
    DrafterRuntime run_;
    DeviceArena* ws_ = nullptr;
    std::vector<Layer> layers_;
    const float *fuse_ = nullptr, *context_norm_ = nullptr, *final_norm_ = nullptr,
                *mask_embedding_ = nullptr, *joint_ = nullptr, *joint_bias_ = nullptr,
                *hidden_out_ = nullptr, *hidden_out_bias_ = nullptr;
    const __nv_bfloat16* markov_embed_ = nullptr;   // [unpadded][rank]
    std::vector<int> tap_after_;  // per visit: the stored tap its output is, or -1
    int taps_ = 0, block_ = 0;
    // The target head folded through the drafter's output: M = head hidden_out (BF16
    // [unpadded][rank]) and c = head hidden_out_bias (FP32 [unpadded]), computed once.
    DeviceBuffer table_m_, table_c_;
    DeviceBuffer stage_;          // a draft call's i32 tokens | positions | sequences [block]
    DeviceBuffer state_, prev_, drafts_, confidence_;
    std::vector<std::int32_t> host_;  // staging of stage_
};

} // namespace ninfer::models::inkling2::execution
