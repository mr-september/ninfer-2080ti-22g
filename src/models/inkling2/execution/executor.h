#pragma once

// Inkling-2-Mini single-sequence executor.
//
// Drives the fused decode and prefill kernels (execution/vendor/models/inkling2/kernels.h) and the
// ggml-derived block-quant reader (bridge/) for projections and experts over the weights of the
// artifact store. The visit order is port/m3/visit-flow.md.
//
// Cross-token state: per-visit K/V (full-attention visits in F16 planes, or in MXFP8 or INT8 planes with
// the MXFP8 option; sliding visits in F16 rings of window + max_rows slots) and the convolution
// histories per visit. Per-token state (residual bank, messages, controller ranks) is call
// scratch: nothing else persists across tokens, the rank state is recomputed per call from
// x + messages.

#include "core/device.h"
#include "core/device_link.h"
#include "models/inkling2/load/bindings.h"
#include "models/inkling2/port_config.h"
#include "models/inkling2/residual_edit.h"
#include "models/inkling2/weights.h"
#include "models/common/bindings.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models::inkling2::execution {

// Storage of a full-attention visit's K/V (sliding visits always keep F16 rings): F16 planes, or
// quantized planes of 132 bytes a row of 128 values: MXFP8 (E4M3 over a UE8M0 scale per 32 values)
// or INT8 (symmetric, an FP16 scale per 64 values).
enum class KvEncoding : std::uint8_t { F16, Mxfp8, Int8 };

class Session;       // owns KV planes, conv histories; one per sequence
struct CheckpointRegions;
struct PrefixPieces;
class SessionCheckpoint;  // a copy of the part of a Session that exists only at its current end
class DraftSession;  // the drafter's per-sequence state, owned by a Session of a model with the drafter

// The DSpark drafter on another device than the executor's: that device's context (its stream and
// execution view), the objects the drafter reads there (its own, and the target's embedding table,
// embedding norm and LM head, loaded on that device: the drafter embeds the anchor and scores its rows
// with them) and the link backend its inputs travel over. The Program loads the weights and owns them
// for the executor's life; the thread keeps its device, and every call into the drafter selects the
// drafter's device for its duration.
struct RemoteDrafter {
    DeviceContext* device = nullptr;
    std::span<const BoundWeight> weights;
    DeviceLinkBackend backend = DeviceLinkBackend::HostStaged;
};

// An image's rows in a prompt call: the call's rows from `row` on, as many as `embeddings` holds
// (BF16 [rows][hidden] in host memory, a slice of the span encode_image() wrote). They take the place
// of their tokens' embeddings (the placeholder tokens', after the embedding norm).
struct ImageRows {
    std::uint32_t row = 0;
    std::span<const std::uint16_t> embeddings;
};

// Rows per call. A call carries up to `max_rows` rows of one sequence; the Session's sliding rings
// hold window + max_rows slots so that a call's writes never reach a key an earlier row of the same
// call still reads, and its convolution histories hold kVerifyRows + 3 slots (a call of w rows
// reads the 3 positions before its first row while writing w slots; w <= kVerifyRows).
inline constexpr std::uint32_t kVerifyRows   = 8;   // widest speculative verification
inline constexpr std::uint32_t kPrefillChunk = 2048; // prompt rows per prefill call (default and maximum)

// Receives the logits rows [first_row, first_row + rows) of a prefill call (indices into the call's
// tokens) as device bf16 [rows][unpadded_vocab_size], after the compute stream has drained; the
// buffer is valid only during the callback.
using LogitSink = std::function<void(std::size_t first_row, std::size_t rows, const void* logits)>;
inline constexpr std::size_t kLastRow = std::numeric_limits<std::size_t>::max();

class Executor {
public:
    struct Impl;  // visible so Session can befriend it (Storage access)

    Executor(const Config&, std::span<const BoundWeight>, DeviceContext&, cudaStream_t,
             std::uint32_t max_context, KvEncoding kv_encoding = KvEncoding::F16,
             std::uint32_t max_rows = kVerifyRows,
             std::shared_ptr<const ResidualEdit> residual_edit = {},
             std::uint32_t vision_max_patches                  = 0,
             DeviceContext* vision_device                      = nullptr,
             const RemoteDrafter* remote_drafter               = nullptr);
    ~Executor();

    [[nodiscard]] std::unique_ptr<Session> make_session() const;

    // Returns the Session to the state of a new one (length 0, every plane and history zero),
    // asynchronously on the executor's stream. The decode graph captured for it stays valid.
    void reset(Session&);

    // Prefix reuse. A Session's full-attention planes (and the drafter's) hold every position, so the
    // positions below a point stay as they are while later ones are written; what exists only at the
    // current end is the sliding visits' rings, the convolution histories and the drafter's rings and
    // context rows. make_checkpoint() allocates a copy of those in pinned host memory, save()
    // fills it at the Session's length, and restore() returns the Session to that length: it writes
    // the copy back and zeroes the planes from there on, so the Session equals one that prefilled the
    // first `position` tokens from reset, provided the planes below it still hold those tokens' K/V.
    // All three wait for the work they depend on and are synchronous. A KV encoding of F16 has no
    // checkpoint (its full visits share the rings' buffer).
    [[nodiscard]] std::unique_ptr<SessionCheckpoint> make_checkpoint(const Session&) const;
    void save(const Session&, SessionCheckpoint&);
    void restore(Session&, const SessionCheckpoint&);

    // Moving a prefix to host memory and back, so that another sequence can use the Session meanwhile:
    // spill() writes the buffers of `slots` and the planes [0, planes_end) of the full visits (the target's
    // and the drafter's) into `host`, which is prefix_host_bytes(slots.size(), planes_end) bytes (pinned
    // memory copies at link speed), and unspill() reads them back and gives each slot its position. The
    // Session's length and rings are untouched: restore() from a slot continues the sequence.
    [[nodiscard]] std::size_t prefix_host_bytes(std::size_t slots, std::uint32_t planes_end) const;
    void spill(const Session&, std::span<SessionCheckpoint* const> slots, std::uint32_t planes_end,
               std::byte* host, std::size_t host_bytes);
    void unspill(Session&, std::span<SessionCheckpoint* const> slots, std::span<const std::uint32_t> positions,
                 std::uint32_t planes_end, const std::byte* host, std::size_t host_bytes);

    // One decode step for a single sequence: 48 visits, then the fused output mix + head.
    void decode_step(Session&, std::uint32_t token, std::int64_t position);

    // Prompt rows through the matrix routes (mmq, moe_matrix) and multi-query attention, in chunks of
    // at most max_rows rows (the constructor's), leaving the Session as `tokens.size()` decode steps
    // would. start_pos must equal session.length(); rows sit at start_pos + i. Logits are produced
    // for rows [logits_from, tokens.size()) (kLastRow: the last row only): delivered to `sink` in
    // head batches (required unless only the last row is asked for); the last row's also lands in
    // logits(). Numerics differ from decode_step's (accumulation order, q8_1 matrix activations).
    void prefill(Session&, std::span<const std::uint32_t> tokens, std::int64_t start_pos,
                 std::size_t logits_from = kLastRow, const LogitSink& sink = {},
                 std::span<const ImageRows> images = {});

    // Images (the constructor's vision_max_patches > 0, the config carrying the tower): `vision_device`,
    // when not null, is the context of the device that holds the tower, its scratch and its stream (the
    // calling thread keeps its device; every call that touches them selects that device for its
    // duration); the staging of image rows stays on the executor's device. `vision()` is
    // whether the executor takes images at all, in which case it holds the staging of the rows of an
    // image on their way into a prompt chunk. The tower itself is the caller's to supply and take
    // back, so that it can sit outside the device while unused:
    //   bind_vision(weights)           builds the tower over the vision component's weights
    //                                  (`vision_bound()`); the weights must outlive the binding;
    //   acquire_vision_scratch(n)      the workspace, patches and rows for images of up to n patches
    //                                  (n at most the constructor's capacity); throws
    //                                  DeviceAllocationError and then holds nothing;
    //   release_vision_scratch()       frees it after the stream has drained;
    //   unbind_vision()                drains the stream, frees the scratch and the tower, after
    //                                  which the weights may go.
    // encode_image needs all three: the rows of an image of grid_w x grid_h patches (BF16
    // [grid_h * grid_w][patch^2 * 3], row-major, each patch's values by row, column, channel) into
    // `rows` (BF16 [span][hidden], host memory), which must hold them; returns their count once they
    // have arrived. Takes the executor's stream. A prefill call's `images` need only `vision()`: their
    // rows are already in host memory.
    [[nodiscard]] bool vision() const noexcept;
    [[nodiscard]] bool vision_bound() const noexcept;
    void bind_vision(std::span<const BoundWeight> weights);
    void unbind_vision() noexcept;
    void acquire_vision_scratch(std::uint32_t patches);
    void release_vision_scratch() noexcept;
    std::uint32_t encode_image(std::span<const std::uint16_t> patches, int grid_w, int grid_h,
                               std::span<std::uint16_t> rows);

    // Verifies tokens.size() (1 to kVerifyRows, at most the executor's max_rows) rows of one sequence: the
    // anchor (the token at position start_pos, which no call has run yet) and the draft tokens after it,
    // as decode rows in one graph-captured pass (the vector kernels, which compute each row as a decode
    // step does: row i's logits equal those of the decode step at start_pos + i after the rows before it).
    // start_pos must equal session.length(). Fills greedy[i], the first maximum of row i's logits, and
    // returns when it is on the host; the rows' logits stay on the device (logits(i)). Writes only
    // position-indexed state (K/V planes and rings, convolution histories, the drafter's caches at the
    // rows' positions) and leaves the session's length: commit() sets it.
    void verify(Session&, std::span<const std::uint32_t> tokens, std::int64_t start_pos,
                std::span<std::int32_t> greedy);

    // Accepts the first `accepted_rows` (1 to the verified rows) of the last verification: the session is
    // then exactly as after that many decode steps, with no restore, because everything a call writes is
    // indexed by position and rewritten by the next call over those positions (the rejected rows' K/V,
    // histories and drafter context lie past the new length and are never read before then). Rows that
    // are not committed are simply verified again by the next round.
    void commit(Session&, std::size_t accepted_rows);

    // The last decode step's (or prefill's last row's) logits, or with `row` the last verification's row (bf16,
    // unpadded_vocab_size values, the scored vocabulary: the donor head is cut there).
    [[nodiscard]] const void* logits(std::size_t row = 0) const noexcept;

    // Calls `probe(site, visit, x, rows)` in every later prefill or decode call (not under a captured
    // graph: use it with prefill), once the stream has drained, with the device FP32 rows
    // ([rows][hidden_size]) at each site, after that site's edit: EditSite::AttnOut after the
    // attention output projection of every visit, EditSite::Residual after each visit. For calibration.
    using StateProbe =
        std::function<void(EditSite site, std::size_t visit, const float* x, std::size_t rows)>;
    void set_state_probe(StateProbe);

    // The physical layer a visit runs (visits in order: 0..5, 6..17 three times, 18..23).
    [[nodiscard]] std::uint32_t visit_layer(std::size_t visit) const;
    [[nodiscard]] std::size_t visit_count() const noexcept;

    // The DSpark drafter (Config::dspark; with it, every prefill and decode_step also extends the
    // Session's drafter caches from the tapped states of its rows). The most drafts a call proposes,
    // the drafter's block less its anchor row; 0 without the drafter.
    [[nodiscard]] std::uint32_t draft_width() const noexcept;

    // With a RemoteDrafter: a call's taps are exported into a slot of the executor's device, copied over
    // the link and injected on the drafter's device, after the call's kernels and on the link's and the
    // drafter's streams, so that the call's own graph holds only the export copies. Throws DeviceLinkError
    // or std::runtime_error naming the device when the link or the drafter's device fails.
    [[nodiscard]] bool drafter_remote() const noexcept;
    // The host waits for the drafter's device and the link to finish what is enqueued (nothing
    // without a RemoteDrafter).
    void synchronize_drafter();

    // Proposes drafts.size() tokens (1..draft_width()) after `anchor`, the token at position
    // session.length() that no call has run yet, with each draft's probability under the drafter's
    // corrected head logits. Needs the session's committed tokens run through prefill and decode_step
    // (length >= 1), and room for the block's rows past length. Writes only the drafter's block
    // rows, which the next call over those positions overwrites; returns once the drafts are on the
    // host.
    void draft(Session&, std::int32_t anchor, std::span<std::int32_t> drafts,
               std::span<float> confidence);

private:
    std::unique_ptr<Impl> impl;
};

// Owns the cross-token state of one sequence.
class Session {
public:
    // `drafter_local` false: the DraftSession is not allocated here (Executor::make_session puts it on the
    // drafter's device) and device_bytes() leaves it out.
    Session(const Config&, Device, std::size_t visits, std::uint32_t max_context,
            KvEncoding kv_encoding, std::uint32_t max_rows, bool drafter_local = true);
    ~Session();
    [[nodiscard]] std::uint32_t length() const noexcept { return length_; }
    [[nodiscard]] std::uint64_t id() const noexcept { return id_; }  // unique per Session
    void advance(std::uint32_t steps) noexcept { length_ += steps; }
    [[nodiscard]] std::size_t device_bytes() const noexcept;  // planes, histories, MXFP8 planes (and a local drafter's caches)
    // The drafter's caches wherever they live (0 without a drafter).
    [[nodiscard]] std::size_t draft_bytes() const noexcept;

private:
    friend struct Executor::Impl;
    friend class Executor;
    friend struct CheckpointRegions;
    friend struct PrefixPieces;
    std::uint32_t length_ = 0;
    std::uint64_t id_;
    struct Storage;
    std::unique_ptr<Storage> store;   // KV planes + conv histories (site-addressed)
    std::unique_ptr<DraftSession> draft_;  // the DSpark drafter's context K/V (Config::dspark)
    bool draft_local_ = true;              // draft_ is on this Session's device
};

// What Executor::save() copies out of a Session: see Executor::make_checkpoint().
class SessionCheckpoint {
public:
    ~SessionCheckpoint();
    // The Session length it was saved at; 0 before the first save().
    [[nodiscard]] std::uint32_t position() const noexcept { return position_; }
    // Pinned host bytes it holds.
    [[nodiscard]] std::size_t host_bytes() const noexcept;

private:
    friend class Executor;
    SessionCheckpoint();
    struct Storage;
    std::unique_ptr<Storage> store;
    std::uint32_t position_ = 0;
};

// Device bytes of the vision scratch (workspace, patches, the rows the tower makes) for images of up
// to `max_patches` patches, and of the staging that an executor with `vision()` always holds.
[[nodiscard]] std::size_t vision_scratch_bytes(const VisionConfig&, std::uint32_t max_patches);
[[nodiscard]] std::size_t vision_stage_bytes(const VisionConfig&, std::uint32_t max_rows);

// Device bytes a Session of these parameters allocates (equal to Session::device_bytes()).
[[nodiscard]] std::size_t session_device_bytes(const Config&, std::uint32_t max_context,
                                               KvEncoding kv_encoding, std::uint32_t max_rows,
                                               bool with_drafter = true);

// Pinned host bytes of a SessionCheckpoint of these parameters (equal to host_bytes()); the drafter's part is
// draft_checkpoint_bytes(). A checkpoint lives in host memory: saving and restoring it is a copy of a few
// hundred MiB over PCIe, and it takes no device memory.
[[nodiscard]] std::size_t checkpoint_host_bytes(const Config&, std::uint32_t max_rows);
[[nodiscard]] std::size_t draft_checkpoint_bytes(const Config&);

// What the drafter on another device holds there besides its weights, and what its inputs take on
// the executor's device, for calls of up to `chunk` rows: sums of the allocations the Executor makes,
// computed from the config alone (the workspace and projection are bounds: Q8_0 drafter matrices, the
// largest key split count).
struct RemoteDrafterPlan {
    std::size_t tables    = 0;   // the folded head: M [vocab][rank] BF16 and c [vocab] FP32
    std::size_t session   = 0;   // the drafter's context K/V and head context rows for max_context
    std::size_t workspace = 0;   // the drafter's arena
    std::size_t receive   = 0;   // the landing slots of the taps
    std::size_t other     = 0;   // row ids, positions and the draft block's staging
    std::size_t slot_bytes = 0;  // one slot: the taps of `chunk` rows
    std::size_t export_bytes = 0; // the executor's device: the slots the taps are exported into
    [[nodiscard]] std::size_t drafter_device_bytes() const noexcept {
        return tables + session + workspace + receive + other;
    }
};
inline constexpr int kTapSlots = 2;
// Checkpoints a Program keeps: the end of the last prompt and its message marker.
inline constexpr std::size_t kCheckpointSlots = 2;
[[nodiscard]] RemoteDrafterPlan remote_drafter_plan(const Config&, std::uint32_t max_context,
                                                    std::uint32_t chunk);
// The scratch a Program of a drafter on another device no longer holds on the executor's device: the
// drafter's injection and draft workspace (a lower bound, for the least key split count).
[[nodiscard]] std::size_t local_drafter_workspace_bytes(const Config&, std::uint32_t chunk);

} // namespace ninfer::models::inkling2::execution
