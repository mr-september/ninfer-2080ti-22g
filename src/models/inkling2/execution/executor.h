#pragma once

// Inkling-2-Mini single-sequence executor.
//
// Drives the fused decode and prefill kernels (execution/vendor/models/inkling2/kernels.h) and the
// ggml-derived block-quant reader (bridge/) for projections and experts over the weights of the
// artifact store. The visit order is port/m3/visit-flow.md.
//
// Cross-token state: per-visit K/V (full-attention visits in F16 planes, or in MXFP8 planes with
// the MXFP8 option; sliding visits in F16 rings of window + max_rows slots) and the convolution
// histories per visit. Per-token state (residual bank, messages, controller ranks) is call
// scratch: nothing else persists across tokens, the rank state is recomputed per call from
// x + messages.

#include "core/device.h"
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

class Session;    // owns KV planes, conv histories; one per sequence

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
             std::uint32_t max_context, bool mxfp8_kv = false,
             std::uint32_t max_rows = kVerifyRows,
             std::shared_ptr<const ResidualEdit> residual_edit = {},
             std::uint32_t vision_max_patches                  = 0);
    ~Executor();

    [[nodiscard]] std::unique_ptr<Session> make_session() const;

    // Returns the Session to the state of a new one (length 0, every plane and history zero),
    // asynchronously on the executor's stream. The decode graph captured for it stays valid.
    void reset(Session&);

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

    // Images (the constructor's vision_max_patches > 0, the config carrying the tower): `vision()` is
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
    Session(const Config&, Device, std::size_t visits, std::uint32_t max_context,
            bool mxfp8_kv, std::uint32_t max_rows);
    ~Session();
    [[nodiscard]] std::uint32_t length() const noexcept { return length_; }
    [[nodiscard]] std::uint64_t id() const noexcept { return id_; }  // unique per Session
    void advance(std::uint32_t steps) noexcept { length_ += steps; }
    [[nodiscard]] std::size_t device_bytes() const noexcept;  // planes, histories, MXFP8 planes

private:
    friend struct Executor::Impl;
    friend class Executor;
    std::uint32_t length_ = 0;
    std::uint64_t id_;
    struct Storage;
    std::unique_ptr<Storage> store;   // KV planes + conv histories (site-addressed)
};

// Device bytes of the vision scratch (workspace, patches, the rows the tower makes) for images of up
// to `max_patches` patches, and of the staging that an executor with `vision()` always holds.
[[nodiscard]] std::size_t vision_scratch_bytes(const VisionConfig&, std::uint32_t max_patches);
[[nodiscard]] std::size_t vision_stage_bytes(const VisionConfig&, std::uint32_t max_rows);

// Device bytes a Session of these parameters allocates (equal to Session::device_bytes()).
[[nodiscard]] std::size_t session_device_bytes(const Config&, std::uint32_t max_context,
                                               bool mxfp8_kv, std::uint32_t max_rows);

} // namespace ninfer::models::inkling2::execution
