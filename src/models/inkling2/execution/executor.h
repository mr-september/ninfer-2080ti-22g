#pragma once

// Inkling-2-Mini single-sequence executor (M3 numerical core).
//
// Drives the vendored donor kernel API (execution/vendor/models/inkling2/kernels.h) with the
// vendored ggml vector kernels for projections and the native artifact store for weights.
// Visit flow mirrors the donor executor 1:1 (port/m3/visit-flow.md); the GGUF table and
// expert-delivery paths are intentionally replaced, not ported.
//
// Cross-token state: per-visit F16 K/V planes (full layers ring; sliding window) and the
// convolution histories per visit. Per-token state (residual bank, messages, controller
// ranks) is call scratch — nothing else persists across tokens (verified in donor
// control(): the rank state is recomputed per call from x + messages).

#include "core/device.h"
#include "models/inkling2/load/bindings.h"
#include "models/inkling2/port_config.h"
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

// Rows per call. A call carries up to `max_rows` rows of one sequence; the Session's sliding rings
// hold window + max_rows slots so that a call's writes never reach a key an earlier row of the same
// call still reads, and its convolution histories hold kVerifyRows + 3 slots (a call of w rows
// reads the 3 positions before its first row while writing w slots; w <= kVerifyRows).
inline constexpr std::uint32_t kVerifyRows   = 8;   // widest speculative verification
inline constexpr std::uint32_t kPrefillChunk = 512; // prompt rows per prefill call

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
             std::uint32_t max_rows = kVerifyRows);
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
                 std::size_t logits_from = kLastRow, const LogitSink& sink = {});

    // The last decode step's logits (bf16; the first unpadded_vocab_size rows are the scored
    // vocabulary — the donor head is cut there, padded rows are stale bytes).
    [[nodiscard]] const void* logits() const noexcept;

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

// Device bytes a Session of these parameters allocates (equal to Session::device_bytes()).
[[nodiscard]] std::size_t session_device_bytes(const Config&, std::uint32_t max_context,
                                               bool mxfp8_kv, std::uint32_t max_rows);

} // namespace ninfer::models::inkling2::execution
