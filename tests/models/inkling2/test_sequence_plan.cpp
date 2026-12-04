// Inkling-2 sequence planning without a device: the fixed KV curve, the page rounding, the chunk
// bound and the Session's byte accounting. No artifact or GPU.
#include "models/inkling2/execution/executor.h"
#include "models/inkling2/execution/profile.h"
#include "models/inkling2/program/program.h"

#include <iostream>
#include <memory>
#include <stdexcept>

namespace {

namespace ink  = ninfer::models::inkling2;
namespace exec = ink::execution;

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::cerr << "FAIL " << what << "\n";
        ++failures;
    }
}

template <class Fn>
bool throws(Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

// The release geometry: 24 layers, full attention on 5/11/17/23, layers 6..17 visited three times
// (48 visits, 8 of them full attention).
ink::Config config() {
    ink::Config c;
    c.hidden_size             = 2304;
    c.vocab_size              = 201024;
    c.unpadded_vocab_size     = 200058;
    c.num_hidden_layers       = 24;
    c.max_position_embeddings = 1u << 20;
    c.num_attention_heads     = 24;
    c.num_key_value_heads     = 8;
    c.head_dim                = 128;
    c.sliding_window          = 1024;
    c.full_attention_layer.assign(24, false);
    for (const unsigned layer : {5u, 11u, 17u, 23u}) { c.full_attention_layer[layer] = true; }
    c.loop = {.start = 6, .end = 18, .count = 3, .controller_rank = 64};
    return c;
}

} // namespace

int main() {
    const auto profile = std::make_shared<const exec::ModelProfile>(
        exec::ModelProfile{config(), {}, config().unpadded_vocab_size});
    ninfer::EngineOptions options;
    options.max_context = 5000;

    auto planner      = ink::make_sequence_planner(profile, options, 512);
    const auto curve  = planner.capacity_curve();
    const std::uint32_t pages = (5000 + ink::kKvPageTokens - 1) / ink::kKvPageTokens;
    expect(curve.primary_page_tokens == ink::kKvPageTokens && curve.minimum_primary_page_groups == pages &&
               curve.maximum_primary_page_groups == pages &&
               curve.bytes_per_additional_primary_page_group == 0,
           "the KV curve is one point at the page-rounded max_context");
    expect(curve.resolved_tokens(pages) == pages * ink::kKvPageTokens && pages * ink::kKvPageTokens >= 5000,
           "the resolved capacity rounds up to whole pages");
    expect(throws([&] { (void)curve.reservation_bytes(pages + 1); }),
           "a larger page count is outside the curve");
    expect(curve.minimum_device_reservation_bytes >
               exec::session_device_bytes(config(), pages * ink::kKvPageTokens, ink::kMxfp8Kv, 512),
           "the reservation covers the Session and the executor's scratch");

    auto plan = std::move(planner).finalize(pages);
    expect(plan.capacity() == 5000 && plan.kv_capacity() == pages * ink::kKvPageTokens &&
               plan.prefill_chunk() == 512 && plan.max_concurrency() == 1 &&
               plan.host_capacity_bytes() == 0 &&
               plan.device_reservation_bytes() == curve.minimum_device_reservation_bytes,
           "the finalized plan reports the curve's point");
    auto again = ink::make_sequence_planner(profile, options, 512);
    expect(throws([&] { (void)std::move(again).finalize(pages + 1); }),
           "finalizing another page count is refused");

    expect(throws([&] { (void)ink::make_sequence_planner(profile, options, 0); }) &&
               throws([&] { (void)ink::make_sequence_planner(profile, options, exec::kPrefillChunk + 1); }),
           "a prefill chunk outside [1, kPrefillChunk] is refused");
    auto beyond = options;
    beyond.max_context = config().max_position_embeddings + 1;
    expect(throws([&] { (void)ink::make_sequence_planner(profile, beyond, 512); }),
           "max_context beyond the position capacity is refused");

    // Full-attention planes grow with the context, sliding rings and histories do not: the F16
    // difference of two contexts is the planes of the 8 full visits only (K and V, 8 heads of 128
    // halves per token). An MXFP8 run holds those visits only as quantized planes (128 code bytes
    // and 4 scale bytes per row) and keeps no F16 copy of them.
    const auto f16_low  = exec::session_device_bytes(config(), 4096, false, 512);
    const auto f16_high = exec::session_device_bytes(config(), 8192, false, 512);
    expect(f16_high - f16_low == std::size_t(8) * 2 * 8 * 128 * 2 * (8192 - 4096),
           "F16 Session bytes grow by the full-attention planes alone");
    const auto mx_delta = exec::session_device_bytes(config(), 8192, true, 512) -
                          exec::session_device_bytes(config(), 4096, true, 512);
    expect(mx_delta == std::size_t(8) * 2 * 8 * (128 + 4) * (8192 - 4096),
           "MXFP8 Session bytes grow by the quantized full-attention rows alone");
    return failures == 0 ? 0 : 1;
}
