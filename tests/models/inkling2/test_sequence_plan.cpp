// Inkling-2 sequence planning without a device: the fixed KV curve, the page rounding, the chunk
// bound and the Session's byte accounting. No artifact or GPU.
#include "models/inkling2/execution/executor.h"
#include "models/inkling2/execution/profile.h"
#include "models/inkling2/program/internal.h"
#include "models/inkling2/program/program.h"

#include <algorithm>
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
    options.kv_cache    = ninfer::KvCacheStorage::Mxfp8;  // what Engine construction resolves for the family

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
               exec::session_device_bytes(config(), pages * ink::kKvPageTokens, exec::KvEncoding::Mxfp8, 512),
           "the reservation covers the Session and the executor's scratch");

    auto plan = std::move(planner).finalize(pages);
    expect(plan.capacity() == 5000 && plan.kv_capacity() == pages * ink::kKvPageTokens &&
               plan.prefill_chunk() == 512 && plan.max_concurrency() == 1 &&
               plan.host_capacity_bytes() == exec::kCheckpointSlots * exec::checkpoint_host_bytes(config(), 512) +
                                                 ink::detail::spill_capacity(options) &&
               plan.device_reservation_bytes() == curve.minimum_device_reservation_bytes,
           "the finalized plan reports the curve's point");
    auto again = ink::make_sequence_planner(profile, options, 512);
    expect(throws([&] { (void)std::move(again).finalize(pages + 1); }),
           "finalizing another page count is refused");

    expect(throws([&] { (void)ink::make_sequence_planner(profile, options, 0); }) &&
               throws([&] { (void)ink::make_sequence_planner(profile, options, exec::kPrefillChunk + 1); }),
           "a prefill chunk outside [1, kPrefillChunk] is refused");
    const auto widest = ink::make_sequence_planner(profile, options, exec::kPrefillChunk).capacity_curve();
    expect(widest.minimum_device_reservation_bytes - curve.minimum_device_reservation_bytes ==
               exec::session_device_bytes(config(), pages * ink::kKvPageTokens, exec::KvEncoding::Mxfp8,
                                          exec::kPrefillChunk) -
                   exec::session_device_bytes(config(), pages * ink::kKvPageTokens, exec::KvEncoding::Mxfp8, 512) +
                                      std::size_t(exec::kPrefillChunk - 512) * ink::detail::kExecutorScratchPerRowBytes,
           "the reservation of the widest chunk adds the Session's rings and the workspace rows");
    auto beyond = options;
    beyond.max_context = config().max_position_embeddings + 1;
    expect(throws([&] { (void)ink::make_sequence_planner(profile, beyond, 512); }),
           "max_context beyond the position capacity is refused");

    // Full-attention planes grow with the context, sliding rings and histories do not: the F16
    // difference of two contexts is the planes of the 8 full visits only (K and V, 8 heads of 128
    // halves per token). An MXFP8 run holds those visits only as quantized planes (128 code bytes
    // and 4 scale bytes per row) and keeps no F16 copy of them.
    const auto f16_low  = exec::session_device_bytes(config(), 4096, exec::KvEncoding::F16, 512);
    const auto f16_high = exec::session_device_bytes(config(), 8192, exec::KvEncoding::F16, 512);
    expect(f16_high - f16_low == std::size_t(8) * 2 * 8 * 128 * 2 * (8192 - 4096),
           "F16 Session bytes grow by the full-attention planes alone");
    const auto mx_delta = exec::session_device_bytes(config(), 8192, exec::KvEncoding::Mxfp8, 512) -
                          exec::session_device_bytes(config(), 4096, exec::KvEncoding::Mxfp8, 512);
    expect(mx_delta == std::size_t(8) * 2 * 8 * (128 + 4) * (8192 - 4096),
           "MXFP8 Session bytes grow by the quantized full-attention rows alone");

    // Prefix reuse (history on) takes no device memory: the checkpoints are pinned host memory, counted with the
    // spill capacity in the plan's host bytes.
    {
        auto off                  = options;
        off.context_cache.enabled = false;
        auto without              = ink::make_sequence_planner(profile, off, 512);
        auto with                 = ink::make_sequence_planner(profile, options, 512);
        expect(with.capacity_curve().minimum_device_reservation_bytes ==
                   without.capacity_curve().minimum_device_reservation_bytes,
               "history on reserves no device memory");
        const auto host_with    = std::move(with).finalize(pages).host_capacity_bytes();
        const auto host_without = std::move(without).finalize(pages).host_capacity_bytes();
        expect(host_without == 0 &&
                   host_with == exec::kCheckpointSlots * exec::checkpoint_host_bytes(config(), 512) +
                                    ink::detail::spill_capacity(options),
               "history on counts the checkpoints and the spill capacity as host bytes");
    }

    // INT8 rows are as wide as MXFP8 ones (128 code bytes, two FP16 scales), so the memory plan of
    // the two options is the same.
    expect(exec::session_device_bytes(config(), 8192, exec::KvEncoding::Int8, 512, true) ==
                   exec::session_device_bytes(config(), 8192, exec::KvEncoding::Mxfp8, 512, true) &&
               ink::make_sequence_planner(profile, [&] { auto o = options; o.kv_cache = ninfer::KvCacheStorage::Int8Group64; return o; }(), 512)
                       .capacity_curve().minimum_device_reservation_bytes ==
                   curve.minimum_device_reservation_bytes,
           "INT8 KV plans the same bytes as MXFP8");

    // Vision: an engine that takes images reserves the image-row staging of a chunk whatever the
    // timeout; the tower's weights and its scratch for the widest image are reserved only when the
    // idle timeout is zero (pinned), otherwise they are loaded on demand and not part of the plan.
    {
        auto with_vision = config();
        with_vision.vision.emplace();
        auto& v               = *with_vision.vision;
        v.hidden_size         = 1024;
        v.num_hidden_layers   = 23;
        v.num_attention_heads = 16;
        v.intermediate_size   = 4096;
        v.patch_size          = 20;
        v.merge_size          = 2;
        v.projection_hidden   = 4096;
        v.posemb_grid         = 32;
        v.text_hidden_size    = 2304;
        v.max_image_tokens    = 4096;
        const std::size_t weights = std::size_t(640) << 20;
        const auto vision_profile = std::make_shared<const exec::ModelProfile>(
            exec::ModelProfile{with_vision, {}, with_vision.unpadded_vocab_size, weights});
        auto vision_options          = options;
        vision_options.enable_vision = true;
        const auto reserved = [&](std::optional<std::uint32_t> timeout_ms) {
            auto o                    = vision_options;
            o.vision_idle_timeout_ms = timeout_ms;
            return ink::make_sequence_planner(vision_profile, o, 512)
                .capacity_curve()
                .minimum_device_reservation_bytes;
        };
        const std::size_t text_only = curve.minimum_device_reservation_bytes;
        const std::size_t stage     = exec::vision_stage_bytes(v, 512);
        const std::uint32_t patches = std::min({vision_options.vision_max_item_tokens,
                                                v.max_image_tokens, options.max_context}) * 4;
        const std::size_t scratch   = exec::vision_scratch_bytes(v, patches);
        expect(reserved(600'000) == text_only + stage && reserved({}) == text_only + stage,
               "a releasable tower reserves only the image-row staging");
        expect(reserved(0) == text_only + stage + weights + scratch,
               "a pinned tower reserves its weights and the scratch of the widest image");
        expect(scratch > (std::size_t(100) << 20) && stage == std::size_t(512) * 2304 * 2,
               "the scratch of a 4096-cell image is hundreds of MiB, the staging one chunk of rows");

        // A vision device other than the main one moves the pinned tower's weights and scratch off
        // the main device's plan; the staging stays. A device equal to the main one changes nothing.
        const auto reserved_on = [&](int vision_device, std::optional<std::uint32_t> timeout_ms) {
            auto o                   = vision_options;
            o.device                 = 0;
            o.vision_device          = vision_device;
            o.vision_idle_timeout_ms = timeout_ms;
            return ink::make_sequence_planner(vision_profile, o, 512)
                .capacity_curve()
                .minimum_device_reservation_bytes;
        };
        expect(reserved_on(1, 0) == text_only + stage && reserved_on(1, 600'000) == text_only + stage,
               "a tower on another device reserves only the image-row staging on the main device");
        expect(reserved_on(0, 0) == reserved(0) && reserved_on(0, 600'000) == reserved(600'000),
               "a vision device equal to the main one is local placement");
        const auto planned = ink::detail::vision_plan_bytes(*vision_profile, vision_options, 512);
        expect(planned.weights == weights && planned.scratch == scratch && planned.stage == stage &&
                   planned.max_patches == patches && !planned.pinned,
               "the vision plan bytes are the tower's weights, scratch and staging");
        auto off_options           = vision_options;
        off_options.vision_device  = 1;
        auto local_planner = ink::make_sequence_planner(vision_profile, vision_options, 512);
        bool refused       = false;
        try {
            local_planner.place_sidecars({{.vision = true}});
        } catch (const std::logic_error&) { refused = true; }
        expect(refused, "a plan that keeps the tower on the main device takes no sidecar");
        auto no_link = ink::make_sequence_planner(vision_profile, off_options, 512);
        refused      = false;
        try {
            no_link.place_sidecars({{.drafter = true}});
        } catch (const std::logic_error&) { refused = true; }
        expect(refused, "a sidecar for a drafter the plan keeps on the main device is refused");
        auto off_planner = ink::make_sequence_planner(vision_profile, off_options, 512);
        off_planner.place_sidecars({{.vision = true}});
        expect(true, "a plan that places the tower elsewhere takes its sidecar");
    }

    // The drafter: placed on another device it leaves the main device's Session and scratch and
    // takes tap export slots there; the pieces on its own device are exact sums.
    {
        auto with_drafter = config();
        with_drafter.dspark.emplace();
        auto& d               = *with_drafter.dspark;
        d.num_hidden_layers   = 3;
        d.num_attention_heads = 24;
        d.num_key_value_heads = 8;
        d.head_dim            = 128;
        d.intermediate_size   = 6144;
        d.block_size          = 8;
        d.markov_rank         = 64;
        d.sliding_window      = 1024;
        d.full_attention      = {false, false, true};
        d.target_visits       = {4, 22, 40, 47};
        const auto drafter_profile = std::make_shared<const exec::ModelProfile>(
            exec::ModelProfile{with_drafter, {}, with_drafter.unpadded_vocab_size, 0,
                               std::size_t(400) << 20});
        auto drafted                = options;
        drafted.speculative.backend = ninfer::SpeculativeBackend::DSpark;
        drafted.speculative.draft_tokens = 2;
        drafted.device              = 0;
        const std::uint32_t kv      = pages * ink::kKvPageTokens;
        const auto reserved_with    = [&](std::optional<int> device) {
            auto o         = drafted;
            o.dspark_device = device;
            return ink::make_sequence_planner(drafter_profile, o, 512);
        };
        const std::size_t local  = reserved_with({}).capacity_curve().minimum_device_reservation_bytes;
        expect(reserved_with(0).capacity_curve().minimum_device_reservation_bytes == local,
               "a drafter device equal to the main one is local placement");
        const std::size_t remote = reserved_with(1).capacity_curve().minimum_device_reservation_bytes;
        const auto parts         = exec::remote_drafter_plan(with_drafter, kv, 512);
        const std::size_t kept =
            exec::session_device_bytes(with_drafter, kv, exec::KvEncoding::Mxfp8, 512, true) -
            exec::session_device_bytes(with_drafter, kv, exec::KvEncoding::Mxfp8, 512, false);
        expect(kept > 0 && kept == parts.session,
               "the main device's Session leaves out exactly the drafter's caches");
        expect(local - remote == kept + exec::local_drafter_workspace_bytes(with_drafter, 512) - parts.export_bytes,
               "the main device sheds the drafter's caches and workspace and gains the export slots");
        expect(parts.slot_bytes == std::size_t(4) * 512 * 2304 * 4 &&
                   parts.export_bytes == exec::kTapSlots * parts.slot_bytes &&
                   parts.receive == parts.export_bytes,
               "a tap slot holds the four taps of a chunk's rows in FP32");
        expect(parts.tables == std::size_t(200058) * 64 * 2 + 200058 * 4 &&
                   parts.workspace > exec::local_drafter_workspace_bytes(with_drafter, 512),
               "the drafter's device holds its caches, the folded head and a workspace bound");
    }
    return failures == 0 ? 0 : 1;
}
