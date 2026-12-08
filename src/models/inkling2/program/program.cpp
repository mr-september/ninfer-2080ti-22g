#include "models/inkling2/program/program.h"

#include "core/arena.h"
#include "core/buffer.h"
#include "core/device.h"
#include "core/host_context_arena.h"
#include "core/tensor.h"
#include "models/inkling2/execution/executor.h"
#include "models/inkling2/execution/parameters.h"
#include "models/inkling2/load/bindings.h"
#include "models/inkling2/program/internal.h"
#include "ninfer/memory_errors.h"
#include "ninfer/ops/sampling.h"
#include "runtime/contract/request_failure.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <map>
#include <optional>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace ninfer::models::inkling2 {

namespace detail {

namespace {

using Clock = std::chrono::steady_clock;

// A 64-bit digest of an image's patches, the identity of its cells in a prompt prefix (their token ids are
// all the placeholder).
[[nodiscard]] std::uint64_t digest(std::span<const std::uint16_t> patches) noexcept {
    std::uint64_t h = 0x9E3779B97F4A7C15ULL ^ patches.size();
    const auto mix  = [&h](std::uint64_t word) {
        h = (h ^ word) * 0xFF51AFD7ED558CCDULL;
        h ^= h >> 32;
    };
    const char* bytes       = reinterpret_cast<const char*>(patches.data());
    const std::size_t total = patches.size() * sizeof(std::uint16_t);
    std::size_t at          = 0;
    for (; at + 8 <= total; at += 8) {
        std::uint64_t word;
        std::memcpy(&word, bytes + at, 8);
        mix(word);
    }
    std::uint64_t tail = 0;
    std::memcpy(&tail, bytes + at, total - at);
    mix(tail);
    return h;
}

[[nodiscard]] double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

enum class Lifecycle : std::uint8_t { Empty, Prefill, Pending, Active, Finishable };

// Host-pinned operands of one sampler launch, laid out once.
struct HostOperands {
    ops::SamplingConfig config;
    std::int32_t positions[kMaxRoundTokens] = {};
    std::int32_t tokens[kMaxRoundTokens]    = {};
};

static_assert(kMaxRoundTokens == execution::kVerifyRows);

} // namespace

// Lane state of the one sequence, the executor that runs it and the device sampler.
struct ProgramImpl {
    const execution::Parameters& parameters;
    DeviceContext& device;
    const std::uint32_t capacity;
    const std::uint32_t kv_capacity;
    const execution::KvEncoding kv_encoding;
    const std::uint32_t chunk;
    const std::uint32_t draft_tokens; // DSpark drafts per round; 0: plain decoding
    const std::uint32_t token_domain;
    const std::uint32_t logit_rows;
    const SamplingLayout layout;
    const CudaExecutionView view;
    const bool prefix_reuse;

    // The devices besides the main one that hold the vision tower or the drafter: their plans (with
    // their contexts) and the free memory on each once startup was through. Declared before the
    // executor, which uses the contexts, and so destroyed after it.
    const std::vector<SidecarPlan> sidecars;
    const bool vision_off_device;
    const bool drafter_off_device;
    const std::optional<DeviceLinkProbe> link;
    std::vector<std::size_t> sidecar_free_after_startup;
    // The drafter's weights on its device, loaded before the executor binds them.
    std::optional<models::ComponentWeights> drafter_weights;
    std::optional<execution::RemoteDrafter> remote_drafter;

    execution::Executor executor;
    std::unique_ptr<execution::Session> session;
    // Prefix reuse. The Session can continue a prompt from a checkpoint of its rings, histories and drafter
    // state taken at the end of an earlier prompt (slot 0) or at its message marker (slot 1), as long as
    // the planes below that position still hold the K/V of the first `at` tokens of `base`'s prompt, which
    // no request that started from position zero (or failed) has overwritten. The checkpoints are null
    // without prefix reuse.
    static constexpr std::size_t kSlots = execution::kCheckpointSlots;
    std::array<std::unique_ptr<execution::SessionCheckpoint>, kSlots> checkpoints;
    struct Held {
        std::shared_ptr<const RequestBasePlanImpl> base;
        std::array<std::uint32_t, kSlots> at{}; // checkpoint positions, 0: the slot holds none
        [[nodiscard]] bool any() const noexcept {
            return base != nullptr && std::any_of(at.begin(), at.end(), [](std::uint32_t p) { return p != 0; });
        }
        [[nodiscard]] std::uint32_t last() const noexcept { return *std::max_element(at.begin(), at.end()); }
    } held;
    // What was moved out of the lane to host memory so that another prompt could use it: the same state
    // (`held`), the planes [0, planes_end) and the checkpoints, in `memory`. Least recently used leaves
    // first.
    struct Spilled {
        Held held;
        std::uint32_t planes_end = 0;
        std::size_t bytes        = 0;
        HostContextAllocation memory;
        std::uint64_t used = 0;
    };
    std::optional<HostContextArena> arena;
    std::vector<Spilled> spilled;
    std::uint64_t spill_clock = 0;
    std::uint64_t spills = 0, unspills = 0;
    DeviceBuffer sampling_backing;
    MemoryArena sampling_workspace;
    PinnedHostBuffer host_backing;
    PinnedHostBuffer mask_host; // the packed vocabulary mask of a masked round, before upload
    std::size_t executor_bytes = 0; // device growth of the executor, measured at construction
    std::size_t session_bytes  = 0;

    // The vision tower's residency. The weights are a component the Program loads from the artifact
    // when a request with an image first needs them and releases on the Engine's order after its
    // idle timeout; the scratch of an encode is acquired for the request and released after it. A
    // pinned tower (idle timeout zero) is loaded at construction, with the scratch of the widest
    // image, and kept.
    struct Vision {
        const bool pinned;
        const std::uint32_t max_patches;
        const std::size_t weight_bytes;
        const std::size_t scratch_bytes;
        std::optional<models::ComponentWeights> weights;
        Clock::time_point idle_since{};
        std::uint64_t loads = 0, unloads = 0;
        double last_load_seconds = 0.0;
    } vision;

    struct Lane {
        Lifecycle lifecycle = Lifecycle::Empty;
        std::uint64_t epoch = 0;
        std::shared_ptr<RequestBasePlanImpl> base;
        std::uint32_t cursor = 0;     // prompt tokens already in the Session
        std::uint32_t reused = 0;     // of them, the prefix the request continued from a checkpoint with
        TokenId last_token   = 0;     // the newest sampled token, not yet fed to the model
        bool speculate       = false; // the request's sampling admits a speculative round
        std::uint32_t pending_rows = 0; // verified rows the pending round commits; 0: decode step
        // The rows the tower made of each image of the request (BF16 [cells][hidden]), until the
        // prefill is through them.
        std::vector<std::vector<std::uint16_t>> image_rows;
        GenerationTimings timings;
        SpeculativeStats speculative;
        bool pending_open = false;
    } lane;
    std::uint64_t next_epoch = 1;
    bool session_dirty       = false;

    ProgramImpl(const execution::Parameters& source, const SequencePlanImpl& plan,
                DeviceContext& device_context)
        : parameters(source), device(device_context), capacity(plan.capacity),
          kv_capacity(plan.kv_capacity), kv_encoding(plan.kv_encoding), chunk(plan.chunk),
          draft_tokens(plan.draft_tokens), token_domain(source.model.resources().public_token_count),
          logit_rows(source.model.config().unpadded_vocab_size),
          layout(sampling_layout(token_domain)), view(device_context.execution_view()), prefix_reuse(plan.prefix_reuse),
          sidecars(plan.sidecars), vision_off_device(plan.vision_off_device),
          drafter_off_device(plan.drafter_off_device), link(plan.link),
          drafter_weights(load_drafter(source, plan)),
          remote_drafter(make_remote_drafter(plan, drafter_weights)),
          executor(source.model.config(), source.model.weight_data(), device_context,
                   device_context.stream(), plan.kv_capacity, plan.kv_encoding, plan.chunk,
                   plan.residual_edit, plan.vision_max_patches,
                   sidecar_context(plan, true), remote_drafter ? &*remote_drafter : nullptr),
          sampling_backing(device_context.device(), layout.total_bytes),
          sampling_workspace(MemorySpan{static_cast<char*>(sampling_backing.data()) +
                                            layout.workspace_offset,
                                        layout.workspace_bytes, device_context.device()}),
          host_backing(sizeof(HostOperands)),
          mask_host(std::size_t(mask_words(source.model.resources().public_token_count)) * 4),
          vision{plan.vision_pinned, plan.vision_max_patches, plan.vision_weight_bytes,
                 plan.vision_scratch_bytes, std::nullopt} {
        if (logit_rows < token_domain) {
            throw std::invalid_argument("the head scores fewer rows than the token domain");
        }
        if (draft_tokens > executor.draft_width()) {
            throw std::invalid_argument("the drafter proposes fewer tokens than requested");
        }
        new (host_backing.data()) HostOperands{};
        if (executor.vision()) {
            vision.weights.emplace(*source.model.vision_source(),
                                   loading::vision_binder(*source.model.config().vision));
            if (vision.pinned) {
                load_vision();
                executor.acquire_vision_scratch(vision.max_patches);
            }
        }
        session = executor.make_session();
        if (prefix_reuse) {
            for (auto& slot : checkpoints) { slot = executor.make_checkpoint(*session); }
            if (plan.spill_bytes != 0) { arena.emplace(plan.spill_bytes, std::size_t(1) << 20); }
        }
        device.synchronize();
        executor.synchronize_drafter();
        for (const SidecarPlan& side : sidecars) {
            const DeviceMemorySnapshot now = device_memory_snapshot(side.context->context().device());
            sidecar_free_after_startup.push_back(now.free_bytes);
            // What this device has taken since its budget was drawn, against the budget: the plan's
            // drafter scratch is a bound, so the check is on the real allocation.
            if (device_memory_growth(side.initial, now) > std::int64_t(side.budget_bytes)) {
                throw DeviceMemoryError(
                    "device " + std::to_string(side.device.ordinal) + " (" + side.device.name + ", " +
                    side.device.pci_bus_id + "): " + side.components + " took more than the device budget of " +
                    std::to_string(side.budget_bytes) + " bytes at startup");
            }
        }
        session_bytes = session->device_bytes();
        if (session_bytes != execution::session_device_bytes(source.model.config(), kv_capacity,
                                                             kv_encoding, chunk, !drafter_off_device)) {
            throw std::logic_error("Session allocation differs from its planned bytes");
        }
        if (drafter_off_device &&
            session->draft_bytes() != execution::remote_drafter_plan(source.model.config(), kv_capacity, chunk).session) {
            throw std::logic_error("the drafter's Session allocation differs from its planned bytes");
        }
        if (checkpoints[0]) {
            std::size_t bytes = 0;
            for (const auto& slot : checkpoints) { bytes += slot->host_bytes(); }
            if (bytes != kSlots * execution::checkpoint_host_bytes(source.model.config(), chunk)) {
                throw std::logic_error("the checkpoint allocation differs from its planned bytes");
            }
        }
    }

    ~ProgramImpl() {
        try {
            executor.synchronize_drafter();
        } catch (...) {}
        if (vision.weights) {
            executor.unbind_vision();
            vision.weights->release();
        }
    }

    // The context of the device that holds the vision tower.
    [[nodiscard]] DeviceContext& vision_context() noexcept {
        DeviceContext* other = sidecar_context(sidecars, true);
        return other != nullptr ? *other : device;
    }

    // The context of the sidecar that holds the vision tower (`vision`) or the drafter, or null.
    [[nodiscard]] static DeviceContext* sidecar_context(const std::vector<SidecarPlan>& plans,
                                                        bool vision) {
        for (const SidecarPlan& side : plans) {
            if (vision ? side.vision : side.drafter) { return &side.context->context(); }
        }
        return nullptr;
    }
    [[nodiscard]] static DeviceContext* sidecar_context(const SequencePlanImpl& plan, bool vision) {
        if (vision ? !plan.vision_off_device : !plan.drafter_off_device) { return nullptr; }
        DeviceContext* context = sidecar_context(plan.sidecars, vision);
        if (context == nullptr) {
            throw std::logic_error("the plan places a component off the main device without naming "
                                   "the device");
        }
        return context;
    }

    // The drafter's weights, with the embedding table and head it reads, loaded on its device.
    [[nodiscard]] static std::optional<models::ComponentWeights>
    load_drafter(const execution::Parameters& source, const SequencePlanImpl& plan) {
        std::optional<models::ComponentWeights> out;
        DeviceContext* context = sidecar_context(plan, false);
        if (context == nullptr) { return out; }
        const auto& drafter = source.model.drafter_source();
        const Config& config = source.model.config();
        if (!drafter || !config.dspark) {
            throw std::logic_error("the plan places the drafter off the main device but the model "
                                   "has no drafter component");
        }
        out.emplace(*drafter, loading::drafter_binder(config, *config.dspark),
                    loading::drafter_tail(config));
        out->load(*context);
        return out;
    }

    [[nodiscard]] static std::optional<execution::RemoteDrafter>
    make_remote_drafter(const SequencePlanImpl& plan,
                        const std::optional<models::ComponentWeights>& weights) {
        if (!weights) { return std::nullopt; }
        if (!plan.link) { throw std::logic_error("the drafter is off the main device without a link"); }
        return execution::RemoteDrafter{sidecar_context(plan, false), weights->weights(), plan.link->backend};
    }
    ProgramImpl(const ProgramImpl&)            = delete;
    ProgramImpl& operator=(const ProgramImpl&) = delete;

    [[nodiscard]] HostOperands& host() noexcept {
        return *static_cast<HostOperands*>(host_backing.data());
    }

    template <class T>
    [[nodiscard]] T* at(std::size_t offset) noexcept {
        return reinterpret_cast<T*>(static_cast<char*>(sampling_backing.data()) + offset);
    }

    [[nodiscard]] SequenceHandle handle() const noexcept {
        SequenceHandle out;
        out.owner_ = this;
        out.epoch_ = lane.epoch;
        return out;
    }

    [[nodiscard]] bool valid(SequenceHandle h) const noexcept {
        return h.owner_ == this && lane.lifecycle != Lifecycle::Empty && h.epoch_ == lane.epoch;
    }

    void release() noexcept {
        lane.lifecycle = Lifecycle::Empty;
        ++lane.epoch;
        lane.base.reset();
        lane.pending_open = false;
        lane.cursor       = 0;
        lane.reused       = 0;
        lane.image_rows.clear();
    }

    // Samples one token from each of the executor's newest `rows` logits rows on the device and
    // reads them back into host().tokens; row r takes index `first_position + r` in the sequence.
    // Each row is its own B=1 launch keyed by its position, so a row's draw is the one a plain
    // decode round at that position makes.
    void sample_rows(std::uint32_t rows, std::int32_t first_position, std::int32_t purpose) {
        HostOperands& operands    = host();
        const cudaStream_t stream = device.stream();
        for (std::uint32_t r = 0; r < rows; ++r) {
            operands.positions[r] = first_position + static_cast<std::int32_t>(r);
        }
        CUDA_CHECK(cudaMemcpyAsync(at<void>(layout.position_offset), operands.positions,
                                   rows * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
        const Device dev = device.device();
        for (std::uint32_t r = 0; r < rows; ++r) {
            sampling_workspace.reset();
            Tensor logits(const_cast<void*>(executor.logits(r)), dev, DType::BF16,
                          {static_cast<std::int32_t>(logit_rows), 1});
            Tensor out(at<std::int32_t>(layout.token_offset) + r, dev, DType::I32, {1});
            const Tensor positions(at<std::int32_t>(layout.position_offset) + r, dev, DType::I32,
                                   {1});
            ops::sample(logits, out, static_cast<std::int32_t>(token_domain),
                        at<const ops::SamplingConfig>(layout.config_offset), positions, purpose,
                        sampling_workspace, view);
        }
        CUDA_CHECK(cudaMemcpyAsync(operands.tokens, at<void>(layout.token_offset),
                                   rows * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream));
    }

    // Puts the sampler under the round's vocabulary mask, or lifts a mask a previous round set. The
    // mask belongs to the output session (the shared TokenMaskProvider path); the device config is
    // rewritten only when it must change.
    void bind_mask(runtime::TokenMaskProvider* masks) {
        HostOperands& operands = host();
        const bool masked      = masks != nullptr && masks->constrained(0);
        if (!masked && operands.config.mask.words == nullptr) { return; }
        const cudaStream_t stream = device.stream();
        if (masked) {
            const std::uint32_t words = mask_words(token_domain);
            const std::span<std::uint32_t> staged(static_cast<std::uint32_t*>(mask_host.data()),
                                                  words);
            (void)masks->fill(0, {}, staged);
            CUDA_CHECK(cudaMemcpyAsync(at<void>(layout.mask_offset), staged.data(),
                                       staged.size_bytes(), cudaMemcpyHostToDevice, stream));
            masks->uploaded(0, staged.size_bytes());
            operands.config.mask = ops::SamplingMask{at<const std::uint32_t>(layout.mask_offset),
                                                     static_cast<std::int32_t>(words)};
        } else {
            operands.config.mask = {};
        }
        CUDA_CHECK(cudaMemcpyAsync(at<void>(layout.config_offset), &operands.config,
                                   sizeof(operands.config), cudaMemcpyHostToDevice, stream));
    }

    void install_sampling(const ops::SamplingConfig& requested) {
        HostOperands& operands = host();
        operands.config        = requested;
        const bool penalties =
            requested.presence_penalty != 0.0F || requested.frequency_penalty != 0.0F;
        // A round samples every verification row before it knows how many are accepted, so a
        // penalty's counts would include rows that are then rejected.
        lane.speculate            = draft_tokens != 0 && !penalties;
        const cudaStream_t stream = device.stream();
        if (penalties) {
            operands.config.token_counts = at<std::int32_t>(layout.counts_offset);
            CUDA_CHECK(cudaMemsetAsync(operands.config.token_counts, 0,
                                       std::size_t(token_domain) * sizeof(std::int32_t), stream));
        } else {
            operands.config.token_counts = nullptr;
        }
        CUDA_CHECK(cudaMemcpyAsync(at<void>(layout.config_offset), &operands.config,
                                   sizeof(operands.config), cudaMemcpyHostToDevice, stream));
    }

    [[nodiscard]] static ops::SamplingConfig translate(const ResolvedSamplingParameters& source) {
        ops::SamplingConfig out;
        out.temperature       = source.temperature;
        out.top_k             = source.top_k;
        out.top_p             = source.top_p;
        out.min_p             = source.min_p;
        out.presence_penalty  = source.presence_penalty;
        out.frequency_penalty = source.frequency_penalty;
        out.seed              = source.seed;
        out.token_counts      = nullptr;
        return out;
    }

    RequestBasePlan plan_request(PreparedPrompt&& prompt,
                                 const runtime::ResolvedExecutionOptions& options) {
        const PreparedPromptData data = PreparedPromptAccess::take(std::move(prompt));
        if (data.token_ids.empty()) {
            throw std::invalid_argument("prepared prompt has no tokens");
        }
        if (data.token_ids.size() > capacity) {
            throw std::invalid_argument("prepared prompt exceeds the Program capacity");
        }
        auto base = std::make_shared<RequestBasePlanImpl>();
        base->prompt.reserve(data.token_ids.size());
        for (const TokenId token : data.token_ids) {
            if (token < 0 || static_cast<std::uint32_t>(token) >= token_domain) {
                throw std::invalid_argument("prepared prompt token is outside the token domain");
            }
            base->prompt.push_back(static_cast<std::uint32_t>(token));
        }
        for (const PreparedImage& image : data.images) {
            if (image.patches == nullptr || image.cells == 0 ||
                image.first_token + image.cells > base->prompt.size()) {
                throw std::invalid_argument("prepared prompt has an image outside its tokens");
            }
        }
        if (!data.images.empty() && !executor.vision()) {
            throw std::invalid_argument("prepared prompt has images but the Engine has no vision");
        }
        base->images                          = data.images;
        base->allow_reuse                     = options.allow_prefix_reuse && data.reusable;
        if (!data.reuse_points.empty() && data.reuse_points.back() < base->prompt.size()) {
            base->marker = data.reuse_points.back();
        }
        if (prefix_reuse && base->allow_reuse) {
            for (const PreparedImage& image : base->images) { base->image_hashes.push_back(digest(*image.patches)); }
        }
        base->summary.prompt_tokens           = static_cast<std::uint32_t>(base->prompt.size());
        base->summary.requested_output_tokens = options.requested_output_tokens;
        const std::uint32_t capacity_output = capacity - base->summary.prompt_tokens + 1U;
        base->summary.effective_output_tokens =
            std::min(options.requested_output_tokens, capacity_output);
        base->summary.effective_limit_reason = options.requested_output_tokens <= capacity_output
                                                   ? FinishReason::OutputLimit
                                                   : FinishReason::ContextCapacity;
        base->summary.publish_continuation = false;
        base->sampling                     = translate(options.sampling);
        return RequestBasePlan(std::move(base));
    }

    void invalidate_prefix() noexcept { held = {}; }

    // Whether `request`'s prompt starts with the first `at` tokens of `plan`'s, the images that start below
    // `at` lying whole below it and being the same in both.
    [[nodiscard]] static bool shares_prefix(const RequestBasePlanImpl& plan, std::uint32_t at,
                                            const RequestBasePlanImpl& request) {
        if (plan.prompt.size() < at || request.prompt.size() < at ||
            !std::equal(plan.prompt.begin(), plan.prompt.begin() + at, request.prompt.begin())) {
            return false;
        }
        const auto images_below = [at](const RequestBasePlanImpl& p) {
            std::vector<std::tuple<std::size_t, std::uint32_t, std::uint64_t>> out;
            for (std::size_t i = 0; i < p.images.size(); ++i) {
                const PreparedImage& image = p.images[i];
                if (image.first_token >= at) { continue; }
                if (image.first_token + image.cells > at) { return std::optional<decltype(out)>{}; }
                out.emplace_back(image.first_token, image.cells, p.image_hashes[i]);
            }
            return std::optional<decltype(out)>{std::move(out)};
        };
        const auto mine = images_below(request), theirs = images_below(plan);
        return mine && theirs && *mine == *theirs;
    }

    // The slot of `from` whose checkpoint the request continues from: the latest one that lies before the end
    // of its prompt (a token is left to compute) and whose prefix the prompt starts with; -1 if none.
    [[nodiscard]] static int best_slot(const Held& from, const RequestBasePlanImpl& request) {
        int best = -1;
        for (std::size_t i = 0; i < kSlots; ++i) {
            const std::uint32_t at = from.at[i];
            if (from.base == nullptr || at == 0 || at >= request.prompt.size() ||
                (best >= 0 && at <= from.at[std::size_t(best)])) {
                continue;
            }
            if (shares_prefix(*from.base, at, request)) { best = int(i); }
        }
        return best;
    }

    // The spilled prefix a request continues from best (the latest checkpoint, then the most recent), or -1.
    [[nodiscard]] int best_spilled(const RequestBasePlanImpl& request) const {
        int best = -1;
        std::uint32_t best_at = 0;
        for (std::size_t i = 0; i < spilled.size(); ++i) {
            const int slot = best_slot(spilled[i].held, request);
            if (slot < 0) { continue; }
            const std::uint32_t at = spilled[i].held.at[std::size_t(slot)];
            if (best < 0 || at > best_at || (at == best_at && spilled[i].used > spilled[std::size_t(best)].used)) {
                best    = int(i);
                best_at = at;
            }
        }
        return best;
    }

    [[nodiscard]] std::vector<execution::SessionCheckpoint*> held_slots(const Held& state,
                                                                       std::vector<std::uint32_t>* positions = nullptr) {
        std::vector<execution::SessionCheckpoint*> out;
        for (std::size_t i = 0; i < kSlots; ++i) {
            if (state.at[i] == 0) { continue; }
            out.push_back(checkpoints[i].get());
            if (positions != nullptr) { positions->push_back(state.at[i]); }
        }
        return out;
    }

    // Moves the lane's prefix to host memory, so that the request about to overwrite the lane leaves it
    // reusable: the entries it extends are dropped, the least recently spilled ones leave until it fits, and
    // it is dropped itself when nothing more can leave. `keep` (an entry's `used`, 0: none) is not evicted.
    void spill_lane(std::uint64_t keep) {
        if (!arena || !held.any()) { return; }
        const std::uint32_t end = held.last();
        const auto slots        = held_slots(held);
        const std::size_t bytes = executor.prefix_host_bytes(slots.size(), end);
        std::erase_if(spilled, [&](const Spilled& entry) {
            return entry.used != keep && entry.held.last() <= end &&
                   shares_prefix(*held.base, entry.held.last(), *entry.held.base);
        });
        std::optional<HostContextAllocation> memory = arena->allocate(bytes);
        while (!memory) {
            auto victim = spilled.end();
            for (auto it = spilled.begin(); it != spilled.end(); ++it) {
                if (it->used != keep && (victim == spilled.end() || it->used < victim->used)) { victim = it; }
            }
            if (victim == spilled.end()) { return; }
            spilled.erase(victim);
            memory = arena->allocate(bytes);
        }
        executor.spill(*session, slots, end, static_cast<std::byte*>(memory->data()), bytes);
        spilled.push_back(Spilled{held, end, bytes, std::move(*memory), ++spill_clock});
        ++spills;
    }

    // Brings a spilled prefix back into the lane (its planes and checkpoints; the Session continues from a
    // slot through restore()).
    void unspill_into_lane(std::uint64_t id) {
        const auto it = std::find_if(spilled.begin(), spilled.end(), [&](const Spilled& e) { return e.used == id; });
        if (it == spilled.end()) { throw std::logic_error("the spilled prefix to restore is gone"); }
        Spilled entry = std::move(*it);
        spilled.erase(it);
        std::vector<std::uint32_t> positions;
        const auto slots = held_slots(entry.held, &positions);
        executor.unspill(*session, slots, positions, entry.planes_end,
                         static_cast<const std::byte*>(entry.memory.data()), entry.bytes);
        held          = entry.held;
        session_dirty = true;
        ++unspills;
    }

    // Prepares the Session for a request and returns how many of its first tokens it already holds. From the
    // lane's own checkpoints when its prompt continues them; else from a spilled prefix (the lane's one is
    // spilled first); else from reset.
    std::uint32_t acquire_prefix(const std::shared_ptr<RequestBasePlanImpl>& request) {
        if (!checkpoints[0]) {
            if (session_dirty) {
                executor.reset(*session);
                session_dirty = false;
            }
            return 0;
        }
        int slot = request->allow_reuse ? best_slot(held, *request) : -1;
        try {
            if (slot < 0) {
                const int entry = request->allow_reuse ? best_spilled(*request) : -1;
                const std::uint64_t id = entry >= 0 ? spilled[std::size_t(entry)].used : 0;
                spill_lane(id);
                invalidate_prefix();
                if (id != 0) {
                    unspill_into_lane(id);
                    slot = best_slot(held, *request);
                }
            }
            if (slot < 0) {
                invalidate_prefix();
                if (session_dirty) {
                    executor.reset(*session);
                    session_dirty = false;
                }
                // The checkpoints this request takes describe its prompt.
                if (request->allow_reuse) { held.base = request; }
                return 0;
            }
            // Continue from the slot: the planes below `at` hold this prompt's first tokens, the rings,
            // histories and drafter state come back from the copy, the rest is zeroed as reset leaves it,
            // and the later checkpoints no longer describe the planes.
            const std::uint32_t at = held.at[std::size_t(slot)];
            executor.restore(*session, *checkpoints[std::size_t(slot)]);
            for (std::uint32_t& p : held.at) {
                if (p > at) { p = 0; }
            }
            held.base = request;
            // A checkpoint at the end of the earlier prompt that is also this prompt's marker (the earlier
            // prompt ended where this one's last message starts) moves to slot 1, since the end of this prompt
            // goes to slot 0: a retry or an edit of the last message then continues from it.
            if (slot == 0 && request->marker == at) {
                std::swap(checkpoints[0], checkpoints[1]);
                held.at[1] = at;
                held.at[0] = 0;
            }
            session_dirty = true;
            return at;
        } catch (...) {
            invalidate_prefix();
            throw;
        }
    }

    std::optional<SequenceHandle> bind(const RequestBasePlan& base, runtime::LaneId id) {
        if (id.value != 0) { throw std::invalid_argument("Inkling-2 has one lane"); }
        if (base.impl_ == nullptr) { throw std::invalid_argument("request plan is empty"); }
        if (lane.lifecycle != Lifecycle::Empty) { return std::nullopt; }
        const std::uint32_t reused = acquire_prefix(base.impl_);
        install_sampling(base.impl_->sampling);
        lane.base      = base.impl_;
        lane.lifecycle = Lifecycle::Prefill;
        lane.epoch     = next_epoch++;
        lane.cursor    = reused;
        lane.reused    = reused;
        lane.image_rows.clear();
        lane.timings   = {};
        lane.pending_rows = 0;
        lane.speculative  = SpeculativeStats{
            .backend               = draft_tokens != 0 ? SpeculativeBackend::DSpark
                                                       : SpeculativeBackend::None,
            .enabled               = draft_tokens != 0,
            .draft_window          = draft_tokens,
            .accepted_per_position = std::vector<std::uint64_t>(draft_tokens, 0),
        };
        return handle();
    }

    ResourceReservation reserve_units(std::span<const ExecutionUnit> units) {
        for (const ExecutionUnit& unit : units) {
            if (!valid(unit.sequence)) { throw std::logic_error("execution unit has a stale lane"); }
            switch (unit.kind) {
            case ExecutionUnitKind::Prefill:
                if (lane.lifecycle != Lifecycle::Prefill) {
                    throw std::logic_error("prefill unit for a sequence that is not prefilling");
                }
                break;
            case ExecutionUnitKind::Decode:
                if (lane.lifecycle != Lifecycle::Active || session->length() >= capacity) {
                    throw std::logic_error("decode unit exceeds the sequence context");
                }
                break;
            case ExecutionUnitKind::Control:
                if (lane.lifecycle != Lifecycle::Active || lane.pending_open || unit.tokens == 0 ||
                    unit.tokens > kMaxForcedTokens ||
                    static_cast<std::uint64_t>(session->length()) + unit.tokens > capacity) {
                    throw std::logic_error("control unit exceeds the sequence context");
                }
                break;
            case ExecutionUnitKind::Replay:
                throw std::logic_error("Inkling-2 has no replay unit");
            }
        }
        return {.reserved = true, .shortage = {}};
    }

    // The round's first `count` host().tokens; commit advances the session by `rows` verified rows
    // (0 after a decode step, which has advanced it already).
    PendingBatch make_pending(std::uint32_t count, std::uint32_t rows,
                              runtime::ExecutionTiming timing) {
        PendingBatch out;
        out.owner_        = this;
        out.epoch_        = lane.epoch;
        std::copy_n(host().tokens, count, out.tokens_.begin());
        out.count_        = static_cast<std::int32_t>(count);
        out.timing_       = timing;
        lane.pending_rows = rows;
        lane.pending_open = true;
        lane.lifecycle    = Lifecycle::Pending;
        return out;
    }

    [[nodiscard]] bool valid_pending(const PendingBatch& pending) const noexcept {
        return pending.owner_ == this && lane.pending_open && lane.lifecycle == Lifecycle::Pending &&
               pending.epoch_ == lane.epoch;
    }

    // Loads the tower's weights from the artifact and binds the tower over them. Throws what the
    // load throws and leaves nothing loaded.
    void load_vision() {
        const auto started = Clock::now();
        vision.weights->load(vision_context());
        try {
            executor.bind_vision(vision.weights->weights());
        } catch (...) {
            vision.weights->release();
            throw;
        }
        ++vision.loads;
        vision.last_load_seconds = seconds_since(started);
        vision.idle_since        = Clock::now();
    }

    // Makes the tower ready for images of up to `patches` patches: the weights loaded if they are not,
    // the scratch acquired if it is not held. A load that cannot be had (device memory, the host
    // staging, the artifact file) is a failure of this request alone: whatever this call loaded is
    // released again and the Program is as it was.
    void ensure_vision(std::uint32_t patches) {
        const bool loaded_here = !vision.weights->resident();
        try {
            if (loaded_here) { load_vision(); }
            if (!vision.pinned) { executor.acquire_vision_scratch(patches); }
        } catch (const DeviceAllocationError& error) {
            fail_vision_load(loaded_here, "not enough device memory", error);
        } catch (const HostMemoryError& error) {
            fail_vision_load(loaded_here, "not enough host memory", error);
        } catch (const artifact::ArtifactError& error) {
            fail_vision_load(loaded_here, "the artifact could not be read", error);
        }
    }

    [[noreturn]] void fail_vision_load(bool loaded_here, const char* reason,
                                       const std::exception& error) {
        if (loaded_here && vision.weights->resident()) {
            executor.unbind_vision();
            vision.weights->release();
            ++vision.unloads;
        }
        throw runtime::RequestScopedFailure(std::string("the vision tower could not be loaded for "
                                                        "this request (") +
                                            reason + "): " + error.what());
    }

    // Releases the tower's weights and its binding; the Engine calls it when no request that carries
    // an image is queued or running and the tower has been idle for its timeout.
    bool release_vision() {
        if (!executor.vision() || vision.pinned || !vision.weights->resident()) { return false; }
        if (lane.lifecycle != Lifecycle::Empty && lane.base && !lane.base->images.empty()) {
            throw std::logic_error("the vision tower is released while a request with images runs");
        }
        executor.unbind_vision();
        vision.weights->release();
        ++vision.unloads;
        return true;
    }

    // The tower's rows of every image of the request, in host memory for the chunks that carry them.
    void encode_images() {
        const auto started       = Clock::now();
        const std::size_t hidden = parameters.model.config().hidden_size;
        std::uint32_t widest     = 0;
        for (const PreparedImage& image : lane.base->images) {
            if (image.first_token + image.cells <= lane.cursor) { continue; } // inside the reused prefix
            widest = std::max(widest, std::uint32_t(image.grid_w) * std::uint32_t(image.grid_h));
        }
        ensure_vision(widest);
        lane.image_rows.clear();
        try {
            for (const PreparedImage& image : lane.base->images) {
                const bool inside = image.first_token + image.cells <= lane.cursor;
                auto& rows = lane.image_rows.emplace_back(inside ? std::size_t(0) : std::size_t(image.cells) * hidden);
                if (inside) { continue; }
                const std::uint32_t made =
                    executor.encode_image(*image.patches, image.grid_w, image.grid_h, rows);
                if (made != image.cells) {
                    throw std::logic_error("the vision tower made a different number of rows than "
                                           "the image's cells");
                }
            }
        } catch (...) {
            if (!vision.pinned) { executor.release_vision_scratch(); }
            throw;
        }
        if (!vision.pinned) { executor.release_vision_scratch(); }
        vision.idle_since = Clock::now();
        lane.timings.vision_seconds += seconds_since(started);
    }

    PrefillProgress advance_prefill(SequenceHandle sequence, runtime::ExecutionTiming* failed,
                                    runtime::TokenMaskProvider* masks) {
        if (!valid(sequence)) { throw std::logic_error("prefill has a stale lane"); }
        if (lane.lifecycle != Lifecycle::Prefill) {
            throw std::logic_error("prefill for a sequence that is not prefilling");
        }
        const auto& prompt        = lane.base->prompt;
        const std::uint32_t total = static_cast<std::uint32_t>(prompt.size());
        // With prefix reuse a chunk ends at the prompt's message marker, where the checkpoint of slot 1 is taken.
        const bool taking         = checkpoints[0] != nullptr && lane.base->allow_reuse;
        const std::uint32_t marker = taking ? lane.base->marker : 0;
        std::uint32_t rows        = std::min(chunk, total - lane.cursor);
        if (marker > lane.cursor && marker < lane.cursor + rows) { rows = marker - lane.cursor; }
        const bool last           = lane.cursor + rows == total;
        const auto started        = Clock::now();
        runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed);
        session_dirty = true;
        // A failure leaves the planes in a state the checkpoint no longer describes.
        struct Guard {
            ProgramImpl& program;
            bool armed = true;
            ~Guard() { if (armed) { program.invalidate_prefix(); } }
        } guard{*this};
        // Once per request, for the images the continued prefix does not already hold.
        if (lane.cursor == lane.reused &&
            std::any_of(lane.base->images.begin(), lane.base->images.end(), [&](const PreparedImage& image) {
                return image.first_token + image.cells > lane.cursor;
            })) {
            encode_images();
        }
        // The pieces of images that fall inside this chunk, rows relative to it.
        std::vector<execution::ImageRows> pieces;
        for (std::size_t i = 0; i < lane.base->images.size(); ++i) {
            const PreparedImage& image = lane.base->images[i];
            const std::size_t from     = std::max<std::size_t>(image.first_token, lane.cursor);
            const std::size_t to =
                std::min<std::size_t>(image.first_token + image.cells, lane.cursor + rows);
            if (from >= to) { continue; }
            const std::size_t hidden = parameters.model.config().hidden_size;
            pieces.push_back({std::uint32_t(from - lane.cursor),
                              std::span<const std::uint16_t>(lane.image_rows[i])
                                  .subspan((from - image.first_token) * hidden, (to - from) * hidden)});
        }
        executor.prefill(*session,
                         std::span<const std::uint32_t>(prompt).subspan(lane.cursor, rows),
                         static_cast<std::int64_t>(lane.cursor),
                         last ? execution::kLastRow : std::size_t(rows), {}, pieces);
        if (last) {
            bind_mask(masks);
            sample_rows(1, static_cast<std::int32_t>(total), ops::kSamplePurposePrefill);
        }
        timing.begin_wait();
        device.synchronize();
        timing.end_wait();
        lane.cursor += rows;
        lane.timings.prefill_seconds += seconds_since(started);
        if (last) { lane.image_rows.clear(); }
        if (taking && (last || lane.cursor == marker)) {
            // The Session is at the marker or at the end of the prompt: the state a later prompt that starts
            // with the first tokens continues from, as long as the planes below it stay.
            const std::size_t slot = last ? 0 : 1;
            executor.save(*session, *checkpoints[slot]);
            held.base     = lane.base;
            held.at[slot] = lane.cursor;
        }
        guard.armed = false;

        PrefillProgress out;
        out.summary = {.prompt_tokens = total, .reused_prompt_tokens = lane.reused,
                       .prefix_reuse_path = lane.reused != 0 ? PrefixReusePath::Checkpoint : PrefixReusePath::Root};
        out.processed_prompt_tokens = rows;
        out.complete                = last;
        if (last) {
            out.timing = timing.finish();
            out.pending.emplace(make_pending(1, 0, out.timing));
        } else {
            out.timing = timing.finish();
        }
        return out;
    }

    PendingBatch decode(std::span<const SequenceHandle> sequences,
                        std::span<const runtime::RoundBudget> budgets,
                        runtime::ExecutionTiming* failed, runtime::TokenMaskProvider* masks) {
        if (sequences.size() != 1 || budgets.size() != 1 || !valid(sequences[0])) {
            throw std::invalid_argument("decode membership is invalid");
        }
        if (lane.lifecycle != Lifecycle::Active || lane.pending_open) {
            throw std::logic_error("decode for a sequence that is not active");
        }
        const std::int64_t position = session->length();
        if (position >= static_cast<std::int64_t>(capacity)) {
            throw std::logic_error("decode position exceeds the sequence context");
        }
        const auto started = Clock::now();
        runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed);
        session_dirty = true;
        bind_mask(masks);
        // A round yields at most one token more than it has drafts, so the drafts stay under the
        // round's output budget (the Engine's output limit and thinking budget); the drafter's
        // block must lie inside the context. The vocabulary mask of a round (the thinking marker
        // after the thinking budget applied) is one mask for every position of the round, which each
        // row's sampler launch applies, so a masked round speculates like any other.
        const std::uint32_t remaining = budgets[0].generated_tokens_remaining;
        const std::uint32_t drafts =
            lane.speculate && remaining >= 2 && position + executor.draft_width() + 1 <= kv_capacity
                ? std::min(draft_tokens, remaining - 1)
                : 0;
        std::uint32_t produced = 1;
        std::uint32_t rows     = 0;
        if (drafts != 0) {
            produced = speculative_round(position, drafts);
            rows     = produced;
        } else {
            executor.decode_step(*session, static_cast<std::uint32_t>(lane.last_token), position);
            sample_rows(1, static_cast<std::int32_t>(position + 1), ops::kSamplePurposeDecode);
            if (draft_tokens != 0) { ++lane.speculative.fallback_steps; }
        }
        timing.begin_wait();
        device.synchronize();
        timing.end_wait();
        lane.timings.decode_seconds += seconds_since(started);
        return make_pending(produced, rows, timing.finish());
    }

    // One speculative round at `position` (the session's length): the drafter proposes `drafts`
    // tokens after the newest token, the target verifies that token and the drafts as one call, and
    // every row's token is sampled as a plain decode round at its position samples it. Draft i
    // stands when the token sampled after the rows before it equals it. The round yields the
    // sampled tokens of the rows through the first draft that does not stand (all of them when every
    // draft does), which are the tokens plain decoding yields, and commits those rows. Returns the
    // token count; the tokens are in host().tokens once the stream has drained.
    std::uint32_t speculative_round(std::int64_t position, std::uint32_t drafts) {
        std::int32_t proposed[kMaxRoundTokens];
        float confidence[kMaxRoundTokens];
        executor.draft(*session, lane.last_token, std::span(proposed, drafts),
                       std::span(confidence, drafts));
        std::uint32_t fed[kMaxRoundTokens];
        std::int32_t greedy[kMaxRoundTokens];
        fed[0] = static_cast<std::uint32_t>(lane.last_token);
        for (std::uint32_t i = 0; i < drafts; ++i) {
            fed[i + 1] = static_cast<std::uint32_t>(proposed[i]);
        }
        executor.verify(*session, std::span<const std::uint32_t>(fed, drafts + 1), position,
                        std::span(greedy, drafts + 1));
        sample_rows(drafts + 1, static_cast<std::int32_t>(position + 1), ops::kSamplePurposeDecode);
        device.synchronize();
        std::uint32_t accepted = 0;
        while (accepted < drafts && host().tokens[accepted] == proposed[accepted]) { ++accepted; }
        SpeculativeStats& stats = lane.speculative;
        ++stats.rounds;
        stats.drafted_tokens += drafts;
        stats.accepted_tokens += accepted;
        for (std::uint32_t i = 0; i < accepted; ++i) { ++stats.accepted_per_position[i]; }
        return accepted + 1;
    }

    // Runs the sequence's newest token and all but the last of the forced tokens through the model
    // in one multi-row call, and makes the last forced token the newest, as `row_stride` rounds of
    // decode would. Nothing is sampled. The Engine has already committed the tokens to the output.
    runtime::ExecutionTiming
    append_forced_tokens(std::span<const SequenceHandle> sequences,
                         std::span<const TokenId> forced, std::uint32_t row_stride,
                         std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
                         runtime::ExecutionTiming* failed) {
        runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed);
        if (sequences.size() != 1 || row_stride == 0 || row_stride > kMaxForcedTokens ||
            forced.size() != row_stride || prefix_execution_splits.size() != 1 ||
            prefix_execution_splits[0]) {
            throw std::invalid_argument("forced-token membership is invalid");
        }
        if (!valid(sequences[0]) || lane.lifecycle != Lifecycle::Active || lane.pending_open) {
            throw std::logic_error("forced tokens for a sequence that is not active");
        }
        const std::int64_t position = session->length();
        if (position + row_stride > capacity) {
            throw std::logic_error("forced tokens exceed the sequence context");
        }
        std::vector<std::uint32_t> fed;
        fed.reserve(row_stride);
        fed.push_back(static_cast<std::uint32_t>(lane.last_token));
        for (std::uint32_t i = 0; i + 1 < row_stride; ++i) {
            fed.push_back(static_cast<std::uint32_t>(forced[i]));
        }
        for (const TokenId token : forced) {
            if (token < 0 || static_cast<std::uint32_t>(token) >= token_domain) {
                throw std::invalid_argument("forced token is outside the token domain");
            }
        }
        const auto started = Clock::now();
        session_dirty      = true;
        const cudaStream_t stream = device.stream();
        if (host().config.token_counts != nullptr) {
            // The penalties count every generated token, forced ones included.
            CUDA_CHECK(cudaMemcpyAsync(at<void>(layout.forced_offset), forced.data(),
                                       forced.size_bytes(), cudaMemcpyHostToDevice, stream));
            const Device dev = device.device();
            const Tensor ids(at<void>(layout.forced_offset), dev, DType::I32,
                             {static_cast<std::int32_t>(row_stride)});
            Tensor counts(at<void>(layout.counts_offset), dev, DType::I32,
                          {static_cast<std::int32_t>(token_domain)});
            ops::increment_token_counts(ids, counts, view);
        }
        executor.prefill(*session, fed, position, fed.size());
        timing.begin_wait();
        device.synchronize();
        timing.end_wait();
        lane.last_token = forced.back();
        lane.timings.decode_seconds += seconds_since(started);
        return timing.finish();
    }

    CommitResult commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions,
                        runtime::CommitObservation observation, runtime::ExecutionTiming* failed) {
        runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Post, failed);
        const bool valid_batch = valid_pending(pending);
        const auto tokens      = pending.tokens_;
        const auto count       = static_cast<std::uint32_t>(pending.count_);
        pending.owner_         = nullptr;
        if (!valid_batch || decisions.size() != 1) {
            if (valid_batch) { release(); }
            throw std::logic_error("pending transaction capability or decision shape is invalid");
        }
        const runtime::CommitDecision& decision = decisions[0];
        const bool discarded                    = decision.cancelled || decision.failed;
        if ((decision.cancelled && decision.failed) ||
            (discarded && (decision.accepted_tokens != 0 || !decision.terminal)) ||
            (!discarded && (decision.accepted_tokens == 0 || decision.accepted_tokens > count ||
                            (!decision.terminal && decision.accepted_tokens != count))) ||
            decision.prefix_execution_split_after) {
            release();
            throw std::logic_error("pending transaction decision is invalid");
        }
        lane.pending_open = false;
        CommitResult out;
        out.row_count = 1;
        CommitRowResult& row = out.rows[0];
        if (discarded) {
            row.timings     = lane.timings;
            row.speculative = lane.speculative;
            row.disposition = decision.failed ? runtime::CommitDisposition::FailedReleased
                                              : runtime::CommitDisposition::CancelledReleased;
            release();
        } else if (decision.terminal) {
            lane.lifecycle  = Lifecycle::Finishable;
            row.disposition = runtime::CommitDisposition::Finishable;
        } else {
            // Everything the round verified past the accepted rows lies beyond the new length and
            // is rewritten by the next round.
            if (lane.pending_rows != 0) { executor.commit(*session, decision.accepted_tokens); }
            lane.lifecycle  = Lifecycle::Active;
            lane.last_token = tokens[decision.accepted_tokens - 1];
            row.disposition = runtime::CommitDisposition::Active;
        }
        if (!discarded && observation == runtime::CommitObservation::AllRows) {
            row.timings     = lane.timings;
            row.speculative = lane.speculative;
        }
        row.speculative_counters = {lane.speculative.rounds, lane.speculative.drafted_tokens,
                                    lane.speculative.accepted_tokens,
                                    lane.speculative.fallback_steps};
        out.timing = timing.finish();
        return out;
    }

    DiscardResult abort_pending(PendingBatch&& pending) noexcept {
        DiscardResult out;
        const bool valid_batch = valid_pending(pending);
        pending.owner_         = nullptr;
        if (!valid_batch) { return out; }
        // The sampled token was never committed; the sequence cannot continue.
        release();
        out.row_count = 1;
        out.status    = runtime::ConsumeStatus::Consumed;
        return out;
    }

    FinishResult finish(SequenceHandle sequence) noexcept {
        FinishResult out;
        if (!valid(sequence) || lane.pending_open || lane.lifecycle != Lifecycle::Finishable) {
            return out;
        }
        out.timings     = lane.timings;
        out.speculative = std::move(lane.speculative);
        release();
        out.status = runtime::ConsumeStatus::Consumed;
        return out;
    }

    AbortResult abort(SequenceHandle sequence) noexcept {
        AbortResult out;
        if (!valid(sequence) || lane.pending_open) { return out; }
        out.timings     = lane.timings;
        out.speculative = lane.speculative;
        try {
            device.synchronize();
            executor.synchronize_drafter();
        } catch (...) { return out; }
        release();
        out.status = runtime::ConsumeStatus::Consumed;
        return out;
    }

    void fail_all_cleanup() noexcept {
        invalidate_prefix();
        try {
            device.synchronize();
            executor.synchronize_drafter();
        } catch (...) {}
        release();
    }

    // When the weights became idle; nothing while they are not on the device or are pinned.
    [[nodiscard]] std::optional<Clock::time_point> vision_idle_since() const noexcept {
        if (!executor.vision() || vision.pinned || !vision.weights->resident()) { return {}; }
        return vision.idle_since;
    }

    MemorySummary memory_summary() const {
        MemorySummary out;
        const auto& stats = parameters.model.storage_stats();
        out.device        = device.device().index();
        out.max_context   = capacity;
        out.prefill_chunk = chunk;
        out.kv_capacity   = kv_capacity;
        // A pinned tower is part of the startup weights; a releasable one is reported on its own.
        const std::size_t weights =
            stats.device_capacity_bytes + (vision.pinned && !vision_off_device ? vision.weight_bytes : 0);
        out.weights       = ArenaMemorySummary{weights, weights, weights};
        out.sequence      = ArenaMemorySummary{session_bytes, session_bytes, session_bytes};
        const std::size_t scratch = executor_bytes + layout.total_bytes;
        out.workspace             = ArenaMemorySummary{scratch, scratch, scratch};
        out.kv_payload_bytes      = session_bytes;
        out.kv_cache              = kv_encoding == execution::KvEncoding::Int8 ? KvCacheStorage::Int8Group64
                                                                                      : KvCacheStorage::Mxfp8;
        if (executor.vision()) {
            const auto& config = *parameters.model.config().vision;
            out.vision_residency = VisionResidencySummary{
                .always_resident = vision.pinned,
                .resident        = vision.weights->resident(),
                .weights_bytes   = vision.weight_bytes,
                .scratch_bytes   = vision.scratch_bytes,
                .reserved_bytes  = execution::vision_stage_bytes(config, chunk) +
                                  (vision.pinned && !vision_off_device ? vision.weight_bytes + vision.scratch_bytes : 0),
                .loads           = vision.loads,
                .unloads         = vision.unloads,
                .last_load_seconds = vision.last_load_seconds};
        }
        if (!sidecars.empty()) {
            const auto main = describe_device(device.device().index(), "device");
            out.main_device_name       = main.name;
            out.main_device_pci_bus_id = main.pci_bus_id;
            for (std::size_t i = 0; i < sidecars.size(); ++i) {
                const SidecarPlan& side = sidecars[i];
                out.sidecar_devices.push_back(SidecarDeviceSummary{
                    .device                      = side.device.ordinal,
                    .name                        = side.device.name,
                    .pci_bus_id                  = side.device.pci_bus_id,
                    .components                  = side.components,
                    .device_budget_bytes         = side.budget_bytes,
                    .reserved_bytes              = side.reserved_bytes,
                    .on_demand_bytes             = side.on_demand_bytes,
                    .kv_capacity_headroom_bytes  = side.headroom_bytes,
                    .planned_slack_bytes         = side.planned_slack_bytes,
                    .available_after_startup_bytes =
                        i < sidecar_free_after_startup.size() ? sidecar_free_after_startup[i] : 0});
            }
        }
        if (drafter_off_device && link) {
            const int taps = int(parameters.model.config().dspark->target_visits.size());
            const std::size_t rows = std::size_t(draft_tokens) + 1;
            const SidecarPlan* side = nullptr;
            for (const SidecarPlan& s : sidecars) { if (s.drafter) { side = &s; } }
            DeviceLinkSummary summary;
            summary.from_device        = device.device().index();
            summary.to_device          = side ? side->device.ordinal : 0;
            summary.requested          = device_link_mode_name(link->requested);
            summary.backend            = device_link_backend_name(link->backend);
            summary.reason             = link->reason;
            summary.host_round_trip_us = link->host_round_trip_us;
            summary.peer_round_trip_us = link->peer_round_trip_us;
            summary.probe_bytes        = link->round_trip_bytes;
            summary.bytes_per_round    = rows * (std::size_t(taps) * parameters.model.config().hidden_size * 4 + 4);
            summary.export_bytes       = execution::remote_drafter_plan(parameters.model.config(), kv_capacity, chunk).export_bytes;
            summary.pinned_host_bytes  = DeviceLink::host_bytes_for(
                link->backend, summary.export_bytes / execution::kTapSlots, execution::kTapSlots);
            out.device_link = std::move(summary);
        }
        return out;
    }
};

} // namespace detail

RequestBasePlan::RequestBasePlan(std::shared_ptr<detail::RequestBasePlanImpl> impl) noexcept
    : impl_(std::move(impl)) {}

RequestBasePlan::RequestBasePlan(RequestBasePlan&&) noexcept            = default;
RequestBasePlan& RequestBasePlan::operator=(RequestBasePlan&&) noexcept = default;
RequestBasePlan::~RequestBasePlan()                                     = default;

const runtime::RequestPlanSummary& RequestBasePlan::summary() const noexcept {
    static const runtime::RequestPlanSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

Program::Program(std::unique_ptr<detail::ProgramImpl> impl) noexcept : impl_(std::move(impl)) {}

Program::~Program() noexcept = default;

RequestBasePlan Program::plan_request(PreparedPrompt&& prompt,
                                      const runtime::ResolvedExecutionOptions& options) {
    return impl_->plan_request(std::move(prompt), options);
}

std::optional<SequenceHandle> Program::bind(const RequestBasePlan& base, runtime::LaneId lane) {
    return impl_->bind(base, lane);
}

std::uint32_t Program::bound_prefix_tokens(SequenceHandle sequence) const noexcept {
    return impl_->valid(sequence) ? impl_->lane.reused : 0;
}

ResourceReservation Program::reserve_units(std::span<const ExecutionUnit> units) {
    return impl_->reserve_units(units);
}

PrefillProgress Program::advance_prefill(SequenceHandle sequence, runtime::ExecutionTiming* timing,
                                         runtime::TokenMaskProvider* masks) {
    return impl_->advance_prefill(sequence, timing, masks);
}

PendingBatch Program::decode(std::span<const SequenceHandle> sequences,
                             std::span<const runtime::RoundBudget> budgets,
                             runtime::ExecutionTiming* timing, runtime::TokenMaskProvider* masks) {
    return impl_->decode(sequences, budgets, timing, masks);
}

runtime::ExecutionTiming Program::append_forced_tokens(
    std::span<const SequenceHandle> sequences, std::span<const TokenId> row_major_tokens,
    std::uint32_t row_stride, std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
    runtime::ExecutionTiming* failed_timing) {
    return impl_->append_forced_tokens(sequences, row_major_tokens, row_stride,
                                       prefix_execution_splits, failed_timing);
}

CommitResult Program::commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> d,
                             runtime::CommitObservation observation,
                             runtime::ExecutionTiming* failed) {
    return impl_->commit(std::move(pending), d, observation, failed);
}

DiscardResult Program::abort_pending(PendingBatch&& pending) noexcept {
    return impl_->abort_pending(std::move(pending));
}

FinishResult Program::finish(SequenceHandle sequence) noexcept { return impl_->finish(sequence); }

AbortResult Program::abort(SequenceHandle sequence) noexcept { return impl_->abort(sequence); }

void Program::fail_all_cleanup() noexcept { impl_->fail_all_cleanup(); }

PhysicalUsageSnapshot Program::physical_usage() const noexcept {
    PhysicalUsageSnapshot out;
    out.capacity.state_slots = 1;
    out.occupied.state_slots = impl_->lane.lifecycle != detail::Lifecycle::Empty ? 1U : 0U;
    return out;
}

MemorySummary Program::memory_summary() const { return impl_->memory_summary(); }

void Program::reset_memory_peaks() noexcept {}

std::optional<std::chrono::steady_clock::time_point> Program::vision_idle_since() const noexcept {
    return impl_->vision_idle_since();
}

bool Program::release_vision() { return impl_->release_vision(); }

std::unique_ptr<Program> create_program(const execution::Parameters& parameters, SequencePlan&& plan,
                                        DeviceContext& device, const StartupObserver&) {
    if (plan.impl_ == nullptr) { throw std::invalid_argument("sequence plan is empty"); }
    if (plan.impl_->profile != parameters.profile) {
        throw std::invalid_argument("sequence plan belongs to another model instance");
    }
    const auto before = device_memory_snapshot(device.device());
    auto impl         = std::make_unique<detail::ProgramImpl>(parameters, *plan.impl_, device);
    device.synchronize();
    const auto after = device_memory_snapshot(device.device());
    const std::int64_t growth = device_memory_growth(before, after);
    const auto grown        = static_cast<std::size_t>(std::max<std::int64_t>(0, growth));
    // A pinned tower's weights are accounted as weights, not as the executor's growth.
    const auto accounted = impl->session_bytes + impl->layout.total_bytes +
                           (impl->vision.pinned && !impl->vision_off_device ? impl->vision.weight_bytes : 0);
    impl->executor_bytes    = grown > accounted ? grown - accounted : 0;
    plan.impl_.reset();
    return std::unique_ptr<Program>(new Program(std::move(impl)));
}

} // namespace ninfer::models::inkling2
