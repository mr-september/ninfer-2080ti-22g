#pragma once

#include "serve/generation_service.h"

#include <array>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>

namespace ninfer::serve {

// Free and total bytes of the serving device as reported by the driver, which includes other
// processes such as the desktop.
struct DeviceMemoryUsage {
    bool valid                = false;
    std::uint64_t free_bytes  = 0;
    std::uint64_t total_bytes = 0;
};

// Fixed-size request aggregates. Runtime counters remain owned and published by Engine.
class Metrics {
public:
    void configure(std::string model, const EngineOptions& options, const MemorySummary& memory,
                   RuntimeStats baseline);
    void first_token(const GenerationFirstTokenObservation& observation);
    void done(const GenerationOutcome& outcome);
    void rejected();
    void failed(bool cancelled);
    void response_failed();
    [[nodiscard]] std::string render(const RuntimeStats& runtime, bool ready) const;
    // JSON snapshot for the dashboard page: counters since attachment, current gauges and the most
    // recent settled requests. The page derives rates from successive snapshots.
    [[nodiscard]] std::string render_dashboard(const RuntimeStats& runtime, bool ready,
                                               const DeviceMemoryUsage& device) const;

private:
    struct Histogram {
        // Disjoint bins while recording; cumulative buckets are produced only when scraped.
        std::array<std::uint64_t, 21> bins{};
        double sum = 0.0;
        void observe(double seconds);
    };

    struct RecentRequest {
        double finished_unix_seconds    = 0.0;
        std::uint64_t engine_request_id = 0;
        bool cancelled                  = false;
        int prompt_tokens               = 0;
        int cached_tokens               = 0;
        int completion_tokens           = 0;
        double ttft_seconds             = 0.0;
        double total_seconds            = 0.0;
        double decode_tokens_per_second = 0.0;
        std::uint64_t draft_tokens      = 0;
        std::uint64_t accepted_tokens   = 0;
    };
    static constexpr std::size_t kRecentRequests = 32;

    struct Requests {
        std::uint64_t completed         = 0;
        std::uint64_t cancelled         = 0;
        std::uint64_t failed            = 0;
        std::uint64_t rejected          = 0;
        std::uint64_t response_failures = 0;
        std::array<std::uint64_t, 3> constraint_outcomes{};
        std::array<std::uint64_t, 3> constraint_cache{};
        double constraint_prepare_seconds     = 0;
        double constraint_mask_seconds        = 0;
        double constraint_matcher_seconds     = 0;
        std::uint64_t constraint_positions    = 0;
        std::uint64_t constraint_upload_bytes = 0;
        Histogram ttft;
        Histogram duration;
        Histogram queue;
    };

    std::string model_;
    EngineOptions options_;
    MemorySummary memory_;
    RuntimeStats baseline_;
    double start_seconds_ = 0.0;
    mutable std::mutex mutex_;
    Requests requests_;
    std::deque<RecentRequest> recent_;
};

} // namespace ninfer::serve
