#pragma once

#include "models/common/qwen/frontend/resources.h"
#include "models/inkling2/frontend/output_session.h"
#include "ninfer/types.h"
#include "runtime/contract/request.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::inkling2 {

struct FrontendOptions {
    std::filesystem::path chat_template_path;
    std::string chat_template_source;
    std::string chat_template_source_name;
    std::uint32_t max_context = 2'048;
};

struct PreparedPromptData {
    // Positions are the token indices: Inkling-2-Mini has no media or position remapping.
    std::vector<TokenId> token_ids;
    bool reusable = true;
    std::shared_ptr<const frontend::DeclaredTools> tools;
    double seconds          = 0.0;
    double tokenize_seconds = 0.0;
};

class Frontend;
class PreparedPromptAccess;

class PreparedPrompt {
public:
    PreparedPrompt() noexcept;
    ~PreparedPrompt();
    PreparedPrompt(PreparedPrompt&&) noexcept;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept;

    PreparedPrompt(const PreparedPrompt&)            = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    [[nodiscard]] PromptSummary summary() const;
    [[nodiscard]] PromptPreparationStats preparation_stats() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept;

private:
    explicit PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept;
    std::unique_ptr<PreparedPromptData> data_;

    friend class Frontend;
    friend class PreparedPromptAccess;
};

class PreparedPromptAccess {
public:
    [[nodiscard]] static const PreparedPromptData& view(const PreparedPrompt& prompt);
    [[nodiscard]] static PreparedPromptData take(PreparedPrompt&& prompt);
};

// Mirrors qwen::Frontend, the surface the Engine core calls, for Inkling-2-Mini: text input
// only, the model's own chat template, no output constraints, no tool-choice constraints.
// A thinking budget is enforced by the OutputSession. Context-cache hints in a PromptInput are
// ignored.
class Frontend {
public:
    Frontend(const Frontend&);
    Frontend& operator=(const Frontend&);
    Frontend(Frontend&&) noexcept;
    Frontend& operator=(Frontend&&) noexcept;
    ~Frontend();

    [[nodiscard]] PreparedPrompt prepare(PromptInput input,
                                         const PreparationControl& control = {}) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control = {}) const;
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_identity = true) const;
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;
    [[nodiscard]] MediaCacheSummary media_cache_summary() const;
    [[nodiscard]] OutputSession
    make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller_stop,
                        const OutputOptions& output                       = {},
                        const ThinkingControlOptions& thinking            = {},
                        const std::optional<OutputConstraint>& constraint = {},
                        const ToolChoice& tool_choice                     = {}) const;
    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept;
    [[nodiscard]] const ModelSamplingDefaults& sampling_defaults() const noexcept;

private:
    class Impl;
    explicit Frontend(std::shared_ptr<const Impl> impl) noexcept;
    std::shared_ptr<const Impl> impl_;

    friend Frontend make_frontend(const qwen::FrontendResources& resources, FrontendOptions options,
                                  ModelSamplingDefaults sampling);
};

[[nodiscard]] Frontend make_frontend(const qwen::FrontendResources& resources,
                                     FrontendOptions options, ModelSamplingDefaults sampling);

} // namespace ninfer::models::inkling2
