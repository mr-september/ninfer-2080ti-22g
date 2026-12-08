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
    // Images: the placeholder token the chat template writes for one (the artifact's vision
    // component names it), and the most cells (prompt tokens) one image may take. Empty / zero:
    // the Engine has no vision tower and a request with an image is refused.
    std::string image_token;
    std::uint32_t image_cells = 0;
};

// One image of a prompt: its cells are the prompt tokens [first_token, first_token + cells), all the
// placeholder token, and `patches` the tower's input (BF16 [grid_h * grid_w][20 * 20 * 3]).
struct PreparedImage {
    std::size_t first_token = 0;
    std::uint32_t cells     = 0;
    int grid_w = 0, grid_h = 0;
    std::shared_ptr<const std::vector<std::uint16_t>> patches;
};

struct PreparedPromptData {
    // Positions are the token indices: Inkling-2-Mini has no position remapping, and an image's
    // cells are tokens in sequence like any other.
    std::vector<TokenId> token_ids;
    std::vector<PreparedImage> images;
    bool reusable = true;
    // Token positions inside the prompt where a later prompt may branch off (ascending), for the Program's
    // prefix checkpoints: the start of the last message before the generation prompt.
    std::vector<std::uint32_t> reuse_points;
    std::shared_ptr<const frontend::DeclaredTools> tools;
    PromptPreparationStats stats;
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
    [[nodiscard]] bool has_images() const noexcept;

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

// Mirrors qwen::Frontend, the surface the Engine core calls, for Inkling-2-Mini: text and image
// input, the model's own chat template, no output constraints, no tool-choice constraints.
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
