#pragma once

#include "models/common/qwen/frontend/tokenizer.h"
#include "models/common/qwen/frontend/tool_output_error.h"
#include "ninfer/types.h"
#include "runtime/contract/request.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::inkling2 {

class Frontend;

using PublishedOutput = std::vector<OutputEvent>;

namespace frontend {

// The special tokens that frame a model message, resolved from the tokenizer by content. A turn
// is a list of messages: `<|message_model|>` [function name] CONTENT-MARKER body
// `<|end_message|>`, closed by the stop token. The model writes every header itself.
struct MessageMarkers {
    TokenId header     = -1; // <|message_model|>
    TokenId thinking   = -1; // <|content_thinking|>: body is reasoning
    TokenId text       = -1; // <|content_text|>: body is content
    TokenId tool_error = -1; // <|content_tool_error|>: body is content
    TokenId tool_text  = -1; // <|content_invoke_tool_text|>: body is content
    TokenId call       = -1; // <|content_invoke_tool_json|>: body is {"name":..,"args":{..}}
    TokenId end        = -1; // <|end_message|>
    TokenId stop       = -1; // <|content_model_end_sampling|>

    // Throws std::invalid_argument when the tokenizer lacks a marker as one special token.
    [[nodiscard]] static MessageMarkers from(const qwen::frontend::Tokenizer& tokenizer);
};

// What the model may call, from the prompt's declarations.
struct DeclaredTools {
    std::vector<std::string> names;
};

} // namespace frontend

// One request's model output, interpreted as the message grammar above. Reasoning bodies are
// published on the Reasoning channel and text bodies on the Content channel; a call to a declared
// tool becomes ToolCallStart, ToolArgumentsDelta (the `args` object, verbatim) and ToolCallEnd.
// Bytes outside any message are published as content. A call to an undeclared function, or with
// a name outside the output contract, is published as content text. Constrained decoding and
// tool-choice constraints are not supported and are refused when the session is made.
//
// A thinking budget counts the model's own tokens inside thinking messages, the closing
// `<|end_message|>` included and the `<|content_thinking|>` that opens one not. When the count
// reaches the budget in an open thinking message, the session asks the Engine to append the
// closing tokens (pending_control_tokens: a short guidance text, then `<|end_message|>`) and from
// then on masks `<|content_thinking|>` out of sampling (grammar_masks), so the rest of the
// response is text. The appended tokens count in reasoning_tokens and the output limit, not in the
// budget.
class OutputSession {
public:
    OutputSession() noexcept;
    ~OutputSession();
    OutputSession(OutputSession&&) noexcept;
    OutputSession& operator=(OutputSession&&) noexcept;

    OutputSession(const OutputSession&)            = delete;
    OutputSession& operator=(const OutputSession&) = delete;

    [[nodiscard]] runtime::OutputDecision preview_model(std::span<const TokenId> tokens,
                                                        std::uint32_t total_budget_remaining,
                                                        FinishReason limit_reason);
    [[nodiscard]] std::uint32_t
    model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept;
    [[nodiscard]] std::span<const TokenId> pending_control_tokens() const noexcept;
    [[nodiscard]] runtime::OutputDecision preview_control(std::span<const TokenId> tokens,
                                                          std::uint32_t total_budget_remaining);
    void validate_generation_capacity(std::uint32_t effective_output_tokens) const;
    [[nodiscard]] runtime::OutputDecision preview_terminal(FinishReason reason);
    [[nodiscard]] PublishedOutput commit_preview();
    void discard_preview();
    [[nodiscard]] bool constrained() const noexcept;
    void observe_constraint(bool timings, double prepare_seconds) noexcept;
    void constraint_uploaded(std::size_t bytes) noexcept;
    [[nodiscard]] std::optional<ConstraintObservation> constraint_observation() const;
    [[nodiscard]] std::uint32_t grammar_masks(std::span<const TokenId> drafts,
                                              std::span<std::uint32_t> words);
    [[nodiscard]] std::vector<GeneratedToolCall> take_tool_calls() noexcept;
    [[nodiscard]] std::optional<qwen::frontend::ToolOutputError> output_error() const;
    [[nodiscard]] ToolCallParseDiagnostics tool_call_parse_diagnostics() const noexcept;
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept;
    [[nodiscard]] ThinkingBudgetStats thinking_stats() const noexcept;
    [[nodiscard]] std::optional<std::string> matched_stop_string() const;

private:
    class Impl;
    OutputSession(std::shared_ptr<const qwen::frontend::Tokenizer> tokenizer,
                  std::shared_ptr<const frontend::MessageMarkers> markers, StopPolicy policy,
                  OutputOptions output, std::shared_ptr<const frontend::DeclaredTools> tools,
                  ThinkingControlOptions thinking,
                  std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens);
    std::unique_ptr<Impl> impl_;

    friend class Frontend;
};

} // namespace ninfer::models::inkling2
