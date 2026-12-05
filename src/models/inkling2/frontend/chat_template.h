#pragma once

#include "ninfer/types.h"
#include "text/byte_span.h"
#include "text/jinja.h"

#include <nlohmann/json.hpp>

#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::inkling2::frontend {

// The rendered prompt. literal_spans are the bytes that came from request input (message text,
// tool declarations, call arguments): added-token text inside them stays ordinary text.
struct RenderedChat {
    std::string text;
    std::vector<text::ByteSpan> literal_spans;
    // Images the template rendered, as one placeholder token each, in message order: the media parts
    // of the messages.
    std::size_t images = 0;
};

// Inkling-2-Mini's chat_template.jinja. The template has no generation prompt: the prompt ends
// after the last message and the model writes its own `<|message_model|>` header. It renders
// assistant history as `<|message_model|>` blocks closed by `<|content_model_end_sampling|>`, and
// its `reasoning_effort` defaults to 0.9. Developer messages are rendered as system messages. A
// tool choice of none renders no tool declarations; calls and results in the history still render.
// A message with images renders its content as a list of text and image parts, so that each image
// is the template's `<|content_image|><|unused_200054|><|end_message|>` block (one placeholder token,
// which the Frontend expands to the image's cells). Video, add_vision_id, continuation of a final
// assistant message and preserve_thinking have no template support and are rejected.
class CompiledChatTemplate {
public:
    [[nodiscard]] static CompiledChatTemplate
    resolve(std::string_view source, std::string source_name = "chat_template.jinja",
            nlohmann::ordered_json special_tokens = nlohmann::ordered_json::object());

    // Throws std::invalid_argument for unsupported input and for template errors, including the
    // template's own raise_exception checks.
    [[nodiscard]] RenderedChat render(const std::vector<ChatMessage>& messages,
                                      const PromptOptions& options      = {},
                                      const PreparationControl& control = {}) const;

private:
    CompiledChatTemplate(text::JinjaTemplate compiled, nlohmann::ordered_json special_tokens)
        : compiled_(std::move(compiled)), special_tokens_(std::move(special_tokens)) {}

    text::JinjaTemplate compiled_;
    nlohmann::ordered_json special_tokens_;
};

} // namespace ninfer::models::inkling2::frontend
