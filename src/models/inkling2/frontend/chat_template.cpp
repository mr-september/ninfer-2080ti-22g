#include "models/inkling2/frontend/chat_template.h"

#include "models/common/qwen/frontend/media_cache.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::models::inkling2::frontend {
namespace {

using Json = nlohmann::ordered_json;

std::string_view role_name(ChatRole role) {
    switch (role) {
    case ChatRole::System:
    case ChatRole::Developer:
        return "system";
    case ChatRole::User:
        return "user";
    case ChatRole::Assistant:
        return "assistant";
    case ChatRole::Tool:
        return "tool";
    }
    throw std::invalid_argument("invalid chat role");
}

bool reserved_key(const std::string& key, const Json& special_tokens) {
    return key == "messages" || key == "tools" || key == "add_generation_prompt" ||
           key == "continue_final_message" || key == "additional_special_tokens" ||
           special_tokens.contains(key);
}

// The typed options and the template parameters name one effort. Inkling's template has no
// thinking switch: disabled thinking is effort "none", the template's level 0.
Json template_parameters(const PromptOptions& options, const Json& special_tokens) {
    Json context = options.chat_template_kwargs_json.empty()
                       ? Json::object()
                       : Json::parse(options.chat_template_kwargs_json);
    if (!context.is_object()) throw std::invalid_argument("chat_template_kwargs must be an object");
    for (const auto& item : context.items()) {
        if (reserved_key(item.key(), special_tokens)) {
            throw std::invalid_argument("chat_template_kwargs cannot override " + item.key());
        }
    }
    for (const char* name : {"enable_thinking", "reasoning_effort"}) {
        if (context.contains(name) && context[name].is_null()) context.erase(name);
    }
    std::optional<bool> thinking = options.enable_thinking;
    if (context.contains("enable_thinking")) {
        if (!context["enable_thinking"].is_boolean()) {
            throw std::invalid_argument("enable_thinking must be a boolean");
        }
        const bool value = context["enable_thinking"].get<bool>();
        if (thinking && *thinking != value) {
            throw std::invalid_argument("conflicting chat template parameter: enable_thinking");
        }
        thinking = value;
        context.erase("enable_thinking");
    }
    if (options.reasoning_effort) {
        const auto name = reasoning_effort_name(*options.reasoning_effort);
        if (name.empty()) throw std::invalid_argument("invalid reasoning effort");
        if (context.contains("reasoning_effort") && context["reasoning_effort"] != Json(std::string(name))) {
            throw std::invalid_argument("conflicting chat template parameter: reasoning_effort");
        }
        context["reasoning_effort"] = name;
    }
    if (thinking) {
        const bool none = context.contains("reasoning_effort") &&
                          context["reasoning_effort"] == Json("none");
        if (!*thinking) {
            if (context.contains("reasoning_effort") && !none) {
                throw std::invalid_argument("reasoning_effort conflicts with enable_thinking");
            }
            context["reasoning_effort"] = "none";
        } else if (none) {
            throw std::invalid_argument("reasoning_effort conflicts with enable_thinking");
        }
    }
    context.update(special_tokens);
    return context;
}

} // namespace

CompiledChatTemplate CompiledChatTemplate::resolve(std::string_view source, std::string source_name,
                                                   Json special_tokens) {
    return CompiledChatTemplate(text::JinjaTemplate(std::string(source), std::move(source_name)),
                                std::move(special_tokens));
}

RenderedChat CompiledChatTemplate::render(const std::vector<ChatMessage>& messages,
                                          const PromptOptions& options,
                                          const PreparationControl& control) const {
    namespace qfi = qwen::frontend;
    if (messages.empty()) throw std::invalid_argument("chat requires at least one message");
    qfi::check_preparation_control(control, "chat template");
    if (options.continuation != PromptContinuationMode::NewAssistantTurn) {
        throw RequestError::unsupported_parameter(
            "messages", "Inkling-2-Mini does not support assistant continuation");
    }
    if (options.preserve_thinking) {
        throw RequestError::unsupported_parameter(
            "preserve_thinking", "Inkling-2-Mini's chat template has no preserve_thinking");
    }
    if (options.add_vision_id) {
        throw RequestError::unsupported_parameter(
            "messages", "Inkling-2-Mini's chat template has no vision ids");
    }
    Json context                     = template_parameters(options, special_tokens_);
    context["add_generation_prompt"] = false;
    context["messages"]              = Json::array();
    std::size_t images               = 0;
    for (const ChatMessage& message : messages) {
        const bool instruction =
            message.role == ChatRole::System || message.role == ChatRole::Developer;
        if (instruction && (!message.reasoning_content.empty() || !message.tool_calls.empty() ||
                            !message.tool_call_id.empty())) {
            throw std::invalid_argument("system and developer messages may contain only text");
        }
        Json value{{"role", role_name(message.role)}};
        const bool has_media = std::any_of(message.parts.begin(), message.parts.end(),
                                           [](const MessagePart& part) {
                                               return part.kind == MessagePartKind::Media;
                                           });
        if (has_media) {
            // A list of parts: the template writes one block per part.
            if (instruction) {
                throw std::invalid_argument("system and developer messages may contain only text");
            }
            Json content = Json::array();
            for (const MessagePart& part : message.parts) {
                if (part.kind == MessagePartKind::Text) {
                    content.push_back({{"type", "text"}, {"text", part.text}});
                } else if (part.media.kind == MediaKind::Image) {
                    content.push_back({{"type", "image"}});
                    ++images;
                } else {
                    throw RequestError::unsupported_parameter(
                        "messages", "Inkling-2-Mini reads images, not video");
                }
            }
            value["content"] = std::move(content);
        } else {
            std::string content;
            for (const MessagePart& part : message.parts) { content += part.text; }
            value["content"] = std::move(content);
        }
        if (!message.reasoning_content.empty()) {
            value["reasoning_content"] = message.reasoning_content;
        }
        if (!message.tool_calls.empty()) {
            value["tool_calls"] = Json::array();
            for (const ToolCall& call : message.tool_calls) {
                value["tool_calls"].push_back(
                    {{"id", call.id},
                     {"type", "function"},
                     {"function",
                      {{"name", call.name},
                       {"arguments", call.arguments_json.empty() ? Json::object()
                                                                 : Json::parse(call.arguments_json)}}}});
            }
        }
        if (!message.tool_call_id.empty()) value["tool_call_id"] = message.tool_call_id;
        context["messages"].push_back(std::move(value));
    }
    if (!options.tool_jsons.empty() && !options.tool_choice_none) {
        context["tools"] = Json::array();
        for (const std::string& tool : options.tool_jsons) {
            context["tools"].push_back(Json::parse(tool));
        }
    }
    std::vector<std::string> control_variables;
    for (const auto& item : special_tokens_.items()) control_variables.push_back(item.key());
    const text::TemplateRenderOptions execution{
        .checkpoint        = [&] { qfi::check_preparation_control(control, "chat template"); },
        .regions           = {},
        .control_variables = control_variables};
    auto output = compiled_.render(context, execution);
    RenderedChat result;
    result.text          = std::move(output.text);
    result.literal_spans = std::move(output.literal_spans);
    result.images        = images;
    return result;
}

} // namespace ninfer::models::inkling2::frontend
