// Inkling-2-Mini chat-template rendering and prompt tokenization against transformers'
// apply_chat_template goldens (tests/models/inkling2/gen_chat_goldens.py). The pack directory
// comes from NINFER_INKLING2_PACK; without it the test is skipped.
#include "models/common/qwen/frontend/tokenizer.h"
#include "models/inkling2/frontend/chat_template.h"
#include "models/inkling2/frontend/tokenizer_spec.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string_view>
#include <string>
#include <vector>

namespace {

namespace fe  = ninfer::models::qwen::frontend;
namespace ink = ninfer::models::inkling2::frontend;
using Json    = nlohmann::ordered_json;

std::string read_file(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error("cannot read " + path.string()); }
    std::stringstream contents;
    contents << stream.rdbuf();
    return contents.str();
}

ninfer::ReasoningEffort effort_from_name(const std::string& name) {
    using E = ninfer::ReasoningEffort;
    for (const E effort : {E::None, E::Minimal, E::Low, E::Medium, E::High, E::XHigh, E::Max}) {
        if (ninfer::reasoning_effort_name(effort) == name) { return effort; }
    }
    throw std::runtime_error("unknown effort name " + name);
}

ninfer::ChatRole role_from_name(const std::string& name) {
    if (name == "system") return ninfer::ChatRole::System;
    if (name == "developer") return ninfer::ChatRole::Developer;
    if (name == "user") return ninfer::ChatRole::User;
    if (name == "assistant") return ninfer::ChatRole::Assistant;
    if (name == "tool") return ninfer::ChatRole::Tool;
    throw std::runtime_error("unknown role " + name);
}

std::vector<ninfer::ChatMessage> messages_of(const Json& rows) {
    std::vector<ninfer::ChatMessage> messages;
    for (const auto& row : rows) {
        ninfer::ChatMessage message;
        message.role = role_from_name(row.at("role").get<std::string>());
        message.parts.push_back({.kind = ninfer::MessagePartKind::Text,
                                 .text = row.value("content", std::string())});
        message.reasoning_content = row.value("reasoning_content", std::string());
        message.tool_call_id      = row.value("tool_call_id", std::string());
        for (const auto& call : row.value("tool_calls", Json::array())) {
            message.tool_calls.push_back({.id             = call.at("id").get<std::string>(),
                                          .name           = call.at("name").get<std::string>(),
                                          .arguments_json = call.at("arguments_json").get<std::string>()});
        }
        messages.push_back(std::move(message));
    }
    return messages;
}

int failures = 0;

void fail(const std::string& what) {
    std::cerr << "FAIL " << what << "\n";
    ++failures;
}

template <class Fn>
bool throws_invalid(Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

template <class Fn>
bool throws_unsupported(Fn&& fn, std::string_view parameter) {
    try {
        fn();
    } catch (const ninfer::RequestError& error) {
        return error.kind() == ninfer::RequestErrorKind::UnsupportedParameter &&
               error.parameter() == parameter;
    }
    return false;
}

} // namespace

int main() {
    const char* pack = std::getenv("NINFER_INKLING2_PACK");
    if (pack == nullptr || !std::filesystem::exists(std::filesystem::path(pack) / "tokenizer.json")) {
        std::cout << "skipped: NINFER_INKLING2_PACK does not name the Inkling-2-Mini pack\n";
        return 77;
    }
    const std::filesystem::path pack_dir(pack);
    const std::string tokenizer_json  = read_file(pack_dir / "tokenizer.json");
    const std::string tokenizer_cfg   = read_file(pack_dir / "tokenizer_config.json");
    const std::string generation_json = read_file(pack_dir / "generation_config.json");
    const std::string template_source = read_file(pack_dir / "chat_template.jinja");
    const fe::Tokenizer tokenizer({tokenizer_json, tokenizer_cfg, generation_json},
                                  ninfer::models::inkling2::frontend::tokenizer_spec());

    Json special_tokens = Json::object();
    const auto config   = Json::parse(tokenizer_cfg);
    for (const char* key : {"bos_token", "eos_token", "pad_token", "unk_token"}) {
        if (config.contains(key) && config[key].is_string()) special_tokens[key] = config[key];
    }
    const auto chat = ink::CompiledChatTemplate::resolve(template_source, "chat_template.jinja",
                                                         special_tokens);

    const Json goldens = Json::parse(read_file(std::filesystem::path(NINFER_SOURCE_DIR) / "tests" /
                                               "fixtures" / "inkling2" / "chat_goldens.json"));
    const int end_message  = tokenizer.encode("<|end_message|>").at(0);
    const int message_model = tokenizer.encode("<|message_model|>").at(0);
    std::size_t checked    = 0;
    for (const auto& golden : goldens.at("cases")) {
        const std::string name = golden.at("name").get<std::string>();
        ++checked;
        ninfer::PromptOptions options;
        if (golden.contains("reasoning_effort")) {
            options.reasoning_effort = effort_from_name(golden["reasoning_effort"]);
        }
        if (golden.contains("enable_thinking")) {
            options.enable_thinking = golden["enable_thinking"].get<bool>();
        }
        if (golden.contains("reasoning_effort_number")) {
            options.chat_template_kwargs_json =
                Json{{"reasoning_effort", golden["reasoning_effort_number"]}}.dump();
        }
        if (golden.contains("reasoning_effort_string")) {
            options.chat_template_kwargs_json =
                Json{{"reasoning_effort", golden["reasoning_effort_string"]}}.dump();
        }
        options.tool_choice_none = golden.value("tool_choice_none", false);
        for (const auto& tool : golden.value("tools", Json::array())) {
            options.tool_jsons.push_back(tool.dump());
        }
        const auto messages = messages_of(golden.at("messages"));
        if (golden.value("error", false)) {
            if (!throws_invalid([&] { (void)chat.render(messages, options); })) {
                fail(name + ": expected std::invalid_argument");
            }
            continue;
        }
        try {
            const auto rendered = chat.render(messages, options);
            if (rendered.text != golden.at("expected_text").get<std::string>()) {
                fail(name + ": rendered text differs\n--- actual\n" + rendered.text +
                     "\n--- expected\n" + golden.at("expected_text").get<std::string>());
                continue;
            }
            const auto ids =
                tokenizer.encode_with_boundaries(rendered.text, {}, {}, rendered.literal_spans)
                    .input_ids;
            if (golden.contains("expected_ids")) {
                if (ids != golden["expected_ids"].get<std::vector<int>>()) {
                    fail(name + ": prompt token ids differ");
                }
            } else {
                // Request text that spells a special token stays ordinary text: the prompt holds
                // only the template's own two end markers and no model header.
                const auto count = std::count(ids.begin(), ids.end(), end_message);
                if (count != 2 || std::count(ids.begin(), ids.end(), message_model) != 0) {
                    fail(name + ": request text was parsed as special tokens");
                }
            }
        } catch (const std::exception& error) { fail(name + ": threw " + error.what()); }
    }

    // Options the template cannot honor are refused, not ignored.
    const auto user = messages_of(Json::parse(R"([{"role":"user","content":"x"}])"));
    const auto reject = [&](const std::string& what, const ninfer::PromptOptions& options) {
        if (!throws_invalid([&] { (void)chat.render(user, options); })) fail("accepted: " + what);
    };
    ninfer::PromptOptions options;
    options.continuation = ninfer::PromptContinuationMode::ContinueFinalAssistant;
    reject("continuation", options);
    if (!throws_unsupported([&] { (void)chat.render(user, options); }, "messages")) {
        fail("continuation is not reported as an unsupported messages parameter");
    }
    options                   = {};
    options.preserve_thinking = true;
    reject("preserve_thinking", options);
    if (!throws_unsupported([&] { (void)chat.render(user, options); }, "preserve_thinking")) {
        fail("preserve_thinking is not reported as an unsupported parameter");
    }
    options                = {};
    options.add_vision_id = true;
    reject("add_vision_id", options);
    options                  = {};
    options.enable_thinking  = false;
    options.reasoning_effort = ninfer::ReasoningEffort::High;
    reject("enable_thinking=false with a nonzero effort", options);
    options                  = {};
    options.enable_thinking  = true;
    options.reasoning_effort = ninfer::ReasoningEffort::None;
    reject("enable_thinking=true with effort none", options);
    options                           = {};
    options.reasoning_effort          = ninfer::ReasoningEffort::Low;
    options.chat_template_kwargs_json = R"({"reasoning_effort":"high"})";
    reject("conflicting kwargs effort", options);
    options                           = {};
    options.chat_template_kwargs_json = R"({"messages":[]})";
    reject("kwargs overriding messages", options);
    {
        // An image part is the template's own image block, one placeholder token each, ahead of or
        // between the text parts; video and an image in an assistant message are refused.
        auto media = user;
        media[0].parts.insert(media[0].parts.begin(),
                              {.kind = ninfer::MessagePartKind::Media,
                               .media = {.kind = ninfer::MediaKind::Image}});
        const auto rendered = chat.render(media, {});
        const std::string tail =
            "<|message_user|><|content_image|><|unused_200054|><|end_message|>"
            "<|message_user|><|content_text|>x<|end_message|>";
        if (rendered.images != 1 || !rendered.text.ends_with(tail)) {
            fail("an image part did not render as the template's image block: " + rendered.text);
        }
        media[0].parts.push_back(media[0].parts.front());
        if (chat.render(media, {}).images != 2) fail("two image parts did not render as two images");
        auto video = user;
        video[0].parts.push_back({.kind  = ninfer::MessagePartKind::Media,
                                  .media = {.kind = ninfer::MediaKind::Video}});
        if (!throws_unsupported([&] { (void)chat.render(video, {}); }, "messages")) {
            fail("video is not reported as an unsupported messages parameter");
        }
        auto assistant = media;
        assistant[0].role = ninfer::ChatRole::Assistant;
        if (!throws_invalid([&] { (void)chat.render(assistant, {}); })) {
            fail("accepted: an image in an assistant message");
        }
        auto system = media;
        system[0].role = ninfer::ChatRole::System;
        if (!throws_invalid([&] { (void)chat.render(system, {}); })) {
            fail("accepted: an image in a system message");
        }
        if (!throws_invalid([&] { (void)chat.render({}, {}); })) fail("accepted: no messages");
    }
    {
        // A developer message renders as a system message, and an effort read from kwargs equals
        // the typed one.
        auto developer = user;
        developer.insert(developer.begin(), {.role = ninfer::ChatRole::Developer,
                                             .parts = {{.text = "rules"}}});
        auto system = developer;
        system[0].role = ninfer::ChatRole::System;
        ninfer::PromptOptions typed;
        typed.reasoning_effort = ninfer::ReasoningEffort::Low;
        ninfer::PromptOptions kwargs;
        kwargs.chat_template_kwargs_json = R"({"reasoning_effort":"low"})";
        if (chat.render(developer, typed).text != chat.render(system, kwargs).text) {
            fail("developer/system or typed/kwargs effort differ");
        }
    }

    std::cout << checked << " golden conversations, " << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}
