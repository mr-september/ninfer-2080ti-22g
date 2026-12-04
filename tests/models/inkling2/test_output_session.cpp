// Inkling-2-Mini Frontend surface and OutputSession over scripted token streams. The tokenizer is
// a synthetic byte-level one (one token per byte, no merges) with the model's marker tokens, so
// the test needs no pack.
#include "models/common/qwen/frontend/resources.h"
#include "models/common/qwen/frontend/thinking_guidance.h"
#include "models/inkling2/frontend/frontend.h"
#include "models/inkling2/frontend/resources.h"
#include "models/inkling2/frontend/tokenizer_spec.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace {

namespace ink = ninfer::models::inkling2;
using ninfer::FinishReason;
using ninfer::TokenId;
using Json = nlohmann::ordered_json;
using Toks = std::vector<TokenId>;

std::string utf8(int cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

// GPT-2's byte-to-unicode alphabet, the symbols byte-level BPE vocabularies are spelled in.
std::array<std::string, 256> byte_symbols() {
    std::vector<int> bytes;
    for (int b = '!'; b <= '~'; ++b) bytes.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) bytes.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) bytes.push_back(b);
    std::vector<int> symbols = bytes;
    int extra                = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bytes.begin(), bytes.end(), b) != bytes.end()) continue;
        bytes.push_back(b);
        symbols.push_back(256 + extra++);
    }
    std::array<std::string, 256> out;
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        out[static_cast<std::size_t>(bytes[i])] = utf8(symbols[i]);
    }
    return out;
}

constexpr std::array<std::string_view, 9> kSpecials = {
    "<|message_model|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|content_tool_error|>",
    "<|content_invoke_tool_text|>",
    "<|content_invoke_tool_json|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
    "<|content_xml|>"};

constexpr std::string_view kWeather =
    R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}})";

struct Env {
    std::string tokenizer_json, tokenizer_config, generation_config, chat_template;
    ninfer::models::qwen::FrontendResources resources;
    std::optional<ink::Frontend> frontend;

    Env() {
        Json vocab         = Json::object();
        const auto symbols = byte_symbols();
        for (int b = 0; b < 256; ++b) vocab[symbols[static_cast<std::size_t>(b)]] = b;
        Json added = Json::array();
        for (std::size_t i = 0; i < kSpecials.size(); ++i) {
            added.push_back({{"id", 256 + i},
                             {"content", kSpecials[i]},
                             {"single_word", false},
                             {"lstrip", false},
                             {"rstrip", false},
                             {"normalized", false},
                             {"special", true}});
        }
        const Json pattern{{"Regex", std::string(ink::frontend::tokenizer_spec().split_pattern)}};
        const Json split{{"type", "Split"}, {"pattern", pattern}, {"behavior", "Isolated"},
                         {"invert", false}};
        const Json byte_level{{"type", "ByteLevel"},
                              {"add_prefix_space", false},
                              {"trim_offsets", true},
                              {"use_regex", false}};
        const Json tokenizer{
            {"version", "1.0"},
            {"normalizer", nullptr},
            {"pre_tokenizer",
             {{"type", "Sequence"}, {"pretokenizers", Json::array({split, byte_level})}}},
            {"model",
             {{"type", "BPE"}, {"ignore_merges", true}, {"vocab", vocab},
              {"merges", Json::array()}}},
            {"added_tokens", added}};
        tokenizer_json    = tokenizer.dump();
        tokenizer_config  = R"({"added_tokens_decoder":{}})";
        generation_config = R"({"eos_token_id":263,"temperature":0.5,"top_p":0.9})";
        chat_template     = "{{ messages | length }}";
        resources.tokenizer_json         = tokenizer_json;
        resources.tokenizer_config_json  = tokenizer_config;
        resources.chat_template_jinja    = chat_template;
        resources.generation_config_json = generation_config;
        ink::parse_resources(resources, 1000);
        frontend.emplace(ink::make_frontend(resources, {.max_context = 64},
                                            ink::sampling_defaults(generation_config)));
    }

    // "<|name|>" spans are marker tokens, every other byte is its own token (the vocabulary's
    // first 256 ids are the bytes), so a stream may split or cut a code point anywhere.
    [[nodiscard]] Toks script(std::string_view value) const {
        Toks out;
        std::size_t i = 0;
        while (i < value.size()) {
            if (value.substr(i, 2) == "<|") {
                const auto end = value.find("|>", i) + 2;
                const auto ids = frontend->tokenize_text(value.substr(i, end - i));
                out.insert(out.end(), ids.begin(), ids.end());
                i = end;
            } else {
                out.push_back(static_cast<unsigned char>(value[i++]));
            }
        }
        return out;
    }

    [[nodiscard]] ink::OutputSession session(const ninfer::StopPolicy& stop = {},
                                             ninfer::OutputOptions output  = {},
                                             std::vector<std::string> tools = {}) const {
        ninfer::PromptInput input;
        input.messages.push_back({.role = ninfer::ChatRole::User, .parts = {{.text = "x"}}});
        input.options.tool_jsons = std::move(tools);
        const auto prompt        = frontend->prepare(std::move(input));
        return frontend->make_output_session(prompt, stop, output);
    }
};

struct Run {
    std::string events;
    std::uint32_t accepted = 0;
    FinishReason finish    = FinishReason::None;
    std::vector<ninfer::GeneratedToolCall> calls;
    std::optional<ninfer::models::qwen::frontend::ToolOutputError> error;
    ninfer::ToolCallParseDiagnostics diagnostics;
    std::uint32_t reasoning_tokens = 0;
    std::optional<std::string> stop_string;
};

// Event stream as text with round-independent chunking: adjacent deltas of one channel merge and
// argument chunks accumulate up to the next parameter_complete boundary, marked with '!'.
std::string render(const ink::PublishedOutput& events) {
    std::string out;
    std::string arguments;
    const auto flush_arguments = [&] {
        if (arguments.empty()) return;
        out += "A:" + arguments + "|";
        arguments.clear();
    };
    std::optional<ninfer::OutputChannel> open;
    std::string text;
    const auto flush_text = [&] {
        if (!open) return;
        out += (*open == ninfer::OutputChannel::Reasoning ? "R:" : "C:") + text + "|";
        open.reset();
        text.clear();
    };
    for (const auto& event : events) {
        if (const auto* delta = std::get_if<ninfer::OutputDelta>(&event)) {
            flush_arguments();
            if (open && *open != delta->channel) flush_text();
            open = delta->channel;
            text += delta->text;
            continue;
        }
        flush_text();
        if (const auto* start = std::get_if<ninfer::ToolCallStart>(&event)) {
            flush_arguments();
            out += "S" + std::to_string(start->index) + ":" + start->name + "|";
        } else if (const auto* args = std::get_if<ninfer::ToolArgumentsDelta>(&event)) {
            arguments += args->text;
            if (args->parameter_complete) {
                arguments += "!";
                flush_arguments();
            }
        } else if (const auto* end = std::get_if<ninfer::ToolCallEnd>(&event)) {
            flush_arguments();
            out += "E" + std::to_string(end->index) +
                   (end->status == ninfer::ToolCallStatus::Complete ? ":complete|" : ":incomplete|");
        }
    }
    flush_text();
    flush_arguments();
    return out;
}

// Feeds the stream `round` tokens at a time until the session finishes or the stream ends.
Run run(ink::OutputSession& session, const Toks& tokens, std::size_t round,
        std::uint32_t budget = 1u << 20) {
    Run result;
    ink::PublishedOutput all;
    std::size_t offset = 0;
    while (offset < tokens.size()) {
        const auto left     = budget - result.accepted;
        const auto count    = std::min<std::size_t>({round, tokens.size() - offset, left});
        const auto decision = session.preview_model(
            std::span<const TokenId>(tokens).subspan(offset, count), left, FinishReason::OutputLimit);
        auto published = session.commit_preview();
        all.insert(all.end(), published.begin(), published.end());
        result.accepted += decision.accepted_tokens;
        offset += count;
        if (decision.finished()) {
            result.finish = decision.finish_reason;
            break;
        }
    }
    result.events           = render(all);
    result.calls            = session.take_tool_calls();
    result.error            = session.output_error();
    result.diagnostics      = session.tool_call_parse_diagnostics();
    result.reasoning_tokens = session.reasoning_tokens();
    result.stop_string      = session.matched_stop_string();
    return result;
}

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << "\n";
        ++failures;
    }
}

void expect_eq(const std::string& actual, const std::string& expected, const std::string& what) {
    if (actual != expected) {
        std::cerr << "FAIL " << what << "\n  actual:   " << actual << "\n  expected: " << expected
                  << "\n";
        ++failures;
    }
}

template <class Error, class Fn>
bool throws(Fn&& fn) {
    try {
        fn();
    } catch (const Error&) { return true; }
    return false;
}

template <class Fn>
bool throws_invalid(Fn&& fn) {
    return throws<std::invalid_argument>(fn);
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

template <class Fn>
bool throws_logic(Fn&& fn) {
    return throws<std::logic_error>(fn);
}

template <class Fn>
bool throws_context_exceeded(Fn&& fn) {
    try {
        fn();
    } catch (const ninfer::RequestError& error) {
        return error.kind() == ninfer::RequestErrorKind::ContextLengthExceeded;
    }
    return false;
}

// Every stream runs with several round sizes: published text, decisions and counters may not
// depend on how many tokens a preview covers.
Run run_all(const Env& env, std::string_view stream, std::string_view expected_events,
            FinishReason expected_finish, const std::string& name,
            const ninfer::StopPolicy& stop = {}, ninfer::OutputOptions output = {},
            std::vector<std::string> tools = {}) {
    const Toks tokens = env.script(stream);
    Run first;
    bool have_first = false;
    for (const std::size_t round : {std::size_t{1}, std::size_t{3}, tokens.size()}) {
        auto session            = env.session(stop, output, tools);
        Run result              = run(session, tokens, round);
        const std::string label = name + " (round " + std::to_string(round) + ")";
        expect_eq(result.events, std::string(expected_events), label + " events");
        expect(result.finish == expected_finish, label + " finish reason");
        if (!have_first) {
            first      = result;
            have_first = true;
        } else {
            expect(result.accepted == first.accepted &&
                       result.reasoning_tokens == first.reasoning_tokens &&
                       result.calls == first.calls,
                   label + " counters differ between round sizes");
        }
    }
    return first;
}

} // namespace

int run_tests() {
    const Env env;
    const auto& frontend = *env.frontend;

    // Sampling defaults and the stop token come from generation_config.json.
    {
        const auto& preset = frontend.sampling_defaults().thinking;
        expect(preset.temperature == 0.5F && preset.top_p == 0.9F && preset.top_k == 0 &&
                   frontend.sampling_defaults().non_thinking.temperature == 0.5F,
               "sampling defaults from generation_config.json");
        expect(frontend.default_stop_policy().token_ids == Toks{263}, "default stop policy");
        expect(ink::sampling_defaults(R"({"do_sample":false,"temperature":0.7})")
                       .thinking.temperature == 0.0F,
               "do_sample=false is temperature 0");
        expect(throws_invalid([] { (void)ink::sampling_defaults(R"({"top_k":50})"); }),
               "top_k above the sampler domain");
    }

    // Thinking then text; the stop token closes the turn and is not published.
    {
        const std::string turn = "<|message_model|><|content_thinking|>ponder<|end_message|>"
                                 "<|message_model|><|content_text|>answer<|end_message|>"
                                 "<|content_model_end_sampling|>";
        const auto r = run_all(env, turn, "R:ponder|C:answer|", FinishReason::StopToken,
                               "thinking then text");
        expect(r.accepted == env.script(turn).size(), "the stop token is the last accepted token");
        // The body's six bytes and the closing marker, not the opener.
        expect(r.reasoning_tokens == 7, "reasoning token count");
    }
    run_all(env, "<|message_model|><|content_text|>just text<|end_message|><|content_model_end_sampling|>",
            "C:just text|", FinishReason::StopToken, "text only");
    run_all(env,
            "<|message_model|><|content_thinking|>a<|end_message|><|message_model|><|content_text|>b"
            "<|end_message|><|message_model|><|content_text|>c<|end_message|><|message_model|>"
            "<|content_thinking|>d<|end_message|><|content_model_end_sampling|>",
            "R:a|C:bc|R:d|", FinishReason::StopToken, "messages alternate channels");
    // The stop token before any message and in every state.
    run_all(env, "<|content_model_end_sampling|>", "", FinishReason::StopToken,
            "stop before any message");
    run_all(env, "<|message_model|><|content_model_end_sampling|>", "", FinishReason::StopToken,
            "stop in a header");
    run_all(env, "<|message_model|><|content_thinking|>mid<|content_model_end_sampling|>", "R:mid|",
            FinishReason::StopToken, "stop in thinking");
    run_all(env, "<|message_model|><|content_text|>mid<|content_model_end_sampling|>", "C:mid|",
            FinishReason::StopToken, "stop in text");
    run_all(env,
            "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\","
            "\"args\":{\"a\":1<|content_model_end_sampling|>",
            "S0:get_weather|A:{\"a\":1|E0:incomplete|", FinishReason::StopToken, "stop in a call",
            {}, {}, {std::string(kWeather)});
    run_all(env, "<|message_model|><|content_text|>x<|end_message|><|content_model_end_sampling|>",
            "C:x|", FinishReason::StopToken, "stop between messages");

    // A code point split across byte tokens, and a dangling one at a boundary.
    run_all(env,
            "<|message_model|><|content_text|>caf\xc3\xa9 \xe2\x82\xac\xf0\x9f\x98\x80<|end_message|>"
            "<|content_model_end_sampling|>",
            "C:caf\xc3\xa9 \xe2\x82\xac\xf0\x9f\x98\x80|", FinishReason::StopToken,
            "split multibyte");
    run_all(env, "<|message_model|><|content_thinking|>x\xe2\x82<|content_model_end_sampling|>",
            "R:x\xef\xbf\xbd|", FinishReason::StopToken, "dangling multibyte at stop");
    run_all(env, "<|message_model|><|content_text|>a\xe2\x82<|end_message|>b",
            "C:a\xef\xbf\xbd" "b|", FinishReason::None, "dangling multibyte at a message end");

    // Token-budget truncation in the middle of thinking, inside a code point, and inside a call.
    {
        const Toks tokens = env.script("<|message_model|><|content_thinking|>long thought here");
        for (const std::size_t round : {std::size_t{1}, std::size_t{4}, tokens.size()}) {
            auto session = env.session();
            const auto r = run(session, tokens, round, static_cast<std::uint32_t>(tokens.size()));
            expect_eq(r.events, "R:long thought here|", "truncation mid-thinking events");
            expect(r.finish == FinishReason::OutputLimit && r.accepted == tokens.size(),
                   "truncation mid-thinking finish");
            expect(r.reasoning_tokens == 17, "truncation reasoning tokens");
        }
        auto cut      = env.session();
        const auto r2 =
            run(cut, env.script("<|message_model|><|content_thinking|>p\xe2\x82 more"), 2, 5);
        expect_eq(r2.events, "R:p\xef\xbf\xbd|", "truncation inside a code point publishes U+FFFD");
        expect(r2.finish == FinishReason::OutputLimit, "truncation inside a code point finish");
    }
    {
        const Toks tokens = env.script("<|message_model|>get_weather<|content_invoke_tool_json|>"
                                       "{\"name\":\"get_weather\",\"args\":{\"city\":\"Par");
        auto session      = env.session({}, {}, {std::string(kWeather)});
        const auto r      = run(session, tokens, 5, static_cast<std::uint32_t>(tokens.size()));
        expect_eq(r.events, "S0:get_weather|A:{\"city\":\"Par|E0:incomplete|", "truncation mid-call");
        expect(r.finish == FinishReason::OutputLimit && !r.error,
               "truncation mid-call is not an error");
        expect(r.calls.size() == 1 && r.calls[0].status == ninfer::ToolCallStatus::Incomplete &&
                   r.calls[0].arguments_json == "{\"city\":\"Par",
               "a truncated call keeps the argument prefix");
        expect(r.diagnostics.structured_call_count == 0, "an incomplete call is not counted");
    }

    // Tool calls.
    {
        const std::string body =
            "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\",\"days\":2}}";
        const auto r = run_all(env,
                               "<|message_model|>get_weather<|content_invoke_tool_json|>" + body +
                                   "<|end_message|><|content_model_end_sampling|>",
                               "S0:get_weather|A:{\"city\":\"Paris\"!|A:,\"days\":2!|A:}|E0:complete|",
                               FinishReason::StopToken, "tool call", {}, {},
                               {std::string(kWeather)});
        expect(r.calls.size() == 1 && r.calls[0].name == "get_weather" &&
                   r.calls[0].arguments_json == "{\"city\":\"Paris\",\"days\":2}" &&
                   r.calls[0].status == ninfer::ToolCallStatus::Complete,
               "tool call result");
        expect(r.diagnostics.marker_seen && r.diagnostics.structured_call_count == 1 &&
                   r.diagnostics.fallback_reason == ninfer::ToolCallParseFallbackReason::None,
               "tool call diagnostics");
        expect(!r.error, "tool call has no error");
    }
    {
        const std::string args =
            "{\"q\":\"a}b\\\"c\",\"o\":{\"x\":[1,{\"y\":2}]},\"n\":-1.5e3,\"t\":true}";
        const auto r = run_all(
            env,
            "<|message_model|><|content_text|>checking<|end_message|><|message_model|>get_weather"
            "<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":" +
                args +
                "}<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>"
                "{ \"name\" : \"get_weather\" , \"args\" : { } }<|end_message|>"
                "<|content_model_end_sampling|>",
            "C:checking|S0:get_weather|A:{\"q\":\"a}b\\\"c\"!|A:,\"o\":{\"x\":[1,{\"y\":2}]}!|"
            "A:,\"n\":-1.5e3!|A:,\"t\":true!|A:}|E0:complete|S1:get_weather|A:{ }|E1:complete|",
            FinishReason::StopToken, "nested arguments and two calls", {}, {},
            {std::string(kWeather)});
        expect(r.calls.size() == 2 && r.calls[0].arguments_json == args &&
                   r.calls[1].arguments_json == "{ }",
               "nested call arguments verbatim");
        expect(r.diagnostics.structured_call_count == 2, "two structured calls");
    }
    // A bare (unwrapped) declaration declares its name too.
    run_all(env,
            "<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{}}<|end_message|>",
            "S0:f|A:{}|E0:complete|", FinishReason::None, "bare declaration", {}, {},
            {R"({"name":"f","parameters":{}})"});
    // An undeclared function, no declarations, no name, an over-long name: content text.
    {
        const std::string call = "<|message_model|>nope<|content_invoke_tool_json|>"
                                 "{\"name\":\"nope\",\"args\":{}}<|end_message|>";
        auto r = run_all(env, call, "C:{\"name\":\"nope\",\"args\":{}}|", FinishReason::None,
                         "undeclared function", {}, {}, {std::string(kWeather)});
        expect(r.diagnostics.fallback_reason == ninfer::ToolCallParseFallbackReason::UndeclaredTool &&
                   r.diagnostics.marker_seen && r.calls.empty() && !r.error,
               "undeclared function diagnostics");
        r = run_all(env, call, "C:{\"name\":\"nope\",\"args\":{}}|", FinishReason::None,
                    "no declarations");
        expect(r.diagnostics.fallback_reason == ninfer::ToolCallParseFallbackReason::UndeclaredTool,
               "no declarations diagnostics");
        r = run_all(env, "<|message_model|><|content_invoke_tool_json|>{}<|end_message|>", "C:{}|",
                    FinishReason::None, "call without a name", {}, {}, {std::string(kWeather)});
        expect(r.diagnostics.fallback_reason == ninfer::ToolCallParseFallbackReason::InvalidToolName,
               "nameless call diagnostics");
        r = run_all(env,
                    "<|message_model|>get_weather<|content_invoke_tool_json|>{}<|end_message|>",
                    "C:{}|", FinishReason::None, "over-long name", {},
                    {.tool_name_max_length = 4}, {std::string(kWeather)});
        expect(r.diagnostics.fallback_reason == ninfer::ToolCallParseFallbackReason::InvalidToolName,
               "over-long name diagnostics");
    }
    // Malformed calls of a declared function are a request error.
    {
        const auto fails = [&](std::string_view stream, std::string_view events, const char* name) {
            auto session = env.session({}, {}, {std::string(kWeather)});
            const auto r = run(session, env.script(stream), 4);
            expect_eq(r.events, std::string(events), std::string(name) + " events");
            expect(r.error &&
                       r.error->kind ==
                           ninfer::models::qwen::frontend::ToolOutputErrorKind::InvalidModelOutput,
                   std::string(name) + " sets an output error");
        };
        const std::string head = "<|message_model|>get_weather<|content_invoke_tool_json|>";
        fails(head + "{\"name\":\"get_weather\",\"args\":{\"a\":1<|end_message|>",
              "S0:get_weather|A:{\"a\":1|E0:incomplete|", "message ends inside arguments");
        fails(head + "{\"name\":\"other\",\"args\":{}}<|end_message|>", "", "name differs from header");
        fails(head + "{\"args\":{},\"name\":\"get_weather\"}<|end_message|>", "",
              "members out of order");
        fails(head + "{\"name\":\"get_weather\",\"args\":[1]}<|end_message|>",
              "S0:get_weather|E0:incomplete|", "arguments not an object");
        fails(head + "{\"name\":\"get_weather\",\"args\":{}}x<|end_message|>",
              "S0:get_weather|A:{}|E0:incomplete|", "text after the body");
        fails(head + "{\"name\":\"get_weather\",\"args\":{\"a\":tru}}<|end_message|>",
              "S0:get_weather|A:{\"a\":tru!|A:}|E0:incomplete|", "arguments not JSON");
        fails(head + "<|end_message|>", "", "message ends before the body");
    }

    // Text outside messages, other content markers and special tokens.
    run_all(env,
            "stray<|message_model|><|content_text|>a<|end_message|>tail<|content_model_end_sampling|>",
            "C:strayatail|", FinishReason::StopToken, "text outside messages is content");
    run_all(env,
            "<|message_model|><|content_tool_error|>oops<|end_message|><|message_model|>"
            "<|content_invoke_tool_text|>t<|end_message|>",
            "C:oopst|", FinishReason::None, "other content markers are content");
    run_all(env, "<|message_model|><|content_text|>a<|content_xml|>b<|end_message|>", "C:ab|",
            FinishReason::None, "a non-structural special token is dropped");
    run_all(env, "<|message_model|><|content_text|>a<|content_xml|>b<|end_message|>",
            "C:a<|content_xml|>b|", FinishReason::None, "preserve_special_tokens keeps it", {},
            {.preserve_special_tokens = true});
    run_all(env, "<|content_text|>headerless<|end_message|>", "C:headerless|", FinishReason::None,
            "a body without a header");
    run_all(env, "<|message_model|><|content_thinking|>t<|message_model|><|content_text|>u",
            "R:t|C:u|", FinishReason::None, "a header closes the open message");
    run_all(env, "<|message_model|><|content_thinking|>t<|content_text|>u", "R:t|C:u|",
            FinishReason::None, "a content marker closes the open message");

    // Stop strings: per channel, across tokens; the completing token is the last accepted.
    {
        ninfer::StopPolicy stop;
        stop.strings.push_back({.text = "END"});
        const auto r = run_all(env, "<|message_model|><|content_text|>abcEND def<|end_message|>",
                               "C:abc|", FinishReason::StopString, "stop string", stop);
        expect(r.accepted == env.script("<|message_model|><|content_text|>abcEND").size() &&
                   r.stop_string == "END",
               "stop string accepts the completing token");
        stop.strings[0].include_in_output = true;
        run_all(env, "<|message_model|><|content_text|>abcEND def", "C:abcEND|",
                FinishReason::StopString, "stop string included", stop);
        stop.strings[0].channel           = ninfer::OutputChannel::Reasoning;
        stop.strings[0].include_in_output = false;
        run_all(env, "<|message_model|><|content_text|>abcEND def<|end_message|>",
                "C:abcEND def|", FinishReason::None, "reasoning stop string ignores content",
                stop);
        run_all(env, "<|message_model|><|content_thinking|>xEN<|end_message|>", "R:xEN|",
                FinishReason::None, "partial stop string is released at the message end", stop);
        run_all(env, "<|message_model|><|content_thinking|>xENDy", "R:x|",
                FinishReason::StopString, "reasoning stop string", stop);
    }
    // A caller stop token, published stop tokens and raw output.
    {
        ninfer::StopPolicy stop;
        stop.token_ids = {env.script("!")[0]};
        run_all(env, "<|message_model|><|content_text|>ab!cd", "C:ab|", FinishReason::StopToken,
                "caller stop token", stop);
        stop.publish_stop_token = true;
        run_all(env, "<|message_model|><|content_text|>ab!cd", "C:ab!|", FinishReason::StopToken,
                "published caller stop token", stop);
        run_all(env,
                "<|message_model|><|content_thinking|>a<|end_message|><|content_model_end_sampling|>",
                "C:<|message_model|><|content_thinking|>a<|end_message|>"
                "<|content_model_end_sampling|>|",
                FinishReason::StopToken, "raw output", {}, {.raw = true});
    }

    // Preview protocol.
    {
        auto session      = env.session();
        const Toks tokens = env.script("<|message_model|><|content_text|>ab");
        (void)session.preview_model(tokens, 100, FinishReason::OutputLimit);
        expect(throws_logic([&] {
                   (void)session.preview_model(tokens, 100, FinishReason::OutputLimit);
               }),
               "second preview without commit");
        session.discard_preview();
        (void)session.preview_model(tokens, 100, FinishReason::OutputLimit);
        expect_eq(render(session.commit_preview()), "C:ab|", "discard then preview again");
        const auto terminal = session.preview_terminal(FinishReason::Cancelled);
        expect(terminal.finished() && terminal.accepted_tokens == 0, "terminal preview");
        (void)session.commit_preview();
        expect(throws_logic([&] {
                   (void)session.preview_model(tokens, 100, FinishReason::OutputLimit);
               }),
               "preview after terminal");
        expect(throws_invalid([&] {
                   auto fresh = env.session();
                   (void)fresh.preview_model({}, 100, FinishReason::OutputLimit);
               }),
               "empty round");
        ninfer::StopPolicy zz;
        zz.strings.push_back({.text = "ZZ"});
        auto held = env.session(zz);
        (void)held.preview_model(env.script("<|message_model|><|content_text|>aZ"), 100,
                                 FinishReason::OutputLimit);
        expect_eq(render(held.commit_preview()), "C:a|", "a possible stop-string prefix is held back");
        (void)held.preview_terminal(FinishReason::ContextCapacity);
        expect_eq(render(held.commit_preview()), "C:Z|", "held text is released at termination");
    }
    // No thinking control and no constraint machinery.
    {
        auto session = env.session();
        expect(!session.constrained() && session.pending_control_tokens().empty() &&
                   session.model_token_budget_remaining(7) == 7 &&
                   !session.constraint_observation() &&
                   session.thinking_stats().configured_budget == std::nullopt,
               "session surface without constraints or thinking control");
        session.validate_generation_capacity(5);
    }

    // Thinking budgets: tokens inside thinking messages are counted; when the budget is spent the
    // session asks for the guidance and `<|end_message|>`, then masks `<|content_thinking|>`.
    {
        const std::string guidance(ninfer::models::qwen::frontend::kEarlyCloseGuidance);
        const std::string closing = "<|end_message|>";
        const auto make = [&](std::uint32_t budget, ninfer::StopPolicy stop = {},
                              ninfer::OutputOptions output = {}) {
            ninfer::PromptInput input;
            input.messages.push_back({.role = ninfer::ChatRole::User, .parts = {{.text = "x"}}});
            const auto prompt = frontend.prepare(input);
            return frontend.make_output_session(prompt, stop, output, {.budget = budget});
        };
        struct Budgeted {
            std::string events;
            FinishReason finish = FinishReason::None;
            std::uint32_t accepted = 0;
            int controls           = 0;
        };
        // One token per round, as the Program decodes; the Engine's control step in between.
        const auto drive = [&](ink::OutputSession& session, std::string_view stream,
                               std::uint32_t limit = 1U << 20) {
            Budgeted result;
            ink::PublishedOutput all;
            for (const TokenId token : env.script(stream)) {
                const auto left = limit - result.accepted;
                const auto decision =
                    session.preview_model(std::span<const TokenId>(&token, 1), left,
                                          FinishReason::OutputLimit);
                auto published = session.commit_preview();
                all.insert(all.end(), published.begin(), published.end());
                result.accepted += decision.accepted_tokens;
                if (decision.finished()) {
                    result.finish = decision.finish_reason;
                    break;
                }
                if (decision.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl) {
                    const Toks control(session.pending_control_tokens().begin(),
                                       session.pending_control_tokens().end());
                    expect(session.model_token_budget_remaining(left) == 0,
                           "no model tokens are licensed while control is pending");
                    expect(throws_logic([&] {
                               (void)session.preview_model(std::span<const TokenId>(&token, 1), left,
                                                           FinishReason::OutputLimit);
                           }),
                           "model output cannot advance while control is pending");
                    (void)session.preview_control(control, limit - result.accepted);
                    auto forced = session.commit_preview();
                    all.insert(all.end(), forced.begin(), forced.end());
                    result.accepted += static_cast<std::uint32_t>(control.size());
                    ++result.controls;
                    expect(session.pending_control_tokens().empty(), "control span is consumed");
                }
            }
            result.events = render(all);
            return result;
        };
        const Toks control_tokens = env.script(guidance + closing);

        // Spent in the middle of a message: the budget-th token, then the guidance.
        {
            auto session = make(3);
            expect(session.model_token_budget_remaining(100) == 100, "budget not yet entered");
            // The guidance closes the message after the third body token; the model then goes on
            // with a text message.
            const auto r = drive(session,
                                 "<|message_model|><|content_thinking|>abc<|message_model|>"
                                 "<|content_text|>answer<|end_message|>"
                                 "<|content_model_end_sampling|>");
            expect(r.controls == 1 && r.finish == FinishReason::StopToken, "control applied once");
            expect_eq(r.events, "R:abc" + guidance + "|C:answer|", "events around the control");
            expect(session.constrained(), "the thinking marker is masked after control");
            const auto stats = session.thinking_stats();
            expect(stats.configured_budget == 3U && stats.model_thinking_tokens == 3 &&
                       stats.injected_tokens == control_tokens.size() && stats.applied,
                   "thinking stats");
            expect(session.reasoning_tokens() == 3 + control_tokens.size(),
                   "the closing end_message and guidance count in reasoning_tokens");
        }
        // The mask removes exactly the thinking marker.
        {
            auto session = make(1);
            (void)drive(session, "<|message_model|><|content_thinking|>a");
            expect(session.constrained(), "budget one masks after one thinking token");
            std::vector<std::uint32_t> words(10, 0);
            expect(session.grammar_masks({}, words) == 0, "no dead-end positions");
            const auto marker = static_cast<std::size_t>(env.script("<|content_thinking|>")[0]);
            bool exact = true;
            for (std::size_t v = 0; v < words.size() * 32; ++v) {
                const bool allowed = (words[v / 32] >> (v % 32)) & 1U;
                exact &= allowed == (v != marker);
            }
            expect(exact, "the mask allows every token but the thinking marker");
            auto fresh = make(1);
            expect(throws_logic([&] { (void)fresh.grammar_masks({}, words); }),
                   "no mask before the budget is applied");
        }
        // The model closes its own message with the budget-th token: nothing to force.
        {
            auto session = make(4);
            const auto r = drive(session,
                                 "<|message_model|><|content_thinking|>abc<|end_message|>"
                                 "<|message_model|><|content_text|>x<|content_model_end_sampling|>");
            expect(r.controls == 0 && !session.constrained() &&
                       !session.thinking_stats().applied,
                   "a budget met by the closing marker forces nothing");
            expect_eq(r.events, "R:abc|C:x|", "own close under budget events");
            expect(session.thinking_stats().model_thinking_tokens == 4, "closing marker counts");
        }
        // Thinking after text counts against the same budget: a spent budget closes a new
        // thinking message as soon as it opens.
        {
            auto session = make(3);
            const auto r = drive(session,
                                 "<|message_model|><|content_thinking|>ab<|end_message|>"
                                 "<|message_model|><|content_thinking|>");
            expect(r.controls == 1, "a spent budget closes the next thinking message at once");
            expect_eq(r.events, "R:ab" + guidance + "|",
                      "the second thinking message carries only the guidance");
        }
        // A multibyte sequence open at the budget: tokens are counted, not bytes, so the budget
        // lands between its bytes and the dangling prefix is published as U+FFFD.
        {
            auto session = make(3);
            const auto r = drive(session, "<|message_model|><|content_thinking|>p\xe2\x82");
            expect(r.controls == 1, "budget inside a code point");
            expect_eq(r.events, "R:p\xef\xbf\xbd" + guidance + "|",
                      "a dangling code point is published as U+FFFD before the guidance");
        }
        // Stop strings are not matched in the appended text.
        {
            ninfer::StopPolicy stop;
            stop.strings.push_back({.text = "Considering", .channel = ninfer::OutputChannel::Reasoning});
            auto session = make(2, stop);
            const auto r = drive(session, "<|message_model|><|content_thinking|>ab");
            expect(r.controls == 1 && r.finish == FinishReason::None &&
                       r.events == "R:ab" + guidance + "|",
                   "a stop string in the appended guidance does not stop the request");
        }
        // The total output limit wins over a pending budget.
        {
            auto session = make(2);
            const auto r = drive(session, "<|message_model|><|content_thinking|>ab", 4);
            expect(r.finish == FinishReason::OutputLimit && r.controls == 0 &&
                       !session.constrained(),
                   "output limit reached with the budget");
        }
        // Raw output keeps no phases but the budget is still enforced.
        {
            auto session = make(2, {}, {.raw = true});
            const auto r = drive(session, "<|message_model|><|content_thinking|>ab");
            expect(r.controls == 1 && session.constrained(), "raw output enforces the budget");
        }
        // Capacity: the control span and one model token must fit after the budget.
        {
            auto session = make(5);
            const auto control = static_cast<std::uint32_t>(control_tokens.size());
            session.validate_generation_capacity(5);
            expect(throws_invalid([&] { session.validate_generation_capacity(5 + control); }),
                   "no room for the control span and a token");
            session.validate_generation_capacity(5 + control + 1);
        }
        expect(throws_invalid([&] { (void)make(0); }), "a zero budget is refused");
        // A terminal preview drops a pending control.
        {
            auto session = make(1);
            const Toks head = env.script("<|message_model|><|content_thinking|>a");
            const auto decision = session.preview_model(head, 100, FinishReason::OutputLimit);
            expect(decision.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl, "control requested");
            (void)session.commit_preview();
            (void)session.preview_terminal(FinishReason::Cancelled);
            (void)session.commit_preview();
            expect(session.pending_control_tokens().empty(), "terminal clears the pending control");
        }
    }

    // The Frontend refuses what the session cannot honor.
    {
        ninfer::PromptInput input;
        input.messages.push_back({.role = ninfer::ChatRole::User, .parts = {{.text = "x"}}});
        const auto prompt = frontend.prepare(input);
        expect(throws_unsupported(
                   [&] {
                       (void)frontend.make_output_session(
                           prompt, {}, {}, {}, ninfer::OutputConstraint::json_object());
                   },
                   "response_format"),
               "constraint is refused as response_format");
        expect(throws_unsupported(
                   [&] {
                       (void)frontend.make_output_session(
                           prompt, {}, {}, {}, {}, {.mode = ninfer::ToolChoiceMode::Required});
                   },
                   "tool_choice"),
               "required tool choice is refused as tool_choice");
        expect(throws_unsupported(
                   [&] {
                       (void)frontend.make_output_session(
                           prompt, {}, {}, {}, {},
                           {.mode = ninfer::ToolChoiceMode::Auto, .allowed_names = std::vector<std::string>{"f"}});
                   },
                   "tool_choice"),
               "a named tool choice is refused as tool_choice");
        expect(throws_unsupported(
                   [&] {
                       (void)frontend.make_output_session(prompt, {}, {}, {}, {},
                                                          {.parallel = false});
                   },
                   "parallel_tool_calls"),
               "serial tool choice is refused as parallel_tool_calls");
        expect(throws_invalid([&] {
                   (void)frontend.make_output_session(ink::PreparedPrompt{}, {});
               }),
               "empty prompt is refused");
        ninfer::PromptInput tools = input;
        tools.options.tool_jsons  = {R"({"type":"function"})"};
        expect(throws_invalid([&] { (void)frontend.prepare(tools); }),
               "a nameless tool declaration is refused");
    }

    // tool_choice none declares no tools: a call the model writes anyway is content text.
    {
        ninfer::PromptInput input;
        input.messages.push_back({.role = ninfer::ChatRole::User, .parts = {{.text = "x"}}});
        input.options.tool_jsons        = {std::string(kWeather)};
        input.options.tool_choice_none = true;
        const auto prompt = frontend.prepare(input);
        auto session      = frontend.make_output_session(prompt, {}, {}, {}, {},
                                                         {.mode = ninfer::ToolChoiceMode::None});
        const auto r      = run(session,
                                env.script("<|message_model|>get_weather<|content_invoke_tool_json|>"
                                           "{\"name\":\"get_weather\",\"args\":{}}<|end_message|>"),
                                4);
        expect_eq(r.events, "C:{\"name\":\"get_weather\",\"args\":{}}|", "tool call under none");
        expect(r.calls.empty() && !r.error &&
                   r.diagnostics.fallback_reason == ninfer::ToolCallParseFallbackReason::UndeclaredTool,
               "tool call under none is not a call");
        input.options.tool_choice_none = false;
        auto declared                  = frontend.make_output_session(frontend.prepare(input), {});
        const auto d                   = run(declared,
                                             env.script("<|message_model|>get_weather<|content_invoke_tool_json|>"
                                                        "{\"name\":\"get_weather\",\"args\":{}}<|end_message|>"),
                                             4);
        expect(d.calls.size() == 1, "the same stream is a call when the tool is declared");
        ninfer::PromptInput nameless = input;
        nameless.options.tool_jsons  = {R"({"type":"function"})"};
        nameless.options.tool_choice_none = true;
        expect(throws_invalid([&] { (void)frontend.prepare(nameless); }),
               "a nameless declaration is refused under none too");
    }

    // Prompt surface.
    {
        const auto prompt = frontend.prepare_tokens(env.script("hello"));
        expect(prompt.summary().prompt_tokens == 5 && !prompt.summary().starts_in_reasoning &&
                   !prompt.summary().has_media && static_cast<bool>(prompt),
               "prepare_tokens summary");
        expect(!static_cast<bool>(ink::PreparedPrompt{}), "an empty prompt is false");
        expect(ink::PreparedPromptAccess::view(prompt).token_ids == env.script("hello"),
               "prompt tokens");
        expect(throws_invalid([&] { (void)frontend.prepare_tokens({}); }), "empty token list");
        expect(throws<std::out_of_range>([&] { (void)frontend.prepare_tokens({999}); }),
               "token outside the vocabulary");
        expect(frontend.media_cache_summary().entries == 0, "no media cache");
        ninfer::PromptInput input;
        input.messages.push_back({.role = ninfer::ChatRole::User, .parts = {{.text = "x"}}});
        expect(frontend.prepare(input).summary().prompt_tokens == 1 &&
                   frontend.count_tokens(input) == 1,
               "prepare and count_tokens agree");
        expect(throws_context_exceeded([&] { (void)frontend.prepare_tokens(Toks(65, 65)); }),
               "prompt beyond max_context");
    }

    std::cout << "output session tests, " << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}

int main() {
    try {
        return run_tests();
    } catch (const std::exception& error) {
        std::cerr << "uncaught: " << error.what() << '\n';
        return 2;
    }
}
