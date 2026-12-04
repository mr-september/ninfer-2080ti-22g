#include "models/inkling2/frontend/output_session.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <iterator>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ninfer::models::inkling2 {
namespace {

namespace qfi = qwen::frontend;
using Json    = nlohmann::json;

constexpr std::string_view kUtf8Replacement = "\xef\xbf\xbd";
// The prefix `{"name":"NAME","args":` of a call body must complete within this many bytes beyond
// the function name.
constexpr std::size_t kPrefixSlack = 4096;

std::size_t channel_index(OutputChannel channel) noexcept {
    return channel == OutputChannel::Reasoning ? 0 : 1;
}

void emit_delta(PublishedOutput& events, OutputChannel channel, std::string text) {
    if (text.empty()) { return; }
    if (!events.empty()) {
        if (auto* last = std::get_if<OutputDelta>(&events.back()); last && last->channel == channel) {
            last->text += text;
            return;
        }
    }
    events.emplace_back(OutputDelta{.channel = channel, .text = std::move(text)});
}

// Valid UTF-8 prefix of `pending`, malformed maximal subparts replaced; an incomplete trailing
// sequence stays pending.
std::string consume_generated_utf8(std::string& pending) {
    std::string decoded;
    decoded.reserve(pending.size());
    std::size_t offset = 0;
    while (offset < pending.size()) {
        const auto lead    = static_cast<unsigned char>(pending[offset]);
        std::size_t length = 0;
        if (lead <= 0x7fU) {
            decoded.push_back(pending[offset]);
            ++offset;
            continue;
        } else if (lead >= 0xc2U && lead <= 0xdfU) {
            length = 2;
        } else if (lead >= 0xe0U && lead <= 0xefU) {
            length = 3;
        } else if (lead >= 0xf0U && lead <= 0xf4U) {
            length = 4;
        } else {
            decoded.append(kUtf8Replacement);
            ++offset;
            continue;
        }
        bool malformed = false;
        for (std::size_t index = 1; index < length; ++index) {
            if (offset + index >= pending.size()) {
                pending.erase(0, offset);
                return decoded;
            }
            const auto byte      = static_cast<unsigned char>(pending[offset + index]);
            unsigned int minimum = 0x80U;
            unsigned int maximum = 0xbfU;
            if (index == 1) {
                if (lead == 0xe0U) {
                    minimum = 0xa0U;
                } else if (lead == 0xedU) {
                    maximum = 0x9fU;
                } else if (lead == 0xf0U) {
                    minimum = 0x90U;
                } else if (lead == 0xf4U) {
                    maximum = 0x8fU;
                }
            }
            if (byte < minimum || byte > maximum) {
                decoded.append(kUtf8Replacement);
                offset += index;
                malformed = true;
                break;
            }
        }
        if (malformed) { continue; }
        decoded.append(pending, offset, length);
        offset += length;
    }
    pending.clear();
    return decoded;
}

std::size_t longest_suffix_prefix(std::string_view text, std::string_view marker) {
    const std::size_t maximum = std::min(text.size(), marker.size());
    for (std::size_t size = maximum; size != 0; --size) {
        if (size == marker.size()) { continue; }
        if (text.substr(text.size() - size) == marker.substr(0, size)) { return size; }
    }
    return 0;
}

enum class Phase : std::uint8_t { Raw, Between, Header, Thinking, Text, Call };

enum class CallStage : std::uint8_t { Prefix, Args, Close, Done, Failed };

// Where the scanner is inside the top-level members of the arguments object.
enum class Member : std::uint8_t {
    ExpectKey,
    InKey,
    ExpectColon,
    ExpectValue,
    InString,
    InContainer,
    InLiteral,
    AfterValue,
};

struct CallState {
    CallStage stage = CallStage::Prefix;
    std::string name;
    std::string buffer;    // bytes of the body before the arguments
    std::string arguments; // the arguments object as written
    std::string delta;     // arguments bytes not yet published
    std::uint32_t index = 0;
    bool started        = false;
    std::uint32_t depth = 0;
    bool in_string      = false;
    bool escaped        = false;
    Member member       = Member::ExpectKey;
    // Start in `delta` of the literal being read: its bytes wait for the byte that ends it, so
    // the chunk that completes a value carries the flag whatever the token boundaries are.
    std::size_t literal_begin = 0;
};

// The thinking budget and what has been spent against it.
struct ThinkingState {
    std::optional<std::uint32_t> budget;
    // Inside a thinking message, whether or not its text is published (raw output keeps no phase).
    bool open                     = false;
    std::uint32_t model_tokens    = 0; // the model's own tokens inside thinking messages
    std::uint32_t injected_tokens = 0;
    bool control_pending          = false;
    bool applied                  = false;
};

struct State {
    Phase phase = Phase::Between;
    std::string utf8_pending;
    std::array<std::string, 2> stop_pending;
    std::string header;
    CallState call;
    std::uint32_t next_call_index = 0;
    std::uint64_t decoded_bytes   = 0;
    std::uint32_t reasoning_tokens = 0;
    ThinkingState thinking;
    bool terminal                  = false;
    std::optional<std::uint32_t> matched_stop_order;
    std::vector<GeneratedToolCall> calls;
    std::optional<qfi::ToolOutputError> error;
    ToolCallParseDiagnostics diagnostics;
};

struct Context {
    const qfi::Tokenizer& tokenizer;
    const frontend::MessageMarkers& markers;
    const StopPolicy& policy;
    const frontend::DeclaredTools& tools;
    std::uint32_t name_limit;
    bool preserve_special;
};

struct StopMatch {
    bool found                      = false;
    std::uint32_t committed_tokens  = 0;
    std::uint64_t byte_cut          = 0;
    std::uint32_t declaration_order = 0;
    PublishedOutput output;
};

bool stop_match_precedes(std::uint32_t committed_tokens, std::uint64_t byte_cut,
                         std::uint32_t declaration_order, const StopMatch& current) noexcept {
    if (!current.found) { return true; }
    if (committed_tokens != current.committed_tokens) {
        return committed_tokens < current.committed_tokens;
    }
    if (byte_cut != current.byte_cut) { return byte_cut < current.byte_cut; }
    return declaration_order < current.declaration_order;
}

std::size_t stop_hold_size(std::string_view text, OutputChannel channel, const StopPolicy& policy) {
    std::size_t hold = 0;
    for (const StopString& stop : policy.strings) {
        if (stop.channel != channel) { continue; }
        hold = std::max(hold, longest_suffix_prefix(text, stop.text));
    }
    return hold;
}

// Published text of one channel. A suffix that may begin a stop string is held back; a stop
// string found in the combined text is recorded in best_match with the output up to it.
void feed_channel(State& state, OutputChannel channel, std::string_view text, const Context& ctx,
                  PublishedOutput& events, std::uint32_t committed_tokens, StopMatch* best_match) {
    if (text.empty()) { return; }
    std::string combined          = state.stop_pending[channel_index(channel)];
    const std::size_t old_pending = combined.size();
    combined.append(text);
    const std::uint64_t combined_start = state.decoded_bytes - old_pending;

    if (best_match != nullptr) {
        for (std::size_t declaration = 0; declaration < ctx.policy.strings.size(); ++declaration) {
            const StopString& stop = ctx.policy.strings[declaration];
            if (stop.channel != channel) { continue; }
            const std::size_t found = combined.find(stop.text);
            if (found == std::string::npos) { continue; }
            const std::uint64_t byte_cut = combined_start + found;
            const auto order             = static_cast<std::uint32_t>(declaration);
            if (!stop_match_precedes(committed_tokens, byte_cut, order, *best_match)) { continue; }
            PublishedOutput candidate = events;
            emit_delta(candidate, channel, combined.substr(0, found));
            if (stop.include_in_output) { emit_delta(candidate, channel, stop.text); }
            *best_match = StopMatch{.found             = true,
                                    .committed_tokens  = committed_tokens,
                                    .byte_cut          = byte_cut,
                                    .declaration_order = order,
                                    .output            = std::move(candidate)};
        }
    }

    const std::size_t hold = stop_hold_size(combined, channel, ctx.policy);
    emit_delta(events, channel, combined.substr(0, combined.size() - hold));
    state.stop_pending[channel_index(channel)] = combined.substr(combined.size() - hold);
    state.decoded_bytes += text.size();
}

void close_channel(State& state, OutputChannel channel, PublishedOutput& events) {
    std::string& pending = state.stop_pending[channel_index(channel)];
    emit_delta(events, channel, std::move(pending));
    pending.clear();
}

void fail_call(State& state, std::string message) {
    state.call.stage = CallStage::Failed;
    if (!state.error) {
        state.error = qfi::ToolOutputError{qfi::ToolOutputErrorKind::InvalidModelOutput,
                                           std::move(message)};
    }
}

void flush_delta(State& state, PublishedOutput& events, bool parameter_complete) {
    if (state.call.delta.empty()) { return; }
    events.emplace_back(ToolArgumentsDelta{.index              = state.call.index,
                                           .text               = std::move(state.call.delta),
                                           .parameter_complete = parameter_complete});
    state.call.delta.clear();
}

bool is_space(char c) noexcept { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

enum class PrefixStatus : std::uint8_t { More, Ok, Bad };

struct PrefixResult {
    PrefixStatus status = PrefixStatus::More;
    std::string name;
};

// Reads `{"name":STRING,"args":` with optional whitespace between the tokens.
PrefixResult parse_call_prefix(std::string_view text) {
    std::size_t i = 0;
    PrefixResult result;
    const auto skip = [&] {
        while (i < text.size() && is_space(text[i])) { ++i; }
    };
    const auto literal = [&](std::string_view expected) {
        for (const char c : expected) {
            if (i >= text.size()) { return PrefixStatus::More; }
            if (text[i] != c) { return PrefixStatus::Bad; }
            ++i;
        }
        return PrefixStatus::Ok;
    };
    const auto step = [&](std::string_view expected) {
        skip();
        return literal(expected);
    };
    for (const std::string_view expected : {"{", "\"name\"", ":"}) {
        if (const auto status = step(expected); status != PrefixStatus::Ok) {
            result.status = status;
            return result;
        }
    }
    skip();
    if (i >= text.size()) { return result; }
    if (text[i] != '"') {
        result.status = PrefixStatus::Bad;
        return result;
    }
    const std::size_t begin = i++;
    bool escaped            = false;
    for (;; ++i) {
        if (i >= text.size()) { return result; }
        if (escaped) {
            escaped = false;
        } else if (text[i] == '\\') {
            escaped = true;
        } else if (text[i] == '"') {
            break;
        }
    }
    ++i;
    try {
        result.name = Json::parse(text.substr(begin, i - begin)).get<std::string>();
    } catch (const std::exception&) {
        result.status = PrefixStatus::Bad;
        return result;
    }
    for (const std::string_view expected : {",", "\"args\"", ":"}) {
        if (const auto status = step(expected); status != PrefixStatus::Ok) {
            result.status = status;
            return result;
        }
    }
    result.status = PrefixStatus::Ok;
    return result;
}

void finish_call(State& state, PublishedOutput& events, bool message_closed) {
    CallState& call = state.call;
    if (call.stage == CallStage::Done) {
        if (!Json::accept(call.arguments)) {
            fail_call(state, "tool call arguments are not valid JSON");
        }
    } else if (message_closed && call.stage != CallStage::Failed) {
        fail_call(state, call.started ? "tool call ended before its arguments were complete"
                                      : "tool call has no readable name and arguments");
    }
    if (call.started) {
        flush_delta(state, events, false);
        const bool complete = call.stage == CallStage::Done && !state.error;
        const auto status   = complete ? ToolCallStatus::Complete : ToolCallStatus::Incomplete;
        events.emplace_back(ToolCallEnd{.index = call.index, .status = status});
        state.calls.push_back(GeneratedToolCall{.name           = call.name,
                                                .arguments_json = std::move(call.arguments),
                                                .status         = status});
        if (complete) { ++state.diagnostics.structured_call_count; }
    } else if (state.diagnostics.fallback_reason == ToolCallParseFallbackReason::None) {
        state.diagnostics.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
    }
    call = CallState{};
}

void start_call(State& state, PublishedOutput& events) {
    CallState& call = state.call;
    call.index      = state.next_call_index++;
    call.started    = true;
    events.emplace_back(ToolCallStart{.index = call.index, .name = call.name});
}

void value_complete(State& state, PublishedOutput& events) {
    flush_delta(state, events, true);
    state.call.member = Member::AfterValue;
}

// One byte of the arguments object. Whole top-level member values are flushed with
// parameter_complete set: a string at its closing quote, a container at its closing bracket, a
// literal before the byte that ends it.
void feed_arguments_byte(State& state, PublishedOutput& events, char c) {
    CallState& call = state.call;
    if (call.stage == CallStage::Args && call.depth == 0) {
        if (is_space(c)) { return; }
        if (c != '{') {
            fail_call(state, "tool call arguments must be an object");
            return;
        }
        call.depth  = 1;
        call.member = Member::ExpectKey;
        call.arguments.push_back(c);
        call.delta.push_back(c);
        return;
    }
    if (!call.in_string && call.member == Member::InLiteral &&
        (c == ',' || c == '}' || is_space(c))) {
        value_complete(state, events);
    }
    call.arguments.push_back(c);
    call.delta.push_back(c);
    if (call.in_string) {
        if (call.escaped) {
            call.escaped = false;
        } else if (c == '\\') {
            call.escaped = true;
        } else if (c == '"') {
            call.in_string = false;
            if (call.depth == 1) {
                if (call.member == Member::InKey) {
                    call.member = Member::ExpectColon;
                } else if (call.member == Member::InString) {
                    value_complete(state, events);
                }
            }
        }
        return;
    }
    switch (c) {
    case '"':
        call.in_string = true;
        if (call.depth == 1) {
            if (call.member == Member::ExpectKey) {
                call.member = Member::InKey;
            } else if (call.member == Member::ExpectValue) {
                call.member = Member::InString;
            }
        }
        return;
    case '{':
    case '[':
        ++call.depth;
        if (call.depth == 2 && call.member == Member::ExpectValue) {
            call.member = Member::InContainer;
        }
        return;
    case '}':
    case ']':
        if (call.depth == 0) { return; }
        --call.depth;
        if (call.depth == 0) {
            call.stage = CallStage::Close;
        } else if (call.depth == 1 && call.member == Member::InContainer) {
            value_complete(state, events);
        }
        return;
    case ':':
        if (call.depth == 1 && call.member == Member::ExpectColon) {
            call.member = Member::ExpectValue;
        }
        return;
    case ',':
        if (call.depth == 1 && call.member == Member::AfterValue) { call.member = Member::ExpectKey; }
        return;
    default:
        if (!is_space(c) && call.depth == 1 && call.member == Member::ExpectValue) {
            call.member        = Member::InLiteral;
            call.literal_begin = call.delta.size() - 1;
        }
        return;
    }
}

void feed_call_text(State& state, PublishedOutput& events, std::string_view text) {
    CallState& call = state.call;
    for (std::size_t offset = 0; offset < text.size(); ++offset) {
        const char c = text[offset];
        switch (call.stage) {
        case CallStage::Prefix: {
            call.buffer.push_back(c);
            const PrefixResult prefix = parse_call_prefix(call.buffer);
            if (prefix.status == PrefixStatus::Bad) {
                fail_call(state, "tool call body is not {\"name\":NAME,\"args\":{...}}");
            } else if (prefix.status == PrefixStatus::More) {
                if (call.buffer.size() > call.name.size() * 2 + kPrefixSlack) {
                    fail_call(state, "tool call body has no arguments");
                }
            } else if (prefix.name != call.name) {
                fail_call(state, "tool call body names " + prefix.name + " after the header " +
                                     call.name);
            } else {
                // The prefix is complete at its last byte, so no argument byte has been read.
                start_call(state, events);
                call.stage = CallStage::Args;
                call.buffer.clear();
            }
            break;
        }
        case CallStage::Args:
            feed_arguments_byte(state, events, c);
            break;
        case CallStage::Close:
            if (is_space(c)) { break; }
            if (c == '}') {
                call.stage = CallStage::Done;
            } else {
                fail_call(state, "tool call body does not close after its arguments");
            }
            break;
        case CallStage::Done:
            if (!is_space(c)) { fail_call(state, "text follows the tool call body"); }
            break;
        case CallStage::Failed:
            break;
        }
    }
    if (call.stage == CallStage::Args && call.member == Member::InLiteral && !call.in_string) {
        const std::string literal = call.delta.substr(call.literal_begin);
        call.delta.resize(call.literal_begin);
        flush_delta(state, events, false);
        call.delta         = literal;
        call.literal_begin = 0;
    } else {
        flush_delta(state, events, false);
    }
}

void feed_text(State& state, const Context& ctx, PublishedOutput& events, std::string_view text,
               std::uint32_t committed_tokens, StopMatch* best_match) {
    switch (state.phase) {
    case Phase::Header:
        state.header.append(text);
        return;
    case Phase::Call:
        feed_call_text(state, events, text);
        return;
    case Phase::Thinking:
        feed_channel(state, OutputChannel::Reasoning, text, ctx, events, committed_tokens,
                     best_match);
        return;
    case Phase::Raw:
    case Phase::Between:
    case Phase::Text:
        feed_channel(state, OutputChannel::Content, text, ctx, events, committed_tokens,
                     best_match);
        return;
    }
}

void feed_bytes(State& state, const Context& ctx, PublishedOutput& events, std::string_view bytes,
                std::uint32_t committed_tokens, StopMatch* best_match) {
    state.utf8_pending.append(bytes);
    const std::string text = consume_generated_utf8(state.utf8_pending);
    feed_text(state, ctx, events, text, committed_tokens, best_match);
}

// A token budget can end between byte-level tokens of one code point: publish the replacement
// character rather than an invalid UTF-8 suffix.
void flush_utf8(State& state, const Context& ctx, PublishedOutput& events,
                std::uint32_t committed_tokens) {
    if (state.utf8_pending.empty()) { return; }
    state.utf8_pending.clear();
    feed_text(state, ctx, events, kUtf8Replacement, committed_tokens, nullptr);
}

void close_message(State& state, const Context& ctx, PublishedOutput& events,
                   std::uint32_t committed_tokens) {
    flush_utf8(state, ctx, events, committed_tokens);
    close_channel(state, OutputChannel::Reasoning, events);
    close_channel(state, OutputChannel::Content, events);
    if (state.phase == Phase::Call) { finish_call(state, events, true); }
    state.phase = Phase::Between;
    state.header.clear();
}

void open_call(State& state, const Context& ctx) {
    state.diagnostics.marker_seen = true;
    const std::string& name       = state.header;
    const bool declared = std::find(ctx.tools.names.begin(), ctx.tools.names.end(), name) !=
                          ctx.tools.names.end();
    if (name.empty() || name.size() > ctx.name_limit) {
        state.diagnostics.fallback_reason = ToolCallParseFallbackReason::InvalidToolName;
        state.phase                       = Phase::Text;
    } else if (!declared) {
        state.diagnostics.fallback_reason = ToolCallParseFallbackReason::UndeclaredTool;
        state.phase                       = Phase::Text;
    } else {
        state.phase = Phase::Call;
        state.call  = CallState{.name = name};
    }
}

void process_token(State& state, const Context& ctx, PublishedOutput& events, TokenId token,
                   const qfi::DecodedTokenView& decoded, std::uint32_t committed_tokens,
                   StopMatch* best_match) {
    const frontend::MessageMarkers& m = ctx.markers;
    if (state.phase == Phase::Raw) {
        feed_bytes(state, ctx, events, decoded.bytes, committed_tokens, best_match);
        return;
    }
    if (token == m.header) {
        close_message(state, ctx, events, committed_tokens);
        state.phase = Phase::Header;
        return;
    }
    if (token == m.end) {
        close_message(state, ctx, events, committed_tokens);
        return;
    }
    const bool body_marker = token == m.thinking || token == m.text || token == m.tool_error ||
                             token == m.tool_text || token == m.call;
    if (body_marker) {
        if (state.phase == Phase::Thinking || state.phase == Phase::Text ||
            state.phase == Phase::Call) {
            close_message(state, ctx, events, committed_tokens);
        } else {
            flush_utf8(state, ctx, events, committed_tokens);
        }
        if (token == m.thinking) {
            state.phase = Phase::Thinking;
        } else if (token == m.call) {
            open_call(state, ctx);
        } else {
            state.phase = Phase::Text;
        }
        return;
    }
    if (decoded.special && (!ctx.preserve_special || state.phase == Phase::Header)) { return; }
    feed_bytes(state, ctx, events, decoded.bytes, committed_tokens, best_match);
}

// Whether a thinking message is open after `token`.
void track_thinking(State& state, const frontend::MessageMarkers& m, TokenId token) {
    if (token == m.thinking) {
        state.thinking.open = true;
    } else if (token == m.header || token == m.end || token == m.text || token == m.tool_error ||
               token == m.tool_text || token == m.call) {
        state.thinking.open = false;
    }
}

void terminalize(State& state, const Context& ctx, PublishedOutput& events,
                 std::uint32_t committed_tokens) {
    flush_utf8(state, ctx, events, committed_tokens);
    close_channel(state, OutputChannel::Reasoning, events);
    close_channel(state, OutputChannel::Content, events);
    if (state.phase == Phase::Call) { finish_call(state, events, false); }
    state.stop_pending = {};
    state.terminal     = true;
}

State terminal_state(State state) {
    state.utf8_pending.clear();
    state.stop_pending = {};
    state.terminal     = true;
    return state;
}

} // namespace

namespace frontend {

MessageMarkers MessageMarkers::from(const qfi::Tokenizer& tokenizer) {
    const auto resolve = [&](std::string_view content) {
        const std::vector<int> ids = tokenizer.encode(content);
        if (ids.size() != 1 || !tokenizer.is_special_token(ids.front())) {
            throw std::invalid_argument("Inkling-2-Mini tokenizer lacks the special token " +
                                        std::string(content));
        }
        return static_cast<TokenId>(ids.front());
    };
    return MessageMarkers{.header     = resolve("<|message_model|>"),
                          .thinking   = resolve("<|content_thinking|>"),
                          .text       = resolve("<|content_text|>"),
                          .tool_error = resolve("<|content_tool_error|>"),
                          .tool_text  = resolve("<|content_invoke_tool_text|>"),
                          .call       = resolve("<|content_invoke_tool_json|>"),
                          .end        = resolve("<|end_message|>"),
                          .stop       = resolve("<|content_model_end_sampling|>")};
}

} // namespace frontend

class OutputSession::Impl {
public:
    Impl(std::shared_ptr<const qfi::Tokenizer> tokenizer_,
         std::shared_ptr<const frontend::MessageMarkers> markers_, StopPolicy policy_,
         OutputOptions output, std::shared_ptr<const frontend::DeclaredTools> tools_,
         ThinkingControlOptions thinking,
         std::shared_ptr<const std::vector<TokenId>> control_tokens)
        : tokenizer(std::move(tokenizer_)), markers(std::move(markers_)),
          policy(std::move(policy_)), tools(std::move(tools_)),
          thinking_control_tokens(std::move(control_tokens)),
          preserve_special(output.raw || output.preserve_special_tokens),
          name_limit(output.tool_name_max_length) {
        if (thinking.budget && *thinking.budget == 0) {
            throw std::invalid_argument("thinking budget must be positive");
        }
        if (thinking.budget && (!thinking_control_tokens || thinking_control_tokens->empty())) {
            throw std::logic_error("a thinking budget needs its closing tokens");
        }
        state.phase           = output.raw ? Phase::Raw : Phase::Between;
        state.thinking.budget = thinking.budget;
    }

    [[nodiscard]] Context context() const {
        return Context{*tokenizer, *markers, policy, *tools, name_limit, preserve_special};
    }

    std::shared_ptr<const qfi::Tokenizer> tokenizer;
    std::shared_ptr<const frontend::MessageMarkers> markers;
    StopPolicy policy;
    std::shared_ptr<const frontend::DeclaredTools> tools;
    std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens;
    bool preserve_special = false;
    std::uint32_t name_limit = 0;
    State state;
    State preview_state;
    PublishedOutput preview_output;
    bool preview_ready = false;
};

OutputSession::OutputSession() noexcept                           = default;
OutputSession::~OutputSession()                                   = default;
OutputSession::OutputSession(OutputSession&&) noexcept            = default;
OutputSession& OutputSession::operator=(OutputSession&&) noexcept = default;

OutputSession::OutputSession(std::shared_ptr<const qfi::Tokenizer> tokenizer,
                             std::shared_ptr<const frontend::MessageMarkers> markers,
                             StopPolicy policy, OutputOptions output,
                             std::shared_ptr<const frontend::DeclaredTools> tools,
                             ThinkingControlOptions thinking,
                             std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens)
    : impl_(std::make_unique<Impl>(std::move(tokenizer), std::move(markers), std::move(policy),
                                   output, std::move(tools), thinking,
                                   std::move(thinking_control_tokens))) {}

// Once the thinking budget has been applied, one token is masked out of sampling.
bool OutputSession::constrained() const noexcept {
    return impl_ != nullptr && impl_->state.thinking.applied;
}

void OutputSession::observe_constraint(bool, double) noexcept {}

void OutputSession::constraint_uploaded(std::size_t) noexcept {}

std::optional<ConstraintObservation> OutputSession::constraint_observation() const { return {}; }

// Every token but `<|content_thinking|>` may be sampled; bits past the vocabulary are never read.
// No position is a dead end.
std::uint32_t OutputSession::grammar_masks(std::span<const TokenId> drafts,
                                           std::span<std::uint32_t> words) {
    if (!constrained()) { throw std::logic_error("mask requested for unconstrained output"); }
    if (!drafts.empty()) { throw std::logic_error("Inkling-2-Mini output has no draft positions"); }
    const auto thinking = static_cast<std::size_t>(impl_->markers->thinking);
    if (words.size() <= thinking / 32) {
        throw std::invalid_argument("mask words do not cover the thinking marker");
    }
    std::fill(words.begin(), words.end(), 0xFFFFFFFFU);
    words[thinking / 32] &= ~(1U << (thinking % 32));
    return 0;
}

void OutputSession::discard_preview() {
    impl_->preview_ready = false;
    impl_->preview_output.clear();
}

runtime::OutputDecision OutputSession::preview_model(std::span<const TokenId> tokens,
                                                     std::uint32_t total_budget_remaining,
                                                     FinishReason limit_reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (impl_->state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (impl_->preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (impl_->state.thinking.control_pending) {
        throw std::logic_error("model output cannot advance while thinking control is pending");
    }
    if (tokens.empty()) {
        throw std::invalid_argument("cannot preview an empty generated-token round");
    }
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("generated-token round exceeds the remaining budget");
    }
    if (limit_reason != FinishReason::OutputLimit &&
        limit_reason != FinishReason::ContextCapacity) {
        throw std::invalid_argument("generated-token budget has an invalid limit reason");
    }

    const Context ctx = impl_->context();
    State& state      = impl_->preview_state;
    PublishedOutput& events = impl_->preview_output;
    state = impl_->state;
    events.clear();

    const auto complete = [&](std::uint32_t count, FinishReason reason,
                              runtime::ContinuationAction continuation =
                                  runtime::ContinuationAction::Decode) {
        if (reason != FinishReason::None) { state.thinking.control_pending = false; }
        impl_->preview_ready = true;
        return runtime::OutputDecision{
            .accepted_tokens = count, .finish_reason = reason, .continuation = continuation};
    };

    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const auto count                    = static_cast<std::uint32_t>(index + 1);
        const TokenId token                 = tokens[index];
        const qfi::DecodedTokenView decoded = impl_->tokenizer->decoded_token(token);
        if (state.phase == Phase::Thinking) { ++state.reasoning_tokens; }
        if (state.thinking.open) {
            ++state.thinking.model_tokens;
            if (state.thinking.budget && state.thinking.model_tokens > *state.thinking.budget) {
                throw std::logic_error("model output exceeded the licensed thinking budget");
            }
        }

        const bool stop_token =
            std::find(impl_->policy.token_ids.begin(), impl_->policy.token_ids.end(), token) !=
            impl_->policy.token_ids.end();
        StopMatch match;
        if (!stop_token || impl_->policy.publish_stop_token) {
            process_token(state, ctx, events, token, decoded, count, &match);
        }
        if (match.found) {
            const std::uint32_t order = match.declaration_order;
            state                     = terminal_state(std::move(state));
            state.matched_stop_order  = order;
            events                    = std::move(match.output);
            return complete(match.committed_tokens, FinishReason::StopString);
        }
        if (stop_token) {
            terminalize(state, ctx, events, count);
            return complete(count, FinishReason::StopToken);
        }
        track_thinking(state, *impl_->markers, token);
    }

    const auto count = static_cast<std::uint32_t>(tokens.size());
    if (tokens.size() == total_budget_remaining) {
        terminalize(state, ctx, events, count);
        return complete(count, limit_reason);
    }
    if (!state.thinking.applied && state.thinking.open && state.thinking.budget &&
        state.thinking.model_tokens >= *state.thinking.budget) {
        state.thinking.control_pending = true;
        return complete(count, FinishReason::None, runtime::ContinuationAction::ApplyTargetControl);
    }
    return complete(count, FinishReason::None);
}

std::uint32_t
OutputSession::model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept {
    if (impl_ == nullptr || !impl_->state.thinking.budget || !impl_->state.thinking.open ||
        impl_->state.thinking.applied) {
        return total_budget_remaining;
    }
    const ThinkingState& thinking = impl_->state.thinking;
    if (thinking.control_pending || thinking.model_tokens >= *thinking.budget) { return 0; }
    return std::min(total_budget_remaining, *thinking.budget - thinking.model_tokens);
}

std::span<const TokenId> OutputSession::pending_control_tokens() const noexcept {
    if (impl_ == nullptr || !impl_->state.thinking.control_pending) { return {}; }
    return *impl_->thinking_control_tokens;
}

runtime::OutputDecision OutputSession::preview_control(std::span<const TokenId> tokens,
                                                       std::uint32_t total_budget_remaining) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (impl_->state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (impl_->preview_ready) { throw std::logic_error("output session already has a preview"); }
    const std::span<const TokenId> expected = pending_control_tokens();
    if (expected.empty() || tokens.size() != expected.size() ||
        !std::equal(tokens.begin(), tokens.end(), expected.begin())) {
        throw std::invalid_argument("thinking control preview requires the exact pending span");
    }
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("thinking control span exceeds the remaining output budget");
    }

    const Context ctx = impl_->context();
    State& state      = impl_->preview_state;
    state             = impl_->state;
    impl_->preview_output.clear();
    for (const TokenId token : tokens) {
        const qfi::DecodedTokenView decoded = impl_->tokenizer->decoded_token(token);
        if (state.phase == Phase::Thinking) { ++state.reasoning_tokens; }
        // The appended text is not matched against stop strings, as for Qwen.
        process_token(state, ctx, impl_->preview_output, token, decoded,
                      static_cast<std::uint32_t>(tokens.size()), nullptr);
        track_thinking(state, *impl_->markers, token);
    }
    if (state.thinking.open || state.phase == Phase::Thinking) {
        throw std::logic_error("canonical thinking control did not close the thinking message");
    }
    state.thinking.control_pending  = false;
    state.thinking.applied          = true;
    state.thinking.injected_tokens  = static_cast<std::uint32_t>(tokens.size());
    impl_->preview_ready            = true;
    return runtime::OutputDecision{.accepted_tokens = static_cast<std::uint32_t>(tokens.size())};
}

// The control span, then at least one more token for the model, must fit in what the output limit
// leaves after the budget.
void OutputSession::validate_generation_capacity(std::uint32_t effective_output_tokens) const {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    const auto& budget = impl_->state.thinking.budget;
    if (!budget || effective_output_tokens <= *budget) { return; }
    const std::uint64_t remaining = static_cast<std::uint64_t>(effective_output_tokens) - *budget;
    const std::uint64_t required  = static_cast<std::uint64_t>(impl_->thinking_control_tokens->size()) + 1U;
    if (remaining < required) {
        throw std::invalid_argument(
            "effective output capacity after the thinking budget must fit the complete control "
            "suffix and one post-close model token");
    }
}

runtime::OutputDecision OutputSession::preview_terminal(FinishReason reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (impl_->state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (impl_->preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (reason == FinishReason::None || reason == FinishReason::StopString ||
        reason == FinishReason::StopToken) {
        throw std::invalid_argument("invalid between-round terminal decoder reason");
    }
    impl_->preview_state                          = impl_->state;
    impl_->preview_state.thinking.control_pending = false;
    impl_->preview_output.clear();
    terminalize(impl_->preview_state, impl_->context(), impl_->preview_output, 0);
    impl_->preview_ready = true;
    return runtime::OutputDecision{.accepted_tokens = 0, .finish_reason = reason};
}

PublishedOutput OutputSession::commit_preview() {
    if (impl_ == nullptr || !impl_->preview_ready) { std::terminate(); }
    using std::swap;
    swap(impl_->state, impl_->preview_state);
    PublishedOutput output = std::move(impl_->preview_output);
    impl_->preview_output.clear();
    impl_->preview_ready = false;
    return output;
}

std::vector<GeneratedToolCall> OutputSession::take_tool_calls() noexcept {
    if (impl_ == nullptr) { return {}; }
    return std::exchange(impl_->state.calls, {});
}

std::optional<qfi::ToolOutputError> OutputSession::output_error() const {
    return impl_ ? impl_->state.error : std::nullopt;
}

ToolCallParseDiagnostics OutputSession::tool_call_parse_diagnostics() const noexcept {
    return impl_ ? impl_->state.diagnostics : ToolCallParseDiagnostics{};
}

std::uint32_t OutputSession::reasoning_tokens() const noexcept {
    return impl_ != nullptr ? impl_->state.reasoning_tokens : 0;
}

ThinkingBudgetStats OutputSession::thinking_stats() const noexcept {
    if (impl_ == nullptr) { return {}; }
    const ThinkingState& thinking = impl_->state.thinking;
    return ThinkingBudgetStats{.configured_budget     = thinking.budget,
                               .model_thinking_tokens = thinking.model_tokens,
                               .injected_tokens       = thinking.injected_tokens,
                               .applied               = thinking.applied};
}

std::optional<std::string> OutputSession::matched_stop_string() const {
    if (impl_ == nullptr || !impl_->state.matched_stop_order) { return std::nullopt; }
    const std::size_t index = *impl_->state.matched_stop_order;
    if (index >= impl_->policy.strings.size()) {
        throw std::logic_error("matched stop declaration is outside the stop policy");
    }
    return impl_->policy.strings[index].text;
}

} // namespace ninfer::models::inkling2
