#include "models/inkling2/frontend/frontend.h"

#include "models/common/qwen/frontend/media_cache.h"
#include "models/common/qwen/frontend/thinking_guidance.h"
#include "models/inkling2/frontend/chat_template.h"
#include "text/unicode.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace ninfer::models::inkling2 {
namespace {

namespace qfi = qwen::frontend;
using Json    = nlohmann::ordered_json;
using Clock   = std::chrono::steady_clock;

frontend::CompiledChatTemplate compile_chat_template(const qwen::FrontendResources& resources,
                                                     const FrontendOptions& options) {
    Json tokens       = Json::object();
    const auto config = Json::parse(resources.tokenizer_config_json, nullptr, false);
    if (!config.is_object()) {
        throw std::invalid_argument("tokenizer_config.json must be a JSON object");
    }
    for (const char* key : {"bos_token", "eos_token", "pad_token", "unk_token", "sep_token",
                            "cls_token", "mask_token"}) {
        if (!config.contains(key) || config[key].is_null()) continue;
        const auto& value = config[key];
        if (value.is_string())
            tokens[key] = value;
        else if (value.is_object() && value.contains("content"))
            tokens[key] = value.at("content");
    }
    if (config.contains("additional_special_tokens"))
        tokens["additional_special_tokens"] = config["additional_special_tokens"];
    std::string source(resources.chat_template_jinja);
    std::string name = "artifact:chat_template.jinja";
    if (options.chat_template_path.empty() && !options.chat_template_source.empty()) {
        source = options.chat_template_source;
        name   = options.chat_template_source_name.empty() ? "chat_template.jinja"
                                                           : options.chat_template_source_name;
    }
    if (!options.chat_template_path.empty()) {
        name = options.chat_template_path.string();
        std::ifstream file(options.chat_template_path, std::ios::binary | std::ios::ate);
        if (!file) throw std::invalid_argument("cannot read chat template: " + name);
        const auto size = file.tellg();
        if (size <= 0 || size > 16 * 1024 * 1024) {
            throw std::invalid_argument(
                "chat template must be a nonempty UTF-8 source file up to 16 MiB: " + name);
        }
        source.resize(static_cast<std::size_t>(size));
        file.seekg(0);
        if (!file.read(source.data(), static_cast<std::streamsize>(source.size()))) {
            throw std::invalid_argument("cannot read chat template: " + name);
        }
    }
    return frontend::CompiledChatTemplate::resolve(source, std::move(name), std::move(tokens));
}

[[noreturn]] void throw_context_length_exceeded(std::uint32_t max_context) {
    throw RequestError(RequestErrorKind::ContextLengthExceeded,
                       "prepared prompt exceeds Engine max_context " + std::to_string(max_context));
}

std::uint32_t checked_token_count(std::size_t count) {
    if (count == 0) {
        throw std::invalid_argument("prepared prompt must contain at least one token");
    }
    if (count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("prepared prompt token count exceeds the target domain");
    }
    return static_cast<std::uint32_t>(count);
}

StopPolicy merge_stop_policy(const qfi::Tokenizer& tokenizer, const StopPolicy& caller) {
    StopPolicy result;
    result.publish_stop_token = caller.publish_stop_token;
    const auto append_token   = [&](TokenId token) {
        if (!tokenizer.is_valid_token(token)) {
            throw std::invalid_argument("stop token id is outside the checkpoint vocabulary: " +
                                        std::to_string(token));
        }
        if (std::find(result.token_ids.begin(), result.token_ids.end(), token) ==
            result.token_ids.end()) {
            result.token_ids.push_back(token);
        }
    };
    if (caller.include_model_defaults) {
        for (const int token : tokenizer.default_stop_token_ids()) { append_token(token); }
    }
    for (const TokenId token : caller.token_ids) { append_token(token); }
    result.strings.reserve(caller.strings.size());
    for (const StopString& stop : caller.strings) {
        if (stop.text.empty()) { throw std::invalid_argument("stop string must not be empty"); }
        (void)ninfer::text::unicode_internal::utf8_codepoints(stop.text, "stop string");
        const auto duplicate = std::find_if(
            result.strings.begin(), result.strings.end(), [&](const StopString& existing) {
                return existing.text == stop.text && existing.channel == stop.channel &&
                       existing.include_in_output == stop.include_in_output;
            });
        if (duplicate == result.strings.end()) { result.strings.push_back(stop); }
    }
    return result;
}

// The names the prompt declares: `function.name` of an OpenAI tool, or `name` of a bare one; none
// when the tool choice is none, which leaves the declarations out of the prompt.
std::shared_ptr<const frontend::DeclaredTools>
declared_tools(const std::vector<std::string>& tool_jsons, bool choice_none) {
    auto tools = std::make_shared<frontend::DeclaredTools>();
    for (const std::string& text : tool_jsons) {
        const auto tool         = Json::parse(text, nullptr, false);
        const Json* declaration = &tool;
        if (tool.is_object() && tool.contains("function")) { declaration = &tool.at("function"); }
        if (!declaration->is_object() || !declaration->contains("name") ||
            !declaration->at("name").is_string() ||
            declaration->at("name").get<std::string>().empty()) {
            throw std::invalid_argument(
                "a tool declaration must be an object with a function name");
        }
        if (!choice_none) { tools->names.push_back(declaration->at("name").get<std::string>()); }
    }
    return tools;
}

} // namespace

class Frontend::Impl {
public:
    Impl(const qwen::FrontendResources& resources, FrontendOptions options,
         ModelSamplingDefaults sampling_defaults)
        : chat_template(compile_chat_template(resources, options)), tokenizer(resources.tokenizer),
          sampling(sampling_defaults), max_context(options.max_context) {
        if (options.max_context == 0) {
            throw std::invalid_argument("frontend max_context must be nonzero");
        }
        if (!tokenizer || resources.public_token_count != tokenizer->vocab_size()) {
            throw std::invalid_argument(
                "Frontend requires the parsed model tokenizer and public token domain");
        }
        markers = std::make_shared<const frontend::MessageMarkers>(
            frontend::MessageMarkers::from(*tokenizer));
        for (const int token : tokenizer->default_stop_token_ids()) {
            if (!tokenizer->is_valid_token(token)) {
                throw std::invalid_argument(
                    "generation_config.json contains a stop token outside the vocabulary");
            }
            defaults.token_ids.push_back(token);
        }
        if (std::find(defaults.token_ids.begin(), defaults.token_ids.end(), markers->stop) ==
            defaults.token_ids.end()) {
            throw std::invalid_argument(
                "generation_config.json does not stop at <|content_model_end_sampling|>");
        }
        std::vector<TokenId> control = tokenizer->encode(qfi::kEarlyCloseGuidance);
        if (control.empty() ||
            tokenizer->decode(control, qfi::DecodeOptions{.skip_special_tokens = false}) !=
                qfi::kEarlyCloseGuidance) {
            throw std::invalid_argument(
                "the Inkling-2-Mini tokenizer cannot encode the thinking budget guidance");
        }
        for (const TokenId token : control) {
            if (std::find(defaults.token_ids.begin(), defaults.token_ids.end(), token) !=
                defaults.token_ids.end()) {
                throw std::invalid_argument(
                    "the thinking budget guidance contains a default terminal token");
            }
        }
        control.push_back(markers->end);
        thinking_control_tokens = std::make_shared<const std::vector<TokenId>>(std::move(control));
    }

    frontend::CompiledChatTemplate chat_template;
    std::shared_ptr<const qfi::Tokenizer> tokenizer;
    std::shared_ptr<const frontend::MessageMarkers> markers;
    // The guidance text and `<|end_message|>`: what the Engine appends when a budget is spent.
    std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens;
    StopPolicy defaults;
    ModelSamplingDefaults sampling;
    std::uint32_t max_context = 0;

    std::vector<TokenId> encode_prompt(const frontend::RenderedChat& rendered,
                                       std::size_t maximum_tokens) const {
        return tokenizer
            ->encode_with_boundaries(rendered.text, {},
                                     qfi::EncodeOptions{.max_tokens = maximum_tokens},
                                     rendered.literal_spans)
            .input_ids;
    }
};

PreparedPrompt::PreparedPrompt() noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept
    : data_(std::move(data)) {}

PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PromptSummary PreparedPrompt::summary() const {
    if (data_ == nullptr) { throw std::logic_error("prepared prompt is empty"); }
    // The model opens its own thinking message, so the prompt does not start in one, and a
    // thinking budget applies whatever the effort level.
    return PromptSummary{.starts_in_reasoning     = false,
                         .thinking_budget_applies = true,
                         .prompt_tokens           = checked_token_count(data_->token_ids.size()),
                         .has_media               = false};
}

PromptPreparationStats PreparedPrompt::preparation_stats() const noexcept {
    if (data_ == nullptr) { return {}; }
    return PromptPreparationStats{.seconds          = data_->seconds,
                                  .tokenize_seconds = data_->tokenize_seconds};
}

PreparedPrompt::operator bool() const noexcept { return data_ != nullptr; }

const PreparedPromptData& PreparedPromptAccess::view(const PreparedPrompt& prompt) {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    return *prompt.data_;
}

PreparedPromptData PreparedPromptAccess::take(PreparedPrompt&& prompt) {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    auto data = std::move(prompt.data_);
    return std::move(*data);
}

Frontend::Frontend(std::shared_ptr<const Impl> impl) noexcept : impl_(std::move(impl)) {}

Frontend::Frontend(const Frontend&)                = default;
Frontend& Frontend::operator=(const Frontend&)     = default;
Frontend::Frontend(Frontend&&) noexcept            = default;
Frontend& Frontend::operator=(Frontend&&) noexcept = default;
Frontend::~Frontend()                              = default;

Frontend make_frontend(const qwen::FrontendResources& resources, FrontendOptions options,
                       ModelSamplingDefaults sampling) {
    return Frontend(
        std::make_shared<const Frontend::Impl>(resources, std::move(options), sampling));
}

const ModelSamplingDefaults& Frontend::sampling_defaults() const noexcept {
    return impl_->sampling;
}

const StopPolicy& Frontend::default_stop_policy() const noexcept { return impl_->defaults; }

PreparedPrompt Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    qfi::check_preparation_control(control);
    const auto start    = Clock::now();
    auto tools          = declared_tools(input.options.tool_jsons, input.options.tool_choice_none);
    const auto rendered = impl_->chat_template.render(input.messages, input.options, control);
    const auto tokenize_started = Clock::now();
    auto ids = impl_->encode_prompt(rendered, static_cast<std::size_t>(impl_->max_context) + 1U);
    const double tokenize_seconds =
        std::chrono::duration<double>(Clock::now() - tokenize_started).count();
    qfi::check_preparation_control(control, "tokenization");
    if (ids.size() > impl_->max_context) { throw_context_length_exceeded(impl_->max_context); }
    (void)checked_token_count(ids.size());
    auto prepared              = std::make_unique<PreparedPromptData>();
    prepared->token_ids        = std::move(ids);
    prepared->tools            = std::move(tools);
    prepared->tokenize_seconds = tokenize_seconds;
    prepared->seconds          = std::chrono::duration<double>(Clock::now() - start).count();
    return PreparedPrompt(std::move(prepared));
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    qfi::check_preparation_control(control);
    (void)declared_tools(input.options.tool_jsons, input.options.tool_choice_none);
    const auto rendered = impl_->chat_template.render(input.messages, input.options, control);
    const auto count    = checked_token_count(
        impl_->encode_prompt(rendered, std::numeric_limits<std::size_t>::max()).size());
    qfi::check_preparation_control(control, "tokenization");
    return count;
}

MediaCacheSummary Frontend::media_cache_summary() const { return {}; }

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids,
                                        bool allow_prefix_identity) const {
    const auto start = Clock::now();
    if (token_ids.size() > impl_->max_context) {
        throw_context_length_exceeded(impl_->max_context);
    }
    (void)checked_token_count(token_ids.size());
    for (const TokenId token : token_ids) {
        if (!impl_->tokenizer->is_valid_token(token)) {
            throw std::out_of_range("prompt token is outside the checkpoint vocabulary: " +
                                    std::to_string(token));
        }
    }
    auto prepared       = std::make_unique<PreparedPromptData>();
    prepared->token_ids = std::move(token_ids);
    prepared->reusable  = allow_prefix_identity;
    prepared->tools     = std::make_shared<frontend::DeclaredTools>();
    prepared->seconds   = std::chrono::duration<double>(Clock::now() - start).count();
    return PreparedPrompt(std::move(prepared));
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    if (impl_ == nullptr) { throw std::logic_error("frontend is empty"); }
    return impl_->tokenizer->encode(text);
}

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt,
                                            const StopPolicy& caller_stop,
                                            const OutputOptions& output,
                                            const ThinkingControlOptions& thinking,
                                            const std::optional<OutputConstraint>& constraint,
                                            const ToolChoice& tool_choice) const {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    if (constraint) {
        throw RequestError::unsupported_parameter(
            "response_format", "Inkling-2-Mini does not support output constraints");
    }
    if (tool_choice.mode == ToolChoiceMode::Required || tool_choice.allowed_names) {
        throw RequestError::unsupported_parameter(
            "tool_choice", "Inkling-2-Mini supports only automatic tool choice and none");
    }
    if (!tool_choice.parallel) {
        throw RequestError::unsupported_parameter(
            "parallel_tool_calls", "Inkling-2-Mini cannot limit a turn to one tool call");
    }
    StopPolicy policy = merge_stop_policy(*impl_->tokenizer, caller_stop);
    if (output.raw) { policy.publish_stop_token = true; }
    return OutputSession(impl_->tokenizer, impl_->markers, std::move(policy), output,
                         prompt.data_->tools, thinking, impl_->thinking_control_tokens);
}

} // namespace ninfer::models::inkling2
