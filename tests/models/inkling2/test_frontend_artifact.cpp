// The Inkling-2-Mini Frontend built from the frontend resources stored in the artifact. Needs
// NINFER_INKLING2_ARTIFACT (the .ninfer file) and NINFER_INKLING2_PACK (the source pack the
// artifact was converted from); without both the test is skipped. No GPU: plan_load reads the
// resources without materializing weights.
#include "artifact/reader.h"
#include "media/decode/decode.h"
#include "models/inkling2/frontend/frontend.h"
#include "models/inkling2/frontend/image.h"
#include "models/inkling2/frontend/resources.h"
#include "models/inkling2/load.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

namespace {

namespace ink = ninfer::models::inkling2;

std::string read_file(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error("cannot read " + path.string()); }
    std::stringstream contents;
    contents << stream.rdbuf();
    return contents.str();
}

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << "\n";
        ++failures;
    }
}

} // namespace

int run() {
    const char* artifact_path = std::getenv("NINFER_INKLING2_ARTIFACT");
    const char* pack          = std::getenv("NINFER_INKLING2_PACK");
    if (artifact_path == nullptr || pack == nullptr ||
        !std::filesystem::exists(artifact_path) ||
        !std::filesystem::exists(std::filesystem::path(pack) / "tokenizer.json")) {
        std::cout << "skipped: NINFER_INKLING2_ARTIFACT and NINFER_INKLING2_PACK are not set\n";
        return 77;
    }
    const std::filesystem::path pack_dir(pack);
    ninfer::artifact::Reader reader(artifact_path);
    const auto plan             = ink::plan_load(reader);
    const auto& resources       = plan.resources();
    const std::string stored[4] = {std::string(resources.tokenizer_json),
                                   std::string(resources.tokenizer_config_json),
                                   std::string(resources.chat_template_jinja),
                                   std::string(resources.generation_config_json)};
    const char* names[4]        = {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                                   "generation_config.json"};
    for (int i = 0; i < 4; ++i) {
        expect(stored[i] == read_file(pack_dir / names[i]),
               std::string("stored ") + names[i] + " equals the pack's");
    }
    expect(resources.tokenizer != nullptr && resources.public_token_count == 200058 &&
               resources.tokenizer->default_stop_token_ids() == std::vector<int>{200006},
           "tokenizer domain and default stop token");

    const auto frontend = ink::make_frontend(
        resources, {.max_context = 4096}, ink::sampling_defaults(resources.generation_config_json));
    const auto& preset = frontend.sampling_defaults().thinking;
    expect(preset.temperature == 1.0F && preset.top_p == 1.0F && preset.top_k == 0 &&
               frontend.sampling_defaults().non_thinking.temperature == 1.0F,
           "sampling defaults from the stored generation_config.json");

    // The "user" conversation of the chat goldens, end to end through the stored template.
    const auto goldens = nlohmann::json::parse(
        read_file(std::filesystem::path(NINFER_SOURCE_DIR) / "tests" / "fixtures" / "inkling2" /
                  "chat_goldens.json"));
    const auto& user = goldens.at("cases").at(0);
    ninfer::PromptInput input;
    input.messages.push_back({.role  = ninfer::ChatRole::User,
                              .parts = {{.text = user.at("messages").at(0).at("content").get<std::string>()}}});
    const auto prompt = frontend.prepare(input);
    expect(prompt.summary().prompt_tokens == user.at("expected_ids").size() &&
               ink::PreparedPromptAccess::view(prompt).token_ids ==
                   user.at("expected_ids").get<std::vector<int>>(),
           "prompt ids of the stored template equal the transformers ids");

    // Images: one placeholder per image in the template's block, expanded to the image's cells, the
    // patches laid out for the tower; an Engine without a vision tower refuses the request.
    const std::string image_token = "<|unused_200054|>";
    const auto vision_frontend    = ink::make_frontend(
        resources, {.max_context = 4096, .image_token = image_token, .image_cells = 4096},
        ink::sampling_defaults(resources.generation_config_json));
    const auto file = std::filesystem::path(NINFER_SOURCE_DIR) / "examples" / "cli" / "media" / "natural_scene.png";
    const std::string png = read_file(file);
    ninfer::OwnedMedia media;
    media.kind  = ninfer::MediaKind::Image;
    media.bytes.assign(png.begin(), png.end());
    ninfer::PromptInput with_image;
    with_image.messages.push_back({.role  = ninfer::ChatRole::User,
                                   .parts = {{.kind = ninfer::MessagePartKind::Media, .media = media},
                                             {.text = "What is in the picture?"}}});
    const auto probe = ninfer::media::decode::inspect_image(
        {reinterpret_cast<const std::uint8_t*>(png.data()), png.size()}, {});
    const auto image_plan = ink::frontend::plan_image(probe.width, probe.height, 4096);
    const auto image_prompt = vision_frontend.prepare(with_image);
    const auto& data        = ink::PreparedPromptAccess::view(image_prompt);
    const int placeholder   = resources.tokenizer->encode(image_token).at(0);
    const auto cells        = std::size_t(image_plan.cells());
    expect(image_prompt.summary().has_media && data.images.size() == 1 && data.images[0].cells == cells &&
               data.images[0].grid_w == image_plan.grid_w && data.images[0].grid_h == image_plan.grid_h &&
               data.images[0].patches != nullptr &&
               data.images[0].patches->size() == std::size_t(image_plan.grid_w) * image_plan.grid_h * 1200,
           "an image prompt carries its patches and cells");
    const std::size_t first = data.images.empty() ? 0 : data.images[0].first_token;
    expect(!data.images.empty() && first + cells <= data.token_ids.size() &&
               std::all_of(data.token_ids.begin() + std::ptrdiff_t(first),
                           data.token_ids.begin() + std::ptrdiff_t(first + cells),
                           [&](int t) { return t == placeholder; }) &&
               data.token_ids[first - 1] == resources.tokenizer->encode("<|content_image|>").at(0) &&
               data.token_ids[first + cells] == resources.tokenizer->encode("<|end_message|>").at(0),
           "the placeholder's cells sit between <|content_image|> and <|end_message|>");
    expect(std::count(data.token_ids.begin(), data.token_ids.end(), placeholder) == std::ptrdiff_t(cells),
           "no other placeholder token in the prompt");
    expect(image_prompt.preparation_stats().media_items == 1 &&
               image_prompt.preparation_stats().vision_tokens == cells,
           "image preparation statistics");
    expect(vision_frontend.count_tokens(with_image) == data.token_ids.size(),
           "count_tokens counts the image's cells");
    // The request text that spells the placeholder stays text.
    auto spelled = with_image;
    spelled.messages[0].parts[1].text = image_token;
    const auto spelled_prompt = vision_frontend.prepare(spelled);
    expect(std::count(ink::PreparedPromptAccess::view(spelled_prompt).token_ids.begin(),
                      ink::PreparedPromptAccess::view(spelled_prompt).token_ids.end(), placeholder) ==
               std::ptrdiff_t(cells),
           "a literal placeholder in request text is not an image");
    bool refused = false;
    try {
        (void)frontend.prepare(with_image);
    } catch (const ninfer::RequestError& error) {
        refused = error.kind() == ninfer::RequestErrorKind::UnsupportedParameter;
    }
    expect(refused, "an Engine without vision refuses an image");
    // A budget below the image's cells resizes it, or refuses it when asked to.
    const auto small = ink::make_frontend(
        resources, {.max_context = 4096, .image_token = image_token, .image_cells = 100},
        ink::sampling_defaults(resources.generation_config_json));
    const auto resized = small.prepare(with_image);
    expect(ink::PreparedPromptAccess::view(resized).images.at(0).cells <= 100, "an oversized image is resized");
    auto strict = with_image;
    strict.messages[0].parts[0].media.image_resize_policy = ninfer::ImageResizePolicy::RejectOversized;
    refused = false;
    try {
        (void)small.prepare(strict);
    } catch (const ninfer::RequestError& error) {
        refused = error.kind() == ninfer::RequestErrorKind::MediaBudgetExceeded;
    }
    expect(refused, "an oversized image is refused under RejectOversized");
    // The context limit applies after the cells are expanded.
    const auto tight = ink::make_frontend(
        resources, {.max_context = 64, .image_token = image_token, .image_cells = 4096},
        ink::sampling_defaults(resources.generation_config_json));
    refused = false;
    try {
        (void)tight.prepare(with_image);
    } catch (const ninfer::RequestError& error) {
        refused = error.kind() == ninfer::RequestErrorKind::ContextLengthExceeded;
    }
    expect(refused, "the context limit counts an image's cells");
    return failures == 0 ? 0 : 1;
}

int main() {
    try {
        const int code = run();
        if (code == 0) { std::cout << "artifact frontend resources ok\n"; }
        return code;
    } catch (const std::exception& error) {
        std::cerr << "uncaught: " << error.what() << '\n';
        return 2;
    }
}
