// The Inkling-2-Mini Frontend built from the frontend resources stored in the artifact. Needs
// NINFER_INKLING2_ARTIFACT (the .ninfer file) and NINFER_INKLING2_PACK (the source pack the
// artifact was converted from); without both the test is skipped. No GPU: plan_load reads the
// resources without materializing weights.
#include "artifact/reader.h"
#include "models/inkling2/frontend/frontend.h"
#include "models/inkling2/frontend/resources.h"
#include "models/inkling2/load.h"

#include <nlohmann/json.hpp>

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
