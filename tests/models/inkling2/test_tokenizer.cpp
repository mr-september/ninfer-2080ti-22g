// Inkling-2-Mini tokenizer against token ids and decodes produced by the HF tokenizers library on
// the official tokenizer.json. The pack directory comes from NINFER_INKLING2_PACK; without it the
// test is skipped.
#include "models/common/qwen/frontend/tokenizer.h"
#include "models/inkling2/frontend/tokenizer_spec.h"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace fe = ninfer::models::qwen::frontend;

std::string read_file(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error("cannot read " + path.string()); }
    std::stringstream contents;
    contents << stream.rdbuf();
    return contents.str();
}

std::string escape(const std::string& text) {
    std::string out;
    for (const unsigned char c : text) {
        if (c >= 0x20 && c < 0x7f) {
            out += static_cast<char>(c);
        } else {
            char buffer[8];
            std::snprintf(buffer, sizeof(buffer), "\\x%02x", c);
            out += buffer;
        }
    }
    return out;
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
    const fe::TokenizerResources resources{tokenizer_json, tokenizer_cfg, generation_json};

    int failures = 0;

    // The Qwen pipeline must refuse this tokenizer.json rather than tokenize it differently.
    try {
        const fe::Tokenizer wrong(resources);
        std::cerr << "FAIL: the Qwen spec accepted the Inkling tokenizer.json\n";
        ++failures;
    } catch (const std::invalid_argument&) {
    }

    const fe::Tokenizer tokenizer(resources, ninfer::models::inkling2::frontend::tokenizer_spec());
    if (tokenizer.default_stop_token_ids() != std::vector<int>{200006}) {
        std::cerr << "FAIL: default stop token is not <|content_model_end_sampling|>\n";
        ++failures;
    }
    if (!tokenizer.has_exact_token_domain(200058)) {
        std::cerr << "FAIL: token domain is not the 200058 contiguous ids\n";
        ++failures;
    }

    const auto goldens = nlohmann::json::parse(
        read_file(std::filesystem::path(NINFER_SOURCE_DIR) / "tests" / "fixtures" / "inkling2" /
                  "tokenizer_goldens.json"));
    std::size_t checked = 0;
    for (const auto& [group, rows] : goldens.at("groups").items()) {
        int group_failures = 0;
        for (const auto& row : rows) {
            const std::string text         = row.at("text").get<std::string>();
            const std::vector<int> ids     = row.at("ids").get<std::vector<int>>();
            const std::string skip_decoded = row.value("decoded_skip", text);
            ++checked;
            try {
                const std::vector<int> actual = tokenizer.encode(text);
                if (actual != ids) {
                    std::cerr << "FAIL [" << group << "] encode: " << escape(text).substr(0, 80)
                              << "\n";
                    ++group_failures;
                    continue;
                }
                if (tokenizer.decode(ids) != text ||
                    tokenizer.decode(ids, {.skip_special_tokens = true}) != skip_decoded) {
                    std::cerr << "FAIL [" << group << "] decode: " << escape(text).substr(0, 80)
                              << "\n";
                    ++group_failures;
                }
            } catch (const std::exception& error) {
                std::cerr << "FAIL [" << group << "] threw " << error.what() << ": "
                          << escape(text).substr(0, 80) << "\n";
                ++group_failures;
            }
        }
        failures += group_failures;
    }
    std::cout << checked << " golden texts, " << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}
