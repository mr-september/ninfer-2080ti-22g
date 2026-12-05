#pragma once

#include "models/registry.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::artifact {
struct Directory;
}

namespace ninfer::models::inkling2 {

// Learned relative attention over the last `relative_extent` positions (no RoPE).
struct AttentionConfig {
    std::uint32_t relative_taps   = 0;  // learned bias taps per head
    std::uint32_t relative_extent = 0;  // positions covered by the relative bias
    float qk_clip                 = 0;  // abs clip on post-norm Q/K
    float relative_clip           = 0;  // clip on the relative-bias table lookup
    float log_scale_floor         = 0;  // distance-log scaling floor
    float log_scale_alpha         = 0;  // distance-log scaling blend
};

// Shared-weight loop: layers [start, end) run `count` passes with rank-`controller_rank`
// cross-pass gates. Visits per token = (end - start) * (count - 1) + (L - (end - start)).
struct LoopConfig {
    std::uint32_t start           = 0;
    std::uint32_t end             = 0;  // exclusive
    std::uint32_t count           = 0;  // passes per looped layer
    std::uint32_t controller_rank = 0;

    [[nodiscard]] std::uint32_t visits_per_layer(std::uint32_t layer,
                                                 std::uint32_t layers) const noexcept {
        if (layer >= start && layer < end) return count;
        return 1;
    }

    [[nodiscard]] std::uint64_t visits_per_token(std::uint32_t layers) const noexcept {
        std::uint64_t total = 0;
        for (std::uint32_t layer = 0; layer < layers; ++layer) total += visits_per_layer(layer, layers);
        return total;
    }

    [[nodiscard]] bool loops(std::uint32_t layer) const noexcept {
        return layer >= start && layer < end;
    }
};

// Sigmoid top-k sparse MoE with SitU activations and softcapped router weights.
struct MoeConfig {
    std::uint32_t num_experts         = 0;
    std::uint32_t num_experts_per_tok = 0;
    std::uint32_t intermediate_size   = 0;
    float router_scale                = 0;
    float situ_beta                   = 0;
    float situ_linear_beta            = 0;
};

// The release's DSpark drafter (component `dspark`): `num_hidden_layers` non-causal blocks over a block
// of `block_size` rows (the anchor, then mask rows), each projecting the target's tapped hidden states
// into its own keys and values, then a recurrent Markov head of rank `markov_rank` that corrects the
// target head's logits draft by draft. `target_visits` are the visits whose input it taps; the last
// is the visit count: the final hidden state, after every visit.
struct DSparkConfig {
    std::uint32_t num_hidden_layers   = 0;
    std::uint32_t num_attention_heads = 0;
    std::uint32_t num_key_value_heads = 0;
    std::uint32_t head_dim            = 0;
    std::uint32_t intermediate_size   = 0;
    std::uint32_t block_size          = 0;
    std::uint32_t markov_rank         = 0;
    std::uint32_t sliding_window      = 0;
    float rope_theta                  = 0;
    float rms_norm_eps                = 0;
    std::vector<bool> full_attention;
    std::vector<std::uint32_t> target_visits;
};

// The release's vision tower (component `vision`): a ViT over 20 x 20 patches with a class row, learned
// position rows of a posemb_grid x posemb_grid grid (resized to each image), 2D-rotated heads and
// layer scales, then 2 x 2 patch merging and a two-matrix GELU projector to the text width. An image
// is at most max_image_tokens merged cells (larger images are resized to fit).
struct VisionConfig {
    std::uint32_t hidden_size         = 0;
    std::uint32_t num_hidden_layers   = 0;
    std::uint32_t num_attention_heads = 0;
    std::uint32_t intermediate_size   = 0;
    std::uint32_t patch_size          = 0;
    std::uint32_t merge_size          = 0;
    std::uint32_t projection_hidden   = 0;
    std::uint32_t posemb_grid         = 0;
    std::uint32_t text_hidden_size    = 0;
    std::uint32_t max_image_tokens    = 0;
    float layer_norm_eps              = 0;
    float rope_theta                  = 0;
    std::string image_token;          // the placeholder the chat template writes for an image

    [[nodiscard]] std::uint32_t head_dim() const noexcept { return hidden_size / num_attention_heads; }
    [[nodiscard]] std::uint64_t patch_features() const noexcept {
        return std::uint64_t(3) * patch_size * patch_size;
    }
    [[nodiscard]] std::uint64_t merged_features() const noexcept {
        return std::uint64_t(hidden_size) * merge_size * merge_size;
    }
};

struct Config {
    Architecture architecture = Architecture::Inkling2;
    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0;
    std::uint32_t unpadded_vocab_size     = 0;   // the rows the head scores; default = vocab_size
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    std::uint32_t num_attention_heads     = 0;
    std::uint32_t num_key_value_heads     = 0;
    std::uint32_t head_dim                = 0;
    std::uint32_t sliding_window          = 0;   // local layers attend to the last N tokens
    std::uint32_t conv_taps               = 0;   // causal conv kernel size (K/V, attn-out, FFN-out)
    std::uint32_t attn_res_block_size     = 0;   // block attention-residual mix period
    std::uint32_t eos_token_id            = 0;
    float rms_norm_eps              = 0;
    float final_logit_softcapping   = 0;

    // Per-layer mixer: true = full attention, false = sliding-window local attention.
    std::vector<bool> full_attention_layer;

    AttentionConfig attention;
    LoopConfig loop;
    MoeConfig moe;

    // Set when the model loads with the DSpark drafter (LoadOptions::speculative).
    std::optional<DSparkConfig> dspark;

    // Set when the model loads with the vision tower (LoadOptions::vision).
    std::optional<VisionConfig> vision;

    [[nodiscard]] std::uint64_t query_width() const noexcept {
        return std::uint64_t(num_attention_heads) * head_dim;
    }
    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(num_key_value_heads) * head_dim;
    }
    [[nodiscard]] bool is_full_attention(std::uint32_t layer) const noexcept {
        return layer < num_hidden_layers && full_attention_layer[layer];
    }
};

// Reads components.text.config from an artifact directory written by tools/convert (inkling2 recipe).
[[nodiscard]] Config config_from_directory(const artifact::Directory&);

// Reads components.vision.config against the text config; throws ArtifactError for a geometry the
// tower's kernels do not implement.
[[nodiscard]] VisionConfig vision_config_from_directory(const artifact::Directory&,
                                                        const Config& text);

// Reads components.dspark.config against the text config; throws ArtifactError for a geometry the
// drafter kernels do not implement.
[[nodiscard]] DSparkConfig dspark_config_from_directory(const artifact::Directory&,
                                                        const Config& text);

} // namespace ninfer::models::inkling2
