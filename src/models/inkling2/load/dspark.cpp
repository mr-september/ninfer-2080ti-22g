#include "models/inkling2/load/bindings.h"

namespace ninfer::models::inkling2::loading {

DSparkWeights bind_dspark(Bindings& b, const Config& cfg, const DSparkConfig& dc) {
    const auto h     = std::uint64_t(cfg.hidden_size);
    const auto rank  = std::uint64_t(dc.markov_rank);
    const auto dq    = std::uint64_t(dc.num_attention_heads) * dc.head_dim;
    const auto dkv   = std::uint64_t(dc.num_key_value_heads) * dc.head_dim;
    const auto width = std::uint64_t(dc.intermediate_size);

    DSparkWeights w;
    w.fuse            = b.direct("dspark/fuse",
                                 {std::uint64_t(dc.num_hidden_layers) + 1, dc.target_visits.size()},
                                 QType::FP32);
    w.context_norm    = b.direct("dspark/context_norm", {h}, QType::FP32);
    w.final_norm      = b.direct("dspark/final_norm", {h}, QType::FP32);
    w.mask_embedding  = b.direct("dspark/mask_embedding", {h}, QType::FP32);
    w.markov_embed    = b.direct("dspark/markov_embed", {cfg.unpadded_vocab_size, rank}, QType::BF16);
    w.joint           = b.direct("dspark/joint", {3 * rank, 2 * rank + 2 * h}, QType::FP32);
    w.joint_bias      = b.direct("dspark/joint_bias", {3 * rank}, QType::FP32);
    w.hidden_out      = b.direct("dspark/hidden_out", {h, rank}, QType::FP32);
    w.hidden_out_bias = b.direct("dspark/hidden_out_bias", {h}, QType::FP32);
    for (std::uint32_t i = 0; i < dc.num_hidden_layers; ++i) {
        const auto p = "dspark/layers/" + std::to_string(i) + "/";
        const auto a = p + "attention/";
        DSparkLayerWeights l;
        l.context_norm      = b.direct(p + "context_norm", {h}, QType::FP32);
        l.attention_norm    = b.direct(p + "attention_norm", {h}, QType::FP32);
        l.ffn_norm          = b.direct(p + "ffn_norm", {h}, QType::FP32);
        l.query             = b.parameter(a + "query", {dq, h}, {p + "attention_input"});
        l.key               = b.parameter(a + "key", {dkv, h}, {p + "attention_input"});
        l.value             = b.parameter(a + "value", {dkv, h}, {p + "attention_input"});
        l.output            = b.parameter(a + "output", {h, dq}, {a + "output_input"});
        l.context_key       = b.parameter(a + "context_key", {dkv, h}, {p + "context_input"});
        l.context_value     = b.parameter(a + "context_value", {dkv, h}, {p + "context_input"});
        l.query_norm        = b.direct(a + "query_norm", {dc.head_dim}, QType::FP32);
        l.key_norm          = b.direct(a + "key_norm", {dc.head_dim}, QType::FP32);
        l.context_key_norm  = b.direct(a + "context_key_norm", {dc.head_dim}, QType::FP32);
        l.gate              = b.parameter(p + "mlp/gate", {width, h}, {p + "mlp_input"});
        l.up                = b.parameter(p + "mlp/up", {width, h}, {p + "mlp_input"});
        l.down              = b.parameter(p + "mlp/down", {h, width}, {p + "mlp_product"});
        w.layers.push_back(l);
    }
    return w;
}

} // namespace ninfer::models::inkling2::loading
