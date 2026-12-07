#include "core/qtype.h"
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

namespace ninfer::models::inkling2::loading {

ComponentBinder drafter_binder(const Config& config, const DSparkConfig& dspark) {
    return [config, dspark](Bindings& b) {
        const auto h = std::uint64_t(config.hidden_size);
        (void)b.parameter("text/token_embedding", {config.vocab_size, h});
        (void)b.direct("text/embedding_norm", {h}, QType::FP32);
        (void)b.parameter("text/output_head", {config.vocab_size, h}, {"text/final_hidden"});
        (void)bind_dspark(b, config, dspark);
    };
}

ComponentTail drafter_tail(const Config& config) {
    const std::size_t hidden = config.hidden_size;
    return [hidden](const std::string& name, QType format) -> std::size_t {
        if (!is_gguf(format)) { return 0; }
        std::size_t tail = kGgufRowTailBytes;
        if (name == "text/output_head") {
            // The head's rows are not a whole number of 128-row tiles: the matrix kernel's last tile
            // reads up to 127 rows past the object.
            const auto block = gguf_block_shape(format);
            tail += 127 * (hidden / block.elements) * block.bytes;
        }
        return tail;
    };
}

} // namespace ninfer::models::inkling2::loading
