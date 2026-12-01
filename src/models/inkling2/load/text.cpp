#include "models/inkling2/load/bindings.h"

namespace ninfer::models::inkling2::loading {

namespace {

constexpr QType kDirect = QType::FP32;  // converter stores norms/clips/biases/convs as fp32

} // namespace

AttentionLayerWeights bind_layer(Bindings& b, const Config& cfg, std::uint32_t index) {
    auto&& c_ = cfg; auto& c = c_;
    const auto p    = "text/layers/" + std::to_string(index) + "/";
    const auto h    = std::uint64_t(c.hidden_size);
    const auto q    = c.query_width();
    const auto k    = c.key_width();
    const auto& moe = cfg.moe;
    const auto mix  = p + "mixer_input";
    const auto ffn  = p + "ffn_input";

    AttentionLayerWeights w;
    const auto direct = [&](const std::string& name, artifact::Shape shape) {
        return b.binder.contains(name) ? b.direct(name, shape, kDirect) : WeightId{};
    };
    const auto matrix = [&](const std::string& name, artifact::Shape shape, std::string input) {
        // `name` is relative to the layer path; the contains() check must use the full id.
        return b.binder.contains(p + name)
                   ? b.parameter(p + name, shape, {std::move(input)})
                   : WeightId{};
    };

    w.input_norm       = direct(p + "input_norm", {h});
    // Full-attention layers store residual_query pre-tiled to [3][hidden] with three
    // DISTINCT mix rows (measured on weight/000170, 2026-11-25); sliding layers one row.
    const bool full = c.full_attention_layer.at(index);
    w.residual_query = full ? direct(p + "residual_query", {std::uint64_t(3), h})
                            : direct(p + "residual_query", {h});
    w.query            = matrix("attention/query", {q, h}, mix);
    w.key              = matrix("attention/key", {k, h}, mix);
    w.value            = matrix("attention/value", {k, h}, mix);
    w.gate             = matrix("attention/gate", {q, h}, mix);
    w.output           = matrix("attention/output", {h, q}, p + "attention/gated_output");
    w.query_input_norm = direct(p + "attention/query_input_norm", {h});
    w.key_input_norm   = direct(p + "attention/key_input_norm", {h});
    w.value_input_norm = direct(p + "attention/value_input_norm", {h});
    w.query_clip       = direct(p + "attention/query_clip", {c.num_attention_heads, c.head_dim});
    w.relative_clip    = direct(p + "attention/relative_clip",
                                {c.num_attention_heads, cfg.attention.relative_taps});
    w.relative_bias =
        direct(p + "attention/relative_bias", {k, cfg.attention.relative_taps});
    w.relative_projection =
        matrix("attention/relative_projection",
               {std::uint64_t(c.num_attention_heads) * cfg.attention.relative_taps, h}, mix);
    // v2 artifact: sink ships direct fp32 (executor gemm_f32 reads raw rows).
    w.sink_projection = direct(p + "attention/sink_projection", {c.num_attention_heads, h});
    w.key_convolution =
        direct(p + "attention/key_convolution", {k, c.conv_taps});
    w.value_convolution =
        direct(p + "attention/value_convolution", {k, c.conv_taps});
    w.post_convolution =
        direct(p + "attention/post_convolution", {h, c.conv_taps});
    // Measured: {32,2304} = kv_heads × conv_taps rows (per-KV-head tap mixing), full layers
    // only. v2 artifact stores these direct fp32 (executor gemm_f32 reads raw rows).
    const auto conv_proj_rows = c.key_width() / c.head_dim * c.conv_taps;
    w.key_convolution_projection =
        direct(p + "attention/key_convolution_projection", {conv_proj_rows, h});
    w.value_convolution_projection =
        direct(p + "attention/value_convolution_projection", {conv_proj_rows, h});

    w.post_attention_norm   = direct(p + "post_attention_norm", {h});
    w.ffn_residual_query    = direct(p + "ffn_residual_query", {h});
    w.ffn_post_convolution  = direct(p + "ffn_post_convolution", {h, c.conv_taps});

    w.moe.router      = matrix("moe/router", {moe.num_experts, h}, ffn);
    w.moe.router_bias = direct(p + "moe/router_bias", {moe.num_experts});
    w.moe.experts.reserve(moe.num_experts);
    // Donor artifacts store each layer's expert banks fused: moe/gate_up is
    // [experts x (gate rows + up rows), hidden] and moe/down is [experts x hidden,
    // intermediate], row-interleaved per expert (the donor's expert_blobs reads one
    // contiguous per-expert blob). Per-expert logical names bind as row slices of the
    // fused region; our own converter's per-expert parameters bind directly.
    const bool fused_moe = b.binder.contains(p + "moe/gate_up");
    WeightId gate_up{}, down{};
    if (fused_moe) {
        gate_up = b.parameter(p + "moe/gate_up",
                              {std::uint64_t(moe.num_experts) * 2 * moe.intermediate_size, h},
                              {ffn});
        down = b.parameter(p + "moe/down",
                           {std::uint64_t(moe.num_experts) * h, moe.intermediate_size},
                           {p + "moe/activated"});
    }
    for (std::uint32_t e = 0; e < moe.num_experts; ++e) {
        const auto ep = p + "moe/experts/" + std::to_string(e) + "/";
        if (fused_moe) {
            const auto per = 2 * moe.intermediate_size;  // fused rows per expert
            w.moe.experts.push_back(
                {b.slice(ep + "gate", {moe.intermediate_size, h}, gate_up, e * per,
                         moe.intermediate_size),
                 b.slice(ep + "up", {moe.intermediate_size, h}, gate_up,
                         e * per + moe.intermediate_size, moe.intermediate_size),
                 b.slice(ep + "down", {h, moe.intermediate_size}, down,
                         std::uint64_t(e) * h, h)});
            continue;
        }
        w.moe.experts.push_back(
            {b.parameter(ep + "gate", {moe.intermediate_size, h}, {ffn}),
             b.parameter(ep + "up", {moe.intermediate_size, h}, {ffn}),
             b.parameter(ep + "down", {h, moe.intermediate_size}, {ep + "product"})});
    }

    if (cfg.loop.loops(index)) {
        const auto rank = std::uint64_t(cfg.loop.controller_rank);
        const auto ctrl = p + "controller/";
        AttentionLayerWeights::Controller out;
        const auto cm = [&](const std::string& full_name, artifact::Shape shape,
                            std::string input) {
            return b.parameter(full_name, shape, {std::move(input)});
        };
        // Measured from the artifact `uses` table (2026-11-25): *_down reads the
        // [message; state] concatenation, which the artifact names controller_input
        // (q_down is {rank, 2h}); gains/forgets carry input controller_state;
        // message_query has NO use entry (direct GEMV on the block input).
        // Donor artifacts name the controller differently: <layer>/loop/queries is the
        // fused [4, hidden] message-query block and loop/<stream>/{gain,forget,down}
        // mirrors controller/{q,k,v,ffn}_{gain,forget,down} (measured on the donor
        // conversion manifest: fp32, identical shapes; no donor `uses` rows for these).
        const auto dloop = p + "loop/";
        const bool donor_loop = b.binder.contains(dloop + "queries");
        const std::string streams[]  = {"q", "k", "v", "ffn"};
        const std::string dstreams[] = {"query", "key", "value", "ffn"};
        out.message_query = donor_loop ? b.direct(dloop + "queries", {4, h}, kDirect)
                                       : b.direct(ctrl + "message_query", {4, h}, kDirect);
        WeightId AttentionLayerWeights::Controller::*const gains[]  = {&AttentionLayerWeights::Controller::q_gain,
                                                &AttentionLayerWeights::Controller::k_gain,
                                                &AttentionLayerWeights::Controller::v_gain,
                                                &AttentionLayerWeights::Controller::ffn_gain};
        WeightId AttentionLayerWeights::Controller::*const forgets[] = {&AttentionLayerWeights::Controller::q_forget,
                                                 &AttentionLayerWeights::Controller::k_forget,
                                                 &AttentionLayerWeights::Controller::v_forget,
                                                 &AttentionLayerWeights::Controller::ffn_forget};
        WeightId AttentionLayerWeights::Controller::*const downs[]  = {&AttentionLayerWeights::Controller::q_down,
                                                &AttentionLayerWeights::Controller::k_down,
                                                &AttentionLayerWeights::Controller::v_down,
                                                &AttentionLayerWeights::Controller::ffn_down};
        for (std::size_t s = 0; s < 4; ++s) {
            const auto cbase = donor_loop ? dloop : ctrl;
            const auto pick = [&](const char* suffix) {
                return cbase + (donor_loop ? dstreams[s] + std::string("/") + suffix
                                           : streams[s] + "_" + suffix);
            };
            out.*gains[s]   = cm(pick("gain"), {h, rank}, p + "controller_state");
            out.*forgets[s] = cm(pick("forget"), {h, rank}, p + "controller_state");
            out.*downs[s]   = cm(pick("down"), {rank, 2 * h}, p + "controller_input");
        }
        w.controller = std::move(out);
    }
    return w;
}

TextWeights bind_text(Bindings& b, const Config& cfg) {
    const auto& c = cfg;
    const auto h  = std::uint64_t(c.hidden_size);
    TextWeights w;
    w.token_embedding     = b.parameter("text/token_embedding", {c.vocab_size, h});
    w.embedding_norm      = b.direct("text/embedding_norm", {h}, kDirect);
    w.final_norm          = b.direct("text/final_norm", {h}, kDirect);
    // Same [hidden] vector, two converter names: the port artifact writes
    // text/final_residual_query; donor artifacts store it as text/output_mix
    // (from output_res_query.weight). Accept either so donor artifacts load as-is.
    w.final_residual_query = b.direct(
        b.binder.contains("text/final_residual_query") ? "text/final_residual_query"
                                                       : "text/output_mix",
        {h}, kDirect);
    w.output_head         = b.parameter("text/output_head", {c.vocab_size, h},
                                {"text/final_hidden"});
    w.layers.reserve(c.num_hidden_layers);
    for (std::uint32_t i = 0; i < c.num_hidden_layers; ++i)
        w.layers.push_back(bind_layer(b, cfg, i));
    return w;
}

} // namespace ninfer::models::inkling2::loading
