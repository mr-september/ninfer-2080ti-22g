// The DSpark drafter: construction over the artifact's `dspark` objects, the workspace plan, the
// context injection of a call's taps and the draft block. Moved out of the executor unchanged in
// arithmetic and launch order (port/m7/multi-device.md, step 1).
#include "models/inkling2/execution/drafter.h"

#include "core/tensor.h"
#include "ninfer/ops/embedding.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::inkling2::execution {

namespace {

constexpr int kSparkSplits = 4;   // a drafter sliding layer's key splits (donor)

[[nodiscard]] std::size_t draft_cache_elems(const Config& cfg, std::uint32_t max_context) {
    std::size_t elems = 0;
    for (std::size_t l = 0; l < cfg.dspark->num_hidden_layers; ++l) {
        elems += 2 * std::size_t(cfg.dspark->num_key_value_heads) *
                 draft_slots(*cfg.dspark, l, max_context) * kHead;
    }
    return elems;
}

// The recurrent head's context rows: kHistory FP32 rows of the last positions.
[[nodiscard]] std::size_t draft_context_floats(const Config& cfg) {
    return std::size_t(kHistory) * cfg.hidden_size;
}

} // namespace

int draft_slots(const DSparkConfig& dc, std::size_t layer, std::uint32_t max_context) {
    return dc.full_attention[layer] ? int(max_context)
                                    : int(round_up(dc.sliding_window + kHistory, 16));
}

// ---- DraftSession --------------------------------------------------------------------------

DraftSession::DraftSession(const Config& cfg, Device device, std::uint32_t max_context) {
    const DSparkConfig& dc = *cfg.dspark;
    kv_       = DeviceBuffer(device, draft_cache_elems(cfg, max_context) * sizeof(__half));
    contexts_ = DeviceBuffer(device, draft_context_floats(cfg) * sizeof(float));
    cudaMemset(kv_.data(), 0, kv_.size());
    cudaMemset(contexts_.data(), 0, contexts_.size());
    auto* cache = static_cast<__half*>(kv_.data());
    for (std::size_t l = 0; l < dc.num_hidden_layers; ++l) {
        const int slots = draft_slots(dc, l, max_context);
        const std::size_t plane = std::size_t(dc.num_key_value_heads) * slots * kHead;
        k_.push_back(cache);
        v_.push_back(cache + plane);
        ring_.push_back(dc.full_attention[l] ? 0 : slots);
        head_stride_.push_back(std::int64_t(slots) * kHead);
        cache += 2 * plane;
    }
}

std::size_t DraftSession::bytes_for(const Config& cfg, std::uint32_t max_context) {
    return draft_cache_elems(cfg, max_context) * sizeof(__half) +
           draft_context_floats(cfg) * sizeof(float);
}

void DraftSession::reset(cudaStream_t stream) {
    for (DeviceBuffer* buffer : {&kv_, &contexts_}) {
        if (buffer->size() != 0) { cudaMemsetAsync(buffer->data(), 0, buffer->size(), stream); }
    }
}

// ---- Drafter -------------------------------------------------------------------------------

Drafter::Drafter(const Config& cfg, const WeightTable& weights, DrafterTarget target,
                 DrafterRuntime run)
    : cfg_(&cfg), dc_(&*cfg.dspark), target_(std::move(target)), run_(run) {
    const DSparkConfig& dc = *dc_;
    if (int(dc.num_key_value_heads) != target_.kv_heads || int(dc.head_dim) != target_.head_dim ||
        int(dc.num_attention_heads) != target_.q_heads ||
        dc.target_visits.size() > std::size_t(kern::kMaxSparkTaps) ||
        dc.num_hidden_layers + 1 > std::uint32_t(kern::kMaxSparkMixes) ||
        dc.block_size > kVerifyRows) {
        throw std::invalid_argument(
            "inkling2: a drafter geometry outside the target's caches and kernels");
    }
    block_ = int(dc.block_size);
    taps_  = int(dc.target_visits.size());
    tap_after_.assign(target_.visits, -1);
    for (int j = 0; j + 1 < taps_; ++j) {
        const std::uint32_t v = dc.target_visits[std::size_t(j)];
        // A visit's input is the state the visit before it leaves, unless the visit restarts the
        // core from the prelude's output.
        if (v == 0 || v >= target_.visits || target_.visit_restarts[v]) {
            throw std::invalid_argument("inkling2: a drafter tap outside the implemented visits");
        }
        tap_after_[v - 1] = j;
    }
    fuse_            = weights.f32("dspark/fuse");
    context_norm_    = weights.f32("dspark/context_norm");
    final_norm_      = weights.f32("dspark/final_norm");
    mask_embedding_  = weights.f32("dspark/mask_embedding");
    joint_           = weights.f32("dspark/joint");
    joint_bias_      = weights.f32("dspark/joint_bias");
    hidden_out_      = weights.f32("dspark/hidden_out");
    hidden_out_bias_ = weights.f32("dspark/hidden_out_bias");
    const Tensor embed = parameter_tensor(weights.find("dspark/markov_embed"));
    if (embed.dtype != DType::BF16) {
        throw std::invalid_argument("inkling2: the drafter's Markov embedding must be BF16");
    }
    markov_embed_ = static_cast<const __nv_bfloat16*>(embed.data);
    for (std::uint32_t i = 0; i < dc.num_hidden_layers; ++i) {
        const std::string p = "dspark/layers/" + std::to_string(i) + "/", a = p + "attention/";
        Layer l;
        l.query         = weights.mat(a + "query");
        l.key           = weights.mat(a + "key");
        l.value         = weights.mat(a + "value");
        l.output        = weights.mat(a + "output");
        l.context_key   = weights.mat(a + "context_key");
        l.context_value = weights.mat(a + "context_value");
        l.gate          = weights.mat(p + "mlp/gate");
        l.up            = weights.mat(p + "mlp/up");
        l.down          = weights.mat(p + "mlp/down");
        l.context_norm     = weights.f32(p + "context_norm");
        l.attention_norm   = weights.f32(p + "attention_norm");
        l.ffn_norm         = weights.f32(p + "ffn_norm");
        l.query_norm       = weights.f32(a + "query_norm");
        l.key_norm         = weights.f32(a + "key_norm");
        l.context_key_norm = weights.f32(a + "context_key_norm");
        l.full             = dc.full_attention[i];
        layers_.push_back(std::move(l));
    }
    const std::size_t rank = dc.markov_rank;
    const Device dev       = run_.dev;
    table_m_    = DeviceBuffer(dev, std::size_t(target_.unpadded) * rank * 2);
    table_c_    = DeviceBuffer(dev, std::size_t(target_.unpadded) * 4);
    stage_      = DeviceBuffer(dev, std::size_t(3) * block_ * 4);
    state_      = DeviceBuffer(dev, rank * 4);
    prev_       = DeviceBuffer(dev, 4);
    drafts_     = DeviceBuffer(dev, std::size_t(block_) * 4);
    confidence_ = DeviceBuffer(dev, std::size_t(block_) * 4);
    host_.resize(std::size_t(3) * block_);
    for (DeviceBuffer* b : {&table_m_, &table_c_, &stage_, &state_, &prev_, &drafts_, &confidence_}) {
        cudaMemset(b->data(), 0, b->size());
    }
}

std::size_t drafter_workspace_bytes(const Config& cfg, std::size_t rows, int splits_full) {
    const DSparkConfig& dc = *cfg.dspark;
    const std::size_t T = rows, hidden = std::size_t(cfg.hidden_size), plane = T * hidden;
    const int q_heads = int(cfg.num_attention_heads);
    const std::size_t kvd = std::size_t(cfg.num_key_value_heads) * std::size_t(cfg.head_dim);
    const int unpadded = int(cfg.unpadded_vocab_size);
    std::size_t sum    = 0;
    const auto add     = [&](std::size_t bytes) { sum += round_up(bytes, 256) + 256; };
    // a call's drafter injection: the stored taps, the context mixes, their K/V rows
    const std::size_t taps = dc.target_visits.size(), layer_count = dc.num_hidden_layers;
    add((taps - 1) * plane * 4);
    add(layer_count * plane * 2);
    add(T * 2 * kvd * 4);
    // a draft block's pass over b rows
    const std::size_t b = std::size_t(dc.block_size), dq = std::size_t(q_heads) * cfg.head_dim,
                      w = dc.intermediate_size;
    add(b * hidden * 4); add(ops::gguf::vector_activation_bytes(int(hidden), int(b)));
    add(b * dq * 4); add(b * 2 * kvd * 4); add(ops::gguf::vector_activation_bytes(int(dq), int(b)));
    add(b * hidden * 4); add(b * 2 * w * 4); add(b * w * 2);
    add(ops::gguf::vector_activation_bytes(int(w), int(b)));
    add(kern::attention_workspace_floats(int(b), q_heads, std::max(splits_full, kSparkSplits)) * 4);
    add(b * hidden * 4); add(b * unpadded * 4);
    add(ops::gguf::vector_activation_bytes(int(hidden), int(b) - 1));
    add(kern::spark_step_floats(unpadded) * 4);
    add(hidden * 2);
    return sum;
}

std::size_t drafter_projection_estimate(const Config& cfg, std::size_t rows) {
    // The context key and value products of a layer share one activation; the matrices are the
    // converter's drafter tier (Q8_0 by default), whose activation form this sizes.
    const std::int32_t kvd = std::int32_t(cfg.num_key_value_heads * cfg.head_dim);
    const std::vector<ops::detail::GgufShape> shapes(
        2, ops::detail::GgufShape{QType::GGUF_Q8_0, kvd, std::int32_t(cfg.hidden_size)});
    return ops::detail::gguf_project_workspace_bytes(shapes, 1, int(rows));
}

std::size_t Drafter::workspace_bytes(std::size_t rows) const {
    return drafter_workspace_bytes(*cfg_, rows, target_.splits_full);
}

std::size_t Drafter::projection_bytes(std::size_t rows) const {
    std::size_t project = 0;
    const auto shape = [](const Mat& m) {
        return ops::detail::GgufShape{m.block.qtype, m.block.n, m.block.k};
    };
    for (const Layer& l : layers_) {
        const std::vector<ops::detail::GgufShape> v{shape(l.context_key), shape(l.context_value)};
        project = std::max(project, ops::detail::gguf_project_workspace_bytes(v, 1, int(rows)));
    }
    return project;
}

void Drafter::attach(DeviceArena& workspace) {
    ws_ = &workspace;
    fold_head_into_table();
}

float* Drafter::ws_f32(std::size_t n) { return static_cast<float*>(ws_->alloc_bytes(n * 4).data); }

__nv_bfloat16* Drafter::ws_bf16(std::size_t n) {
    return static_cast<__nv_bfloat16*>(ws_->alloc_bytes(n * 2).data);
}

void Drafter::vector_f32(const Mat& m, const void* xq, int columns, float* out, int column_stride,
                         int row, int rows) {
    vector_product_f32(m, xq, columns, out, column_stride, run_.stream, row, rows);
}

// Convert one bf16 row (k wide) into f32 at out (row distance out_stride).
void Drafter::row_to_f32(const void* bf, int k, float* out, std::int64_t out_stride) {
    kern::bf16_rows_f32(static_cast<const __nv_bfloat16*>(bf), k, run_.identity, 1, out, out_stride,
                        run_.stream);
}

// The head's products of the recurrent correction, once: M = head hidden_out and c = head
// hidden_out_bias, from the head's rows decoded to FP32, in chunks of 1024 rows through
// transient buffers.
void Drafter::fold_head_into_table() {
    const int rank = int(dc_->markov_rank), cols = rank + 1, chunk = 1024;
    const int hidden = target_.hidden, unpadded = target_.unpadded;
    const Mat& head_mat      = *target_.head_mat;
    const cudaStream_t stream = run_.stream;
    const Device dev          = run_.dev;
    DeviceBuffer inputs(dev, std::size_t(cols) * hidden * 4), ids(dev, std::size_t(chunk) * 4),
        rows(dev, std::size_t(chunk) * hidden * 4), out(dev, std::size_t(chunk) * cols * 4);
    kern::spark_head_inputs(hidden_out_, hidden_out_bias_, hidden, rank,
                            static_cast<float*>(inputs.data()), stream);
    std::vector<std::int32_t> host(chunk);
    for (int first = 0; first < unpadded; first += chunk) {
        const int n = std::min(chunk, unpadded - first);
        for (int i = 0; i < n; ++i) { host[i] = first + i; }
        cudaMemcpyAsync(ids.data(), host.data(), std::size_t(n) * 4, cudaMemcpyHostToDevice, stream);
        ops::gguf::dequantize_rows(ops::detail::gguf_type(head_mat.block.qtype),
                                   head_mat.block.qdata, block_row_bytes(head_mat.block),
                                   head_mat.block.k, static_cast<const std::int32_t*>(ids.data()), n,
                                   static_cast<float*>(rows.data()), hidden, stream);
        kern::gemm_f32(cols, n, hidden, static_cast<const float*>(inputs.data()),
                       static_cast<const float*>(rows.data()), static_cast<float*>(out.data()),
                       stream);
        kern::spark_table(static_cast<const float*>(out.data()), n,
                          static_cast<__nv_bfloat16*>(table_m_.data()) + std::int64_t(first) * rank,
                          static_cast<float*>(table_c_.data()) + first, stream);
        cudaStreamSynchronize(stream);  // before the host staging and the transient buffers go
    }
}

// The mixes of a call's rows [0, n): taps -> the drafter's context mixes (BF16 rows `out` or q8_1
// rows `out_q`, layer by layer) and the recurrent head's context rows, into the session.
void Drafter::mix_taps(DraftSession& session, const kern::Rows& rows, int n, const float* const* taps,
                       const float* final_tap, __nv_bfloat16* out, kern::Q8Rows out_q,
                       std::int64_t q8_stride) {
    const int layers = int(layers_.size());
    kern::SparkMixArgs ma;
    ma.rows = rows;
    for (int j = 0; j + 1 < taps_; ++j) { ma.taps[j] = taps[j]; }
    ma.taps[taps_ - 1] = final_tap;
    ma.tap_count       = taps_;
    ma.fuse            = fuse_;
    for (int l = 0; l < layers; ++l) { ma.norm[l] = layers_[l].context_norm; }
    ma.norm[layers]  = context_norm_;
    ma.context_count = layers;
    ma.hidden        = target_.hidden;
    ma.begin         = 0;
    ma.end           = n;
    ma.ring_begin    = std::max(0, n - kHistory);
    ma.eps           = dc_->rms_norm_eps;
    ma.out           = out;
    ma.out_q         = out_q;
    ma.q8_stride     = q8_stride;
    ma.ring          = static_cast<float*>(session.contexts_.data());
    ma.seq_stride    = std::int64_t(kHistory) * target_.hidden;
    ma.slots         = kHistory;
    kern::spark_mix(ma, run_.stream);
}

// Layer `l`'s context keys and values of rows [0, n) (FP32 rows `kv`, [K; V] 2 * kvd wide) normed,
// rotated and stored at the rows' positions in the session's cache.
void Drafter::store_context(DraftSession& session, std::size_t l, const kern::Rows& rows, int n,
                            float* kv) {
    const int kvd = target_.kv_heads * target_.head_dim;
    kern::SparkRotateArgs ra;
    ra.rows        = rows;
    ra.x           = kv;
    ra.stride      = 2 * kvd;
    ra.heads       = target_.kv_heads;
    ra.begin       = layers_[l].full ? 0 : std::max(0, n - int(dc_->sliding_window));
    ra.end         = n;
    ra.norm        = layers_[l].context_key_norm;
    ra.eps         = dc_->rms_norm_eps;
    ra.theta       = dc_->rope_theta;
    ra.k_cache     = session.k_[l];
    ra.v_cache     = session.v_[l];
    ra.head_stride = session.head_stride_[l];
    ra.seq_stride  = ra.head_stride * target_.kv_heads;
    ra.ring        = session.ring_[l];
    kern::spark_rotate(ra, run_.stream);
}

void Drafter::project_context(bool chunk, int n, const void* x, const Layer& l, float* kv) {
    const int kvd = target_.kv_heads * target_.head_dim, k = target_.hidden;
    if (chunk) {
        std::vector<ops::detail::GgufProduct> list;
        list.push_back(plane_product(l.context_key.block, kv, 2 * kvd, 0));
        list.push_back(plane_product(l.context_value.block, kv, 2 * kvd, kvd));
        ops::detail::gguf_project(
            Tensor(const_cast<void*>(x), run_.dev, DType::BF16, {k, n}), list, *ws_, run_.stream);
        return;
    }
    vector_f32(l.context_key, x, n, kv, 2 * kvd, 0);
    vector_f32(l.context_value, x, n, kv, 2 * kvd, kvd);
}

void Drafter::inject(DraftSession& session, const DraftInject& in) {
    const int n = in.n, layers = int(layers_.size());
    const int hidden = target_.hidden, kvd = target_.kv_heads * target_.head_dim;
    auto scope       = ws_->scope();
    const std::size_t q8_bytes = ops::gguf::vector_activation_bytes(hidden, n);
    __nv_bfloat16* xb = in.chunk ? ws_bf16(std::size_t(layers) * in.plane) : nullptr;
    auto* xq = in.chunk ? nullptr
                        : static_cast<std::uint8_t*>(ws_->alloc_bytes(std::size_t(layers) * q8_bytes).data);
    const float* rows_of_tap[kern::kMaxSparkTaps] = {};
    for (int j = 0; j + 1 < taps_; ++j) { rows_of_tap[j] = in.taps + std::size_t(j) * in.plane; }
    mix_taps(session, *in.rows, n, rows_of_tap, in.final_tap, xb,
             in.chunk ? kern::Q8Rows{} : q8_columns(xq, hidden, n),
             in.chunk ? 0 : std::int64_t(q8_bytes));
    float* kv = ws_f32(std::size_t(n) * 2 * kvd);
    for (int l = 0; l < layers; ++l) {
        const void* x = in.chunk ? static_cast<const void*>(xb + std::size_t(l) * in.plane)
                                 : static_cast<const void*>(xq + std::size_t(l) * q8_bytes);
        project_context(in.chunk, n, x, layers_[std::size_t(l)], kv);
        store_context(session, std::size_t(l), *in.rows, n, kv);
    }
}

// One draft block over the staged rows (the anchor, then masks, at the next positions): the
// drafter's layers over the context and the block (every row seeing the anchor's window and the
// whole block), the final norm, the head's products of rows 1..k, then k steps of the recurrent
// head.
void Drafter::pass(DraftSession& session, int k) {
    const DSparkConfig& dc = *dc_;
    const int hidden = target_.hidden, q_heads = target_.q_heads, kv_heads = target_.kv_heads,
              unpadded = target_.unpadded, kvd = kv_heads * target_.head_dim,
              splits_full = target_.splits_full;
    const float scale = 1.0f / std::sqrt(float(target_.head_dim));
    const cudaStream_t stream = run_.stream;
    const int b = block_, q = q_heads * target_.head_dim, w = int(dc.intermediate_size);
    const float deps = dc.rms_norm_eps;
    auto scope       = ws_->scope();
    auto* tokens     = static_cast<std::int32_t*>(stage_.data());
    auto* positions  = tokens + b;
    auto* sequences  = positions + b;
    float* h         = ws_f32(std::size_t(b) * hidden);
    {
        const Tensor ids(tokens, run_.dev, DType::I32, {1});
        __nv_bfloat16* emb_data = ws_bf16(hidden);
        Tensor emb(emb_data, run_.dev, DType::BF16, {hidden, 1});
        ops::embedding(ids, *target_.embed_table, emb, run_.view);
        row_to_f32(emb_data, hidden, h, hidden);
        kern::rms_norm(h, target_.embed_norm, hidden, 1, target_.eps, nullptr, stream, {}, h);
    }
    for (int i = 1; i < b; ++i) {
        cudaMemcpyAsync(h + std::int64_t(i) * hidden, mask_embedding_, std::size_t(hidden) * 4,
                        cudaMemcpyDeviceToDevice, stream);
    }
    kern::Rows rows;
    rows.positions = positions;
    rows.sequences = sequences;
    rows.tokens    = b;
    void* x_base          = ws_->alloc_bytes(ops::gguf::vector_activation_bytes(hidden, b)).data;
    const kern::Q8Rows x  = q8_columns(x_base, hidden, b);
    float* qv             = ws_f32(std::size_t(b) * q);
    float* kv             = ws_f32(std::size_t(b) * 2 * kvd);
    void* attn_base       = ws_->alloc_bytes(ops::gguf::vector_activation_bytes(q, b)).data;
    const kern::Q8Rows attn = q8_columns(attn_base, q, b);
    float* y              = ws_f32(std::size_t(b) * hidden);
    float* gu             = ws_f32(std::size_t(b) * 2 * w);
    __nv_bfloat16* mid    = ws_bf16(std::size_t(b) * w);
    void* act             = ws_->alloc_bytes(ops::gguf::vector_activation_bytes(w, b)).data;
    float* partial        = ws_f32(kern::attention_workspace_floats(
        b, q_heads, std::max(splits_full, kSparkSplits)));
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        const Layer& sl = layers_[l];
        kern::rms_norm(h, sl.attention_norm, hidden, b, deps, nullptr, stream, x);
        vector_f32(sl.query, x_base, b, qv, q);
        vector_f32(sl.key, x_base, b, kv, 2 * kvd, 0);
        vector_f32(sl.value, x_base, b, kv, 2 * kvd, kvd);
        kern::SparkRotateArgs ra;
        ra.rows   = rows;
        ra.x      = qv;
        ra.stride = q;
        ra.heads  = q_heads;
        ra.end    = b;
        ra.norm   = sl.query_norm;
        ra.eps    = deps;
        ra.theta  = dc.rope_theta;
        kern::spark_rotate(ra, stream);
        ra.x           = kv;
        ra.stride      = 2 * kvd;
        ra.heads       = kv_heads;
        ra.norm        = sl.key_norm;
        ra.k_cache     = session.k_[l];
        ra.v_cache     = session.v_[l];
        ra.head_stride = session.head_stride_[l];
        ra.seq_stride  = ra.head_stride * kv_heads;
        ra.ring        = session.ring_[l];
        kern::spark_rotate(ra, stream);
        kern::AttentionArgs aa;
        aa.rows        = rows;
        aa.q           = qv;
        aa.k_cache     = session.k_[l];
        aa.v_cache     = session.v_[l];
        aa.head_stride = session.head_stride_[l];
        aa.seq_stride  = aa.head_stride * kv_heads;
        aa.ring        = session.ring_[l];
        aa.window      = sl.full ? 0 : int(dc.sliding_window) + b;
        aa.query_heads = q_heads;
        aa.kv_heads    = kv_heads;
        aa.scale       = scale;
        aa.splits      = sl.full ? splits_full : kSparkSplits;
        aa.uniform     = true;
        aa.partial     = partial;
        aa.out_q       = attn;
        kern::attention(aa, stream);
        vector_f32(sl.output, attn_base, b, y, hidden);
        kern::add_rows(h, y, hidden, hidden, b, stream);
        kern::rms_norm(h, sl.ffn_norm, hidden, b, deps, nullptr, stream, x);
        vector_f32(sl.gate, x_base, b, gu, 2 * w, 0);
        vector_f32(sl.up, x_base, b, gu, 2 * w, w);
        kern::silu_mul(gu, w, b, mid, stream);
        ops::gguf::quantize_vector_activation(mid, w, b, nullptr, act, stream);
        vector_f32(sl.down, act, b, y, hidden);
        kern::add_rows(h, y, hidden, hidden, b, stream);
    }
    float* final_rows = ws_f32(std::size_t(b) * hidden);
    kern::rms_norm(h, final_norm_, hidden, b, deps, nullptr, stream, {}, final_rows);
    // The head's products of the rows the k steps read (1..k), into their rows of `base`.
    float* base        = ws_f32(std::size_t(b) * unpadded);
    void* head_in_base = ws_->alloc_bytes(ops::gguf::vector_activation_bytes(hidden, b - 1)).data;
    kern::rms_norm(h + hidden, final_norm_, hidden, k, deps, nullptr, stream,
                   q8_columns(head_in_base, hidden, k));
    vector_f32(*target_.head_mat, head_in_base, k, base + unpadded, unpadded, 0, unpadded);
    float* scratch = ws_f32(kern::spark_step_floats(unpadded));
    cudaMemsetAsync(state_.data(), 0, state_.size(), stream);
    cudaMemcpyAsync(prev_.data(), tokens, 4, cudaMemcpyDeviceToDevice, stream);
    kern::SparkStepArgs sa;
    sa.weight       = joint_;
    sa.bias         = joint_bias_;
    sa.embed        = markov_embed_;
    sa.hidden       = final_rows;
    sa.ring         = static_cast<const float*>(session.contexts_.data());
    sa.seq_stride   = std::int64_t(kHistory) * hidden;
    sa.slots        = kHistory;
    sa.positions    = positions;
    sa.sequences    = sequences;
    sa.base         = base;
    sa.vocab_stride = unpadded;
    sa.m            = static_cast<const __nv_bfloat16*>(table_m_.data());
    sa.c            = static_cast<const float*>(table_c_.data());
    sa.vocab        = unpadded;
    sa.hidden_size  = hidden;
    sa.cap          = target_.softcap;
    sa.state        = static_cast<float*>(state_.data());
    sa.prev         = static_cast<std::int32_t*>(prev_.data());
    sa.drafts       = static_cast<std::int32_t*>(drafts_.data());
    sa.confidence   = static_cast<float*>(confidence_.data());
    sa.joint        = scratch;
    sa.logits       = scratch + 3 * dc.markov_rank;
    sa.partials     = sa.logits + unpadded;
    for (int i = 1; i <= k; ++i) {
        sa.row = i;
        kern::spark_step(sa, stream);
    }
}

void Drafter::draft(DraftSession& session, std::int32_t anchor, std::uint32_t first,
                    std::span<std::int32_t> drafts, std::span<float> confidence) {
    const int b = block_, k = int(drafts.size());
    if (k < 1 || k > b - 1 || confidence.size() != drafts.size()) {
        throw std::invalid_argument("inkling2 draft: 1 to block - 1 drafts and their confidences");
    }
    if (anchor < 0 || anchor >= target_.unpadded) {
        throw std::invalid_argument("inkling2 draft: the anchor is outside the vocabulary");
    }
    if (first == 0 || first + std::uint32_t(b) > target_.max_context) {
        throw std::invalid_argument(
            "inkling2 draft: a block needs a committed token before it and room in the context");
    }
    for (int i = 0; i < b; ++i) {
        host_[std::size_t(i)]         = i == 0 ? anchor : 0;
        host_[std::size_t(b + i)]     = std::int32_t(first) + i;
        host_[std::size_t(2 * b + i)] = 0;
    }
    cudaMemcpyAsync(stage_.data(), host_.data(), host_.size() * 4, cudaMemcpyHostToDevice,
                    run_.stream);
    pass(session, k);
    cudaMemcpyAsync(drafts.data(), drafts_.data(), std::size_t(k) * 4, cudaMemcpyDeviceToHost,
                    run_.stream);
    cudaMemcpyAsync(confidence.data(), confidence_.data(), std::size_t(k) * 4,
                    cudaMemcpyDeviceToHost, run_.stream);
    const cudaError_t error = cudaStreamSynchronize(run_.stream);
    if (error != cudaSuccess) {
        (void)cudaGetLastError();
        std::string label = "device " + std::to_string(run_.dev.index());
        try {
            const DeviceDescription d = describe_device(run_.dev.index(), "device");
            label += " (" + d.name + ", " + d.pci_bus_id + ")";
        } catch (const std::exception&) {}
        throw std::runtime_error("the DSpark drafter failed on " + label + ": " +
                                 cudaGetErrorName(error) + ": " + cudaGetErrorString(error));
    }
}

} // namespace ninfer::models::inkling2::execution
