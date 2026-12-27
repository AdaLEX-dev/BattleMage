#include "runtime.h"

#include <iostream>
#include <chrono>
#include <cstring>
#include <cmath>
#include <numeric>
#include <random>

namespace battlemage {

Runtime::Runtime() = default;
Runtime::~Runtime() = default;

bool Runtime::load_model(const std::string& path) {
    model_ = std::make_unique<Model>();
    if (!model_->load_from_gguf(path)) {
        std::cerr << "Runtime: failed to load model " << path << "\n";
        model_loaded_ = false;
        return false;
    }
    model_loaded_ = true;
    std::cout << "Runtime: model loaded from " << path << "\n";
    return true;
}

bool Runtime::load_tokenizer(const std::string& path) {
    tokenizer_ = std::make_unique<Tokenizer>();
    if (!tokenizer_->load_vocab(path)) {
        std::cerr << "Runtime: failed to load tokenizer " << path << "\n";
        return false;
    }
    return true;
}

// Helper: get tensor data as float pointer (handles F32, dequantized F32)
static const float* tensor_as_f32(const Tensor* t) {
    if (!t || !t->data()) return nullptr;
    if (t->dtype() == Tensor::DType::F32) return static_cast<const float*>(t->data());
    return nullptr;
}

bool Runtime::forward(const std::vector<std::int32_t>& tokens, std::vector<float>& logits) {
    if (!model_ || !model_loaded_) return false;

    const int64_t embd_dim = model_->embedding_dim();
    const int64_t n_layers = model_->n_layers();
    const int64_t n_heads = model_->n_heads();
    const int64_t head_dim = embd_dim / n_heads;
    const int seq_len = static_cast<int>(tokens.size());

    // ---- Token embedding ----
    const auto* embd_t = model_->get_tensor("token_embd.weight");
    const float* embd = tensor_as_f32(embd_t);
    if (!embd) {
        std::cerr << "Runtime: token_embd.weight not found or not F32\n";
        return false;
    }

    // hidden: [seq_len, embd_dim]
    std::vector<float> hidden(seq_len * embd_dim, 0.0f);
    for (int i = 0; i < seq_len; ++i) {
        int tok = tokens[i];
        if (tok < 0 || tok >= static_cast<std::int32_t>(embd_t->shape()[0])) continue;
        const float* emb_row = embd + tok * embd_dim;
        for (int64_t d = 0; d < embd_dim; ++d) hidden[i * embd_dim + d] = emb_row[d];
    }

    // ---- Transformer blocks ----
    std::vector<float> tmp(embd_dim); // workspace

    for (int64_t layer = 0; layer < n_layers; ++layer) {
        // Attention input: RMS norm
        auto get_w = [&](const std::string& name) -> const float* {
            auto* t = model_->get_tensor(name);
            return t ? tensor_as_f32(t) : nullptr;
        };

        // Pre-attention RMS norm
        std::vector<float> normed(seq_len * embd_dim, 0.0f);
        const float* attn_norm_w = get_w("layers." + std::to_string(layer) + ".attention_norm.weight");
        for (int i = 0; i < seq_len; ++i) {
            CPUKernels::rms_norm_f32(&hidden[i * embd_dim], &normed[i * embd_dim],
                                     attn_norm_w ? attn_norm_w : tmp.data(),
                                     embd_dim, 1e-5f);
        }

        // Attention: QKV projections
        const float* wq = get_w("layers." + std::to_string(layer) + ".attention_wq.weight");
        const float* wk = get_w("layers." + std::to_string(layer) + ".attention_wk.weight");
        const float* wv = get_w("layers." + std::to_string(layer) + ".attention_wv.weight");
        const float* wo = get_w("layers." + std::to_string(layer) + ".attention_wo.weight");

        if (!wq || !wk || !wv || !wo) {
            std::cerr << "Runtime: attention weights missing for layer " << layer << "\n";
            return false;
        }

        std::vector<float> q(seq_len * embd_dim, 0.0f);
        std::vector<float> k(seq_len * embd_dim, 0.0f);
        std::vector<float> v(seq_len * embd_dim, 0.0f);

        for (int i = 0; i < seq_len; ++i) {
            CPUKernels::linear_f32(&normed[i * embd_dim], wq, nullptr, &q[i * embd_dim],
                                   embd_dim, embd_dim);
            CPUKernels::linear_f32(&normed[i * embd_dim], wk, nullptr, &k[i * embd_dim],
                                   embd_dim, embd_dim);
            CPUKernels::linear_f32(&normed[i * embd_dim], wv, nullptr, &v[i * embd_dim],
                                   embd_dim, embd_dim);
        }

        // RoPE on q and k
        for (int64_t h = 0; h < n_heads; ++h) {
            CPUKernels::rope_f32(&q[h * head_dim], &k[h * head_dim],
                                 head_dim, seq_len, h);
        }

        // Attention per head: output [seq_len, embd_dim]
        std::vector<float> attn_out(seq_len * embd_dim, 0.0f);
        for (int64_t h = 0; h < n_heads; ++h) {
            std::vector<float> q_head(seq_len * head_dim);
            std::vector<float> k_head(seq_len * head_dim);
            std::vector<float> v_head(seq_len * head_dim);
            std::vector<float> out_head(seq_len * head_dim);

            for (int i = 0; i < seq_len; ++i) {
                for (int64_t d = 0; d < head_dim; ++d) {
                    q_head[i * head_dim + d] = q[i * embd_dim + h * head_dim + d];
                    k_head[i * head_dim + d] = k[i * embd_dim + h * head_dim + d];
                    v_head[i * head_dim + d] = v[i * embd_dim + h * head_dim + d];
                }
            }

            CPUKernels::attention_f32(q_head.data(), k_head.data(), v_head.data(),
                                      out_head.data(), seq_len, head_dim);

            for (int i = 0; i < seq_len; ++i) {
                for (int64_t d = 0; d < head_dim; ++d) {
                    attn_out[i * embd_dim + h * head_dim + d] = out_head[i * head_dim + d];
                }
            }
        }

        // Output projection
        std::vector<float> attn_proj(seq_len * embd_dim, 0.0f);
        for (int i = 0; i < seq_len; ++i) {
            CPUKernels::linear_f32(&attn_out[i * embd_dim], wo, nullptr,
                                   &attn_proj[i * embd_dim], embd_dim, embd_dim);
        }

        // Residual: hidden = hidden + attn_proj
        for (int i = 0; i < seq_len * embd_dim; ++i) hidden[i] += attn_proj[i];

        // Pre-FFN RMS norm
        std::fill(normed.begin(), normed.end(), 0.0f);
        const float* ffn_norm_w = get_w("layers." + std::to_string(layer) + ".ffn_norm.weight");
        for (int i = 0; i < seq_len; ++i) {
            CPUKernels::rms_norm_f32(&hidden[i * embd_dim], &normed[i * embd_dim],
                                     ffn_norm_w ? ffn_norm_w : tmp.data(),
                                     embd_dim, 1e-5f);
        }

        // MLP: up -> gate -> silu -> down
        const float* w_up = get_w("layers." + std::to_string(layer) + ".feed_forward_w1.weight");
        const float* w_gate = get_w("layers." + std::to_string(layer) + ".feed_forward_w2.weight");
        const float* w_down = get_w("layers." + std::to_string(layer) + ".feed_forward_w3.weight");

        // Note: weight naming varies by model; this is a best-effort reference
        if (!w_up || !w_down) {
            // Skip MLP if weights not found - still produce output
            continue;
        }

        int64_t ffn_dim = w_up ? static_cast<int64_t>(model_->get_tensor(
            "layers." + std::to_string(layer) + ".feed_forward_w1.weight")->shape()[0]) : embd_dim * 4;

        std::vector<float> ffn_up(seq_len * ffn_dim, 0.0f);
        std::vector<float> ffn_gate(seq_len * ffn_dim, 0.0f);
        std::vector<float> ffn_act(seq_len * ffn_dim, 0.0f);
        std::vector<float> ffn_down(seq_len * embd_dim, 0.0f);

        for (int i = 0; i < seq_len; ++i) {
            CPUKernels::linear_f32(&normed[i * embd_dim], w_up, nullptr, &ffn_up[i * ffn_dim],
                                   embd_dim, ffn_dim);
            CPUKernels::linear_f32(&normed[i * embd_dim], w_gate, nullptr, &ffn_gate[i * ffn_dim],
                                   embd_dim, ffn_dim);
            // silu(gate) * up
            for (int64_t d = 0; d < ffn_dim; ++d) {
                float g = ffn_gate[i * ffn_dim + d];
                float s = g / (1.0f + std::exp(-g)); // silu
                ffn_act[i * ffn_dim + d] = s * ffn_up[i * ffn_dim + d];
            }
            CPUKernels::linear_f32(&ffn_act[i * ffn_dim], w_down, nullptr,
                                   &ffn_down[i * embd_dim], ffn_dim, embd_dim);
        }

        // Residual: hidden = hidden + ffn_down
        for (int i = 0; i < seq_len * embd_dim; ++i) hidden[i] += ffn_down[i];
    }

    // ---- Final RMS norm ----
    std::vector<float> final_normed(seq_len * embd_dim, 0.0f);
    const auto* final_norm_t = model_->get_tensor("norm.weight");
    const float* final_norm_w = tensor_as_f32(final_norm_t);
    for (int i = 0; i < seq_len; ++i) {
        CPUKernels::rms_norm_f32(&hidden[i * embd_dim], &final_normed[i * embd_dim],
                                 final_norm_w, embd_dim, 1e-5f);
    }

    // ---- LM head: logits = hidden @ embd^T (tied weights) ----
    int vocab_size = static_cast<int>(embd_t->shape()[0]);
    logits.resize(seq_len * vocab_size, 0.0f);
    for (int i = 0; i < seq_len; ++i) {
        for (int v = 0; v < vocab_size; ++v) {
            float sum = 0.0f;
            for (int64_t d = 0; d < embd_dim; ++d) {
                sum += final_normed[i * embd_dim + d] * embd[v * embd_dim + d];
            }
            logits[i * vocab_size + v] = sum;
        }
    }

    return true;
}

InferenceResponse Runtime::infer(const InferenceRequest& req) {
    InferenceResponse resp;
    auto start = std::chrono::high_resolution_clock::now();

    if (!model_loaded_ || !model_) {
        std::cerr << "Runtime: no model loaded\n";
        return resp;
    }

    std::vector<float> logits;
    if (!forward(req.input_tokens, logits)) {
        std::cerr << "Runtime: forward pass failed\n";
        return resp;
    }

    auto end = std::chrono::high_resolution_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(end - start).count();

    // Sample from last token logits
    int vocab_size = static_cast<int>(logits.size()) / req.input_tokens.size();
    const float* last_logits = &logits[(req.input_tokens.size() - 1) * vocab_size];

    SamplingParams default_params;
    int next_token = sample_token(last_logits, vocab_size, default_params);

    resp.prefill_ms = prefill_ms;
    resp.decode_ms = 0.0;
    resp.total_tokens = 1;
    resp.output_tokens.push_back(next_token);

    std::cout << "Runtime: inference done in " << prefill_ms << " ms, next token: "
              << next_token << "\n";
    return resp;
}

std::string Runtime::generate(const std::string& prompt, int max_new_tokens,
                              const SamplingParams& params) {
    if (!tokenizer_) {
        std::cerr << "Runtime: no tokenizer loaded\n";
        return "";
    }

    auto tokens = tokenizer_->encode(prompt);
    std::vector<std::int32_t> generated = tokens;

    std::string result = prompt;

    for (int i = 0; i < max_new_tokens; ++i) {
        std::vector<float> logits;
        if (!forward(generated, logits)) {
            std::cerr << "Runtime: forward failed at step " << i << "\n";
            break;
        }

        int vocab_size = static_cast<int>(logits.size()) / generated.size();
        const float* last_logits = &logits[(generated.size() - 1) * vocab_size];
        int next_token = sample_token(last_logits, vocab_size, params);

        if (next_token == tokenizer_->eos_id()) break;

        generated.push_back(next_token);
        result += tokenizer_->id_to_token_str(next_token);
    }

    return result;
}

} // namespace battlemage
