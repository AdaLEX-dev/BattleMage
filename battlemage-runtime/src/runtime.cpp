#include "runtime.h"

#include <iostream>
#include <chrono>
#include <cstring>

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

InferenceResponse Runtime::infer(const InferenceRequest& req) {
    InferenceResponse resp;
    auto start = std::chrono::high_resolution_clock::now();

    if (!model_loaded_ || !model_) {
        std::cerr << "Runtime: no model loaded\n";
        return resp;
    }

    // Simple reference inference: embed tokens, run one transformer block, output
    const auto& embd = *model_->get_tensor("token_embd.weight");
    if (!embd.data()) {
        std::cerr << "Runtime: token_embd.weight not found\n";
        return resp;
    }

    // Project input tokens to embedding space
    std::size_t embd_dim = embd.shape()[1];
    std::vector<float> hidden(embd_dim, 0.0f);
    for (auto tok : req.input_tokens) {
        if (tok < 0 || tok >= static_cast<std::int32_t>(embd.shape()[0])) continue;
        const float* emb_row = static_cast<const float*>(embd.data()) + tok * embd_dim;
        for (std::size_t d = 0; d < embd_dim; ++d) hidden[d] += emb_row[d];
    }
    // Average embeddings
    if (!req.input_tokens.empty()) {
        float inv = 1.0f / static_cast<float>(req.input_tokens.size());
        for (auto& h : hidden) h *= inv;
    }

    // Run a few linear layers as a stub forward pass
    std::vector<float> out(hidden.size(), 0.0f);
    if (auto w = model_->get_tensor("layers.0.attention_wq.weight")) {
        const float* wq = static_cast<const float*>(w->data());
        std::size_t out_features = w->shape()[0];
        std::size_t in_features = w->shape()[1];
        std::vector<float> attn_out(out_features, 0.0f);
        CPUKernels::linear_f32(hidden.data(), wq, nullptr, attn_out.data(),
                               in_features, out_features);
        // Silu activation
        std::vector<float> silu_out(out_features, 0.0f);
        CPUKernels::silu_f32(attn_out.data(), silu_out.data(), out_features);
        out = std::move(silu_out);
    }

    auto end = std::chrono::high_resolution_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(end - start).count();

    resp.prefill_ms = prefill_ms;
    resp.decode_ms = 0.0;
    resp.total_tokens = 1;
    resp.output_tokens.push_back(0); // placeholder

    std::cout << "Runtime: inference done in " << prefill_ms << " ms\n";
    return resp;
}

} // namespace battlemage
