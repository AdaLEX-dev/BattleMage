#pragma once

#include <battlemage/device.h>
#include <battlemage/memory.h>
#include <battlemage/scheduler.h>
#include <battlemage/tokenizer.h>
#include "cpu_kernels.h"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace battlemage {

class Runtime {
public:
    Runtime();
    ~Runtime();

    bool load_model(const std::string& path);
    bool load_tokenizer(const std::string& path);

    void set_use_gpu(bool enable);
    bool using_gpu() const;
    const Device* device() const { return device_.get(); }

    // Forward pass: input token IDs -> output logits [seq_len * vocab_size]
    bool forward_tokens(const std::vector<std::int32_t>& tokens, std::vector<float>& logits);

    // Single inference step
    InferenceResponse infer(const InferenceRequest& req);

    // Text generation: encode prompt, generate tokens one at a time
    std::string generate(const std::string& prompt, int max_new_tokens,
                         const SamplingParams& params);

private:
    struct GPUModelWeights;

    std::unique_ptr<Device> device_;
    std::unique_ptr<Model> model_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::unique_ptr<GPUModelWeights> gpu_weights_;
    bool model_loaded_ = false;
    bool use_gpu_ = true;

    bool ensure_gpu_weights();
    bool forward_cpu(const std::vector<std::int32_t>& tokens, std::vector<float>& logits);
    bool forward_gpu(const std::vector<std::int32_t>& tokens, std::vector<float>& logits);
};

} // namespace battlemage
