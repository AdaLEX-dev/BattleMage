#pragma once

#include <battlemage/scheduler.h>
#include <battlemage/device.h>
#include <battlemage/tokenizer.h>
#include "cpu_kernels.h"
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

    // Single inference step
    InferenceResponse infer(const InferenceRequest& req);

    // Text generation: encode prompt, generate tokens one at a time
    std::string generate(const std::string& prompt, int max_new_tokens,
                         const SamplingParams& params);

private:
    std::unique_ptr<Device> device_;
    std::unique_ptr<Model> model_;
    std::unique_ptr<Tokenizer> tokenizer_;
    bool model_loaded_ = false;

    // Forward pass: input token IDs -> output logits (vocab_size)
    bool forward(const std::vector<std::int32_t>& tokens, std::vector<float>& logits);
};

} // namespace battlemage
