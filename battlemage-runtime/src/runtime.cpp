#include "runtime.h"

#include <iostream>

namespace battlemage {

Runtime::Runtime() {}
Runtime::~Runtime() {}

} // namespace battlemage

bool battlemage::Runtime::load_model(const std::string& path) {
    std::cout << "Runtime: loading model " << path << " (stub)\n";
    model_loaded_ = true;
    return true;
}

battlemage::InferenceResponse battlemage::Runtime::infer(
    const battlemage::InferenceRequest& req) {
    battlemage::InferenceResponse resp;
    if (!model_loaded_) {
        std::cerr << "Runtime: no model loaded\n";
        return resp;
    }
    std::cout << "Runtime: inference (stub) for " << req.input_tokens.size()
              << " input tokens, max " << req.max_tokens << "\n";
    resp.output_tokens.push_back(0);
    resp.total_tokens = 1;
    return resp;
}

int main() {
    std::cout << "Battlemage Runtime v0.1.0\n";
    std::cout << "------------------------\n";

    battlemage::Runtime rt;
    if (!rt.load_model("models/example.gguf")) {
        std::cerr << "Failed to load model\n";
        return 1;
    }

    battlemage::InferenceRequest req;
    req.model_path = "models/example.gguf";
    req.prompt = "Hello, Battlemage!";
    req.input_tokens = {1, 2, 3, 4, 5};
    req.max_tokens = 32;

    battlemage::InferenceResponse resp = rt.infer(req);
    std::cout << "Generated " << resp.total_tokens << " token(s)\n";

    return 0;
}
