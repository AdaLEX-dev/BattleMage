#include <battlemage/device.h>
#include <battlemage/scheduler.h>
#include "runtime.h"
#include <iostream>

int main(int argc, char** argv) {
    std::cout << "Battlemage LLM Inference Engine v0.1.0\n";
    std::cout << "Target: Intel Battlemage (Xe HPG) GPU-only\n";
    std::cout << "----------------------------------------\n";

    auto dev = battlemage::select_best_device();
    if (dev) {
        std::cout << battlemage::device_info(*dev);
    } else {
        std::cerr << "No compute device available!\n";
        return 1;
    }

    std::string model_path = "models/example.gguf";
    if (argc > 1) model_path = argv[1];

    battlemage::Runtime rt;
    if (!rt.load_model(model_path)) {
        std::cerr << "Failed to load model: " << model_path << "\n";
        std::cerr << "Usage: battlemage <path-to-gguf>\n";
        return 1;
    }

    battlemage::InferenceRequest req;
    req.model_path = model_path;
    req.prompt = "Hello, Battlemage!";
    req.input_tokens = {1, 2, 3, 4, 5};
    req.max_tokens = 32;

    battlemage::InferenceResponse resp = rt.infer(req);
    std::cout << "Generated " << resp.total_tokens << " token(s)\n";
    std::cout << "Prefill: " << resp.prefill_ms << " ms\n";

    return 0;
}
