#include <battlemage/device.h>
#include <battlemage/scheduler.h>
#include "runtime.h"
#include <iostream>

int main(int argc, char** argv) {
    std::cout << "Battlemage LLM Inference Engine v0.1.0\n";
    std::cout << "Target: Intel Battlemage (Xe2-HPG) GPU-only\n";
    std::cout << "----------------------------------------\n";

    std::string model_path = "models/example.gguf";
    std::string tokenizer_path;
    std::string prompt = "Hello, Battlemage!";
    int max_new_tokens = 32;
    bool info_only = false;
    bool force_cpu = false;
    battlemage::QuantMode qmode = battlemage::QuantMode::FP16;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "--tokenizer" && i + 1 < argc) tokenizer_path = argv[++i];
        else if (arg == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (arg == "--tokens" && i + 1 < argc) max_new_tokens = std::stoi(argv[++i]);
        else if (arg == "--info") info_only = true;
        else if (arg == "--cpu") force_cpu = true;
        else if (arg == "--quant" && i + 1 < argc) {
            std::string q = argv[++i];
            if (q == "fp16") qmode = battlemage::QuantMode::FP16;
            else if (q == "fp8") qmode = battlemage::QuantMode::FP8;
            else if (q == "q4") qmode = battlemage::QuantMode::Q4;
            else if (q == "q3") qmode = battlemage::QuantMode::Q3;
            else {
                std::cerr << "Unknown --quant mode: " << q << " (expected fp16|fp8|q4|q3)\n";
                return 1;
            }
        }
    }

    auto dev = battlemage::select_best_device();
    if (dev) {
        std::cout << battlemage::device_info(*dev);
    } else {
        std::cerr << "No compute device available!\n";
        return 1;
    }

    if (info_only) {
        return 0;
    }

    battlemage::Runtime rt;
    rt.set_use_gpu(!force_cpu);
    rt.set_quant_mode(qmode);
    std::cout << "Backend: "
              << (rt.using_gpu() ? "Intel Battlemage GPU (SYCL/XMX)" : "CPU Reference")
              << " | Quant: " << battlemage::quant_mode_name(qmode) << "\n";

    if (!rt.load_model(model_path)) {
        std::cerr << "Failed to load model: " << model_path << "\n";
        return 1;
    }

    if (!tokenizer_path.empty()) {
        if (!rt.load_tokenizer(tokenizer_path)) {
            std::cerr << "Warning: failed to load tokenizer: " << tokenizer_path << "\n";
        }
    }

    if (!tokenizer_path.empty()) {
        battlemage::SamplingParams params;
        params.temperature = 0.8f;
        params.top_p = 0.9f;
        std::string output = rt.generate(prompt, max_new_tokens, params);
        std::cout << "\nGenerated: " << output << "\n";
    } else {
        battlemage::InferenceRequest req;
        req.model_path = model_path;
        req.prompt = prompt;
        req.input_tokens = {1, 2, 3, 4, 5};
        req.max_tokens = max_new_tokens;

        battlemage::InferenceResponse resp = rt.infer(req);
        std::cout << "Generated " << resp.total_tokens << " token(s)\n";
        std::cout << "Prefill: " << resp.prefill_ms << " ms\n";
    }

    return 0;
}
