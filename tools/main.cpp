#include <battlemage/device.h>
#include <battlemage/scheduler.h>
#include "runtime.h"
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    std::cout << "Battlemage LLM Inference Engine v0.8.0 (Intel Arc Battlemage Xe2-HPG)\n";
    std::cout << "--------------------------------------------------------\n";

    std::string model_path = "models/example.gguf";
    std::string tokenizer_path;
    std::string prompt = "Hello, Battlemage!";
    std::string system_prompt = "You are a helpful assistant.";
    std::string chat_message;
    int max_new_tokens = 64;
    bool info_only = false;
    bool force_cpu = false;
    bool chat_mode = false;
    bool show_tokens = false;
    bool kv_q8 = false;
    float temperature = 0.0f; // default greedy for deterministic quality
    float top_p = 0.9f;
    std::size_t ctx_tokens = 0;
    battlemage::QuantMode qmode = battlemage::QuantMode::Q4;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "--tokenizer" && i + 1 < argc) tokenizer_path = argv[++i];
        else if (arg == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (arg == "--chat" && i + 1 < argc) { chat_mode = true; chat_message = argv[++i]; }
        else if (arg == "--system" && i + 1 < argc) system_prompt = argv[++i];
        else if (arg == "--tokens" && i + 1 < argc) max_new_tokens = std::stoi(argv[++i]);
        else if (arg == "--temp" && i + 1 < argc) temperature = std::stof(argv[++i]);
        else if (arg == "--top-p" && i + 1 < argc) top_p = std::stof(argv[++i]);
        else if (arg == "--ctx" && i + 1 < argc) ctx_tokens = static_cast<std::size_t>(std::stoul(argv[++i]));
        else if (arg == "--info") info_only = true;
        else if (arg == "--cpu") force_cpu = true;
        else if (arg == "--show-tokens") show_tokens = true;
        else if (arg == "--kv-q8") kv_q8 = true;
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
    rt.set_kv_quant(kv_q8 ? battlemage::KVQuantMode::Q8 : battlemage::KVQuantMode::FP16);
    std::cout << "Backend: "
              << (rt.using_gpu() ? "Intel Battlemage GPU (SYCL/XMX)" : "CPU Reference")
              << " | Quant: " << battlemage::quant_mode_name(qmode)
              << " | KV: " << (kv_q8 ? "KV-Q8" : "FP16") << "\n";

    if (!rt.load_model(model_path)) {
        std::cerr << "Failed to load model: " << model_path << "\n";
        return 1;
    }

    if (!tokenizer_path.empty()) {
        if (!rt.load_tokenizer(tokenizer_path)) {
            std::cerr << "Warning: failed to load tokenizer: " << tokenizer_path << "\n";
        }
    }

    const std::size_t effective_ctx = (ctx_tokens > 0) ? ctx_tokens : 4096;
    const std::size_t pages = (effective_ctx + 15) / 16 + 8;
    if (!rt.init_kv_cache(pages, 16)) {
        std::cerr << "Failed to initialize paged KV cache (" << pages << " pages)\n";
        return 1;
    }

    battlemage::SamplingParams params;
    params.temperature = temperature;
    params.top_p = top_p;

    if (show_tokens) {
        std::string test_str = chat_mode
            ? rt.format_chat_prompt(system_prompt, chat_message)
            : prompt;
        auto toks = rt.tokenize(test_str);
        std::cout << "Tokens (" << toks.size() << "):";
        for (int i = 0; i < static_cast<int>(toks.size()) && i < 64; ++i) {
            std::cout << " " << toks[i];
        }
        std::cout << "\n";
        return 0;
    }

    if (!rt.prepare()) {
        std::cerr << "Failed to prepare inference backend\n";
        return 1;
    }

    if (chat_mode) {
        std::cout << "\n"
                  << (system_prompt.empty() ? "" : ("[System] " + system_prompt + "\n"))
                  << "[User]   " << chat_message << "\n[Helper] ";
        std::cout.flush();
        std::string formatted = rt.format_chat_prompt(system_prompt, chat_message);
        rt.generate_stream(formatted, max_new_tokens, params,
                           [](const std::string& chunk) {
                               std::cout << chunk << std::flush;
                           });
        std::cout << "\n";
    } else {
        std::cout << "\n[Prompt] " << prompt << "\n[Helper] ";
        std::cout.flush();
        rt.generate_stream(prompt, max_new_tokens, params,
                           [](const std::string& chunk) {
                               std::cout << chunk << std::flush;
                           });
        std::cout << "\n";
    }
    if (rt.last_decode_tokens() > 0 && rt.last_decode_ms() > 0.0) {
        const double tps = static_cast<double>(rt.last_decode_tokens()) / (rt.last_decode_ms() / 1000.0);
        std::cout << std::fixed << std::setprecision(1)
                  << "[Stats] prefill/ttft: " << rt.last_prefill_ms()
                  << " ms | decode: " << rt.last_decode_tokens()
                  << " tokens in " << rt.last_decode_ms()
                  << " ms (" << tps << " tok/s)\n";
    }

    return 0;
}
