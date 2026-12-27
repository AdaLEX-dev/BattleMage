#include <battlemage/device.h>
#include "runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::string model_path;
    std::string quant_str = "q4";
    int pp = 512;
    int tg = 128;
    int batch_size = 1;
    int reps = 3;
    int page_tokens = 16;
    bool kv_q8 = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--quant" && i + 1 < argc) quant_str = argv[++i];
        else if (a == "--pp" && i + 1 < argc) pp = std::stoi(argv[++i]);
        else if (a == "--tg" && i + 1 < argc) tg = std::stoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) batch_size = std::stoi(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = std::stoi(argv[++i]);
        else if (a == "--page-tokens" && i + 1 < argc) page_tokens = std::stoi(argv[++i]);
        else if (a == "--kv-q8") kv_q8 = true;
    }

    if (model_path.empty()) {
        std::cerr << "Usage: battlemage-bench --model <path.gguf> [--quant fp16|fp8|q4|q3] "
                     "[--pp 512] [--tg 128] [--batch 1] [--reps 3]\n";
        return 1;
    }

    battlemage::QuantMode mode = battlemage::QuantMode::Q4;
    if (quant_str == "fp16") mode = battlemage::QuantMode::FP16;
    else if (quant_str == "fp8") mode = battlemage::QuantMode::FP8;
    else if (quant_str == "q4") mode = battlemage::QuantMode::Q4;
    else if (quant_str == "q3") mode = battlemage::QuantMode::Q3;
    else {
        std::cerr << "Unknown quant mode: " << quant_str << "\n";
        return 1;
    }

    battlemage::Runtime rt;
    rt.set_use_gpu(true);
    rt.set_quant_mode(mode);
    rt.set_kv_quant(kv_q8 ? battlemage::KVQuantMode::Q8 : battlemage::KVQuantMode::FP16);

    auto dev = battlemage::select_best_device();
    if (dev) std::cout << battlemage::device_info(*dev);

    auto tl0 = std::chrono::high_resolution_clock::now();
    if (!rt.load_model(model_path)) return 1;
    auto tl1 = std::chrono::high_resolution_clock::now();
    std::cout << "Model load time: "
              << std::chrono::duration<double>(tl1 - tl0).count() << " s\n";

    const std::size_t pages_per_seq =
        static_cast<std::size_t>((pp + tg + page_tokens - 1) / page_tokens) + 2;
    const std::size_t total_pages = pages_per_seq * static_cast<std::size_t>(batch_size);
    if (!rt.init_kv_cache(total_pages, static_cast<std::size_t>(page_tokens))) {
        std::cerr << "Failed to initialize KV cache\n";
        return 1;
    }

    std::vector<std::int32_t> prompt(static_cast<std::size_t>(pp));
    for (int i = 0; i < pp; ++i) {
        prompt[static_cast<std::size_t>(i)] = 100 + (i % 500);
    }

    auto run_once = [&](double& pp_ms, double& tg_ms, std::vector<int>& sample_toks, bool record_toks) -> bool {
        battlemage::BatchStepInput batch;
        batch.seq_ids.reserve(static_cast<std::size_t>(batch_size));
        batch.token_chunks.reserve(static_cast<std::size_t>(batch_size));
        for (int b = 0; b < batch_size; ++b) {
            int sid = rt.create_sequence();
            if (sid < 0) return false;
            batch.seq_ids.push_back(sid);
            batch.token_chunks.push_back(prompt);
        }

        std::vector<std::int32_t> next_toks;
        auto p0 = std::chrono::high_resolution_clock::now();
        if (!rt.forward_batch_paged_argmax(batch, next_toks)) return false;
        auto p1 = std::chrono::high_resolution_clock::now();
        pp_ms = std::chrono::duration<double, std::milli>(p1 - p0).count();

        for (int b = 0; b < batch_size; ++b) {
            int tok = next_toks[static_cast<std::size_t>(b)];
            if (record_toks && b == 0) sample_toks.push_back(tok);
            batch.token_chunks[static_cast<std::size_t>(b)] = {tok};
        }

        auto g0 = std::chrono::high_resolution_clock::now();
        for (int step = 0; step < tg; ++step) {
            if (!rt.forward_batch_paged_argmax(batch, next_toks)) return false;
            for (int b = 0; b < batch_size; ++b) {
                int tok = next_toks[static_cast<std::size_t>(b)];
                if (record_toks && b == 0 && step < 7) sample_toks.push_back(tok);
                batch.token_chunks[static_cast<std::size_t>(b)] = {tok};
            }
        }
        auto g1 = std::chrono::high_resolution_clock::now();
        tg_ms = std::chrono::duration<double, std::milli>(g1 - g0).count();

        for (int sid : batch.seq_ids) rt.free_sequence(sid);
        return true;
    };

    // Warmup
    double wpp = 0.0, wtg = 0.0;
    std::vector<int> sample_toks;
    if (!run_once(wpp, wtg, sample_toks, true)) {
        std::cerr << "Warmup failed\n";
        return 1;
    }

    double sum_pp_tps = 0.0, sum_tg_tps = 0.0, sum_pp_ms = 0.0, sum_tg_ms = 0.0;
    for (int r = 0; r < reps; ++r) {
        double pp_ms = 0.0, tg_ms = 0.0;
        std::vector<int> dummy;
        if (!run_once(pp_ms, tg_ms, dummy, false)) {
            std::cerr << "Run " << r << " failed\n";
            return 1;
        }
        double pp_tps = (static_cast<double>(pp * batch_size)) / (pp_ms * 1e-3);
        double tg_tps = (static_cast<double>(tg * batch_size)) / (tg_ms * 1e-3);
        sum_pp_tps += pp_tps;
        sum_tg_tps += tg_tps;
        sum_pp_ms += pp_ms;
        sum_tg_ms += tg_ms;
    }

    double avg_pp_tps = sum_pp_tps / reps;
    double avg_tg_tps = sum_tg_tps / reps;
    double avg_pp_ms = sum_pp_ms / reps;
    double avg_tg_ms = sum_tg_ms / reps;

    std::cout << "=== RESULT [" << battlemage::quant_mode_name(mode)
              << " | KV=" << (kv_q8 ? "Q8" : "FP16")
              << " | BS=" << batch_size << " | pp" << pp << " | tg" << tg << "] ===\n";
    std::cout << "  GPU Weights VRAM: " << std::fixed << std::setprecision(2)
              << (static_cast<double>(rt.gpu_weight_bytes()) / (1024.0 * 1024.0)) << " MiB\n";
    std::cout << "  KV Cache VRAM: " << std::setprecision(2)
              << (static_cast<double>(rt.kv_cache_bytes()) / (1024.0 * 1024.0)) << " MiB ("
              << rt.kv_total_pages() << " pages x " << rt.kv_page_tokens() << " tok)\n";
    std::cout << "  pp" << pp << ": " << std::setprecision(1) << avg_pp_tps << " tok/s ("
              << std::setprecision(2) << avg_pp_ms << " ms)\n";
    std::cout << "  tg" << tg << ": " << std::setprecision(1) << avg_tg_tps << " tok/s aggregate ("
              << std::setprecision(1) << (avg_tg_tps / batch_size) << " tok/s/seq, "
              << std::setprecision(2) << (avg_tg_ms / tg) << " ms/step)\n";
    std::cout << "  First greedy tokens (sanity):";
    for (int t : sample_toks) std::cout << " " << t;
    std::cout << "\n";
    return 0;
}
