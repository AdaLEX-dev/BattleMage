#include <battlemage/device.h>
#include <battlemage/scheduler.h>
#include "runtime.h"
#include "api_server.h"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace {

bool bm_getenv(const char* name, std::string& out) {
#ifdef _WIN32
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr) {
        out.assign(buf);
        std::free(buf);
        return true;
    }
    return false;
#else
    if (const char* v = std::getenv(name)) {
        out.assign(v);
        return true;
    }
    return false;
#endif
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

double percentile_sorted(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    const double idx = p * static_cast<double>(sorted.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(idx);
    const std::size_t hi = std::min(lo + 1, sorted.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

void write_env_flags_json(std::ostream& os) {
    const char* keys[] = {
        "BATTLEMAGE_V095_GRAPH",
        "BATTLEMAGE_V095_HC3",
        "BATTLEMAGE_V095_HCFUSE",
        "BATTLEMAGE_V095_MOE",
        "BATTLEMAGE_V095_QSA",
        "BATTLEMAGE_V095_PLE",
        "BATTLEMAGE_V095_PLE_OVERLAP",
        "BATTLEMAGE_V095_PINGPONG",
        "BATTLEMAGE_V095_PREFILL",
        "BATTLEMAGE_PREFILL_CHUNK",
        "BATTLEMAGE_PREFILL_PROFILE",
        "BATTLEMAGE_PREFILL_LAYER_MAJOR",
        "BATTLEMAGE_PREFILL_STAGE_SLOTS",
        "BATTLEMAGE_EXPERT_CACHE_PATH",
        "BATTLEMAGE_EXPERT_USAGE",
        "BATTLEMAGE_GDN_WY_SCALAR",
        "BATTLEMAGE_QSA_XMX",
        "BATTLEMAGE_QSA_KV_Q8",
        "BATTLEMAGE_QSA_FLASH_DECODE",
        "BATTLEMAGE_V095_ARGMAX",
        "BATTLEMAGE_GDN_FP32_STATE",
        "BATTLEMAGE_MOE_CBIAS",
        "BATTLEMAGE_MOE_CPROT",
        "BATTLEMAGE_EXPERT_CACHE_MB",
        "BATTLEMAGE_PINNED_EXPERT_MB",
        "BATTLEMAGE_RAM_CACHE_MB",
        "BATTLEMAGE_BMG_CACHE",
        "BATTLEMAGE_QWEN4_TIMING",
        "BATTLEMAGE_QWEN4_SUBPROFILE",
        "BATTLEMAGE_DXGI_ARENA",
        "BATTLEMAGE_VRAM_RESERVE_MB",
        "BATTLEMAGE_WARMUP_KERNELS",
        "BATTLEMAGE_EXPERT_Q3",
        "BATTLEMAGE_EXPERT_Q4_HOT_FRAC",
        "BATTLEMAGE_PREFILL_WAVE_ORDER",
        "BATTLEMAGE_PREFILL_ASYNC_H2D",
        "BATTLEMAGE_PREFILL_CPU_TAIL",
        "BATTLEMAGE_SPEC_MODE",
        "BATTLEMAGE_SPEC_DRAFT_K",
        "BATTLEMAGE_MTP_EXPERT_SLOTS",
        "BATTLEMAGE_MTP_LOAD",
        "BATTLEMAGE_VERIFY_W4A8",
        "BATTLEMAGE_VERIFY_GRAPH",
        "BATTLEMAGE_MTP_PERTURB_TEST",
        "BATTLEMAGE_ZERO_D2H",
        "BATTLEMAGE_QSA_FD_NSPLIT",
        "BATTLEMAGE_EXPERT_Q2",
        "BATTLEMAGE_EXPERT_MODEL",
        "BATTLEMAGE_PLE_LM4_PATH",
        "BATTLEMAGE_G2_G3",
        "BATTLEMAGE_DFLASH_PATH",
        "BATTLEMAGE_DFLASH_TAP",
        "BATTLEMAGE_DFLASH_LAYER_SHIFT",
        "BATTLEMAGE_DFLASH_ADAPTIVE",
        "BATTLEMAGE_DFLASH_W4A8",
        "BATTLEMAGE_EXPERT_EXL3",
        "BATTLEMAGE_EXL3_WPACK",
        "BATTLEMAGE_HC_FUSED_BATCH",
        "BATTLEMAGE_LM_FUSED_ARGMAX",
        "BATTLEMAGE_QSA_SPARSE_PREFILL",
        "BATTLEMAGE_QSA_SPARSE_MIN_CTX",
        "BATTLEMAGE_GLIMPSE",
        "BATTLEMAGE_GLIMPSE_F16_SEL",
        "BATTLEMAGE_SPEC_COPY_K",
        "BATTLEMAGE_SPEC_COPY_MIN",
        "BATTLEMAGE_SPEC_BACKOFF",
    };
    os << "{";
    bool first = true;
    for (const char* k : keys) {
        std::string v;
        if (bm_getenv(k, v)) {
            if (!first) os << ", ";
            first = false;
            os << "\"" << k << "\": \"" << json_escape(v) << "\"";
        }
    }
    os << "}";
}

#ifdef _WIN32
double query_peak_host_ram_mb() {
    struct BmProcessMemoryCounters {
        DWORD cb;
        DWORD PageFaultCount;
        SIZE_T PeakWorkingSetSize;
        SIZE_T WorkingSetSize;
        SIZE_T QuotaPeakPagedPoolUsage;
        SIZE_T QuotaPagedPoolUsage;
        SIZE_T QuotaPeakNonPagedPoolUsage;
        SIZE_T QuotaNonPagedPoolUsage;
        SIZE_T PagefileUsage;
        SIZE_T PeakPagefileUsage;
    };
    using GetPmiFn = BOOL (WINAPI*)(HANDLE, BmProcessMemoryCounters*, DWORD);
    static const GetPmiFn fn = []() -> GetPmiFn {
        HMODULE k32 = GetModuleHandleA("kernel32.dll");
        if (!k32) return nullptr;
        return reinterpret_cast<GetPmiFn>(
            reinterpret_cast<void*>(GetProcAddress(k32, "K32GetProcessMemoryInfo")));
    }();
    if (!fn) return 0.0;
    BmProcessMemoryCounters pmc{};
    pmc.cb = sizeof(pmc);
    if (!fn(GetCurrentProcess(), &pmc, sizeof(pmc))) return 0.0;
    return static_cast<double>(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
}
#else
double query_peak_host_ram_mb() { return 0.0; }
#endif

} // namespace

int main(int argc, char** argv) {
    std::cout << "Battlemage LLM Inference Engine v1.0.5 (Intel Arc Battlemage Xe2-HPG)\n";
    std::cout << "--------------------------------------------------------\n";

    std::string model_path = "models/example.gguf";
    std::string tokenizer_path;
    std::string prompt = "Hello, Battlemage!";
    std::string system_prompt = "You are a helpful assistant.";
    std::string chat_message;
    std::string bench_json_path;
    {
        std::string ej;
        if (bm_getenv("BATTLEMAGE_BENCH_JSON", ej) && !ej.empty()) bench_json_path = ej;
    }
    int max_new_tokens = 64;
    bool info_only = false;
    bool plan_only = false;
    bool serve_mode = false;
    int serve_port = 8080;
    int thinking_budget = 0;
    std::string thinking_budget_message = "\n[thinking budget reached]\n";
    int tool_loop_guard = 0;
    std::string grammar_default = "none";
    bool force_cpu = false;
    bool chat_mode = false;
    bool raw_mode = false;
    bool show_tokens = false;
    bool kv_q8 = false;
    float temperature = 0.0f; // default greedy for deterministic quality
    float top_p = 0.9f;
    int top_k = 0;
    float repeat_penalty = 1.0f;
    int seed = 42;
    std::size_t ctx_tokens = 0;
    battlemage::QuantMode qmode = battlemage::QuantMode::Q4;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "--tokenizer" && i + 1 < argc) tokenizer_path = argv[++i];
        else if (arg == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (arg == "--prompt-file" && i + 1 < argc) {
            std::string pf_path = argv[++i];
            std::ifstream pf(pf_path, std::ios::binary);
            if (!pf) {
                std::cerr << "Failed to open --prompt-file: " << pf_path << "\n";
                return 1;
            }
            prompt.assign(std::istreambuf_iterator<char>(pf), std::istreambuf_iterator<char>());
        }
        else if (arg == "--bench-json" && i + 1 < argc) bench_json_path = argv[++i];
        else if (arg == "--chat" && i + 1 < argc) { chat_mode = true; chat_message = argv[++i]; }
        else if (arg == "--system" && i + 1 < argc) system_prompt = argv[++i];
        else if (arg == "--tokens" && i + 1 < argc) max_new_tokens = std::stoi(argv[++i]);
        else if (arg == "--temp" && i + 1 < argc) temperature = std::stof(argv[++i]);
        else if (arg == "--top-p" && i + 1 < argc) top_p = std::stof(argv[++i]);
        else if (arg == "--top-k" && i + 1 < argc) top_k = std::stoi(argv[++i]);
        else if (arg == "--repeat-penalty" && i + 1 < argc) repeat_penalty = std::stof(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) seed = std::stoi(argv[++i]);
        else if (arg == "--ctx" && i + 1 < argc) ctx_tokens = static_cast<std::size_t>(std::stoul(argv[++i]));
        else if (arg == "--info") info_only = true;
        else if (arg == "--plan" || arg == "--dry-run") plan_only = true;
        else if (arg == "--serve" || arg == "--server") serve_mode = true;
        else if (arg == "--port" && i + 1 < argc) serve_port = std::stoi(argv[++i]);
        else if (arg == "--thinking-budget" && i + 1 < argc) thinking_budget = std::stoi(argv[++i]);
        else if (arg == "--thinking-budget-message" && i + 1 < argc) thinking_budget_message = argv[++i];
        else if (arg == "--tool-loop-guard" && i + 1 < argc) tool_loop_guard = std::stoi(argv[++i]);
        else if (arg == "--grammar" && i + 1 < argc) grammar_default = argv[++i];
        else if (arg == "--cpu") force_cpu = true;
        else if (arg == "--raw") raw_mode = true;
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

    const std::size_t effective_ctx = (ctx_tokens > 0) ? ctx_tokens : 4096;
    rt.set_target_context(effective_ctx);
    if (plan_only) {
        const bool lm_on = [&]() {
            std::string v;
            return !(bm_getenv("BATTLEMAGE_PREFILL_LAYER_MAJOR", v) && !v.empty() && v[0] == '0');
        }();
        std::string q3s, q3hot, q2s, model_q;
        bm_getenv("BATTLEMAGE_EXPERT_Q3", q3s);
        bm_getenv("BATTLEMAGE_EXPERT_Q4_HOT_FRAC", q3hot);
        bm_getenv("BATTLEMAGE_EXPERT_Q2", q2s);
        bm_getenv("BATTLEMAGE_EXPERT_MODEL", model_q);
        auto env_or = [](const char* k, const char* defv) {
            std::string v;
            return (bm_getenv(k, v) && !v.empty()) ? v : std::string(defv);
        };
        std::cout << "[PLAN] model=" << model_path
                  << " | ctx=" << effective_ctx
                  << " | quant=" << battlemage::quant_mode_name(qmode)
                  << " | kv=" << (kv_q8 ? "KV-Q8" : "FP16")
                  << " | layer_major=" << (lm_on ? 1 : 0)
                  << " | expert_q3=" << (q3s.empty() ? "0" : q3s)
                  << " | q4_hot_frac=" << (q3hot.empty() ? "0.50" : q3hot)
                  << " | expert_q2=" << (q2s.empty() ? "0" : q2s)
                  << " | exl3=" << env_or("BATTLEMAGE_EXPERT_EXL3", "0")
                  << " | exl3_wpack=" << env_or("BATTLEMAGE_EXL3_WPACK", "0")
                  << " | hc_fused=" << env_or("BATTLEMAGE_HC_FUSED_BATCH", "1")
                  << " | lm_argmax=" << env_or("BATTLEMAGE_LM_FUSED_ARGMAX", "1")
                  << " | qsa_sparse=" << env_or("BATTLEMAGE_QSA_SPARSE_PREFILL", "1")
                  << " | expert_model=" << (model_q.empty() ? "q4" : model_q)
                  << " | prefill_chunk=" << env_or("BATTLEMAGE_PREFILL_CHUNK", "512")
                  << " | async_h2d=" << env_or("BATTLEMAGE_PREFILL_ASYNC_H2D", "0")
                  << " | stage_slots=" << env_or("BATTLEMAGE_PREFILL_STAGE_SLOTS", "64")
                  << " | spec_mode=" << env_or("BATTLEMAGE_SPEC_MODE", "0")
                  << " | spec_k=" << env_or("BATTLEMAGE_SPEC_DRAFT_K", "2")
                  << " | copy_k=" << env_or("BATTLEMAGE_SPEC_COPY_K", "7")
                  << " | glimpse=" << env_or("BATTLEMAGE_GLIMPSE", "0")
                  << " | zero_d2h=" << env_or("BATTLEMAGE_ZERO_D2H", "0")
                  << "\n";
        // Print device and DXGI VRAM budget without loading weights.
        auto dev = battlemage::select_best_device();
        if (dev) {
            std::cout << "[PLAN] device=" << dev->name()
                      << " | global_mem_mib=" << (dev->global_memory_size() / (1024ull * 1024ull))
                      << " | cu=" << dev->max_compute_units() << "\n";
        }
        std::cout << "[PLAN] blk40_mtp_hash=1207 (blk.40.*, 30 tensors; MTP_LOAD/expert_slots=256)\n";
        return 0;
    }
    if (!rt.load_model(model_path)) {
        std::cerr << "Failed to load model: " << model_path << "\n";
        return 1;
    }

    if (!tokenizer_path.empty()) {
        if (!rt.load_tokenizer(tokenizer_path)) {
            std::cerr << "Warning: failed to load tokenizer: " << tokenizer_path << "\n";
        }
    }

    const std::size_t pages = (effective_ctx + 15) / 16 + 8;
    if (!rt.init_kv_cache(pages, 16)) {
        std::cerr << "Failed to initialize paged KV cache (" << pages << " pages)\n";
        return 1;
    }

    battlemage::SamplingParams params;
    params.temperature = temperature;
    params.top_p = top_p;
    params.top_k = top_k;
    params.repeat_penalty = repeat_penalty;
    params.seed = seed;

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

    if (serve_mode) {
        battlemage::ApiServerOptions aopt;
        aopt.port = serve_port;
        aopt.thinking_budget_default = thinking_budget;
        aopt.thinking_budget_message = thinking_budget_message;
        aopt.tool_loop_guard_default = tool_loop_guard;
        aopt.grammar_default = grammar_default;
        return battlemage::api_detail::run_loopback_api(rt, aopt) ? 0 : 1;
    }

    if (chat_mode) {
        if (!raw_mode) {
            std::cout << "\n"
                      << (system_prompt.empty() ? "" : ("[System] " + system_prompt + "\n"))
                      << "[User]   " << chat_message << "\n[Helper] ";
            std::cout.flush();
        }
        std::string formatted = rt.format_chat_prompt(system_prompt, chat_message);
        rt.generate_stream(formatted, max_new_tokens, params,
                           [](const std::string& chunk) {
                               std::cout << chunk << std::flush;
                           });
        std::cout << "\n";
    } else {
        if (!raw_mode) {
            std::cout << "\n[Prompt] " << prompt;
            std::cout.flush();
        }
        rt.generate_stream(prompt, max_new_tokens, params,
                           [](const std::string& chunk) {
                               std::cout << chunk << std::flush;
                           });
        std::cout << "\n";
    }
    if (rt.last_decode_tokens() > 0 && rt.last_decode_ms() > 0.0) {
        const double tps = static_cast<double>(rt.last_decode_tokens()) / (rt.last_decode_ms() / 1000.0);
        const double pp_tps = (rt.last_prompt_tokens() > 0 && rt.last_prefill_ms() > 0.0)
            ? static_cast<double>(rt.last_prompt_tokens()) / (rt.last_prefill_ms() / 1000.0) : 0.0;
        std::cout << std::fixed << std::setprecision(1)
                  << "[Stats] prefill/ttft: " << rt.last_prefill_ms()
                  << " ms (" << pp_tps << " tok/s, " << rt.last_prompt_tokens() << " tok)"
                  << " | decode: " << rt.last_decode_tokens()
                  << " tokens in " << rt.last_decode_ms()
                  << " ms (" << tps << " tok/s)"
                  << " | peak_ram: " << query_peak_host_ram_mb() << " MiB\n";
    }

    if (!bench_json_path.empty()) {
        std::ofstream jf(bench_json_path, std::ios::out | std::ios::trunc);
        if (!jf) {
            std::cerr << "Warning: failed to open --bench-json path: " << bench_json_path << "\n";
        } else {
            const auto& steps = rt.last_decode_step_ms();
            std::vector<double> sorted = steps;
            std::sort(sorted.begin(), sorted.end());
            const double p50_ms = percentile_sorted(sorted, 0.50);
            const double p90_ms = percentile_sorted(sorted, 0.90);
            const double min_ms = sorted.empty() ? 0.0 : sorted.front();
            const double mean_tps = (rt.last_decode_tokens() > 0 && rt.last_decode_ms() > 0.0)
                ? static_cast<double>(rt.last_decode_tokens()) / (rt.last_decode_ms() / 1000.0) : 0.0;
            const double med_tps = p50_ms > 0.0 ? (1000.0 / p50_ms) : 0.0;
            const double p10_tps = p90_ms > 0.0 ? (1000.0 / p90_ms) : 0.0;
            const double peak_tps = min_ms > 0.0 ? (1000.0 / min_ms) : 0.0;
            std::string sha_env;
            const std::string git_sha = (bm_getenv("BATTLEMAGE_GIT_SHA", sha_env) && !sha_env.empty())
                ? sha_env : "unknown";
            battlemage::Qwen4BackendStats qstats;
            const bool has_qstats = rt.get_qwen4_stats(qstats);
            battlemage::Qwen4Subprofile sp;
            const bool has_sp = rt.get_qwen4_subprofile(sp) && sp.tokens_profiled > 0;

            const double pp_tps = (rt.last_prompt_tokens() > 0 && rt.last_prefill_ms() > 0.0)
                ? static_cast<double>(rt.last_prompt_tokens()) / (rt.last_prefill_ms() / 1000.0) : 0.0;
            const double peak_ram_mb = query_peak_host_ram_mb();
            jf << std::fixed << std::setprecision(4);
            jf << "{\n";
            const auto& sp_stats = rt.last_spec_stats();
            const double spec_acc_rate = (sp_stats.drafted > 0)
                ? static_cast<double>(sp_stats.accepted) / static_cast<double>(sp_stats.drafted) : 0.0;
            jf << "  \"git_sha\": \"" << json_escape(git_sha) << "\",\n";
            jf << "  \"mode\": \"" << (sp_stats.rounds > 0 ? "spec" : "ar") << "\",\n";
            jf << "  \"spec_rounds\": " << sp_stats.rounds << ",\n";
            jf << "  \"spec_drafted\": " << sp_stats.drafted << ",\n";
            jf << "  \"spec_accepted\": " << sp_stats.accepted << ",\n";
            jf << "  \"spec_accept_rate\": " << spec_acc_rate << ",\n";
            jf << "  \"spec_ngram_rounds\": " << sp_stats.ngram_rounds << ",\n";
            jf << "  \"spec_ngram_accepted\": " << sp_stats.ngram_accepted << ",\n";
            jf << "  \"spec_mtp_rounds\": " << sp_stats.mtp_rounds << ",\n";
            jf << "  \"spec_mtp_accepted\": " << sp_stats.mtp_accepted << ",\n";
            jf << "  \"spec_dflash_rounds\": " << sp_stats.dflash_rounds << ",\n";
            jf << "  \"spec_dflash_accepted\": " << sp_stats.dflash_accepted << ",\n";
            jf << "  \"spec_mtp_paused_tokens\": " << sp_stats.mtp_paused_tokens << ",\n";
            jf << "  \"model\": \"" << json_escape(model_path) << "\",\n";
            jf << "  \"prompt_tokens\": " << rt.last_prompt_tokens() << ",\n";
            jf << "  \"decode_tokens\": " << rt.last_decode_tokens() << ",\n";
            jf << "  \"ttft_ms\": " << rt.last_prefill_ms() << ",\n";
            jf << "  \"prefill_tok_s\": " << pp_tps << ",\n";
            jf << "  \"peak_host_ram_mb\": " << peak_ram_mb << ",\n";
            jf << "  \"total_decode_ms\": " << rt.last_decode_ms() << ",\n";
            jf << "  \"mean_tok_s\": " << mean_tps << ",\n";
            jf << "  \"median_tok_s\": " << med_tps << ",\n";
            jf << "  \"p10_tok_s\": " << p10_tps << ",\n";
            jf << "  \"peak_tok_s\": " << peak_tps << ",\n";
            jf << "  \"p50_ms\": " << p50_ms << ",\n";
            jf << "  \"p90_ms\": " << p90_ms << ",\n";
            jf << "  \"min_ms\": " << min_ms << ",\n";
            jf << "  \"per_token_ms\": [";
            for (std::size_t i = 0; i < steps.size(); ++i) {
                if (i > 0) jf << ", ";
                jf << steps[i];
            }
            jf << "],\n";
            jf << "  \"free_vram_mb\": " << (has_qstats ? qstats.free_vram_mb : 0.0) << ",\n";
            jf << "  \"vram_usage_mb\": " << (has_qstats ? qstats.vram_usage_mb : 0.0) << ",\n";
            jf << "  \"vram_budget_mb\": " << (has_qstats ? qstats.vram_budget_mb : 0.0) << ",\n";
            jf << "  \"vram_hits\": " << (has_qstats ? qstats.vram_hits : 0) << ",\n";
            jf << "  \"spill_hits\": " << (has_qstats ? qstats.spill_hits : 0) << ",\n";
            jf << "  \"disk_hits\": " << (has_qstats ? qstats.disk_hits : 0) << ",\n";
            jf << "  \"cpu_misses\": " << (has_qstats ? qstats.cpu_misses : 0) << ",\n";
            jf << "  \"unique_non_vram_experts\": " << (has_qstats ? qstats.unique_non_vram_experts : 0) << ",\n";
            jf << "  \"total_non_vram_loads\": " << (has_qstats ? qstats.total_non_vram_loads : 0) << ",\n";
            jf << "  \"disk_writeback_ms\": " << (has_qstats ? qstats.disk_writeback_ms : 0.0) << ",\n";
            jf << "  \"disk_writeback_count\": " << (has_qstats ? qstats.disk_writeback_count : 0) << ",\n";
            jf << "  \"promotes\": " << (has_qstats ? qstats.promotes : 0) << ",\n";
            jf << "  \"swaps\": " << (has_qstats ? qstats.swaps : 0) << ",\n";
            jf << "  \"prefill_profile\": ";
            if (has_qstats && (qstats.prefill_wall_ms > 0.0 || qstats.prefill_tokens > 0)) {
                jf << "{\n";
                jf << "    \"tokens\": " << qstats.prefill_tokens << ",\n";
                jf << "    \"wall_ms\": " << qstats.prefill_wall_ms << ",\n";
                jf << "    \"emb_ms\": " << qstats.prefill_emb_ms << ",\n";
                jf << "    \"ple_ms\": " << qstats.prefill_ple_ms << ",\n";
                jf << "    \"ple_rows_ms\": " << qstats.prefill_ple_rows_ms << ",\n";
                jf << "    \"ple_gather_ms\": " << qstats.prefill_ple_gather_ms << ",\n";
                jf << "    \"ple_lin_ms\": " << qstats.prefill_ple_lin_ms << ",\n";
                jf << "    \"ple_post_ms\": " << qstats.prefill_ple_post_ms << ",\n";
                jf << "    \"gdn_ms\": " << qstats.prefill_gdn_ms << ",\n";
                jf << "    \"gdn_hc_ms\": " << qstats.prefill_gdn_hc_ms << ",\n";
                jf << "    \"gdn_proj_ms\": " << qstats.prefill_gdn_proj_ms << ",\n";
                jf << "    \"gdn_prep_ms\": " << qstats.prefill_gdn_prep_ms << ",\n";
                jf << "    \"gdn_wy_ms\": " << qstats.prefill_gdn_wy_ms << ",\n";
                jf << "    \"gdn_out_ms\": " << qstats.prefill_gdn_out_ms << ",\n";
                jf << "    \"qsa_ms\": " << qstats.prefill_qsa_ms << ",\n";
                jf << "    \"qsa_hc_ms\": " << qstats.prefill_qsa_hc_ms << ",\n";
                jf << "    \"qsa_proj_idx_ms\": " << qstats.prefill_qsa_proj_idx_ms << ",\n";
                jf << "    \"qsa_proj_qkv_ms\": " << qstats.prefill_qsa_proj_qkv_ms << ",\n";
                jf << "    \"qsa_norm_rope_ms\": " << qstats.prefill_qsa_norm_rope_ms << ",\n";
                jf << "    \"qsa_topk_ms\": " << qstats.prefill_qsa_topk_ms << ",\n";
                jf << "    \"qsa_attn_ms\": " << qstats.prefill_qsa_attn_ms << ",\n";
                jf << "    \"qsa_wo_ms\": " << qstats.prefill_qsa_wo_ms << ",\n";
                jf << "    \"moe_ms\": " << qstats.prefill_moe_ms << ",\n";
                jf << "    \"moe_hc_ms\": " << qstats.prefill_moe_hc_ms << ",\n";
                jf << "    \"moe_router_ms\": " << qstats.prefill_moe_router_ms << ",\n";
                jf << "    \"moe_bucket_ms\": " << qstats.prefill_moe_bucket_ms << ",\n";
                jf << "    \"moe_vram_ms\": " << qstats.prefill_moe_vram_ms << ",\n";
                jf << "    \"moe_nonvram_ms\": " << qstats.prefill_moe_nonvram_ms << ",\n";
                jf << "    \"moe_epilogue_ms\": " << qstats.prefill_moe_epilogue_ms << ",\n";
                jf << "    \"moe_h2d_wait_ms\": " << qstats.prefill_moe_h2d_wait_ms << ",\n";
                jf << "    \"nv_t2_ms\": " << qstats.prefill_nv_t2_ms << ",\n";
                jf << "    \"nv_t3_ms\": " << qstats.prefill_nv_t3_ms << ",\n";
                jf << "    \"nv_t4_ms\": " << qstats.prefill_nv_t4_ms << ",\n";
                jf << "    \"nv_spill_ms\": " << qstats.prefill_nv_spill_ms << ",\n";
                jf << "    \"nv_wait_ms\": " << qstats.prefill_nv_wait_ms << ",\n";
                jf << "    \"nv_disp_ms\": " << qstats.prefill_nv_disp_ms << ",\n";
                jf << "    \"nv_t2_n\": " << qstats.prefill_nv_t2_n << ",\n";
                jf << "    \"nv_t3_n\": " << qstats.prefill_nv_t3_n << ",\n";
                jf << "    \"nv_t4_n\": " << qstats.prefill_nv_t4_n << ",\n";
                jf << "    \"nv_waves\": " << qstats.prefill_nv_waves << ",\n";
                jf << "    \"end_ms\": " << qstats.prefill_end_ms << ",\n";
                jf << "    \"lm_ms\": " << qstats.prefill_lm_ms << ",\n";
                jf << "    \"disk_wb_ms\": " << qstats.disk_writeback_ms << "\n";
                jf << "  },\n";
            } else {
                jf << "{},\n";
            }
            jf << "  \"env_flags\": ";
            write_env_flags_json(jf);
            jf << ",\n";
            jf << "  \"per_phase_ms\": ";
            if (has_sp) {
                const double inv = 1.0 / static_cast<double>(sp.tokens_profiled);
                jf << "{\n";
                jf << "    \"tokens_profiled\": " << sp.tokens_profiled << ",\n";
                jf << "    \"ple_rows_ms\": " << sp.ple_rows_ms * inv << ",\n";
                jf << "    \"ple_prefetch_ms\": " << sp.ple_prefetch_ms * inv << ",\n";
                jf << "    \"ple_dequant_ms\": " << sp.ple_dequant_ms * inv << ",\n";
                jf << "    \"ple_h2d_f16_ms\": " << sp.ple_h2d_f16_ms * inv << ",\n";
                jf << "    \"ple_key_val_ms\": " << sp.ple_key_val_ms * inv << ",\n";
                jf << "    \"ple_post_ms\": " << sp.ple_post_ms * inv << ",\n";
                jf << "    \"ffn_hc_mix_ms\": " << sp.ffn_hc_mix_ms * inv << ",\n";
                jf << "    \"ffn_hc_xn_ms\": " << sp.ffn_hc_xn_ms * inv << ",\n";
                jf << "    \"ffn_hc_wd_ms\": " << sp.ffn_hc_wd_ms * inv << ",\n";
                jf << "    \"ffn_hc_wu_ms\": " << sp.ffn_hc_wu_ms * inv << ",\n";
                jf << "    \"ffn_router_gemv_ms\": " << sp.ffn_router_gemv_ms * inv << ",\n";
                jf << "    \"ffn_router_topk_ms\": " << sp.ffn_router_topk_ms * inv << ",\n";
                jf << "    \"ffn_moe_p1_ms\": " << sp.ffn_moe_p1_ms * inv << ",\n";
                jf << "    \"ffn_moe_p2_ms\": " << sp.ffn_moe_p2_ms * inv << ",\n";
                jf << "    \"ffn_moe_miss_ms\": " << sp.ffn_moe_miss_ms * inv << ",\n";
                jf << "    \"qsa_hc_mix_ms\": " << sp.qsa_hc_mix_ms * inv << ",\n";
                jf << "    \"qsa_proj_idx_ms\": " << sp.qsa_proj_idx_ms * inv << ",\n";
                jf << "    \"qsa_proj_qkv_ms\": " << sp.qsa_proj_qkv_ms * inv << ",\n";
                jf << "    \"qsa_prep_norm_ms\": " << sp.qsa_prep_norm_ms * inv << ",\n";
                jf << "    \"qsa_indexer_topk_ms\": " << sp.qsa_indexer_topk_ms * inv << ",\n";
                jf << "    \"qsa_attn_ms\": " << sp.qsa_attn_ms * inv << ",\n";
                jf << "    \"qsa_wo_combine_ms\": " << sp.qsa_wo_combine_ms * inv << ",\n";
                jf << "    \"gdn_hc_mix_ms\": " << sp.gdn_hc_mix_ms * inv << ",\n";
                jf << "    \"gdn_proj_ms\": " << sp.gdn_proj_ms * inv << ",\n";
                jf << "    \"gdn_prep_ms\": " << sp.gdn_prep_ms * inv << ",\n";
                jf << "    \"gdn_state_ms\": " << sp.gdn_state_ms * inv << ",\n";
                jf << "    \"gdn_norm_gate_ms\": " << sp.gdn_norm_gate_ms * inv << ",\n";
                jf << "    \"gdn_out_combine_ms\": " << sp.gdn_out_combine_ms * inv << ",\n";
                jf << "    \"lm_hc_mix_ms\": " << sp.lm_hc_mix_ms * inv << ",\n";
                jf << "    \"lm_head_ms\": " << sp.lm_head_ms * inv << ",\n";
                jf << "    \"lm_argmax_ms\": " << sp.lm_argmax_ms * inv << ",\n";
                jf << "    \"graph_snap_ms\": " << sp.graph_snap_ms * inv << "\n";
                jf << "  }\n";
            } else {
                jf << "{}\n";
            }
            jf << "}\n";
        }
    }

    return 0;
}
