// Thin C-ABI wrapper around battlemage::Runtime for zero-server in-process hosting.
// Does NOT modify any existing Battlemage kernels, runtime, or model code.

#include "runtime.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>

#ifdef _WIN32
#define BM_EXPORT extern "C" __declspec(dllexport)
#else
#define BM_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

std::unique_ptr<battlemage::Runtime> g_rt;
std::string g_model_path;
double g_load_ms = 0.0;
std::size_t g_weight_vram_mb = 0;

struct LastStats {
    std::size_t prompt_tokens = 0;
    std::size_t decode_tokens = 0;
    double ttft_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double total_ms = 0.0;
    std::size_t spec_rounds = 0;
    std::size_t spec_accepted = 0;
};
LastStats g_stats;

void copy_str(char* dst, std::size_t cap, const std::string& src) {
    if (!dst || cap == 0) return;
    const std::size_t n = std::min(cap - 1, src.size());
    std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

bool env_is_set(const char* name) {
#ifdef _WIN32
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr) {
        const bool non_empty = (buf[0] != '\0');
        std::free(buf);
        return non_empty;
    }
    return false;
#else
    const char* v = std::getenv(name);
    return v && v[0] != '\0';
#endif
}

void set_env_default(const char* name, const char* value) {
    if (env_is_set(name)) return;
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 0);
#endif
}

bool file_exists(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return f.good();
}

std::string parent_dir(const std::string& p) {
    const std::size_t pos = p.find_last_of("/\\");
    if (pos == std::string::npos) return ".";
    return p.substr(0, pos);
}

std::string to_lower(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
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

} // namespace

typedef void (*bm_token_cb)(const char* text, std::size_t len, void* user);
typedef int (*bm_cancel_cb)(void* user);

BM_EXPORT int bm_capi_version(void) {
    return 1;
}

BM_EXPORT int bm_is_loaded(void) {
    return g_rt ? 1 : 0;
}

BM_EXPORT int bm_unload(void) {
    g_rt.reset();
    g_model_path.clear();
    g_load_ms = 0.0;
    g_weight_vram_mb = 0;
    g_stats = LastStats{};
    return 0;
}

BM_EXPORT int bm_load(const char* model_path, int ctx_tokens, int quant_mode, int kv_q8, char* err_buf, std::size_t err_cap) {
    bm_unload();
    if (!model_path || model_path[0] == '\0') {
        copy_str(err_buf, err_cap, "empty model path");
        return 1;
    }

    const std::string path(model_path);
    const std::string lp = to_lower(path);
    const bool is_qwen4 = (lp.find("qwen4") != std::string::npos);
    const std::string dir = parent_dir(path);
    const bool has_exl3_wpack = file_exists(dir + "\\qwen4-experts-wpack.bmgexl3") || file_exists(dir + "/qwen4-experts-wpack.bmgexl3");
    const bool has_exl3_raw = file_exists(dir + "\\qwen4-experts.bmgexl3") || file_exists(dir + "/qwen4-experts.bmgexl3");

    if (is_qwen4 && (has_exl3_wpack || has_exl3_raw)) {
        set_env_default("BATTLEMAGE_EXPERT_EXL3", "1");
        if (has_exl3_wpack) set_env_default("BATTLEMAGE_EXL3_WPACK", "1");
        set_env_default("BATTLEMAGE_DXGI_ARENA", "1");
        set_env_default("BATTLEMAGE_QSA_KV_Q8", "1");
        set_env_default("BATTLEMAGE_SPEC_MODE", "3");
        set_env_default("BATTLEMAGE_EXPERT_USAGE", "0");
    }

    const auto t0 = std::chrono::steady_clock::now();
    try {
        auto rt = std::make_unique<battlemage::Runtime>();
        rt->set_use_gpu(true);

        battlemage::QuantMode qm = battlemage::QuantMode::Q4;
        if (quant_mode == 0) qm = battlemage::QuantMode::FP16;
        else if (quant_mode == 1) qm = battlemage::QuantMode::FP8;
        else if (quant_mode == 3) qm = battlemage::QuantMode::Q3;
        rt->set_quant_mode(qm);

        const bool use_kv_q8 = (kv_q8 != 0) || (is_qwen4 && (has_exl3_wpack || has_exl3_raw));
        rt->set_kv_quant(use_kv_q8 ? battlemage::KVQuantMode::Q8 : battlemage::KVQuantMode::FP16);

        const std::size_t eff_ctx = (ctx_tokens > 0) ? static_cast<std::size_t>(ctx_tokens) : 4096u;
        rt->set_target_context(eff_ctx);

        if (!rt->load_model(path)) {
            copy_str(err_buf, err_cap, "Runtime::load_model failed for: " + path);
            return 2;
        }
        const std::size_t pages = (eff_ctx + 15u) / 16u + 8u;
        if (!rt->init_kv_cache(pages, 16u)) {
            copy_str(err_buf, err_cap, "Runtime::init_kv_cache failed");
            return 3;
        }
        if (!rt->prepare()) {
            copy_str(err_buf, err_cap, "Runtime::prepare failed");
            return 4;
        }

        const auto t1 = std::chrono::steady_clock::now();
        g_load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        g_weight_vram_mb = rt->gpu_weight_bytes() / (1024u * 1024u);
        g_model_path = path;
        g_rt = std::move(rt);
        g_stats = LastStats{};
        copy_str(err_buf, err_cap, "");
        return 0;
    } catch (const std::exception& e) {
        copy_str(err_buf, err_cap, std::string("exception: ") + e.what());
        return 5;
    } catch (...) {
        copy_str(err_buf, err_cap, "unknown exception in bm_load");
        return 6;
    }
}

BM_EXPORT int bm_generate_chat(
    const char* system_prompt,
    const char* user_prompt,
    int max_tokens,
    float temperature,
    bm_token_cb on_tok,
    bm_cancel_cb should_cancel,
    void* user,
    char* err_buf,
    std::size_t err_cap
) {
    if (!g_rt) {
        copy_str(err_buf, err_cap, "no model loaded");
        return 1;
    }
    if (!user_prompt) {
        copy_str(err_buf, err_cap, "empty user prompt");
        return 2;
    }

    try {
        const std::string sys = system_prompt ? std::string(system_prompt) : std::string();
        const std::string usr(user_prompt);
        const std::string formatted = g_rt->format_chat_prompt(sys, usr);
        const int eff_max = (max_tokens > 0) ? max_tokens : 256;

        battlemage::SamplingParams sp;
        sp.temperature = temperature;
        sp.top_p = (temperature > 0.0f) ? 0.95f : 1.0f;
        sp.top_k = (temperature > 0.0f) ? 20 : 0;
        sp.seed = 42;

        g_rt->set_token_hook([&](std::int32_t, std::size_t) -> bool {
            if (should_cancel && should_cancel(user) != 0) return false;
            return true;
        });

        const auto t0 = std::chrono::steady_clock::now();
        bool got_first = false;
        double ttft_ms = 0.0;

        g_rt->generate_stream(formatted, eff_max, sp, [&](const std::string& piece) {
            if (!got_first && !piece.empty()) {
                got_first = true;
                ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            if (on_tok && !piece.empty()) {
                on_tok(piece.data(), piece.size(), user);
            }
        });

        const auto t1 = std::chrono::steady_clock::now();
        g_rt->set_token_hook(nullptr);

        g_stats.prompt_tokens = g_rt->last_prompt_tokens();
        g_stats.decode_tokens = g_rt->last_decode_tokens();
        g_stats.prefill_ms = g_rt->last_prefill_ms();
        g_stats.decode_ms = g_rt->last_decode_ms();
        g_stats.ttft_ms = got_first ? ttft_ms : g_stats.prefill_ms;
        g_stats.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const auto& spec = g_rt->last_spec_stats();
        g_stats.spec_rounds = spec.rounds;
        g_stats.spec_accepted = spec.accepted;

        copy_str(err_buf, err_cap, "");
        return 0;
    } catch (const std::exception& e) {
        g_rt->set_token_hook(nullptr);
        copy_str(err_buf, err_cap, std::string("exception: ") + e.what());
        return 3;
    } catch (...) {
        g_rt->set_token_hook(nullptr);
        copy_str(err_buf, err_cap, "unknown exception in bm_generate_chat");
        return 4;
    }
}

BM_EXPORT int bm_last_stats_json(char* out, std::size_t cap, std::size_t* out_len) {
    const double prefill_tps = (g_stats.prefill_ms > 0.0)
        ? (static_cast<double>(g_stats.prompt_tokens) * 1000.0 / g_stats.prefill_ms)
        : 0.0;
    const double decode_tps = (g_stats.decode_ms > 0.0)
        ? (static_cast<double>(g_stats.decode_tokens) * 1000.0 / g_stats.decode_ms)
        : 0.0;

    std::ostringstream os;
    os << "{\"loaded\":" << (g_rt ? "true" : "false")
       << ",\"model_path\":\"" << json_escape(g_model_path) << "\""
       << ",\"load_ms\":" << static_cast<long long>(g_load_ms + 0.5)
       << ",\"weight_vram_mb\":" << g_weight_vram_mb
       << ",\"prompt_tokens\":" << g_stats.prompt_tokens
       << ",\"decode_tokens\":" << g_stats.decode_tokens
       << ",\"ttft_ms\":" << static_cast<long long>(g_stats.ttft_ms + 0.5)
       << ",\"prefill_ms\":" << static_cast<long long>(g_stats.prefill_ms + 0.5)
       << ",\"prefill_tps\":" << prefill_tps
       << ",\"decode_ms\":" << static_cast<long long>(g_stats.decode_ms + 0.5)
       << ",\"decode_tps\":" << decode_tps
       << ",\"total_ms\":" << static_cast<long long>(g_stats.total_ms + 0.5)
       << ",\"spec_rounds\":" << g_stats.spec_rounds
       << ",\"spec_accepted\":" << g_stats.spec_accepted
       << "}";

    const std::string s = os.str();
    if (out_len) *out_len = s.size();
    if (!out || cap < s.size() + 1) return 1;
    std::memcpy(out, s.data(), s.size() + 1);
    return 0;
}
