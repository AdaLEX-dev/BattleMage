// Thin C-ABI wrapper around battlemage::Runtime for zero-server in-process hosting.
// Does NOT modify any existing Battlemage kernels, runtime, or model code.

#include "runtime.h"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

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

struct ChatMsg {
    std::string role;
    std::string content;
};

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

std::string trim_ws(const std::string& s) {
    std::size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    std::size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

std::string strip_think_blocks(const std::string& s) {
    std::string cur = s;
    for (;;) {
        const std::size_t oi = cur.find("<think>");
        if (oi == std::string::npos) break;
        const std::size_t ci = cur.find("</think>", oi + 7);
        if (ci == std::string::npos) {
            cur.erase(oi);
            break;
        }
        cur.erase(oi, (ci + 8) - oi);
    }
    // Also strip any orphaned closing </think> prefix if present.
    const std::size_t orphan = cur.find("</think>");
    if (orphan != std::string::npos) {
        cur = cur.substr(orphan + 8);
    }
    return trim_ws(cur);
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

// ---- Minimal strict JSON parser for messages_json: [{"role":"...","content":"..."},...] ----

void skip_ws(const char* s, std::size_t n, std::size_t& i) {
    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

bool parse_hex4(const char* s, std::size_t n, std::size_t& i, std::uint32_t& out) {
    if (i + 4 > n) return false;
    std::uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
        const unsigned char c = static_cast<unsigned char>(s[i + k]);
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (c - '0');
        else if (c >= 'a' && c <= 'f') v |= (c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (c - 'A' + 10);
        else return false;
    }
    i += 4;
    out = v;
    return true;
}

bool parse_json_string(const char* s, std::size_t n, std::size_t& i, std::string& out) {
    skip_ws(s, n, i);
    if (i >= n || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < n) {
        const char c = s[i++];
        if (c == '"') return true;
        if (c == '\\') {
            if (i >= n) return false;
            const char e = s[i++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    std::uint32_t cp = 0;
                    if (!parse_hex4(s, n, i, cp)) return false;
                    if (cp >= 0xD800u && cp <= 0xDBFFu && i + 2 <= n && s[i] == '\\' && s[i + 1] == 'u') {
                        std::size_t j = i + 2;
                        std::uint32_t lo = 0;
                        if (parse_hex4(s, n, j, lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            i = j;
                        }
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    out.push_back(e);
                    break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool skip_json_value(const char* s, std::size_t n, std::size_t& i) {
    skip_ws(s, n, i);
    if (i >= n) return false;
    if (s[i] == '"') {
        std::string tmp;
        return parse_json_string(s, n, i, tmp);
    }
    if (s[i] == '{') {
        ++i;
        skip_ws(s, n, i);
        if (i < n && s[i] == '}') { ++i; return true; }
        for (;;) {
            std::string k;
            if (!parse_json_string(s, n, i, k)) return false;
            skip_ws(s, n, i);
            if (i >= n || s[i] != ':') return false;
            ++i;
            if (!skip_json_value(s, n, i)) return false;
            skip_ws(s, n, i);
            if (i >= n) return false;
            if (s[i] == '}') { ++i; return true; }
            if (s[i] != ',') return false;
            ++i;
        }
    }
    if (s[i] == '[') {
        ++i;
        skip_ws(s, n, i);
        if (i < n && s[i] == ']') { ++i; return true; }
        for (;;) {
            if (!skip_json_value(s, n, i)) return false;
            skip_ws(s, n, i);
            if (i >= n) return false;
            if (s[i] == ']') { ++i; return true; }
            if (s[i] != ',') return false;
            ++i;
        }
    }
    while (i < n && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
           s[i] != ' ' && s[i] != '\t' && s[i] != '\r' && s[i] != '\n') {
        ++i;
    }
    return true;
}

bool parse_messages_json(const char* json, std::vector<ChatMsg>& out) {
    out.clear();
    if (!json) return false;
    const std::size_t n = std::strlen(json);
    std::size_t i = 0;
    skip_ws(json, n, i);
    if (i >= n || json[i] != '[') return false;
    ++i;
    skip_ws(json, n, i);
    if (i < n && json[i] == ']') return true;
    for (;;) {
        skip_ws(json, n, i);
        if (i >= n || json[i] != '{') return false;
        ++i;
        ChatMsg msg;
        skip_ws(json, n, i);
        if (i < n && json[i] == '}') {
            ++i;
        } else {
            for (;;) {
                std::string key;
                if (!parse_json_string(json, n, i, key)) return false;
                skip_ws(json, n, i);
                if (i >= n || json[i] != ':') return false;
                ++i;
                if (key == "role") {
                    if (!parse_json_string(json, n, i, msg.role)) return false;
                } else if (key == "content") {
                    if (!parse_json_string(json, n, i, msg.content)) return false;
                } else {
                    if (!skip_json_value(json, n, i)) return false;
                }
                skip_ws(json, n, i);
                if (i >= n) return false;
                if (json[i] == '}') { ++i; break; }
                if (json[i] != ',') return false;
                ++i;
            }
        }
        msg.role = to_lower(trim_ws(msg.role));
        if (!msg.role.empty()) {
            out.push_back(std::move(msg));
        }
        skip_ws(json, n, i);
        if (i >= n) return false;
        if (json[i] == ']') return true;
        if (json[i] != ',') return false;
        ++i;
    }
}

// ---- Exact multi-turn chat template formatting ----
// Fixes Qwen4's broken " thinking" literal in tokenizer.cpp without editing tokenizer.cpp.

std::string format_messages_prompt(
    const battlemage::Tokenizer& tok,
    const std::string& system_prompt,
    const std::vector<ChatMsg>& msgs,
    bool enable_thinking,
    bool& out_prefilled_think_open
) {
    out_prefilled_think_open = false;

    const bool has_chatml = tok.has_token("<|im_start|>") && tok.has_token("<|im_end|>");
    if (has_chatml) {
        const bool has_think = tok.has_token("<think>") && tok.has_token("</think>");
        const bool is_qwen4_tpl =
            has_think ||
            (tok.chat_template().find("Reasoning effort is set to") != std::string::npos);

        std::string out;
        std::string tools_section;
        std::string extra_system = trim_ws(system_prompt);
        // Extract leading "# Tools" block generated by bridge/protocol.py so it lives inside
        // Qwen4's first system turn right after "Reasoning effort is set to <effort>."
        // (matching Qwen4's Jinja chat_template exactly).
        if (is_qwen4_tpl && extra_system.rfind("# Tools", 0) == 0) {
            const std::string end_marker = "Never invent tool output.";
            const std::size_t em = extra_system.find(end_marker);
            if (em != std::string::npos) {
                const std::size_t split = em + end_marker.size();
                tools_section = trim_ws(extra_system.substr(0, split));
                extra_system = trim_ws(extra_system.substr(split));
            } else {
                const std::size_t tc = extra_system.find("</tools>");
                if (tc != std::string::npos) {
                    const std::size_t tc_end = extra_system.find("</tool_call>", tc);
                    const std::size_t split = (tc_end != std::string::npos) ? (tc_end + 12) : (tc + 8);
                    tools_section = trim_ws(extra_system.substr(0, split));
                    extra_system = trim_ws(extra_system.substr(split));
                }
            }
        }
        if (is_qwen4_tpl) {
            out += "<|im_start|>system\nReasoning effort is set to ";
            out += (enable_thinking ? "high" : "off");
            out += ".";
            if (!tools_section.empty()) {
                out += "\n\n" + tools_section;
            }
            out += "<|im_end|>\n";
        }
        // Merge all system/developer messages into a single <|im_start|>system block.
        std::string merged_sys = extra_system;
        for (const auto& m : msgs) {
            if (m.role == "system" || m.role == "developer") {
                const std::string mc = trim_ws(m.content);
                if (!mc.empty()) {
                    if (!merged_sys.empty()) merged_sys += "\n\n";
                    merged_sys += mc;
                }
            }
        }
        if (!merged_sys.empty()) {
            out += "<|im_start|>system\n" + merged_sys + "<|im_end|>\n";
        }
        for (const auto& m : msgs) {
            if (m.role == "system" || m.role == "developer") {
                continue;
            } else if (m.role == "user") {
                out += "<|im_start|>user\n" + m.content + "<|im_end|>\n";
            } else if (m.role == "assistant") {
                // Qwen4 preserve_thinking=false on prior turns: strip internal reasoning cleanly.
                const std::string ans = strip_think_blocks(m.content);
                out += "<|im_start|>assistant\n";
                if (has_think) {
                    out += "<think></think>";
                }
                out += ans;
                out += "<|im_end|>\n";
            } else if (m.role == "tool") {
                out += "<|im_start|>tool\n" + m.content + "\n<|im_end|>\n";
            }
        }
        out += "<|im_start|>assistant\n";
        if (has_think) {
            if (enable_thinking) {
                out += "<think>";
                out_prefilled_think_open = true;
            } else {
                out += "<think></think>";
                out_prefilled_think_open = false;
            }
        }
        return out;
    }

    // Llama-3 Instruct multi-turn format
    if (tok.chat_template().find("<|start_header_id|>") != std::string::npos ||
        tok.has_token("<|start_header_id|>")) {
        std::string out;
        if (system_prompt.empty()) {
            out += "<|start_header_id|>system<|end_header_id|>\n\n"
                   "Cutting Knowledge Date: December 2023\n"
                   "Today Date: 26 Jul 2024\n\n<|eot_id|>";
        } else {
            out += "<|start_header_id|>system<|end_header_id|>\n\n" + system_prompt + "<|eot_id|>";
        }
        for (const auto& m : msgs) {
            if (m.role == "system") {
                out += "<|start_header_id|>system<|end_header_id|>\n\n" + m.content + "<|eot_id|>";
            } else if (m.role == "user") {
                out += "<|start_header_id|>user<|end_header_id|>\n\n" + m.content + "<|eot_id|>";
            } else if (m.role == "assistant") {
                out += "<|start_header_id|>assistant<|end_header_id|>\n\n" + strip_think_blocks(m.content) + "<|eot_id|>";
            } else if (m.role == "tool") {
                out += "<|start_header_id|>ipython<|end_header_id|>\n\n" + m.content + "<|eot_id|>";
            }
        }
        out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        return out;
    }

    // Fallback plain chat format
    std::string out;
    if (!system_prompt.empty()) {
        out += "System: " + system_prompt + "\n";
    }
    for (const auto& m : msgs) {
        if (m.role == "system") out += "System: " + m.content + "\n";
        else if (m.role == "user") out += "User: " + m.content + "\n";
        else if (m.role == "assistant") out += "Assistant: " + strip_think_blocks(m.content) + "\n";
        else if (m.role == "tool") out += "Tool: " + m.content + "\n";
    }
    out += "Assistant:";
    return out;
}

typedef void (*bm_token_cb)(const char* text, std::size_t len, void* user);
typedef int (*bm_cancel_cb)(void* user);

int run_generation_internal(
    const std::string& system_prompt,
    std::vector<ChatMsg> msgs,
    int max_tokens,
    float temperature,
    bool enable_thinking,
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
    const battlemage::Tokenizer* tok = g_rt->tokenizer();
    if (!tok) {
        copy_str(err_buf, err_cap, "no tokenizer loaded");
        return 2;
    }
    if (msgs.empty()) {
        copy_str(err_buf, err_cap, "empty messages list");
        return 3;
    }

    try {
        bool prefilled_think_open = false;
        std::string formatted = format_messages_prompt(*tok, system_prompt, msgs, enable_thinking, prefilled_think_open);

        // Trim oldest non-last messages in pairs if prompt exceeds ~85% of target context.
        const std::size_t ctx_cap = (g_rt->target_context() > 0) ? g_rt->target_context() : 4096u;
        const std::size_t max_prompt_toks = (ctx_cap * 85u) / 100u;
        while (msgs.size() > 1 && g_rt->tokenize(formatted).size() > max_prompt_toks) {
            if (msgs.size() > 2) {
                msgs.erase(msgs.begin(), msgs.begin() + 2);
            } else {
                msgs.erase(msgs.begin());
            }
            formatted = format_messages_prompt(*tok, system_prompt, msgs, enable_thinking, prefilled_think_open);
        }

        const int think_start_id = tok->has_token("<think>") ? tok->token_to_id("<think>") : -1;
        const int think_end_id = tok->has_token("</think>") ? tok->token_to_id("</think>") : -1;
        const int tool_open_id = tok->has_token("<tool_call>") ? tok->token_to_id("<tool_call>") : -1;
        const int tool_close_id = tok->has_token("</tool_call>") ? tok->token_to_id("</tool_call>") : -1;
        const int eff_max = (max_tokens > 0) ? max_tokens : 256;

        battlemage::SamplingParams sp;
        sp.temperature = temperature;
        sp.top_p = (temperature > 0.0f) ? 0.95f : 1.0f;
        sp.top_k = (temperature > 0.0f) ? 20 : 0;
        if (temperature > 0.0f) {
            static std::atomic<std::uint64_t> s_rng_ctr{0};
            const std::uint64_t now = static_cast<std::uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count());
            const std::uint64_t seq = s_rng_ctr.fetch_add(1u, std::memory_order_relaxed);
            sp.seed = static_cast<int>((now ^ (seq * 0x9E3779B97F4A7C15ull)) & 0x7FFFFFFFull);
        } else {
            sp.seed = 42;
        }

        const auto t0 = std::chrono::steady_clock::now();
        bool got_first = false;
        bool emitted_think_open = false;
        double ttft_ms = 0.0;

        auto ensure_think_open = [&]() {
            if (prefilled_think_open && !emitted_think_open) {
                emitted_think_open = true;
                if (on_tok) on_tok("<think>", 7, user);
            }
        };

        g_rt->set_token_hook([&](std::int32_t tid, std::size_t) -> bool {
            if (tid == think_end_id && think_end_id >= 0 && on_tok) {
                if (!got_first) {
                    got_first = true;
                    ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                }
                ensure_think_open();
                on_tok("</think>", 8, user);
            } else if (tid == think_start_id && think_start_id >= 0 && on_tok) {
                if (!got_first) {
                    got_first = true;
                    ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                }
                if (!emitted_think_open) {
                    emitted_think_open = true;
                    on_tok("<think>", 7, user);
                }
            } else if (tid == tool_open_id && tool_open_id >= 0 && on_tok) {
                if (!got_first) {
                    got_first = true;
                    ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                }
                ensure_think_open();
                on_tok("<tool_call>", 11, user);
            } else if (tid == tool_close_id && tool_close_id >= 0 && on_tok) {
                if (!got_first) {
                    got_first = true;
                    ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                }
                ensure_think_open();
                on_tok("</tool_call>", 12, user);
            }
            if (should_cancel && should_cancel(user) != 0) return false;
            return true;
        });

        g_rt->generate_stream(formatted, eff_max, sp, [&](const std::string& piece) {
            if (!got_first && !piece.empty()) {
                got_first = true;
                ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            if (on_tok && !piece.empty()) {
                ensure_think_open();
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
        return 4;
    } catch (...) {
        g_rt->set_token_hook(nullptr);
        copy_str(err_buf, err_cap, "unknown exception in bm_generate");
        return 5;
    }
}

} // namespace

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
    if (!user_prompt) {
        copy_str(err_buf, err_cap, "empty user prompt");
        return 2;
    }
    const std::string sys = system_prompt ? std::string(system_prompt) : std::string();
    std::vector<ChatMsg> msgs;
    msgs.push_back(ChatMsg{"user", std::string(user_prompt)});
    return run_generation_internal(sys, std::move(msgs), max_tokens, temperature, true,
                                   on_tok, should_cancel, user, err_buf, err_cap);
}

BM_EXPORT int bm_generate_messages(
    const char* system_prompt,
    const char* messages_json,
    int max_tokens,
    float temperature,
    int enable_thinking,
    bm_token_cb on_tok,
    bm_cancel_cb should_cancel,
    void* user,
    char* err_buf,
    std::size_t err_cap
) {
    if (!messages_json) {
        copy_str(err_buf, err_cap, "empty messages_json");
        return 2;
    }
    std::vector<ChatMsg> msgs;
    if (!parse_messages_json(messages_json, msgs) || msgs.empty()) {
        copy_str(err_buf, err_cap, "invalid or empty messages_json");
        return 3;
    }
    const std::string sys = system_prompt ? std::string(system_prompt) : std::string();
    return run_generation_internal(sys, std::move(msgs), max_tokens, temperature,
                                   enable_thinking != 0,
                                   on_tok, should_cancel, user, err_buf, err_cap);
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
