#pragma once

// Minimal loopback-only (127.0.0.1) OpenAI-compatible HTTP + SSE server for Battlemage.
// Supports /v1/chat/completions, /v1/completions, /v1/models, /health, /v1/plan
// with JSON grammar bitmask (CPU logits hook), reasoning-budget truncation, and
// ToolLoopGuard canonical-JSON repetition guard.

#include "runtime.h"

#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#endif

namespace battlemage {

struct ApiServerOptions {
    int port = 8080;
    int thinking_budget_default = 0;       // 0 = unlimited
    std::string thinking_budget_message = "\n[thinking budget reached]\n";
    int tool_loop_guard_default = 0;       // 0 = disabled; N>=2 = abort on N-th repeat
    std::string grammar_default = "none";  // "none" | "json"
};

// ---------- Minimal JSON value/parser ----------
namespace api_detail {

struct JVal {
    enum class Kind { Null, Bool, Num, Str, Arr, Obj } kind = Kind::Null;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;

    bool is_obj() const { return kind == Kind::Obj; }
    bool is_arr() const { return kind == Kind::Arr; }
    bool is_str() const { return kind == Kind::Str; }
    bool is_num() const { return kind == Kind::Num; }
    const JVal* get(const std::string& k) const {
        if (kind != Kind::Obj) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

inline std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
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

class MiniJsonParser {
public:
    explicit MiniJsonParser(const std::string& src) : s_(src), p_(0) {}
    bool parse(JVal& out) {
        skip_ws();
        if (!parse_value(out)) return false;
        skip_ws();
        return p_ == s_.size();
    }
private:
    const std::string& s_;
    std::size_t p_;
    void skip_ws() { while (p_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[p_]))) ++p_; }
    bool parse_value(JVal& out) {
        skip_ws();
        if (p_ >= s_.size()) return false;
        const char c = s_[p_];
        if (c == '{') return parse_obj(out);
        if (c == '[') return parse_arr(out);
        if (c == '"') {
            out.kind = JVal::Kind::Str;
            return parse_str(out.s);
        }
        if (c == 't' && s_.compare(p_, 4, "true") == 0) { out.kind = JVal::Kind::Bool; out.b = true; p_ += 4; return true; }
        if (c == 'f' && s_.compare(p_, 5, "false") == 0) { out.kind = JVal::Kind::Bool; out.b = false; p_ += 5; return true; }
        if (c == 'n' && s_.compare(p_, 4, "null") == 0) { out.kind = JVal::Kind::Null; p_ += 4; return true; }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            const char* start = s_.c_str() + p_;
            char* end = nullptr;
            out.n = std::strtod(start, &end);
            if (end == start) return false;
            p_ = static_cast<std::size_t>(end - s_.c_str());
            out.kind = JVal::Kind::Num;
            return true;
        }
        return false;
    }
    bool parse_str(std::string& out) {
        if (p_ >= s_.size() || s_[p_] != '"') return false;
        ++p_;
        out.clear();
        while (p_ < s_.size()) {
            char c = s_[p_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= s_.size()) return false;
                char e = s_[p_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p_ + 4 > s_.size()) return false;
                        unsigned code = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = s_[p_++];
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(h - 'A' + 10);
                            else return false;
                        }
                        if (code < 0x80) out.push_back(static_cast<char>(code));
                        else if (code < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        }
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool parse_arr(JVal& out) {
        out.kind = JVal::Kind::Arr;
        out.arr.clear();
        ++p_;
        skip_ws();
        if (p_ < s_.size() && s_[p_] == ']') { ++p_; return true; }
        for (;;) {
            JVal v;
            if (!parse_value(v)) return false;
            out.arr.push_back(std::move(v));
            skip_ws();
            if (p_ >= s_.size()) return false;
            if (s_[p_] == ']') { ++p_; return true; }
            if (s_[p_] != ',') return false;
            ++p_;
        }
    }
    bool parse_obj(JVal& out) {
        out.kind = JVal::Kind::Obj;
        out.obj.clear();
        ++p_;
        skip_ws();
        if (p_ < s_.size() && s_[p_] == '}') { ++p_; return true; }
        for (;;) {
            skip_ws();
            std::string k;
            if (!parse_str(k)) return false;
            skip_ws();
            if (p_ >= s_.size() || s_[p_] != ':') return false;
            ++p_;
            JVal v;
            if (!parse_value(v)) return false;
            out.obj.emplace(std::move(k), std::move(v));
            skip_ws();
            if (p_ >= s_.size()) return false;
            if (s_[p_] == '}') { ++p_; return true; }
            if (s_[p_] != ',') return false;
            ++p_;
        }
    }
};

// ---------- Incremental JSON grammar state (token-level validator) ----------
struct JsonGrammar {
    bool object_only = false;
    bool in_string = false;
    bool escape = false;
    bool in_number = false;
    int num_stage = 0; // 0=start, 1=after '-', 2=after '0', 3=int digits, 4=after '.', 5=frac digits, 6=after 'e/E', 7=after exp sign, 8=exp digits
    bool in_literal = false;
    std::string lit_buf;
    bool expect_value = true;      // expecting a value (root or after : , [)
    bool expect_key_or_end = false;
    bool expect_colon = false;
    bool expect_comma_or_end = false;
    char ctx_stack[64] = {};
    int ctx_depth = 0;             // 0 = root
    bool root_done = false;
    bool started = false;

    bool valid_after(const std::string& tok) const {
        JsonGrammar st = *this;
        for (unsigned char c : tok) {
            if (!st.step(static_cast<char>(c))) return false;
        }
        return true;
    }
    void advance(const std::string& tok) {
        for (unsigned char c : tok) {
            if (!step(static_cast<char>(c))) break;
        }
    }
    bool complete() const {
        if (in_string || in_literal || ctx_depth != 0) return false;
        if (in_number) return num_stage == 2 || num_stage == 3 || num_stage == 5 || num_stage == 8;
        return root_done;
    }

private:
    static bool literal_prefix(const std::string& b) {
        return std::string("true").compare(0, b.size(), b) == 0 ||
               std::string("false").compare(0, b.size(), b) == 0 ||
               std::string("null").compare(0, b.size(), b) == 0;
    }
    static bool literal_complete(const std::string& b) {
        return b == "true" || b == "false" || b == "null";
    }
    void finish_value() {
        expect_value = false;
        expect_comma_or_end = true;
        if (ctx_depth == 0) root_done = true;
    }
    bool step(char c) {
        if (in_string) {
            if (escape) { escape = false; return true; }
            if (c == '\\') { escape = true; return true; }
            if (c == '"') {
                in_string = false;
                if (ctx_depth > 0 && ctx_stack[ctx_depth - 1] == '{' && expect_key_or_end) {
                    // finished an object key
                    expect_key_or_end = false;
                    expect_colon = true;
                    expect_comma_or_end = false;
                } else {
                    expect_value = false;
                    expect_comma_or_end = true;
                    if (ctx_depth == 0) root_done = true;
                }
                return true;
            }
            if (static_cast<unsigned char>(c) < 0x20) return false;
            return true;
        }
        if (in_literal) {
            lit_buf.push_back(c);
            if (literal_complete(lit_buf)) {
                in_literal = false;
                finish_value();
                return true;
            }
            if (literal_prefix(lit_buf)) return true;
            return false;
        }
        if (in_number) {
            const bool is_dig = (c >= '0' && c <= '9');
            switch (num_stage) {
                case 1: // after '-'
                    if (c == '0') { num_stage = 2; return true; }
                    if (is_dig) { num_stage = 3; return true; }
                    return false;
                case 2: // after leading '0'
                    if (c == '.') { num_stage = 4; return true; }
                    if (c == 'e' || c == 'E') { num_stage = 6; return true; }
                    break;
                case 3: // int digits
                    if (is_dig) return true;
                    if (c == '.') { num_stage = 4; return true; }
                    if (c == 'e' || c == 'E') { num_stage = 6; return true; }
                    break;
                case 4: // after '.'
                    if (is_dig) { num_stage = 5; return true; }
                    return false;
                case 5: // frac digits
                    if (is_dig) return true;
                    if (c == 'e' || c == 'E') { num_stage = 6; return true; }
                    break;
                case 6: // after 'e/E'
                    if (c == '+' || c == '-') { num_stage = 7; return true; }
                    if (is_dig) { num_stage = 8; return true; }
                    return false;
                case 7: // after exp sign
                    if (is_dig) { num_stage = 8; return true; }
                    return false;
                case 8: // exp digits
                    if (is_dig) return true;
                    break;
                default:
                    return false;
            }
            in_number = false;
            num_stage = 0;
            if (ctx_depth == 0) {
                root_done = true;
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n') return true;
                return false;
            }
            expect_value = false;
            expect_comma_or_end = true;
            // fall through to handle delimiter/whitespace
        }
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') return true;
        if (root_done) return false;
        started = true;
        if (expect_colon) {
            if (c != ':') return false;
            expect_colon = false;
            expect_value = true;
            return true;
        }
        if (expect_comma_or_end) {
            if (c == ',') {
                expect_comma_or_end = false;
                if (ctx_depth == 0) return false;
                char top = ctx_stack[ctx_depth - 1];
                if (top == '{') { expect_key_or_end = true; expect_colon = false; }
                else if (top == '[') { expect_value = true; }
                else return false;
                return true;
            }
            if (c == '}' || c == ']') {
                if (ctx_depth == 0) return false;
                char top = ctx_stack[ctx_depth - 1];
                if ((top == '{' && c != '}') || (top == '[' && c != ']')) return false;
                --ctx_depth;
                expect_comma_or_end = true;
                expect_key_or_end = false;
                expect_colon = false;
                if (ctx_depth == 0) root_done = true;
                return true;
            }
            return false;
        }
        if (expect_value) {
            if (object_only && ctx_depth == 0) {
                if (c == '{') {
                    ctx_stack[ctx_depth++] = c;
                    expect_value = false;
                    expect_comma_or_end = false;
                    expect_key_or_end = true;
                    return true;
                }
                return false;
            }
            if (c == '{' || c == '[') {
                if (ctx_depth >= 64) return false;
                ctx_stack[ctx_depth++] = c;
                expect_value = false;
                expect_comma_or_end = false;
                if (c == '{') expect_key_or_end = true;
                return true;
            }
            if (c == '"') {
                in_string = true;
                escape = false;
                return true;
            }
            if (c == '-') {
                in_number = true;
                num_stage = 1;
                return true;
            }
            if (c == '0') {
                in_number = true;
                num_stage = 2;
                return true;
            }
            if (c >= '1' && c <= '9') {
                in_number = true;
                num_stage = 3;
                return true;
            }
            if (c == 't' || c == 'f' || c == 'n') {
                in_literal = true;
                lit_buf.assign(1, c);
                if (!literal_prefix(lit_buf)) return false;
                if (literal_complete(lit_buf)) {
                    in_literal = false;
                    finish_value();
                }
                return true;
            }
            return false;
        }
        if (expect_key_or_end) {
            if (c == '}' && ctx_depth > 0 && ctx_stack[ctx_depth - 1] == '{') {
                --ctx_depth;
                expect_key_or_end = false;
                expect_colon = false;
                expect_comma_or_end = true;
                if (ctx_depth == 0) root_done = true;
                return true;
            }
            if (c == '"') {
                in_string = true;
                escape = false;
                return true;
            }
            return false;
        }
        return true;
    }
};

// ---------- ToolLoopGuard: detect repeated canonical JSON / repeated text loops ----------
class ToolLoopGuard {
public:
    explicit ToolLoopGuard(int max_repeats = 0) : max_repeats_(max_repeats) {}
    void reset() {
        seen_.clear();
        text_.clear();
        last_piece_.clear();
        consecutive_ = 0;
    }
    // Feed a chunk of emitted text. Returns true if a loop is detected.
    bool feed(const std::string& piece) {
        if (max_repeats_ <= 1) return false;
        if (piece.empty()) return false;
        if (piece == last_piece_) {
            ++consecutive_;
            if (consecutive_ >= max_repeats_) return true;
        } else {
            last_piece_ = piece;
            consecutive_ = 1;
        }
        text_ += piece;
        if (text_.size() > 65536) text_.erase(0, text_.size() - 32768);
        // Extract balanced JSON objects from recently appended text and count normalized duplicates.
        if (piece.find('{') == std::string::npos && text_.size() > 4096) return false;
        check_json_objects();
        return tripped_;
    }
    bool tripped() const { return tripped_; }
private:
    int max_repeats_ = 0;
    bool tripped_ = false;
    std::map<std::string, int> seen_;
    std::string text_;
    std::string last_piece_;
    int consecutive_ = 0;

    static std::string canonicalize(const std::string& js) {
        std::string out;
        out.reserve(js.size());
        bool in_str = false, esc = false;
        for (char c : js) {
            if (in_str) {
                out.push_back(c);
                if (esc) { esc = false; }
                else if (c == '\\') { esc = true; }
                else if (c == '"') { in_str = false; }
            } else {
                if (c == '"') { in_str = true; out.push_back(c); }
                else if (!std::isspace(static_cast<unsigned char>(c))) out.push_back(c);
            }
        }
        return out;
    }
    void check_json_objects() {
        const std::size_t n = text_.size();
        const std::size_t begin = n > 4096 ? n - 2048 : 0;
        for (std::size_t i = begin; i < n; ++i) {
            if (text_[i] != '{') continue;
            int depth = 0;
            bool in_str = false, esc = false;
            std::size_t j = i;
            for (; j < n; ++j) {
                char c = text_[j];
                if (in_str) {
                    if (esc) esc = false;
                    else if (c == '\\') esc = true;
                    else if (c == '"') in_str = false;
                } else {
                    if (c == '"') in_str = true;
                    else if (c == '{') ++depth;
                    else if (c == '}') {
                        --depth;
                        if (depth == 0) break;
                    }
                }
            }
            if (j < n && depth == 0 && j > i + 1) {
                const std::string canon = canonicalize(text_.substr(i, j - i + 1));
                if (canon.size() >= 4) {
                    // Avoid counting trivial nested boilerplate of a single object more than once.
                    if (canon.find(':') != std::string::npos) {
                        int& cnt = seen_[canon];
                        if (cnt == 0) ++cnt;
                        // Only count occurrences that start at increasing positions.
                        if (last_counted_pos_[canon] != i) {
                            ++cnt;
                            last_counted_pos_[canon] = i;
                        }
                        if (cnt >= max_repeats_) { tripped_ = true; return; }
                    }
                }
                i = j;
            }
        }
    }
    std::map<std::string, std::size_t> last_counted_pos_;
};

#ifdef _WIN32
inline bool send_all(SOCKET s, const char* data, std::size_t len) {
    std::size_t sent = 0;
    while (sent < len) {
        int n = ::send(s, data + sent, static_cast<int>(std::min<std::size_t>(len - sent, 1u << 20)), 0);
        if (n <= 0) return false;
        sent += static_cast<std::size_t>(n);
    }
    return true;
}
inline bool send_all(SOCKET s, const std::string& str) { return send_all(s, str.data(), str.size()); }

inline std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

inline bool run_loopback_api(Runtime& rt, const ApiServerOptions& opt) {
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::cerr << "api: WSAStartup failed\n";
        return false;
    }
    SOCKET ls = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (ls == INVALID_SOCKET) {
        std::cerr << "api: socket failed\n";
        WSACleanup();
        return false;
    }
    BOOL yes = TRUE;
    ::setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<u_short>(opt.port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::cerr << "api: bind 127.0.0.1:" << opt.port << " failed\n";
        ::closesocket(ls);
        WSACleanup();
        return false;
    }
    if (::listen(ls, 8) != 0) {
        std::cerr << "api: listen failed\n";
        ::closesocket(ls);
        WSACleanup();
        return false;
    }
    std::cout << "[API] Listening on http://127.0.0.1:" << opt.port << "/v1/chat/completions (loopback only)\n";
    std::cout.flush();

    // Pre-decode vocab pieces once (BPE 'Ġ'/'Ċ' -> real UTF-8 ' '/'\n') for fast grammar masking.
    std::vector<std::string> decoded_vocab;
    if (const Tokenizer* tok = rt.tokenizer()) {
        const std::size_t vs = tok->vocab_size();
        const int bos = tok->bos_id();
        const int eos = tok->eos_id();
        decoded_vocab.resize(vs);
        for (std::size_t i = 0; i < vs; ++i) {
            const int id = static_cast<int>(i);
            if (id == bos || id == eos) continue;
            decoded_vocab[i] = tok->decode({id}, true);
        }
    }

    for (;;) {
        SOCKET cs = ::accept(ls, nullptr, nullptr);
        if (cs == INVALID_SOCKET) continue;
        DWORD rcv_to = 60000;
        ::setsockopt(cs, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rcv_to), sizeof(rcv_to));

        // Read headers
        std::string raw;
        char buf[8192];
        std::size_t hdr_end = std::string::npos;
        while (hdr_end == std::string::npos && raw.size() < (1u << 20)) {
            int n = ::recv(cs, buf, sizeof(buf), 0);
            if (n <= 0) break;
            raw.append(buf, static_cast<std::size_t>(n));
            hdr_end = raw.find("\r\n\r\n");
        }
        if (hdr_end == std::string::npos) { ::closesocket(cs); continue; }
        const std::string hdr = raw.substr(0, hdr_end);
        std::string body = raw.substr(hdr_end + 4);

        // Parse request line + headers
        std::istringstream hs(hdr);
        std::string req_line;
        std::getline(hs, req_line);
        if (!req_line.empty() && req_line.back() == '\r') req_line.pop_back();
        std::string method, path, version;
        {
            std::istringstream rl(req_line);
            rl >> method >> path >> version;
        }
        std::size_t content_len = 0;
        {
            std::string line;
            while (std::getline(hs, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                auto colon = line.find(':');
                if (colon == std::string::npos) continue;
                std::string k = lower(line.substr(0, colon));
                std::string v = line.substr(colon + 1);
                while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
                if (k == "content-length") {
                    try { content_len = static_cast<std::size_t>(std::strtoull(v.c_str(), nullptr, 10)); } catch (...) {}
                }
            }
        }
        while (body.size() < content_len && raw.size() < (64u << 20)) {
            int n = ::recv(cs, buf, sizeof(buf), 0);
            if (n <= 0) break;
            body.append(buf, static_cast<std::size_t>(n));
        }

        auto send_http = [&](int code, const char* ctype, const std::string& resp) {
            std::ostringstream os;
            os << "HTTP/1.1 " << code << (code == 200 ? " OK" : code == 400 ? " Bad Request" : code == 404 ? " Not Found" : " Error") << "\r\n"
               << "Content-Type: " << ctype << "\r\n"
               << "Content-Length: " << resp.size() << "\r\n"
               << "Connection: close\r\n\r\n"
               << resp;
            send_all(cs, os.str());
        };

        const std::string route = path.substr(0, path.find('?'));
        if (method == "GET" && route == "/health") {
            send_http(200, "application/json", "{\"status\":\"ok\",\"engine\":\"battlemage\"}");
            ::closesocket(cs);
            continue;
        }
        if (method == "GET" && route == "/v1/models") {
            send_http(200, "application/json",
                      "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4-35b-a3b\",\"object\":\"model\",\"owned_by\":\"battlemage\"}]}");
            ::closesocket(cs);
            continue;
        }
        if (method == "GET" && route == "/v1/plan") {
            const ModelSeams seams = rt.model_seams();
            std::ostringstream js;
            js << "{\"seams\":\"" << json_escape(seams.summary()) << "\",\"layers\":" << seams.n_layers
               << ",\"embd\":" << seams.embd_dim << ",\"vocab\":" << seams.vocab_size
               << ",\"hc_streams\":" << seams.residual.streams
               << ",\"n_expert\":" << seams.moe.n_expert << ",\"n_used\":" << seams.moe.n_used
               << ",\"thinking_budget_default\":" << opt.thinking_budget_default
               << ",\"tool_loop_guard_default\":" << opt.tool_loop_guard_default << "}";
            send_http(200, "application/json", js.str());
            ::closesocket(cs);
            continue;
        }
        if (method != "POST" || (route != "/v1/chat/completions" && route != "/v1/completions")) {
            send_http(404, "application/json", "{\"error\":{\"message\":\"not found\"}}");
            ::closesocket(cs);
            continue;
        }

        JVal req;
        MiniJsonParser parser(body);
        if (!parser.parse(req) || !req.is_obj()) {
            send_http(400, "application/json", "{\"error\":{\"message\":\"invalid JSON body\"}}");
            ::closesocket(cs);
            continue;
        }

        // ---- Extract prompt ----
        std::string prompt;
        if (route == "/v1/completions") {
            if (const JVal* pv = req.get("prompt"); pv && pv->is_str()) prompt = pv->s;
        } else {
            auto lower_str = [](std::string s) {
                for (char& c : s) {
                    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
                }
                return s;
            };
            auto dump_jval = [](const auto& self, const JVal& v, std::string& out) -> void {
                switch (v.kind) {
                    case JVal::Kind::Null: out += "null"; break;
                    case JVal::Kind::Bool: out += (v.b ? "true" : "false"); break;
                    case JVal::Kind::Num: {
                        char buf[64];
                        std::snprintf(buf, sizeof(buf), "%.17g", v.n);
                        out += buf;
                        break;
                    }
                    case JVal::Kind::Str:
                        out.push_back('"');
                        out += json_escape(v.s);
                        out.push_back('"');
                        break;
                    case JVal::Kind::Arr:
                        out.push_back('[');
                        for (std::size_t i = 0; i < v.arr.size(); ++i) {
                            if (i > 0) out.push_back(',');
                            self(self, v.arr[i], out);
                        }
                        out.push_back(']');
                        break;
                    case JVal::Kind::Obj:
                        out.push_back('{');
                        bool first = true;
                        for (const auto& kv : v.obj) {
                            if (!first) out.push_back(',');
                            first = false;
                            out.push_back('"');
                            out += json_escape(kv.first);
                            out += "\":";
                            self(self, kv.second, out);
                        }
                        out.push_back('}');
                        break;
                }
            };
            bool enable_thinking = true;
            if (const JVal* re = req.get("reasoning_effort"); re && re->is_str()) {
                const std::string e = lower_str(re->s);
                if (e == "off" || e == "none") enable_thinking = false;
                else if (e == "low" || e == "medium" || e == "high" || e == "xhigh") enable_thinking = true;
            }
            if (const JVal* et = req.get("enable_thinking"); et && et->kind == JVal::Kind::Bool) {
                enable_thinking = et->b;
            }
            if (const JVal* th = req.get("thinking")) {
                if (th->kind == JVal::Kind::Bool) {
                    enable_thinking = th->b;
                } else if (th->is_obj()) {
                    if (const JVal* tt = th->get("type"); tt && tt->is_str()) {
                        const std::string tv = lower_str(tt->s);
                        if (tv == "disabled" || tv == "off") enable_thinking = false;
                        else if (tv == "enabled" || tv == "on") enable_thinking = true;
                    }
                }
            }

            const Tokenizer* tok = rt.tokenizer();
            const bool has_chatml = tok && tok->has_token("<|im_start|>") && tok->has_token("<|im_end|>");
            if (has_chatml) {
                const bool has_think = tok->has_token("<think>") && tok->has_token("</think>");
                const bool is_qwen4_tpl =
                    has_think ||
                    (tok->chat_template().find("Reasoning effort is set to") != std::string::npos);

                std::string merged_sys;
                std::vector<std::pair<std::string, std::string>> turns;
                if (const JVal* mv = req.get("messages"); mv && mv->is_arr()) {
                    for (const auto& m : mv->arr) {
                        if (!m.is_obj()) continue;
                        const JVal* rv = m.get("role");
                        const JVal* cv = m.get("content");
                        std::string role = lower_str((rv && rv->is_str()) ? rv->s : "user");
                        std::string content;
                        if (cv && cv->is_str()) content = cv->s;
                        else if (cv && cv->is_arr()) {
                            for (const auto& part : cv->arr) {
                                if (part.is_obj()) {
                                    if (const JVal* tv = part.get("text"); tv && tv->is_str()) content += tv->s;
                                }
                            }
                        }
                        if (role == "system" || role == "developer") {
                            if (!content.empty()) {
                                if (!merged_sys.empty()) merged_sys += "\n\n";
                                merged_sys += content;
                            }
                        } else {
                            turns.emplace_back(std::move(role), std::move(content));
                        }
                    }
                }
                std::string tools_block;
                if (const JVal* tools = req.get("tools"); tools && tools->is_arr() && !tools->arr.empty()) {
                    tools_block =
                        "# Tools\n\n"
                        "You may call one or more functions to assist with the user query.\n\n"
                        "You are provided with function signatures within <tools></tools> XML tags:\n"
                        "<tools>\n";
                    for (const auto& t : tools->arr) {
                        dump_jval(dump_jval, t, tools_block);
                        tools_block.push_back('\n');
                    }
                    tools_block +=
                        "</tools>\n\n"
                        "If you choose to call a function, use exactly this format:\n"
                        "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
                        "{parameter-value}\n</parameter>\n</function>\n</tool_call>";
                }
                if (is_qwen4_tpl) {
                    prompt += "<|im_start|>system\nReasoning effort is set to ";
                    prompt += (enable_thinking ? "high" : "off");
                    prompt += ".";
                    if (!tools_block.empty()) prompt += "\n\n" + tools_block;
                    prompt += "<|im_end|>\n";
                } else if (!tools_block.empty()) {
                    if (!merged_sys.empty()) merged_sys = tools_block + "\n\n" + merged_sys;
                    else merged_sys = tools_block;
                }
                if (!merged_sys.empty()) {
                    prompt += "<|im_start|>system\n" + merged_sys + "<|im_end|>\n";
                }
                for (const auto& turn : turns) {
                    if (turn.first == "user") {
                        prompt += "<|im_start|>user\n" + turn.second + "<|im_end|>\n";
                    } else if (turn.first == "assistant") {
                        std::string ans = turn.second;
                        if (has_think) {
                            const std::size_t ci = ans.find("</think>");
                            if (ci != std::string::npos) ans = ans.substr(ci + 8);
                        }
                        prompt += "<|im_start|>assistant\n";
                        if (has_think) prompt += "<think></think>";
                        prompt += ans + "<|im_end|>\n";
                    } else if (turn.first == "tool" || turn.first == "function") {
                        prompt += "<|im_start|>tool\n" + turn.second + "\n<|im_end|>\n";
                    } else {
                        prompt += "<|im_start|>user\n" + turn.second + "<|im_end|>\n";
                    }
                }
                prompt += "<|im_start|>assistant\n";
                if (has_think) {
                    prompt += enable_thinking ? "<think>" : "<think></think>";
                }
            } else {
                std::string system_txt, user_txt;
                if (const JVal* mv = req.get("messages"); mv && mv->is_arr()) {
                    for (const auto& m : mv->arr) {
                        if (!m.is_obj()) continue;
                        const JVal* rv = m.get("role");
                        const JVal* cv = m.get("content");
                        std::string role = (rv && rv->is_str()) ? rv->s : "user";
                        std::string content;
                        if (cv && cv->is_str()) content = cv->s;
                        else if (cv && cv->is_arr()) {
                            for (const auto& part : cv->arr) {
                                if (part.is_obj()) {
                                    if (const JVal* tv = part.get("text"); tv && tv->is_str()) content += tv->s;
                                }
                            }
                        }
                        if (role == "system" || role == "developer") {
                            system_txt += (system_txt.empty() ? "" : "\n\n") + content;
                        } else {
                            if (!user_txt.empty()) user_txt += "\n";
                            user_txt += (mv->arr.size() == 2 && role == "user") ? content : (role + ": " + content);
                        }
                    }
                }
                prompt = rt.format_chat_prompt(system_txt, user_txt);
            }
        }
        if (prompt.empty()) {
            send_http(400, "application/json", "{\"error\":{\"message\":\"empty prompt\"}}");
            ::closesocket(cs);
            continue;
        }

        SamplingParams sp;
        sp.temperature = 0.7f;
        sp.top_p = 0.95f;
        sp.top_k = 40;
        sp.seed = 42;
        int max_tokens = 256;
        bool stream = false;
        std::string grammar_mode = opt.grammar_default;
        int thinking_budget = opt.thinking_budget_default;
        int loop_guard_n = opt.tool_loop_guard_default;
        if (const JVal* v = req.get("temperature"); v && v->is_num()) sp.temperature = static_cast<float>(v->n);
        if (const JVal* v = req.get("top_p"); v && v->is_num()) sp.top_p = static_cast<float>(v->n);
        if (const JVal* v = req.get("top_k"); v && v->is_num()) sp.top_k = static_cast<int>(v->n);
        if (const JVal* v = req.get("repeat_penalty"); v && v->is_num()) sp.repeat_penalty = static_cast<float>(v->n);
        if (const JVal* v = req.get("seed"); v && v->is_num()) sp.seed = static_cast<int>(v->n);
        if (const JVal* v = req.get("max_tokens"); v && v->is_num()) max_tokens = static_cast<int>(v->n);
        if (max_tokens <= 0) max_tokens = 256;
        if (max_tokens > 2048) max_tokens = 2048;
        if (const JVal* v = req.get("stream"); v && v->kind == JVal::Kind::Bool) stream = v->b;
        if (const JVal* v = req.get("grammar"); v && v->is_str()) grammar_mode = v->s;
        if (const JVal* v = req.get("response_format"); v && v->is_obj()) {
            if (const JVal* t = v->get("type"); t && t->is_str() &&
                (t->s == "json_object" || t->s == "json_schema")) grammar_mode = "json";
        }
        if (const JVal* v = req.get("thinking_budget"); v && v->is_num()) thinking_budget = static_cast<int>(v->n);
        if (const JVal* v = req.get("tool_loop_guard"); v && v->is_num()) loop_guard_n = static_cast<int>(v->n);

        const bool use_json_grammar = (grammar_mode == "json" || grammar_mode == "json_object");
        const bool want_grammar = use_json_grammar;

        // Force logits path when grammar masking is needed, even for greedy requests.
        if (want_grammar && sp.temperature <= 0.0f) {
            sp.temperature = 0.001f;
            sp.top_k = 1;
            sp.top_p = 1.0f;
        }

        // Build full-output prefix hint for JSON grammar if chat prompt ends with assistant header.
        std::string generated;
        std::atomic<int> emitted_tokens{0};
        std::atomic<bool> budget_hit{false};
        std::atomic<bool> loop_hit{false};
        JsonGrammar grammar;
        grammar.object_only = (grammar_mode == "json_object" || grammar_mode == "json");
        ToolLoopGuard guard(loop_guard_n);

        if (want_grammar) {
            rt.set_logits_hook([&](float* logits, int vocab) {
                const Tokenizer* tok = rt.tokenizer();
                if (!tok) return;
                const int eos = tok->eos_id();
                const bool done = grammar.complete();
                int best_valid_idx = -1;
                float best_valid = -1e30f;
                int best_any_idx = -1;
                float best_any = -1e30f;
                for (int i = 0; i < vocab; ++i) {
                    const float lv = logits[i];
                    if (!std::isfinite(lv)) { logits[i] = -1e30f; continue; }
                    if (lv > best_any) { best_any = lv; best_any_idx = i; }
                    bool ok = false;
                    if (i == eos || (i == 248044 || i == 248046)) {
                        ok = done;
                    } else if (i >= 0 && static_cast<std::size_t>(i) < decoded_vocab.size()) {
                        const std::string& ts = decoded_vocab[static_cast<std::size_t>(i)];
                        ok = !ts.empty() && grammar.valid_after(ts);
                    }
                    if (!ok) {
                        logits[i] = -1e30f;
                    } else if (lv > best_valid) {
                        best_valid = lv;
                        best_valid_idx = i;
                    }
                }
                if (best_valid_idx < 0 && best_any_idx >= 0) {
                    // Fallback guard against all-masked deadlock.
                    logits[best_any_idx] = best_any;
                }
            });
        }

        rt.set_token_hook([&](std::int32_t tok, std::size_t count) -> bool {
            emitted_tokens.store(static_cast<int>(count));
            const Tokenizer* tokh = rt.tokenizer();
            if (want_grammar && tok >= 0 && static_cast<std::size_t>(tok) < decoded_vocab.size()) {
                grammar.advance(decoded_vocab[static_cast<std::size_t>(tok)]);
            }
            if (thinking_budget > 0 && generated.find("</think>") == std::string::npos &&
                static_cast<int>(count) >= thinking_budget) {
                budget_hit.store(true);
                return false;
            }
            if (loop_guard_n > 1 && tokh) {
                const std::string piece = tokh->decode({tok}, true);
                if (guard.feed(piece)) {
                    loop_hit.store(true);
                    return false;
                }
            }
            return true;
        });

        auto finish_reason = [&]() -> std::string {
            if (loop_hit.load()) return "tool_loop_guard";
            if (budget_hit.load()) return "length";
            return "stop";
        };

        const std::string cmpl_id = "chatcmpl-bm";
        const long long created = static_cast<long long>(std::time(nullptr));

        if (stream) {
            std::ostringstream hdr_out;
            hdr_out << "HTTP/1.1 200 OK\r\n"
                    << "Content-Type: text/event-stream\r\n"
                    << "Cache-Control: no-cache\r\n"
                    << "Connection: close\r\n\r\n";
            if (!send_all(cs, hdr_out.str())) { ::closesocket(cs); continue; }

            struct Ev {
                bool done = false;
                bool error = false;
                std::string data;
            };
            std::mutex qmu;
            std::condition_variable qcv;
            std::deque<Ev> q;
            bool worker_done = false;
            std::thread worker([&]() {
                std::string out = rt.generate_stream(prompt, max_tokens, sp, [&](const std::string& piece) {
                    generated += piece;
                    Ev ev;
                    std::ostringstream js;
                    js << "{\"id\":\"" << cmpl_id << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created
                       << ",\"model\":\"qwen4-35b-a3b\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
                       << json_escape(piece) << "\"},\"finish_reason\":null}]}";
                    ev.data = js.str();
                    {
                        std::lock_guard<std::mutex> lk(qmu);
                        q.push_back(std::move(ev));
                    }
                    qcv.notify_one();
                });
                (void)out;
                {
                    std::lock_guard<std::mutex> lk(qmu);
                    Ev fin;
                    fin.done = true;
                    fin.data = std::string();
                    q.push_back(std::move(fin));
                    worker_done = true;
                }
                qcv.notify_one();
            });

            for (;;) {
                Ev ev;
                bool has = false;
                bool is_done = false;
                {
                    std::unique_lock<std::mutex> lk(qmu);
                    if (qcv.wait_for(lk, std::chrono::seconds(15), [&] { return !q.empty(); })) {
                        ev = std::move(q.front());
                        q.pop_front();
                        has = true;
                        is_done = ev.done;
                    }
                }
                if (!has) {
                    // 15s SSE keep-alive comment while long prefill/decode runs.
                    if (!send_all(cs, ": keep-alive\n\n")) break;
                    continue;
                }
                if (is_done) break;
                if (!ev.data.empty()) {
                    if (!send_all(cs, "data: " + ev.data + "\n\n")) break;
                }
            }
            worker.join();

            // Reasoning budget closure message if truncated inside  thinking.
            if (budget_hit.load()) {
                const std::string msg = opt.thinking_budget_message;
                std::ostringstream js;
                js << "{\"id\":\"" << cmpl_id << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created
                   << ",\"model\":\"qwen4-35b-a3b\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
                   << json_escape(msg) << "\"},\"finish_reason\":null}]}";
                send_all(cs, "data: " + js.str() + "\n\n");
                generated += msg;
            }

            std::ostringstream fin_js;
            fin_js << "{\"id\":\"" << cmpl_id << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created
                   << ",\"model\":\"qwen4-35b-a3b\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\""
                   << finish_reason() << "\"}]}";
            send_all(cs, "data: " + fin_js.str() + "\n\n");
            send_all(cs, "data: [DONE]\n\n");
        } else {
            std::string out = rt.generate_stream(prompt, max_tokens, sp, [&](const std::string& piece) {
                generated += piece;
            });
            (void)out;
            if (budget_hit.load()) {
                generated += opt.thinking_budget_message;
            }
            std::ostringstream js;
            js << "{\"id\":\"" << cmpl_id << "\",\"object\":\"chat.completion\",\"created\":" << created
               << ",\"model\":\"qwen4-35b-a3b\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
               << json_escape(generated) << "\"},\"finish_reason\":\"" << finish_reason() << "\"}],"
               << "\"usage\":{\"prompt_tokens\":" << rt.last_prompt_tokens()
               << ",\"completion_tokens\":" << emitted_tokens.load()
               << ",\"total_tokens\":" << (rt.last_prompt_tokens() + static_cast<std::size_t>(emitted_tokens.load())) << "}}";
            send_http(200, "application/json", js.str());
        }

        rt.set_logits_hook(nullptr);
        rt.set_token_hook(nullptr);
        ::closesocket(cs);
    }
}
#else
inline bool run_loopback_api(Runtime&, const ApiServerOptions&) { return false; }
#endif

} // namespace api_detail
} // namespace battlemage
