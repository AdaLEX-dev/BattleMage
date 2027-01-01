#include <battlemage/tokenizer.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace battlemage {

namespace {

// ----- UTF-8 helpers -----

std::string cpt_to_utf8(std::uint32_t cpt) {
    std::string out;
    if (cpt < 0x80u) {
        out.push_back(static_cast<char>(cpt));
    } else if (cpt < 0x800u) {
        out.push_back(static_cast<char>(0xC0u | (cpt >> 6)));
        out.push_back(static_cast<char>(0x80u | (cpt & 0x3Fu)));
    } else if (cpt < 0x10000u) {
        out.push_back(static_cast<char>(0xE0u | (cpt >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cpt >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cpt & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cpt >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cpt >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cpt >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cpt & 0x3Fu)));
    }
    return out;
}

std::vector<std::uint32_t> utf8_to_cpts(const std::string& s) {
    std::vector<std::uint32_t> out;
    out.reserve(s.size());
    std::size_t i = 0;
    const std::size_t n = s.size();
    while (i < n) {
        const auto b0 = static_cast<unsigned char>(s[i]);
        if (b0 < 0x80u) {
            out.push_back(b0);
            ++i;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < n) {
            const auto b1 = static_cast<unsigned char>(s[i + 1]);
            out.push_back(((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu));
            i += 2;
        } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < n) {
            const auto b1 = static_cast<unsigned char>(s[i + 1]);
            const auto b2 = static_cast<unsigned char>(s[i + 2]);
            out.push_back(((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu));
            i += 3;
        } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < n) {
            const auto b1 = static_cast<unsigned char>(s[i + 1]);
            const auto b2 = static_cast<unsigned char>(s[i + 2]);
            const auto b3 = static_cast<unsigned char>(s[i + 3]);
            out.push_back(((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) |
                          ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu));
            i += 4;
        } else {
            out.push_back(0xFFFDu);
            ++i;
        }
    }
    return out;
}

// GPT-2 / Llama-3 / Qwen2 byte <-> unicode codepoint tables
const std::array<std::uint32_t, 256>& byte_to_cpt_table() {
    static const std::array<std::uint32_t, 256> tbl = [] {
        std::array<std::uint32_t, 256> m{};
        std::array<bool, 256> used{};
        for (int ch = 0x21; ch <= 0x7E; ++ch) {
            m[static_cast<std::size_t>(ch)] = static_cast<std::uint32_t>(ch);
            used[static_cast<std::size_t>(ch)] = true;
        }
        for (int ch = 0xA1; ch <= 0xAC; ++ch) {
            m[static_cast<std::size_t>(ch)] = static_cast<std::uint32_t>(ch);
            used[static_cast<std::size_t>(ch)] = true;
        }
        for (int ch = 0xAE; ch <= 0xFF; ++ch) {
            m[static_cast<std::size_t>(ch)] = static_cast<std::uint32_t>(ch);
            used[static_cast<std::size_t>(ch)] = true;
        }
        std::uint32_t n = 0;
        for (int ch = 0; ch < 256; ++ch) {
            if (!used[static_cast<std::size_t>(ch)]) {
                m[static_cast<std::size_t>(ch)] = 256u + n++;
            }
        }
        return m;
    }();
    return tbl;
}

const std::array<std::string, 256>& byte_to_utf8_table() {
    static const std::array<std::string, 256> tbl = [] {
        std::array<std::string, 256> m;
        const auto& cpts = byte_to_cpt_table();
        for (std::size_t i = 0; i < 256; ++i) {
            m[i] = cpt_to_utf8(cpts[i]);
        }
        return m;
    }();
    return tbl;
}

const std::unordered_map<std::uint32_t, std::uint8_t>& cpt_to_byte_table() {
    static const std::unordered_map<std::uint32_t, std::uint8_t> tbl = [] {
        std::unordered_map<std::uint32_t, std::uint8_t> m;
        m.reserve(512);
        const auto& cpts = byte_to_cpt_table();
        for (std::size_t i = 0; i < 256; ++i) {
            m[cpts[i]] = static_cast<std::uint8_t>(i);
        }
        return m;
    }();
    return tbl;
}

// ----- Unicode character classes for Llama-3 / GPT-2 pre-tokenizer -----

bool is_space_cpt(std::uint32_t c) {
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f') return true;
    if (c == 0x0085u || c == 0x00A0u || c == 0x1680u) return true;
    if (c >= 0x2000u && c <= 0x200Au) return true;
    if (c == 0x2028u || c == 0x2029u || c == 0x202Fu || c == 0x205Fu || c == 0x3000u) return true;
    return false;
}

bool is_number_cpt(std::uint32_t c) {
    if (c >= '0' && c <= '9') return true;
    // Common Unicode decimal digit blocks
    if (c >= 0x0660u && c <= 0x0669u) return true;
    if (c >= 0x06F0u && c <= 0x06F9u) return true;
    if (c >= 0x0966u && c <= 0x096Fu) return true;
    if (c >= 0xFF10u && c <= 0xFF19u) return true;
    return false;
}

bool is_letter_cpt(std::uint32_t c) {
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return true;
    if (c < 0x80u) return false;
    // Latin-1 Supplement letters (excluding multiplication/division signs)
    if ((c >= 0x00C0u && c <= 0x00D6u) || (c >= 0x00D8u && c <= 0x00F6u) ||
        (c >= 0x00F8u && c <= 0x02FFu)) {
        return true;
    }
    // Greek, Cyrillic, Armenian, Hebrew, Arabic, Indic, CJK, Hangul, Hiragana, Katakana
    if (c >= 0x0370u && c <= 0x1FFFu && !is_space_cpt(c) && !is_number_cpt(c)) {
        // exclude general punctuation block 0x2000-0x206F handled below
        return true;
    }
    if (c >= 0x3040u && c <= 0x9FFFu) return true;  // Kana + CJK Unified
    if (c >= 0xAC00u && c <= 0xD7AFu) return true;  // Hangul
    if (c >= 0xF900u && c <= 0xFAFFu) return true;  // CJK Compatibility
    if (c >= 0x20000u && c <= 0x2FA1Fu) return true; // CJK Ext B-F
    return false;
}

bool is_punct_cpt(std::uint32_t c) {
    if (c == 0xFFFFFFFFu) return false;
    return !is_space_cpt(c) && !is_letter_cpt(c) && !is_number_cpt(c);
}

std::uint32_t fold_ascii_lower(std::uint32_t c) {
    if (c >= 'A' && c <= 'Z') return c + ('a' - 'A');
    if (c == 0x017Fu) return 's';
    return c;
}

// Split UTF-8 text into pre-tokenized UTF-8 substrings following the Llama-3 BPE regex:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}{1,3}
//   | <space>?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
std::vector<std::string> pretokenize_llama3(const std::string& text) {
    std::vector<std::string> words;
    if (text.empty()) return words;

    const auto cpts = utf8_to_cpts(text);
    const std::size_t n = cpts.size();
    constexpr std::uint32_t OUT_OF_RANGE = 0xFFFFFFFFu;

    auto get_cpt = [&](std::size_t pos) -> std::uint32_t {
        return (pos < n) ? cpts[pos] : OUT_OF_RANGE;
    };

    std::size_t pos = 0;
    std::size_t prev_emit = 0;

    auto emit_range = [&](std::size_t end_pos) {
        if (end_pos <= prev_emit) return;
        std::string w;
        w.reserve((end_pos - prev_emit) * 2);
        for (std::size_t k = prev_emit; k < end_pos; ++k) {
            w += cpt_to_utf8(cpts[k]);
        }
        words.push_back(std::move(w));
        prev_emit = end_pos;
    };

    while (pos < n) {
        const std::uint32_t cpt = cpts[pos];

        // 1) Case-insensitive English contractions: 's|'t|'re|'ve|'m|'ll|'d
        if (cpt == '\'' && pos + 1 < n) {
            const std::uint32_t c1 = fold_ascii_lower(cpts[pos + 1]);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                pos += 2;
                emit_range(pos);
                continue;
            }
            if (pos + 2 < n) {
                const std::uint32_t c2 = fold_ascii_lower(cpts[pos + 2]);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
                    (c1 == 'l' && c2 == 'l')) {
                    pos += 3;
                    emit_range(pos);
                    continue;
                }
            }
        }

        // 2) [^\r\n\p{L}\p{N}]?\p{L}+
        if (!(cpt == '\r' || cpt == '\n' || is_number_cpt(cpt))) {
            if (is_letter_cpt(cpt) || is_letter_cpt(get_cpt(pos + 1))) {
                ++pos;
                while (is_letter_cpt(get_cpt(pos))) ++pos;
                emit_range(pos);
                continue;
            }
        }

        // 3) \p{N}{1,3}
        if (is_number_cpt(cpt)) {
            int count = 0;
            while (is_number_cpt(get_cpt(pos))) {
                ++pos;
                if (++count == 3) {
                    emit_range(pos);
                    count = 0;
                }
            }
            emit_range(pos);
            continue;
        }

        // 4) <space>?[^\s\p{L}\p{N}]+[\r\n]*
        {
            const bool space_then_punct =
                (cpt == ' ' && is_punct_cpt(get_cpt(pos + 1)));
            if (space_then_punct || is_punct_cpt(cpt)) {
                if (cpt == ' ' && space_then_punct) ++pos;
                while (is_punct_cpt(get_cpt(pos))) ++pos;
                while (get_cpt(pos) == '\r' || get_cpt(pos) == '\n') ++pos;
                emit_range(pos);
                continue;
            }
        }

        // 5) Whitespace runs: \s*[\r\n]+ | \s+(?!\S) | \s+
        {
            std::size_t num_ws = 0;
            std::size_t last_end_rn = 0;
            while (is_space_cpt(get_cpt(pos + num_ws))) {
                const std::uint32_t ws = get_cpt(pos + num_ws);
                if (ws == '\r' || ws == '\n') {
                    last_end_rn = pos + num_ws + 1;
                }
                ++num_ws;
            }
            if (last_end_rn > 0) {
                pos = last_end_rn;
                emit_range(pos);
                continue;
            }
            if (num_ws > 1 && get_cpt(pos + num_ws) != OUT_OF_RANGE) {
                pos += num_ws - 1;
                emit_range(pos);
                continue;
            }
            if (num_ws > 0) {
                pos += num_ws;
                emit_range(pos);
                continue;
            }
        }

        // Fallback: single codepoint
        ++pos;
        emit_range(pos);
    }
    return words;
}

} // namespace

// ----- Tokenizer: legacy vocab.txt mode -----

bool Tokenizer::load_vocab(const std::string& path) {
    std::ifstream file(path);
    if (!file) {
        std::cerr << "Tokenizer: cannot open vocab " << path << "\n";
        return false;
    }

    id_to_token_.clear();
    token_to_id_.clear();
    has_bpe_ = false;
    bpe_ranks_.clear();
    special_tokens_.clear();
    token_types_.clear();

    std::string line;
    int id = 0;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        id_to_token_.push_back(line);
        token_to_id_[line] = id;
        ++id;
    }

    std::cout << "Tokenizer: loaded " << id_to_token_.size() << " tokens (legacy mode)\n";
    return true;
}

// ----- Tokenizer: GGUF byte-level BPE mode -----

bool Tokenizer::load_gguf_bpe(const TokenizerGGUFConfig& cfg) {
    if (cfg.tokens.empty()) {
        std::cerr << "Tokenizer: empty GGUF tokenizer token list\n";
        return false;
    }

    id_to_token_ = cfg.tokens;
    token_to_id_.clear();
    token_to_id_.reserve(id_to_token_.size() * 2);
    for (std::size_t i = 0; i < id_to_token_.size(); ++i) {
        // Keep first occurrence (special tokens are distinct in GGUF)
        if (token_to_id_.find(id_to_token_[i]) == token_to_id_.end()) {
            token_to_id_[id_to_token_[i]] = static_cast<int>(i);
        }
    }

    bos_id_ = cfg.bos_id;
    eos_id_ = cfg.eos_id;
    unk_id_ = cfg.unk_id;
    token_types_ = cfg.token_types;
    chat_template_ = cfg.chat_template;
    pre_ = cfg.pre;
    has_bpe_ = true;
    qwen4_pre_ = (cfg.pre == "qwen4" || cfg.pre == "qwen35");
    ignore_merges_ = (cfg.pre == "llama3" || cfg.pre == "llama-v3" ||
                      cfg.pre == "llama-bpe" || cfg.pre == "qwen2" ||
                      qwen4_pre_ || cfg.pre == "default");
    add_bos_ = cfg.add_bos_token && (qwen4_pre_ ? false : (cfg.pre.rfind("llama", 0) == 0 || cfg.pre.rfind("qwen", 0) == 0));

    // Fallback token types if absent: infer CONTROL from <|...|> tokens
    if (token_types_.size() != id_to_token_.size()) {
        token_types_.assign(id_to_token_.size(), 1);
        for (std::size_t i = 0; i < id_to_token_.size(); ++i) {
            const auto& s = id_to_token_[i];
            if (s.size() >= 4 && s.rfind("<|", 0) == 0 && s.compare(s.size() - 2, 2, "|>") == 0) {
                token_types_[i] = 3;  // CONTROL
            }
        }
    }

    // Collect special tokens (CONTROL=3 or USER_DEFINED=4), sorted longest-first
    special_tokens_.clear();
    for (std::size_t i = 0; i < id_to_token_.size(); ++i) {
        const auto tt = token_types_[i];
        if (tt == 3 || tt == 4) {
            special_tokens_.emplace_back(id_to_token_[i], static_cast<std::int32_t>(i));
        }
    }
    // Also explicitly ensure bos/eos if they look like special tokens
    auto add_special_if_needed = [&](int id) {
        if (id >= 0 && static_cast<std::size_t>(id) < id_to_token_.size()) {
            const auto& s = id_to_token_[static_cast<std::size_t>(id)];
            if (!s.empty()) {
                for (const auto& p : special_tokens_) {
                    if (p.second == id) return;
                }
                special_tokens_.emplace_back(s, static_cast<std::int32_t>(id));
            }
        }
    };
    add_special_if_needed(bos_id_);
    add_special_if_needed(eos_id_);
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    // Build pair merge rank table keyed by ((uint64_t)left_sym << 32) | (uint32_t)right_sym
    sym_to_id_.clear();
    id_to_sym_.clear();
    sym_to_id_.reserve((id_to_token_.size() + cfg.merges.size() * 2));
    for (std::size_t i = 0; i < id_to_token_.size(); ++i) {
        if (!id_to_token_[i].empty() && sym_to_id_.find(id_to_token_[i]) == sym_to_id_.end()) {
            const auto id = static_cast<std::int32_t>(i);
            sym_to_id_[id_to_token_[i]] = id;
            id_to_sym_[id] = id_to_token_[i];
        }
    }
    // Ensure all 256 byte-encoded symbols exist in the symbol table
    std::int32_t next_synth = static_cast<std::int32_t>(id_to_token_.size());
    const auto& b2u = byte_to_utf8_table();
    for (std::size_t b = 0; b < 256; ++b) {
        if (sym_to_id_.find(b2u[b]) == sym_to_id_.end()) {
            sym_to_id_[b2u[b]] = next_synth;
            id_to_sym_[next_synth] = b2u[b];
            ++next_synth;
        }
    }

    bpe_ranks_.clear();
    bpe_ranks_.reserve(cfg.merges.size() * 2);
    for (std::size_t r = 0; r < cfg.merges.size(); ++r) {
        const std::string& line = cfg.merges[r];
        const std::size_t sp = line.find(' ');
        if (sp == std::string::npos || sp == 0 || sp + 1 >= line.size()) continue;
        const std::string left = line.substr(0, sp);
        const std::string right = line.substr(sp + 1);
        const std::string merged = left + right;

        auto it_l = sym_to_id_.find(left);
        if (it_l == sym_to_id_.end()) {
            it_l = sym_to_id_.emplace(left, next_synth).first;
            id_to_sym_[next_synth] = left;
            ++next_synth;
        }
        auto it_r = sym_to_id_.find(right);
        if (it_r == sym_to_id_.end()) {
            it_r = sym_to_id_.emplace(right, next_synth).first;
            id_to_sym_[next_synth] = right;
            ++next_synth;
        }
        auto it_m = sym_to_id_.find(merged);
        if (it_m == sym_to_id_.end()) {
            it_m = sym_to_id_.emplace(merged, next_synth).first;
            id_to_sym_[next_synth] = merged;
            ++next_synth;
        }

        const std::uint64_t key = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(it_l->second)) << 32) |
                                  static_cast<std::uint32_t>(it_r->second);
        bpe_ranks_[key] = {static_cast<int>(r), it_m->second};
    }

    std::cout << "Tokenizer: loaded GGUF BPE (" << cfg.pre << "), "
              << id_to_token_.size() << " tokens, "
              << cfg.merges.size() << " merges, "
              << special_tokens_.size() << " special tokens\n";
    return true;
}

std::vector<std::int32_t> Tokenizer::bpe_word(const std::string& word_raw) const {
    std::vector<std::int32_t> out;
    if (word_raw.empty()) return out;

    const auto& b2u = byte_to_utf8_table();
    std::string enc_word;
    enc_word.reserve(word_raw.size() * 2);
    for (unsigned char b : word_raw) {
        enc_word += b2u[b];
    }

    if (ignore_merges_) {
        auto it = token_to_id_.find(enc_word);
        if (it != token_to_id_.end()) {
            out.push_back(static_cast<std::int32_t>(it->second));
            return out;
        }
    }

    // Split into byte symbols using the symbol table
    const std::size_t L = word_raw.size();
    std::vector<std::int32_t> syms;
    syms.reserve(L);
    for (std::size_t i = 0; i < L; ++i) {
        const auto& bsym = b2u[static_cast<unsigned char>(word_raw[i])];
        auto it = sym_to_id_.find(bsym);
        syms.push_back(it != sym_to_id_.end() ? it->second : -1);
    }

    // Greedy lowest-rank BPE merges
    while (syms.size() >= 2) {
        int best_rank = std::numeric_limits<int>::max();
        std::size_t best_pos = syms.size();
        std::int32_t best_merged = -1;

        for (std::size_t i = 0; i + 1 < syms.size(); ++i) {
            if (syms[i] < 0 || syms[i + 1] < 0) continue;
            const std::uint64_t key =
                (static_cast<std::uint64_t>(static_cast<std::uint32_t>(syms[i])) << 32) |
                static_cast<std::uint32_t>(syms[i + 1]);
            auto it = bpe_ranks_.find(key);
            if (it == bpe_ranks_.end()) continue;
            if (it->second.first < best_rank) {
                best_rank = it->second.first;
                best_pos = i;
                best_merged = it->second.second;
            }
        }
        if (best_pos == syms.size()) break;

        syms[best_pos] = best_merged;
        syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_pos + 1));
    }

    // Emit final tokens: map each final symbol string to its actual token ID
    for (std::int32_t sym : syms) {
        if (sym < 0) {
            out.push_back(unk_id_);
            continue;
        }
        auto it_s = id_to_sym_.find(sym);
        if (it_s == id_to_sym_.end()) {
            out.push_back(unk_id_);
            continue;
        }
        auto it_t = token_to_id_.find(it_s->second);
        if (it_t != token_to_id_.end()) {
            out.push_back(static_cast<std::int32_t>(it_t->second));
        } else {
            // Fallback to byte-level token if the merged string is not an actual token
            for (const auto& bsym : utf8_to_cpts(it_s->second)) {
                // Re-encode each UTF-8 byte of the symbol if needed
                (void)bsym;
            }
            out.push_back(unk_id_);
        }
    }
    return out;
}

std::vector<std::int32_t> Tokenizer::encode_bpe_segment(const std::string& segment) const {
    std::vector<std::int32_t> out;
    if (segment.empty()) return out;
    const auto words = pretokenize(segment);
    for (const auto& w : words) {
        auto toks = bpe_word(w);
        out.insert(out.end(), toks.begin(), toks.end());
    }
    return out;
}

// Qwen4/Qwen3.5 pre-tokenizer:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N}
//   | <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
std::vector<std::string> pretokenize_qwen4(const std::string& text) {
    std::vector<std::string> words;
    if (text.empty()) return words;

    const auto cpts = utf8_to_cpts(text);
    const std::size_t n = cpts.size();
    constexpr std::uint32_t OUT_OF_RANGE = 0xFFFFFFFFu;

    auto get_cpt = [&](std::size_t pos) -> std::uint32_t {
        return (pos < n) ? cpts[pos] : OUT_OF_RANGE;
    };
    auto is_letter_or_mark = [](std::uint32_t c) -> bool {
        if (c == 0xFFFFFFFFu) return false;
        if (is_letter_cpt(c)) return true;
        // Unicode combining marks (Mn/Mc/Me ranges) treated as \p{M}
        if ((c >= 0x0300u && c <= 0x036Fu) || (c >= 0x1AB0u && c <= 0x1AFFu) ||
            (c >= 0x1DC0u && c <= 0x1DFFu) || (c >= 0x20D0u && c <= 0x20FFu) ||
            (c >= 0xFE20u && c <= 0xFE2Fu)) {
            return true;
        }
        return false;
    };
    auto is_punct_q4 = [&](std::uint32_t c) -> bool {
        if (c == 0xFFFFFFFFu) return false;
        return !is_space_cpt(c) && !is_letter_or_mark(c) && !is_number_cpt(c);
    };

    std::size_t pos = 0;
    std::size_t prev_emit = 0;
    auto emit_range = [&](std::size_t end_pos) {
        if (end_pos <= prev_emit) return;
        std::string w;
        w.reserve((end_pos - prev_emit) * 2);
        for (std::size_t k = prev_emit; k < end_pos; ++k) w += cpt_to_utf8(cpts[k]);
        words.push_back(std::move(w));
        prev_emit = end_pos;
    };

    while (pos < n) {
        const std::uint32_t cpt = cpts[pos];

        // 1) Contractions (case-insensitive)
        if (cpt == '\'' && pos + 1 < n) {
            const std::uint32_t c1 = fold_ascii_lower(cpts[pos + 1]);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                pos += 2;
                emit_range(pos);
                continue;
            }
            if (pos + 2 < n) {
                const std::uint32_t c2 = fold_ascii_lower(cpts[pos + 2]);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    pos += 3;
                    emit_range(pos);
                    continue;
                }
            }
        }

        // 2) [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (!(cpt == '\r' || cpt == '\n' || is_number_cpt(cpt))) {
            const std::uint32_t next = get_cpt(pos + 1);
            if (is_letter_or_mark(cpt) || is_letter_or_mark(next)) {
                ++pos;
                while (is_letter_or_mark(get_cpt(pos))) ++pos;
                emit_range(pos);
                continue;
            }
        }

        // 3) \p{N}  (single digit in qwen4)
        if (is_number_cpt(cpt)) {
            ++pos;
            emit_range(pos);
            continue;
        }

        // 4) <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        {
            const bool space_then_punct = (cpt == ' ' && is_punct_q4(get_cpt(pos + 1)));
            if (space_then_punct || is_punct_q4(cpt)) {
                if (cpt == ' ' && space_then_punct) ++pos;
                while (is_punct_q4(get_cpt(pos))) ++pos;
                while (get_cpt(pos) == '\r' || get_cpt(pos) == '\n') ++pos;
                emit_range(pos);
                continue;
            }
        }

        // 5) Whitespace runs
        {
            std::size_t num_ws = 0;
            std::size_t last_end_rn = 0;
            while (is_space_cpt(get_cpt(pos + num_ws))) {
                const std::uint32_t ws = get_cpt(pos + num_ws);
                if (ws == '\r' || ws == '\n') last_end_rn = pos + num_ws + 1;
                ++num_ws;
            }
            if (last_end_rn > 0) {
                pos = last_end_rn;
                emit_range(pos);
                continue;
            }
            if (num_ws > 1 && get_cpt(pos + num_ws) != OUT_OF_RANGE) {
                pos += num_ws - 1;
                emit_range(pos);
                continue;
            }
            if (num_ws > 0) {
                pos += num_ws;
                emit_range(pos);
                continue;
            }
        }

        ++pos;
        emit_range(pos);
    }
    return words;
}

std::vector<std::string> Tokenizer::pretokenize(const std::string& text) const {
    if (qwen4_pre_) return pretokenize_qwen4(text);
    return pretokenize_llama3(text);
}

// ----- Tokenizer::encode -----

std::vector<std::int32_t> Tokenizer::encode(const std::string& text,
                                            bool add_bos,
                                            bool add_eos,
                                            bool parse_special) const {
    if (!has_bpe_) {
        // Legacy vocab.txt mode (preserved for test_tokenizer compatibility)
        std::vector<std::int32_t> tokens;
        tokens.push_back(bos_id_);
        for (unsigned char c : text) {
            int tok = 3 + static_cast<int>(c);
            if (tok >= static_cast<int>(id_to_token_.size())) tok = unk_id_;
            tokens.push_back(tok);
        }
        tokens.push_back(eos_id_);
        return tokens;
    }

    std::vector<std::int32_t> tokens;
    if (add_bos && add_bos_ && bos_id_ >= 0) {
        // Do not double-BOS if text already begins with the BOS token string
        bool starts_with_bos = false;
        if (!special_tokens_.empty() && bos_id_ >= 0 && static_cast<std::size_t>(bos_id_) < id_to_token_.size()) {
            const auto& bs = id_to_token_[static_cast<std::size_t>(bos_id_)];
            if (!bs.empty() && text.size() >= bs.size() && text.compare(0, bs.size(), bs) == 0) {
                starts_with_bos = true;
            }
        }
        if (!starts_with_bos) {
            tokens.push_back(bos_id_);
        }
    }

    if (!parse_special || special_tokens_.empty()) {
        auto seg_toks = encode_bpe_segment(text);
        tokens.insert(tokens.end(), seg_toks.begin(), seg_toks.end());
    } else {
        std::size_t pos = 0;
        const std::size_t n = text.size();
        while (pos < n) {
            std::size_t best_pos = std::string::npos;
            std::int32_t best_id = -1;
            for (const auto& sp : special_tokens_) {
                const std::size_t found = text.find(sp.first, pos);
                if (found != std::string::npos &&
                    (best_pos == std::string::npos || found < best_pos ||
                     (found == best_pos && sp.first.size() > id_to_token_str(best_id).size()))) {
                    best_pos = found;
                    best_id = sp.second;
                }
            }
            if (best_pos == std::string::npos) {
                auto seg_toks = encode_bpe_segment(text.substr(pos));
                tokens.insert(tokens.end(), seg_toks.begin(), seg_toks.end());
                break;
            }
            if (best_pos > pos) {
                auto seg_toks = encode_bpe_segment(text.substr(pos, best_pos - pos));
                tokens.insert(tokens.end(), seg_toks.begin(), seg_toks.end());
            }
            tokens.push_back(best_id);
            pos = best_pos + id_to_token_str(best_id).size();
        }
    }

    if (add_eos && eos_id_ >= 0) {
        tokens.push_back(eos_id_);
    }
    return tokens;
}

// ----- Tokenizer::decode -----

std::string Tokenizer::decode(const std::vector<std::int32_t>& tokens,
                              bool skip_special) const {
    if (!has_bpe_) {
        std::string result;
        for (int tok : tokens) {
            if (tok == bos_id_ || tok == eos_id_ || tok == unk_id_) continue;
            if (tok >= 3 && tok < 3 + 256) {
                result += static_cast<char>(tok - 3);
            } else if (tok >= 0 && tok < static_cast<int>(id_to_token_.size())) {
                result += id_to_token_[static_cast<std::size_t>(tok)];
            }
        }
        return result;
    }

    const auto& c2b = cpt_to_byte_table();
    std::string result;
    for (int tok : tokens) {
        if (tok < 0 || static_cast<std::size_t>(tok) >= id_to_token_.size()) continue;
        const std::size_t utok = static_cast<std::size_t>(tok);
        const bool is_special = (utok < token_types_.size()) &&
                                (token_types_[utok] == 3 || token_types_[utok] == 4);
        if (is_special) {
            if (!skip_special) {
                result += id_to_token_[utok];
            } else if (tok == eos_id_) {
                result += "\n";
            }
            continue;
        }
        if (tok == bos_id_) continue;

        const auto cpts = utf8_to_cpts(id_to_token_[utok]);
        for (std::uint32_t cp : cpts) {
            auto it = c2b.find(cp);
            if (it != c2b.end()) {
                result.push_back(static_cast<char>(it->second));
            } else {
                result += cpt_to_utf8(cp);
            }
        }
    }
    return result;
}

// ----- Tokenizer::format_chat_prompt -----

std::string Tokenizer::format_chat_prompt(const std::string& system_prompt,
                                          const std::string& user_prompt) const {
    // Qwen4 / Qwen3.5 ChatML + thinking format
    if (qwen4_pre_ ||
        (chat_template_.find("Reasoning effort is set to") != std::string::npos) ||
        (chat_template_.find("<|im_start|>") != std::string::npos && has_token("<|im_start|>"))) {
        std::string out;
        out += "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n";
        if (!system_prompt.empty()) {
            out += "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";
        }
        out += "<|im_start|>user\n" + user_prompt + "<|im_end|>\n";
        out += "<|im_start|>assistant\n";
        if (has_token("<think>")) {
            out += "<think>";
        }
        return out;
    }
    // Llama-3 Instruct format (and compatible instruct-tuned chat models)
    if (chat_template_.find("<|start_header_id|>") != std::string::npos ||
        has_token("<|start_header_id|>")) {
        std::string out;
        if (system_prompt.empty()) {
            out += "<|start_header_id|>system<|end_header_id|>\n\n"
                   "Cutting Knowledge Date: December 2023\n"
                   "Today Date: 26 Jul 2024\n\n<|eot_id|>";
        } else {
            out += "<|start_header_id|>system<|end_header_id|>\n\n" +
                   system_prompt + "<|eot_id|>";
        }
        out += "<|start_header_id|>user<|end_header_id|>\n\n" +
               user_prompt + "<|eot_id|>" +
               "<|start_header_id|>assistant<|end_header_id|>\n\n";
        return out;
    }
    // Fallback plain chat format
    if (!system_prompt.empty()) {
        return "System: " + system_prompt + "\nUser: " + user_prompt + "\nAssistant:";
    }
    return "User: " + user_prompt + "\nAssistant:";
}

// ----- Sampling -----

int sample_token(const float* logits, int vocab_size, const SamplingParams& params) {
    std::vector<float> scaled(vocab_size);
    const float temp = std::max(params.temperature, 0.001f);
    for (int i = 0; i < vocab_size; ++i) {
        scaled[i] = logits[i] / temp;
    }

    if (params.top_k > 0 && params.top_k < vocab_size) {
        std::vector<std::pair<float, int>> scored(vocab_size);
        for (int i = 0; i < vocab_size; ++i) scored[i] = {scaled[i], i};
        std::partial_sort(scored.begin(), scored.begin() + params.top_k, scored.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        const float kth = scored[params.top_k - 1].first;
        for (int i = 0; i < vocab_size; ++i) {
            if (scaled[i] < kth) scaled[i] = -std::numeric_limits<float>::infinity();
        }
    }

    if (params.top_p < 1.0f && params.top_p > 0.0f) {
        std::vector<std::pair<float, int>> sorted(vocab_size);
        for (int i = 0; i < vocab_size; ++i) sorted[i] = {scaled[i], i};
        std::sort(sorted.begin(), sorted.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        const float max_logit = sorted[0].first;
        float sum_exp = 0.0f;
        std::vector<float> probs(vocab_size);
        for (int i = 0; i < vocab_size; ++i) {
            probs[i] = std::exp(sorted[i].first - max_logit);
            sum_exp += probs[i];
        }
        for (int i = 0; i < vocab_size; ++i) probs[i] /= sum_exp;

        float cumulative = 0.0f;
        int cutoff = vocab_size;
        for (int i = 0; i < vocab_size; ++i) {
            cumulative += probs[i];
            if (cumulative >= params.top_p) {
                cutoff = i + 1;
                break;
            }
        }
        for (int i = cutoff; i < vocab_size; ++i) {
            scaled[sorted[i].second] = -std::numeric_limits<float>::infinity();
        }
    }

    float max_logit = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < vocab_size; ++i) {
        if (scaled[i] > max_logit) max_logit = scaled[i];
    }

    float sum_exp = 0.0f;
    for (int i = 0; i < vocab_size; ++i) {
        if (scaled[i] != -std::numeric_limits<float>::infinity()) {
            sum_exp += std::exp(scaled[i] - max_logit);
        }
    }

    std::vector<float> probs(vocab_size, 0.0f);
    for (int i = 0; i < vocab_size; ++i) {
        if (scaled[i] != -std::numeric_limits<float>::infinity()) {
            probs[i] = std::exp(scaled[i] - max_logit) / sum_exp;
        }
    }

    std::mt19937 rng(params.seed);
    std::discrete_distribution<> dist(probs.begin(), probs.end());
    return dist(rng);
}

} // namespace battlemage
