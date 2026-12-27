#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace battlemage {

struct TokenizerGGUFConfig {
    std::string model;          // e.g., "gpt2"
    std::string pre;            // e.g., "llama-bpe", "llama3", "qwen2"
    std::vector<std::string> tokens;
    std::vector<std::string> merges;
    std::vector<std::int64_t> token_types;
    std::int32_t bos_id = 128000;
    std::int32_t eos_id = 128009;
    std::int32_t unk_id = 0;
    bool add_bos_token = true;
    std::string chat_template;
};

// BPE / byte-level tokenizer supporting both legacy vocab.txt (byte mode)
// and full GGUF byte-level BPE (Llama-3 / GPT-2 / Qwen2).
class Tokenizer {
public:
    Tokenizer() = default;
    ~Tokenizer() = default;

    // Legacy simple vocabulary loader (one token per line; byte-level encode/decode)
    bool load_vocab(const std::string& path);

    // Full GGUF byte-level BPE loader (from GGUF metadata)
    bool load_gguf_bpe(const TokenizerGGUFConfig& cfg);

    bool is_bpe() const { return has_bpe_; }

    // Encode text to token IDs.
    // In legacy load_vocab() mode, prepends BOS, maps bytes 1:1, appends EOS.
    // In GGUF BPE mode, prepends BOS (if add_bos), parses special tokens (if parse_special),
    // runs Llama-3/GPT-2 pre-tokenization + BPE merges, and optionally appends EOS.
    std::vector<std::int32_t> encode(const std::string& text,
                                     bool add_bos = true,
                                     bool add_eos = false,
                                     bool parse_special = true) const;

    // Decode token IDs to UTF-8 text
    std::string decode(const std::vector<std::int32_t>& tokens,
                       bool skip_special = true) const;

    // Format a single-turn chat prompt using the model's chat template heuristic
    std::string format_chat_prompt(const std::string& system_prompt,
                                   const std::string& user_prompt) const;

    std::size_t vocab_size() const { return id_to_token_.size(); }

    int token_to_id(const std::string& token) const {
        auto it = token_to_id_.find(token);
        if (it == token_to_id_.end()) return unk_id_;
        return it->second;
    }

    bool has_token(const std::string& token) const {
        return token_to_id_.find(token) != token_to_id_.end();
    }

    const std::string& id_to_token_str(int id) const {
        static const std::string empty;
        if (id < 0 || id >= static_cast<int>(id_to_token_.size())) return empty;
        return id_to_token_[static_cast<std::size_t>(id)];
    }

    int unk_id() const { return unk_id_; }
    int bos_id() const { return bos_id_; }
    int eos_id() const { return eos_id_; }
    bool add_bos() const { return add_bos_; }
    const std::string& chat_template() const { return chat_template_; }

    void set_special_ids(int unk, int bos, int eos) {
        unk_id_ = unk;
        bos_id_ = bos;
        eos_id_ = eos;
    }

private:
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int> token_to_id_;

    // Legacy byte-mode fields
    int unk_id_ = 0;
    int bos_id_ = 1;
    int eos_id_ = 2;

    // GGUF byte-level BPE fields
    bool has_bpe_ = false;
    bool ignore_merges_ = false;
    bool add_bos_ = false;
    bool qwen4_pre_ = false;
    std::string pre_;
    std::string chat_template_;
    std::vector<std::int64_t> token_types_;
    // Pair merge map: (u32 left_sym << 32) | u32 right_sym -> (rank, merged_sym)
    std::unordered_map<std::uint64_t, std::pair<int, std::int32_t>> bpe_ranks_;
    // Symbol table built from tokens + intermediate merges: sym_id -> UTF-8 string
    std::unordered_map<std::string, std::int32_t> sym_to_id_;
    std::unordered_map<std::int32_t, std::string> id_to_sym_;
    // Special tokens sorted longest-first for direct matching in raw text
    std::vector<std::pair<std::string, std::int32_t>> special_tokens_;

    std::vector<std::int32_t> encode_bpe_segment(const std::string& segment) const;
    std::vector<std::int32_t> bpe_word(const std::string& byte_encoded_word) const;
    std::vector<std::string> pretokenize(const std::string& text) const;
};

// ----- Sampling -----

struct SamplingParams {
    float temperature = 1.0f;
    float top_p = 1.0f;
    int top_k = 0;          // 0 = disabled
    float repeat_penalty = 1.0f;
    int seed = 42;
};

// Sample next token ID from logits using temperature + top-p + top-k
int sample_token(const float* logits, int vocab_size, const SamplingParams& params);

} // namespace battlemage
