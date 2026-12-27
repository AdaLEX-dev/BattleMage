#pragma once

#include <string>
#include <vector>
#include <map>
#include <cstdint>

namespace battlemage {

// Simple BPE-style tokenizer stub
// Maps tokens (strings) to IDs and vice versa
class Tokenizer {
public:
    Tokenizer() = default;
    ~Tokenizer() = default;

    // Load vocabulary from a simple text file: one token per line, ID = line number
    bool load_vocab(const std::string& path);

    // Encode text to token IDs
    std::vector<std::int32_t> encode(const std::string& text) const;

    // Decode token IDs to text
    std::string decode(const std::vector<std::int32_t>& tokens) const;

    std::size_t vocab_size() const { return id_to_token_.size(); }

    int token_to_id(const std::string& token) const {
        auto it = token_to_id_.find(token);
        if (it == token_to_id_.end()) return unk_id_;
        return it->second;
    }

    const std::string& id_to_token_str(int id) const {
        static const std::string empty;
        if (id < 0 || id >= static_cast<int>(id_to_token_.size())) return empty;
        return id_to_token_[id];
    }

    int unk_id() const { return unk_id_; }
    int bos_id() const { return bos_id_; }
    int eos_id() const { return eos_id_; }

    void set_special_ids(int unk, int bos, int eos) {
        unk_id_ = unk; bos_id_ = bos; eos_id_ = eos;
    }

private:
    std::vector<std::string> id_to_token_;
    std::map<std::string, int> token_to_id_;
    int unk_id_ = 0;
    int bos_id_ = 1;
    int eos_id_ = 2;
};

// ----- Sampling -----

struct SamplingParams {
    float temperature = 1.0f;
    float top_p = 1.0f;
    int top_k = 0;          // 0 = disabled
    int seed = 42;
};

// Sample next token ID from logits using temperature + top-p + top-k
int sample_token(const float* logits, int vocab_size, const SamplingParams& params);

} // namespace battlemage
