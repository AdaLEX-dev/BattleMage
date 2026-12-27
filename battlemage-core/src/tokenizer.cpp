#include <battlemage/tokenizer.h>

#include <fstream>
#include <sstream>
#include <iostream>
#include <random>
#include <algorithm>
#include <cmath>
#include <numeric>

namespace battlemage {

bool Tokenizer::load_vocab(const std::string& path) {
    std::ifstream file(path);
    if (!file) {
        std::cerr << "Tokenizer: cannot open vocab " << path << "\n";
        return false;
    }

    id_to_token_.clear();
    token_to_id_.clear();

    std::string line;
    int id = 0;
    while (std::getline(file, line)) {
        // Strip trailing carriage return
        if (!line.empty() && line.back() == '\r') line.pop_back();
        id_to_token_.push_back(line);
        token_to_id_[line] = id;
        ++id;
    }

    std::cout << "Tokenizer: loaded " << id_to_token_.size() << " tokens\n";
    return true;
}

std::vector<std::int32_t> Tokenizer::encode(const std::string& text) const {
    // Simple character-level encoding for the stub
    // Each byte becomes a token ID (offset by 3 to reserve special tokens)
    std::vector<std::int32_t> tokens;
    tokens.push_back(bos_id_);

    for (unsigned char c : text) {
        // Map byte to token ID: 3 + c (reserve 0,1,2 for unk/bos/eos)
        int tok = 3 + static_cast<int>(c);
        // Clamp to vocab size
        if (tok >= static_cast<int>(id_to_token_.size())) tok = unk_id_;
        tokens.push_back(tok);
    }

    tokens.push_back(eos_id_);
    return tokens;
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& tokens) const {
    std::string result;
    for (int tok : tokens) {
        if (tok == bos_id_ || tok == eos_id_ || tok == unk_id_) continue;
        if (tok >= 3 && tok < 3 + 256) {
            result += static_cast<char>(tok - 3);
        } else if (tok >= 0 && tok < static_cast<int>(id_to_token_.size())) {
            result += id_to_token_[tok];
        }
    }
    return result;
}

int sample_token(const float* logits, int vocab_size, const SamplingParams& params) {
    // Apply temperature
    std::vector<float> scaled(vocab_size);
    float temp = std::max(params.temperature, 0.001f);
    for (int i = 0; i < vocab_size; ++i) {
        scaled[i] = logits[i] / temp;
    }

    // Top-k filtering
    if (params.top_k > 0 && params.top_k < vocab_size) {
        // Find top-k threshold
        std::vector<std::pair<float, int>> scored(vocab_size);
        for (int i = 0; i < vocab_size; ++i) scored[i] = {scaled[i], i};
        std::partial_sort(scored.begin(), scored.begin() + params.top_k, scored.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        float kth = scored[params.top_k - 1].first;
        for (int i = 0; i < vocab_size; ++i) {
            if (scaled[i] < kth) scaled[i] = -std::numeric_limits<float>::infinity();
        }
    }

    // Top-p (nucleus) filtering
    if (params.top_p < 1.0f && params.top_p > 0.0f) {
        // Sort by probability descending
        std::vector<std::pair<float, int>> sorted(vocab_size);
        for (int i = 0; i < vocab_size; ++i) sorted[i] = {scaled[i], i};
        std::sort(sorted.begin(), sorted.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        // Compute softmax
        float max_logit = sorted[0].first;
        float sum_exp = 0.0f;
        std::vector<float> probs(vocab_size);
        for (int i = 0; i < vocab_size; ++i) {
            probs[i] = std::exp(sorted[i].first - max_logit);
            sum_exp += probs[i];
        }
        for (int i = 0; i < vocab_size; ++i) probs[i] /= sum_exp;

        // Find cutoff
        float cumulative = 0.0f;
        int cutoff = vocab_size;
        for (int i = 0; i < vocab_size; ++i) {
            cumulative += probs[i];
            if (cumulative >= params.top_p) {
                cutoff = i + 1;
                break;
            }
        }

        // Zero out tokens beyond cutoff
        for (int i = cutoff; i < vocab_size; ++i) {
            scaled[sorted[i].second] = -std::numeric_limits<float>::infinity();
        }
    }

    // Softmax over remaining logits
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

    // Sample from distribution
    std::mt19937 rng(params.seed);
    std::discrete_distribution<> dist(probs.begin(), probs.end());
    return dist(rng);
}

} // namespace battlemage
