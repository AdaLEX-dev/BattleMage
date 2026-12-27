#include <battlemage/tokenizer.h>
#include <cassert>
#include <iostream>
#include <cmath>
#include <vector>

int main() {
    std::cout << "=== Test: Sampling ===\n";

    battlemage::SamplingParams params;
    params.temperature = 1.0f;
    params.top_p = 1.0f;
    params.top_k = 0;
    params.seed = 42;

    // Simple logits: one clear winner
    float logits[] = {10.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int vocab_size = 5;

    // With temperature 1.0 and no filtering, token 0 should dominate
    int tok = battlemage::sample_token(logits, vocab_size, params);
    assert(tok >= 0 && tok < vocab_size);
    std::cout << "Sampled token: " << tok << "\n";

    // Top-k = 1 should always pick token 0
    params.top_k = 1;
    params.seed = 42;
    for (int i = 0; i < 100; ++i) {
        int t = battlemage::sample_token(logits, vocab_size, params);
        assert(t == 0);
    }
    std::cout << "Top-k=1 test passed.\n";

    // Top-p very small should also pick token 0
    params.top_k = 0;
    params.top_p = 0.01f;
    params.seed = 42;
    for (int i = 0; i < 100; ++i) {
        int t = battlemage::sample_token(logits, vocab_size, params);
        assert(t == 0);
    }
    std::cout << "Top-p=0.01 test passed.\n";

    std::cout << "Sampling test passed.\n";
    return 0;
}
