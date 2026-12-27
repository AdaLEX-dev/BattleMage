#include <battlemage/tokenizer.h>
#include <cassert>
#include <iostream>
#include <fstream>
#include <filesystem>

int main() {
    std::cout << "=== Test: Tokenizer ===\n";

    battlemage::Tokenizer tok;
    tok.set_special_ids(0, 1, 2);

    // Create a temp vocab with enough entries for char-mapped IDs (3 + byte)
    std::filesystem::create_directories("scratch");
    std::ofstream vocab("scratch/test_vocab.txt");
    for (int i = 0; i < 200; ++i) {
        vocab << "token_" << i << "\n";
    }
    vocab.close();

    assert(tok.load_vocab("scratch/test_vocab.txt"));
    assert(tok.vocab_size() == 200);

    auto ids = tok.encode("hi");
    std::cout << "Encoded " << ids.size() << " tokens: ";
    for (auto id : ids) std::cout << id << " ";
    std::cout << "\n";

    assert(ids[0] == 1);  // BOS
    assert(ids.back() == 2);  // EOS
    // 'h' = 104 -> id 107, 'i' = 105 -> id 108
    assert(ids[1] == 107);
    assert(ids[2] == 108);

    std::string decoded = tok.decode(ids);
    std::cout << "Decoded: '" << decoded << "'\n";
    assert(decoded.find("h") != std::string::npos);
    assert(decoded.find("i") != std::string::npos);

    // GGUF byte-level BPE mode (synthetic minimal Llama-3-style vocab)
    {
        battlemage::Tokenizer bpe;
        battlemage::TokenizerGGUFConfig cfg;
        cfg.model = "gpt2";
        cfg.pre = "llama-bpe";
        // Base byte tokens (GPT-2 byte-encoder form for printable ASCII + word pieces)
        cfg.tokens = {
            "<|begin_of_text|>", "h", "e", "l", "o", " ", "Ġ", "w", "r", "d", "he", "ll", "hel", "hello",
            "Ġw", "Ġwo", "Ġwor", "Ġword", "<|eot_id|>",
            "<|start_header_id|>", "<|end_header_id|>"
        };
        // Simple merges: h+e->he, l+l->ll, he+ll->hell, hell+o->hello, Ġ+w->Ġw, Ġw+o->Ġwo, Ġwo+r->Ġwor, Ġwor+d->Ġword
        cfg.merges = {
            "h e", "l l", "he ll", "hell o", "Ġ w", "Ġw o", "Ġwo r", "Ġwor d"
        };
        cfg.token_types.assign(cfg.tokens.size(), 1);
        cfg.token_types[0] = 3;
        cfg.token_types[18] = 3;
        cfg.token_types[19] = 3;
        cfg.token_types[20] = 3;
        cfg.bos_id = 0;
        cfg.eos_id = 18;
        cfg.unk_id = 0;
        assert(bpe.load_gguf_bpe(cfg));
        assert(bpe.is_bpe());
        auto bpe_ids = bpe.encode("hello word", true, false, true);
        std::cout << "BPE encoded ids:";
        for (auto id : bpe_ids) std::cout << " " << id;
        std::cout << "\n";
        assert(bpe_ids.size() >= 3);
        assert(bpe_ids[0] == 0);
        assert(bpe.decode(bpe_ids, true) == "hello word");
        // Special token splitting
        auto sp_ids = bpe.encode("<|begin_of_text|>h<|eot_id|>", false, false, true);
        assert(sp_ids.size() == 3 && sp_ids[0] == 0 && sp_ids[1] == 1 && sp_ids[2] == 18);
    }

    std::cout << "Tokenizer test passed.\n\n";

    // Cleanup
    std::filesystem::remove("scratch/test_vocab.txt");
    return 0;
}
