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

    std::cout << "Tokenizer test passed.\n\n";

    // Cleanup
    std::filesystem::remove("scratch/test_vocab.txt");
    return 0;
}
