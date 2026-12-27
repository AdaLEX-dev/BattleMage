#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>

namespace battlemage {

// GGUF file header (little-endian, magic "GGUF")
struct GGUFHeader {
    std::uint32_t magic = 0x46554747; // "GGUF"
    std::uint32_t version = 3;
    std::uint64_t tensor_count = 0;
    std::uint64_t kv_count = 0;
};

struct GGUFMetaKV {
    std::string key;
    std::string value;
};

struct GGUFMeta {
    GGUFHeader header;
    std::vector<GGUFMetaKV> kv;
};

// Minimal GGUF reader - parses header and metadata only
class GGUFReader {
public:
    GGUFReader() = default;
    ~GGUFReader() = default;

    // Load GGUF metadata from file (does not load tensors)
    bool load_metadata(const std::string& path);

    const GGUFMeta& meta() const { return meta_; }
    std::size_t file_size() const { return file_size_; }

private:
    GGUFMeta meta_;
    std::size_t file_size_ = 0;
};

} // namespace battlemage
