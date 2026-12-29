#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>
#include <map>
#include <memory>
#include <mutex>
#include <fstream>
#include <battlemage/tensor.h>

namespace battlemage {

// GGUF file header (little-endian, magic "GGUF")
struct GGUFHeader {
    std::uint32_t magic = 0x46554747; // "GGUF"
    std::uint32_t version = 3;
    std::uint64_t tensor_count = 0;
    std::uint64_t kv_count = 0;
};

// GGUF value types (official GGUF v2/v3 spec)
enum class GGUFValueType : std::uint32_t {
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32 = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12,
};

// Official GGML tensor types (matches references/llama.cpp/ggml/include/ggml.h)
enum class GGMLType : std::uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    MXFP4 = 39,
};

struct GGUFMetaKV {
    std::string key;
    GGUFValueType type = GGUFValueType::UINT32;
    std::string string_value;
    std::int64_t int_value = 0;
    double float_value = 0.0;
    bool bool_value = false;
    std::uint32_t array_type = 0;
    std::uint64_t array_count = 0;
    std::vector<std::string> array_values;
    std::vector<std::int64_t> int_array_values;
    std::vector<std::uint64_t> u64_array_values;
};

struct TensorInfo {
    std::string name;
    std::vector<std::int64_t> dims; // Row-major order after reversing GGML [ne0, ne1, ...]
    GGMLType type = GGMLType::F32;
    std::uint64_t offset = 0;
    std::size_t size_bytes = 0;
    std::uint32_t shard = 0; // index into GGUFReader::shards()
};

struct GGUFShardInfo {
    std::string path;
    std::size_t file_size = 0;
    std::uint64_t tensor_data_start = 0;
    std::uint64_t alignment = 32;
};

struct GGUFMeta {
    GGUFHeader header;
    std::vector<GGUFMetaKV> kv;
    std::vector<TensorInfo> tensors;
};

// Full GGUF v2/v3 reader - parses header, metadata (including nested arrays), and tensor table
// GGUFReader must be non-copyable because it holds OS memory-mapping handles.
class GGUFReader {
public:
    GGUFReader() = default;
    ~GGUFReader();
    GGUFReader(const GGUFReader&) = delete;
    GGUFReader& operator=(const GGUFReader&) = delete;

    bool load(const std::string& path);
    // Load one or more split GGUF shards explicitly (shard 0 first for metadata precedence).
    bool load_files(const std::vector<std::string>& paths);
    bool load_tensor_data(std::size_t tensor_idx, Tensor& out) const;
    bool load_tensor_raw(std::size_t tensor_idx, std::vector<std::uint8_t>& out_bytes) const;
    bool load_tensor_raw_range(std::size_t tensor_idx, std::uint64_t byte_offset,
                               std::size_t len, std::vector<std::uint8_t>& out_bytes) const;
    // Zero-copy raw pointer into a memory-mapped shard (falls back to nullptr if mmap fails).
    // Valid for the lifetime of this GGUFReader.
    const std::uint8_t* tensor_raw_ptr(std::size_t tensor_idx, std::uint64_t byte_offset,
                                       std::size_t len) const;

    const GGUFMeta& meta() const { return meta_; }
    const std::vector<GGUFShardInfo>& shards() const { return shards_; }
    std::size_t file_size() const { return file_size_; }
    int find_tensor(const std::string& name) const;

    // GGML quantization block geometry (elements per block / bytes per block)
    static std::size_t ggml_type_block_size(GGMLType type);
    static std::size_t ggml_type_block_bytes(GGMLType type);

private:
    struct MappedShard {
        const std::uint8_t* data = nullptr;
        std::size_t size = 0;
#ifdef _WIN32
        void* file_handle = nullptr;
        void* map_handle = nullptr;
#else
        int fd = -1;
#endif
        MappedShard() = default;
        ~MappedShard();
        void close();
        bool open(const std::string& path, std::size_t expect_size);
    };
    GGUFMeta meta_;
    std::vector<GGUFShardInfo> shards_;
    mutable std::vector<std::unique_ptr<MappedShard>> mappings_;
    mutable std::mutex mappings_mu_;
    mutable std::atomic<bool> mappings_ready_{false};
    std::size_t file_size_ = 0;
    std::uint64_t alignment_ = 32;
    std::streampos tensor_data_start_ = 0;
    std::string file_path_;
};

} // namespace battlemage
