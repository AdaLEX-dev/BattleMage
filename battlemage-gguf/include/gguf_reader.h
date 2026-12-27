#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <map>
#include <memory>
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

// GGUF value types
enum class GGUFValueType : std::uint8_t {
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

// GGML tensor types (quantization formats) - deduplicated
enum class GGMLType : std::uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 4,
    Q5_1 = 5,
    Q8_0 = 6,
    Q8_1 = 7,
    Q2_K = 8,
    Q3_K_S = 9,
    Q3_K_M = 10,
    Q3_K_L = 11,
    Q4_K_S = 12,
    Q4_K_M = 13,
    Q5_K_S = 14,
    Q5_K_M = 15,
    Q6_K = 16,
    Q8_K = 17,
    IQ2_XXS = 18,
    IQ2_XS = 19,
    IQ3_XXS = 20,
    IQ1_S = 21,
    IQ1_M = 22,
    BF16 = 23,
    Q4_K = 24,
    Q5_K = 25,
    IQ2_S = 26,
    IQ3_S = 27,
    I32 = 30,
    I16 = 31,
    I8 = 32,
};

struct GGUFMetaKV {
    std::string key;
    GGUFValueType type;
    std::string string_value;
    std::int64_t int_value = 0;
    double float_value = 0.0;
    bool bool_value = false;
    std::vector<std::string> array_values;
};

struct TensorInfo {
    std::string name;
    std::vector<std::int64_t> dims;
    GGMLType type;
    std::uint64_t offset = 0;
    std::size_t size_bytes = 0;
};

struct GGUFMeta {
    GGUFHeader header;
    std::vector<GGUFMetaKV> kv;
    std::vector<TensorInfo> tensors;
};

// Full GGUF reader - parses header, metadata, and tensor table
class GGUFReader {
public:
    GGUFReader() = default;
    ~GGUFReader() = default;

    bool load(const std::string& path);
    bool load_tensor_data(std::size_t tensor_idx, Tensor& out) const;

    const GGUFMeta& meta() const { return meta_; }
    std::size_t file_size() const { return file_size_; }
    int find_tensor(const std::string& name) const;

private:
    GGUFMeta meta_;
    std::size_t file_size_ = 0;
    std::streampos tensor_data_start_ = 0;
    std::string file_path_;

    static std::size_t ggml_type_block_size(GGMLType type);
    static std::size_t ggml_type_block_bytes(GGMLType type);
};

} // namespace battlemage
