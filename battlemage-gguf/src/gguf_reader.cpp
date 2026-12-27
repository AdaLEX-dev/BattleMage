#include "gguf_reader.h"

#include <fstream>
#include <cstring>
#include <stdexcept>
#include <iostream>
#include <algorithm>

namespace battlemage {

std::size_t GGUFReader::ggml_type_block_size(GGMLType type) {
    switch (type) {
        case GGMLType::Q4_0: case GGMLType::Q4_1: return 32;
        case GGMLType::Q5_0: case GGMLType::Q5_1: return 32;
        case GGMLType::Q8_0: case GGMLType::Q8_1: return 32;
        case GGMLType::Q2_K: return 32;
        case GGMLType::Q3_K_S: case GGMLType::Q3_K_M: case GGMLType::Q3_K_L: return 32;
        case GGMLType::Q4_K_S: case GGMLType::Q4_K_M: return 32;
        case GGMLType::Q5_K_S: case GGMLType::Q5_K_M: return 32;
        case GGMLType::Q6_K: return 32;
        case GGMLType::Q8_K: return 32;
        case GGMLType::IQ2_XXS: case GGMLType::IQ2_XS: return 32;
        case GGMLType::IQ3_XXS: return 32;
        case GGMLType::IQ1_S: case GGMLType::IQ1_M: return 32;
        case GGMLType::Q4_K: case GGMLType::Q5_K: return 32;
        case GGMLType::IQ2_S: case GGMLType::IQ3_S: return 32;
        default: return 32;
    }
}

std::size_t GGUFReader::ggml_type_block_bytes(GGMLType type) {
    switch (type) {
        case GGMLType::Q4_0: return 2;
        case GGMLType::Q4_1: return 2;
        case GGMLType::Q5_0: return 2;
        case GGMLType::Q5_1: return 2;
        case GGMLType::Q8_0: return 1;
        case GGMLType::Q8_1: return 1;
        case GGMLType::Q2_K: return 2;
        case GGMLType::Q3_K_S: return 2;
        case GGMLType::Q3_K_M: return 2;
        case GGMLType::Q3_K_L: return 2;
        case GGMLType::Q4_K_S: return 2;
        case GGMLType::Q4_K_M: return 2;
        case GGMLType::Q5_K_S: return 2;
        case GGMLType::Q5_K_M: return 2;
        case GGMLType::Q6_K: return 1;
        case GGMLType::Q8_K: return 1;
        case GGMLType::IQ2_XXS: return 2;
        case GGMLType::IQ2_XS: return 2;
        case GGMLType::IQ3_XXS: return 2;
        case GGMLType::IQ1_S: return 2;
        case GGMLType::IQ1_M: return 2;
        case GGMLType::BF16: return 2;
        case GGMLType::Q4_K: return 2;
        case GGMLType::Q5_K: return 2;
        case GGMLType::IQ2_S: return 2;
        case GGMLType::IQ3_S: return 2;
        case GGMLType::F32: return 4;
        case GGMLType::F16: return 2;
        case GGMLType::I32: return 4;
        case GGMLType::I16: return 2;
        case GGMLType::I8: return 1;
        default: return 4;
    }
}

static std::uint64_t align_to(std::uint64_t offset, std::uint64_t alignment) {
    return (offset + alignment - 1) & ~(alignment - 1);
}

bool GGUFReader::load(const std::string& path) {
    file_path_ = path;
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::cerr << "GGUFReader: cannot open " << path << "\n";
        return false;
    }

    file.seekg(0, std::ios::end);
    file_size_ = static_cast<std::size_t>(file.tellg());
    file.seekg(0, std::ios::beg);

    // Read header
    GGUFHeader hdr;
    file.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (hdr.magic != 0x46554747) {
        std::cerr << "GGUFReader: bad magic\n";
        return false;
    }
    meta_.header = hdr;

    // Read KV pairs
    for (std::uint64_t i = 0; i < hdr.kv_count; ++i) {
        GGUFMetaKV kv;
        std::uint8_t raw_type;
        file.read(reinterpret_cast<char*>(&raw_type), 1);
        kv.type = static_cast<GGUFValueType>(raw_type);

        std::uint32_t key_len;
        file.read(reinterpret_cast<char*>(&key_len), 4);
        kv.key.resize(key_len);
        file.read(&kv.key[0], key_len);

        switch (kv.type) {
            case GGUFValueType::UINT8: {
                std::uint8_t v; file.read(reinterpret_cast<char*>(&v), 1);
                kv.int_value = v; break;
            }
            case GGUFValueType::INT8: {
                std::int8_t v; file.read(reinterpret_cast<char*>(&v), 1);
                kv.int_value = v; break;
            }
            case GGUFValueType::UINT16: {
                std::uint16_t v; file.read(reinterpret_cast<char*>(&v), 2);
                kv.int_value = v; break;
            }
            case GGUFValueType::INT16: {
                std::int16_t v; file.read(reinterpret_cast<char*>(&v), 2);
                kv.int_value = v; break;
            }
            case GGUFValueType::UINT32: {
                std::uint32_t v; file.read(reinterpret_cast<char*>(&v), 4);
                kv.int_value = v; break;
            }
            case GGUFValueType::INT32: {
                std::int32_t v; file.read(reinterpret_cast<char*>(&v), 4);
                kv.int_value = v; break;
            }
            case GGUFValueType::FLOAT32: {
                float v; file.read(reinterpret_cast<char*>(&v), 4);
                kv.float_value = v; break;
            }
            case GGUFValueType::BOOL: {
                bool v; file.read(reinterpret_cast<char*>(&v), 1);
                kv.bool_value = v; break;
            }
            case GGUFValueType::STRING: {
                std::uint32_t len; file.read(reinterpret_cast<char*>(&len), 4);
                kv.string_value.resize(len);
                file.read(&kv.string_value[0], len); break;
            }
            case GGUFValueType::ARRAY: {
                std::uint32_t arr_type, arr_len;
                file.read(reinterpret_cast<char*>(&arr_type), 4);
                file.read(reinterpret_cast<char*>(&arr_len), 4);
                // Skip array elements for now
                break;
            }
            case GGUFValueType::UINT64: {
                std::uint64_t v; file.read(reinterpret_cast<char*>(&v), 8);
                kv.int_value = static_cast<std::int64_t>(v); break;
            }
            case GGUFValueType::INT64: {
                std::int64_t v; file.read(reinterpret_cast<char*>(&v), 8);
                kv.int_value = v; break;
            }
            case GGUFValueType::FLOAT64: {
                double v; file.read(reinterpret_cast<char*>(&v), 8);
                kv.float_value = v; break;
            }
            default:
                std::cerr << "GGUFReader: unknown KV type " << (int)kv.type << "\n";
                break;
        }
        meta_.kv.push_back(std::move(kv));
    }

    // Align to 32 bytes after KV section
    auto kv_end = file.tellg();
    auto aligned = align_to(static_cast<std::uint64_t>(kv_end), 32);
    file.seekg(static_cast<std::streamoff>(aligned));

    // Read tensor infos
    for (std::uint64_t i = 0; i < hdr.tensor_count; ++i) {
        TensorInfo ti;
        std::uint32_t name_len;
        file.read(reinterpret_cast<char*>(&name_len), 4);
        ti.name.resize(name_len);
        file.read(&ti.name[0], name_len);

        std::uint32_t n_dims;
        file.read(reinterpret_cast<char*>(&n_dims), 4);
        ti.dims.resize(n_dims);
        for (std::uint32_t j = 0; j < n_dims; ++j) {
            std::int64_t dim;
            file.read(reinterpret_cast<char*>(&dim), 8);
            ti.dims[j] = dim;
        }

        std::uint32_t raw_type;
        file.read(reinterpret_cast<char*>(&raw_type), 4);
        ti.type = static_cast<GGMLType>(raw_type);

        std::uint64_t offset;
        file.read(reinterpret_cast<char*>(&offset), 8);
        ti.offset = offset;

        // Compute size
        std::size_t numel = 1;
        for (auto d : ti.dims) numel *= static_cast<std::size_t>(d);

        if (ti.type == GGMLType::F32) {
            ti.size_bytes = numel * 4;
        } else if (ti.type == GGMLType::F16 || ti.type == GGMLType::BF16) {
            ti.size_bytes = numel * 2;
        } else {
            // Quantized: block-based
            std::size_t block_size = ggml_type_block_size(ti.type);
            std::size_t block_bytes = ggml_type_block_bytes(ti.type);
            std::size_t n_blocks = (numel + block_size - 1) / block_size;
            ti.size_bytes = n_blocks * block_bytes;
        }

        meta_.tensors.push_back(std::move(ti));
    }

    // Align to 32 bytes after tensor infos - this is where tensor data starts
    auto info_end = file.tellg();
    tensor_data_start_ = static_cast<std::streampos>(
        align_to(static_cast<std::uint64_t>(info_end), 32));

    return true;
}

int GGUFReader::find_tensor(const std::string& name) const {
    for (std::size_t i = 0; i < meta_.tensors.size(); ++i) {
        if (meta_.tensors[i].name == name) return static_cast<int>(i);
    }
    return -1;
}

bool GGUFReader::load_tensor_data(std::size_t tensor_idx, Tensor& out) const {
    if (tensor_idx >= meta_.tensors.size()) {
        std::cerr << "GGUFReader: tensor index out of range\n";
        return false;
    }

    const auto& ti = meta_.tensors[tensor_idx];

    std::ifstream file(file_path_, std::ios::binary);
    if (!file) {
        std::cerr << "GGUFReader: cannot open " << file_path_ << "\n";
        return false;
    }

    file.seekg(tensor_data_start_ + static_cast<std::streamoff>(ti.offset));
    if (!file) {
        std::cerr << "GGUFReader: seek to tensor offset failed\n";
        return false;
    }

    std::vector<std::uint8_t> raw(ti.size_bytes);
    file.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(ti.size_bytes));

    if (ti.type == GGMLType::F32) {
        out = Tensor(Tensor::DType::F32, ti.dims);
        std::memcpy(out.data(), raw.data(), raw.size());
    } else if (ti.type == GGMLType::F16) {
        out = Tensor(Tensor::DType::F16, ti.dims);
        std::memcpy(out.data(), raw.data(), raw.size());
    } else if (ti.type == GGMLType::BF16) {
        out = Tensor(Tensor::DType::BF16, ti.dims);
        std::memcpy(out.data(), raw.data(), raw.size());
    } else {
        // Quantized: store as raw bytes in I8 tensor
        std::vector<std::int64_t> shape = ti.dims;
        out = Tensor(Tensor::DType::I8, shape);
        std::memcpy(out.data(), raw.data(), raw.size());
    }

    return true;
}

} // namespace battlemage
