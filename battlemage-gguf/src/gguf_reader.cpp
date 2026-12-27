#include "gguf_reader.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace battlemage {

namespace {

std::uint64_t align_to(std::uint64_t offset, std::uint64_t alignment) {
    if (alignment == 0) return offset;
    return (offset + alignment - 1) & ~(alignment - 1);
}

bool read_string(std::ifstream& file, std::string& out) {
    std::uint64_t len = 0;
    if (!file.read(reinterpret_cast<char*>(&len), sizeof(len))) return false;
    out.resize(static_cast<std::size_t>(len));
    if (len == 0) return true;
    return static_cast<bool>(file.read(out.data(), static_cast<std::streamsize>(len)));
}

bool skip_value(std::ifstream& file, GGUFValueType type) {
    switch (type) {
        case GGUFValueType::UINT8:
        case GGUFValueType::INT8:
        case GGUFValueType::BOOL:
            return static_cast<bool>(file.seekg(1, std::ios::cur));
        case GGUFValueType::UINT16:
        case GGUFValueType::INT16:
            return static_cast<bool>(file.seekg(2, std::ios::cur));
        case GGUFValueType::UINT32:
        case GGUFValueType::INT32:
        case GGUFValueType::FLOAT32:
            return static_cast<bool>(file.seekg(4, std::ios::cur));
        case GGUFValueType::UINT64:
        case GGUFValueType::INT64:
        case GGUFValueType::FLOAT64:
            return static_cast<bool>(file.seekg(8, std::ios::cur));
        case GGUFValueType::STRING: {
            std::uint64_t len = 0;
            if (!file.read(reinterpret_cast<char*>(&len), sizeof(len))) return false;
            return static_cast<bool>(file.seekg(static_cast<std::streamoff>(len), std::ios::cur));
        }
        case GGUFValueType::ARRAY: {
            std::uint32_t elem_type = 0;
            std::uint64_t count = 0;
            if (!file.read(reinterpret_cast<char*>(&elem_type), sizeof(elem_type))) return false;
            if (!file.read(reinterpret_cast<char*>(&count), sizeof(count))) return false;
            auto et = static_cast<GGUFValueType>(elem_type);
            // Fast path for fixed-size scalar arrays (e.g., tokenizer score/token_type arrays)
            std::uint64_t elem_bytes = 0;
            switch (et) {
                case GGUFValueType::UINT8:
                case GGUFValueType::INT8:
                case GGUFValueType::BOOL: elem_bytes = 1; break;
                case GGUFValueType::UINT16:
                case GGUFValueType::INT16: elem_bytes = 2; break;
                case GGUFValueType::UINT32:
                case GGUFValueType::INT32:
                case GGUFValueType::FLOAT32: elem_bytes = 4; break;
                case GGUFValueType::UINT64:
                case GGUFValueType::INT64:
                case GGUFValueType::FLOAT64: elem_bytes = 8; break;
                default: elem_bytes = 0; break;
            }
            if (elem_bytes > 0) {
                return static_cast<bool>(
                    file.seekg(static_cast<std::streamoff>(count * elem_bytes), std::ios::cur));
            }
            for (std::uint64_t i = 0; i < count; ++i) {
                if (!skip_value(file, et)) return false;
            }
            return true;
        }
        default:
            return false;
    }
}

} // namespace

std::size_t GGUFReader::ggml_type_block_size(GGMLType type) {
    switch (type) {
        case GGMLType::Q4_0:
        case GGMLType::Q4_1:
        case GGMLType::Q5_0:
        case GGMLType::Q5_1:
        case GGMLType::Q8_0:
        case GGMLType::Q8_1:
        case GGMLType::IQ4_NL:
            return 32;
        case GGMLType::Q2_K:
        case GGMLType::Q3_K:
        case GGMLType::Q4_K:
        case GGMLType::Q5_K:
        case GGMLType::Q6_K:
        case GGMLType::Q8_K:
        case GGMLType::IQ2_XXS:
        case GGMLType::IQ2_XS:
        case GGMLType::IQ2_S:
        case GGMLType::IQ3_XXS:
        case GGMLType::IQ3_S:
        case GGMLType::IQ1_S:
        case GGMLType::IQ1_M:
        case GGMLType::IQ4_XS:
            return 256;
        default:
            return 1;
    }
}

std::size_t GGUFReader::ggml_type_block_bytes(GGMLType type) {
    switch (type) {
        case GGMLType::F32: return 4;
        case GGMLType::F16: return 2;
        case GGMLType::BF16: return 2;
        case GGMLType::I8: return 1;
        case GGMLType::I16: return 2;
        case GGMLType::I32: return 4;
        case GGMLType::I64: return 8;
        case GGMLType::F64: return 8;
        case GGMLType::Q4_0: return 18;
        case GGMLType::Q4_1: return 20;
        case GGMLType::Q5_0: return 22;
        case GGMLType::Q5_1: return 24;
        case GGMLType::Q8_0: return 34;
        case GGMLType::Q8_1: return 36;
        case GGMLType::IQ4_NL: return 18;
        case GGMLType::Q2_K: return 84;
        case GGMLType::Q3_K: return 110;
        case GGMLType::Q4_K: return 144;
        case GGMLType::Q5_K: return 176;
        case GGMLType::Q6_K: return 210;
        case GGMLType::Q8_K: return 292;
        case GGMLType::IQ2_XXS: return 66;
        case GGMLType::IQ2_XS: return 74;
        case GGMLType::IQ2_S: return 82;
        case GGMLType::IQ3_XXS: return 98;
        case GGMLType::IQ3_S: return 110;
        case GGMLType::IQ1_S: return 50;
        case GGMLType::IQ1_M: return 56;
        case GGMLType::IQ4_XS: return 136;
        default: return 4;
    }
}

bool GGUFReader::load(const std::string& path) {
    file_path_ = path;
    meta_ = GGUFMeta{};
    alignment_ = 32;

    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::cerr << "GGUFReader: cannot open " << path << "\n";
        return false;
    }

    file.seekg(0, std::ios::end);
    file_size_ = static_cast<std::size_t>(file.tellg());
    file.seekg(0, std::ios::beg);

    GGUFHeader hdr{};
    if (!file.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
        std::cerr << "GGUFReader: failed to read header\n";
        return false;
    }
    if (hdr.magic != 0x46554747u) {
        std::cerr << "GGUFReader: bad magic\n";
        return false;
    }
    if (hdr.version < 2 || hdr.version > 3) {
        std::cerr << "GGUFReader: unsupported GGUF version " << hdr.version << "\n";
        return false;
    }
    meta_.header = hdr;
    meta_.kv.reserve(static_cast<std::size_t>(hdr.kv_count));

    for (std::uint64_t i = 0; i < hdr.kv_count; ++i) {
        GGUFMetaKV kv;
        if (!read_string(file, kv.key)) {
            std::cerr << "GGUFReader: failed reading KV key " << i << "\n";
            return false;
        }
        std::uint32_t raw_type = 0;
        if (!file.read(reinterpret_cast<char*>(&raw_type), sizeof(raw_type))) {
            std::cerr << "GGUFReader: failed reading KV type for " << kv.key << "\n";
            return false;
        }
        kv.type = static_cast<GGUFValueType>(raw_type);

        switch (kv.type) {
            case GGUFValueType::UINT8: {
                std::uint8_t v = 0;
                if (!file.read(reinterpret_cast<char*>(&v), 1)) return false;
                kv.int_value = v;
                break;
            }
            case GGUFValueType::INT8: {
                std::int8_t v = 0;
                if (!file.read(reinterpret_cast<char*>(&v), 1)) return false;
                kv.int_value = v;
                break;
            }
            case GGUFValueType::UINT16: {
                std::uint16_t v = 0;
                if (!file.read(reinterpret_cast<char*>(&v), 2)) return false;
                kv.int_value = v;
                break;
            }
            case GGUFValueType::INT16: {
                std::int16_t v = 0;
                if (!file.read(reinterpret_cast<char*>(&v), 2)) return false;
                kv.int_value = v;
                break;
            }
            case GGUFValueType::UINT32: {
                std::uint32_t v = 0;
                if (!file.read(reinterpret_cast<char*>(&v), 4)) return false;
                kv.int_value = static_cast<std::int64_t>(v);
                break;
            }
            case GGUFValueType::INT32: {
                std::int32_t v = 0;
                if (!file.read(reinterpret_cast<char*>(&v), 4)) return false;
                kv.int_value = v;
                break;
            }
            case GGUFValueType::FLOAT32: {
                float v = 0.0f;
                if (!file.read(reinterpret_cast<char*>(&v), 4)) return false;
                kv.float_value = static_cast<double>(v);
                break;
            }
            case GGUFValueType::BOOL: {
                std::uint8_t v = 0;
                if (!file.read(reinterpret_cast<char*>(&v), 1)) return false;
                kv.bool_value = (v != 0);
                break;
            }
            case GGUFValueType::STRING: {
                if (!read_string(file, kv.string_value)) return false;
                break;
            }
            case GGUFValueType::ARRAY: {
                const bool want_str = (kv.key == "tokenizer.ggml.tokens" ||
                                       kv.key == "tokenizer.ggml.merges");
                const bool want_int = (kv.key == "tokenizer.ggml.token_type");
                if (!want_str && !want_int) {
                    if (!skip_value(file, GGUFValueType::ARRAY)) {
                        std::cerr << "GGUFReader: failed skipping array KV " << kv.key << "\n";
                        return false;
                    }
                    break;
                }
                std::uint32_t elem_type = 0;
                std::uint64_t count = 0;
                if (!file.read(reinterpret_cast<char*>(&elem_type), sizeof(elem_type))) return false;
                if (!file.read(reinterpret_cast<char*>(&count), sizeof(count))) return false;
                kv.array_type = elem_type;
                kv.array_count = count;
                const auto et = static_cast<GGUFValueType>(elem_type);
                if (want_str && et == GGUFValueType::STRING) {
                    kv.array_values.resize(static_cast<std::size_t>(count));
                    for (std::uint64_t j = 0; j < count; ++j) {
                        if (!read_string(file, kv.array_values[static_cast<std::size_t>(j)])) {
                            std::cerr << "GGUFReader: failed reading string array " << kv.key << "\n";
                            return false;
                        }
                    }
                } else if (want_int && (et == GGUFValueType::INT32 || et == GGUFValueType::UINT32)) {
                    kv.int_array_values.resize(static_cast<std::size_t>(count));
                    if (count > 0) {
                        std::vector<std::uint32_t> raw_i32(static_cast<std::size_t>(count));
                        if (!file.read(reinterpret_cast<char*>(raw_i32.data()),
                                       static_cast<std::streamsize>(count * 4))) {
                            std::cerr << "GGUFReader: failed reading int array " << kv.key << "\n";
                            return false;
                        }
                        for (std::size_t j = 0; j < static_cast<std::size_t>(count); ++j) {
                            if (et == GGUFValueType::INT32) {
                                kv.int_array_values[j] = static_cast<std::int64_t>(static_cast<std::int32_t>(raw_i32[j]));
                            } else {
                                kv.int_array_values[j] = static_cast<std::int64_t>(raw_i32[j]);
                            }
                        }
                    }
                } else {
                    if (!skip_value(file, GGUFValueType::ARRAY)) {
                        std::cerr << "GGUFReader: failed skipping array KV " << kv.key << "\n";
                        return false;
                    }
                }
                break;
            }
            case GGUFValueType::UINT64: {
                std::uint64_t v = 0;
                if (!file.read(reinterpret_cast<char*>(&v), 8)) return false;
                kv.int_value = static_cast<std::int64_t>(v);
                break;
            }
            case GGUFValueType::INT64: {
                std::int64_t v = 0;
                if (!file.read(reinterpret_cast<char*>(&v), 8)) return false;
                kv.int_value = v;
                break;
            }
            case GGUFValueType::FLOAT64: {
                double v = 0.0;
                if (!file.read(reinterpret_cast<char*>(&v), 8)) return false;
                kv.float_value = v;
                break;
            }
            default:
                std::cerr << "GGUFReader: unknown KV type " << raw_type << " for " << kv.key << "\n";
                return false;
        }

        if (kv.key == "general.alignment" && kv.int_value > 0) {
            alignment_ = static_cast<std::uint64_t>(kv.int_value);
        }
        meta_.kv.push_back(std::move(kv));
    }

    // Immediately after KV pairs (no alignment padding in GGUF v2/v3), read tensor infos
    meta_.tensors.reserve(static_cast<std::size_t>(hdr.tensor_count));
    for (std::uint64_t i = 0; i < hdr.tensor_count; ++i) {
        TensorInfo ti;
        if (!read_string(file, ti.name)) {
            std::cerr << "GGUFReader: failed reading tensor name " << i << "\n";
            return false;
        }
        std::uint32_t n_dims = 0;
        if (!file.read(reinterpret_cast<char*>(&n_dims), sizeof(n_dims))) return false;
        ti.dims.resize(n_dims);
        for (std::uint32_t j = 0; j < n_dims; ++j) {
            std::uint64_t dim = 0;
            if (!file.read(reinterpret_cast<char*>(&dim), sizeof(dim))) return false;
            ti.dims[j] = static_cast<std::int64_t>(dim);
        }
        // GGML stores dims innermost-first [ne0, ne1, ...]; reverse to row-major [rows, cols]
        if (n_dims >= 2) {
            std::reverse(ti.dims.begin(), ti.dims.end());
        }

        std::uint32_t raw_type = 0;
        if (!file.read(reinterpret_cast<char*>(&raw_type), sizeof(raw_type))) return false;
        ti.type = static_cast<GGMLType>(raw_type);

        std::uint64_t offset = 0;
        if (!file.read(reinterpret_cast<char*>(&offset), sizeof(offset))) return false;
        ti.offset = offset;

        std::size_t numel = 1;
        for (auto d : ti.dims) numel *= static_cast<std::size_t>(d);

        const std::size_t bs = ggml_type_block_size(ti.type);
        const std::size_t bb = ggml_type_block_bytes(ti.type);
        if (bs <= 1) {
            ti.size_bytes = numel * bb;
        } else {
            ti.size_bytes = ((numel + bs - 1) / bs) * bb;
        }

        meta_.tensors.push_back(std::move(ti));
    }

    auto info_end = static_cast<std::uint64_t>(file.tellg());
    tensor_data_start_ = static_cast<std::streampos>(align_to(info_end, alignment_));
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
        std::cerr << "GGUFReader: seek to tensor offset failed for " << ti.name << "\n";
        return false;
    }

    if (ti.type == GGMLType::F32) {
        out = Tensor(Tensor::DType::F32, ti.dims);
    } else if (ti.type == GGMLType::F16) {
        out = Tensor(Tensor::DType::F16, ti.dims);
    } else if (ti.type == GGMLType::BF16) {
        out = Tensor(Tensor::DType::BF16, ti.dims);
    } else {
        out = Tensor(Tensor::DType::I8, {static_cast<std::int64_t>(ti.size_bytes)});
    }

    if (!file.read(static_cast<char*>(out.data()), static_cast<std::streamsize>(ti.size_bytes))) {
        std::cerr << "GGUFReader: short read for tensor " << ti.name << "\n";
        return false;
    }
    return true;
}

bool GGUFReader::load_tensor_raw(std::size_t tensor_idx, std::vector<std::uint8_t>& out_bytes) const {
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
        std::cerr << "GGUFReader: seek to tensor offset failed for " << ti.name << "\n";
        return false;
    }
    out_bytes.resize(ti.size_bytes);
    if (!file.read(reinterpret_cast<char*>(out_bytes.data()),
                   static_cast<std::streamsize>(ti.size_bytes))) {
        std::cerr << "GGUFReader: short raw read for tensor " << ti.name << "\n";
        return false;
    }
    return true;
}

} // namespace battlemage
