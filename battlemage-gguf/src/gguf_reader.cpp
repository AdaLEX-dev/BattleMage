#include "gguf_reader.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unordered_set>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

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

bool skip_bytes(std::ifstream& file, std::uint64_t n) {
    if (n == 0) return true;
    return static_cast<bool>(file.seekg(static_cast<std::streamoff>(n), std::ios::cur));
}

bool skip_array_body(std::ifstream& file, std::uint32_t elem_type, std::uint64_t count) {
    const auto et = static_cast<GGUFValueType>(elem_type);
    switch (et) {
        case GGUFValueType::UINT8:
        case GGUFValueType::INT8:
        case GGUFValueType::BOOL:
            return skip_bytes(file, count);
        case GGUFValueType::UINT16:
        case GGUFValueType::INT16:
            return skip_bytes(file, count * 2);
        case GGUFValueType::UINT32:
        case GGUFValueType::INT32:
        case GGUFValueType::FLOAT32:
            return skip_bytes(file, count * 4);
        case GGUFValueType::UINT64:
        case GGUFValueType::INT64:
        case GGUFValueType::FLOAT64:
            return skip_bytes(file, count * 8);
        case GGUFValueType::STRING: {
            for (std::uint64_t i = 0; i < count; ++i) {
                std::uint64_t len = 0;
                if (!file.read(reinterpret_cast<char*>(&len), sizeof(len))) return false;
                if (!skip_bytes(file, len)) return false;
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
        case GGMLType::MXFP4:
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
        case GGMLType::MXFP4: return 17;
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

namespace {

struct ShardParseResult {
    GGUFHeader header;
    std::vector<GGUFMetaKV> kv;
    std::vector<TensorInfo> tensors;
    GGUFShardInfo info;
    bool ok = false;
};

ShardParseResult parse_gguf_shard(const std::string& path) {
    ShardParseResult res;
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::cerr << "GGUFReader: cannot open " << path << "\n";
        return res;
    }

    file.seekg(0, std::ios::end);
    std::uint64_t fsize = static_cast<std::uint64_t>(file.tellg());
    file.seekg(0, std::ios::beg);
    res.info.file_size = static_cast<std::size_t>(fsize);
    res.info.path = path;
    std::uint64_t alignment = 32;

    GGUFHeader hdr{};
    if (!file.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
        std::cerr << "GGUFReader: failed to read header\n";
        return res;
    }
    if (hdr.magic != 0x46554747u) {
        std::cerr << "GGUFReader: bad magic\n";
        return res;
    }
    if (hdr.version < 2 || hdr.version > 3) {
        std::cerr << "GGUFReader: unsupported GGUF version " << hdr.version << "\n";
        return res;
    }
    res.header = hdr;
    res.kv.reserve(static_cast<std::size_t>(hdr.kv_count));

    for (std::uint64_t i = 0; i < hdr.kv_count; ++i) {
        GGUFMetaKV kv;
        if (!read_string(file, kv.key)) {
            std::cerr << "GGUFReader: failed reading KV key " << i << "\n";
            return res;
        }
        std::uint32_t raw_type = 0;
        if (!file.read(reinterpret_cast<char*>(&raw_type), sizeof(raw_type))) {
            std::cerr << "GGUFReader: failed reading KV type for " << kv.key << "\n";
            return res;
        }
        kv.type = static_cast<GGUFValueType>(raw_type);

        switch (kv.type) {
            case GGUFValueType::UINT8: {
                std::uint8_t v = 0;
                if (!file.read(reinterpret_cast<char*>(&v), 1)) return res;
                kv.int_value = v;
                break;
            }
            case GGUFValueType::INT8: {
                std::int8_t v = 0;
                if (!file.read(reinterpret_cast<char*>(&v), 1)) return res;
                kv.int_value = v;
                break;
            }
            case GGUFValueType::UINT16: {
                std::uint16_t v = 0;
                if (!file.read(reinterpret_cast<char*>(&v), 2)) return res;
                kv.int_value = v;
                break;
            }
            case GGUFValueType::INT16: {
                std::int16_t v = 0;
                if (!file.read(reinterpret_cast<char*>(&v), 2)) return res;
                kv.int_value = v;
                break;
            }
            case GGUFValueType::UINT32: {
                std::uint32_t v = 0;
                if (!file.read(reinterpret_cast<char*>(&v), 4)) return res;
                kv.int_value = static_cast<std::int64_t>(v);
                break;
            }
            case GGUFValueType::INT32: {
                std::int32_t v = 0;
                if (!file.read(reinterpret_cast<char*>(&v), 4)) return res;
                kv.int_value = v;
                break;
            }
            case GGUFValueType::FLOAT32: {
                float v = 0.0f;
                if (!file.read(reinterpret_cast<char*>(&v), 4)) return res;
                kv.float_value = static_cast<double>(v);
                break;
            }
            case GGUFValueType::BOOL: {
                std::uint8_t v = 0;
                if (!file.read(reinterpret_cast<char*>(&v), 1)) return res;
                kv.bool_value = (v != 0);
                kv.int_value = kv.bool_value ? 1 : 0;
                break;
            }
            case GGUFValueType::STRING: {
                if (!read_string(file, kv.string_value)) return res;
                break;
            }
            case GGUFValueType::ARRAY: {
                std::uint32_t elem_type = 0;
                std::uint64_t count = 0;
                if (!file.read(reinterpret_cast<char*>(&elem_type), sizeof(elem_type))) return res;
                if (!file.read(reinterpret_cast<char*>(&count), sizeof(count))) return res;
                kv.array_type = elem_type;
                kv.array_count = count;

                const auto et = static_cast<GGUFValueType>(elem_type);
                const bool want_str = (kv.key == "tokenizer.ggml.tokens" ||
                                       kv.key == "tokenizer.ggml.merges");
                const bool want_int = (kv.key == "tokenizer.ggml.token_type");
                const bool keep_small = (count <= 4096);

                if (et == GGUFValueType::STRING) {
                    if (want_str || keep_small) {
                        kv.array_values.resize(static_cast<std::size_t>(count));
                        for (std::uint64_t j = 0; j < count; ++j) {
                            if (!read_string(file, kv.array_values[static_cast<std::size_t>(j)])) {
                                std::cerr << "GGUFReader: failed reading string array " << kv.key << "\n";
                                return res;
                            }
                        }
                    } else {
                        if (!skip_array_body(file, elem_type, count)) {
                            std::cerr << "GGUFReader: failed skipping string array " << kv.key << "\n";
                            return res;
                        }
                    }
                } else if (et == GGUFValueType::BOOL || et == GGUFValueType::UINT8 ||
                           et == GGUFValueType::INT8 || et == GGUFValueType::UINT16 ||
                           et == GGUFValueType::INT16 || et == GGUFValueType::UINT32 ||
                           et == GGUFValueType::INT32) {
                    if (want_int || keep_small) {
                        std::uint64_t esize = 4;
                        if (et == GGUFValueType::BOOL || et == GGUFValueType::UINT8 || et == GGUFValueType::INT8) esize = 1;
                        else if (et == GGUFValueType::UINT16 || et == GGUFValueType::INT16) esize = 2;
                        std::vector<std::uint8_t> raw(static_cast<std::size_t>(count * esize));
                        if (count > 0 && !file.read(reinterpret_cast<char*>(raw.data()),
                                                    static_cast<std::streamsize>(raw.size()))) {
                            std::cerr << "GGUFReader: failed reading int array " << kv.key << "\n";
                            return res;
                        }
                        kv.int_array_values.resize(static_cast<std::size_t>(count));
                        for (std::size_t j = 0; j < static_cast<std::size_t>(count); ++j) {
                            std::int64_t v = 0;
                            if (esize == 1) {
                                v = (et == GGUFValueType::INT8)
                                        ? static_cast<std::int64_t>(static_cast<std::int8_t>(raw[j]))
                                        : static_cast<std::int64_t>(raw[j]);
                            } else if (esize == 2) {
                                std::uint16_t u;
                                std::memcpy(&u, raw.data() + j * 2, 2);
                                v = (et == GGUFValueType::INT16)
                                        ? static_cast<std::int64_t>(static_cast<std::int16_t>(u))
                                        : static_cast<std::int64_t>(u);
                            } else {
                                std::uint32_t u;
                                std::memcpy(&u, raw.data() + j * 4, 4);
                                v = (et == GGUFValueType::INT32)
                                        ? static_cast<std::int64_t>(static_cast<std::int32_t>(u))
                                        : static_cast<std::int64_t>(u);
                            }
                            kv.int_array_values[j] = v;
                        }
                    } else {
                        if (!skip_array_body(file, elem_type, count)) return res;
                    }
                } else if (et == GGUFValueType::UINT64 || et == GGUFValueType::INT64) {
                    if (keep_small) {
                        std::vector<std::uint64_t> raw(static_cast<std::size_t>(count));
                        if (count > 0 && !file.read(reinterpret_cast<char*>(raw.data()),
                                                    static_cast<std::streamsize>(count * 8))) {
                            std::cerr << "GGUFReader: failed reading u64 array " << kv.key << "\n";
                            return res;
                        }
                        kv.u64_array_values = std::move(raw);
                    } else {
                        if (!skip_array_body(file, elem_type, count)) return res;
                    }
                } else if (et == GGUFValueType::FLOAT32 || et == GGUFValueType::FLOAT64) {
                    if (!skip_array_body(file, elem_type, count)) return res;
                } else {
                    std::cerr << "GGUFReader: unsupported array elem type " << elem_type
                              << " for " << kv.key << "\n";
                    return res;
                }
                break;
            }
            case GGUFValueType::UINT64: {
                std::uint64_t v = 0;
                if (!file.read(reinterpret_cast<char*>(&v), 8)) return res;
                kv.int_value = static_cast<std::int64_t>(v);
                break;
            }
            case GGUFValueType::INT64: {
                std::int64_t v = 0;
                if (!file.read(reinterpret_cast<char*>(&v), 8)) return res;
                kv.int_value = v;
                break;
            }
            case GGUFValueType::FLOAT64: {
                double v = 0.0;
                if (!file.read(reinterpret_cast<char*>(&v), 8)) return res;
                kv.float_value = v;
                break;
            }
            default:
                std::cerr << "GGUFReader: unknown KV type " << raw_type << " for " << kv.key << "\n";
                return res;
        }

        if (kv.key == "general.alignment" && kv.int_value > 0) {
            alignment = static_cast<std::uint64_t>(kv.int_value);
        }
        res.kv.push_back(std::move(kv));
    }

    // Tensor info table (no alignment padding between KVs and tensor table in GGUF v2/v3)
    res.tensors.reserve(static_cast<std::size_t>(hdr.tensor_count));
    for (std::uint64_t i = 0; i < hdr.tensor_count; ++i) {
        TensorInfo ti;
        if (!read_string(file, ti.name)) {
            std::cerr << "GGUFReader: failed reading tensor name " << i << "\n";
            return res;
        }
        std::uint32_t n_dims = 0;
        if (!file.read(reinterpret_cast<char*>(&n_dims), sizeof(n_dims))) return res;
        ti.dims.resize(n_dims);
        for (std::uint32_t j = 0; j < n_dims; ++j) {
            std::uint64_t dim = 0;
            if (!file.read(reinterpret_cast<char*>(&dim), sizeof(dim))) return res;
            ti.dims[j] = static_cast<std::int64_t>(dim);
        }
        // GGML stores dims innermost-first [ne0, ne1, ...]; reverse to row-major [rows, cols]
        if (n_dims >= 2) {
            std::reverse(ti.dims.begin(), ti.dims.end());
        }

        std::uint32_t raw_type = 0;
        if (!file.read(reinterpret_cast<char*>(&raw_type), sizeof(raw_type))) return res;
        ti.type = static_cast<GGMLType>(raw_type);

        std::uint64_t offset = 0;
        if (!file.read(reinterpret_cast<char*>(&offset), sizeof(offset))) return res;
        ti.offset = offset;

        std::size_t numel = 1;
        for (auto d : ti.dims) numel *= static_cast<std::size_t>(d);

        const std::size_t bs = GGUFReader::ggml_type_block_size(ti.type);
        const std::size_t bb = GGUFReader::ggml_type_block_bytes(ti.type);
        if (bs <= 1) {
            ti.size_bytes = numel * bb;
        } else {
            ti.size_bytes = ((numel + bs - 1) / bs) * bb;
        }

        res.tensors.push_back(std::move(ti));
    }

    const std::uint64_t info_end = static_cast<std::uint64_t>(file.tellg());
    res.info.tensor_data_start = align_to(info_end, alignment);
    res.info.alignment = alignment;
    res.ok = true;
    return res;
}

std::string replace_shard_index(const std::string& path, int shard_one_based) {
    const std::size_t p = path.rfind("-of-");
    if (p == std::string::npos || p < 5) return "";
    for (std::size_t k = p - 5; k < p; ++k) {
        if (path[k] < '0' || path[k] > '9') return "";
    }
    std::string out = path;
    char buf[8];
    std::snprintf(buf, sizeof(buf), "%05d", shard_one_based);
    for (int k = 0; k < 5; ++k) out[p - 5 + static_cast<std::size_t>(k)] = buf[k];
    return out;
}

} // namespace

bool GGUFReader::load(const std::string& path) {
    auto primary = parse_gguf_shard(path);
    if (!primary.ok) return false;

    std::uint32_t split_count = 1;
    std::uint32_t split_no = 0;
    for (const auto& kv : primary.kv) {
        if (kv.key == "split.count" && kv.int_value > 0) {
            split_count = static_cast<std::uint32_t>(kv.int_value);
        } else if (kv.key == "split.no") {
            split_no = static_cast<std::uint32_t>(kv.int_value);
        }
    }

    if (split_count <= 1) {
        return load_files({path});
    }

    if (split_no != 0) {
        const std::string first = replace_shard_index(path, 1);
        if (!first.empty() && first != path) {
            std::vector<std::string> all;
            all.reserve(split_count);
            for (std::uint32_t i = 1; i <= split_count; ++i) {
                all.push_back(replace_shard_index(path, static_cast<int>(i)));
            }
            return load_files(all);
        }
    }

    std::vector<std::string> all;
    all.reserve(split_count);
    all.push_back(path);
    for (std::uint32_t i = 2; i <= split_count; ++i) {
        const std::string sib = replace_shard_index(path, static_cast<int>(i));
        if (sib.empty()) {
            std::cerr << "GGUFReader: split.count=" << split_count
                      << " but cannot derive shard " << i << " path from " << path << "\n";
            return false;
        }
        all.push_back(sib);
    }
    return load_files(all);
}

bool GGUFReader::load_files(const std::vector<std::string>& paths) {
    file_path_ = paths.empty() ? std::string() : paths[0];
    meta_ = GGUFMeta{};
    shards_.clear();
    mappings_.clear();
    mappings_ready_.store(false, std::memory_order_release);
    file_size_ = 0;
    alignment_ = 32;

    if (paths.empty()) return false;

    std::unordered_set<std::string> seen_kv;
    for (std::size_t si = 0; si < paths.size(); ++si) {
        auto pr = parse_gguf_shard(paths[si]);
        if (!pr.ok) {
            std::cerr << "GGUFReader: failed loading shard " << paths[si] << "\n";
            return false;
        }
        shards_.push_back(pr.info);
        file_size_ += pr.info.file_size;
        if (si == 0) {
            meta_.header = pr.header;
            alignment_ = pr.info.alignment;
        }
        for (auto& kv : pr.kv) {
            if (kv.key == "general.alignment") continue;
            if (!seen_kv.insert(kv.key).second) continue;
            meta_.kv.push_back(std::move(kv));
        }
        for (auto& ti : pr.tensors) {
            ti.shard = static_cast<std::uint32_t>(si);
            meta_.tensors.push_back(std::move(ti));
        }
    }
    tensor_data_start_ = static_cast<std::streampos>(shards_[0].tensor_data_start);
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
    if (ti.shard >= shards_.size()) {
        std::cerr << "GGUFReader: invalid shard index for " << ti.name << "\n";
        return false;
    }
    const auto& sh = shards_[ti.shard];
    std::ifstream file(sh.path, std::ios::binary);
    if (!file) {
        std::cerr << "GGUFReader: cannot open " << sh.path << "\n";
        return false;
    }

    file.seekg(static_cast<std::streamoff>(sh.tensor_data_start + ti.offset));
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
    if (ti.shard >= shards_.size()) {
        std::cerr << "GGUFReader: invalid shard index for " << ti.name << "\n";
        return false;
    }
    const auto& sh = shards_[ti.shard];
    std::ifstream file(sh.path, std::ios::binary);
    if (!file) {
        std::cerr << "GGUFReader: cannot open " << sh.path << "\n";
        return false;
    }
    file.seekg(static_cast<std::streamoff>(sh.tensor_data_start + ti.offset));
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

bool GGUFReader::load_tensor_raw_range(std::size_t tensor_idx, std::uint64_t byte_offset,
                                       std::size_t len, std::vector<std::uint8_t>& out_bytes) const {
    if (tensor_idx >= meta_.tensors.size()) return false;
    const auto& ti = meta_.tensors[tensor_idx];
    if (byte_offset > ti.size_bytes || len > ti.size_bytes - byte_offset) return false;
    if (ti.shard >= shards_.size()) return false;
    const auto& sh = shards_[ti.shard];
    std::ifstream file(sh.path, std::ios::binary);
    if (!file) return false;
    file.seekg(static_cast<std::streamoff>(sh.tensor_data_start + ti.offset + byte_offset));
    if (!file) return false;
    out_bytes.resize(len);
    if (len > 0 && !file.read(reinterpret_cast<char*>(out_bytes.data()),
                              static_cast<std::streamsize>(len))) {
        return false;
    }
    return true;
}

namespace {

} // namespace

GGUFReader::MappedShard::~MappedShard() { close(); }

void GGUFReader::MappedShard::close() {
#ifdef _WIN32
    if (map_handle) { UnmapViewOfFile(map_handle); map_handle = nullptr; }
    if (file_handle) { CloseHandle(file_handle); file_handle = nullptr; }
#else
    if (data && size) { munmap(const_cast<std::uint8_t*>(data), size); }
    if (fd >= 0) { ::close(fd); fd = -1; }
#endif
    data = nullptr;
    size = 0;
}

bool GGUFReader::MappedShard::open(const std::string& path, std::size_t expect_size) {
    close();
    size = expect_size;
#ifdef _WIN32
    HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) return false;
    file_handle = fh;
    if (size == 0) return false;
    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) { close(); return false; }
    map_handle = mh;
    void* p = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!p) { close(); return false; }
    data = static_cast<const std::uint8_t*>(p);
    return true;
#else
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    if (size == 0) return false;
    void* p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) { close(); return false; }
#ifdef MADV_RANDOM
    ::madvise(p, size, MADV_RANDOM);
#endif
    data = static_cast<const std::uint8_t*>(p);
    return true;
#endif
}

GGUFReader::~GGUFReader() = default;

const std::uint8_t* GGUFReader::tensor_raw_ptr(std::size_t tensor_idx, std::uint64_t byte_offset,
                                               std::size_t len) const {
    if (tensor_idx >= meta_.tensors.size()) return nullptr;
    const auto& ti = meta_.tensors[tensor_idx];
    if (byte_offset > ti.size_bytes || len > ti.size_bytes - byte_offset) return nullptr;
    if (ti.shard >= shards_.size()) return nullptr;
    // Lazily memory-map all shards on first use (thread-safe; called from parallel
    // embedding gather / T4 transcode pool / promoter threads).
    if (!mappings_ready_.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(mappings_mu_);
        if (!mappings_ready_.load(std::memory_order_relaxed)) {
            mappings_.clear();
            mappings_.resize(shards_.size());
            for (std::size_t i = 0; i < shards_.size(); ++i) {
                mappings_[i] = std::make_unique<MappedShard>();
                mappings_[i]->open(shards_[i].path, shards_[i].file_size);
            }
            mappings_ready_.store(true, std::memory_order_release);
        }
    }
    const auto& m = mappings_[ti.shard];
    if (!m || !m->data) return nullptr;
    const std::uint64_t off = shards_[ti.shard].tensor_data_start + ti.offset + byte_offset;
    if (off + len > m->size) return nullptr;
    return m->data + off;
}

} // namespace battlemage
