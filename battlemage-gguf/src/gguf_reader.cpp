#include "gguf_reader.h"

#include <fstream>
#include <cstring>
#include <stdexcept>
#include <iostream>

namespace battlemage {

bool GGUFReader::load_metadata(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::cerr << "GGUFReader: cannot open " << path << "\n";
        return false;
    }

    file.seekg(0, std::ios::end);
    file_size_ = static_cast<std::size_t>(file.tellg());
    file.seekg(0, std::ios::beg);

    GGUFHeader hdr;
    file.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (hdr.magic != 0x46554747) {
        std::cerr << "GGUFReader: bad magic\n";
        return false;
    }

    meta_.header = hdr;

    // Read key-value pairs (simplified: uint8 type + string key + value)
    for (std::uint64_t i = 0; i < hdr.kv_count; ++i) {
        std::uint8_t kv_type;
        file.read(reinterpret_cast<char*>(&kv_type), 1);

        std::uint32_t key_len;
        file.read(reinterpret_cast<char*>(&key_len), 4);
        std::string key(key_len, '\0');
        file.read(&key[0], key_len);

        std::string value;
        switch (kv_type) {
            case 0: { // F32
                float f; file.read(reinterpret_cast<char*>(&f), 4);
                value = std::to_string(f);
                break;
            }
            case 1: { // I64
                std::int64_t v; file.read(reinterpret_cast<char*>(&v), 8);
                value = std::to_string(v);
                break;
            }
            case 2: { // UI64
                std::uint64_t v; file.read(reinterpret_cast<char*>(&v), 8);
                value = std::to_string(v);
                break;
            }
            case 3: { // BOOL
                bool b; file.read(reinterpret_cast<char*>(&b), 1);
                value = b ? "true" : "false";
                break;
            }
            case 4: { // STRING
                std::uint32_t len; file.read(reinterpret_cast<char*>(&len), 4);
                value.resize(len);
                file.read(&value[0], len);
                break;
            }
            case 5: { // ARRAY
                std::cerr << "GGUFReader: ARRAY type not yet parsed\n";
                break;
            }
            case 6: { // UINT8 / INT8 etc
                std::int8_t v; file.read(reinterpret_cast<char*>(&v), 1);
                value = std::to_string(v);
                break;
            }
            default:
                std::cerr << "GGUFReader: unknown KV type " << (int)kv_type << "\n";
                break;
        }
        meta_.kv.push_back({key, value});
    }

    return true;
}

} // namespace battlemage
