#include "quant.h"

#include <cmath>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>

namespace battlemage {

// ----- Read little-endian fp16 -----

static std::uint16_t read_fp16(const std::uint8_t* ptr) {
    return static_cast<std::uint16_t>(ptr[0]) | (static_cast<std::uint16_t>(ptr[1]) << 8);
}

float fp16_to_f32(const std::uint8_t* ptr) {
    std::uint16_t bits = read_fp16(ptr);
    int sign = (bits >> 15) & 0x1;
    int exp = (bits >> 10) & 0x1F;
    int mant = bits & 0x3FF;

    if (exp == 0) {
        // Denormalized or zero
        return (sign ? -1.0f : 1.0f) * std::ldexp(static_cast<float>(mant), -24);
    } else if (exp == 31) {
        // Inf or NaN
        return (sign ? -1.0f : 1.0f) * std::numeric_limits<float>::infinity();
    } else {
        return (sign ? -1.0f : 1.0f) * std::ldexp(
            static_cast<float>(mant + 1024) / 1024.0f, exp - 15);
    }
}

// ----- Q4_0 dequantization -----
// Block: 32 weights packed 4-bit each (16 bytes) + scale fp16 (2 bytes) = 18 bytes
// Weight = (nibble - 8) * scale
void dequantize_q4_0(const std::uint8_t* block_data, float* out) {
    float scale = fp16_to_f32(block_data + 16);
    for (int i = 0; i < 32; ++i) {
        std::uint8_t packed = block_data[i / 2];
        int nibble = (i % 2 == 0) ? (packed & 0x0F) : (packed >> 4);
        int8_t sval = static_cast<int8_t>(nibble) - 8;
        out[i] = static_cast<float>(sval) * scale;
    }
}

// ----- Q4_1 dequantization -----
// Block: 32 weights + scale fp16 (2 bytes) + min fp16 (2 bytes) = 20 bytes
// Weight = nibble * scale + min
void dequantize_q4_1(const std::uint8_t* block_data, float* out) {
    float scale = fp16_to_f32(block_data + 16);
    float min_val = fp16_to_f32(block_data + 18);
    for (int i = 0; i < 32; ++i) {
        std::uint8_t packed = block_data[i / 2];
        int nibble = (i % 2 == 0) ? (packed & 0x0F) : (packed >> 4);
        out[i] = static_cast<float>(nibble) * scale + min_val;
    }
}

// ----- Q8_0 dequantization -----
// Block: 32 weights as int8 (32 bytes) + scale fp16 (2 bytes) = 34 bytes
// Weight = int8_value * scale
void dequantize_q8_0(const std::uint8_t* block_data, float* out) {
    float scale = fp16_to_f32(block_data + 32);
    for (int i = 0; i < 32; ++i) {
        int8_t sval = static_cast<int8_t>(block_data[i]);
        out[i] = static_cast<float>(sval) * scale;
    }
}

// ----- Q8_1 dequantization -----
// Block: 32 weights + scale fp16 (2 bytes) + min fp16 (2 bytes) = 36 bytes
// Weight = int8_value * scale + min
void dequantize_q8_1(const std::uint8_t* block_data, float* out) {
    float scale = fp16_to_f32(block_data + 32);
    float min_val = fp16_to_f32(block_data + 34);
    for (int i = 0; i < 32; ++i) {
        int8_t sval = static_cast<int8_t>(block_data[i]);
        out[i] = static_cast<float>(sval) * scale + min_val;
    }
}

// ----- Generic dequantizer -----

bool dequantize_tensor(const TensorInfo& info, const std::uint8_t* raw, Tensor& out) {
    std::size_t numel = 1;
    for (auto d : info.dims) numel *= static_cast<std::size_t>(d);

    switch (info.type) {
        case GGMLType::F32: {
            out = Tensor(Tensor::DType::F32, info.dims);
            std::memcpy(out.data(), raw, numel * 4);
            return true;
        }
        case GGMLType::F16: {
            out = Tensor(Tensor::DType::F16, info.dims);
            std::memcpy(out.data(), raw, numel * 2);
            return true;
        }
        case GGMLType::BF16: {
            out = Tensor(Tensor::DType::BF16, info.dims);
            std::memcpy(out.data(), raw, numel * 2);
            return true;
        }
        case GGMLType::Q4_0: {
            out = Tensor(Tensor::DType::F32, info.dims);
            float* f32 = static_cast<float*>(out.data());
            std::size_t block_bytes = 18;
            for (std::size_t b = 0; b * 32 < numel; ++b) {
                dequantize_q4_0(raw + b * block_bytes, f32 + b * 32);
            }
            return true;
        }
        case GGMLType::Q4_1: {
            out = Tensor(Tensor::DType::F32, info.dims);
            float* f32 = static_cast<float*>(out.data());
            std::size_t block_bytes = 20;
            for (std::size_t b = 0; b * 32 < numel; ++b) {
                dequantize_q4_1(raw + b * block_bytes, f32 + b * 32);
            }
            return true;
        }
        case GGMLType::Q8_0: {
            out = Tensor(Tensor::DType::F32, info.dims);
            float* f32 = static_cast<float*>(out.data());
            std::size_t block_bytes = 34;
            for (std::size_t b = 0; b * 32 < numel; ++b) {
                dequantize_q8_0(raw + b * block_bytes, f32 + b * 32);
            }
            return true;
        }
        case GGMLType::Q8_1: {
            out = Tensor(Tensor::DType::F32, info.dims);
            float* f32 = static_cast<float*>(out.data());
            std::size_t block_bytes = 36;
            for (std::size_t b = 0; b * 32 < numel; ++b) {
                dequantize_q8_1(raw + b * block_bytes, f32 + b * 32);
            }
            return true;
        }
        default: {
            std::cerr << "dequantize_tensor: unsupported GGML type "
                      << static_cast<std::uint32_t>(info.type) << "\n";
            return false;
        }
    }
}

bool load_and_dequantize_tensor(const GGUFReader& reader, std::size_t tensor_idx, Tensor& out) {
    if (tensor_idx >= reader.meta().tensors.size()) {
        std::cerr << "load_and_dequantize_tensor: index out of range\n";
        return false;
    }

    const auto& ti = reader.meta().tensors[tensor_idx];

    (void)reader; (void)ti; (void)out;
    std::cerr << "load_and_dequantize_tensor: use load_tensor_data + dequantize_tensor directly\n";
    return false;
}

} // namespace battlemage
