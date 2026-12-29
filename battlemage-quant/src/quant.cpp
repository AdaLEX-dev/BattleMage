#include "quant.h"

#include <cmath>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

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

// ----- Official GGUF v3 block dequantizers (matches ggml-common.h) -----

float bf16_bits_to_f32(std::uint16_t bits) {
    std::uint32_t f = static_cast<std::uint32_t>(bits) << 16;
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

void dequantize_gguf_q4_0(const std::uint8_t* block, float* out) {
    const float d = fp16_to_f32(block);
    const std::uint8_t* qs = block + 2;
    for (int j = 0; j < 16; ++j) {
        int x0 = static_cast<int>(qs[j] & 0x0Fu) - 8;
        int x1 = static_cast<int>(qs[j] >> 4) - 8;
        out[j] = static_cast<float>(x0) * d;
        out[j + 16] = static_cast<float>(x1) * d;
    }
}

void dequantize_gguf_q4_1(const std::uint8_t* block, float* out) {
    const float d = fp16_to_f32(block);
    const float m = fp16_to_f32(block + 2);
    const std::uint8_t* qs = block + 4;
    for (int j = 0; j < 16; ++j) {
        int x0 = static_cast<int>(qs[j] & 0x0Fu);
        int x1 = static_cast<int>(qs[j] >> 4);
        out[j] = static_cast<float>(x0) * d + m;
        out[j + 16] = static_cast<float>(x1) * d + m;
    }
}

void dequantize_gguf_q8_0(const std::uint8_t* block, float* out) {
    const float d = fp16_to_f32(block);
    const auto* qs = reinterpret_cast<const std::int8_t*>(block + 2);
    for (int j = 0; j < 32; ++j) {
        out[j] = static_cast<float>(qs[j]) * d;
    }
}

static void get_scale_min_k4(int j, const std::uint8_t* q, std::uint8_t& d, std::uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = static_cast<std::uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<std::uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

void dequantize_gguf_q4_k(const std::uint8_t* block, float* out) {
    const float d = fp16_to_f32(block);
    const float dmin = fp16_to_f32(block + 2);
    const std::uint8_t* scales = block + 4;
    const std::uint8_t* q = block + 16;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        std::uint8_t sc, m;
        get_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * static_cast<float>(sc);
        const float m1 = dmin * static_cast<float>(m);
        get_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * static_cast<float>(sc);
        const float m2 = dmin * static_cast<float>(m);
        for (int l = 0; l < 32; ++l) {
            out[l] = d1 * static_cast<float>(q[l] & 0x0Fu) - m1;
        }
        for (int l = 0; l < 32; ++l) {
            out[l + 32] = d2 * static_cast<float>(q[l] >> 4) - m2;
        }
        q += 32;
        out += 64;
        is += 2;
    }
}

void dequantize_gguf_q5_k(const std::uint8_t* block, float* out) {
    // Official GGML block_q5_K: d(fp16), dmin(fp16), scales[12], qh[32], qs[128] = 176 bytes
    const float d = fp16_to_f32(block);
    const float dmin = fp16_to_f32(block + 2);
    const std::uint8_t* scales = block + 4;
    const std::uint8_t* qh = block + 16;
    const std::uint8_t* ql = block + 48;
    int is = 0;
    std::uint8_t u1 = 1;
    std::uint8_t u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        std::uint8_t sc, m;
        get_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * static_cast<float>(sc);
        const float m1 = dmin * static_cast<float>(m);
        get_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * static_cast<float>(sc);
        const float m2 = dmin * static_cast<float>(m);
        for (int l = 0; l < 32; ++l) {
            const float q_lo = static_cast<float>((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u));
            out[l] = d1 * q_lo - m1;
        }
        for (int l = 0; l < 32; ++l) {
            const float q_hi = static_cast<float>((ql[l] >> 4) + ((qh[l] & u2) ? 16u : 0u));
            out[l + 32] = d2 * q_hi - m2;
        }
        ql += 32;
        out += 64;
        is += 2;
        u1 = static_cast<std::uint8_t>(u1 << 2);
        u2 = static_cast<std::uint8_t>(u2 << 2);
    }
}

void dequantize_gguf_q6_k(const std::uint8_t* block, float* out) {
    const std::uint8_t* ql = block;
    const std::uint8_t* qh = block + 128;
    const auto* sc = reinterpret_cast<const std::int8_t*>(block + 192);
    const float d = fp16_to_f32(block + 208);
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const std::int8_t q1 = static_cast<std::int8_t>((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const std::int8_t q2 = static_cast<std::int8_t>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const std::int8_t q3 = static_cast<std::int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const std::int8_t q4 = static_cast<std::int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            out[l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
            out[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
            out[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
            out[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
        }
        out += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

// IQ4_NL: 32-weight block (18 bytes): fp16 d + 16 bytes of nibbles; 16-entry non-linear table
static const std::int8_t kValuesIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113,
};

void dequantize_gguf_iq4_nl(const std::uint8_t* block, float* out) {
    const float d = fp16_to_f32(block);
    const std::uint8_t* qs = block + 2;
    for (int j = 0; j < 16; ++j) {
        out[j]      = d * static_cast<float>(kValuesIQ4NL[qs[j] & 0x0Fu]);
        out[j + 16] = d * static_cast<float>(kValuesIQ4NL[qs[j] >> 4]);
    }
}

void dequantize_gguf_mxfp4(const std::uint8_t* block, float* out) {
    // Bit-exact llama.cpp ggml_e8m0_to_fp32_half(e) * doubled integer E2M1 table.
    // Prevents inf * 0.0f = NaN when e == 255 and matches subnormals for e < 2.
    static constexpr std::int8_t kValuesMXFP4[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12,
    };
    const std::uint8_t e = block[0];
    std::uint32_t bits;
    if (e < 2) {
        bits = 0x00200000u << e;
    } else {
        bits = static_cast<std::uint32_t>(e - 1) << 23;
    }
    float d;
    std::memcpy(&d, &bits, sizeof(d));
    const std::uint8_t* qs = block + 1;
    for (int j = 0; j < 16; ++j) {
        out[j]      = d * static_cast<float>(kValuesMXFP4[qs[j] & 0x0Fu]);
        out[j + 16] = d * static_cast<float>(kValuesMXFP4[qs[j] >> 4]);
    }
}

// IQ4_XS: 256-weight super-block (136 bytes): fp16 d, u16 scales_h, u8 scales_l[4], u8 qs[128]
void dequantize_gguf_iq4_xs(const std::uint8_t* block, float* out) {
    const float d = fp16_to_f32(block);
    std::uint16_t scales_h = 0;
    std::memcpy(&scales_h, block + 2, sizeof(scales_h));
    const std::uint8_t* scales_l = block + 4;
    const std::uint8_t* qs = block + 8;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                       (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        for (int j = 0; j < 16; ++j) {
            out[j]      = dl * static_cast<float>(kValuesIQ4NL[qs[j] & 0x0Fu]);
            out[j + 16] = dl * static_cast<float>(kValuesIQ4NL[qs[j] >> 4]);
        }
        out += 32;
        qs += 16;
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
            out = Tensor(Tensor::DType::F32, info.dims);
            auto* f32 = static_cast<float*>(out.data());
            for (std::size_t i = 0; i < numel; ++i) {
                f32[i] = fp16_to_f32(raw + i * 2);
            }
            return true;
        }
        case GGMLType::BF16: {
            out = Tensor(Tensor::DType::F32, info.dims);
            auto* f32 = static_cast<float*>(out.data());
            const auto* bf = reinterpret_cast<const std::uint16_t*>(raw);
            for (std::size_t i = 0; i < numel; ++i) {
                f32[i] = bf16_bits_to_f32(bf[i]);
            }
            return true;
        }
        case GGMLType::Q4_0: {
            out = Tensor(Tensor::DType::F32, info.dims);
            float* f32 = static_cast<float*>(out.data());
            for (std::size_t b = 0; b * 32 < numel; ++b) {
                dequantize_gguf_q4_0(raw + b * 18, f32 + b * 32);
            }
            return true;
        }
        case GGMLType::Q4_1: {
            out = Tensor(Tensor::DType::F32, info.dims);
            float* f32 = static_cast<float*>(out.data());
            for (std::size_t b = 0; b * 32 < numel; ++b) {
                dequantize_gguf_q4_1(raw + b * 20, f32 + b * 32);
            }
            return true;
        }
        case GGMLType::Q8_0: {
            out = Tensor(Tensor::DType::F32, info.dims);
            float* f32 = static_cast<float*>(out.data());
            for (std::size_t b = 0; b * 32 < numel; ++b) {
                dequantize_gguf_q8_0(raw + b * 34, f32 + b * 32);
            }
            return true;
        }
        case GGMLType::Q8_1: {
            out = Tensor(Tensor::DType::F32, info.dims);
            float* f32 = static_cast<float*>(out.data());
            for (std::size_t b = 0; b * 32 < numel; ++b) {
                dequantize_q8_1(raw + b * 36, f32 + b * 32);
            }
            return true;
        }
        case GGMLType::Q4_K: {
            out = Tensor(Tensor::DType::F32, info.dims);
            float* f32 = static_cast<float*>(out.data());
            for (std::size_t b = 0; b * 256 < numel; ++b) {
                dequantize_gguf_q4_k(raw + b * 144, f32 + b * 256);
            }
            return true;
        }
        case GGMLType::Q5_K: {
            out = Tensor(Tensor::DType::F32, info.dims);
            float* f32 = static_cast<float*>(out.data());
            for (std::size_t b = 0; b * 256 < numel; ++b) {
                dequantize_gguf_q5_k(raw + b * 176, f32 + b * 256);
            }
            return true;
        }
        case GGMLType::Q6_K: {
            out = Tensor(Tensor::DType::F32, info.dims);
            float* f32 = static_cast<float*>(out.data());
            for (std::size_t b = 0; b * 256 < numel; ++b) {
                dequantize_gguf_q6_k(raw + b * 210, f32 + b * 256);
            }
            return true;
        }
        case GGMLType::IQ4_NL: {
            out = Tensor(Tensor::DType::F32, info.dims);
            float* f32 = static_cast<float*>(out.data());
            for (std::size_t b = 0; b * 32 < numel; ++b) {
                dequantize_gguf_iq4_nl(raw + b * 18, f32 + b * 32);
            }
            return true;
        }
        case GGMLType::IQ4_XS: {
            out = Tensor(Tensor::DType::F32, info.dims);
            float* f32 = static_cast<float*>(out.data());
            for (std::size_t b = 0; b * 256 < numel; ++b) {
                dequantize_gguf_iq4_xs(raw + b * 136, f32 + b * 256);
            }
            return true;
        }
        case GGMLType::MXFP4: {
            out = Tensor(Tensor::DType::F32, info.dims);
            float* f32 = static_cast<float*>(out.data());
            for (std::size_t b = 0; b * 32 < numel; ++b) {
                dequantize_gguf_mxfp4(raw + b * 17, f32 + b * 32);
            }
            return true;
        }
        default: {
            std::cerr << "dequantize_tensor: unsupported GGML type "
                      << static_cast<std::uint32_t>(info.type) << " (" << info.name << ")\n";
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

// ----- FP16 bit conversion helpers -----

float fp16_bits_to_f32(std::uint16_t bits) {
    std::uint8_t b[2] = {
        static_cast<std::uint8_t>(bits & 0xFFu),
        static_cast<std::uint8_t>((bits >> 8) & 0xFFu),
    };
    return fp16_to_f32(b);
}

std::uint16_t f32_to_fp16_bits(float v) {
#if defined(__F16C__)
    return static_cast<std::uint16_t>(_cvtss_sh(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#else
    std::uint32_t f;
    std::memcpy(&f, &v, sizeof(f));
    std::uint32_t sign = (f >> 16) & 0x8000u;
    std::int32_t exp = static_cast<std::int32_t>((f >> 23) & 0xFFu) - 127 + 15;
    std::uint32_t mant = f & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        mant |= 0x00800000u;
        std::uint32_t shift = static_cast<std::uint32_t>(14 - exp);
        std::uint32_t half_m = (mant + (1u << (shift - 1))) >> shift;
        return static_cast<std::uint16_t>(sign | half_m);
    }
    if (exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    return static_cast<std::uint16_t>(
        sign | (static_cast<std::uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
#endif
}

// ----- OCP FP8 E4M3FN -----
// 1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits.
// No infinities; 0x7F and 0xFF encode NaN. Max normal value = 448.0f.

std::uint8_t f32_to_fp8_e4m3(float v) {
    if (std::isnan(v)) return 0x7Fu;
    std::uint8_t sign = std::signbit(v) ? 0x80u : 0x00u;
    float av = std::fabs(v);
    if (av == 0.0f) return sign;
    if (av >= 448.0f) return static_cast<std::uint8_t>(sign | 0x7Eu);

    std::uint32_t f;
    std::memcpy(&f, &av, sizeof(f));
    std::int32_t exp = static_cast<std::int32_t>((f >> 23) & 0xFFu) - 127 + 7;
    std::uint32_t mant = f & 0x007FFFFFu;

    if (exp <= 0) {
        // Subnormal: value = mant3 * 2^-9
        std::int32_t shift = 1 - exp;
        if (shift > 4) return sign;
        std::uint32_t m = mant | 0x00800000u;
        std::uint32_t rshift = static_cast<std::uint32_t>(20 + shift);
        std::uint32_t round_bit = 1u << (rshift - 1);
        std::uint32_t qm = (m + round_bit) >> rshift;
        if (qm >= 8u) {
            return static_cast<std::uint8_t>(sign | 0x08u); // smallest normal (1, 0)
        }
        return static_cast<std::uint8_t>(sign | qm);
    }

    // Normal: round mantissa to 3 bits
    std::uint32_t round_bit = 1u << 19;
    std::uint32_t qm = (mant + round_bit) >> 20;
    if (qm >= 8u) {
        qm = 0;
        ++exp;
    }
    if (exp > 15 || (exp == 15 && qm >= 7u)) {
        return static_cast<std::uint8_t>(sign | 0x7Eu); // clamp to 448.0f
    }
    return static_cast<std::uint8_t>(sign | (static_cast<std::uint32_t>(exp) << 3) | qm);
}

float fp8_e4m3_to_f32(std::uint8_t b) {
    float sign = (b & 0x80u) ? -1.0f : 1.0f;
    std::uint32_t exp = (b >> 3) & 0x0Fu;
    std::uint32_t mant = b & 0x07u;
    if (exp == 15u && mant == 7u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    if (exp == 0u) {
        return sign * std::ldexp(static_cast<float>(mant), -9);
    }
    return sign * std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
}

QuantizedFP8 quantize_matrix_fp8_e4m3(const float* w, std::size_t rows, std::size_t cols) {
    QuantizedFP8 q;
    q.rows = rows;
    q.cols = cols;
    q.data.resize(rows * cols);
    q.row_scales.resize(rows);

    auto worker = [&](std::size_t r_begin, std::size_t r_end) {
        for (std::size_t r = r_begin; r < r_end; ++r) {
            const float* row = w + r * cols;
            float max_abs = 0.0f;
            for (std::size_t c = 0; c < cols; ++c) {
                float av = std::fabs(row[c]);
                if (av > max_abs) max_abs = av;
            }
            float scale = std::max(max_abs, 1e-8f) / 448.0f;
            float inv_scale = 1.0f / scale;
            q.row_scales[r] = scale;
            std::uint8_t* dst = q.data.data() + r * cols;
            for (std::size_t c = 0; c < cols; ++c) {
                dst[c] = f32_to_fp8_e4m3(row[c] * inv_scale);
            }
        }
    };

    const std::size_t num_threads = (rows * cols >= 1048576u)
        ? std::min<std::size_t>(std::max<std::size_t>(1, std::thread::hardware_concurrency()),
                                  std::min<std::size_t>(12, rows))
        : 1;
    if (num_threads <= 1) {
        worker(0, rows);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(num_threads);
        const std::size_t chunk = (rows + num_threads - 1) / num_threads;
        for (std::size_t t = 0; t < num_threads; ++t) {
            const std::size_t r0 = t * chunk;
            const std::size_t r1 = std::min(r0 + chunk, rows);
            if (r0 < r1) pool.emplace_back(worker, r0, r1);
        }
        for (auto& th : pool) th.join();
    }
    return q;
}

void dequantize_matrix_fp8_e4m3(const QuantizedFP8& q, float* out) {
    for (std::size_t r = 0; r < q.rows; ++r) {
        float s = q.row_scales[r];
        const std::uint8_t* src = q.data.data() + r * q.cols;
        float* dst = out + r * q.cols;
        for (std::size_t c = 0; c < q.cols; ++c) {
            dst[c] = fp8_e4m3_to_f32(src[c]) * s;
        }
    }
}

// ----- BMG-Q4: Group-32 symmetric INT4 (SOA, 4 uint32_t = 16B per group) -----

QuantizedQ4 quantize_matrix_bmg_q4(const float* w, std::size_t rows, std::size_t cols) {
    if (cols % BMG_QUANT_GROUP != 0) {
        throw std::invalid_argument("quantize_matrix_bmg_q4: cols must be a multiple of 32");
    }
    const std::size_t num_groups = cols / BMG_QUANT_GROUP;
    QuantizedQ4 q;
    q.rows = rows;
    q.cols = cols;
    q.packed.resize(rows * num_groups * 4, 0u);
    q.scales.resize(rows * num_groups, 0u);

    auto worker = [&](std::size_t r_begin, std::size_t r_end) {
        for (std::size_t r = r_begin; r < r_end; ++r) {
            for (std::size_t g = 0; g < num_groups; ++g) {
                const float* src = w + r * cols + g * BMG_QUANT_GROUP;
                float max_abs = 0.0f;
                for (std::size_t i = 0; i < BMG_QUANT_GROUP; ++i) {
                    float av = std::fabs(src[i]);
                    if (av > max_abs) max_abs = av;
                }
                const std::uint16_t s_f16 = f32_to_fp16_bits(std::max(max_abs, 1e-8f) / 7.0f);
                const float scale = fp16_bits_to_f32(s_f16);
                const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                q.scales[r * num_groups + g] = s_f16;

                std::uint32_t* dst = q.packed.data() + (r * num_groups + g) * 4;
                for (std::size_t word = 0; word < 4; ++word) {
                    std::uint32_t p = 0;
                    for (std::size_t k = 0; k < 8; ++k) {
                        float val = src[word * 8 + k] * inv_scale;
                        int qi = static_cast<int>(std::lround(val)) + 8;
                        qi = std::clamp(qi, 0, 15);
                        p |= (static_cast<std::uint32_t>(qi) << (k * 4));
                    }
                    dst[word] = p;
                }
            }
        }
    };

    const std::size_t num_threads = (rows * cols >= 1048576u)
        ? std::min<std::size_t>(std::max<std::size_t>(1, std::thread::hardware_concurrency()),
                                  std::min<std::size_t>(12, rows))
        : 1;
    if (num_threads <= 1) {
        worker(0, rows);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(num_threads);
        const std::size_t chunk = (rows + num_threads - 1) / num_threads;
        for (std::size_t t = 0; t < num_threads; ++t) {
            const std::size_t r0 = t * chunk;
            const std::size_t r1 = std::min(r0 + chunk, rows);
            if (r0 < r1) pool.emplace_back(worker, r0, r1);
        }
        for (auto& th : pool) th.join();
    }
    return q;
}

QuantizedQ4 transcode_gguf_q4_0_to_bmg_q4(const std::uint8_t* raw, std::size_t rows, std::size_t cols) {
    QuantizedQ4 out;
    out.rows = rows;
    out.cols = cols;
    const std::size_t num_groups = rows * (cols / BMG_QUANT_GROUP);
    out.packed.resize(num_groups * 4);
    out.scales.resize(num_groups);

    for (std::size_t g = 0; g < num_groups; ++g) {
        const std::uint8_t* blk = raw + g * 18;
        std::uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, sizeof(d_bits));
        out.scales[g] = d_bits;

        const std::uint8_t* qs = blk + 2;
        std::uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
        for (int k = 0; k < 8; ++k) {
            w0 |= static_cast<std::uint32_t>(qs[k] & 0x0Fu) << (k * 4);
            w1 |= static_cast<std::uint32_t>(qs[k + 8] & 0x0Fu) << (k * 4);
            w2 |= static_cast<std::uint32_t>(qs[k] >> 4) << (k * 4);
            w3 |= static_cast<std::uint32_t>(qs[k + 8] >> 4) << (k * 4);
        }
        out.packed[g * 4 + 0] = w0;
        out.packed[g * 4 + 1] = w1;
        out.packed[g * 4 + 2] = w2;
        out.packed[g * 4 + 3] = w3;
    }
    return out;
}

void dequantize_matrix_bmg_q4(const QuantizedQ4& q, float* out) {
    const std::size_t num_groups = q.cols / BMG_QUANT_GROUP;
    for (std::size_t r = 0; r < q.rows; ++r) {
        for (std::size_t g = 0; g < num_groups; ++g) {
            const float scale = fp16_bits_to_f32(q.scales[r * num_groups + g]);
            const std::uint32_t* src = q.packed.data() + (r * num_groups + g) * 4;
            float* dst = out + r * q.cols + g * BMG_QUANT_GROUP;
            for (std::size_t word = 0; word < 4; ++word) {
                std::uint32_t p = src[word];
                for (std::size_t k = 0; k < 8; ++k) {
                    int qi = static_cast<int>((p >> (k * 4)) & 0x0Fu);
                    dst[word * 8 + k] = static_cast<float>(qi - 8) * scale;
                }
            }
        }
    }
}

// ----- BMG-Q3: Group-32 symmetric INT3 (SOA, 3 uint32_t = 12B per group) -----

QuantizedQ3 quantize_matrix_bmg_q3(const float* w, std::size_t rows, std::size_t cols) {
    if (cols % BMG_QUANT_GROUP != 0) {
        throw std::invalid_argument("quantize_matrix_bmg_q3: cols must be a multiple of 32");
    }
    const std::size_t num_groups = cols / BMG_QUANT_GROUP;
    QuantizedQ3 q;
    q.rows = rows;
    q.cols = cols;
    q.packed.resize(rows * num_groups * 3, 0u);
    q.scales.resize(rows * num_groups, 0u);

    auto worker = [&](std::size_t r_begin, std::size_t r_end) {
        for (std::size_t r = r_begin; r < r_end; ++r) {
            for (std::size_t g = 0; g < num_groups; ++g) {
                const float* src = w + r * cols + g * BMG_QUANT_GROUP;
                float max_abs = 0.0f;
                for (std::size_t i = 0; i < BMG_QUANT_GROUP; ++i) {
                    float av = std::fabs(src[i]);
                    if (av > max_abs) max_abs = av;
                }
                const std::uint16_t s_f16 = f32_to_fp16_bits(std::max(max_abs, 1e-8f) / 3.0f);
                const float scale = fp16_bits_to_f32(s_f16);
                const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                q.scales[r * num_groups + g] = s_f16;

                std::uint32_t vals[32];
                for (std::size_t i = 0; i < 32; ++i) {
                    int qi = static_cast<int>(std::lround(src[i] * inv_scale)) + 4;
                    vals[i] = static_cast<std::uint32_t>(std::clamp(qi, 1, 7));
                }

                std::uint32_t w0 = 0, w1 = 0, w2 = 0;
                for (std::size_t i = 0; i < 10; ++i) {
                    w0 |= (vals[i] << (i * 3));
                    w1 |= (vals[i + 10] << (i * 3));
                    w2 |= (vals[i + 20] << (i * 3));
                }
                // Elem 30: low 2 bits in w0[30..31], high 1 bit in w1[30]
                w0 |= ((vals[30] & 0x3u) << 30);
                w1 |= (((vals[30] >> 2) & 0x1u) << 30);
                // Elem 31: low 1 bit in w1[31], high 2 bits in w2[30..31]
                w1 |= ((vals[31] & 0x1u) << 31);
                w2 |= (((vals[31] >> 1) & 0x3u) << 30);

                std::uint32_t* dst = q.packed.data() + (r * num_groups + g) * 3;
                dst[0] = w0;
                dst[1] = w1;
                dst[2] = w2;
            }
        }
    };

    const std::size_t num_threads = (rows * cols >= 1048576u)
        ? std::min<std::size_t>(std::max<std::size_t>(1, std::thread::hardware_concurrency()),
                                  std::min<std::size_t>(12, rows))
        : 1;
    if (num_threads <= 1) {
        worker(0, rows);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(num_threads);
        const std::size_t chunk = (rows + num_threads - 1) / num_threads;
        for (std::size_t t = 0; t < num_threads; ++t) {
            const std::size_t r0 = t * chunk;
            const std::size_t r1 = std::min(r0 + chunk, rows);
            if (r0 < r1) pool.emplace_back(worker, r0, r1);
        }
        for (auto& th : pool) th.join();
    }
    return q;
}

void dequantize_matrix_bmg_q3(const QuantizedQ3& q, float* out) {
    const std::size_t num_groups = q.cols / BMG_QUANT_GROUP;
    for (std::size_t r = 0; r < q.rows; ++r) {
        for (std::size_t g = 0; g < num_groups; ++g) {
            const float scale = fp16_bits_to_f32(q.scales[r * num_groups + g]);
            const std::uint32_t* src = q.packed.data() + (r * num_groups + g) * 3;
            const std::uint32_t w0 = src[0];
            const std::uint32_t w1 = src[1];
            const std::uint32_t w2 = src[2];
            float* dst = out + r * q.cols + g * BMG_QUANT_GROUP;
            for (std::size_t i = 0; i < 10; ++i) {
                dst[i] = static_cast<float>(static_cast<int>((w0 >> (i * 3)) & 0x7u) - 4) * scale;
                dst[i + 10] = static_cast<float>(static_cast<int>((w1 >> (i * 3)) & 0x7u) - 4) * scale;
                dst[i + 20] = static_cast<float>(static_cast<int>((w2 >> (i * 3)) & 0x7u) - 4) * scale;
            }
            std::uint32_t v30 = ((w0 >> 30) & 0x3u) | (((w1 >> 30) & 0x1u) << 2);
            std::uint32_t v31 = ((w1 >> 31) & 0x1u) | (((w2 >> 30) & 0x3u) << 1);
            dst[30] = static_cast<float>(static_cast<int>(v30) - 4) * scale;
            dst[31] = static_cast<float>(static_cast<int>(v31) - 4) * scale;
        }
    }
}

// ----- BMG-Q2: Group-32 symmetric INT2 (SOA, 2 uint32_t = 8B per group) -----

QuantizedQ2 quantize_matrix_bmg_q2(const float* w, std::size_t rows, std::size_t cols) {
    if (cols % BMG_QUANT_GROUP != 0) {
        throw std::invalid_argument("quantize_matrix_bmg_q2: cols must be a multiple of 32");
    }
    const std::size_t num_groups = cols / BMG_QUANT_GROUP;
    QuantizedQ2 q;
    q.rows = rows;
    q.cols = cols;
    q.packed.resize(rows * num_groups * 2, 0u);
    q.scales.resize(rows * num_groups, 0u);

    auto worker = [&](std::size_t r_begin, std::size_t r_end) {
        for (std::size_t r = r_begin; r < r_end; ++r) {
            for (std::size_t g = 0; g < num_groups; ++g) {
                const float* src = w + r * cols + g * BMG_QUANT_GROUP;
                float max_abs = 0.0f;
                for (std::size_t i = 0; i < BMG_QUANT_GROUP; ++i) {
                    float av = std::fabs(src[i]);
                    if (av > max_abs) max_abs = av;
                }
                const std::uint16_t s_f16 = (max_abs <= 1e-12f)
                    ? 0u : f32_to_fp16_bits(std::max(max_abs, 1e-8f) / 1.5f);
                const float scale = fp16_bits_to_f32(s_f16);
                const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                q.scales[r * num_groups + g] = s_f16;

                std::uint32_t w0 = 0u, w1 = 0u;
                for (std::size_t i = 0; i < 16; ++i) {
                    int qi0 = static_cast<int>(std::lround(src[i] * inv_scale + 1.5f));
                    int qi1 = static_cast<int>(std::lround(src[i + 16] * inv_scale + 1.5f));
                    qi0 = std::clamp(qi0, 0, 3);
                    qi1 = std::clamp(qi1, 0, 3);
                    w0 |= (static_cast<std::uint32_t>(qi0) << (i * 2));
                    w1 |= (static_cast<std::uint32_t>(qi1) << (i * 2));
                }
                std::uint32_t* dst = q.packed.data() + (r * num_groups + g) * 2;
                dst[0] = w0;
                dst[1] = w1;
            }
        }
    };

    const std::size_t num_threads = (rows * cols >= 1048576u)
        ? std::min<std::size_t>(std::max<std::size_t>(1, std::thread::hardware_concurrency()),
                                 std::min<std::size_t>(12, rows))
        : 1;
    if (num_threads <= 1) {
        worker(0, rows);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(num_threads);
        const std::size_t chunk = (rows + num_threads - 1) / num_threads;
        for (std::size_t t = 0; t < num_threads; ++t) {
            const std::size_t r0 = t * chunk;
            const std::size_t r1 = std::min(r0 + chunk, rows);
            if (r0 < r1) pool.emplace_back(worker, r0, r1);
        }
        for (auto& th : pool) th.join();
    }
    return q;
}

void dequantize_matrix_bmg_q2(const QuantizedQ2& q, float* out) {
    const std::size_t num_groups = q.cols / BMG_QUANT_GROUP;
    for (std::size_t r = 0; r < q.rows; ++r) {
        for (std::size_t g = 0; g < num_groups; ++g) {
            const float scale = fp16_bits_to_f32(q.scales[r * num_groups + g]);
            const std::uint32_t* src = q.packed.data() + (r * num_groups + g) * 2;
            const std::uint32_t w0 = src[0];
            const std::uint32_t w1 = src[1];
            float* dst = out + r * q.cols + g * BMG_QUANT_GROUP;
            for (std::size_t i = 0; i < 16; ++i) {
                dst[i] = (static_cast<float>((w0 >> (i * 2)) & 0x3u) - 1.5f) * scale;
                dst[16 + i] = (static_cast<float>((w1 >> (i * 2)) & 0x3u) - 1.5f) * scale;
            }
        }
    }
}

// ----- Fused GGUF -> BMG-Q4 transcoder (single pass, no F32 tensor) -----

namespace {

inline void quantize_group32_to_bmg_q4(const float* v, std::uint32_t* out4, std::uint16_t* scale_out) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(v[i]);
        if (a > amax) amax = a;
    }
    const std::uint16_t s_f16 = f32_to_fp16_bits(std::max(amax, 1e-8f) / 7.0f);
    const float sc = fp16_bits_to_f32(s_f16);
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    *scale_out = s_f16;
    for (int word = 0; word < 4; ++word) {
        std::uint32_t p = 0;
        for (int k = 0; k < 8; ++k) {
            const float val = v[word * 8 + k] * inv;
            int qi = static_cast<int>(std::lround(val)) + 8;
            if (qi < 0) qi = 0;
            else if (qi > 15) qi = 15;
            p |= static_cast<std::uint32_t>(qi) << (k * 4);
        }
        out4[word] = p;
    }
}

// Dequantize one 256-element K-quant superblock into f32 tmp[256].
void dequant_superblock(GGMLType type, const std::uint8_t* block, float* tmp) {
    switch (type) {
        case GGMLType::Q4_K: dequantize_gguf_q4_k(block, tmp); break;
        case GGMLType::Q5_K: dequantize_gguf_q5_k(block, tmp); break;
        case GGMLType::Q6_K: dequantize_gguf_q6_k(block, tmp); break;
        case GGMLType::IQ4_XS: dequantize_gguf_iq4_xs(block, tmp); break;
        default: break;
    }
}

} // namespace

void transcode_gguf_to_bmg_q4(GGMLType type, const std::uint8_t* raw, std::size_t rows, std::size_t cols,
                              std::uint32_t* packed_out, std::uint16_t* scales_out) {
    const std::size_t groups_per_row = cols / BMG_QUANT_GROUP;
    switch (type) {
        case GGMLType::Q4_0: {
            const std::size_t nb = cols / 32;
            for (std::size_t r = 0; r < rows; ++r) {
                const std::uint8_t* src = raw + r * nb * 18;
                std::uint32_t* dst_p = packed_out + r * groups_per_row * 4;
                std::uint16_t* dst_s = scales_out + r * groups_per_row;
                for (std::size_t b = 0; b < nb; ++b) {
                    float tmp[32];
                    dequantize_gguf_q4_0(src + b * 18, tmp);
                    quantize_group32_to_bmg_q4(tmp, dst_p + b * 4, dst_s + b);
                }
            }
            break;
        }
        case GGMLType::Q8_0: {
            const std::size_t nb = cols / 32;
            for (std::size_t r = 0; r < rows; ++r) {
                const std::uint8_t* src = raw + r * nb * 34;
                std::uint32_t* dst_p = packed_out + r * groups_per_row * 4;
                std::uint16_t* dst_s = scales_out + r * groups_per_row;
                for (std::size_t b = 0; b < nb; ++b) {
                    float tmp[32];
                    dequantize_gguf_q8_0(src + b * 34, tmp);
                    quantize_group32_to_bmg_q4(tmp, dst_p + b * 4, dst_s + b);
                }
            }
            break;
        }
        case GGMLType::IQ4_NL: {
            const std::size_t nb = cols / 32;
            for (std::size_t r = 0; r < rows; ++r) {
                const std::uint8_t* src = raw + r * nb * 18;
                std::uint32_t* dst_p = packed_out + r * groups_per_row * 4;
                std::uint16_t* dst_s = scales_out + r * groups_per_row;
                for (std::size_t b = 0; b < nb; ++b) {
                    float tmp[32];
                    dequantize_gguf_iq4_nl(src + b * 18, tmp);
                    quantize_group32_to_bmg_q4(tmp, dst_p + b * 4, dst_s + b);
                }
            }
            break;
        }
        case GGMLType::MXFP4: {
            const std::size_t nb = cols / 32;
            for (std::size_t r = 0; r < rows; ++r) {
                const std::uint8_t* src = raw + r * nb * 17;
                std::uint32_t* dst_p = packed_out + r * groups_per_row * 4;
                std::uint16_t* dst_s = scales_out + r * groups_per_row;
                for (std::size_t b = 0; b < nb; ++b) {
                    float tmp[32];
                    dequantize_gguf_mxfp4(src + b * 17, tmp);
                    quantize_group32_to_bmg_q4(tmp, dst_p + b * 4, dst_s + b);
                }
            }
            break;
        }
        case GGMLType::Q4_K:
        case GGMLType::Q5_K:
        case GGMLType::Q6_K:
        case GGMLType::IQ4_XS: {
            const std::size_t block_bytes =
                (type == GGMLType::Q4_K) ? 144 :
                (type == GGMLType::Q5_K) ? 176 :
                (type == GGMLType::Q6_K) ? 210 : 136;
            const std::size_t nb = cols / 256;
            for (std::size_t r = 0; r < rows; ++r) {
                const std::uint8_t* src = raw + r * nb * block_bytes;
                std::uint32_t* dst_p = packed_out + r * groups_per_row * 4;
                std::uint16_t* dst_s = scales_out + r * groups_per_row;
                for (std::size_t b = 0; b < nb; ++b) {
                    float tmp[256];
                    dequant_superblock(type, src + b * block_bytes, tmp);
                    for (int g = 0; g < 8; ++g) {
                        quantize_group32_to_bmg_q4(tmp + g * 32, dst_p + (b * 8 + static_cast<std::size_t>(g)) * 4,
                                                   dst_s + (b * 8 + static_cast<std::size_t>(g)));
                    }
                }
            }
            break;
        }
        case GGMLType::F32: {
            for (std::size_t r = 0; r < rows; ++r) {
                const float* src = reinterpret_cast<const float*>(raw) + r * cols;
                for (std::size_t g = 0; g < groups_per_row; ++g) {
                    quantize_group32_to_bmg_q4(src + g * 32,
                                               packed_out + (r * groups_per_row + g) * 4,
                                               scales_out + (r * groups_per_row + g));
                }
            }
            break;
        }
        case GGMLType::F16:
        case GGMLType::BF16: {
            for (std::size_t r = 0; r < rows; ++r) {
                const auto* src = reinterpret_cast<const std::uint16_t*>(raw) + r * cols;
                for (std::size_t g = 0; g < groups_per_row; ++g) {
                    float tmp[32];
                    for (int i = 0; i < 32; ++i) {
                        const std::uint16_t bits = src[g * 32 + static_cast<std::size_t>(i)];
                        tmp[i] = (type == GGMLType::F16) ? fp16_bits_to_f32(bits) : bf16_bits_to_f32(bits);
                    }
                    quantize_group32_to_bmg_q4(tmp,
                                               packed_out + (r * groups_per_row + g) * 4,
                                               scales_out + (r * groups_per_row + g));
                }
            }
            break;
        }
        default:
            break;
    }
}

namespace {

inline void quantize_group32_to_bmg_q3_mse(const float* v, std::uint32_t* out3, std::uint16_t* scale_out) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(v[i]);
        if (a > amax) amax = a;
    }
    if (amax <= 1e-12f) {
        *scale_out = 0u;
        std::uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
        for (int i = 0; i < 10; ++i) {
            w0 |= (4u << (i * 3));
            w1 |= (4u << (i * 3));
            w2 |= (4u << (i * 3));
        }
        w0 |= (0u << 30);          // 4 & 3 == 0
        w1 |= (1u << 30) | (0u << 31); // (4>>2)&1==1, 4&1==0
        w2 |= (2u << 30);          // (4>>1)&3==2
        out3[0] = w0;
        out3[1] = w1;
        out3[2] = w2;
        return;
    }
    constexpr float kAlphas[4] = {1.0f, 0.90f, 0.82f, 0.74f};
    std::uint16_t best_sf16 = 0u;
    float best_mse = 1e30f;
    std::uint32_t best_vals[32];
    for (int ai = 0; ai < 4; ++ai) {
        const std::uint16_t sf16 = f32_to_fp16_bits(std::max(amax * kAlphas[ai], 1e-8f) / 3.0f);
        const float sc = fp16_bits_to_f32(sf16);
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        float mse = 0.0f;
        std::uint32_t vals[32];
        for (int i = 0; i < 32; ++i) {
            const int qi = std::clamp(static_cast<int>(std::lround(v[i] * inv)) + 4, 1, 7);
            vals[i] = static_cast<std::uint32_t>(qi);
            const float diff = v[i] - static_cast<float>(qi - 4) * sc;
            mse += diff * diff;
        }
        if (mse < best_mse) {
            best_mse = mse;
            best_sf16 = sf16;
            for (int i = 0; i < 32; ++i) best_vals[i] = vals[i];
        }
    }
    *scale_out = best_sf16;
    std::uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
    for (int i = 0; i < 10; ++i) {
        w0 |= (best_vals[i] << (i * 3));
        w1 |= (best_vals[i + 10] << (i * 3));
        w2 |= (best_vals[i + 20] << (i * 3));
    }
    w0 |= ((best_vals[30] & 0x3u) << 30);
    w1 |= (((best_vals[30] >> 2) & 0x1u) << 30);
    w1 |= ((best_vals[31] & 0x1u) << 31);
    w2 |= (((best_vals[31] >> 1) & 0x3u) << 30);
    out3[0] = w0;
    out3[1] = w1;
    out3[2] = w2;
}

inline void quantize_group32_to_bmg_q2_mse(const float* v, std::uint32_t* out2, std::uint16_t* scale_out) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(v[i]);
        if (a > amax) amax = a;
    }
    if (amax <= 1e-12f) {
        *scale_out = 0u;
        std::uint32_t w = 0u;
        for (int i = 0; i < 16; ++i) w |= (1u << (i * 2));
        out2[0] = w;
        out2[1] = w;
        return;
    }
    constexpr float kAlphas[5] = {1.0f, 0.94f, 0.87f, 0.80f, 0.72f};
    std::uint16_t best_sf16 = 0u;
    float best_mse = 1e30f;
    std::uint32_t best_vals[32];
    for (int ai = 0; ai < 5; ++ai) {
        const std::uint16_t sf16 = f32_to_fp16_bits(std::max(amax * kAlphas[ai], 1e-8f) / 1.5f);
        const float sc = fp16_bits_to_f32(sf16);
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        float mse = 0.0f;
        std::uint32_t vals[32];
        for (int i = 0; i < 32; ++i) {
            const int qi = std::clamp(static_cast<int>(std::lround(v[i] * inv + 1.5f)), 0, 3);
            vals[i] = static_cast<std::uint32_t>(qi);
            const float diff = v[i] - (static_cast<float>(qi) - 1.5f) * sc;
            mse += diff * diff;
        }
        if (mse < best_mse) {
            best_mse = mse;
            best_sf16 = sf16;
            for (int i = 0; i < 32; ++i) best_vals[i] = vals[i];
        }
    }
    *scale_out = best_sf16;
    std::uint32_t w0 = 0u, w1 = 0u;
    for (int i = 0; i < 16; ++i) {
        w0 |= (best_vals[i] << (i * 2));
        w1 |= (best_vals[16 + i] << (i * 2));
    }
    out2[0] = w0;
    out2[1] = w1;
}

} // namespace

void transcode_gguf_to_bmg_q3(GGMLType type, const std::uint8_t* raw, std::size_t rows, std::size_t cols,
                              std::uint32_t* packed_out, std::uint16_t* scales_out) {
    const std::size_t groups_per_row = cols / BMG_QUANT_GROUP;
    switch (type) {
        case GGMLType::Q4_0: {
            const std::size_t nb = cols / 32;
            for (std::size_t r = 0; r < rows; ++r) {
                const std::uint8_t* src = raw + r * nb * 18;
                std::uint32_t* dst_p = packed_out + r * groups_per_row * 3;
                std::uint16_t* dst_s = scales_out + r * groups_per_row;
                for (std::size_t b = 0; b < nb; ++b) {
                    float tmp[32];
                    dequantize_gguf_q4_0(src + b * 18, tmp);
                    quantize_group32_to_bmg_q3_mse(tmp, dst_p + b * 3, dst_s + b);
                }
            }
            break;
        }
        case GGMLType::Q8_0: {
            const std::size_t nb = cols / 32;
            for (std::size_t r = 0; r < rows; ++r) {
                const std::uint8_t* src = raw + r * nb * 34;
                std::uint32_t* dst_p = packed_out + r * groups_per_row * 3;
                std::uint16_t* dst_s = scales_out + r * groups_per_row;
                for (std::size_t b = 0; b < nb; ++b) {
                    float tmp[32];
                    dequantize_gguf_q8_0(src + b * 34, tmp);
                    quantize_group32_to_bmg_q3_mse(tmp, dst_p + b * 3, dst_s + b);
                }
            }
            break;
        }
        case GGMLType::IQ4_NL: {
            const std::size_t nb = cols / 32;
            for (std::size_t r = 0; r < rows; ++r) {
                const std::uint8_t* src = raw + r * nb * 18;
                std::uint32_t* dst_p = packed_out + r * groups_per_row * 3;
                std::uint16_t* dst_s = scales_out + r * groups_per_row;
                for (std::size_t b = 0; b < nb; ++b) {
                    float tmp[32];
                    dequantize_gguf_iq4_nl(src + b * 18, tmp);
                    quantize_group32_to_bmg_q3_mse(tmp, dst_p + b * 3, dst_s + b);
                }
            }
            break;
        }
        case GGMLType::Q4_K:
        case GGMLType::Q5_K:
        case GGMLType::Q6_K:
        case GGMLType::IQ4_XS: {
            const std::size_t block_bytes =
                (type == GGMLType::Q4_K) ? 144 :
                (type == GGMLType::Q5_K) ? 176 :
                (type == GGMLType::Q6_K) ? 210 : 136;
            const std::size_t nb = cols / 256;
            for (std::size_t r = 0; r < rows; ++r) {
                const std::uint8_t* src = raw + r * nb * block_bytes;
                std::uint32_t* dst_p = packed_out + r * groups_per_row * 3;
                std::uint16_t* dst_s = scales_out + r * groups_per_row;
                for (std::size_t b = 0; b < nb; ++b) {
                    float tmp[256];
                    dequant_superblock(type, src + b * block_bytes, tmp);
                    for (int g = 0; g < 8; ++g) {
                        quantize_group32_to_bmg_q3_mse(tmp + g * 32, dst_p + (b * 8 + static_cast<std::size_t>(g)) * 3,
                                                       dst_s + (b * 8 + static_cast<std::size_t>(g)));
                    }
                }
            }
            break;
        }
        case GGMLType::F32: {
            for (std::size_t r = 0; r < rows; ++r) {
                const float* src = reinterpret_cast<const float*>(raw) + r * cols;
                for (std::size_t g = 0; g < groups_per_row; ++g) {
                    quantize_group32_to_bmg_q3_mse(src + g * 32,
                                                   packed_out + (r * groups_per_row + g) * 3,
                                                   scales_out + (r * groups_per_row + g));
                }
            }
            break;
        }
        case GGMLType::F16:
        case GGMLType::BF16: {
            for (std::size_t r = 0; r < rows; ++r) {
                const auto* src = reinterpret_cast<const std::uint16_t*>(raw) + r * cols;
                for (std::size_t g = 0; g < groups_per_row; ++g) {
                    float tmp[32];
                    for (int i = 0; i < 32; ++i) {
                        const std::uint16_t bits = src[g * 32 + static_cast<std::size_t>(i)];
                        tmp[i] = (type == GGMLType::F16) ? fp16_bits_to_f32(bits) : bf16_bits_to_f32(bits);
                    }
                    quantize_group32_to_bmg_q3_mse(tmp,
                                                   packed_out + (r * groups_per_row + g) * 3,
                                                   scales_out + (r * groups_per_row + g));
                }
            }
            break;
        }
        default:
            break;
    }
}

void transcode_gguf_to_bmg_q2(GGMLType type, const std::uint8_t* raw, std::size_t rows, std::size_t cols,
                              std::uint32_t* packed_out, std::uint16_t* scales_out) {
    const std::size_t groups_per_row = cols / BMG_QUANT_GROUP;
    switch (type) {
        case GGMLType::Q4_0: {
            const std::size_t nb = cols / 32;
            for (std::size_t r = 0; r < rows; ++r) {
                const std::uint8_t* src = raw + r * nb * 18;
                std::uint32_t* dst_p = packed_out + r * groups_per_row * 2;
                std::uint16_t* dst_s = scales_out + r * groups_per_row;
                for (std::size_t b = 0; b < nb; ++b) {
                    float tmp[32];
                    dequantize_gguf_q4_0(src + b * 18, tmp);
                    quantize_group32_to_bmg_q2_mse(tmp, dst_p + b * 2, dst_s + b);
                }
            }
            break;
        }
        case GGMLType::Q8_0: {
            const std::size_t nb = cols / 32;
            for (std::size_t r = 0; r < rows; ++r) {
                const std::uint8_t* src = raw + r * nb * 34;
                std::uint32_t* dst_p = packed_out + r * groups_per_row * 2;
                std::uint16_t* dst_s = scales_out + r * groups_per_row;
                for (std::size_t b = 0; b < nb; ++b) {
                    float tmp[32];
                    dequantize_gguf_q8_0(src + b * 34, tmp);
                    quantize_group32_to_bmg_q2_mse(tmp, dst_p + b * 2, dst_s + b);
                }
            }
            break;
        }
        case GGMLType::IQ4_NL: {
            const std::size_t nb = cols / 32;
            for (std::size_t r = 0; r < rows; ++r) {
                const std::uint8_t* src = raw + r * nb * 18;
                std::uint32_t* dst_p = packed_out + r * groups_per_row * 2;
                std::uint16_t* dst_s = scales_out + r * groups_per_row;
                for (std::size_t b = 0; b < nb; ++b) {
                    float tmp[32];
                    dequantize_gguf_iq4_nl(src + b * 18, tmp);
                    quantize_group32_to_bmg_q2_mse(tmp, dst_p + b * 2, dst_s + b);
                }
            }
            break;
        }
        case GGMLType::Q4_K:
        case GGMLType::Q5_K:
        case GGMLType::Q6_K:
        case GGMLType::IQ4_XS: {
            const std::size_t block_bytes =
                (type == GGMLType::Q4_K) ? 144 :
                (type == GGMLType::Q5_K) ? 176 :
                (type == GGMLType::Q6_K) ? 210 : 136;
            const std::size_t nb = cols / 256;
            for (std::size_t r = 0; r < rows; ++r) {
                const std::uint8_t* src = raw + r * nb * block_bytes;
                std::uint32_t* dst_p = packed_out + r * groups_per_row * 2;
                std::uint16_t* dst_s = scales_out + r * groups_per_row;
                for (std::size_t b = 0; b < nb; ++b) {
                    float tmp[256];
                    dequant_superblock(type, src + b * block_bytes, tmp);
                    for (int g = 0; g < 8; ++g) {
                        quantize_group32_to_bmg_q2_mse(tmp + g * 32, dst_p + (b * 8 + static_cast<std::size_t>(g)) * 2,
                                                       dst_s + (b * 8 + static_cast<std::size_t>(g)));
                    }
                }
            }
            break;
        }
        case GGMLType::F32: {
            for (std::size_t r = 0; r < rows; ++r) {
                const float* src = reinterpret_cast<const float*>(raw) + r * cols;
                for (std::size_t g = 0; g < groups_per_row; ++g) {
                    quantize_group32_to_bmg_q2_mse(src + g * 32,
                                                   packed_out + (r * groups_per_row + g) * 2,
                                                   scales_out + (r * groups_per_row + g));
                }
            }
            break;
        }
        case GGMLType::F16:
        case GGMLType::BF16: {
            for (std::size_t r = 0; r < rows; ++r) {
                const auto* src = reinterpret_cast<const std::uint16_t*>(raw) + r * cols;
                for (std::size_t g = 0; g < groups_per_row; ++g) {
                    float tmp[32];
                    for (int i = 0; i < 32; ++i) {
                        const std::uint16_t bits = src[g * 32 + static_cast<std::size_t>(i)];
                        tmp[i] = (type == GGMLType::F16) ? fp16_bits_to_f32(bits) : bf16_bits_to_f32(bits);
                    }
                    quantize_group32_to_bmg_q2_mse(tmp,
                                                   packed_out + (r * groups_per_row + g) * 2,
                                                   scales_out + (r * groups_per_row + g));
                }
            }
            break;
        }
        default:
            break;
    }
}

// ----- Fused GEMV directly from GGUF-quantized weights (no F32 materialization) -----

namespace {

#if defined(__AVX2__)
inline __m256 load_f32x8(const float* p) { return _mm256_loadu_ps(p); }
inline float hsum_f32x8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

// 16× int8 × int8 -> int32 sum (signed × signed, no overflow)
#endif

// Quantized activation for K-quant blocks (Q8_K: 256-element superblocks of int8 + fp32 scale)
using Q8KAct = Q8KVec;

// Quantized activation for 32-element blocks (Q8: int8 + fp32 scale + int32 sum)
struct Q8Act {
    std::vector<std::int8_t> q;
    std::vector<float> d;
    std::vector<std::int32_t> sum;
};

Q8KAct quantize_q8k(const float* x, std::size_t cols) {
    const std::size_t nb = cols / 256;
    Q8KAct out;
    out.q.resize(nb * 256);
    out.d.resize(nb);
    out.bsum.resize(nb * 8);
    for (std::size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 256;
        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) amax = std::max(amax, std::fabs(xb[i]));
        const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
        out.d[b] = sc;
        std::int8_t* qb = out.q.data() + b * 256;
        for (int s = 0; s < 8; ++s) {
            std::int32_t sum = 0;
            for (int i = 0; i < 32; ++i) {
                int v = static_cast<int>(std::lround(xb[s * 32 + i] * inv));
                v = std::clamp(v, -127, 127);
                qb[s * 32 + i] = static_cast<std::int8_t>(v);
                sum += v;
            }
            out.bsum[b * 8 + s] = sum;
        }
    }
    return out;
}

Q8Act quantize_q8(const float* x, std::size_t cols) {
    const std::size_t nb = cols / 32;
    Q8Act out;
    out.q.resize(nb * 32);
    out.d.resize(nb);
    out.sum.resize(nb);
    for (std::size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xb[i]));
        const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
        out.d[b] = sc;
        std::int8_t* qb = out.q.data() + b * 32;
        std::int32_t sum = 0;
        for (int i = 0; i < 32; ++i) {
            int v = static_cast<int>(std::lround(xb[i] * inv));
            v = std::clamp(v, -127, 127);
            qb[i] = static_cast<std::int8_t>(v);
            sum += v;
        }
        out.sum[b] = sum;
    }
    return out;
}

// ----- Fast int8 dot products (Q8_K activation) -----
// AVX2 style: unsigned nibble bytes × signed Q8 bytes via maddubs, accumulate in float
// vectors across the whole row, single horizontal sum at the end.

#if defined(__AVX2__)
inline void madd_u8_s8_to_f32(__m256& acc, __m256i u8, const std::int8_t* s8, float scale) {
    const __m256i sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s8));
    const __m256i p16 = _mm256_maddubs_epi16(u8, sv);
    const __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(scale), acc);
}
inline void madd_s8_s8_to_f32(__m256& acc, const std::int8_t* a16, const std::int8_t* b16, float scale) {
    const __m256i av = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a16)));
    const __m256i bv = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b16)));
    const __m256i p32 = _mm256_madd_epi16(av, bv);
    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(scale), acc);
}
#endif

float dot_q4k_q8k(const std::uint8_t* row, const Q8KAct& qx, std::size_t cols) {
    const std::size_t nb = cols / 256;
    float acc = 0.0f;
#if defined(__AVX2__)
    const __m256i mask15 = _mm256_set1_epi8(0x0F);
    for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = row + b * 144;
        const float d = fp16_to_f32(blk);
        const float dmin = fp16_to_f32(blk + 2);
        const std::uint8_t* scales = blk + 4;
        const std::uint8_t* q = blk + 16;
        const std::int8_t* xq = qx.q.data() + b * 256;
        const float dx = qx.d[b];
        const std::int32_t* bs = qx.bsum.data() + b * 8;
        __m256 vacc = _mm256_setzero_ps();
        float neg = 0.0f;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            std::uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, scales, sc1, m1);
            get_scale_min_k4(is + 1, scales, sc2, m2);
            const std::uint8_t* ql = q + (j / 64) * 32;
            const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql));
            const __m256i lo = _mm256_and_si256(qv, mask15);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask15);
            madd_u8_s8_to_f32(vacc, lo, xq + j, d * dx * static_cast<float>(sc1));
            madd_u8_s8_to_f32(vacc, hi, xq + j + 32, d * dx * static_cast<float>(sc2));
            neg += (static_cast<float>(m1) * static_cast<float>(bs[is + 0]) +
                    static_cast<float>(m2) * static_cast<float>(bs[is + 1]));
            is += 2;
        }
        acc += hsum_f32x8(vacc) - dx * dmin * neg;
    }
#else
    for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = row + b * 144;
        const float d = fp16_to_f32(blk);
        const float dmin = fp16_to_f32(blk + 2);
        const std::uint8_t* scales = blk + 4;
        const std::uint8_t* q = blk + 16;
        const std::int8_t* xq = qx.q.data() + b * 256;
        const float dx = qx.d[b];
        const std::int32_t* bs = qx.bsum.data() + b * 8;
        int is = 0;
        float pos = 0.0f, neg = 0.0f;
        for (int j = 0; j < 256; j += 64) {
            std::uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, scales, sc1, m1);
            get_scale_min_k4(is + 1, scales, sc2, m2);
            const std::uint8_t* ql = q + (j / 64) * 32;
            const std::int8_t* xj = xq + j;
            std::int32_t d0 = 0, d1 = 0;
            for (int l = 0; l < 32; ++l) {
                d0 += static_cast<std::int32_t>(ql[l] & 0x0F) * xj[l];
                d1 += static_cast<std::int32_t>(ql[l] >> 4) * xj[l + 32];
            }
            pos += static_cast<float>(sc1) * static_cast<float>(d0) +
                   static_cast<float>(sc2) * static_cast<float>(d1);
            neg += static_cast<float>(m1) * static_cast<float>(bs[is + 0]) +
                   static_cast<float>(m2) * static_cast<float>(bs[is + 1]);
            is += 2;
        }
        acc += dx * (d * pos - dmin * neg);
    }
#endif
    return acc;
}

float dot_q5k_q8k(const std::uint8_t* row, const Q8KAct& qx, std::size_t cols) {
    const std::size_t nb = cols / 256;
    float acc = 0.0f;
#if defined(__AVX2__)
    const __m256i mask15 = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i sixteen = _mm256_set1_epi8(16);
    for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = row + b * 176;
        const float d = fp16_to_f32(blk);
        const float dmin = fp16_to_f32(blk + 2);
        const std::uint8_t* scales = blk + 4;
        const std::uint8_t* qh0 = blk + 16;
        const std::uint8_t* ql_base = blk + 48;
        const std::int8_t* xq = qx.q.data() + b * 256;
        const float dx = qx.d[b];
        const std::int32_t* bs = qx.bsum.data() + b * 8;
        __m256 vacc = _mm256_setzero_ps();
        float neg = 0.0f;
        int is = 0;
        std::uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            std::uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, scales, sc1, m1);
            get_scale_min_k4(is + 1, scales, sc2, m2);
            const std::uint8_t* ql = ql_base + (j / 64) * 32;
            const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql));
            const __m256i hv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh0));
            __m256i lo = _mm256_and_si256(qv, mask15);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask15);
            const __m256i b1 = _mm256_andnot_si256(
                _mm256_cmpeq_epi8(_mm256_and_si256(hv, _mm256_set1_epi8(static_cast<char>(u1))), zero), sixteen);
            const __m256i b2 = _mm256_andnot_si256(
                _mm256_cmpeq_epi8(_mm256_and_si256(hv, _mm256_set1_epi8(static_cast<char>(u2))), zero), sixteen);
            lo = _mm256_or_si256(lo, b1);
            hi = _mm256_or_si256(hi, b2);
            madd_u8_s8_to_f32(vacc, lo, xq + j, d * dx * static_cast<float>(sc1));
            madd_u8_s8_to_f32(vacc, hi, xq + j + 32, d * dx * static_cast<float>(sc2));
            neg += (static_cast<float>(m1) * static_cast<float>(bs[is + 0]) +
                    static_cast<float>(m2) * static_cast<float>(bs[is + 1]));
            is += 2;
            u1 = static_cast<std::uint8_t>(u1 << 2);
            u2 = static_cast<std::uint8_t>(u2 << 2);
        }
        acc += hsum_f32x8(vacc) - dx * dmin * neg;
    }
#else
    for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = row + b * 176;
        const float d = fp16_to_f32(blk);
        const float dmin = fp16_to_f32(blk + 2);
        const std::uint8_t* scales = blk + 4;
        const std::uint8_t* qh = blk + 16;
        const std::uint8_t* ql_base = blk + 48;
        const std::int8_t* xq = qx.q.data() + b * 256;
        const float dx = qx.d[b];
        const std::int32_t* bs = qx.bsum.data() + b * 8;
        int is = 0;
        std::uint8_t u1 = 1, u2 = 2;
        float pos = 0.0f, neg = 0.0f;
        for (int j = 0; j < 256; j += 64) {
            std::uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, scales, sc1, m1);
            get_scale_min_k4(is + 1, scales, sc2, m2);
            const std::uint8_t* ql = ql_base + (j / 64) * 32;
            const std::int8_t* xj = xq + j;
            std::int32_t d0 = 0, d1 = 0;
            for (int l = 0; l < 32; ++l) {
                const int b_lo = (qh[l] & u1) ? 16 : 0;
                const int b_hi = (qh[l] & u2) ? 16 : 0;
                d0 += static_cast<std::int32_t>((ql[l] & 0x0F) + b_lo) * xj[l];
                d1 += static_cast<std::int32_t>((ql[l] >> 4) + b_hi) * xj[l + 32];
            }
            pos += static_cast<float>(sc1) * static_cast<float>(d0) +
                   static_cast<float>(sc2) * static_cast<float>(d1);
            neg += static_cast<float>(m1) * static_cast<float>(bs[is + 0]) +
                   static_cast<float>(m2) * static_cast<float>(bs[is + 1]);
            is += 2;
            u1 = static_cast<std::uint8_t>(u1 << 2);
            u2 = static_cast<std::uint8_t>(u2 << 2);
        }
        acc += dx * (d * pos - dmin * neg);
    }
#endif
    return acc;
}

float dot_q6k_q8k(const std::uint8_t* row, const Q8KAct& qx, std::size_t cols) {
    const std::size_t nb = cols / 256;
    float acc = 0.0f;
    for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = row + b * 210;
        const float d = fp16_to_f32(blk + 208);
        const std::int8_t* xq = qx.q.data() + b * 256;
        const float dx = qx.d[b];
#if defined(__AVX2__)
        const __m128i mask15 = _mm_set1_epi8(0x0F);
        const __m128i mask30 = _mm_set1_epi8(0x30);
        const __m128i ones = _mm_set1_epi8(1);
        __m256 vacc = _mm256_setzero_ps();
        __m256 vsub = _mm256_setzero_ps();
        for (int n = 0; n < 256; n += 128) {
            const std::uint8_t* ql = blk + (n / 128) * 64;
            const std::uint8_t* qh = blk + 128 + (n / 128) * 32;
            const auto* sc = reinterpret_cast<const std::int8_t*>(blk + 192) + (n / 128) * 8;
            const std::int8_t* xn = xq + n;
            for (int half = 0; half < 2; ++half) {
                const int l = half * 16;
                const float sc0 = static_cast<float>(sc[half + 0]);
                const float sc2 = static_cast<float>(sc[half + 2]);
                const float sc4 = static_cast<float>(sc[half + 4]);
                const float sc6 = static_cast<float>(sc[half + 6]);
                const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + l));
                const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + l + 32));
                const __m128i hv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + l));
                const __m128i q1 = _mm_or_si128(_mm_and_si128(a0, mask15),
                    _mm_and_si128(_mm_slli_epi16(hv, 4), mask30));
                const __m128i q2 = _mm_or_si128(_mm_and_si128(a1, mask15),
                    _mm_and_si128(_mm_slli_epi16(hv, 2), mask30));
                const __m128i q3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(a0, 4), mask15),
                    _mm_and_si128(hv, mask30));
                const __m128i q4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(a1, 4), mask15),
                    _mm_and_si128(_mm_srli_epi16(hv, 2), mask30));
                // accumulate q_k * x into float vectors, and 32 * sum(x) into vsub
                auto add16 = [&](__m256& vacc2, __m128i qu, const __m128i xv, float scale) {
                    const __m128i p16 = _mm_maddubs_epi16(qu, xv);
                    const __m128i p32 = _mm_madd_epi16(p16, _mm_set1_epi16(1));
                    const __m256 p = _mm256_cvtepi32_ps(_mm256_zextsi128_si256(p32));
                    vacc2 = _mm256_fmadd_ps(p, _mm256_set1_ps(scale), vacc2);
                };
                const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xn + l));
                const __m128i x2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xn + l + 32));
                const __m128i x3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xn + l + 64));
                const __m128i x4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xn + l + 96));
                add16(vacc, q1, x1, sc0);
                add16(vacc, q2, x2, sc2);
                add16(vacc, q3, x3, sc4);
                add16(vacc, q4, x4, sc6);
                // subtract 32 * sum(x_k * sc_k) — compute as sum of weights scale*x
                add16(vsub, ones, x1, sc0);
                add16(vsub, ones, x2, sc2);
                add16(vsub, ones, x3, sc4);
                add16(vsub, ones, x4, sc6);
            }
        }
        acc += d * dx * (hsum_f32x8(vacc) - 32.0f * hsum_f32x8(vsub));
#else
        float acc_b = 0.0f;
        for (int n = 0; n < 256; n += 128) {
            const std::uint8_t* ql = blk + (n / 128) * 64;
            const std::uint8_t* qh = blk + 128 + (n / 128) * 32;
            const auto* sc = reinterpret_cast<const std::int8_t*>(blk + 192) + (n / 128) * 8;
            const std::int8_t* xn = xq + n;
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = ((ql[l + 0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                acc_b += static_cast<float>(sc[is + 0]) * static_cast<float>(q1 * xn[l]);
                acc_b += static_cast<float>(sc[is + 2]) * static_cast<float>(q2 * xn[l + 32]);
                acc_b += static_cast<float>(sc[is + 4]) * static_cast<float>(q3 * xn[l + 64]);
                acc_b += static_cast<float>(sc[is + 6]) * static_cast<float>(q4 * xn[l + 96]);
            }
        }
        acc += d * dx * acc_b;
#endif
    }
    return acc;
}

float dot_iq4xs_q8k(const std::uint8_t* row, const Q8KAct& qx, std::size_t cols) {
    static const std::int8_t kValues[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    const std::size_t nb = cols / 256;
    float acc = 0.0f;
#if defined(__AVX2__)
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kValues));
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = row + b * 136;
        const float d = fp16_to_f32(blk);
        std::uint16_t scales_h = 0;
        std::memcpy(&scales_h, blk + 2, 2);
        const std::uint8_t* scales_l = blk + 4;
        const std::uint8_t* qs = blk + 8;
        const std::int8_t* xq = qx.q.data() + b * 256;
        const float dx = qx.d[b];
        __m256 vacc = _mm256_setzero_ps();
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                           (((scales_h >> (2 * ib)) & 3) << 4);
            const float dl = d * dx * static_cast<float>(ls - 32);
            const std::uint8_t* qsib = qs + ib * 16;
            const std::int8_t* xsub = xq + ib * 32;
            const __m128i qbytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qsib));
            const __m128i lo_idx = _mm_and_si128(qbytes, mask_lo);
            const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(qbytes, 4), mask_lo);
            alignas(16) std::int8_t lo[16], hi[16];
            _mm_store_si128(reinterpret_cast<__m128i*>(lo), _mm_shuffle_epi8(lut128, lo_idx));
            _mm_store_si128(reinterpret_cast<__m128i*>(hi), _mm_shuffle_epi8(lut128, hi_idx));
            madd_s8_s8_to_f32(vacc, lo, xsub, dl);
            madd_s8_s8_to_f32(vacc, hi, xsub + 16, dl);
        }
        acc += hsum_f32x8(vacc);
    }
#else
    for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = row + b * 136;
        const float d = fp16_to_f32(blk);
        std::uint16_t scales_h = 0;
        std::memcpy(&scales_h, blk + 2, 2);
        const std::uint8_t* scales_l = blk + 4;
        const std::uint8_t* qs = blk + 8;
        const std::int8_t* xq = qx.q.data() + b * 256;
        const float dx = qx.d[b];
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                           (((scales_h >> (2 * ib)) & 3) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            const std::uint8_t* qsib = qs + ib * 16;
            const std::int8_t* xsub = xq + ib * 32;
            std::int32_t s0 = 0, s1 = 0;
            for (int j = 0; j < 16; ++j) {
                s0 += static_cast<std::int32_t>(kValues[qsib[j] & 0x0F]) * xsub[j];
                s1 += static_cast<std::int32_t>(kValues[qsib[j] >> 4]) * xsub[j + 16];
            }
            acc += dx * dl * static_cast<float>(s0 + s1);
        }
    }
#endif
    return acc;
}

float dot_row_q4_0_q8(const std::uint8_t* row, const Q8Act& qx, std::size_t cols) {
    const std::size_t nb = cols / 32;
    float acc = 0.0f;
#if defined(__AVX2__)
    const __m128i mask15 = _mm_set1_epi8(0x0F);
    __m256 vacc = _mm256_setzero_ps();
    for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = row + b * 18;
        const float d = fp16_to_f32(blk);
        const std::uint8_t* qs = blk + 2;
        const std::int8_t* xb = qx.q.data() + b * 32;
        const float dx = qx.d[b];
        const __m128i qbytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
        const __m128i lo = _mm_and_si128(qbytes, mask15);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(qbytes, 4), mask15);
        const __m128i p16a = _mm_maddubs_epi16(lo, _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb)));
        const __m128i p16b = _mm_maddubs_epi16(hi, _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 16)));
        const __m128i p32 = _mm_add_epi32(_mm_madd_epi16(p16a, _mm_set1_epi16(1)),
                                          _mm_madd_epi16(p16b, _mm_set1_epi16(1)));
        const float sc = dx * d;
        vacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_castsi128_si256(p32)),
                               _mm256_set1_ps(sc), vacc);
        acc -= sc * 8.0f * static_cast<float>(qx.sum[b]);
    }
    acc += hsum_f32x8(vacc);
#else
    for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = row + b * 18;
        const float d = fp16_to_f32(blk);
        const std::uint8_t* qs = blk + 2;
        const std::int8_t* xb = qx.q.data() + b * 32;
        std::int32_t d0 = 0;
        for (int j = 0; j < 16; ++j) {
            d0 += static_cast<std::int32_t>(qs[j] & 0x0F) * xb[j];
            d0 += static_cast<std::int32_t>(qs[j] >> 4) * xb[j + 16];
        }
        acc += qx.d[b] * d * static_cast<float>(d0 - 8 * qx.sum[b]);
    }
#endif
    return acc;
}

float dot_row_q8_0_q8(const std::uint8_t* row, const Q8Act& qx, std::size_t cols) {
    const std::size_t nb = cols / 32;
    float acc = 0.0f;
#if defined(__AVX2__)
    __m256 vacc = _mm256_setzero_ps();
    for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = row + b * 34;
        const float d = fp16_to_f32(blk);
        const auto* qs = reinterpret_cast<const std::int8_t*>(blk + 2);
        const std::int8_t* xb = qx.q.data() + b * 32;
        const float sc = qx.d[b] * d;
        madd_s8_s8_to_f32(vacc, qs, xb, sc);
        madd_s8_s8_to_f32(vacc, qs + 16, xb + 16, sc);
    }
    acc = hsum_f32x8(vacc);
#else
    for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = row + b * 34;
        const float d = fp16_to_f32(blk);
        const auto* qs = reinterpret_cast<const std::int8_t*>(blk + 2);
        const std::int8_t* xb = qx.q.data() + b * 32;
        std::int32_t s = 0;
        for (int j = 0; j < 32; ++j) s += static_cast<std::int32_t>(qs[j]) * xb[j];
        acc += qx.d[b] * d * static_cast<float>(s);
    }
#endif
    return acc;
}

float dot_row_iq4_nl_q8(const std::uint8_t* row, const Q8Act& qx, std::size_t cols) {
    static const std::int8_t kValues[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    const std::size_t nb = cols / 32;
    float acc = 0.0f;
#if defined(__AVX2__)
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kValues));
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m256 vacc = _mm256_setzero_ps();
    for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = row + b * 18;
        const float d = fp16_to_f32(blk);
        const std::uint8_t* qs = blk + 2;
        const std::int8_t* xb = qx.q.data() + b * 32;
        const float sc = qx.d[b] * d;
        const __m128i qbytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
        const __m128i lo_idx = _mm_and_si128(qbytes, mask_lo);
        const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(qbytes, 4), mask_lo);
        alignas(16) std::int8_t lo[16], hi[16];
        _mm_store_si128(reinterpret_cast<__m128i*>(lo), _mm_shuffle_epi8(lut128, lo_idx));
        _mm_store_si128(reinterpret_cast<__m128i*>(hi), _mm_shuffle_epi8(lut128, hi_idx));
        madd_s8_s8_to_f32(vacc, lo, xb, sc);
        madd_s8_s8_to_f32(vacc, hi, xb + 16, sc);
    }
    acc = hsum_f32x8(vacc);
#else
    for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* blk = row + b * 18;
        const float d = fp16_to_f32(blk);
        const std::uint8_t* qs = blk + 2;
        const std::int8_t* xb = qx.q.data() + b * 32;
        std::int32_t s = 0;
        for (int j = 0; j < 16; ++j) {
            s += static_cast<std::int32_t>(kValues[qs[j] & 0x0F]) * xb[j];
            s += static_cast<std::int32_t>(kValues[qs[j] >> 4]) * xb[j + 16];
        }
        acc += qx.d[b] * d * static_cast<float>(s);
    }
#endif
    return acc;
}

// Dot one row of 32-element blocks (Q4_0/Q8_0/IQ4_NL) with x[cols]
inline float dot_row_rowquant(GGMLType type, const std::uint8_t* row_raw, const float* x, std::size_t cols) {
    const std::size_t nb = cols / 32;
    float acc = 0.0f;
    if (type == GGMLType::Q4_0) {
#if defined(__AVX2__)
        const __m256i mask15 = _mm256_set1_epi32(0x0F);
        const __m256i eight = _mm256_set1_epi32(8);
        for (std::size_t b = 0; b < nb; ++b) {
            const std::uint8_t* blk = row_raw + b * 18;
            const float d = fp16_to_f32(blk);
            const std::uint8_t* qs = blk + 2;
            const float* xb = x + b * 32;
            __m256 s0 = _mm256_setzero_ps();
            __m256 s1 = _mm256_setzero_ps();
            for (int j = 0; j < 16; j += 8) {
                std::uint64_t w8;
                std::memcpy(&w8, qs + j, 8);
                __m256i q = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(w8)));
                __m256i lo = _mm256_sub_epi32(_mm256_and_si256(q, mask15), eight);
                __m256i hi = _mm256_sub_epi32(_mm256_srli_epi32(q, 4), eight);
                s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo), load_f32x8(xb + j), s0);
                s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi), load_f32x8(xb + 16 + j), s1);
            }
            acc += d * hsum_f32x8(_mm256_add_ps(s0, s1));
        }
#else
        for (std::size_t b = 0; b < nb; ++b) {
            const std::uint8_t* blk = row_raw + b * 18;
            const float d = fp16_to_f32(blk);
            const std::uint8_t* qs = blk + 2;
            const float* xb = x + b * 32;
            float s0 = 0.0f, s1 = 0.0f;
            for (int j = 0; j < 16; ++j) {
                s0 += static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8) * xb[j];
                s1 += static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) * xb[j + 16];
            }
            acc += d * (s0 + s1);
        }
#endif
    } else if (type == GGMLType::Q8_0) {
#if defined(__AVX2__)
        for (std::size_t b = 0; b < nb; ++b) {
            const std::uint8_t* blk = row_raw + b * 34;
            const float d = fp16_to_f32(blk);
            const auto* qs = reinterpret_cast<const std::int8_t*>(blk + 2);
            const float* xb = x + b * 32;
            __m256 s = _mm256_setzero_ps();
            for (int j = 0; j < 32; j += 8) {
                __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + j));
                __m256i q = _mm256_cvtepi8_epi32(q8);
                s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), load_f32x8(xb + j), s);
            }
            acc += d * hsum_f32x8(s);
        }
#else
        for (std::size_t b = 0; b < nb; ++b) {
            const std::uint8_t* blk = row_raw + b * 34;
            const float d = fp16_to_f32(blk);
            const auto* qs = reinterpret_cast<const std::int8_t*>(blk + 2);
            const float* xb = x + b * 32;
            float s = 0.0f;
            for (int j = 0; j < 32; ++j) s += static_cast<float>(qs[j]) * xb[j];
            acc += d * s;
        }
#endif
    } else if (type == GGMLType::IQ4_NL) {
#if defined(__AVX2__)
        const __m128i lut128 = _mm_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10,
                                             1, 13, 25, 38, 53, 69, 89, 113);
        for (std::size_t b = 0; b < nb; ++b) {
            const std::uint8_t* blk = row_raw + b * 18;
            const float d = fp16_to_f32(blk);
            const std::uint8_t* qs = blk + 2;
            const float* xb = x + b * 32;
            __m128i qbytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
            __m128i lo_idx = _mm_and_si128(qbytes, _mm_set1_epi8(0x0F));
            __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(qbytes, 4), _mm_set1_epi8(0x0F));
            __m128i lo_val = _mm_shuffle_epi8(lut128, lo_idx);
            __m128i hi_val = _mm_shuffle_epi8(lut128, hi_idx);
            __m256 s0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_val)), load_f32x8(xb));
            __m256 s1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_val)), load_f32x8(xb + 16));
            lo_val = _mm_srli_si128(lo_val, 8);
            hi_val = _mm_srli_si128(hi_val, 8);
            s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_val)), load_f32x8(xb + 8), s0);
            s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_val)), load_f32x8(xb + 24), s1);
            acc += d * hsum_f32x8(_mm256_add_ps(s0, s1));
        }
#else
        static const float kf[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        for (std::size_t b = 0; b < nb; ++b) {
            const std::uint8_t* blk = row_raw + b * 18;
            const float d = fp16_to_f32(blk);
            const std::uint8_t* qs = blk + 2;
            const float* xb = x + b * 32;
            float s0 = 0.0f, s1 = 0.0f;
            for (int j = 0; j < 16; ++j) {
                s0 += kf[qs[j] & 0x0Fu] * xb[j];
                s1 += kf[qs[j] >> 4] * xb[j + 16];
            }
            acc += d * (s0 + s1);
        }
#endif
    }
    return acc;
}

// Dot one row of K-quant superblocks (Q4_K/Q5_K/Q6_K/IQ4_XS)
inline float dot_row_kquant(GGMLType type, const std::uint8_t* row_raw, const float* x, std::size_t cols) {
    const std::size_t nb = cols / 256;
    float acc = 0.0f;
#if defined(__AVX2__)
    const __m256i mask15 = _mm256_set1_epi32(0x0F);
    if (type == GGMLType::Q4_K) {
        for (std::size_t b = 0; b < nb; ++b) {
            const std::uint8_t* blk = row_raw + b * 144;
            const float d = fp16_to_f32(blk);
            const float dmin = fp16_to_f32(blk + 2);
            const std::uint8_t* scales = blk + 4;
            const std::uint8_t* q = blk + 16;
            const float* xb = x + b * 256;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                std::uint8_t sc, m;
                get_scale_min_k4(is + 0, scales, sc, m);
                const float d1 = d * static_cast<float>(sc);
                const float m1 = dmin * static_cast<float>(m);
                get_scale_min_k4(is + 1, scales, sc, m);
                const float d2 = d * static_cast<float>(sc);
                const float m2 = dmin * static_cast<float>(m);
                const std::uint8_t* ql = q + (j / 64) * 32;
                const float* xq = xb + j;
                __m256 s1 = _mm256_setzero_ps(), sum1 = _mm256_setzero_ps();
                __m256 s2 = _mm256_setzero_ps(), sum2 = _mm256_setzero_ps();
                for (int l = 0; l < 32; l += 8) {
                    std::uint64_t w8;
                    std::memcpy(&w8, ql + l, 8);
                    __m256i qb = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(w8)));
                    __m256 qlo = _mm256_cvtepi32_ps(_mm256_and_si256(qb, mask15));
                    __m256 qhi = _mm256_cvtepi32_ps(_mm256_srli_epi32(qb, 4));
                    __m256 x0 = load_f32x8(xq + l);
                    __m256 x1 = load_f32x8(xq + l + 32);
                    s1 = _mm256_fmadd_ps(qlo, x0, s1);
                    sum1 = _mm256_add_ps(sum1, x0);
                    s2 = _mm256_fmadd_ps(qhi, x1, s2);
                    sum2 = _mm256_add_ps(sum2, x1);
                }
                acc += (d1 * hsum_f32x8(s1) - m1 * hsum_f32x8(sum1)) +
                       (d2 * hsum_f32x8(s2) - m2 * hsum_f32x8(sum2));
                is += 2;
            }
        }
        return acc;
    }
    if (type == GGMLType::Q5_K) {
        for (std::size_t b = 0; b < nb; ++b) {
            const std::uint8_t* blk = row_raw + b * 176;
            const float d = fp16_to_f32(blk);
            const float dmin = fp16_to_f32(blk + 2);
            const std::uint8_t* scales = blk + 4;
            const std::uint8_t* qh = blk + 16;
            const std::uint8_t* ql_base = blk + 48;
            const float* xb = x + b * 256;
            int is = 0;
            std::uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                std::uint8_t sc, m;
                get_scale_min_k4(is + 0, scales, sc, m);
                const float d1 = d * static_cast<float>(sc);
                const float m1 = dmin * static_cast<float>(m);
                get_scale_min_k4(is + 1, scales, sc, m);
                const float d2 = d * static_cast<float>(sc);
                const float m2 = dmin * static_cast<float>(m);
                const std::uint8_t* ql = ql_base + (j / 64) * 32;
                const float* xq = xb + j;
                __m256 s1 = _mm256_setzero_ps(), sum1 = _mm256_setzero_ps();
                __m256 s2 = _mm256_setzero_ps(), sum2 = _mm256_setzero_ps();
                const __m256i mu1 = _mm256_set1_epi32(u1);
                const __m256i mu2 = _mm256_set1_epi32(u2);
                const __m256i m16 = _mm256_set1_epi32(16);
                const __m256i zero = _mm256_setzero_si256();
                for (int l = 0; l < 32; l += 8) {
                    std::uint64_t w8;
                    std::memcpy(&w8, ql + l, 8);
                    std::uint64_t h8;
                    std::memcpy(&h8, qh + l, 8);
                    __m256i qb = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(w8)));
                    __m256i hb = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(h8)));
                    // (h & u) != 0 ? 16 : 0  <=>  ((h & u) + 15) & ~15 when bit is 0 or 1 (u is single bit)
                    __m256i b1 = _mm256_and_si256(hb, mu1);
                    __m256i b2 = _mm256_and_si256(hb, mu2);
                    __m256i hbit1 = _mm256_and_si256(_mm256_cmpgt_epi32(b1, zero), m16);
                    __m256i hbit2 = _mm256_and_si256(_mm256_cmpgt_epi32(b2, zero), m16);
                    __m256 qlo = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(qb, mask15), hbit1));
                    __m256 qhi = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_srli_epi32(qb, 4), hbit2));
                    __m256 x0 = load_f32x8(xq + l);
                    __m256 x1 = load_f32x8(xq + l + 32);
                    s1 = _mm256_fmadd_ps(qlo, x0, s1);
                    sum1 = _mm256_add_ps(sum1, x0);
                    s2 = _mm256_fmadd_ps(qhi, x1, s2);
                    sum2 = _mm256_add_ps(sum2, x1);
                }
                acc += (d1 * hsum_f32x8(s1) - m1 * hsum_f32x8(sum1)) +
                       (d2 * hsum_f32x8(s2) - m2 * hsum_f32x8(sum2));
                is += 2;
                u1 = static_cast<std::uint8_t>(u1 << 2);
                u2 = static_cast<std::uint8_t>(u2 << 2);
            }
        }
        return acc;
    }
    if (type == GGMLType::Q6_K) {
        const __m256i mask3 = _mm256_set1_epi32(3);
        const __m256i sub32 = _mm256_set1_epi32(32);
        for (std::size_t b = 0; b < nb; ++b) {
            const std::uint8_t* blk = row_raw + b * 210;
            const float d = fp16_to_f32(blk + 208);
            const float* xb = x + b * 256;
            float acc_b = 0.0f;
            for (int n = 0; n < 256; n += 128) {
                const std::uint8_t* ql = blk + (n / 128) * 64;
                const std::uint8_t* qh = blk + 128 + (n / 128) * 32;
                const auto* sc = reinterpret_cast<const std::int8_t*>(blk + 192) + (n / 128) * 8;
                const float* xn = xb + n;
                __m256 accv = _mm256_setzero_ps();
                for (int l = 0; l < 32; l += 8) {
                    std::uint64_t ql0, ql1, qh0;
                    std::memcpy(&ql0, ql + l, 8);
                    std::memcpy(&ql1, ql + l + 32, 8);
                    std::memcpy(&qh0, qh + l, 8);
                    __m256i a0 = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(ql0)));
                    __m256i a1 = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(ql1)));
                    __m256i hb = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(qh0)));
                    __m256i q1 = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(a0, mask15),
                                        _mm256_slli_epi32(_mm256_and_si256(hb, mask3), 4)), sub32);
                    __m256i q2 = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(a1, mask15),
                                        _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(hb, 2), mask3), 4)), sub32);
                    __m256i q3 = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(a0, 4),
                                        _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(hb, 4), mask3), 4)), sub32);
                    __m256i q4 = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(a1, 4),
                                        _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(hb, 6), mask3), 4)), sub32);
                    const int is = l / 16; // 0 for l=0,8 ; 1 for l=16,24
                    __m256 sc0 = _mm256_set1_ps(static_cast<float>(sc[is + 0]));
                    __m256 sc2 = _mm256_set1_ps(static_cast<float>(sc[is + 2]));
                    __m256 sc4 = _mm256_set1_ps(static_cast<float>(sc[is + 4]));
                    __m256 sc6 = _mm256_set1_ps(static_cast<float>(sc[is + 6]));
                    accv = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q1), sc0), load_f32x8(xn + l), accv);
                    accv = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q2), sc2), load_f32x8(xn + l + 32), accv);
                    accv = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q3), sc4), load_f32x8(xn + l + 64), accv);
                    accv = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q4), sc6), load_f32x8(xn + l + 96), accv);
                }
                acc_b += hsum_f32x8(accv);
            }
            acc += d * acc_b;
        }
        return acc;
    }
    if (type == GGMLType::IQ4_XS) {
        const __m128i lut128 = _mm_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10,
                                             1, 13, 25, 38, 53, 69, 89, 113);
        for (std::size_t b = 0; b < nb; ++b) {
            const std::uint8_t* blk = row_raw + b * 136;
            const float d = fp16_to_f32(blk);
            std::uint16_t scales_h = 0;
            std::memcpy(&scales_h, blk + 2, 2);
            const std::uint8_t* scales_l = blk + 4;
            const std::uint8_t* qs = blk + 8;
            const float* xb = x + b * 256;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
                const float dl = d * static_cast<float>(ls - 32);
                const float* xsub = xb + ib * 32;
                const std::uint8_t* qsib = qs + ib * 16;
                __m128i qbytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qsib));
                __m128i lo_idx = _mm_and_si128(qbytes, _mm_set1_epi8(0x0F));
                __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(qbytes, 4), _mm_set1_epi8(0x0F));
                __m128i lo_val = _mm_shuffle_epi8(lut128, lo_idx);
                __m128i hi_val = _mm_shuffle_epi8(lut128, hi_idx);
                __m256 s0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_val)), load_f32x8(xsub));
                __m256 s1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_val)), load_f32x8(xsub + 16));
                lo_val = _mm_srli_si128(lo_val, 8);
                hi_val = _mm_srli_si128(hi_val, 8);
                s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_val)), load_f32x8(xsub + 8), s0);
                s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_val)), load_f32x8(xsub + 24), s1);
                acc += dl * hsum_f32x8(_mm256_add_ps(s0, s1));
            }
        }
        return acc;
    }
#endif
    if (type == GGMLType::Q4_K) {
        for (std::size_t b = 0; b < nb; ++b) {
            const std::uint8_t* blk = row_raw + b * 144;
            const float d = fp16_to_f32(blk);
            const float dmin = fp16_to_f32(blk + 2);
            const std::uint8_t* scales = blk + 4;
            const std::uint8_t* q = blk + 16;
            const float* xb = x + b * 256;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                std::uint8_t sc, m;
                get_scale_min_k4(is + 0, scales, sc, m);
                const float d1 = d * static_cast<float>(sc);
                const float m1 = dmin * static_cast<float>(m);
                get_scale_min_k4(is + 1, scales, sc, m);
                const float d2 = d * static_cast<float>(sc);
                const float m2 = dmin * static_cast<float>(m);
                const float* xq = xb + j;
                const std::uint8_t* ql = q + (j / 256) * 0 + (j / 64) * 32;
                float s1 = 0.0f, s2 = 0.0f, xsum1 = 0.0f, xsum2 = 0.0f;
                for (int l = 0; l < 32; ++l) {
                    const float xv = xq[l];
                    s1 += static_cast<float>(ql[l] & 0x0Fu) * xv;
                    xsum1 += xv;
                }
                for (int l = 0; l < 32; ++l) {
                    const float xv = xq[l + 32];
                    s2 += static_cast<float>(ql[l] >> 4) * xv;
                    xsum2 += xv;
                }
                acc += (d1 * s1 - m1 * xsum1) + (d2 * s2 - m2 * xsum2);
                is += 2;
            }
        }
    } else if (type == GGMLType::Q5_K) {
        for (std::size_t b = 0; b < nb; ++b) {
            const std::uint8_t* blk = row_raw + b * 176;
            const float d = fp16_to_f32(blk);
            const float dmin = fp16_to_f32(blk + 2);
            const std::uint8_t* scales = blk + 4;
            const std::uint8_t* qh = blk + 16;
            const std::uint8_t* ql_base = blk + 48;
            const float* xb = x + b * 256;
            int is = 0;
            std::uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                std::uint8_t sc, m;
                get_scale_min_k4(is + 0, scales, sc, m);
                const float d1 = d * static_cast<float>(sc);
                const float m1 = dmin * static_cast<float>(m);
                get_scale_min_k4(is + 1, scales, sc, m);
                const float d2 = d * static_cast<float>(sc);
                const float m2 = dmin * static_cast<float>(m);
                const float* xq = xb + j;
                const std::uint8_t* ql = ql_base + (j / 64) * 32;
                const std::uint8_t* qhj = qh + (j / 64) * 0;
                (void)qhj;
                // qh layout: 32 bytes total, each byte covers 8 high bits (bit0..7) across sub-block pairs.
                // Following dequantize_gguf_q5_k: for each of 4 groups of 64, qh[l] for l=0..31 with u1/u2 rotating.
                const std::uint8_t* qh_g = qh;
                float s1 = 0.0f, s2 = 0.0f, xsum1 = 0.0f, xsum2 = 0.0f;
                for (int l = 0; l < 32; ++l) {
                    const float xv = xq[l];
                    const float qv = static_cast<float>((ql[l] & 0x0Fu) + ((qh_g[l] & u1) ? 16u : 0u));
                    s1 += qv * xv; xsum1 += xv;
                }
                for (int l = 0; l < 32; ++l) {
                    const float xv = xq[l + 32];
                    const float qv = static_cast<float>((ql[l] >> 4) + ((qh_g[l] & u2) ? 16u : 0u));
                    s2 += qv * xv; xsum2 += xv;
                }
                acc += (d1 * s1 - m1 * xsum1) + (d2 * s2 - m2 * xsum2);
                is += 2;
                u1 = static_cast<std::uint8_t>(u1 << 2);
                u2 = static_cast<std::uint8_t>(u2 << 2);
            }
        }
    } else if (type == GGMLType::Q6_K) {
        for (std::size_t b = 0; b < nb; ++b) {
            const std::uint8_t* blk = row_raw + b * 210;
            const std::uint8_t* ql0 = blk;
            const std::uint8_t* qh0 = blk + 128;
            const auto* sc0 = reinterpret_cast<const std::int8_t*>(blk + 192);
            const float d = fp16_to_f32(blk + 208);
            const float* xb = x + b * 256;
            float acc_b = 0.0f;
            for (int n = 0; n < 256; n += 128) {
                const std::uint8_t* ql = ql0 + (n / 128) * 64;
                const std::uint8_t* qh = qh0 + (n / 128) * 32;
                const std::int8_t* sc = sc0 + (n / 128) * 8;
                const float* xn = xb + n;
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const float q1 = static_cast<float>(static_cast<int>((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3) << 4)) - 32);
                    const float q2 = static_cast<float>(static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3) << 4)) - 32);
                    const float q3 = static_cast<float>(static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                    const float q4 = static_cast<float>(static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                    acc_b += static_cast<float>(sc[is + 0]) * q1 * xn[l];
                    acc_b += static_cast<float>(sc[is + 2]) * q2 * xn[l + 32];
                    acc_b += static_cast<float>(sc[is + 4]) * q3 * xn[l + 64];
                    acc_b += static_cast<float>(sc[is + 6]) * q4 * xn[l + 96];
                }
            }
            acc += d * acc_b;
        }
    } else if (type == GGMLType::IQ4_XS) {
        static const float kf[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        for (std::size_t b = 0; b < nb; ++b) {
            const std::uint8_t* blk = row_raw + b * 136;
            const float d = fp16_to_f32(blk);
            std::uint16_t scales_h = 0;
            std::memcpy(&scales_h, blk + 2, 2);
            const std::uint8_t* scales_l = blk + 4;
            const std::uint8_t* qs = blk + 8;
            const float* xb = x + b * 256;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
                const float dl = d * static_cast<float>(ls - 32);
                const float* xsub = xb + ib * 32;
                const std::uint8_t* qsib = qs + ib * 16;
                float s0 = 0.0f, s1 = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    s0 += kf[qsib[j] & 0x0Fu] * xsub[j];
                    s1 += kf[qsib[j] >> 4] * xsub[j + 16];
                }
                acc += dl * (s0 + s1);
            }
        }
    }
    return acc;
}

} // namespace

void gemv_gguf_quant(GGMLType type, const std::uint8_t* raw, std::size_t rows, std::size_t cols,
                     const float* x, float* y, int n_threads) {
    if (type == GGMLType::F32) {
        const float* wf = reinterpret_cast<const float*>(raw);
        for (std::size_t r = 0; r < rows; ++r) {
            const float* row = wf + r * cols;
            double acc = 0.0;
            for (std::size_t c = 0; c < cols; ++c) acc += static_cast<double>(row[c]) * x[c];
            y[r] = static_cast<float>(acc);
        }
        return;
    }
    if (type == GGMLType::F16 || type == GGMLType::BF16) {
        const auto* wu = reinterpret_cast<const std::uint16_t*>(raw);
        const bool is_f16 = (type == GGMLType::F16);
        for (std::size_t r = 0; r < rows; ++r) {
            const auto* row = wu + r * cols;
            double acc = 0.0;
            for (std::size_t c = 0; c < cols; ++c) {
                const float w = is_f16 ? fp16_bits_to_f32(row[c]) : bf16_bits_to_f32(row[c]);
                acc += static_cast<double>(w) * x[c];
            }
            y[r] = static_cast<float>(acc);
        }
        return;
    }
    std::size_t bs = 32, bb = 18;
    bool kquant = false;
    switch (type) {
        case GGMLType::Q4_0: bs = 32; bb = 18; break;
        case GGMLType::Q8_0: bs = 32; bb = 34; break;
        case GGMLType::IQ4_NL: bs = 32; bb = 18; break;
        case GGMLType::Q4_K: bs = 256; bb = 144; kquant = true; break;
        case GGMLType::Q5_K: bs = 256; bb = 176; kquant = true; break;
        case GGMLType::Q6_K: bs = 256; bb = 210; kquant = true; break;
        case GGMLType::IQ4_XS: bs = 256; bb = 136; kquant = true; break;
        default:
            for (std::size_t r = 0; r < rows; ++r) y[r] = 0.0f;
            return;
    }
    const std::size_t row_bytes = (cols / bs) * bb;
    if (n_threads <= 0) n_threads = 1;

    // Quantize the shared activation once, then dot quantized rows via int8 SIMD kernels.
    if (kquant && (cols % 256) == 0) {
        const Q8KAct qx = quantize_q8k(x, cols);
        auto worker = [&](std::size_t r_begin, std::size_t r_end) {
            for (std::size_t r = r_begin; r < r_end; ++r) {
                const std::uint8_t* rp = raw + r * row_bytes;
                if (type == GGMLType::Q4_K) y[r] = dot_q4k_q8k(rp, qx, cols);
                else if (type == GGMLType::Q5_K) y[r] = dot_q5k_q8k(rp, qx, cols);
                else if (type == GGMLType::Q6_K) y[r] = dot_q6k_q8k(rp, qx, cols);
                else y[r] = dot_iq4xs_q8k(rp, qx, cols);
            }
        };
        if (n_threads <= 1 || rows < 64) {
            worker(0, rows);
            return;
        }
        std::vector<std::thread> pool;
        pool.reserve(static_cast<std::size_t>(n_threads));
        const std::size_t chunk = (rows + static_cast<std::size_t>(n_threads) - 1) / static_cast<std::size_t>(n_threads);
        for (int t = 0; t < n_threads; ++t) {
            const std::size_t r0 = static_cast<std::size_t>(t) * chunk;
            const std::size_t r1 = std::min(r0 + chunk, rows);
            if (r0 < r1) pool.emplace_back(worker, r0, r1);
        }
        for (auto& th : pool) th.join();
        return;
    }
    if (!kquant && (cols % 32) == 0) {
        const Q8Act qx = quantize_q8(x, cols);
        auto worker = [&](std::size_t r_begin, std::size_t r_end) {
            for (std::size_t r = r_begin; r < r_end; ++r) {
                const std::uint8_t* rp = raw + r * row_bytes;
                if (type == GGMLType::Q4_0) y[r] = dot_row_q4_0_q8(rp, qx, cols);
                else if (type == GGMLType::Q8_0) y[r] = dot_row_q8_0_q8(rp, qx, cols);
                else y[r] = dot_row_iq4_nl_q8(rp, qx, cols);
            }
        };
        if (n_threads <= 1 || rows < 64) {
            worker(0, rows);
            return;
        }
        std::vector<std::thread> pool;
        pool.reserve(static_cast<std::size_t>(n_threads));
        const std::size_t chunk = (rows + static_cast<std::size_t>(n_threads) - 1) / static_cast<std::size_t>(n_threads);
        for (int t = 0; t < n_threads; ++t) {
            const std::size_t r0 = static_cast<std::size_t>(t) * chunk;
            const std::size_t r1 = std::min(r0 + chunk, rows);
            if (r0 < r1) pool.emplace_back(worker, r0, r1);
        }
        for (auto& th : pool) th.join();
        return;
    }
    auto worker = [&](std::size_t r_begin, std::size_t r_end) {
        for (std::size_t r = r_begin; r < r_end; ++r) {
            const std::uint8_t* rp = raw + r * row_bytes;
            y[r] = kquant ? dot_row_kquant(type, rp, x, cols)
                          : dot_row_rowquant(type, rp, x, cols);
        }
    };
    if (n_threads <= 1 || rows < 64) {
        worker(0, rows);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(n_threads));
    const std::size_t chunk = (rows + static_cast<std::size_t>(n_threads) - 1) / static_cast<std::size_t>(n_threads);
    for (int t = 0; t < n_threads; ++t) {
        const std::size_t r0 = static_cast<std::size_t>(t) * chunk;
        const std::size_t r1 = std::min(r0 + chunk, rows);
        if (r0 < r1) pool.emplace_back(worker, r0, r1);
    }
    for (auto& th : pool) th.join();
}

void quantize_q8k_vec(const float* x, std::size_t cols, Q8KVec& out) {
    out = quantize_q8k(x, cols);
}

float dot_gguf_q8k_row(GGMLType type, const std::uint8_t* row_raw, std::size_t cols, const Q8KVec& qx) {
    switch (type) {
        case GGMLType::Q4_K: return dot_q4k_q8k(row_raw, qx, cols);
        case GGMLType::Q5_K: return dot_q5k_q8k(row_raw, qx, cols);
        case GGMLType::Q6_K: return dot_q6k_q8k(row_raw, qx, cols);
        case GGMLType::IQ4_XS: return dot_iq4xs_q8k(row_raw, qx, cols);
        default: return 0.0f;
    }
}

} // namespace battlemage
