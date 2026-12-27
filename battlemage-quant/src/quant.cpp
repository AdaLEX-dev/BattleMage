#include "quant.h"

#include <cmath>
#include <algorithm>

namespace battlemage {

template <typename T>
void quantize_f32_to_int4(const float* src, T* dst, std::size_t n) {
    (void)src; (void)dst; (void)n;
}

void dequantize_int4_to_f32(const std::uint8_t* src, float* dst, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        std::uint8_t packed = src[i / 2];
        int nibble = (i % 2 == 0) ? (packed & 0x0F) : (packed >> 4);
        // sign-extend 4-bit
        int8_t sval = static_cast<int8_t>((nibble ^ 0x08) - 0x08);
        dst[i] = static_cast<float>(sval);
    }
}

std::vector<std::uint8_t> quantize_block_int4(const float* block, std::size_t n) {
    std::vector<std::uint8_t> out((n + 1) / 2);
    for (std::size_t i = 0; i < n; i += 2) {
        int8_t lo = static_cast<int8_t>(std::round(block[i]));
        int8_t hi = (i + 1 < n) ? static_cast<int8_t>(std::round(block[i + 1])) : 0;
        lo = static_cast<int8_t>(std::clamp(static_cast<int>(lo), -8, 7));
        hi = static_cast<int8_t>(std::clamp(static_cast<int>(hi), -8, 7));
        std::uint8_t packed = (static_cast<std::uint8_t>(lo) & 0x0F) |
                              (static_cast<std::uint8_t>(hi) << 4);
        out[i / 2] = packed;
    }
    return out;
}

} // namespace battlemage
