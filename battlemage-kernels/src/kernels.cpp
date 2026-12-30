#ifndef BATTLEMAGE_USE_SYCL

#include "kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace battlemage {

namespace {

// IEEE 754 float32 <-> float16 bit conversion (portable, warning-clean)
float f16_bits_to_f32(std::uint16_t h) {
    std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000u)) << 16;
    std::uint32_t exp = (h >> 10) & 0x1Fu;
    std::uint32_t mant = h & 0x03FFu;
    std::uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

std::uint16_t f32_to_f16_bits(float v) {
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
}

} // namespace

void kernel_f32_to_f16(const float* src, std::uint16_t* dst, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = f32_to_f16_bits(src[i]);
    }
}

void kernel_f16_to_f32(const std::uint16_t* src, float* dst, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = f16_bits_to_f32(src[i]);
    }
}

void kernel_matmul_xmx_f16_f32(const std::uint16_t* a, const std::uint16_t* b, float* c,
                               std::size_t m, std::size_t n, std::size_t k) {
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (std::size_t p = 0; p < k; ++p) {
                sum += f16_bits_to_f32(a[i * k + p]) * f16_bits_to_f32(b[p * n + j]);
            }
            c[i * n + j] = sum;
        }
    }
}

void kernel_linear_xmx_f16_f32(const std::uint16_t* x, const std::uint16_t* w, const float* bias,
                               float* y, std::size_t m, std::size_t in_features,
                               std::size_t out_features) {
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t o = 0; o < out_features; ++o) {
            float sum = bias ? bias[o] : 0.0f;
            for (std::size_t p = 0; p < in_features; ++p) {
                sum += f16_bits_to_f32(x[i * in_features + p]) *
                       f16_bits_to_f32(w[o * in_features + p]);
            }
            y[i * out_features + o] = sum;
        }
    }
}

void kernel_rms_norm_f32(const float* x, float* y, const float* weight,
                         std::size_t rows, std::size_t dim, float eps) {
    for (std::size_t r = 0; r < rows; ++r) {
        const float* xr = x + r * dim;
        float* yr = y + r * dim;
        float sum_sq = 0.0f;
        for (std::size_t i = 0; i < dim; ++i) sum_sq += xr[i] * xr[i];
        float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(dim) + eps);
        for (std::size_t i = 0; i < dim; ++i) {
            yr[i] = xr[i] * inv * (weight ? weight[i] : 1.0f);
        }
    }
}

void kernel_rope_f32(float* q, float* k, std::size_t seq_len,
                     std::size_t n_heads, std::size_t n_kv_heads,
                     std::size_t head_dim, std::size_t pos_offset,
                     float rope_theta, const float* rope_freqs, bool neox) {
    const std::size_t half = head_dim / 2;
    const std::size_t q_stride = n_heads * head_dim;
    const std::size_t k_stride = n_kv_heads * head_dim;
    for (std::size_t t = 0; t < seq_len; ++t) {
        const float pos = static_cast<float>(pos_offset + t);
        for (std::size_t i = 0; i < half; ++i) {
            float inv_freq = 1.0f / std::pow(rope_theta, (2.0f * static_cast<float>(i)) / static_cast<float>(head_dim));
            if (rope_freqs) {
                const float ff = rope_freqs[i];
                if (ff != 0.0f) inv_freq /= ff;
            }
            const float theta = pos * inv_freq;
            const float cos_t = std::cos(theta);
            const float sin_t = std::sin(theta);
            const std::size_t i0 = neox ? i : (2u * i);
            const std::size_t i1 = neox ? (i + half) : (2u * i + 1u);
            for (std::size_t h = 0; h < n_heads; ++h) {
                float* qr = q + t * q_stride + h * head_dim;
                const float q0 = qr[i0], q1 = qr[i1];
                qr[i0] = q0 * cos_t - q1 * sin_t;
                qr[i1] = q0 * sin_t + q1 * cos_t;
            }
            for (std::size_t h = 0; h < n_kv_heads; ++h) {
                float* kr = k + t * k_stride + h * head_dim;
                const float k0 = kr[i0], k1 = kr[i1];
                kr[i0] = k0 * cos_t - k1 * sin_t;
                kr[i1] = k0 * sin_t + k1 * cos_t;
            }
        }
    }
}

void kernel_swiglu_f32(const float* gate, const float* up, float* out, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        float g = gate[i];
        out[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
}

void kernel_add_f32(float* y, const float* x, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) y[i] += x[i];
}

void kernel_embedding_f32(const std::int32_t* tokens, const float* table, float* out,
                          std::size_t seq_len, std::size_t embd_dim, std::size_t vocab_size) {
    for (std::size_t t = 0; t < seq_len; ++t) {
        std::int32_t tok = tokens[t];
        if (tok >= 0 && static_cast<std::size_t>(tok) < vocab_size) {
            std::memcpy(out + t * embd_dim,
                        table + static_cast<std::size_t>(tok) * embd_dim,
                        embd_dim * sizeof(float));
        } else {
            std::memset(out + t * embd_dim, 0, embd_dim * sizeof(float));
        }
    }
}

void kernel_embedding_f16_to_f32(const std::int32_t* tokens, const std::uint16_t* table_f16,
                                 float* out, std::size_t seq_len, std::size_t embd_dim,
                                 std::size_t vocab_size) {
    for (std::size_t t = 0; t < seq_len; ++t) {
        std::int32_t tok = tokens[t];
        if (tok >= 0 && static_cast<std::size_t>(tok) < vocab_size) {
            const std::uint16_t* src = table_f16 + static_cast<std::size_t>(tok) * embd_dim;
            float* dst = out + t * embd_dim;
            for (std::size_t d = 0; d < embd_dim; ++d) dst[d] = f16_bits_to_f32(src[d]);
        } else {
            std::memset(out + t * embd_dim, 0, embd_dim * sizeof(float));
        }
    }
}

void kernel_gather_rows_f32(const float* src, const std::int32_t* row_indices, float* dst,
                            std::size_t num_out_rows, std::size_t dim) {
    for (std::size_t o = 0; o < num_out_rows; ++o) {
        std::size_t r = static_cast<std::size_t>(row_indices[o]);
        std::memcpy(dst + o * dim, src + r * dim, dim * sizeof(float));
    }
}

void kernel_rms_norm_to_f16(const float* x, std::uint16_t* y_f16, const float* weight,
                            std::size_t rows, std::size_t dim, float eps) {
    for (std::size_t r = 0; r < rows; ++r) {
        const float* xr = x + r * dim;
        std::uint16_t* yr = y_f16 + r * dim;
        float sum_sq = 0.0f;
        for (std::size_t i = 0; i < dim; ++i) sum_sq += xr[i] * xr[i];
        float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(dim) + eps);
        for (std::size_t i = 0; i < dim; ++i) {
            yr[i] = f32_to_f16_bits(xr[i] * inv * (weight ? weight[i] : 1.0f));
        }
    }
}

void kernel_add_rms_norm_to_f16(float* hidden, const float* delta, std::uint16_t* y_f16,
                                const float* weight, std::size_t rows, std::size_t dim, float eps) {
    for (std::size_t i = 0; i < rows * dim; ++i) hidden[i] += delta[i];
    kernel_rms_norm_to_f16(hidden, y_f16, weight, rows, dim, eps);
}

void kernel_swiglu_split_to_f16(const float* gate_up, std::uint16_t* out_f16,
                                std::size_t rows, std::size_t ffn_dim) {
    for (std::size_t r = 0; r < rows; ++r) {
        const float* g_row = gate_up + r * (2 * ffn_dim);
        const float* u_row = g_row + ffn_dim;
        std::uint16_t* o_row = out_f16 + r * ffn_dim;
        for (std::size_t d = 0; d < ffn_dim; ++d) {
            float g = g_row[d];
            o_row[d] = f32_to_f16_bits((g / (1.0f + std::exp(-g))) * u_row[d]);
        }
    }
}

void kernel_split_qkv_f32(const float* qkv, float* q_out, float* k_out, float* v_out,
                          std::size_t num_rows, std::size_t embd_dim, std::size_t kv_dim) {
    const std::size_t qkv_dim = embd_dim + 2 * kv_dim;
    for (std::size_t r = 0; r < num_rows; ++r) {
        const float* row = qkv + r * qkv_dim;
        std::memcpy(q_out + r * embd_dim, row, embd_dim * sizeof(float));
        std::memcpy(k_out + r * kv_dim, row + embd_dim, kv_dim * sizeof(float));
        std::memcpy(v_out + r * kv_dim, row + embd_dim + kv_dim, kv_dim * sizeof(float));
    }
}

void kernel_argmax_f32(const float* logits, std::int32_t* out_ids,
                       std::size_t batch_size, std::size_t vocab_size) {
    for (std::size_t b = 0; b < batch_size; ++b) {
        const float* row = logits + b * vocab_size;
        std::int32_t best_i = 0;
        float best_v = row[0];
        for (std::size_t i = 1; i < vocab_size; ++i) {
            if (row[i] > best_v) {
                best_v = row[i];
                best_i = static_cast<std::int32_t>(i);
            }
        }
        out_ids[b] = best_i;
    }
}

void kernel_attention_gqa_f32(const float* q, const float* k, const float* v, float* out,
                              std::size_t seq_len, std::size_t n_heads, std::size_t n_kv_heads,
                              std::size_t head_dim) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const std::size_t q_stride = n_heads * head_dim;
    const std::size_t kv_stride = n_kv_heads * head_dim;
    const std::size_t gqa_group = n_heads / n_kv_heads;
    std::vector<float> scores(seq_len);

    for (std::size_t h = 0; h < n_heads; ++h) {
        const std::size_t kv_h = h / gqa_group;
        for (std::size_t i = 0; i < seq_len; ++i) {
            float max_s = -std::numeric_limits<float>::infinity();
            for (std::size_t j = 0; j <= i; ++j) {
                float dot = 0.0f;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    dot += q[i * q_stride + h * head_dim + d] *
                           k[j * kv_stride + kv_h * head_dim + d];
                }
                float s = dot * scale;
                scores[j] = s;
                if (s > max_s) max_s = s;
            }
            float sum = 0.0f;
            for (std::size_t j = 0; j <= i; ++j) {
                scores[j] = std::exp(scores[j] - max_s);
                sum += scores[j];
            }
            float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
            for (std::size_t d = 0; d < head_dim; ++d) {
                float acc = 0.0f;
                for (std::size_t j = 0; j <= i; ++j) {
                    acc += scores[j] * v[j * kv_stride + kv_h * head_dim + d];
                }
                out[i * q_stride + h * head_dim + d] = acc * inv;
            }
        }
    }
}

void kernel_matmul_f16(const void* a, const void* b, void* c,
                       std::size_t m, std::size_t n, std::size_t k) {
    std::vector<float> tmp(m * n);
    kernel_matmul_xmx_f16_f32(
        static_cast<const std::uint16_t*>(a),
        static_cast<const std::uint16_t*>(b),
        tmp.data(), m, n, k);
    kernel_f32_to_f16(tmp.data(), static_cast<std::uint16_t*>(c), m * n);
}

void kernel_attention_f16(const void* q, const void* k, const void* v, void* out,
                          std::size_t seq_len, std::size_t head_dim) {
    std::size_t n = seq_len * head_dim;
    std::vector<float> qf(n), kf(n), vf(n), of(n);
    kernel_f16_to_f32(static_cast<const std::uint16_t*>(q), qf.data(), n);
    kernel_f16_to_f32(static_cast<const std::uint16_t*>(k), kf.data(), n);
    kernel_f16_to_f32(static_cast<const std::uint16_t*>(v), vf.data(), n);
    kernel_attention_gqa_f32(qf.data(), kf.data(), vf.data(), of.data(), seq_len, 1, 1, head_dim);
    kernel_f32_to_f16(of.data(), static_cast<std::uint16_t*>(out), n);
}

void kernel_rms_norm_f16(const void* input, void* output, const void* weight,
                         std::size_t n, float eps) {
    std::vector<float> xf(n), yf(n), wf(n);
    kernel_f16_to_f32(static_cast<const std::uint16_t*>(input), xf.data(), n);
    if (weight) kernel_f16_to_f32(static_cast<const std::uint16_t*>(weight), wf.data(), n);
    kernel_rms_norm_f32(xf.data(), yf.data(), weight ? wf.data() : nullptr, 1, n, eps);
    kernel_f32_to_f16(yf.data(), static_cast<std::uint16_t*>(output), n);
}

namespace {

float fp8_e4m3_to_f32_cpu(std::uint8_t b) {
    float sign = (b & 0x80u) ? -1.0f : 1.0f;
    std::uint32_t exp = (b >> 3) & 0x0Fu;
    std::uint32_t mant = b & 0x07u;
    if (exp == 15u && mant == 7u) return std::numeric_limits<float>::quiet_NaN();
    if (exp == 0u) return sign * std::ldexp(static_cast<float>(mant), -9);
    return sign * std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
}

void unpack_q3_group_cpu(const std::uint32_t* src, std::uint32_t (&vals)[32]) {
    std::uint32_t w0 = src[0], w1 = src[1], w2 = src[2];
    for (std::size_t i = 0; i < 10; ++i) {
        vals[i] = (w0 >> (i * 3)) & 0x7u;
        vals[i + 10] = (w1 >> (i * 3)) & 0x7u;
        vals[i + 20] = (w2 >> (i * 3)) & 0x7u;
    }
    vals[30] = ((w0 >> 30) & 0x3u) | (((w1 >> 30) & 0x1u) << 2);
    vals[31] = ((w1 >> 31) & 0x1u) | (((w2 >> 30) & 0x3u) << 1);
}

} // namespace

void kernel_matmul_xmx_i8_i32(const std::int8_t* a, const std::int8_t* b, std::int32_t* c,
                              std::size_t m, std::size_t n, std::size_t k) {
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            std::int32_t sum = 0;
            for (std::size_t p = 0; p < k; ++p) {
                sum += static_cast<std::int32_t>(a[i * k + p]) *
                       static_cast<std::int32_t>(b[p * n + j]);
            }
            c[i * n + j] = sum;
        }
    }
}

void kernel_dequant_q4_to_f16(const std::uint32_t* packed, const std::uint16_t* scales,
                              std::uint16_t* out_f16, std::size_t rows, std::size_t cols) {
    std::size_t num_groups = cols / 32;
    for (std::size_t g = 0; g < rows * num_groups; ++g) {
        float scale = f16_bits_to_f32(scales[g]);
        const std::uint32_t* src = packed + g * 4;
        std::uint16_t* dst = out_f16 + g * 32;
        for (int w = 0; w < 4; ++w) {
            std::uint32_t p = src[w];
            for (int k = 0; k < 8; ++k) {
                int qi = static_cast<int>((p >> (k * 4)) & 0xFu) - 8;
                dst[w * 8 + k] = f32_to_f16_bits(static_cast<float>(qi) * scale);
            }
        }
    }
}

void kernel_linear_q4_f16_f32(const std::uint16_t* x, const std::uint32_t* w_packed,
                              const std::uint16_t* w_scales, const float* bias, float* y,
                              std::size_t m, std::size_t in_features, std::size_t out_features) {
    std::vector<std::uint16_t> wf16(out_features * in_features);
    kernel_dequant_q4_to_f16(w_packed, w_scales, wf16.data(), out_features, in_features);
    kernel_linear_xmx_f16_f32(x, wf16.data(), bias, y, m, in_features, out_features);
}

void kernel_quantize_rows_q8_tile_f16(const std::uint16_t* x_f16, std::int32_t* out_tile,
                                      float* out_scales, std::size_t M, std::size_t K) {
    const std::size_t tm = (M + 7) / 8;
    const std::size_t ng = K / 32;
    for (std::size_t m = 0; m < tm * 8; ++m) {
        const std::size_t ti = m / 8;
        const std::size_t r = m % 8;
        for (std::size_t g = 0; g < ng; ++g) {
            std::int32_t* dst = out_tile + (ti * ng + g) * 64 + r * 8;
            if (m >= M) {
                for (int d = 0; d < 8; ++d) dst[d] = 0;
                out_scales[(ti * ng + g) * 8 + r] = 0.0f;
                continue;
            }
            const std::uint16_t* src = x_f16 + m * K + g * 32;
            float vals[32];
            float amax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                vals[k] = f16_bits_to_f32(src[k]);
                const float av = std::fabs(vals[k]);
                if (av > amax) amax = av;
            }
            const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
            out_scales[(ti * ng + g) * 8 + r] = sc;
            for (int d = 0; d < 8; ++d) {
                std::uint32_t w = 0;
                for (int b = 0; b < 4; ++b) {
                    int q = static_cast<int>(std::lround(vals[d * 4 + b] * inv));
                    q = std::clamp(q, -127, 127);
                    w |= (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q))) << (b * 8));
                }
                dst[d] = static_cast<std::int32_t>(w);
            }
        }
    }
}

void kernel_linear_q4_w4a8_f16_f32(const std::uint16_t* x_f16, const std::uint32_t* w_packed,
                                   const std::uint16_t* w_scales, float* y,
                                   std::size_t M, std::size_t K, std::size_t N) {
    const std::size_t tm = (M + 7) / 8;
    const std::size_t ng = K / 32;
    std::vector<std::int32_t> x_tile(tm * ng * 64);
    std::vector<float> x_scales(tm * ng * 8);
    kernel_quantize_rows_q8_tile_f16(x_f16, x_tile.data(), x_scales.data(), M, K);

    for (std::size_t m = 0; m < M; ++m) {
        const std::size_t ti = m / 8;
        const std::size_t r = m % 8;
        for (std::size_t n = 0; n < N; ++n) {
            float sum = 0.0f;
            for (std::size_t g = 0; g < ng; ++g) {
                const float xs = x_scales[(ti * ng + g) * 8 + r];
                const float ws = f16_bits_to_f32(w_scales[n * ng + g]);
                int dot = 0;
                for (int d = 0; d < 8; ++d) {
                    const std::int32_t xw = x_tile[(ti * ng + g) * 64 + r * 8 + d];
                    const std::uint32_t ww = w_packed[(n * ng + g) * 4 + (d / 2)];
                    for (int b = 0; b < 4; ++b) {
                        const int xq = static_cast<std::int8_t>((static_cast<std::uint32_t>(xw) >> (b * 8)) & 0xFFu);
                        const int kk = d * 4 + b;
                        const int wq = static_cast<int>((ww >> ((kk & 7) * 4)) & 0x0Fu) - 8;
                        dot += xq * wq;
                    }
                }
                sum += static_cast<float>(dot) * xs * ws;
            }
            y[m * N + n] = sum;
        }
    }
}

void kernel_linear_q4_w4a8_gate_up_swiglu_f16(const std::uint16_t* x_f16,
                                              const std::uint32_t* w_packed,
                                              const std::uint16_t* w_scales,
                                              std::uint16_t* out_f16,
                                              std::size_t M, std::size_t K, std::size_t ffn_dim) {
    std::vector<float> gu(M * 2 * ffn_dim);
    kernel_linear_q4_w4a8_f16_f32(x_f16, w_packed, w_scales, gu.data(), M, K, 2 * ffn_dim);
    for (std::size_t r = 0; r < M; ++r) {
        const float* g_row = gu.data() + r * 2 * ffn_dim;
        const float* u_row = g_row + ffn_dim;
        std::uint16_t* o_row = out_f16 + r * ffn_dim;
        for (std::size_t d = 0; d < ffn_dim; ++d) {
            const float g = g_row[d];
            const float s = g / (1.0f + std::exp(-g));
            o_row[d] = f32_to_f16_bits(s * u_row[d]);
        }
    }
}

void kernel_embedding_q4_to_f32(const std::int32_t* tokens, const std::uint32_t* packed,
                                const std::uint16_t* scales, float* out,
                                std::size_t seq_len, std::size_t embd_dim, std::size_t vocab_size) {
    const std::size_t num_groups = embd_dim / 32;
    for (std::size_t t = 0; t < seq_len; ++t) {
        std::int32_t tok = tokens[t];
        float* dst = out + t * embd_dim;
        if (tok < 0 || static_cast<std::size_t>(tok) >= vocab_size) {
            std::memset(dst, 0, embd_dim * sizeof(float));
            continue;
        }
        const std::size_t row = static_cast<std::size_t>(tok);
        for (std::size_t g = 0; g < num_groups; ++g) {
            float scale = f16_bits_to_f32(scales[row * num_groups + g]);
            const std::uint32_t* src = packed + (row * num_groups + g) * 4;
            for (int w = 0; w < 4; ++w) {
                std::uint32_t p = src[w];
                for (int k = 0; k < 8; ++k) {
                    int qi = static_cast<int>((p >> (k * 4)) & 0xFu) - 8;
                    dst[g * 32 + w * 8 + k] = static_cast<float>(qi) * scale;
                }
            }
        }
    }
}

void kernel_embedding_q3_to_f32(const std::int32_t* tokens, const std::uint32_t* packed,
                                const std::uint16_t* scales, float* out,
                                std::size_t seq_len, std::size_t embd_dim, std::size_t vocab_size) {
    const std::size_t num_groups = embd_dim / 32;
    for (std::size_t t = 0; t < seq_len; ++t) {
        std::int32_t tok = tokens[t];
        float* dst = out + t * embd_dim;
        if (tok < 0 || static_cast<std::size_t>(tok) >= vocab_size) {
            std::memset(dst, 0, embd_dim * sizeof(float));
            continue;
        }
        const std::size_t row = static_cast<std::size_t>(tok);
        for (std::size_t g = 0; g < num_groups; ++g) {
            float scale = f16_bits_to_f32(scales[row * num_groups + g]);
            std::uint32_t vals[32];
            unpack_q3_group_cpu(packed + (row * num_groups + g) * 3, vals);
            for (int i = 0; i < 32; ++i) {
                dst[g * 32 + i] = static_cast<float>(static_cast<int>(vals[i]) - 4) * scale;
            }
        }
    }
}

void kernel_embedding_fp8_to_f32(const std::int32_t* tokens, const std::uint8_t* weights_fp8,
                                 const float* row_scales, float* out,
                                 std::size_t seq_len, std::size_t embd_dim, std::size_t vocab_size) {
    for (std::size_t t = 0; t < seq_len; ++t) {
        std::int32_t tok = tokens[t];
        float* dst = out + t * embd_dim;
        if (tok < 0 || static_cast<std::size_t>(tok) >= vocab_size) {
            std::memset(dst, 0, embd_dim * sizeof(float));
            continue;
        }
        const std::size_t row = static_cast<std::size_t>(tok);
        float s = row_scales[row];
        const std::uint8_t* src = weights_fp8 + row * embd_dim;
        for (std::size_t d = 0; d < embd_dim; ++d) {
            dst[d] = fp8_e4m3_to_f32_cpu(src[d]) * s;
        }
    }
}

void kernel_linear_q4_gate_up_swiglu_f16(const std::uint16_t* x,
                                         const std::uint32_t* w_packed,
                                         const std::uint16_t* w_scales,
                                         std::uint16_t* out_f16,
                                         std::size_t m,
                                         std::size_t in_features,
                                         std::size_t ffn_dim) {
    std::vector<float> gu(m * 2 * ffn_dim);
    kernel_linear_q4_f16_f32(x, w_packed, w_scales, nullptr, gu.data(), m, in_features, 2 * ffn_dim);
    kernel_swiglu_split_to_f16(gu.data(), out_f16, m, ffn_dim);
}

void kernel_dequant_q3_to_f16(const std::uint32_t* packed, const std::uint16_t* scales,
                              std::uint16_t* out_f16, std::size_t rows, std::size_t cols) {
    std::size_t num_groups = cols / 32;
    for (std::size_t g = 0; g < rows * num_groups; ++g) {
        float scale = f16_bits_to_f32(scales[g]);
        std::uint32_t vals[32];
        unpack_q3_group_cpu(packed + g * 3, vals);
        std::uint16_t* dst = out_f16 + g * 32;
        for (int i = 0; i < 32; ++i) {
            dst[i] = f32_to_f16_bits(static_cast<float>(static_cast<int>(vals[i]) - 4) * scale);
        }
    }
}

void kernel_linear_q3_f16_f32(const std::uint16_t* x, const std::uint32_t* w_packed,
                              const std::uint16_t* w_scales, const float* bias, float* y,
                              std::size_t m, std::size_t in_features, std::size_t out_features) {
    std::vector<std::uint16_t> wf16(out_features * in_features);
    kernel_dequant_q3_to_f16(w_packed, w_scales, wf16.data(), out_features, in_features);
    kernel_linear_xmx_f16_f32(x, wf16.data(), bias, y, m, in_features, out_features);
}

void kernel_dequant_fp8_to_f16(const std::uint8_t* weights_fp8, const float* row_scales,
                               std::uint16_t* out_f16, std::size_t rows, std::size_t cols) {
    for (std::size_t r = 0; r < rows; ++r) {
        float s = row_scales[r];
        for (std::size_t c = 0; c < cols; ++c) {
            out_f16[r * cols + c] = f32_to_f16_bits(fp8_e4m3_to_f32_cpu(weights_fp8[r * cols + c]) * s);
        }
    }
}

void kernel_linear_fp8_f16_f32(const std::uint16_t* x, const std::uint8_t* w_fp8,
                               const float* w_row_scales, const float* bias, float* y,
                               std::size_t m, std::size_t in_features, std::size_t out_features) {
    std::vector<std::uint16_t> wf16(out_features * in_features);
    kernel_dequant_fp8_to_f16(w_fp8, w_row_scales, wf16.data(), out_features, in_features);
    kernel_linear_xmx_f16_f32(x, wf16.data(), bias, y, m, in_features, out_features);
}

void kernel_rope_batched_f32(float* q, float* k, const std::int32_t* positions,
                             std::size_t num_rows, std::size_t n_heads,
                             std::size_t n_kv_heads, std::size_t head_dim,
                             float rope_theta, const float* rope_freqs, bool neox) {
    const std::size_t half = head_dim / 2;
    const std::size_t q_stride = n_heads * head_dim;
    const std::size_t k_stride = n_kv_heads * head_dim;
    for (std::size_t row = 0; row < num_rows; ++row) {
        const float pos = static_cast<float>(positions[row]);
        for (std::size_t i = 0; i < half; ++i) {
            float inv_freq = 1.0f / std::pow(rope_theta, (2.0f * static_cast<float>(i)) / static_cast<float>(head_dim));
            if (rope_freqs) {
                const float ff = rope_freqs[i];
                if (ff != 0.0f) inv_freq /= ff;
            }
            const float theta = pos * inv_freq;
            const float cos_t = std::cos(theta);
            const float sin_t = std::sin(theta);
            const std::size_t i0 = neox ? i : (2u * i);
            const std::size_t i1 = neox ? (i + half) : (2u * i + 1u);
            for (std::size_t h = 0; h < n_heads; ++h) {
                float* qr = q + row * q_stride + h * head_dim;
                const float q0 = qr[i0], q1 = qr[i1];
                qr[i0] = q0 * cos_t - q1 * sin_t;
                qr[i1] = q0 * sin_t + q1 * cos_t;
            }
            for (std::size_t h = 0; h < n_kv_heads; ++h) {
                float* kr = k + row * k_stride + h * head_dim;
                const float k0 = kr[i0], k1 = kr[i1];
                kr[i0] = k0 * cos_t - k1 * sin_t;
                kr[i1] = k0 * sin_t + k1 * cos_t;
            }
        }
    }
}

void kernel_kv_cache_write_f16(const float* k_in, const float* v_in,
                               std::uint16_t* kv_pool_f16,
                               const std::int32_t* slot_pages,
                               const std::int32_t* slot_offsets,
                               std::size_t num_rows, std::size_t layer,
                               std::size_t n_layers, std::size_t page_tokens,
                               std::size_t n_kv_heads, std::size_t head_dim) {
    const std::size_t kv_dim = n_kv_heads * head_dim;
    const std::size_t kv_half_stride = page_tokens * kv_dim;
    const std::size_t layer_stride = 2 * kv_half_stride;
    const std::size_t page_stride = n_layers * layer_stride;
    for (std::size_t row = 0; row < num_rows; ++row) {
        const std::size_t phys_page = static_cast<std::size_t>(slot_pages[row]);
        const std::size_t offset = static_cast<std::size_t>(slot_offsets[row]);
        const std::size_t base = phys_page * page_stride + layer * layer_stride + offset * kv_dim;
        for (std::size_t d = 0; d < kv_dim; ++d) {
            kv_pool_f16[base + d] = f32_to_f16_bits(k_in[row * kv_dim + d]);
            kv_pool_f16[base + kv_half_stride + d] = f32_to_f16_bits(v_in[row * kv_dim + d]);
        }
    }
}

void kernel_paged_attention_f32(const float* q, const std::uint16_t* kv_pool_f16,
                                const std::int32_t* row_seq_ids,
                                const std::int32_t* row_positions,
                                const std::int32_t* block_tables,
                                float* out,
                                std::size_t num_rows, std::size_t max_pages_per_seq,
                                std::size_t layer, std::size_t n_layers,
                                std::size_t page_tokens,
                                std::size_t n_heads, std::size_t n_kv_heads,
                                std::size_t head_dim) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const std::size_t q_stride = n_heads * head_dim;
    const std::size_t kv_dim = n_kv_heads * head_dim;
    const std::size_t kv_half_stride = page_tokens * kv_dim;
    const std::size_t layer_stride = 2 * kv_half_stride;
    const std::size_t page_stride = n_layers * layer_stride;
    const std::size_t gqa_group = n_heads / n_kv_heads;

    for (std::size_t row = 0; row < num_rows; ++row) {
        const std::size_t seq_id = static_cast<std::size_t>(row_seq_ids[row]);
        const std::size_t q_pos = static_cast<std::size_t>(row_positions[row]);
        const std::int32_t* bt = block_tables + seq_id * max_pages_per_seq;
        std::vector<float> scores(q_pos + 1);

        for (std::size_t h = 0; h < n_heads; ++h) {
            const std::size_t kv_h = h / gqa_group;
            const float* q_vec = q + row * q_stride + h * head_dim;
            float max_s = -std::numeric_limits<float>::infinity();

            for (std::size_t k_pos = 0; k_pos <= q_pos; ++k_pos) {
                const std::size_t phys_page = static_cast<std::size_t>(bt[k_pos / page_tokens]);
                const std::size_t in_page = k_pos % page_tokens;
                const std::size_t base = phys_page * page_stride + layer * layer_stride +
                                         in_page * kv_dim + kv_h * head_dim;
                float dot = 0.0f;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    dot += q_vec[d] * f16_bits_to_f32(kv_pool_f16[base + d]);
                }
                float s = dot * scale;
                scores[k_pos] = s;
                if (s > max_s) max_s = s;
            }

            float sum = 0.0f;
            for (std::size_t k_pos = 0; k_pos <= q_pos; ++k_pos) {
                scores[k_pos] = std::exp(scores[k_pos] - max_s);
                sum += scores[k_pos];
            }
            float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
            float* out_vec = out + row * q_stride + h * head_dim;
            for (std::size_t d = 0; d < head_dim; ++d) {
                float acc = 0.0f;
                for (std::size_t k_pos = 0; k_pos <= q_pos; ++k_pos) {
                    const std::size_t phys_page = static_cast<std::size_t>(bt[k_pos / page_tokens]);
                    const std::size_t in_page = k_pos % page_tokens;
                    const std::size_t v_base = phys_page * page_stride + layer * layer_stride +
                                               kv_half_stride + in_page * kv_dim + kv_h * head_dim;
                    acc += scores[k_pos] * f16_bits_to_f32(kv_pool_f16[v_base + d]);
                }
                out_vec[d] = acc * inv;
            }
        }
    }
}

void kernel_rope_qkv_and_kv_write_f16(const float* qkv, float* q_out,
                                      std::uint16_t* kv_pool_f16,
                                      const std::int32_t* positions,
                                      const std::int32_t* slot_pages,
                                      const std::int32_t* slot_offsets,
                                      std::size_t num_rows, std::size_t layer,
                                      std::size_t n_layers, std::size_t page_tokens,
                                      std::size_t n_heads, std::size_t n_kv_heads,
                                      std::size_t head_dim, float rope_theta,
                                      std::uint16_t* q_out_f16,
                                      const float* rope_freqs, bool neox) {
    const std::size_t embd_dim = n_heads * head_dim;
    const std::size_t kv_dim = n_kv_heads * head_dim;
    std::vector<float> k_tmp(num_rows * kv_dim);
    std::vector<float> v_tmp(num_rows * kv_dim);
    kernel_split_qkv_f32(qkv, q_out, k_tmp.data(), v_tmp.data(), num_rows, embd_dim, kv_dim);
    kernel_rope_batched_f32(q_out, k_tmp.data(), positions, num_rows, n_heads, n_kv_heads,
                            head_dim, rope_theta, rope_freqs, neox);
    if (q_out_f16) {
        kernel_f32_to_f16(q_out, q_out_f16, num_rows * embd_dim);
    }
    kernel_kv_cache_write_f16(k_tmp.data(), v_tmp.data(), kv_pool_f16, slot_pages, slot_offsets,
                              num_rows, layer, n_layers, page_tokens, n_kv_heads, head_dim);
}

void kernel_paged_attention_f16_out(const float* q, const std::uint16_t* kv_pool_f16,
                                    const std::int32_t* row_seq_ids,
                                    const std::int32_t* row_positions,
                                    const std::int32_t* block_tables,
                                    std::uint16_t* out_f16,
                                    std::size_t num_rows, std::size_t max_pages_per_seq,
                                    std::size_t layer, std::size_t n_layers,
                                    std::size_t page_tokens,
                                    std::size_t n_heads, std::size_t n_kv_heads,
                                    std::size_t head_dim,
                                    const std::uint16_t* q_f16) {
    (void)q_f16;
    std::vector<float> tmp(num_rows * n_heads * head_dim);
    kernel_paged_attention_f32(q, kv_pool_f16, row_seq_ids, row_positions, block_tables,
                               tmp.data(), num_rows, max_pages_per_seq, layer, n_layers,
                               page_tokens, n_heads, n_kv_heads, head_dim);
    kernel_f32_to_f16(tmp.data(), out_f16, tmp.size());
}

void kernel_rope_qkv_and_kv_write_q8(const float* qkv, float* q_out,
                                     std::uint8_t* kv_code_pool,
                                     std::uint16_t* kv_scale_pool,
                                     const std::int32_t* positions,
                                     const std::int32_t* slot_pages,
                                     const std::int32_t* slot_offsets,
                                     std::size_t num_rows, std::size_t layer,
                                     std::size_t n_layers, std::size_t page_tokens,
                                     std::size_t n_heads, std::size_t n_kv_heads,
                                     std::size_t head_dim, float rope_theta,
                                     std::uint16_t* q_out_f16,
                                     const float* rope_freqs, bool neox) {
    const std::size_t embd_dim = n_heads * head_dim;
    const std::size_t kv_dim = n_kv_heads * head_dim;
    std::vector<float> k_tmp(num_rows * kv_dim);
    std::vector<float> v_tmp(num_rows * kv_dim);
    kernel_split_qkv_f32(qkv, q_out, k_tmp.data(), v_tmp.data(), num_rows, embd_dim, kv_dim);
    kernel_rope_batched_f32(q_out, k_tmp.data(), positions, num_rows, n_heads, n_kv_heads,
                            head_dim, rope_theta, rope_freqs, neox);
    if (q_out_f16) {
        kernel_f32_to_f16(q_out, q_out_f16, num_rows * embd_dim);
    }
    const std::size_t ng = (head_dim + 63) / 64;
    const std::size_t code_half = page_tokens * kv_dim;
    const std::size_t code_layer = 2 * code_half;
    const std::size_t code_page = n_layers * code_layer;
    const std::size_t scale_tok = n_kv_heads * ng;
    const std::size_t scale_half = page_tokens * scale_tok;
    const std::size_t scale_layer = 2 * scale_half;
    const std::size_t scale_page = n_layers * scale_layer;

    for (std::size_t row = 0; row < num_rows; ++row) {
        const std::size_t phys_page = static_cast<std::size_t>(slot_pages[row]);
        const std::size_t offset = static_cast<std::size_t>(slot_offsets[row]);
        const std::size_t cbase = phys_page * code_page + layer * code_layer + offset * kv_dim;
        const std::size_t sbase = phys_page * scale_page + layer * scale_layer + offset * scale_tok;
        for (int is_v = 0; is_v < 2; ++is_v) {
            const float* src = (is_v == 0 ? k_tmp.data() : v_tmp.data()) + row * kv_dim;
            std::uint8_t* cdst = kv_code_pool + cbase + static_cast<std::size_t>(is_v) * code_half;
            std::uint16_t* sdst = kv_scale_pool + sbase + static_cast<std::size_t>(is_v) * scale_half;
            for (std::size_t h = 0; h < n_kv_heads; ++h) {
                const float* hv = src + h * head_dim;
                for (std::size_t g = 0; g < ng; ++g) {
                    const std::size_t d0 = g * 64;
                    const std::size_t d1 = std::min(head_dim, d0 + 64);
                    float amax = 0.0f;
                    for (std::size_t d = d0; d < d1; ++d) {
                        const float av = std::fabs(hv[d]);
                        if (av > amax) amax = av;
                    }
                    const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
                    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
                    sdst[h * ng + g] = f32_to_f16_bits(sc);
                    for (std::size_t d = d0; d < d1; ++d) {
                        const float v = hv[d] * inv;
                        int q = static_cast<int>(v + (v >= 0.0f ? 0.5f : -0.5f));
                        q = q > 127 ? 127 : (q < -127 ? -127 : q);
                        cdst[h * head_dim + d] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
                    }
                }
            }
        }
    }
}

void kernel_paged_attention_q8_f16_out(const float* q,
                                       const std::uint8_t* kv_code_pool,
                                       const std::uint16_t* kv_scale_pool,
                                       const std::int32_t* row_seq_ids,
                                       const std::int32_t* row_positions,
                                       const std::int32_t* block_tables,
                                       std::uint16_t* out_f16,
                                       std::size_t num_rows, std::size_t max_pages_per_seq,
                                       std::size_t layer, std::size_t n_layers,
                                       std::size_t page_tokens,
                                       std::size_t n_heads, std::size_t n_kv_heads,
                                       std::size_t head_dim) {
    const std::size_t ng = (head_dim + 63) / 64;
    const std::size_t q_stride = n_heads * head_dim;
    const std::size_t kv_dim = n_kv_heads * head_dim;
    const std::size_t code_half = page_tokens * kv_dim;
    const std::size_t code_layer = 2 * code_half;
    const std::size_t code_page = n_layers * code_layer;
    const std::size_t scale_tok = n_kv_heads * ng;
    const std::size_t scale_half = page_tokens * scale_tok;
    const std::size_t scale_layer = 2 * scale_half;
    const std::size_t scale_page = n_layers * scale_layer;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const std::size_t gqa_group = n_heads / n_kv_heads;

    for (std::size_t row = 0; row < num_rows; ++row) {
        const std::size_t seq_id = static_cast<std::size_t>(row_seq_ids[row]);
        const std::size_t q_pos = static_cast<std::size_t>(row_positions[row]);
        const std::int32_t* bt = block_tables + seq_id * max_pages_per_seq;
        std::vector<float> scores(q_pos + 1);

        for (std::size_t h = 0; h < n_heads; ++h) {
            const std::size_t kv_h = h / gqa_group;
            const float* qv = q + row * q_stride + h * head_dim;
            float max_s = -std::numeric_limits<float>::infinity();
            for (std::size_t kp = 0; kp <= q_pos; ++kp) {
                const std::size_t phys = static_cast<std::size_t>(bt[kp / page_tokens]);
                const std::size_t off = kp % page_tokens;
                const std::size_t cbase = phys * code_page + layer * code_layer + off * kv_dim + kv_h * head_dim;
                const std::size_t sbase = phys * scale_page + layer * scale_layer + off * scale_tok + kv_h * ng;
                float dot = 0.0f;
                for (std::size_t g = 0; g < ng; ++g) {
                    const float sc = f16_bits_to_f32(kv_scale_pool[sbase + g]);
                    const std::size_t d0 = g * 64;
                    const std::size_t d1 = std::min(head_dim, d0 + 64);
                    float gdot = 0.0f;
                    for (std::size_t d = d0; d < d1; ++d) {
                        const int kq = static_cast<std::int8_t>(kv_code_pool[cbase + d]);
                        gdot += qv[d] * static_cast<float>(kq);
                    }
                    dot += gdot * sc;
                }
                const float s = dot * scale;
                scores[kp] = s;
                if (s > max_s) max_s = s;
            }
            float sum = 0.0f;
            for (std::size_t kp = 0; kp <= q_pos; ++kp) {
                scores[kp] = std::exp(scores[kp] - max_s);
                sum += scores[kp];
            }
            const float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
            float* ov = out_f16 ? nullptr : nullptr;
            (void)ov;
            std::vector<float> acc(head_dim, 0.0f);
            for (std::size_t kp = 0; kp <= q_pos; ++kp) {
                const std::size_t phys = static_cast<std::size_t>(bt[kp / page_tokens]);
                const std::size_t off = kp % page_tokens;
                const std::size_t cbase = phys * code_page + layer * code_layer + code_half + off * kv_dim + kv_h * head_dim;
                const std::size_t sbase = phys * scale_page + layer * scale_layer + scale_half + off * scale_tok + kv_h * ng;
                const float p = scores[kp];
                for (std::size_t g = 0; g < ng; ++g) {
                    const float sc = f16_bits_to_f32(kv_scale_pool[sbase + g]);
                    const std::size_t d0 = g * 64;
                    const std::size_t d1 = std::min(head_dim, d0 + 64);
                    for (std::size_t d = d0; d < d1; ++d) {
                        const int vq = static_cast<std::int8_t>(kv_code_pool[cbase + d]);
                        acc[d] += p * static_cast<float>(vq) * sc;
                    }
                }
            }
            std::uint16_t* od = out_f16 + row * q_stride + h * head_dim;
            for (std::size_t d = 0; d < head_dim; ++d) {
                od[d] = f32_to_f16_bits(acc[d] * inv);
            }
        }
    }
}

void kernel_moe_native_f16(const std::uint16_t* x_f16,
                           const std::uint8_t* slot_base,
                           const std::uint32_t* exp_desc,
                           float* y_f32,
                           std::size_t n_exp, std::size_t embd, std::size_t ffn,
                           std::uint32_t gate_type, std::uint32_t down_type) {
    (void)x_f16; (void)slot_base; (void)exp_desc; (void)y_f32;
    (void)n_exp; (void)embd; (void)ffn; (void)gate_type; (void)down_type;
}

void kernel_gdn_state_update_f32(float* state, const float* q, const float* k, const float* v,
                                 const float* gate, const float* beta, float* out_rows,
                                 std::size_t n_v, std::size_t n_k, std::size_t S,
                                 bool reset_state, const std::int32_t* reset_flag_dev,
                                 float* state_out) {
    (void)state; (void)q; (void)k; (void)v; (void)gate; (void)beta; (void)out_rows;
    (void)n_v; (void)n_k; (void)S; (void)reset_state; (void)reset_flag_dev; (void)state_out;
}

void kernel_gdn_state_update_f16_state(std::uint16_t* state_f16, const float* q, const float* k,
                                       const float* v, const float* gate, const float* beta,
                                       float* out_rows, std::size_t n_v, std::size_t n_k,
                                       std::size_t S, bool reset_state,
                                       const std::int32_t* reset_flag_dev,
                                       std::uint16_t* state_f16_out) {
    (void)state_f16; (void)q; (void)k; (void)v; (void)gate; (void)beta; (void)out_rows;
    (void)n_v; (void)n_k; (void)S; (void)reset_state; (void)reset_flag_dev; (void)state_f16_out;
}

void kernel_gdn_norm_gate_f16(const float* oh, const float* z, const float* norm,
                              std::uint16_t* out_f16, std::size_t n_v, std::size_t S,
                              float eps) {
    (void)oh; (void)z; (void)norm; (void)out_f16; (void)n_v; (void)S; (void)eps;
}

void kernel_hc_down_post_f32(const float* down_out, std::uint16_t* lo_f16, float* inject,
                             int hc, int hc_lr, bool has_inject) {
    (void)down_out; (void)lo_f16; (void)inject; (void)hc; (void)hc_lr; (void)has_inject;
}

void kernel_hc_mix_final_f32(const float* xn, const float* gate, float* mixed, int hc, int embd) {
    (void)xn; (void)gate; (void)mixed; (void)hc; (void)embd;
}
void kernel_hc_mix_final_f32_f16(const float* xn, const float* gate, float* mixed,
                                 std::uint16_t* mixed_f16, int hc, int embd) {
    (void)xn; (void)gate; (void)mixed; (void)mixed_f16; (void)hc; (void)embd;
}
void kernel_hc_broadcast_f32(const float* emb, float* res_hc, int hc, int embd) {
    (void)emb; (void)res_hc; (void)hc; (void)embd;
}
void kernel_hc_broadcast_from_host(const float* host_emb, float* res_hc, int hc, int embd) {
    (void)host_emb; (void)res_hc; (void)hc; (void)embd;
}
void kernel_f32_to_f16_from_host(const float* host_src, std::uint16_t* dev_dst, std::size_t n) {
    (void)host_src; (void)dev_dst; (void)n;
}
void kernel_hc_combine_f32(float* res_hc, const float* block_out, const float* inject,
                           int hc, int embd) {
    (void)res_hc; (void)block_out; (void)inject; (void)hc; (void)embd;
}

void kernel_hc_xn_f32_f16(const float* res_hc, const float* w_norm,
                          float* xn_f32, std::uint16_t* xn_f16,
                          int hc, int embd, float eps) {
    (void)res_hc; (void)w_norm; (void)xn_f32; (void)xn_f16; (void)hc; (void)embd; (void)eps;
}

void kernel_gdn_prep_f32(const float* qkvz, const float* ba, const float* conv_w,
                         float* hist, const float* dt, const float* a,
                         float* qn, float* kn, float* v_conv, float* beta, float* gate,
                         int qkv_dim, int z_dim, int conv_channels, int n_k, int n_v,
                         int S, int d_conv, float eps, bool reset_hist,
                         const std::int32_t* reset_flag_dev, float* hist_out) {
    (void)qkvz; (void)ba; (void)conv_w; (void)hist; (void)dt; (void)a; (void)qn; (void)kn;
    (void)v_conv; (void)beta; (void)gate; (void)qkv_dim; (void)z_dim; (void)conv_channels;
    (void)n_k; (void)n_v; (void)S; (void)d_conv; (void)eps; (void)reset_hist; (void)reset_flag_dev;
    (void)hist_out;
}

void kernel_moe_bmg_q4_f16(const std::uint16_t* x_f16,
                           const std::uint8_t* slot_base,
                           const std::uint32_t* desc,
                           float* y_f32,
                           std::size_t n_exp, std::size_t embd, std::size_t ffn) {
    (void)x_f16; (void)slot_base; (void)desc; (void)y_f32;
    (void)n_exp; (void)embd; (void)ffn;
}

void kernel_moe_shexp_swiglu_f16(const float* gate, const float* up,
                                 std::uint16_t* act_f16, std::size_t n_ff) {
    (void)gate; (void)up; (void)act_f16; (void)n_ff;
}

void kernel_moe_shexp_combine_f32(const float* down, float share, float* out, std::size_t embd) {
    (void)down; (void)share; (void)out; (void)embd;
}

void kernel_add_inplace_f32(float* out, const float* a, std::size_t n) {
    (void)out; (void)a; (void)n;
}

void kernel_moe_combine_f32(const float* routed, const float* shexp_down, float share,
                            float* out, std::size_t embd) {
    (void)routed; (void)shexp_down; (void)share; (void)out; (void)embd;
}

void kernel_moe_combine_share_f32(const float* routed, const float* shexp_down,
                                  const float* x, const float* gate_vec,
                                  float* out, std::size_t embd) {
    (void)routed; (void)shexp_down; (void)x; (void)gate_vec; (void)out; (void)embd;
}

void kernel_hc_xn_wd_q4_f32(const float* res_hc, const float* w_norm,
                            float* xn_f32, const std::uint32_t* wd_packed,
                            const std::uint16_t* wd_scales, float* down_out,
                            int hc, int embd, int n_rows, float eps) {
    (void)res_hc; (void)w_norm; (void)xn_f32; (void)wd_packed; (void)wd_scales;
    (void)down_out; (void)hc; (void)embd; (void)n_rows; (void)eps;
}

void kernel_hc_up_mix_q4_f32(const float* down_out, const float* xn_f32,
                             const std::uint32_t* wu_packed, const std::uint16_t* wu_scales,
                             float* inject, float* mixed, std::uint16_t* mixed_f16,
                             int hc, int embd, int hc_lr, bool has_inject) {
    (void)down_out; (void)xn_f32; (void)wu_packed; (void)wu_scales;
    (void)inject; (void)mixed; (void)mixed_f16; (void)hc; (void)embd; (void)hc_lr; (void)has_inject;
}

void kernel_hc_wd_post_q4_f16(const std::uint16_t* xn_f16,
                              const std::uint32_t* wd_packed,
                              const std::uint16_t* wd_scales,
                              std::uint16_t* lo_f16,
                              float* inject,
                              int hc, int embd, int hc_lr, bool has_inject) {
    (void)xn_f16; (void)wd_packed; (void)wd_scales; (void)lo_f16; (void)inject;
    (void)hc; (void)embd; (void)hc_lr; (void)has_inject;
}

void kernel_hc_wu_mix_q4_f16(const std::uint16_t* lo_f16,
                             const float* xn_f32,
                             const std::uint32_t* wu_packed,
                             const std::uint16_t* wu_scales,
                             float* mixed,
                             std::uint16_t* mixed_f16,
                             int hc, int embd, int hc_lr) {
    (void)lo_f16; (void)xn_f32; (void)wu_packed; (void)wu_scales;
    (void)mixed; (void)mixed_f16; (void)hc; (void)embd; (void)hc_lr;
}

void kernel_moe_combine_share_hc_f32(const float* routed, const float* shexp_down,
                                     const float* x, const float* gate_vec,
                                     float* res_hc, const float* inject,
                                     std::size_t embd, int hc) {
    (void)routed; (void)shexp_down; (void)x; (void)gate_vec;
    (void)res_hc; (void)inject; (void)embd; (void)hc;
}

void kernel_moe_router_topk_desc(const float* logits,
                                 const std::uint32_t* slot_table,
                                 const float* x_f32,
                                 const float* gate_inp,
                                 std::uint32_t* desc_out,
                                 std::uint32_t* out_meta,
                                 std::uint32_t* out_sel_ids,
                                 std::uint32_t* out_miss_ids,
                                 float* out_miss_w,
                                 std::uint64_t vram_arena_base,
                                 std::uint64_t spill_base,
                                 std::uint64_t layer_base_off,
                                 std::uint64_t slot_size,
                                 std::uint64_t spill_slot_size,
                                 std::uint64_t g_off, std::uint64_t g_pb,
                                 std::uint64_t u_off, std::uint64_t u_pb,
                                 std::uint64_t d_off, std::uint64_t d_pb,
                                 std::uint64_t sh_gp, std::uint64_t sh_gs,
                                 std::uint64_t sh_up, std::uint64_t sh_us,
                                 std::uint64_t sh_dp, std::uint64_t sh_ds,
                                 float lam, int prot,
                                 std::uint32_t n_exp, std::uint32_t n_used, int embd,
                                 std::uint32_t* miss_flag_host, std::uint32_t* meta_host_out,
                                 std::uint64_t q3_layer_base_off, std::uint64_t q3_slot_size,
                                 std::uint64_t q3_g_off, std::uint64_t q3_g_pb,
                                 std::uint64_t q3_u_off, std::uint64_t q3_u_pb,
                                 std::uint64_t q3_d_off, std::uint64_t q3_d_pb) {
    (void)logits; (void)slot_table; (void)x_f32; (void)gate_inp; (void)desc_out;
    (void)out_meta; (void)out_sel_ids; (void)out_miss_ids; (void)out_miss_w;
    (void)vram_arena_base; (void)spill_base; (void)layer_base_off;
    (void)slot_size; (void)spill_slot_size;
    (void)g_off; (void)g_pb; (void)u_off; (void)u_pb; (void)d_off; (void)d_pb;
    (void)sh_gp; (void)sh_gs; (void)sh_up; (void)sh_us; (void)sh_dp; (void)sh_ds;
    (void)lam; (void)prot; (void)n_exp; (void)n_used; (void)embd;
    (void)miss_flag_host; (void)meta_host_out;
    (void)q3_layer_base_off; (void)q3_slot_size;
    (void)q3_g_off; (void)q3_g_pb; (void)q3_u_off; (void)q3_u_pb; (void)q3_d_off; (void)q3_d_pb;
}

void kernel_unpack_bmg_q3_slots_to_q4(const std::uint8_t* arena_base,
                                      const std::uint64_t* src_q3_offs_dev,
                                      std::uint8_t* dst_q4_stage,
                                      std::size_t n_slots,
                                      std::size_t q3_g_off, std::size_t q3_g_pb, std::size_t q3_g_sb,
                                      std::size_t q3_u_off, std::size_t q3_u_pb, std::size_t q3_u_sb,
                                      std::size_t q3_d_off, std::size_t q3_d_pb, std::size_t q3_d_sb,
                                      std::size_t q4_slot_size,
                                      std::size_t q4_g_off, std::size_t q4_g_pb,
                                      std::size_t q4_u_off, std::size_t q4_u_pb,
                                      std::size_t q4_d_off, std::size_t q4_d_pb) {
    (void)arena_base; (void)src_q3_offs_dev; (void)dst_q4_stage; (void)n_slots;
    (void)q3_g_off; (void)q3_g_pb; (void)q3_g_sb;
    (void)q3_u_off; (void)q3_u_pb; (void)q3_u_sb;
    (void)q3_d_off; (void)q3_d_pb; (void)q3_d_sb;
    (void)q4_slot_size; (void)q4_g_off; (void)q4_g_pb;
    (void)q4_u_off; (void)q4_u_pb; (void)q4_d_off; (void)q4_d_pb;
}

void kernel_moe_bmg_q4_f16_dyn_hc(const std::uint16_t* x_f16,
                                  const std::uint8_t* slot_base,
                                  const std::uint32_t* desc,
                                  const std::uint32_t* n_exp_dev,
                                  float* res_hc,
                                  const float* inject,
                                  std::size_t max_exp, std::size_t embd, std::size_t ffn,
                                  int hc) {
    (void)x_f16; (void)slot_base; (void)desc; (void)n_exp_dev;
    (void)res_hc; (void)inject; (void)max_exp; (void)embd; (void)ffn; (void)hc;
}

void set_moe_dyn_hc_subprofile_sinks(double* p1_ms_acc, double* p2_ms_acc) {
    (void)p1_ms_acc; (void)p2_ms_acc;
}

void kernel_qsa_prep_norm_f32(const float* idx_kraw, float* idx_raw_cache,
                              const float* idx_q_raw, float* idx_q_norm_out,
                              const float* qgate, float* qnorm_q, float* gate_q,
                              const float* kcur, float* knorm_k,
                              const float* idx_k_norm, const float* idx_q_norm,
                              const float* attn_q_norm, const float* attn_k_norm,
                              float* idx_pool_cache,
                              std::size_t pos, int n_heads, int n_kv, int hd,
                              int idx_h, int idx_dim, int kpool, int rope_dim,
                              float rope_theta, float rms_eps, const std::int64_t* pos_dev,
                              std::size_t idx_raw_ring_tok) {
    (void)idx_kraw; (void)idx_raw_cache; (void)idx_q_raw; (void)idx_q_norm_out;
    (void)qgate; (void)qnorm_q; (void)gate_q; (void)kcur; (void)knorm_k;
    (void)idx_k_norm; (void)idx_q_norm; (void)attn_q_norm; (void)attn_k_norm;
    (void)idx_raw_ring_tok;
    (void)idx_pool_cache; (void)pos; (void)n_heads; (void)n_kv; (void)hd;
    (void)idx_h; (void)idx_dim; (void)kpool; (void)rope_dim; (void)rope_theta; (void)rms_eps;
    (void)pos_dev;
}

void kernel_qsa_index_topk_mask_f32(const float* idx_q_norm, const float* idx_pool_cache,
                                    std::uint8_t* keep_mask_out, float* scores_scratch,
                                    std::size_t pos, std::size_t total_tok,
                                    int idx_h, int idx_dim, int kpool, int top_k,
                                    const std::int64_t* pos_dev) {
    (void)idx_q_norm; (void)idx_pool_cache; (void)keep_mask_out; (void)scores_scratch;
    (void)pos; (void)total_tok; (void)idx_h; (void)idx_dim; (void)kpool; (void)top_k;
    (void)pos_dev;
}

void kernel_ple_post_f32(const float* key, const float* value,
                         float* ple_hist,
                         const float* norm_key, const float* norm_query,
                         const float* norm_conv, const float* conv_w,
                         float* res_hc, float* gated_scratch, float* normed_scratch,
                         int hc, int embd, float eps,
                         int ngram, int kern, int first_token,
                         const std::int32_t* first_tok_dev,
                         float* ple_hist_out) {
    (void)key; (void)value; (void)ple_hist; (void)norm_key; (void)norm_query;
    (void)norm_conv; (void)conv_w; (void)res_hc; (void)gated_scratch; (void)normed_scratch;
    (void)hc; (void)embd; (void)eps; (void)ngram; (void)kern; (void)first_token;
    (void)first_tok_dev; (void)ple_hist_out;
}

void kernel_hc_broadcast_batch_f32(const float* emb, float* res_hc, int M, int hc, int embd) {
    (void)emb; (void)res_hc; (void)M; (void)hc; (void)embd;
}
void kernel_hc_xn_batch_f32_f16(const float* res_hc, const float* w_norm,
                                float* xn_f32, std::uint16_t* xn_f16,
                                int M, int hc, int embd, float eps) {
    (void)res_hc; (void)w_norm; (void)xn_f32; (void)xn_f16; (void)M; (void)hc; (void)embd; (void)eps;
}
void kernel_hc_down_post_batch_f32(const float* down_out, std::uint16_t* lo_f16,
                                   float* inject, int M, int hc, int hc_lr, bool has_inject) {
    (void)down_out; (void)lo_f16; (void)inject; (void)M; (void)hc; (void)hc_lr; (void)has_inject;
}
void kernel_hc_mix_final_batch_f32(const float* xn_f32, const float* gate,
                                   float* mixed, std::uint16_t* mixed_f16,
                                   int M, int hc, int embd) {
    (void)xn_f32; (void)gate; (void)mixed; (void)mixed_f16; (void)M; (void)hc; (void)embd;
}
void kernel_hc_combine_batch_f32(float* res_hc, const float* block_out,
                                 const float* inject, int M, int hc, int embd) {
    (void)res_hc; (void)block_out; (void)inject; (void)M; (void)hc; (void)embd;
}
void kernel_gdn_prep_batch_f32(const float* qkvz, const float* ba, const float* conv_w,
                               const float* hist_in, float* hist_out,
                               const float* dt, const float* a,
                               float* qn, float* kn, float* v_conv,
                               float* beta, float* gate,
                               int M, int qkv_stride, int qkv_dim, int z_dim, int conv_channels,
                               int n_k, int n_v, int S, int d_conv, float eps,
                               bool reset_hist) {
    (void)qkvz; (void)ba; (void)conv_w; (void)hist_in; (void)hist_out; (void)dt; (void)a;
    (void)qn; (void)kn; (void)v_conv; (void)beta; (void)gate;
    (void)M; (void)qkv_stride; (void)qkv_dim; (void)z_dim; (void)conv_channels;
    (void)n_k; (void)n_v; (void)S; (void)d_conv; (void)eps; (void)reset_hist;
}
void kernel_gdn_wy_state_update_f32(float* state, const float* qn, const float* kn,
                                    const float* v_conv, const float* gate, const float* beta,
                                    float* attn_out, int M, int n_v, int n_k, int S,
                                    bool reset_state) {
    (void)state; (void)qn; (void)kn; (void)v_conv; (void)gate; (void)beta;
    (void)attn_out; (void)M; (void)n_v; (void)n_k; (void)S; (void)reset_state;
}
void kernel_gdn_wy_state_update_f16_state(std::uint16_t* state_f16, const float* qn, const float* kn,
                                          const float* v_conv, const float* gate, const float* beta,
                                          float* attn_out, int M, int n_v, int n_k, int S,
                                          bool reset_state) {
    (void)state_f16; (void)qn; (void)kn; (void)v_conv; (void)gate; (void)beta;
    (void)attn_out; (void)M; (void)n_v; (void)n_k; (void)S; (void)reset_state;
}
void kernel_gdn_norm_gate_batch_f16(const float* oh, const float* z_base, int z_stride,
                                    const float* norm, std::uint16_t* out_f16,
                                    int M, int n_v, int S, float eps) {
    (void)oh; (void)z_base; (void)z_stride; (void)norm; (void)out_f16;
    (void)M; (void)n_v; (void)S; (void)eps;
}
void kernel_qsa_copy_idx_raw(const float* idx_kraw, float* idx_raw_cache,
                             int M, std::size_t pos0, int idx_dim,
                             std::size_t idx_raw_ring_tok,
                             const std::int64_t* pos0_dev) {
    (void)idx_kraw; (void)idx_raw_cache; (void)M; (void)pos0; (void)idx_dim;
    (void)idx_raw_ring_tok; (void)pos0_dev;
}
void kernel_qsa_pool_batch_f32(const float* idx_raw_cache, float* idx_pool_cache,
                               const float* idx_k_norm,
                               std::size_t pos0, int M, int idx_dim, int kpool,
                               int rope_dim, float rope_theta, float rms_eps,
                               std::size_t idx_raw_ring_tok,
                               const std::int64_t* pos0_dev) {
    (void)idx_raw_cache; (void)idx_pool_cache; (void)idx_k_norm; (void)pos0; (void)M;
    (void)idx_dim; (void)kpool; (void)rope_dim; (void)rope_theta; (void)rms_eps;
    (void)idx_raw_ring_tok; (void)pos0_dev;
}
void kernel_qsa_norm_rope_batch_f32(const float* idx_q_raw, float* idx_q_norm_out,
                                    const float* qgate, float* qnorm_q, float* gate_q,
                                    const float* kcur, float* knorm_k,
                                    const float* idx_q_norm_w,
                                    const float* attn_q_norm, const float* attn_k_norm,
                                    int M, std::size_t pos0,
                                    int n_heads, int n_kv, int hd,
                                    int idx_h, int idx_dim, int rope_dim,
                                    float rope_theta, float rms_eps,
                                    const std::int64_t* pos0_dev) {
    (void)idx_q_raw; (void)idx_q_norm_out; (void)qgate; (void)qnorm_q; (void)gate_q;
    (void)kcur; (void)knorm_k; (void)idx_q_norm_w; (void)attn_q_norm; (void)attn_k_norm;
    (void)M; (void)pos0; (void)n_heads; (void)n_kv; (void)hd; (void)idx_h; (void)idx_dim;
    (void)rope_dim; (void)rope_theta; (void)rms_eps; (void)pos0_dev;
}
void kernel_qsa_index_topk_mask_batch_f32(const float* idx_q_norm, const float* idx_pool_cache,
                                          std::uint8_t* keep_mask_out, float* scores_scratch,
                                          int M, std::size_t pos0,
                                          std::size_t max_tok, std::size_t max_pool,
                                          int idx_h, int idx_dim, int kpool, int top_k,
                                          const std::int64_t* pos0_dev) {
    (void)idx_q_norm; (void)idx_pool_cache; (void)keep_mask_out; (void)scores_scratch;
    (void)M; (void)pos0; (void)max_tok; (void)max_pool; (void)idx_h; (void)idx_dim;
    (void)kpool; (void)top_k; (void)pos0_dev;
}
void kernel_qsa_attention_batch_f32(float* kcache, float* vcache, std::size_t max_tok,
                                    const float* q_norm, const float* k_new, const float* v_new,
                                    const float* gate_q, const std::uint8_t* keep_mask,
                                    std::uint16_t* out_gated_f16,
                                    int M, std::size_t pos0,
                                    int n_heads, int n_kv, int hd,
                                    const std::int64_t* pos0_dev) {
    (void)kcache; (void)vcache; (void)max_tok; (void)q_norm; (void)k_new; (void)v_new;
    (void)gate_q; (void)keep_mask; (void)out_gated_f16; (void)M; (void)pos0;
    (void)n_heads; (void)n_kv; (void)hd; (void)pos0_dev;
}

void kernel_qsa_attention_batch_q8(std::int8_t* k_code, std::int8_t* v_code,
                                   std::uint16_t* k_scale, std::uint16_t* v_scale,
                                   std::size_t max_tok,
                                   const float* q_norm, const float* k_new, const float* v_new,
                                   const float* gate_q, const std::uint8_t* keep_mask,
                                   std::uint16_t* out_gated_f16,
                                   int M, std::size_t pos0,
                                   int n_heads, int n_kv, int hd,
                                   const std::int64_t* pos0_dev) {
    (void)k_code; (void)v_code; (void)k_scale; (void)v_scale; (void)max_tok;
    (void)q_norm; (void)k_new; (void)v_new; (void)gate_q; (void)keep_mask;
    (void)out_gated_f16; (void)M; (void)pos0; (void)n_heads; (void)n_kv; (void)hd; (void)pos0_dev;
}

void kernel_qsa_attention_step_q8(std::int8_t* k_code, std::int8_t* v_code,
                                  std::uint16_t* k_scale, std::uint16_t* v_scale,
                                  std::size_t max_tok,
                                  const float* q_norm, const float* k_new, const float* v_new,
                                  const float* gate_q, const std::uint8_t* keep_mask,
                                  float* out_gated, std::size_t pos,
                                  std::size_t n_heads, std::size_t n_kv, std::size_t hd,
                                  std::uint16_t* out_gated_f16, const std::int64_t* pos_dev) {
    (void)k_code; (void)v_code; (void)k_scale; (void)v_scale; (void)max_tok;
    (void)q_norm; (void)k_new; (void)v_new; (void)gate_q; (void)keep_mask;
    (void)out_gated; (void)pos; (void)n_heads; (void)n_kv; (void)hd;
    (void)out_gated_f16; (void)pos_dev;
}
void kernel_ple_post_batch_f32(const float* key, const float* value,
                               const float* hist_in, float* hist_out,
                               const float* norm_key, const float* norm_query,
                               const float* norm_conv, const float* conv_w,
                               float* res_hc, float* gated_scratch, float* normed_scratch,
                               int M, int hc, int embd, float eps, int ngram, int kern,
                               bool reset_hist) {
    (void)key; (void)value; (void)hist_in; (void)hist_out; (void)norm_key; (void)norm_query;
    (void)norm_conv; (void)conv_w; (void)res_hc; (void)gated_scratch; (void)normed_scratch;
    (void)M; (void)hc; (void)embd; (void)eps; (void)ngram; (void)kern; (void)reset_hist;
}
void kernel_swiglu_f32_to_f16(const float* gate, const float* up, std::uint16_t* out_f16, std::size_t n) {
    (void)gate; (void)up; (void)out_f16; (void)n;
}
void kernel_moe_shexp_share_batch_f32(const float* x_f32, const float* gate_inp,
                                      float* share, int M, int embd) {
    (void)x_f32; (void)gate_inp; (void)share; (void)M; (void)embd;
}
void kernel_moe_router_batch_f32(const float* logits, const std::uint32_t* slot_table,
                                 float lam, int prot,
                                 std::uint32_t* out_ids, float* out_w,
                                 int M, int n_exp, int n_used) {
    (void)logits; (void)slot_table; (void)lam; (void)prot; (void)out_ids; (void)out_w;
    (void)M; (void)n_exp; (void)n_used;
}
void kernel_moe_gather_pad_f16(const std::uint16_t* x_f16, const std::int32_t* grp_tok_ids,
                               std::uint16_t* dst_f16, int n_pad_rows, int embd) {
    (void)x_f16; (void)grp_tok_ids; (void)dst_f16; (void)n_pad_rows; (void)embd;
}
void kernel_moe_grouped_gate_up_swiglu_f16(const std::int32_t* x_q8_tile,
                                           const float* x_q8_scales,
                                           const std::uint32_t* grp_desc,
                                           const std::int32_t* grp_tok_ids,
                                           const std::uint32_t* tile_to_grp,
                                           std::uint16_t* act_f16,
                                           int total_tiles, int embd, int ffn) {
    (void)x_q8_tile; (void)x_q8_scales; (void)grp_desc; (void)grp_tok_ids;
    (void)tile_to_grp; (void)act_f16; (void)total_tiles; (void)embd; (void)ffn;
}
void kernel_moe_grouped_down_f32(const std::int32_t* act_q8_tile,
                                 const float* act_q8_scales,
                                 const std::uint32_t* grp_desc,
                                 const std::int32_t* grp_tok_ids,
                                 const std::uint32_t* tile_to_grp,
                                 float* down_rows,
                                 int total_tiles, int embd, int ffn) {
    (void)act_q8_tile; (void)act_q8_scales; (void)grp_desc; (void)grp_tok_ids;
    (void)tile_to_grp; (void)down_rows; (void)total_tiles; (void)embd; (void)ffn;
}
void kernel_moe_grouped_tail_gemv_f16(const std::uint16_t* x_f16,
                                      const std::uint32_t* grp_desc,
                                      const std::uint32_t* tail_meta,
                                      std::uint16_t* act_f16,
                                      float* down_rows,
                                      int n_items, int embd, int ffn) {
    (void)x_f16; (void)grp_desc; (void)tail_meta; (void)act_f16; (void)down_rows;
    (void)n_items; (void)embd; (void)ffn;
}
void kernel_moe_down_reduce_f32(const float* down_rows, const std::int32_t* tok_slot_rows,
                                const float* sel_w, float* moe_out,
                                int M, int n_used, int embd) {
    (void)down_rows; (void)tok_slot_rows; (void)sel_w; (void)moe_out;
    (void)M; (void)n_used; (void)embd;
}
void kernel_moe_scatter_weighted_f32(const float* down_f32, const std::int32_t* tok_ids,
                                     const float* tok_w, float* moe_out,
                                     int n_rows, int embd) {
    (void)down_f32; (void)tok_ids; (void)tok_w; (void)moe_out; (void)n_rows; (void)embd;
}
void kernel_moe_chunk_combine_hc_f32(const float* moe_out, const float* sh_down,
                                     const float* share, const float* inject,
                                     float* res_hc, int M, int hc, int embd) {
    (void)moe_out; (void)sh_down; (void)share; (void)inject; (void)res_hc; (void)M; (void)hc; (void)embd;
}
void kernel_cast_f32_to_f16(const float* src, std::uint16_t* dst, std::size_t n) {
    (void)src; (void)dst; (void)n;
}
void kernel_cast_f16_to_f32(const std::uint16_t* src, float* dst, std::size_t n) {
    (void)src; (void)dst; (void)n;
}

void kernel_qsa_attention_step_f32(float* kcache, float* vcache, std::size_t max_tok,
                                   const float* q_norm, const float* k_new, const float* v_new,
                                   const float* gate_q, const std::uint8_t* keep_mask,
                                   float* out_gated, std::size_t pos,
                                   std::size_t n_heads, std::size_t n_kv, std::size_t hd,
                                   std::uint16_t* out_gated_f16, const std::int64_t* pos_dev) {
    (void)kcache; (void)vcache; (void)max_tok; (void)q_norm; (void)k_new; (void)v_new;
    (void)gate_q; (void)keep_mask; (void)out_gated; (void)pos;
    (void)n_heads; (void)n_kv; (void)hd; (void)out_gated_f16; (void)pos_dev;
}

void kernel_mtp_eh_input_f32_f16(const float* tok_embd,
                                 const float* h_in,
                                 const float* w_enorm,
                                 const float* w_hnorm,
                                 std::uint16_t* eh_out_f16,
                                 int M, int hc, int embd, float eps) {
    (void)tok_embd; (void)h_in; (void)w_enorm; (void)w_hnorm; (void)eh_out_f16;
    (void)M; (void)hc; (void)embd; (void)eps;
}

void kernel_argmax_f32_batch(const float* logits, std::int32_t* out_ids_dev,
                             int M, std::size_t vocab) {
    (void)logits; (void)out_ids_dev; (void)M; (void)vocab;
}

void kernel_moe_router_topk_verify_desc(const float* logits,
                                        const std::uint32_t* slot_table,
                                        const float* x_f32,
                                        const float* gate_inp,
                                        std::uint32_t* desc_out,
                                        std::uint32_t* exp_tok_mask,
                                        float* exp_tok_w,
                                        std::uint32_t* out_meta_dev,
                                        std::uint32_t* out_sel_ids,
                                        std::uint32_t* out_miss_tok,
                                        std::uint32_t* out_miss_ids,
                                        float* out_miss_w,
                                        std::uint64_t vram_arena_base,
                                        std::uint64_t spill_base,
                                        std::uint64_t layer_base_off,
                                        std::uint64_t slot_size,
                                        std::uint64_t spill_slot_size,
                                        std::uint64_t g_off, std::uint64_t g_pb,
                                        std::uint64_t u_off, std::uint64_t u_pb,
                                        std::uint64_t d_off, std::uint64_t d_pb,
                                        std::uint64_t sh_gp, std::uint64_t sh_gs,
                                        std::uint64_t sh_up, std::uint64_t sh_us,
                                        std::uint64_t sh_dp, std::uint64_t sh_ds,
                                        float lam, int prot,
                                        int M, std::uint32_t n_exp, std::uint32_t n_used, int embd,
                                        std::uint32_t* miss_flag_host,
                                        std::uint32_t* meta_host_out,
                                        std::uint64_t q3_layer_base_off,
                                        std::uint64_t q3_slot_size,
                                        std::uint64_t q3_g_off, std::uint64_t q3_g_pb,
                                        std::uint64_t q3_u_off, std::uint64_t q3_u_pb,
                                        std::uint64_t q3_d_off, std::uint64_t q3_d_pb) {
    (void)logits; (void)slot_table; (void)x_f32; (void)gate_inp;
    (void)desc_out; (void)exp_tok_mask; (void)exp_tok_w; (void)out_meta_dev;
    (void)out_sel_ids; (void)out_miss_tok; (void)out_miss_ids; (void)out_miss_w;
    (void)vram_arena_base; (void)spill_base; (void)layer_base_off; (void)slot_size; (void)spill_slot_size;
    (void)g_off; (void)g_pb; (void)u_off; (void)u_pb; (void)d_off; (void)d_pb;
    (void)sh_gp; (void)sh_gs; (void)sh_up; (void)sh_us; (void)sh_dp; (void)sh_ds;
    (void)lam; (void)prot; (void)M; (void)n_exp; (void)n_used; (void)embd;
    (void)miss_flag_host; (void)meta_host_out;
    (void)q3_layer_base_off; (void)q3_slot_size;
    (void)q3_g_off; (void)q3_g_pb; (void)q3_u_off; (void)q3_u_pb; (void)q3_d_off; (void)q3_d_pb;
}

void kernel_moe_verify_batch_hc_f16(const std::uint16_t* x_f16,
                                    const std::uint32_t* desc,
                                    const std::uint32_t* exp_tok_mask,
                                    const float* exp_tok_w,
                                    const std::uint32_t* n_exp_dev,
                                    float* res_hc,
                                    const float* inject,
                                    int M, std::size_t max_exp,
                                    std::size_t embd, std::size_t ffn, int hc) {
    (void)x_f16; (void)desc; (void)exp_tok_mask; (void)exp_tok_w; (void)n_exp_dev;
    (void)res_hc; (void)inject; (void)M; (void)max_exp; (void)embd; (void)ffn; (void)hc;
}

void kernel_exl3_wpack_dequant_batch_f16(const std::uint32_t* ex_ids,
                                         std::uint64_t layer_base, std::uint64_t slot_bytes,
                                         std::uint64_t proj_off,
                                         std::uint16_t* w_fp16,
                                         std::size_t n_ex, std::size_t K, std::size_t N) {
    (void)ex_ids; (void)layer_base; (void)slot_bytes; (void)proj_off;
    (void)w_fp16; (void)n_ex; (void)K; (void)N;
}

void kernel_grouped_xmx_f16_f32(const std::uint16_t* x_rot,
                                const std::uint16_t* w_fp16,
                                const std::uint32_t* strip_desc,
                                const std::uint32_t* tile_map,
                                float* y_out,
                                std::size_t total_m_tiles, std::size_t K, std::size_t N) {
    (void)x_rot; (void)w_fp16; (void)strip_desc; (void)tile_map;
    (void)y_out; (void)total_m_tiles; (void)K; (void)N;
}

void kernel_exl3_strip_post_f16(const float* d_rows,
                                 const std::int32_t* row_ex,
                                 std::uint64_t layer_base, std::uint64_t slot_bytes,
                                 std::uint64_t gu_proj_bytes, std::uint64_t d_tr_bytes,
                                 std::uint16_t* out_rows_f16,
                                 std::size_t n_rows, std::size_t embd, std::size_t ffn) {
    (void)d_rows; (void)row_ex; (void)layer_base; (void)slot_bytes;
    (void)gu_proj_bytes; (void)d_tr_bytes; (void)out_rows_f16;
    (void)n_rows; (void)embd; (void)ffn;
}

void kernel_exl3_full_reduce_hc_f32(const std::uint16_t* d_all_f16,
                                    const std::int32_t* tok_slot_rows,
                                    const float* sel_w,
                                    const float* out_init,
                                    const float* inject,
                                    float* res_hc,
                                    int N, int n_used, std::size_t embd, int hc) {
    (void)d_all_f16; (void)tok_slot_rows; (void)sel_w; (void)out_init;
    (void)inject; (void)res_hc; (void)N; (void)n_used; (void)embd; (void)hc;
}

void kernel_exl3_pref_xrot_asum_f16(const std::uint16_t* x_f16,
                                    const std::int32_t* row_tok, const std::int32_t* row_ex,
                                    std::uint64_t layer_base, std::uint64_t slot_bytes,
                                    std::uint64_t gu_proj_bytes, std::uint64_t gu_tr_bytes,
                                    std::uint16_t* x_rot_g, std::uint16_t* x_rot_u,
                                    float* asum_g, float* asum_u,
                                    std::size_t n_rows, std::size_t embd) {
    (void)x_f16; (void)row_tok; (void)row_ex; (void)layer_base; (void)slot_bytes;
    (void)gu_proj_bytes; (void)gu_tr_bytes; (void)x_rot_g; (void)x_rot_u;
    (void)asum_g; (void)asum_u; (void)n_rows; (void)embd;
}

void kernel_exl3_pref_swiglu_dprep_asum_f16(const float* yg, const float* yu,
                                            const std::int32_t* row_ex,
                                            std::uint64_t layer_base, std::uint64_t slot_bytes,
                                            std::uint64_t gu_proj_bytes, std::uint64_t gu_tr_bytes,
                                            std::uint64_t d_tr_bytes,
                                            std::uint16_t* a_rot_d, float* asum_d,
                                            std::size_t n_rows, std::size_t embd, std::size_t ffn) {
    (void)yg; (void)yu; (void)row_ex; (void)layer_base; (void)slot_bytes;
    (void)gu_proj_bytes; (void)gu_tr_bytes; (void)d_tr_bytes; (void)a_rot_d;
    (void)asum_d; (void)n_rows; (void)embd; (void)ffn;
}

void kernel_exl3_pref_gu_fused32_wpack_f32(const std::uint32_t* blocks,
                                           const std::uint16_t* x_rot_g, const std::uint16_t* x_rot_u,
                                           const float* asum_g, const float* asum_u,
                                           std::uint64_t layer_base, std::uint64_t slot_bytes,
                                           std::uint64_t gu_proj_bytes,
                                           float* yg, float* yu,
                                           std::size_t n_blocks, std::size_t embd, std::size_t ffn) {
    (void)blocks; (void)x_rot_g; (void)x_rot_u; (void)asum_g; (void)asum_u;
    (void)layer_base; (void)slot_bytes; (void)gu_proj_bytes; (void)yg; (void)yu;
    (void)n_blocks; (void)embd; (void)ffn;
}

void kernel_exl3_pref_down_fused32_wpack_f32(const std::uint32_t* blocks,
                                             const std::uint16_t* a_rot_d,
                                             const float* asum_d,
                                             std::uint64_t layer_base, std::uint64_t slot_bytes,
                                             std::uint64_t gu_proj_bytes,
                                             float* d_rows,
                                             std::size_t n_blocks, std::size_t ffn, std::size_t embd) {
    (void)blocks; (void)a_rot_d; (void)asum_d; (void)layer_base; (void)slot_bytes;
    (void)gu_proj_bytes; (void)d_rows; (void)n_blocks; (void)ffn; (void)embd;
}

void kernel_qsa_prep_norm_pool_f16(const float* idx_kraw, float* idx_raw_cache,
                                   const float* idx_q_raw, float* idx_q_norm_out,
                                   const float* qgate, float* qnorm_q, float* gate_q,
                                   const float* kcur, float* knorm_k,
                                   const float* idx_k_norm, const float* idx_q_norm_w,
                                   const float* attn_q_norm, const float* attn_k_norm,
                                   std::uint16_t* idx_pool_cache_f16,
                                   std::size_t pos, int n_heads, int n_kv, int hd,
                                   int idx_h, int idx_dim, int kpool, int rope_dim,
                                   float rope_theta, float rms_eps, const std::int64_t* pos_dev,
                                   std::size_t idx_raw_ring_tok) {
    (void)idx_kraw; (void)idx_raw_cache; (void)idx_q_raw; (void)idx_q_norm_out;
    (void)qgate; (void)qnorm_q; (void)gate_q; (void)kcur; (void)knorm_k;
    (void)idx_k_norm; (void)idx_q_norm_w; (void)attn_q_norm; (void)attn_k_norm;
    (void)idx_pool_cache_f16; (void)pos; (void)n_heads; (void)n_kv; (void)hd;
    (void)idx_h; (void)idx_dim; (void)kpool; (void)rope_dim; (void)rope_theta;
    (void)rms_eps; (void)pos_dev; (void)idx_raw_ring_tok;
}

void kernel_qsa_pool_batch_pool_f16(const float* idx_raw_cache, std::uint16_t* idx_pool_cache_f16,
                                    const float* idx_k_norm,
                                    std::size_t pos0, int M, int idx_dim, int kpool,
                                    int rope_dim, float rope_theta, float rms_eps,
                                    std::size_t idx_raw_ring_tok,
                                    const std::int64_t* pos0_dev) {
    (void)idx_raw_cache; (void)idx_pool_cache_f16; (void)idx_k_norm;
    (void)pos0; (void)M; (void)idx_dim; (void)kpool; (void)rope_dim;
    (void)rope_theta; (void)rms_eps; (void)idx_raw_ring_tok; (void)pos0_dev;
}

void kernel_qsa_index_topk_list_ex(const float* idx_q_norm,
                                   const void* idx_pool_cache, bool idx_pool_fp16,
                                   std::int32_t* sel_groups_out, float* scores_scratch,
                                   int M, std::size_t pos0, std::size_t max_pool,
                                   int idx_h, int idx_dim, int kpool, int top_k,
                                   int n_top_cap, const std::int64_t* pos0_dev) {
    (void)idx_q_norm; (void)idx_pool_cache; (void)idx_pool_fp16;
    (void)sel_groups_out; (void)scores_scratch; (void)M; (void)pos0;
    (void)max_pool; (void)idx_h; (void)idx_dim; (void)kpool; (void)top_k;
    (void)n_top_cap; (void)pos0_dev;
}

void kernel_qsa_attention_sparse_list_flash_q8(std::int8_t* k_code, std::int8_t* v_code,
                                               std::uint16_t* k_scale, std::uint16_t* v_scale,
                                               std::size_t max_tok,
                                               const float* q_norm, const float* k_new, const float* v_new,
                                               const float* gate_q,
                                               const std::int32_t* sel_groups,
                                               std::uint16_t* out_gated_f16,
                                               int M, std::size_t pos0,
                                               int n_heads, int n_kv, int hd,
                                               int kpool, int n_top_cap,
                                               const std::int64_t* pos0_dev) {
    (void)k_code; (void)v_code; (void)k_scale; (void)v_scale; (void)max_tok;
    (void)q_norm; (void)k_new; (void)v_new; (void)gate_q; (void)sel_groups;
    (void)out_gated_f16; (void)M; (void)pos0; (void)n_heads; (void)n_kv; (void)hd;
    (void)kpool; (void)n_top_cap; (void)pos0_dev;
}

void kernel_qsa_attention_sparse_list_tile8_q8(std::int8_t* k_code, std::int8_t* v_code,
                                               std::uint16_t* k_scale, std::uint16_t* v_scale,
                                               std::size_t max_tok,
                                               const float* q_norm, const float* k_new, const float* v_new,
                                               const float* gate_q,
                                               const std::int32_t* sel_groups,
                                               std::uint16_t* out_gated_f16,
                                               int M, std::size_t pos0,
                                               int n_heads, int n_kv, int hd,
                                               int kpool, int n_top_cap,
                                               std::size_t max_pool) {
    (void)k_code; (void)v_code; (void)k_scale; (void)v_scale; (void)max_tok;
    (void)q_norm; (void)k_new; (void)v_new; (void)gate_q; (void)sel_groups;
    (void)out_gated_f16; (void)M; (void)pos0; (void)n_heads; (void)n_kv; (void)hd;
    (void)kpool; (void)n_top_cap; (void)max_pool;
}

void kernel_qsa_list_to_mask(const std::int32_t* sel_groups, std::uint8_t* keep_mask_out,
                             int M, std::size_t pos0, std::size_t max_tok,
                             int kpool, int n_top_cap) {
    (void)sel_groups; (void)keep_mask_out; (void)M; (void)pos0;
    (void)max_tok; (void)kpool; (void)n_top_cap;
}

void kernel_linear_q4_w4a8_top64_f16(const std::uint16_t* x_f16,
                                     const std::uint32_t* w_packed,
                                     const std::uint16_t* w_scales,
                                     float* logits_tmp,
                                     float* out_vals,
                                     std::int32_t* out_ids,
                                     std::size_t M, std::size_t K, std::size_t N) {
    (void)x_f16; (void)w_packed; (void)w_scales; (void)logits_tmp;
    (void)out_vals; (void)out_ids; (void)M; (void)K; (void)N;
}

} // namespace battlemage

#endif // BATTLEMAGE_USE_SYCL
