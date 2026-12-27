#include "cpu_kernels.h"

#include "quant.h"
#include <cmath>
#include <cstring>
#include <iostream>
#include <algorithm>

namespace battlemage {

void CPUKernels::matmul_f32(const float* a, const float* b, float* c,
                            std::size_t m, std::size_t n, std::size_t k) {
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (std::size_t p = 0; p < k; ++p) {
                sum += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = sum;
        }
    }
}

void CPUKernels::linear_f32(const float* x, const float* w, const float* b, float* y,
                            std::size_t in_features, std::size_t out_features) {
    // x: [in_features], w: [out_features, in_features], b: [out_features]
    for (std::size_t o = 0; o < out_features; ++o) {
        float sum = b ? b[o] : 0.0f;
        for (std::size_t i = 0; i < in_features; ++i) {
            sum += x[i] * w[o * in_features + i];
        }
        y[o] = sum;
    }
}

void CPUKernels::rms_norm_f32(const float* x, float* y, const float* weight,
                              std::size_t n, float eps) {
    float sum_sq = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        sum_sq += x[i] * x[i];
    }
    float mean_sq = sum_sq / static_cast<float>(n);
    float scale = 1.0f / std::sqrt(mean_sq + eps);
    for (std::size_t i = 0; i < n; ++i) {
        y[i] = x[i] * scale * (weight ? weight[i] : 1.0f);
    }
}

void CPUKernels::silu_f32(const float* x, float* y, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        float sig = 1.0f / (1.0f + std::exp(-x[i]));
        y[i] = x[i] * sig;
    }
}

void CPUKernels::rope_f32(float* q, float* k, std::size_t head_dim,
                          std::size_t seq_len, std::size_t head_idx) {
    (void)head_idx;
    // Simplified RoPE: rotate pairs (i, i + head_dim/2)
    std::size_t half = head_dim / 2;
    for (std::size_t pos = 0; pos < seq_len; ++pos) {
        for (std::size_t i = 0; i < half; ++i) {
            float theta = static_cast<float>(pos) / std::pow(10000.0f, 2.0f * i / head_dim);
            float cos_t = std::cos(theta);
            float sin_t = std::sin(theta);

            std::size_t q_idx = pos * head_dim + i;
            std::size_t q_idx2 = pos * head_dim + i + half;
            float q0 = q[q_idx];
            float q1 = q[q_idx2];
            q[q_idx] = q0 * cos_t - q1 * sin_t;
            q[q_idx2] = q0 * sin_t + q1 * cos_t;

            std::size_t k_idx = pos * head_dim + i;
            std::size_t k_idx2 = pos * head_dim + i + half;
            float k0 = k[k_idx];
            float k1 = k[k_idx2];
            k[k_idx] = k0 * cos_t - k1 * sin_t;
            k[k_idx2] = k0 * sin_t + k1 * cos_t;
        }
    }
}

void CPUKernels::softmax_f32(float* y, std::size_t rows, std::size_t n) {
    for (std::size_t r = 0; r < rows; ++r) {
        float* row = y + r * n;
        float max_val = row[0];
        for (std::size_t i = 1; i < n; ++i) {
            if (row[i] > max_val) max_val = row[i];
        }
        float sum = 0.0f;
        for (std::size_t i = 0; i < n; ++i) {
            row[i] = std::exp(row[i] - max_val);
            sum += row[i];
        }
        for (std::size_t i = 0; i < n; ++i) {
            row[i] /= sum;
        }
    }
}

void CPUKernels::attention_f32(const float* q, const float* k, const float* v, float* out,
                               std::size_t seq_len, std::size_t head_dim) {
    // q, k, v: [seq_len, head_dim]
    // out: [seq_len, head_dim]
    float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<float> scores(seq_len * seq_len);
    for (std::size_t i = 0; i < seq_len; ++i) {
        for (std::size_t j = 0; j < seq_len; ++j) {
            float sum = 0.0f;
            for (std::size_t d = 0; d < head_dim; ++d) {
                sum += q[i * head_dim + d] * k[j * head_dim + d];
            }
            scores[i * seq_len + j] = sum * scale;
        }
    }

    // Softmax over rows
    for (std::size_t i = 0; i < seq_len; ++i) {
        float* row = scores.data() + i * seq_len;
        float max_val = row[0];
        for (std::size_t j = 1; j < seq_len; ++j) {
            if (row[j] > max_val) max_val = row[j];
        }
        float sum = 0.0f;
        for (std::size_t j = 0; j < seq_len; ++j) {
            row[j] = std::exp(row[j] - max_val);
            sum += row[j];
        }
        for (std::size_t j = 0; j < seq_len; ++j) {
            row[j] /= sum;
        }
    }

    // out = scores @ v
    for (std::size_t i = 0; i < seq_len; ++i) {
        for (std::size_t d = 0; d < head_dim; ++d) {
            float sum = 0.0f;
            for (std::size_t j = 0; j < seq_len; ++j) {
                sum += scores[i * seq_len + j] * v[j * head_dim + d];
            }
            out[i * head_dim + d] = sum;
        }
    }
}

// ----- Model -----

bool Model::load_from_gguf(const std::string& path) {
    battlemage::GGUFReader reader;
    if (!reader.load(path)) {
        std::cerr << "Model: failed to load GGUF " << path << "\n";
        return false;
    }

    const auto& meta = reader.meta();

    // Parse metadata for architecture info
    for (const auto& kv : meta.kv) {
        if (kv.key == "llama.context_length") ctx_len_ = kv.int_value;
        if (kv.key == "llama.embedding_length") embedding_dim_ = kv.int_value;
        if (kv.key == "llama.block_count") n_layers_ = kv.int_value;
        if (kv.key == "llama.attention.head_count") n_heads_ = kv.int_value;
        if (kv.key == "llama.attention.head_count_kv") n_kv_heads_ = kv.int_value;
    }

    std::cout << "Model: ctx_len=" << ctx_len_
              << " emb_dim=" << embedding_dim_
              << " layers=" << n_layers_
              << " heads=" << n_heads_
              << " kv_heads=" << n_kv_heads_ << "\n";

    // Load all tensors
    for (std::size_t i = 0; i < meta.tensors.size(); ++i) {
        const auto& ti = meta.tensors[i];
        Tensor t;
        if (!reader.load_tensor_data(i, t)) {
            std::cerr << "Model: failed to load tensor " << ti.name << "\n";
            continue;
        }

        // Dequantize quantized types to F32 for CPU inference
        if (ti.type != GGMLType::F32 && ti.type != GGMLType::F16 &&
            ti.type != GGMLType::BF16) {
            Tensor dequantized;
            // The raw quantized bytes are in t.data() as I8
            const std::uint8_t* raw = static_cast<const std::uint8_t*>(t.data());
            if (!dequantize_tensor(ti, raw, dequantized)) {
                std::cerr << "Model: failed to dequantize tensor " << ti.name << "\n";
                continue;
            }
            t = std::move(dequantized);
        }

        tensors_[ti.name] = std::move(t);
    }

    std::cout << "Model: loaded " << tensors_.size() << " tensors\n";
    return true;
}

Tensor* Model::get_tensor(const std::string& name) {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) return nullptr;
    return &it->second;
}

const Tensor* Model::get_tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) return nullptr;
    return &it->second;
}

} // namespace battlemage
