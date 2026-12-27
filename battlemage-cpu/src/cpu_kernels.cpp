#include "cpu_kernels.h"

#include "quant.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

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

void CPUKernels::rope_strided_f32(float* q, float* k, std::size_t seq_len,
                                  std::size_t n_heads, std::size_t n_kv_heads,
                                  std::size_t head_dim, std::size_t pos_offset,
                                  float rope_theta, const float* rope_freqs,
                                  bool neox) {
    const std::size_t half = head_dim / 2;
    const std::size_t q_stride = n_heads * head_dim;
    const std::size_t k_stride = n_kv_heads * head_dim;
    for (std::size_t pos = 0; pos < seq_len; ++pos) {
        const float p = static_cast<float>(pos_offset + pos);
        for (std::size_t i = 0; i < half; ++i) {
            float inv_freq = 1.0f / std::pow(rope_theta, (2.0f * static_cast<float>(i)) / static_cast<float>(head_dim));
            if (rope_freqs) {
                const float ff = rope_freqs[i];
                if (ff != 0.0f) inv_freq /= ff;
            }
            const float theta = p * inv_freq;
            const float cos_t = std::cos(theta);
            const float sin_t = std::sin(theta);
            const std::size_t i0 = neox ? i : (2u * i);
            const std::size_t i1 = neox ? (i + half) : (2u * i + 1u);

            for (std::size_t h = 0; h < n_heads; ++h) {
                float* qr = q + pos * q_stride + h * head_dim;
                const float q0 = qr[i0];
                const float q1 = qr[i1];
                qr[i0] = q0 * cos_t - q1 * sin_t;
                qr[i1] = q0 * sin_t + q1 * cos_t;
            }
            for (std::size_t h = 0; h < n_kv_heads; ++h) {
                float* kr = k + pos * k_stride + h * head_dim;
                const float k0 = kr[i0];
                const float k1 = kr[i1];
                kr[i0] = k0 * cos_t - k1 * sin_t;
                kr[i1] = k0 * sin_t + k1 * cos_t;
            }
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
    // Causal scaled dot-product attention
    // q, k, v, out: [seq_len, head_dim]
    float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<float> scores(seq_len);
    for (std::size_t i = 0; i < seq_len; ++i) {
        float max_val = -std::numeric_limits<float>::infinity();
        for (std::size_t j = 0; j <= i; ++j) {
            float sum = 0.0f;
            for (std::size_t d = 0; d < head_dim; ++d) {
                sum += q[i * head_dim + d] * k[j * head_dim + d];
            }
            float s = sum * scale;
            scores[j] = s;
            if (s > max_val) max_val = s;
        }

        float sum = 0.0f;
        for (std::size_t j = 0; j <= i; ++j) {
            scores[j] = std::exp(scores[j] - max_val);
            sum += scores[j];
        }
        float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

        for (std::size_t d = 0; d < head_dim; ++d) {
            float acc = 0.0f;
            for (std::size_t j = 0; j <= i; ++j) {
                acc += scores[j] * v[j * head_dim + d];
            }
            out[i * head_dim + d] = acc * inv_sum;
        }
    }
}

// ----- Model -----

Model::Model() = default;
Model::~Model() = default;

bool Model::load_from_gguf(const std::string& path) {
    reader_ = std::make_unique<GGUFReader>();
    if (!reader_->load(path)) {
        std::cerr << "Model: failed to load GGUF " << path << "\n";
        reader_.reset();
        return false;
    }

    const auto& meta = reader_->meta();

    // Parse metadata for architecture info (supports any {arch}.* prefix, defaulting to "llama")
    std::string arch = "llama";
    for (const auto& kv : meta.kv) {
        if (kv.key == "general.architecture" && !kv.string_value.empty()) {
            arch = kv.string_value;
        }
    }
    rope_neox_ = (arch == "qwen2" || arch == "qwen3" || arch == "gptneox" ||
                  arch == "phi3" || arch == "stablelm" || arch == "gemma" ||
                  arch == "gemma2" || arch == "gemma3");
    for (const auto& kv : meta.kv) {
        if (kv.key == arch + ".context_length") ctx_len_ = kv.int_value;
        if (kv.key == arch + ".embedding_length") embedding_dim_ = kv.int_value;
        if (kv.key == arch + ".block_count") n_layers_ = kv.int_value;
        if (kv.key == arch + ".attention.head_count") n_heads_ = kv.int_value;
        if (kv.key == arch + ".attention.head_count_kv") n_kv_heads_ = kv.int_value;
        if (kv.key == arch + ".feed_forward_length") ffn_dim_ = kv.int_value;
        if (kv.key == arch + ".rope.freq_base") rope_theta_ = static_cast<float>(kv.float_value);
        if (kv.key == arch + ".attention.layer_norm_rms_epsilon") {
            rms_norm_eps_ = static_cast<float>(kv.float_value);
        }
    }

    std::cout << "Model (" << arch << "): ctx_len=" << ctx_len_
              << " emb_dim=" << embedding_dim_
              << " layers=" << n_layers_
              << " heads=" << n_heads_
              << " kv_heads=" << n_kv_heads_
              << " rope_theta=" << rope_theta_
              << " rms_eps=" << rms_norm_eps_ << "\n";

    // Load optional RoPE frequency factors (Llama-3.1/3.2 llama3 rope scaling)
    rope_freqs_.clear();
    if (reader_->find_tensor("rope_freqs.weight") >= 0) {
        Tensor rf;
        if (load_tensor_f32("rope_freqs.weight", rf) && rf.dtype() == Tensor::DType::F32) {
            const float* p = static_cast<const float*>(rf.data());
            rope_freqs_.assign(p, p + static_cast<std::size_t>(rf.numel()));
            std::cout << "Model: loaded rope_freqs.weight (" << rope_freqs_.size() << " factors)\n";
        }
    }

    tensors_.clear();
    constexpr std::size_t LAZY_THRESHOLD_BYTES = 32ull * 1024ull * 1024ull;
    if (reader_->file_size() > LAZY_THRESHOLD_BYTES) {
        lazy_load_ = true;
        std::cout << "Model: indexed " << meta.tensors.size()
                  << " tensors (streaming mode, " << (reader_->file_size() / (1024 * 1024))
                  << " MiB file)\n";
        return true;
    }

    lazy_load_ = false;
    // Eagerly load small models (unit tests / CPU reference)
    for (std::size_t i = 0; i < meta.tensors.size(); ++i) {
        const auto& ti = meta.tensors[i];
        Tensor t;
        if (!reader_->load_tensor_data(i, t)) {
            std::cerr << "Model: failed to load tensor " << ti.name << "\n";
            continue;
        }

        if (ti.type == GGMLType::F16) {
            Tensor f32_t(Tensor::DType::F32, ti.dims);
            const auto* src = static_cast<const std::uint16_t*>(t.data());
            auto* dst = static_cast<float*>(f32_t.data());
            std::size_t n = static_cast<std::size_t>(t.numel());
            for (std::size_t idx = 0; idx < n; ++idx) {
                dst[idx] = fp16_to_f32(reinterpret_cast<const std::uint8_t*>(&src[idx]));
            }
            t = std::move(f32_t);
        } else if (ti.type == GGMLType::BF16) {
            Tensor f32_t(Tensor::DType::F32, ti.dims);
            const auto* src = static_cast<const std::uint16_t*>(t.data());
            auto* dst = static_cast<float*>(f32_t.data());
            std::size_t n = static_cast<std::size_t>(t.numel());
            for (std::size_t idx = 0; idx < n; ++idx) {
                dst[idx] = bf16_bits_to_f32(src[idx]);
            }
            t = std::move(f32_t);
        } else if (ti.type != GGMLType::F32) {
            Tensor dequantized;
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

std::size_t Model::num_tensors() const {
    if (lazy_load_ && reader_) return reader_->meta().tensors.size();
    return tensors_.size();
}

bool Model::has_tensor(const std::string& name) const {
    if (tensors_.find(name) != tensors_.end()) return true;
    return reader_ && reader_->find_tensor(name) >= 0;
}

const TensorInfo* Model::get_tensor_info(const std::string& name) const {
    if (!reader_) return nullptr;
    int idx = reader_->find_tensor(name);
    if (idx < 0) return nullptr;
    return &reader_->meta().tensors[static_cast<std::size_t>(idx)];
}

bool Model::load_tensor_raw(const std::string& name, TensorInfo& info,
                            std::vector<std::uint8_t>& raw) const {
    if (!reader_) return false;
    int idx = reader_->find_tensor(name);
    if (idx < 0) return false;
    info = reader_->meta().tensors[static_cast<std::size_t>(idx)];
    return reader_->load_tensor_raw(static_cast<std::size_t>(idx), raw);
}

bool Model::load_tensor_f32(const std::string& name, Tensor& out) const {
    auto it = tensors_.find(name);
    if (it != tensors_.end()) {
        const auto& src = it->second;
        out = Tensor(src.dtype(), src.shape());
        std::memcpy(out.data(), src.data(), src.byte_size());
        return true;
    }
    if (!reader_) return false;
    int idx = reader_->find_tensor(name);
    if (idx < 0) return false;
    const auto& ti = reader_->meta().tensors[static_cast<std::size_t>(idx)];
    std::vector<std::uint8_t> raw;
    if (!reader_->load_tensor_raw(static_cast<std::size_t>(idx), raw)) return false;
    return dequantize_tensor(ti, raw.data(), out);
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

const GGUFMeta* Model::gguf_meta() const {
    return reader_ ? &reader_->meta() : nullptr;
}

} // namespace battlemage
