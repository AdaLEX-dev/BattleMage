#pragma once

#include <battlemage/tensor.h>
#include <cstdint>
#include <vector>
#include <string>
#include <map>
#include <memory>

namespace battlemage {

class GGUFReader;
struct GGUFMeta;
struct TensorInfo;

// CPU reference inference kernels (baseline correctness for M2)
// These run on CPU; M3 ports them to Battlemage XMX/SYCL

class CPUKernels {
public:
    // C = A * B, row-major: A[m*k], B[k*n], C[m*n]
    static void matmul_f32(const float* a, const float* b, float* c,
                           std::size_t m, std::size_t n, std::size_t k);

    // Y = X * W + b, row-major
    static void linear_f32(const float* x, const float* w, const float* b, float* y,
                           std::size_t in_features, std::size_t out_features);

    // RMS normalization: Y = X * weight / sqrt(mean(X^2) + eps)
    static void rms_norm_f32(const float* x, float* y, const float* weight,
                             std::size_t n, float eps);

    // SiLU activation: SiLU(x) = x * sigmoid(x)
    static void silu_f32(const float* x, float* y, std::size_t n);

    // RoPE rotary position embedding (in-place on q/k)
    static void rope_f32(float* q, float* k, std::size_t head_dim,
                         std::size_t seq_len, std::size_t head_idx);

    // Strided RoPE rotary position embedding for Q[seq_len, n_heads*head_dim], K[seq_len, n_kv_heads*head_dim]
    static void rope_strided_f32(float* q, float* k, std::size_t seq_len,
                                 std::size_t n_heads, std::size_t n_kv_heads,
                                 std::size_t head_dim, std::size_t pos_offset = 0,
                                 float rope_theta = 10000.0f,
                                 const float* rope_freqs = nullptr,
                                 bool neox = false);

    // Softmax (in-place, row-major: rows of length n)
    static void softmax_f32(float* y, std::size_t rows, std::size_t n);

    // Causal scaled dot-product attention: softmax(QK^T / sqrt(d) + causal_mask) * V
    static void attention_f32(const float* q, const float* k, const float* v, float* out,
                              std::size_t seq_len, std::size_t head_dim);
};

// Qwen4 / Qwen3.8-Flash-Next (qwen4exp) architecture configuration parsed from GGUF metadata
struct Qwen4Config {
    bool valid = false;
    std::int64_t n_layers_all = 0;       // block_count including MTP block(s)
    std::int64_t n_layers = 0;           // trunk decoder layers (block_count - nextn)
    std::int64_t embd_dim = 0;
    std::int64_t vocab_size = 0;
    std::int64_t n_heads = 0;
    std::int64_t n_kv_heads = 0;
    std::int64_t head_dim = 0;
    std::int64_t n_heads_per_kv = 1;
    std::int64_t n_expert = 0;
    std::int64_t n_expert_used = 0;
    std::int64_t ffn_exp_dim = 0;
    std::int64_t ffn_shexp_dim = 0;
    std::int64_t n_nextn = 0;
    float rms_eps = 1e-6f;
    float rope_theta = 10000000.0f;
    std::int64_t rope_dim = 0;           // partial rotary dimension (e.g. 64)
    std::vector<std::int64_t> rope_sections; // e.g. {11, 11, 10, 0}
    std::int64_t full_attn_interval = 4;
    std::vector<std::uint8_t> is_recurrent;  // per layer (size n_layers_all)
    std::vector<std::int64_t> compress_ratios;
    std::int64_t indexer_n_head = 0;
    std::int64_t indexer_head_dim = 0;
    std::int64_t indexer_top_k = 0;
    std::int64_t indexer_kpool = 0;
    // SSM / Gated DeltaNet
    std::int64_t ssm_conv_kernel = 4;
    std::int64_t ssm_state_size = 128;
    std::int64_t ssm_group_count = 16;
    std::int64_t ssm_dt_rank = 32;
    std::int64_t ssm_inner_size = 4096;
    // Hyper-connections
    std::int64_t hc_count = 4;
    std::int64_t hc_low_rank = 256;
    // PLE (n-gram) table
    std::vector<std::int64_t> ple_layers;
    std::int64_t ple_ngram_size = 3;
    std::int64_t ple_heads_per_ngram = 8;
    std::int64_t ple_conv_kernel = 4;
    std::int64_t ple_eos_token_id = 0;
    std::int64_t ple_image_token_id = 0;
    std::int64_t ple_head_dim = 128;
    std::int64_t ple_n_heads = 16;
    std::int64_t ple_rows = 0;
    std::vector<std::uint64_t> ple_layer_multipliers;
    std::vector<std::uint64_t> ple_head_offsets;
    std::vector<std::uint64_t> ple_head_vocab_sizes;
};

// Model: collection of named tensors loaded from GGUF
class Model {
public:
    Model();
    ~Model();

    // Load from GGUF file path (auto-switches to lazy streaming for files > 32 MB)
    bool load_from_gguf(const std::string& path);

    // Get tensor by name (returns nullptr if not found or in lazy mode)
    Tensor* get_tensor(const std::string& name);
    const Tensor* get_tensor(const std::string& name) const;

    // Lazy/eager-unified accessors for streaming layer-by-layer GPU upload
    bool is_lazy() const { return lazy_load_; }
    bool has_tensor(const std::string& name) const;
    const TensorInfo* get_tensor_info(const std::string& name) const;
    bool load_tensor_f32(const std::string& name, Tensor& out) const;
    bool load_tensor_raw(const std::string& name, TensorInfo& info,
                         std::vector<std::uint8_t>& raw) const;

    std::size_t num_tensors() const;

    // Metadata accessors
    std::int64_t ctx_len() const { return ctx_len_; }
    std::int64_t embedding_dim() const { return embedding_dim_; }
    std::int64_t n_layers() const { return n_layers_; }
    std::int64_t n_heads() const { return n_heads_; }
    std::int64_t n_kv_heads() const { return n_kv_heads_; }
    std::int64_t ffn_dim() const { return ffn_dim_; }
    float rope_theta() const { return rope_theta_; }
    float rms_norm_eps() const { return rms_norm_eps_; }
    bool rope_neox() const { return rope_neox_; }
    const float* rope_freqs_data() const {
        return rope_freqs_.empty() ? nullptr : rope_freqs_.data();
    }
    std::size_t rope_freqs_size() const { return rope_freqs_.size(); }

    // Raw GGUF metadata access (for tokenizer / chat template extraction)
    const GGUFMeta* gguf_meta() const;

    // Qwen4 (qwen4exp) architecture support
    bool is_qwen4() const { return qwen4_.valid; }
    const Qwen4Config& qwen4_config() const { return qwen4_; }
    const std::string& architecture() const { return arch_; }
    const std::string& gguf_path() const { return gguf_path_; }
    std::uint64_t gguf_total_size() const;

    // Range read: raw quantized bytes / dequantized F32 rows for any tensor (incl. huge paged PLE table)
    bool load_tensor_raw_range(const std::string& name, std::uint64_t byte_offset,
                               std::size_t len, std::vector<std::uint8_t>& out) const;
    // Zero-copy pointer to memory-mapped raw tensor bytes (valid for the Model lifetime).
    const std::uint8_t* tensor_raw_ptr(const std::string& name, std::uint64_t byte_offset,
                                       std::size_t len) const;
    bool load_tensor_f32_rows(const std::string& name, std::uint64_t row_start,
                              std::uint64_t row_count, std::vector<float>& out) const;

private:
    std::map<std::string, Tensor> tensors_;
    std::unique_ptr<GGUFReader> reader_;
    bool lazy_load_ = false;
    std::int64_t ctx_len_ = 2048;
    std::int64_t embedding_dim_ = 4096;
    std::int64_t n_layers_ = 32;
    std::int64_t n_heads_ = 32;
    std::int64_t n_kv_heads_ = 32;
    std::int64_t ffn_dim_ = 0;
    float rope_theta_ = 10000.0f;
    float rms_norm_eps_ = 1e-5f;
    bool rope_neox_ = false;
    std::vector<float> rope_freqs_;
    std::string arch_ = "llama";
    std::string gguf_path_;
    Qwen4Config qwen4_;
};

} // namespace battlemage
