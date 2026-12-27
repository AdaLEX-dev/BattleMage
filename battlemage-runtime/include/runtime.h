#pragma once

#include <battlemage/device.h>
#include <battlemage/memory.h>
#include <battlemage/scheduler.h>
#include <battlemage/tokenizer.h>
#include "cpu_kernels.h"
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace battlemage {

enum class QuantMode {
    FP16,
    FP8,
    Q4,
    Q3,
};

inline const char* quant_mode_name(QuantMode mode) {
    switch (mode) {
        case QuantMode::FP16: return "FP16";
        case QuantMode::FP8:  return "FP8 (E4M3FN)";
        case QuantMode::Q4:   return "BMG-Q4 (INT4 group-32)";
        case QuantMode::Q3:   return "BMG-Q3 (INT3 group-32)";
    }
    return "Unknown";
}

struct BatchStepInput {
    std::vector<int> seq_ids;
    std::vector<std::vector<std::int32_t>> token_chunks;
};

class Runtime {
public:
    Runtime();
    ~Runtime();

    bool load_model(const std::string& path);
    bool load_tokenizer(const std::string& path);

    void set_use_gpu(bool enable);
    bool using_gpu() const;
    const Device* device() const { return device_.get(); }

    void set_quant_mode(QuantMode mode);
    QuantMode quant_mode() const { return quant_mode_; }
    std::size_t gpu_weight_bytes() const;

    // Paged KV cache & multi-sequence session management (M5)
    bool init_kv_cache(std::size_t max_pages, std::size_t page_tokens = 16);
    int create_sequence();
    void free_sequence(int seq_id);
    std::size_t sequence_length(int seq_id) const;
    std::size_t kv_free_pages() const;
    std::size_t kv_total_pages() const;
    std::size_t kv_page_tokens() const;

    // Unified row-tagged forward pass across prefill, decode, and mixed continuous batches.
    // Returns last-token logits [vocab_size] for each sequence in batch.seq_ids.
    bool forward_batch_paged(const BatchStepInput& batch,
                             std::vector<std::vector<float>>& last_logits_per_seq);

    // Same unified forward pass, returning only greedy next-token IDs (on-GPU argmax,
    // 4 bytes/seq D2H, eligible for SYCL command_graph decode replay).
    bool forward_batch_paged_argmax(const BatchStepInput& batch,
                                    std::vector<std::int32_t>& next_tokens_per_seq);

    // Full-prefix forward pass: input token IDs -> output logits [seq_len * vocab_size]
    bool forward_tokens(const std::vector<std::int32_t>& tokens, std::vector<float>& logits);

    // Single inference step
    InferenceResponse infer(const InferenceRequest& req);

    // Text generation using paged KV incremental decode
    std::string generate(const std::string& prompt, int max_new_tokens,
                         const SamplingParams& params);

private:
    struct GPUModelWeights;
    struct GPUWorkspace;
    struct SequenceState {
        std::vector<std::int32_t> page_table;
        std::size_t num_cached_tokens = 0;
    };

    std::unique_ptr<Device> device_;
    std::unique_ptr<Model> model_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::unique_ptr<GPUModelWeights> gpu_weights_;
    std::unique_ptr<GPUWorkspace> gpu_workspace_;
    std::unique_ptr<KVCache> kv_cache_;
    std::map<int, SequenceState> sequences_;
    int next_seq_id_ = 1;
    std::size_t kv_page_tokens_ = 16;
    bool model_loaded_ = false;
    bool use_gpu_ = true;
    QuantMode quant_mode_ = QuantMode::FP16;

    bool ensure_gpu_weights();
    bool ensure_kv_cache();
    void reset_kv_cache();
    bool forward_batch_paged_impl(const BatchStepInput& batch,
                                  std::vector<std::vector<float>>* last_logits_per_seq,
                                  std::vector<std::int32_t>* next_tokens_per_seq);
    bool forward_cpu(const std::vector<std::int32_t>& tokens, std::vector<float>& logits);
    bool forward_gpu(const std::vector<std::int32_t>& tokens, std::vector<float>& logits);
};

} // namespace battlemage
