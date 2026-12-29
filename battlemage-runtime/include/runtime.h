#pragma once

#include <battlemage/architecture_seams.h>
#include <battlemage/device.h>
#include <battlemage/memory.h>
#include <battlemage/scheduler.h>
#include <battlemage/tokenizer.h>
#include "cpu_kernels.h"
#include "qwen4_cpu.h"
#include <cstddef>
#include <cstdint>
#include <functional>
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

enum class KVQuantMode {
    FP16,
    Q8,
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

struct SpecStats {
    std::size_t rounds = 0;
    std::size_t drafted = 0;
    std::size_t accepted = 0;
    std::size_t ngram_rounds = 0;
    std::size_t ngram_accepted = 0;
    std::size_t mtp_rounds = 0;
    std::size_t mtp_accepted = 0;
    std::size_t dflash_rounds = 0;
    std::size_t dflash_accepted = 0;
    std::size_t mtp_paused_tokens = 0;
};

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
    std::size_t kv_cache_bytes() const;

    // Paged KV cache mode (FP16 or KV-Q8: int8 codes + fp16 scales per 64-dim group)
    void set_kv_quant(KVQuantMode mode);
    KVQuantMode kv_quant() const { return kv_quant_; }

    // Hint target context length before load_model() so DXGI-queried expert arenas reserve KV headroom.
    void set_target_context(std::size_t ctx_tokens) { target_ctx_ = ctx_tokens; }
    std::size_t target_context() const { return target_ctx_; }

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

    // Streaming text generation callback (chunk = newly generated UTF-8 text)
    std::string generate_stream(const std::string& prompt, int max_new_tokens,
                                const SamplingParams& params,
                                const std::function<void(const std::string&)>& on_text);

    // Chat turn using embedded GGUF chat template + loaded GGUF BPE tokenizer
    std::string chat(const std::string& user_prompt, const std::string& system_prompt,
                     int max_new_tokens, const SamplingParams& params);

    // Token sequence helper
    std::vector<std::int32_t> tokenize(const std::string& text) const;

    // Prompt + cache primitives (for radix prefix reuse and streaming chat)
    // Prefill tokens from `start_pos` onward on new or existing sequence for a prompt.
    bool prefill_prompt(int seq_id, const std::vector<std::int32_t>& prompt_tokens,
                        std::int32_t& last_token,
                        std::vector<float>* last_logits = nullptr);
    // Attempt to reuse a previously cached token prefix for seq_id (returns matched prefix length).
    std::size_t reuse_prefix_cache(int seq_id, const std::vector<std::int32_t>& prompt_tokens);
    // Commit current sequence KV prefix into the prefix cache after prefill.
    void commit_prefix_cache(int seq_id, const std::vector<std::int32_t>& prompt_tokens);
    // Clear all cached prefix entries (frees cache-held page references).
    void clear_prefix_cache();
    std::size_t prefix_cache_hits() const { return prefix_cache_hits_; }
    std::size_t prefix_cache_saved_tokens() const { return prefix_cache_saved_tokens_; }

    // Format a single-turn chat prompt using the loaded GGUF chat template
    std::string format_chat_prompt(const std::string& system_prompt,
                                   const std::string& user_prompt) const;

    // Eagerly upload/initialize backend weights and caches (avoids lazy init during generation)
    bool prepare();

    // Timing stats from the most recent generate_stream / chat call.
    double last_prefill_ms() const { return last_prefill_ms_; }
    double last_decode_ms() const { return last_decode_ms_; }
    std::size_t last_decode_tokens() const { return last_decode_tokens_; }
    std::size_t last_prompt_tokens() const { return last_prompt_tokens_; }
    const std::vector<double>& last_decode_step_ms() const { return last_decode_step_ms_; }
    const SpecStats& last_spec_stats() const { return last_spec_stats_; }
    bool get_qwen4_stats(Qwen4BackendStats& out) const;
    bool get_qwen4_subprofile(Qwen4Subprofile& out) const;
    void drain_backend_promotions();

    // Optional decode hooks (used by loopback API for grammar masks + reasoning/loop guards).
    void set_logits_hook(std::function<void(float*, int)> hook) { logits_hook_ = std::move(hook); }
    void set_token_hook(std::function<bool(std::int32_t, std::size_t)> hook) { token_hook_ = std::move(hook); }
    const Tokenizer* tokenizer() const { return tokenizer_.get(); }
    ModelSeams model_seams() const;

private:
    struct GPUModelWeights;
    struct GPUWorkspace;
    struct SequenceState {
        std::vector<std::int32_t> page_table;
        std::size_t num_cached_tokens = 0;
        std::vector<std::int32_t> prefix_tokens;
    };

    struct PrefixEntry {
        std::vector<std::int32_t> tokens;
        std::vector<std::int32_t> page_table;
    };

    std::unique_ptr<Device> device_;
    std::unique_ptr<Model> model_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::unique_ptr<Qwen4CpuEngine> qwen4_engine_;
#ifdef BATTLEMAGE_USE_SYCL
    std::unique_ptr<Qwen4LinearBackend> qwen4_backend_;
#endif
    std::unique_ptr<GPUModelWeights> gpu_weights_;
    std::unique_ptr<GPUWorkspace> gpu_workspace_;
    std::unique_ptr<KVCache> kv_cache_;
    std::unique_ptr<Buffer> kv_q8_scales_;
    std::size_t kv_q8_scale_page_bytes_ = 0;
    std::size_t kv_q8_ng_ = 1;
    std::map<int, SequenceState> sequences_;
    std::map<std::string, Tensor> cpu_weight_cache_;
    std::vector<PrefixEntry> prefix_cache_;
    static constexpr std::size_t MAX_PREFIX_CACHE_ENTRIES = 16;
    std::size_t prefix_cache_hits_ = 0;
    std::size_t prefix_cache_saved_tokens_ = 0;
    int next_seq_id_ = 1;
    std::size_t kv_page_tokens_ = 16;
    std::size_t target_ctx_ = 0;
    bool model_loaded_ = false;
    bool use_gpu_ = true;
    QuantMode quant_mode_ = QuantMode::FP16;
    KVQuantMode kv_quant_ = KVQuantMode::FP16;
    double last_prefill_ms_ = 0.0;
    double last_decode_ms_ = 0.0;
    std::size_t last_decode_tokens_ = 0;
    std::size_t last_prompt_tokens_ = 0;
    std::vector<double> last_decode_step_ms_;
    SpecStats last_spec_stats_;
    std::function<void(float*, int)> logits_hook_;
    std::function<bool(std::int32_t, std::size_t)> token_hook_;

    bool ensure_gpu_weights();
    bool ensure_kv_cache();
    void reset_kv_cache();
    bool forward_batch_paged_impl(const BatchStepInput& batch,
                                  std::vector<std::vector<float>>* last_logits_per_seq,
                                  std::vector<std::int32_t>* next_tokens_per_seq);
    bool forward_cpu(const std::vector<std::int32_t>& tokens, std::vector<float>& logits);
    bool forward_gpu(const std::vector<std::int32_t>& tokens, std::vector<float>& logits);
    const float* cpu_f32_tensor(const std::string& name);
};

} // namespace battlemage
