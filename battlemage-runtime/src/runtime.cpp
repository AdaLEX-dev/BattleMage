#include "runtime.h"
#include "copy_drafter.h"
#include "kernels.h"
#include "quant.h"

#ifdef BATTLEMAGE_USE_SYCL
#include <battlemage/sycl_context.h>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include "qwen4_gpu.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace battlemage {

namespace {

inline bool rt_getenv_eq1(const char* name) {
#ifdef _WIN32
    char* p = nullptr;
    std::size_t len = 0;
    bool ok = false;
    if (_dupenv_s(&p, &len, name) == 0 && p != nullptr) {
        ok = (p[0] == '1');
        std::free(p);
    }
    return ok;
#else
    const char* e = std::getenv(name);
    return e && e[0] == '1';
#endif
}

#ifdef BATTLEMAGE_USE_SYCL
std::string resolve_layer_tensor_name(const Model& model,
                                      std::int64_t layer,
                                      const char* std_suffix,
                                      const char* legacy_suffix) {
    std::string std_name = "blk." + std::to_string(layer) + "." + std_suffix;
    if (model.has_tensor(std_name)) return std_name;
    std::string legacy_name = "layers." + std::to_string(layer) + "." + legacy_suffix;
    if (model.has_tensor(legacy_name)) return legacy_name;
    return "";
}

std::string resolve_norm_tensor_name(const Model& model) {
    if (model.has_tensor("output_norm.weight")) return "output_norm.weight";
    if (model.has_tensor("norm.weight")) return "norm.weight";
    return "";
}

std::string resolve_lm_head_tensor_name(const Model& model) {
    if (model.has_tensor("output.weight")) return "output.weight";
    if (model.has_tensor("token_embd.weight")) return "token_embd.weight";
    return "";
}

struct GPUWeightMatrix {
    QuantMode mode = QuantMode::FP16;
    std::size_t rows = 0;
    std::size_t cols = 0;
    Buffer data;
    Buffer scales;

    std::size_t bytes() const { return data.size() + scales.size(); }
};

Buffer upload_f32_to_device(const Tensor& t) {
    const std::size_t bytes = static_cast<std::size_t>(t.numel()) * sizeof(float);
    Buffer buf(bytes);
    buf.host_to_device(t.data(), bytes);
    return buf;
}

GPUWeightMatrix upload_weight_matrix_raw(const float* src,
                                          std::size_t rows,
                                          std::size_t cols,
                                          QuantMode requested_mode) {
    GPUWeightMatrix wm;
    wm.rows = rows;
    wm.cols = cols;
    const std::size_t n = rows * cols;

    QuantMode actual = requested_mode;
    if ((actual == QuantMode::Q4 || actual == QuantMode::Q3) &&
        (wm.cols % BMG_QUANT_GROUP != 0)) {
        actual = QuantMode::FP16;
    }
    wm.mode = actual;

    switch (actual) {
        case QuantMode::FP16: {
            Buffer f32_dev(n * sizeof(float));
            f32_dev.host_to_device(src, n * sizeof(float));
            wm.data = Buffer(n * sizeof(std::uint16_t));
            kernel_f32_to_f16(
                static_cast<const float*>(f32_dev.data()),
                static_cast<std::uint16_t*>(wm.data.data()),
                n);
            device_synchronize();
            break;
        }
        case QuantMode::FP8: {
            auto q = quantize_matrix_fp8_e4m3(src, wm.rows, wm.cols);
            wm.data = Buffer(q.data.size());
            wm.data.host_to_device(q.data.data(), q.data.size());
            wm.scales = Buffer(q.row_scales.size() * sizeof(float));
            wm.scales.host_to_device(q.row_scales.data(), wm.scales.size());
            break;
        }
        case QuantMode::Q4: {
            auto q = quantize_matrix_bmg_q4(src, wm.rows, wm.cols);
            wm.data = Buffer(q.packed.size() * sizeof(std::uint32_t));
            wm.data.host_to_device(q.packed.data(), wm.data.size());
            wm.scales = Buffer(q.scales.size() * sizeof(std::uint16_t));
            wm.scales.host_to_device(q.scales.data(), wm.scales.size());
            break;
        }
        case QuantMode::Q3: {
            auto q = quantize_matrix_bmg_q3(src, wm.rows, wm.cols);
            wm.data = Buffer(q.packed.size() * sizeof(std::uint32_t));
            wm.data.host_to_device(q.packed.data(), wm.data.size());
            wm.scales = Buffer(q.scales.size() * sizeof(std::uint16_t));
            wm.scales.host_to_device(q.scales.data(), wm.scales.size());
            break;
        }
    }
    return wm;
}

bool stream_weight_matrix(const Model& model,
                          std::initializer_list<std::string> names,
                          QuantMode requested_mode,
                          GPUWeightMatrix& out,
                          std::size_t& fp32_bytes_acc,
                          std::size_t* out_rows = nullptr) {
    if (names.size() == 0) return false;

    // Fast zero-dequant path: direct bit-exact GGUF Q4_0 -> BMG-Q4 transcoder!
    bool can_transcode_q4_0 = (requested_mode == QuantMode::Q4 && model.is_lazy());
    std::size_t total_rows = 0;
    std::size_t cols = 0;
    for (const auto& name : names) {
        const TensorInfo* ti = model.get_tensor_info(name);
        if (!ti || ti->dims.size() < 2) {
            can_transcode_q4_0 = false;
            break;
        }
        if (ti->type != GGMLType::Q4_0) {
            can_transcode_q4_0 = false;
            break;
        }
        const std::size_t r = static_cast<std::size_t>(ti->dims[0]);
        const std::size_t c = static_cast<std::size_t>(ti->dims[1]);
        if (c % BMG_QUANT_GROUP != 0) {
            can_transcode_q4_0 = false;
            break;
        }
        total_rows += r;
        cols = c;
    }

    if (can_transcode_q4_0 && total_rows > 0 && cols > 0) {
        std::vector<std::uint8_t> cat_raw;
        std::size_t total_raw_bytes = 0;
        for (const auto& name : names) {
            total_raw_bytes += model.get_tensor_info(name)->size_bytes;
        }
        cat_raw.reserve(total_raw_bytes);
        for (const auto& name : names) {
            TensorInfo ti;
            std::vector<std::uint8_t> raw;
            if (!model.load_tensor_raw(name, ti, raw)) return false;
            cat_raw.insert(cat_raw.end(), raw.begin(), raw.end());
        }
        auto q = transcode_gguf_q4_0_to_bmg_q4(cat_raw.data(), total_rows, cols);
        out.mode = QuantMode::Q4;
        out.rows = total_rows;
        out.cols = cols;
        out.data = Buffer(q.packed.size() * sizeof(std::uint32_t));
        out.data.host_to_device(q.packed.data(), out.data.size());
        out.scales = Buffer(q.scales.size() * sizeof(std::uint16_t));
        out.scales.host_to_device(q.scales.data(), out.scales.size());
        fp32_bytes_acc += total_rows * cols * sizeof(float);
        if (out_rows) *out_rows = total_rows;
        return true;
    }

    // General streaming path: load & dequantize only the 1..3 tensors needed for this matrix
    std::vector<float> cat_f32;
    total_rows = 0;
    cols = 0;
    for (const auto& name : names) {
        Tensor t;
        if (!model.load_tensor_f32(name, t)) return false;
        const auto& s = t.shape();
        const std::size_t r = static_cast<std::size_t>(s.size() >= 1 ? s[0] : 0);
        const std::size_t c = static_cast<std::size_t>(s.size() >= 2 ? s[1] : 1);
        total_rows += r;
        cols = c;
        const auto n = static_cast<std::size_t>(t.numel());
        const float* p = static_cast<const float*>(t.data());
        cat_f32.insert(cat_f32.end(), p, p + n);
        fp32_bytes_acc += n * sizeof(float);
    }
    out = upload_weight_matrix_raw(cat_f32.data(), total_rows, cols, requested_mode);
    if (out_rows) *out_rows = total_rows;
    return true;
}

void dispatch_embedding_from_weight(const std::int32_t* tok_dev,
                                    const GPUWeightMatrix& w,
                                    float* hidden_p,
                                    std::size_t num_rows) {
    switch (w.mode) {
        case QuantMode::FP16:
            kernel_embedding_f16_to_f32(
                tok_dev, static_cast<const std::uint16_t*>(w.data.data()),
                hidden_p, num_rows, w.cols, w.rows);
            break;
        case QuantMode::FP8:
            kernel_embedding_fp8_to_f32(
                tok_dev, static_cast<const std::uint8_t*>(w.data.data()),
                static_cast<const float*>(w.scales.data()),
                hidden_p, num_rows, w.cols, w.rows);
            break;
        case QuantMode::Q4:
            kernel_embedding_q4_to_f32(
                tok_dev, static_cast<const std::uint32_t*>(w.data.data()),
                static_cast<const std::uint16_t*>(w.scales.data()),
                hidden_p, num_rows, w.cols, w.rows);
            break;
        case QuantMode::Q3:
            kernel_embedding_q3_to_f32(
                tok_dev, static_cast<const std::uint32_t*>(w.data.data()),
                static_cast<const std::uint16_t*>(w.scales.data()),
                hidden_p, num_rows, w.cols, w.rows);
            break;
    }
}

void dispatch_linear_gpu(const std::uint16_t* x_f16,
                         const GPUWeightMatrix& w,
                         float* y_f32,
                         std::size_t m) {
    switch (w.mode) {
        case QuantMode::FP16:
            kernel_linear_xmx_f16_f32(
                x_f16,
                static_cast<const std::uint16_t*>(w.data.data()),
                nullptr, y_f32, m, w.cols, w.rows);
            break;
        case QuantMode::FP8:
            kernel_linear_fp8_f16_f32(
                x_f16,
                static_cast<const std::uint8_t*>(w.data.data()),
                static_cast<const float*>(w.scales.data()),
                nullptr, y_f32, m, w.cols, w.rows);
            break;
        case QuantMode::Q4:
            if (m >= 16) {
                kernel_linear_q4_w4a8_f16_f32(
                    x_f16,
                    static_cast<const std::uint32_t*>(w.data.data()),
                    static_cast<const std::uint16_t*>(w.scales.data()),
                    y_f32, m, w.cols, w.rows);
            } else {
                kernel_linear_q4_f16_f32(
                    x_f16,
                    static_cast<const std::uint32_t*>(w.data.data()),
                    static_cast<const std::uint16_t*>(w.scales.data()),
                    nullptr, y_f32, m, w.cols, w.rows);
            }
            break;
        case QuantMode::Q3:
            kernel_linear_q3_f16_f32(
                x_f16,
                static_cast<const std::uint32_t*>(w.data.data()),
                static_cast<const std::uint16_t*>(w.scales.data()),
                nullptr, y_f32, m, w.cols, w.rows);
            break;
    }
}
#endif

} // namespace

struct Runtime::GPUModelWeights {
#ifdef BATTLEMAGE_USE_SYCL
    struct LayerWeights {
        Buffer attn_norm;
        GPUWeightMatrix wqkv;
        GPUWeightMatrix wo;
        Buffer ffn_norm;
        GPUWeightMatrix w_gate_up;
        GPUWeightMatrix w_down;
        std::int64_t ffn_dim = 0;
        bool has_ffn = false;

        std::size_t bytes() const {
            return attn_norm.size() + wqkv.bytes() + wo.bytes() +
                   ffn_norm.size() + w_gate_up.bytes() + w_down.bytes();
        }
    };

    bool tied_embeddings = false;
    GPUWeightMatrix token_embd;
    Buffer output_norm_f32;
    GPUWeightMatrix lm_head;
    std::vector<LayerWeights> layers;
    std::int64_t vocab_size = 0;
    std::int64_t embd_dim = 0;
    std::int64_t n_heads = 0;
    std::int64_t n_kv_heads = 0;
    std::int64_t head_dim = 0;
    std::size_t max_ffn_dim = 0;
    float rope_theta = 10000.0f;
    float rms_norm_eps = 1e-5f;
    bool rope_neox = false;
    Buffer rope_freqs_buf;
    std::size_t total_bytes = 0;
    std::size_t fp32_equiv_bytes = 0;
#endif
};

struct Runtime::GPUWorkspace {
#ifdef BATTLEMAGE_USE_SYCL
    std::size_t cap_rows = 0;
    std::size_t cap_b = 0;
    std::size_t cap_meta = 0;
    std::uint64_t alloc_gen = 0;

    // Single pinned host staging buffer + single device metadata buffer (1 async memcpy/step)
    std::int32_t* meta_host = nullptr;
    std::int32_t* meta_dev = nullptr;

    Buffer hidden;
    Buffer normed_f16;
    Buffer qkv;
    Buffer q;
    Buffer q_f16;
    Buffer attn_out_f16;
    Buffer attn_proj;
    Buffer ffn_gu;
    Buffer ffn_act_f16;
    Buffer ffn_down;

    Buffer last_hidden;
    Buffer last_normed_f16;
    Buffer logits;
    Buffer argmax_out;

    // Cached SYCL executable command_graph for static-shape decode replay
    using ExecGraph = sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::executable>;
    std::unique_ptr<ExecGraph> decode_graph;
    bool graph_disabled = false;
    bool graph_warmed = false;
    std::size_t graph_b = 0;
    std::size_t graph_max_pages = 0;
    const void* graph_kv_ptr = nullptr;
    const void* graph_gw_ptr = nullptr;
    std::uint64_t graph_alloc_gen = 0;
    bool graph_argmax = false;

    void invalidate_graph() {
        decode_graph.reset();
        graph_warmed = false;
    }

    ~GPUWorkspace() {
        decode_graph.reset();
        if (has_sycl_gpu()) {
            auto& q_sycl = get_sycl_queue();
            if (meta_host) {
                sycl::free(meta_host, q_sycl);
                meta_host = nullptr;
            }
            if (meta_dev) {
                sycl::free(meta_dev, q_sycl);
                meta_dev = nullptr;
            }
        }
    }

    void ensure(std::size_t rows, std::size_t B, std::size_t meta_ints,
                std::size_t embd_dim, std::size_t kv_dim,
                std::size_t max_ffn_dim, std::size_t vocab_size) {
        const std::size_t qkv_dim = embd_dim + 2 * kv_dim;
        if (rows > cap_rows) {
            cap_rows = rows;
            ++alloc_gen;
            invalidate_graph();
            hidden = Buffer(rows * embd_dim * sizeof(float));
            normed_f16 = Buffer(rows * embd_dim * sizeof(std::uint16_t));
            qkv = Buffer(rows * qkv_dim * sizeof(float));
            q = Buffer(rows * embd_dim * sizeof(float));
            q_f16 = Buffer(rows * embd_dim * sizeof(std::uint16_t));
            attn_out_f16 = Buffer(rows * embd_dim * sizeof(std::uint16_t));
            attn_proj = Buffer(rows * embd_dim * sizeof(float));
            ffn_gu = Buffer(rows * 2 * max_ffn_dim * sizeof(float));
            ffn_act_f16 = Buffer(rows * max_ffn_dim * sizeof(std::uint16_t));
            ffn_down = Buffer(rows * embd_dim * sizeof(float));
        }
        if (B > cap_b) {
            cap_b = B;
            ++alloc_gen;
            invalidate_graph();
            last_hidden = Buffer(B * embd_dim * sizeof(float));
            last_normed_f16 = Buffer(B * embd_dim * sizeof(std::uint16_t));
            logits = Buffer(B * vocab_size * sizeof(float));
            argmax_out = Buffer(B * sizeof(std::int32_t));
        }
        if (meta_ints > cap_meta) {
            cap_meta = std::max(meta_ints, std::size_t(1024));
            ++alloc_gen;
            invalidate_graph();
            auto& q_sycl = get_sycl_queue();
            q_sycl.wait_and_throw();
            if (meta_host) sycl::free(meta_host, q_sycl);
            if (meta_dev) sycl::free(meta_dev, q_sycl);
            meta_host = sycl::malloc_host<std::int32_t>(cap_meta, q_sycl);
            meta_dev = sycl::malloc_device<std::int32_t>(cap_meta, q_sycl);
            if (!meta_host || !meta_dev) {
                throw std::runtime_error("GPUWorkspace: metadata allocation failed");
            }
        }
    }
#endif
};

Runtime::Runtime() : device_(select_best_device()) {}
Runtime::~Runtime() = default;

void Runtime::set_use_gpu(bool enable) {
    if (use_gpu_ != enable) {
        use_gpu_ = enable;
        reset_kv_cache();
    }
}

bool Runtime::using_gpu() const {
#ifdef BATTLEMAGE_USE_SYCL
    return use_gpu_ && device_ && device_->is_gpu();
#else
    return false;
#endif
}

void Runtime::set_quant_mode(QuantMode mode) {
    if (quant_mode_ != mode) {
        quant_mode_ = mode;
        gpu_weights_.reset();
    }
}

void Runtime::set_kv_quant(KVQuantMode mode) {
    if (kv_quant_ != mode) {
        kv_quant_ = mode;
        reset_kv_cache();
    }
}

std::size_t Runtime::gpu_weight_bytes() const {
#ifdef BATTLEMAGE_USE_SYCL
    return gpu_weights_ ? gpu_weights_->total_bytes : 0;
#else
    return 0;
#endif
}

std::size_t Runtime::kv_cache_bytes() const {
    if (!kv_cache_) return 0;
    const std::size_t code_bytes = kv_cache_->num_pages() * kv_cache_->page_size();
    return code_bytes + kv_q8_scale_page_bytes_ * kv_cache_->num_pages();
}

void Runtime::reset_kv_cache() {
    clear_prefix_cache();
    sequences_.clear();
    kv_cache_.reset();
    kv_q8_scales_.reset();
    kv_q8_scale_page_bytes_ = 0;
    if (qwen4_engine_) {
        qwen4_engine_.reset();
        if (model_ && model_->is_qwen4()) {
            qwen4_engine_ = std::make_unique<Qwen4CpuEngine>();
            qwen4_engine_->init(model_.get());
#ifdef BATTLEMAGE_USE_SYCL
            if (using_gpu() && qwen4_backend_) {
                qwen4_engine_->set_linear_backend(qwen4_backend_.get());
            }
#endif
        }
    }
}

void Runtime::clear_prefix_cache() {
    if (kv_cache_) {
        for (const auto& entry : prefix_cache_) {
            for (int p : entry.page_table) {
                kv_cache_->free_page(p);
            }
        }
    }
    prefix_cache_.clear();
}

std::size_t Runtime::reuse_prefix_cache(int seq_id, const std::vector<std::int32_t>& prompt_tokens) {
    if (model_ && model_->is_qwen4()) return 0;
    auto it_seq = sequences_.find(seq_id);
    if (it_seq == sequences_.end() || !kv_cache_ || prompt_tokens.size() <= 1) return 0;
    auto& seq = it_seq->second;
    if (seq.num_cached_tokens != 0 || !seq.page_table.empty()) return 0;

    const std::size_t page_tokens = kv_page_tokens_;
    if (page_tokens == 0) return 0;
    const std::size_t max_share_tokens = prompt_tokens.size() - 1;
    const std::size_t max_share_pages = max_share_tokens / page_tokens;
    if (max_share_pages == 0) return 0;

    std::size_t best_pages = 0;
    const PrefixEntry* best_entry = nullptr;
    for (const auto& e : prefix_cache_) {
        if (e.page_table.empty() || e.tokens.size() != e.page_table.size() * page_tokens) continue;
        const std::size_t share_pages = std::min(e.page_table.size(), max_share_pages);
        if (share_pages <= best_pages) continue;
        const std::size_t share_tokens = share_pages * page_tokens;
        if (std::equal(e.tokens.begin(),
                       e.tokens.begin() + static_cast<std::ptrdiff_t>(share_tokens),
                       prompt_tokens.begin())) {
            best_pages = share_pages;
            best_entry = &e;
        }
    }
    if (!best_entry || best_pages == 0) return 0;

    const std::size_t share_tokens = best_pages * page_tokens;
    seq.page_table.reserve(best_pages + 4);
    for (std::size_t i = 0; i < best_pages; ++i) {
        const int p = best_entry->page_table[i];
        kv_cache_->retain_page(p);
        seq.page_table.push_back(p);
    }
    seq.num_cached_tokens = share_tokens;
    ++prefix_cache_hits_;
    prefix_cache_saved_tokens_ += share_tokens;
    return share_tokens;
}

void Runtime::commit_prefix_cache(int seq_id, const std::vector<std::int32_t>& prompt_tokens) {
    if (model_ && model_->is_qwen4()) return;
    auto it = sequences_.find(seq_id);
    if (it == sequences_.end() || !kv_cache_) return;
    const auto& seq = it->second;
    const std::size_t page_tokens = kv_page_tokens_;
    if (page_tokens == 0) return;
    const std::size_t full_pages = std::min(prompt_tokens.size(), seq.num_cached_tokens) / page_tokens;
    const std::size_t commit_tokens = full_pages * page_tokens;
    if (commit_tokens == 0 || full_pages > seq.page_table.size()) return;

    for (const auto& e : prefix_cache_) {
        if (e.tokens.size() == commit_tokens &&
            std::equal(e.tokens.begin(), e.tokens.end(), prompt_tokens.begin())) {
            return; // already cached
        }
    }
    if (prefix_cache_.size() >= MAX_PREFIX_CACHE_ENTRIES) {
        auto& old = prefix_cache_.front();
        for (int p : old.page_table) kv_cache_->free_page(p);
        prefix_cache_.erase(prefix_cache_.begin());
    }
    PrefixEntry entry;
    entry.tokens.assign(prompt_tokens.begin(),
                        prompt_tokens.begin() + static_cast<std::ptrdiff_t>(commit_tokens));
    entry.page_table.reserve(full_pages);
    for (std::size_t i = 0; i < full_pages; ++i) {
        const int p = seq.page_table[i];
        kv_cache_->retain_page(p);
        entry.page_table.push_back(p);
    }
    prefix_cache_.push_back(std::move(entry));
}

bool Runtime::init_kv_cache(std::size_t max_pages, std::size_t page_tokens) {
    if (!model_ || !model_loaded_ || max_pages == 0 || page_tokens == 0) {
        return false;
    }
    sequences_.clear();
    clear_prefix_cache();
    prefix_cache_.clear();
    kv_q8_scales_.reset();
    kv_q8_scale_page_bytes_ = 0;
    kv_page_tokens_ = page_tokens;

    // Qwen4 (qwen4exp) keeps hybrid recurrent/KV/PLE state per sequence in Qwen4CpuEngine
    if (model_->is_qwen4()) {
        if (qwen4_engine_) qwen4_engine_->reset_sequence(0);
        kv_cache_.reset();
        return true;
    }

    const std::int64_t embd_dim = model_->embedding_dim();
    const std::int64_t n_layers = model_->n_layers();
    const std::int64_t n_heads = model_->n_heads();
    const std::int64_t n_kv_heads = model_->n_kv_heads() > 0 ? model_->n_kv_heads() : n_heads;
    const std::int64_t head_dim = embd_dim / n_heads;
    const std::size_t kv_dim = static_cast<std::size_t>(n_kv_heads * head_dim);

    kv_q8_ng_ = (static_cast<std::size_t>(head_dim) + 63u) / 64u;
    if (kv_q8_ng_ == 0) kv_q8_ng_ = 1;

    if (kv_quant_ == KVQuantMode::Q8) {
        const std::size_t code_page_bytes =
            static_cast<std::size_t>(n_layers) * 2u * page_tokens * kv_dim * sizeof(std::uint8_t);
        const std::size_t scale_page_bytes =
            static_cast<std::size_t>(n_layers) * 2u * page_tokens *
            static_cast<std::size_t>(n_kv_heads) * kv_q8_ng_ * sizeof(std::uint16_t);
        kv_q8_scale_page_bytes_ = scale_page_bytes;
        kv_cache_ = std::make_unique<KVCache>(max_pages * code_page_bytes, code_page_bytes);
        kv_q8_scales_ = std::make_unique<Buffer>(max_pages * scale_page_bytes);
        return true;
    }

    // Pool layout: [max_pages, n_layers, 2 (K,V), page_tokens, kv_dim] in FP16
    const std::size_t page_bytes =
        static_cast<std::size_t>(n_layers) * 2u * page_tokens * kv_dim * sizeof(std::uint16_t);
    const std::size_t total_bytes = max_pages * page_bytes;
    kv_cache_ = std::make_unique<KVCache>(total_bytes, page_bytes);
    return true;
}

bool Runtime::ensure_kv_cache() {
    if (kv_cache_) return true;
    if (model_ && model_->is_qwen4()) return true;
    return init_kv_cache(256, 16);
}

int Runtime::create_sequence() {
    if (!ensure_kv_cache()) return -1;
    int id = next_seq_id_++;
    sequences_[id] = SequenceState{};
    return id;
}

void Runtime::free_sequence(int seq_id) {
    auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return;
    if (kv_cache_) {
        for (std::int32_t phys : it->second.page_table) {
            kv_cache_->free_page(phys);
        }
    }
    if (qwen4_engine_) qwen4_engine_->reset_sequence(seq_id);
    sequences_.erase(it);
}

std::size_t Runtime::sequence_length(int seq_id) const {
    auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return 0;
    return it->second.num_cached_tokens;
}

std::size_t Runtime::kv_free_pages() const {
    return kv_cache_ ? kv_cache_->free_pages() : 0;
}

std::size_t Runtime::kv_total_pages() const {
    return kv_cache_ ? kv_cache_->num_pages() : 0;
}

std::size_t Runtime::kv_page_tokens() const {
    return kv_page_tokens_;
}

bool Runtime::load_model(const std::string& path) {
    gpu_weights_.reset();
    gpu_workspace_.reset();
    cpu_weight_cache_.clear();
    reset_kv_cache();
    model_ = std::make_unique<Model>();
    if (!model_->load_from_gguf(path)) {
        std::cerr << "Runtime: failed to load model " << path << "\n";
        model_loaded_ = false;
        return false;
    }
    model_loaded_ = true;
    std::cout << "Runtime: model loaded from " << path << "\n";
    qwen4_engine_.reset();
#ifdef BATTLEMAGE_USE_SYCL
    qwen4_backend_.reset();
#endif
    if (model_->is_qwen4()) {
        qwen4_engine_ = std::make_unique<Qwen4CpuEngine>();
        if (!qwen4_engine_->init(model_.get())) {
            std::cerr << "Runtime: failed to init Qwen4 engine\n";
            return false;
        }
        std::cout << "Runtime: Qwen4 (qwen4exp) architecture detected — using Qwen4 reference engine (CPU)\n";
#ifdef BATTLEMAGE_USE_SYCL
        if (using_gpu()) {
            auto be = std::make_unique<Qwen4GpuBackend>();
            if (be->init(model_.get(), 8960, true, target_ctx_)) {
                qwen4_engine_->set_linear_backend(be.get());
                std::cout << "Runtime: Qwen4 GPU linear backend active (BMG-Q4 resident + expert LRU)\n";
                qwen4_backend_ = std::move(be);
            } else {
                std::cout << "Runtime: Qwen4 GPU backend unavailable; staying on CPU\n";
            }
        }
#endif
    }
    if (const auto* meta = model_->gguf_meta()) {
        TokenizerGGUFConfig cfg;
        bool has_tokens = false;
        for (const auto& kv : meta->kv) {
            if (kv.key == "tokenizer.ggml.tokens") {
                cfg.tokens = kv.array_values;
                has_tokens = !cfg.tokens.empty();
            } else if (kv.key == "tokenizer.ggml.merges") {
                cfg.merges = kv.array_values;
            } else if (kv.key == "tokenizer.ggml.token_type") {
                cfg.token_types = kv.int_array_values;
            } else if (kv.key == "tokenizer.ggml.model") {
                cfg.model = kv.string_value;
            } else if (kv.key == "tokenizer.ggml.pre") {
                cfg.pre = kv.string_value;
            } else if (kv.key == "tokenizer.ggml.bos_token_id") {
                cfg.bos_id = static_cast<std::int32_t>(kv.int_value);
                if (cfg.bos_id == 0 && cfg.unk_id == 0) cfg.unk_id = 128255;
            } else if (kv.key == "tokenizer.ggml.eos_token_id") {
                cfg.eos_id = static_cast<std::int32_t>(kv.int_value);
            } else if (kv.key == "tokenizer.ggml.unknown_token_id") {
                cfg.unk_id = static_cast<std::int32_t>(kv.int_value);
            } else if (kv.key == "tokenizer.ggml.add_bos_token") {
                cfg.add_bos_token = kv.bool_value;
            } else if (kv.key == "tokenizer.chat_template") {
                cfg.chat_template = kv.string_value;
            }
        }
        if (has_tokens) {
            tokenizer_ = std::make_unique<Tokenizer>();
            if (tokenizer_->load_gguf_bpe(cfg)) {
                std::cout << "Runtime: auto-loaded GGUF byte-level BPE tokenizer ("
                          << cfg.pre << ", " << cfg.tokens.size() << " tokens)\n";
            }
        }
    }
    return true;
}

bool Runtime::load_tokenizer(const std::string& path) {
    tokenizer_ = std::make_unique<Tokenizer>();
    if (!tokenizer_->load_vocab(path)) {
        std::cerr << "Runtime: failed to load tokenizer " << path << "\n";
        return false;
    }
    return true;
}

bool Runtime::ensure_gpu_weights() {
#ifdef BATTLEMAGE_USE_SYCL
    if (gpu_weights_) return true;
    if (!model_ || !model_loaded_ || !using_gpu()) return false;

    const std::string embd_name = "token_embd.weight";
    const std::string lm_head_name = resolve_lm_head_tensor_name(*model_);
    const std::string norm_name = resolve_norm_tensor_name(*model_);
    if (!model_->has_tensor(embd_name) || lm_head_name.empty()) {
        std::cerr << "Runtime GPU: token_embd.weight or lm_head missing\n";
        return false;
    }

    auto gw = std::make_unique<GPUModelWeights>();
    gw->embd_dim = model_->embedding_dim();
    gw->n_heads = model_->n_heads();
    gw->n_kv_heads = model_->n_kv_heads() > 0 ? model_->n_kv_heads() : gw->n_heads;
    gw->head_dim = gw->embd_dim / gw->n_heads;
    gw->rope_theta = model_->rope_theta();
    gw->rms_norm_eps = model_->rms_norm_eps();
    gw->rope_neox = model_->rope_neox();

    std::size_t fp32_bytes = 0;
    if (model_->has_tensor("rope_freqs.weight")) {
        Tensor rf;
        if (model_->load_tensor_f32("rope_freqs.weight", rf) && rf.dtype() == Tensor::DType::F32) {
            gw->rope_freqs_buf = upload_f32_to_device(rf);
            fp32_bytes += static_cast<std::size_t>(rf.numel()) * sizeof(float);
        }
    }

    // Deduplicate tied token_embd / lm_head (saves ~500 MiB VRAM on Llama-3.2-1B/3B!)
    gw->tied_embeddings = !model_->has_tensor("output.weight");
    std::size_t lm_rows = 0;
    if (!stream_weight_matrix(*model_, {lm_head_name}, quant_mode_, gw->lm_head, fp32_bytes, &lm_rows)) {
        std::cerr << "Runtime GPU: failed to stream lm_head (" << lm_head_name << ")\n";
        return false;
    }
    gw->vocab_size = static_cast<std::int64_t>(lm_rows);

    if (!gw->tied_embeddings) {
        if (!stream_weight_matrix(*model_, {embd_name}, quant_mode_, gw->token_embd, fp32_bytes)) {
            std::cerr << "Runtime GPU: failed to stream token_embd.weight\n";
            return false;
        }
    }
    if (!norm_name.empty()) {
        Tensor nt;
        if (model_->load_tensor_f32(norm_name, nt)) {
            gw->output_norm_f32 = upload_f32_to_device(nt);
            fp32_bytes += static_cast<std::size_t>(nt.numel()) * sizeof(float);
        }
    }

    const std::int64_t n_layers = model_->n_layers();
    gw->layers.reserve(static_cast<std::size_t>(n_layers));

    std::size_t total_bytes = gw->token_embd.bytes() + gw->output_norm_f32.size() + gw->lm_head.bytes();
    gw->max_ffn_dim = static_cast<std::size_t>(gw->embd_dim);

    for (std::int64_t layer = 0; layer < n_layers; ++layer) {
        GPUModelWeights::LayerWeights lw;
        const std::string attn_norm_n = resolve_layer_tensor_name(*model_, layer, "attn_norm.weight", "attention_norm.weight");
        const std::string wq_n = resolve_layer_tensor_name(*model_, layer, "attn_q.weight", "attention_wq.weight");
        const std::string wk_n = resolve_layer_tensor_name(*model_, layer, "attn_k.weight", "attention_wk.weight");
        const std::string wv_n = resolve_layer_tensor_name(*model_, layer, "attn_v.weight", "attention_wv.weight");
        const std::string wo_n = resolve_layer_tensor_name(*model_, layer, "attn_output.weight", "attention_wo.weight");

        if (wq_n.empty() || wk_n.empty() || wv_n.empty() || wo_n.empty()) {
            std::cerr << "Runtime GPU: attention weights missing for layer " << layer << "\n";
            return false;
        }

        if (!attn_norm_n.empty()) {
            Tensor nt;
            if (model_->load_tensor_f32(attn_norm_n, nt)) {
                lw.attn_norm = upload_f32_to_device(nt);
                fp32_bytes += static_cast<std::size_t>(nt.numel()) * sizeof(float);
            }
        }
        // Fuse [wq; wk; wv] into one matrix -> 1 launch instead of 3 per layer
        if (!stream_weight_matrix(*model_, {wq_n, wk_n, wv_n}, quant_mode_, lw.wqkv, fp32_bytes) ||
            !stream_weight_matrix(*model_, {wo_n}, quant_mode_, lw.wo, fp32_bytes)) {
            std::cerr << "Runtime GPU: failed streaming attention weights for layer " << layer << "\n";
            return false;
        }

        const std::string ffn_norm_n = resolve_layer_tensor_name(*model_, layer, "ffn_norm.weight", "ffn_norm.weight");
        const std::string w_gate_n = resolve_layer_tensor_name(*model_, layer, "ffn_gate.weight", "feed_forward_w2.weight");
        const std::string w_up_n = resolve_layer_tensor_name(*model_, layer, "ffn_up.weight", "feed_forward_w1.weight");
        const std::string w_down_n = resolve_layer_tensor_name(*model_, layer, "ffn_down.weight", "feed_forward_w3.weight");

        if (!ffn_norm_n.empty()) {
            Tensor nt;
            if (model_->load_tensor_f32(ffn_norm_n, nt)) {
                lw.ffn_norm = upload_f32_to_device(nt);
                fp32_bytes += static_cast<std::size_t>(nt.numel()) * sizeof(float);
            }
        }
        if (!w_gate_n.empty() && !w_up_n.empty() && !w_down_n.empty()) {
            std::size_t gu_rows = 0;
            if (!stream_weight_matrix(*model_, {w_gate_n, w_up_n}, quant_mode_, lw.w_gate_up, fp32_bytes, &gu_rows) ||
                !stream_weight_matrix(*model_, {w_down_n}, quant_mode_, lw.w_down, fp32_bytes)) {
                std::cerr << "Runtime GPU: failed streaming FFN weights for layer " << layer << "\n";
                return false;
            }
            lw.ffn_dim = static_cast<std::int64_t>(gu_rows / 2);
            if (static_cast<std::size_t>(lw.ffn_dim) > gw->max_ffn_dim) {
                gw->max_ffn_dim = static_cast<std::size_t>(lw.ffn_dim);
            }
            lw.has_ffn = true;
        }

        total_bytes += lw.bytes();
        gw->layers.push_back(std::move(lw));
    }

    gw->total_bytes = total_bytes;
    gw->fp32_equiv_bytes = fp32_bytes;
    double ratio = total_bytes > 0 ? static_cast<double>(fp32_bytes) / static_cast<double>(total_bytes) : 1.0;

    std::cout << "Runtime: uploaded " << n_layers << " layer(s) to GPU ["
              << quant_mode_name(quant_mode_) << "] — "
              << total_bytes << " bytes VRAM ("
              << std::fixed << std::setprecision(2) << ratio << "x vs FP32)\n";

    gpu_weights_ = std::move(gw);
    gpu_workspace_ = std::make_unique<GPUWorkspace>();
    return true;
#else
    return false;
#endif
}

bool Runtime::forward_gpu(const std::vector<std::int32_t>& tokens, std::vector<float>& logits) {
#ifdef BATTLEMAGE_USE_SYCL
    if (!ensure_gpu_weights() || tokens.empty()) return false;

    const auto& gw = *gpu_weights_;
    const std::size_t seq_len = tokens.size();
    const std::size_t embd_dim = static_cast<std::size_t>(gw.embd_dim);
    const std::size_t n_heads = static_cast<std::size_t>(gw.n_heads);
    const std::size_t n_kv_heads = static_cast<std::size_t>(gw.n_kv_heads);
    const std::size_t head_dim = static_cast<std::size_t>(gw.head_dim);
    const std::size_t kv_dim = n_kv_heads * head_dim;
    const std::size_t vocab_size = static_cast<std::size_t>(gw.vocab_size);

    std::size_t max_ffn_dim = embd_dim;
    for (const auto& lw : gw.layers) {
        if (lw.has_ffn && static_cast<std::size_t>(lw.ffn_dim) > max_ffn_dim) {
            max_ffn_dim = static_cast<std::size_t>(lw.ffn_dim);
        }
    }

    const std::size_t qkv_dim = embd_dim + 2 * kv_dim;
    Buffer tok_buf(seq_len * sizeof(std::int32_t));
    tok_buf.host_to_device(tokens.data(), seq_len * sizeof(std::int32_t));

    Buffer hidden(seq_len * embd_dim * sizeof(float));
    Buffer normed_f16(seq_len * embd_dim * sizeof(std::uint16_t));
    Buffer qkv_buf(seq_len * qkv_dim * sizeof(float));
    Buffer q_buf(seq_len * embd_dim * sizeof(float));
    Buffer k_buf(seq_len * kv_dim * sizeof(float));
    Buffer v_buf(seq_len * kv_dim * sizeof(float));
    Buffer attn_out(seq_len * embd_dim * sizeof(float));
    Buffer attn_out_f16(seq_len * embd_dim * sizeof(std::uint16_t));
    Buffer attn_proj(seq_len * embd_dim * sizeof(float));

    Buffer ffn_gu(seq_len * 2 * max_ffn_dim * sizeof(float));
    Buffer ffn_act_f16(seq_len * max_ffn_dim * sizeof(std::uint16_t));
    Buffer ffn_down(seq_len * embd_dim * sizeof(float));

    Buffer logits_buf(seq_len * vocab_size * sizeof(float));

    auto* hidden_p = static_cast<float*>(hidden.data());
    auto* normed_f16_p = static_cast<std::uint16_t*>(normed_f16.data());
    auto* qkv_p = static_cast<float*>(qkv_buf.data());
    auto* q_p = static_cast<float*>(q_buf.data());
    auto* k_p = static_cast<float*>(k_buf.data());
    auto* v_p = static_cast<float*>(v_buf.data());
    auto* attn_out_p = static_cast<float*>(attn_out.data());
    auto* attn_out_f16_p = static_cast<std::uint16_t*>(attn_out_f16.data());
    auto* attn_proj_p = static_cast<float*>(attn_proj.data());
    auto* ffn_gu_p = static_cast<float*>(ffn_gu.data());
    auto* ffn_act_f16_p = static_cast<std::uint16_t*>(ffn_act_f16.data());
    auto* ffn_down_p = static_cast<float*>(ffn_down.data());
    auto* logits_p = static_cast<float*>(logits_buf.data());

    dispatch_embedding_from_weight(
        static_cast<const std::int32_t*>(tok_buf.data()),
        gw.tied_embeddings ? gw.lm_head : gw.token_embd,
        hidden_p, seq_len);

    for (std::size_t layer = 0; layer < gw.layers.size(); ++layer) {
        const auto& lw = gw.layers[layer];
        const float* an_p = lw.attn_norm.data()
            ? static_cast<const float*>(lw.attn_norm.data()) : nullptr;
        if (layer == 0) {
            kernel_rms_norm_to_f16(hidden_p, normed_f16_p, an_p, seq_len, embd_dim, gw.rms_norm_eps);
        } else {
            kernel_add_rms_norm_to_f16(hidden_p, ffn_down_p, normed_f16_p, an_p, seq_len, embd_dim, gw.rms_norm_eps);
        }

        dispatch_linear_gpu(normed_f16_p, lw.wqkv, qkv_p, seq_len);
        kernel_split_qkv_f32(qkv_p, q_p, k_p, v_p, seq_len, embd_dim, kv_dim);

        const float* rope_freqs_p = gw.rope_freqs_buf.data()
            ? static_cast<const float*>(gw.rope_freqs_buf.data()) : nullptr;
        kernel_rope_f32(q_p, k_p, seq_len, n_heads, n_kv_heads, head_dim, 0,
                        gw.rope_theta, rope_freqs_p, gw.rope_neox);
        kernel_attention_gqa_f32(q_p, k_p, v_p, attn_out_p, seq_len, n_heads, n_kv_heads, head_dim);

        kernel_f32_to_f16(attn_out_p, attn_out_f16_p, seq_len * embd_dim);
        dispatch_linear_gpu(attn_out_f16_p, lw.wo, attn_proj_p, seq_len);

        if (!lw.has_ffn) {
            kernel_add_f32(hidden_p, attn_proj_p, seq_len * embd_dim);
            continue;
        }

        const std::size_t ffn_dim = static_cast<std::size_t>(lw.ffn_dim);
        const float* fn_p = lw.ffn_norm.data()
            ? static_cast<const float*>(lw.ffn_norm.data()) : nullptr;
        kernel_add_rms_norm_to_f16(hidden_p, attn_proj_p, normed_f16_p, fn_p, seq_len, embd_dim, gw.rms_norm_eps);

        if (lw.w_gate_up.mode == QuantMode::Q4 &&
            (seq_len == 1 ||
             ((embd_dim % 128 == 0) && (ffn_dim % 128 == 0) &&
              ((seq_len >= 128 && seq_len % 128 == 0) ||
               (seq_len >= 64 && seq_len % 64 == 0))))) {
            kernel_linear_q4_gate_up_swiglu_f16(
                normed_f16_p,
                static_cast<const std::uint32_t*>(lw.w_gate_up.data.data()),
                static_cast<const std::uint16_t*>(lw.w_gate_up.scales.data()),
                ffn_act_f16_p, seq_len, embd_dim, ffn_dim);
        } else {
            dispatch_linear_gpu(normed_f16_p, lw.w_gate_up, ffn_gu_p, seq_len);
            kernel_swiglu_split_to_f16(ffn_gu_p, ffn_act_f16_p, seq_len, ffn_dim);
        }
        dispatch_linear_gpu(ffn_act_f16_p, lw.w_down, ffn_down_p, seq_len);
        if (layer + 1 == gw.layers.size()) {
            kernel_add_f32(hidden_p, ffn_down_p, seq_len * embd_dim);
        }
    }

    const float* out_n_p = gw.output_norm_f32.data()
        ? static_cast<const float*>(gw.output_norm_f32.data()) : nullptr;
    kernel_rms_norm_to_f16(hidden_p, normed_f16_p, out_n_p, seq_len, embd_dim, gw.rms_norm_eps);
    dispatch_linear_gpu(normed_f16_p, gw.lm_head, logits_p, seq_len);

    device_synchronize();
    logits.resize(seq_len * vocab_size);
    logits_buf.device_to_host(logits.data(), seq_len * vocab_size * sizeof(float));
    return true;
#else
    (void)tokens;
    (void)logits;
    return false;
#endif
}

const float* Runtime::cpu_f32_tensor(const std::string& name) {
    if (const auto* t = model_->get_tensor(name)) {
        if (t->dtype() == Tensor::DType::F32) return static_cast<const float*>(t->data());
    }
    auto it = cpu_weight_cache_.find(name);
    if (it != cpu_weight_cache_.end()) {
        return static_cast<const float*>(it->second.data());
    }
    Tensor t;
    if (!model_->load_tensor_f32(name, t)) return nullptr;
    if (t.dtype() != Tensor::DType::F32) return nullptr;
    auto res = cpu_weight_cache_.emplace(name, std::move(t));
    return static_cast<const float*>(res.first->second.data());
}

bool Runtime::forward_cpu(const std::vector<std::int32_t>& tokens, std::vector<float>& logits) {
    if (!model_ || !model_loaded_ || tokens.empty()) return false;

    const int64_t embd_dim = model_->embedding_dim();
    const int64_t n_layers = model_->n_layers();
    const int64_t n_heads = model_->n_heads();
    const int64_t n_kv_heads = model_->n_kv_heads() > 0 ? model_->n_kv_heads() : n_heads;
    const int64_t head_dim = embd_dim / n_heads;
    const int64_t kv_dim = n_kv_heads * head_dim;
    const int64_t gqa_group = n_heads / n_kv_heads;
    const int seq_len = static_cast<int>(tokens.size());
    const float rms_eps = model_->rms_norm_eps();

    const auto* embd_t = model_->get_tensor("token_embd.weight");
    const auto* embd_info = model_->get_tensor_info("token_embd.weight");
    const float* embd = cpu_f32_tensor("token_embd.weight");
    if (!embd) {
        std::cerr << "Runtime: token_embd.weight not found\n";
        return false;
    }

    const int vocab_size = static_cast<int>(
        embd_t ? embd_t->shape()[0] : (embd_info ? embd_info->dims[0] : 0));
    std::vector<float> hidden(seq_len * embd_dim, 0.0f);
    for (int i = 0; i < seq_len; ++i) {
        int tok = tokens[i];
        if (tok < 0 || tok >= vocab_size) continue;
        const float* emb_row = embd + tok * embd_dim;
        for (int64_t d = 0; d < embd_dim; ++d) hidden[i * embd_dim + d] = emb_row[d];
    }

    for (int64_t layer = 0; layer < n_layers; ++layer) {
        std::vector<float> normed(seq_len * embd_dim, 0.0f);
        const std::string an_name = model_->has_tensor("blk." + std::to_string(layer) + ".attn_norm.weight")
            ? ("blk." + std::to_string(layer) + ".attn_norm.weight")
            : ("layers." + std::to_string(layer) + ".attention_norm.weight");
        const float* attn_norm_w = cpu_f32_tensor(an_name);
        for (int i = 0; i < seq_len; ++i) {
            CPUKernels::rms_norm_f32(&hidden[i * embd_dim], &normed[i * embd_dim],
                                     attn_norm_w, embd_dim, rms_eps);
        }

        const std::string pfx = model_->has_tensor("blk." + std::to_string(layer) + ".attn_q.weight")
            ? ("blk." + std::to_string(layer) + ".") : ("layers." + std::to_string(layer) + ".");
        const float* wq = cpu_f32_tensor(pfx + (pfx[0] == 'b' ? "attn_q.weight" : "attention_wq.weight"));
        const float* wk = cpu_f32_tensor(pfx + (pfx[0] == 'b' ? "attn_k.weight" : "attention_wk.weight"));
        const float* wv = cpu_f32_tensor(pfx + (pfx[0] == 'b' ? "attn_v.weight" : "attention_wv.weight"));
        const float* wo = cpu_f32_tensor(pfx + (pfx[0] == 'b' ? "attn_output.weight" : "attention_wo.weight"));

        if (!wq || !wk || !wv || !wo) {
            std::cerr << "Runtime: attention weights missing for layer " << layer << "\n";
            return false;
        }

        std::vector<float> q(seq_len * embd_dim, 0.0f);
        std::vector<float> k(seq_len * kv_dim, 0.0f);
        std::vector<float> v(seq_len * kv_dim, 0.0f);

        for (int i = 0; i < seq_len; ++i) {
            CPUKernels::linear_f32(&normed[i * embd_dim], wq, nullptr, &q[i * embd_dim],
                                   embd_dim, embd_dim);
            CPUKernels::linear_f32(&normed[i * embd_dim], wk, nullptr, &k[i * kv_dim],
                                   embd_dim, kv_dim);
            CPUKernels::linear_f32(&normed[i * embd_dim], wv, nullptr, &v[i * kv_dim],
                                   embd_dim, kv_dim);
        }

        CPUKernels::rope_strided_f32(q.data(), k.data(), seq_len, n_heads, n_kv_heads,
                                     head_dim, 0, model_->rope_theta(),
                                     model_->rope_freqs_data(), model_->rope_neox());

        std::vector<float> attn_out(seq_len * embd_dim, 0.0f);
        for (int64_t h = 0; h < n_heads; ++h) {
            const int64_t kv_h = h / gqa_group;
            std::vector<float> q_head(seq_len * head_dim);
            std::vector<float> k_head(seq_len * head_dim);
            std::vector<float> v_head(seq_len * head_dim);
            std::vector<float> out_head(seq_len * head_dim);

            for (int i = 0; i < seq_len; ++i) {
                for (int64_t d = 0; d < head_dim; ++d) {
                    q_head[i * head_dim + d] = q[i * embd_dim + h * head_dim + d];
                    k_head[i * head_dim + d] = k[i * kv_dim + kv_h * head_dim + d];
                    v_head[i * head_dim + d] = v[i * kv_dim + kv_h * head_dim + d];
                }
            }

            CPUKernels::attention_f32(q_head.data(), k_head.data(), v_head.data(),
                                      out_head.data(), seq_len, head_dim);

            for (int i = 0; i < seq_len; ++i) {
                for (int64_t d = 0; d < head_dim; ++d) {
                    attn_out[i * embd_dim + h * head_dim + d] = out_head[i * head_dim + d];
                }
            }
        }

        std::vector<float> attn_proj(seq_len * embd_dim, 0.0f);
        for (int i = 0; i < seq_len; ++i) {
            CPUKernels::linear_f32(&attn_out[i * embd_dim], wo, nullptr,
                                   &attn_proj[i * embd_dim], embd_dim, embd_dim);
        }
        for (int i = 0; i < seq_len * embd_dim; ++i) hidden[i] += attn_proj[i];

        std::fill(normed.begin(), normed.end(), 0.0f);
        const std::string fn_name = model_->has_tensor("blk." + std::to_string(layer) + ".ffn_norm.weight")
            ? ("blk." + std::to_string(layer) + ".ffn_norm.weight")
            : ("layers." + std::to_string(layer) + ".ffn_norm.weight");
        const float* ffn_norm_w = cpu_f32_tensor(fn_name);
        for (int i = 0; i < seq_len; ++i) {
            CPUKernels::rms_norm_f32(&hidden[i * embd_dim], &normed[i * embd_dim],
                                     ffn_norm_w, embd_dim, rms_eps);
        }

        const float* w_up = cpu_f32_tensor(pfx + (pfx[0] == 'b' ? "ffn_up.weight" : "feed_forward_w1.weight"));
        const float* w_gate = cpu_f32_tensor(pfx + (pfx[0] == 'b' ? "ffn_gate.weight" : "feed_forward_w2.weight"));
        const float* w_down = cpu_f32_tensor(pfx + (pfx[0] == 'b' ? "ffn_down.weight" : "feed_forward_w3.weight"));

        if (!w_up || !w_gate || !w_down) {
            continue;
        }

        const int64_t ffn_dim = model_->ffn_dim() > 0 ? model_->ffn_dim() : embd_dim * 4;
        std::vector<float> ffn_up(seq_len * ffn_dim, 0.0f);
        std::vector<float> ffn_gate(seq_len * ffn_dim, 0.0f);
        std::vector<float> ffn_act(seq_len * ffn_dim, 0.0f);
        std::vector<float> ffn_down(seq_len * embd_dim, 0.0f);

        for (int i = 0; i < seq_len; ++i) {
            CPUKernels::linear_f32(&normed[i * embd_dim], w_up, nullptr, &ffn_up[i * ffn_dim],
                                   embd_dim, ffn_dim);
            CPUKernels::linear_f32(&normed[i * embd_dim], w_gate, nullptr, &ffn_gate[i * ffn_dim],
                                   embd_dim, ffn_dim);
            for (int64_t d = 0; d < ffn_dim; ++d) {
                float g = ffn_gate[i * ffn_dim + d];
                float s = g / (1.0f + std::exp(-g));
                ffn_act[i * ffn_dim + d] = s * ffn_up[i * ffn_dim + d];
            }
            CPUKernels::linear_f32(&ffn_act[i * ffn_dim], w_down, nullptr,
                                   &ffn_down[i * embd_dim], ffn_dim, embd_dim);
        }

        for (int i = 0; i < seq_len * embd_dim; ++i) hidden[i] += ffn_down[i];
    }

    std::vector<float> final_normed(seq_len * embd_dim, 0.0f);
    const float* final_norm_w = cpu_f32_tensor(
        model_->has_tensor("output_norm.weight") ? "output_norm.weight" : "norm.weight");
    for (int i = 0; i < seq_len; ++i) {
        CPUKernels::rms_norm_f32(&hidden[i * embd_dim], &final_normed[i * embd_dim],
                                 final_norm_w, embd_dim, rms_eps);
    }

    const float* lm_head = cpu_f32_tensor(
        model_->has_tensor("output.weight") ? "output.weight" : "token_embd.weight");
    logits.resize(seq_len * vocab_size, 0.0f);
    for (int i = 0; i < seq_len; ++i) {
        CPUKernels::linear_f32(&final_normed[i * embd_dim], lm_head, nullptr,
                               &logits[i * vocab_size], embd_dim, vocab_size);
    }

    return true;
}

bool Runtime::forward_batch_paged(const BatchStepInput& batch,
                                  std::vector<std::vector<float>>& last_logits_per_seq) {
    return forward_batch_paged_impl(batch, &last_logits_per_seq, nullptr);
}

bool Runtime::forward_batch_paged_argmax(const BatchStepInput& batch,
                                         std::vector<std::int32_t>& next_tokens_per_seq) {
    return forward_batch_paged_impl(batch, nullptr, &next_tokens_per_seq);
}

bool Runtime::forward_batch_paged_impl(const BatchStepInput& batch,
                                       std::vector<std::vector<float>>* last_logits_per_seq,
                                       std::vector<std::int32_t>* next_tokens_per_seq) {
    if (!model_ || !model_loaded_) return false;
    const std::size_t B = batch.seq_ids.size();
    if (B == 0 || B != batch.token_chunks.size()) return false;

    // Qwen4 (qwen4exp) hybrid model path: Hyper-Connections, Gated DeltaNet, QSA, PLE, MoE
    if (model_->is_qwen4() && qwen4_engine_) {
        if (last_logits_per_seq) last_logits_per_seq->resize(B);
        if (next_tokens_per_seq) next_tokens_per_seq->resize(B);
        for (std::size_t s = 0; s < B; ++s) {
            const int seq_id = batch.seq_ids[s];
            auto it = sequences_.find(seq_id);
            if (it == sequences_.end() || batch.token_chunks[s].empty()) return false;
            // Ensure DFlash context ring has prefill taps before decoding (supports any direct caller of forward_batch_paged
            // after prefill_prompt, as well as generate_stream, without double-ingesting if already ingested).
            if (next_tokens_per_seq && !last_logits_per_seq &&
                using_gpu() && qwen4_engine_->has_backend() && batch.token_chunks[s].size() == 1) {
                // Greedy decode fast path: GPU argmax LM head (4-byte D2H instead of 1 MB).
                std::int32_t got = -1;
                if (qwen4_engine_->forward_token_argmax(seq_id, batch.token_chunks[s][0], std::span<float>(), got)) {
                    it->second.num_cached_tokens += batch.token_chunks[s].size();
                    (*next_tokens_per_seq)[s] = got;
                    continue;
                }
            }
            std::vector<float> last_logits;
            if (!qwen4_engine_->forward(batch.token_chunks[s], last_logits, seq_id)) return false;
            it->second.num_cached_tokens += batch.token_chunks[s].size();
            if (last_logits_per_seq) {
                (*last_logits_per_seq)[s] = last_logits;
            }
            if (next_tokens_per_seq) {
                auto mit = std::max_element(last_logits.begin(), last_logits.end());
                (*next_tokens_per_seq)[s] = static_cast<std::int32_t>(std::distance(last_logits.begin(), mit));
            }
        }
        return true;
    }
    if (!ensure_kv_cache()) return false;

    const std::size_t page_tokens = kv_page_tokens_;

    // Pre-validate sequences and compute total additional KV pages required BEFORE mutating state
    std::size_t needed_pages = 0;
    std::size_t num_rows = 0;
    std::size_t max_pages_per_seq = 1;

    for (std::size_t s = 0; s < B; ++s) {
        auto it = sequences_.find(batch.seq_ids[s]);
        if (it == sequences_.end() || batch.token_chunks[s].empty()) {
            return false;
        }
        const std::size_t old_len = it->second.num_cached_tokens;
        const std::size_t new_len = old_len + batch.token_chunks[s].size();
        const std::size_t total_pages_needed = (new_len + page_tokens - 1) / page_tokens;
        if (total_pages_needed > it->second.page_table.size()) {
            needed_pages += total_pages_needed - it->second.page_table.size();
        }
        if (total_pages_needed > max_pages_per_seq) {
            max_pages_per_seq = total_pages_needed;
        }
        num_rows += batch.token_chunks[s].size();
    }

    if (needed_pages > kv_cache_->free_pages()) {
        return false;
    }

    // Allocate required pages and build flat row-tagged metadata
    std::vector<std::int32_t> flat_tokens;
    std::vector<std::int32_t> flat_positions;
    std::vector<std::int32_t> flat_row_seq_ids;
    std::vector<std::int32_t> flat_slot_pages;
    std::vector<std::int32_t> flat_slot_offsets;
    std::vector<std::size_t> last_row_index(B, 0);
    std::vector<std::int32_t> block_tables(B * max_pages_per_seq, 0);

    flat_tokens.reserve(num_rows);
    flat_positions.reserve(num_rows);
    flat_row_seq_ids.reserve(num_rows);
    flat_slot_pages.reserve(num_rows);
    flat_slot_offsets.reserve(num_rows);

    for (std::size_t s = 0; s < B; ++s) {
        auto& seq = sequences_.at(batch.seq_ids[s]);
        const auto& chunk = batch.token_chunks[s];
        const std::size_t old_len = seq.num_cached_tokens;
        const std::size_t new_len = old_len + chunk.size();
        const std::size_t total_pages_needed = (new_len + page_tokens - 1) / page_tokens;

        while (seq.page_table.size() < total_pages_needed) {
            int p = kv_cache_->allocate_page();
            if (p < 0) return false;
            seq.page_table.push_back(p);
        }
        for (std::size_t lp = 0; lp < seq.page_table.size(); ++lp) {
            block_tables[s * max_pages_per_seq + lp] = seq.page_table[lp];
        }
        for (std::size_t i = 0; i < chunk.size(); ++i) {
            const std::size_t pos = old_len + i;
            flat_tokens.push_back(chunk[i]);
            flat_positions.push_back(static_cast<std::int32_t>(pos));
            flat_row_seq_ids.push_back(static_cast<std::int32_t>(s));
            flat_slot_pages.push_back(seq.page_table[pos / page_tokens]);
            flat_slot_offsets.push_back(static_cast<std::int32_t>(pos % page_tokens));
        }
        last_row_index[s] = flat_tokens.size() - 1;
    }

#ifdef BATTLEMAGE_USE_SYCL
    if (using_gpu() && kv_cache_->is_device()) {
        if (!ensure_gpu_weights()) return false;
        const auto& gw = *gpu_weights_;
        const std::size_t embd_dim = static_cast<std::size_t>(gw.embd_dim);
        const std::size_t n_layers = gw.layers.size();
        const std::size_t n_heads = static_cast<std::size_t>(gw.n_heads);
        const std::size_t n_kv_heads = static_cast<std::size_t>(gw.n_kv_heads);
        const std::size_t head_dim = static_cast<std::size_t>(gw.head_dim);
        const std::size_t kv_dim = n_kv_heads * head_dim;
        const std::size_t vocab_size = static_cast<std::size_t>(gw.vocab_size);
        const bool do_argmax = (next_tokens_per_seq != nullptr);
        const bool is_decode_step = (num_rows == B && B <= 8);

        // Round block-table stride up to a stable cap during decode so SYCL command_graph
        // never invalidates as sequences cross KV page boundaries.
        std::size_t bt_stride = max_pages_per_seq;
        if (is_decode_step) {
            std::size_t cap = 64;
            while (cap < max_pages_per_seq) cap *= 2;
            bt_stride = std::min(cap, kv_cache_->num_pages());
            if (bt_stride < max_pages_per_seq) bt_stride = max_pages_per_seq;
        }

        const std::size_t off_tok = 0;
        const std::size_t off_pos = off_tok + num_rows;
        const std::size_t off_rseq = off_pos + num_rows;
        const std::size_t off_spage = off_rseq + num_rows;
        const std::size_t off_soff = off_spage + num_rows;
        const std::size_t off_last_rows = off_soff + num_rows;
        const std::size_t off_bt = off_last_rows + B;
        const std::size_t total_meta_ints = off_bt + B * bt_stride;

        if (!gpu_workspace_) gpu_workspace_ = std::make_unique<GPUWorkspace>();
        auto& ws = *gpu_workspace_;
        ws.ensure(num_rows, B, total_meta_ints, embd_dim, kv_dim, gw.max_ffn_dim, vocab_size);

        // Pack all metadata into ONE pinned host buffer -> ONE async memcpy per step
        std::int32_t* mh = ws.meta_host;
        std::memcpy(mh + off_tok, flat_tokens.data(), num_rows * sizeof(std::int32_t));
        std::memcpy(mh + off_pos, flat_positions.data(), num_rows * sizeof(std::int32_t));
        std::memcpy(mh + off_rseq, flat_row_seq_ids.data(), num_rows * sizeof(std::int32_t));
        std::memcpy(mh + off_spage, flat_slot_pages.data(), num_rows * sizeof(std::int32_t));
        std::memcpy(mh + off_soff, flat_slot_offsets.data(), num_rows * sizeof(std::int32_t));
        for (std::size_t s = 0; s < B; ++s) {
            mh[off_last_rows + s] = static_cast<std::int32_t>(last_row_index[s]);
            const auto& seq_pt = sequences_.at(batch.seq_ids[s]).page_table;
            std::memcpy(mh + off_bt + s * bt_stride, seq_pt.data(),
                        seq_pt.size() * sizeof(std::int32_t));
        }

        const std::int32_t* md = ws.meta_dev;
        const std::int32_t* tok_p = md + off_tok;
        const std::int32_t* pos_p = md + off_pos;
        const std::int32_t* rseq_p = md + off_rseq;
        const std::int32_t* spage_p = md + off_spage;
        const std::int32_t* soff_p = md + off_soff;
        const std::int32_t* last_rows_p = md + off_last_rows;
        const std::int32_t* bt_p = md + off_bt;

        auto* hidden_p = static_cast<float*>(ws.hidden.data());
        auto* normed_f16_p = static_cast<std::uint16_t*>(ws.normed_f16.data());
        auto* qkv_p = static_cast<float*>(ws.qkv.data());
        auto* q_p = static_cast<float*>(ws.q.data());
        auto* q_f16_p = static_cast<std::uint16_t*>(ws.q_f16.data());
        auto* attn_out_f16_p = static_cast<std::uint16_t*>(ws.attn_out_f16.data());
        auto* attn_proj_p = static_cast<float*>(ws.attn_proj.data());
        auto* ffn_gu_p = static_cast<float*>(ws.ffn_gu.data());
        auto* ffn_act_f16_p = static_cast<std::uint16_t*>(ws.ffn_act_f16.data());
        auto* ffn_down_p = static_cast<float*>(ws.ffn_down.data());
        auto* last_hidden_p = static_cast<float*>(ws.last_hidden.data());
        auto* last_normed_f16_p = static_cast<std::uint16_t*>(ws.last_normed_f16.data());
        auto* logits_p = static_cast<float*>(ws.logits.data());
        auto* argmax_p = static_cast<std::int32_t*>(ws.argmax_out.data());
        auto* kv_pool_p = static_cast<std::uint16_t*>(kv_cache_->pool_base());
        const bool kv_q8 = (kv_quant_ == KVQuantMode::Q8 && kv_q8_scales_ != nullptr);
        auto* kv_code_p = static_cast<std::uint8_t*>(kv_cache_->pool_base());
        auto* kv_scale_p = kv_q8 ? static_cast<std::uint16_t*>(kv_q8_scales_->data()) : nullptr;

        auto emit_kernels = [&]() {
            dispatch_embedding_from_weight(
                tok_p, gw.tied_embeddings ? gw.lm_head : gw.token_embd,
                hidden_p, num_rows);

            for (std::size_t layer = 0; layer < n_layers; ++layer) {
                const auto& lw = gw.layers[layer];
                const float* an_p = lw.attn_norm.data()
                    ? static_cast<const float*>(lw.attn_norm.data()) : nullptr;
                if (layer == 0) {
                    kernel_rms_norm_to_f16(hidden_p, normed_f16_p, an_p, num_rows, embd_dim, gw.rms_norm_eps);
                } else {
                    kernel_add_rms_norm_to_f16(hidden_p, ffn_down_p, normed_f16_p, an_p, num_rows, embd_dim, gw.rms_norm_eps);
                }

                // 1 fused QKV matmul instead of 3
                dispatch_linear_gpu(normed_f16_p, lw.wqkv, qkv_p, num_rows);

                // 1 fused RoPE + KV cache write (FP16 or KV-Q8), also emits q_f16 for XMX prefill
                const float* rope_freqs_p = gw.rope_freqs_buf.data()
                    ? static_cast<const float*>(gw.rope_freqs_buf.data()) : nullptr;
                if (kv_q8) {
                    // Q8 attention path reads f32 q_p directly, so no FP16 Q copy is needed.
                    kernel_rope_qkv_and_kv_write_q8(
                        qkv_p, q_p, kv_code_p, kv_scale_p, pos_p, spage_p, soff_p,
                        num_rows, layer, n_layers, page_tokens, n_heads, n_kv_heads, head_dim,
                        gw.rope_theta, nullptr, rope_freqs_p, gw.rope_neox);
                    kernel_paged_attention_q8_f16_out(
                        q_p, kv_code_p, kv_scale_p, rseq_p, pos_p, bt_p, attn_out_f16_p,
                        num_rows, bt_stride, layer, n_layers, page_tokens, n_heads, n_kv_heads, head_dim);
                } else {
                    kernel_rope_qkv_and_kv_write_f16(
                        qkv_p, q_p, kv_pool_p, pos_p, spage_p, soff_p,
                        num_rows, layer, n_layers, page_tokens, n_heads, n_kv_heads, head_dim,
                        gw.rope_theta, is_decode_step ? nullptr : q_f16_p,
                        rope_freqs_p, gw.rope_neox);

                    // FlashAttention-2 XMX (prefill) / FlashDecoding Split-K (decode), direct FP16 output
                    kernel_paged_attention_f16_out(
                        q_p, kv_pool_p, rseq_p, pos_p, bt_p, attn_out_f16_p,
                        num_rows, bt_stride, layer, n_layers, page_tokens, n_heads, n_kv_heads, head_dim,
                        is_decode_step ? nullptr : q_f16_p);
                }

                dispatch_linear_gpu(attn_out_f16_p, lw.wo, attn_proj_p, num_rows);

                if (!lw.has_ffn) {
                    kernel_add_f32(hidden_p, attn_proj_p, num_rows * embd_dim);
                    continue;
                }

                const std::size_t ffn_dim = static_cast<std::size_t>(lw.ffn_dim);
                const float* fn_p = lw.ffn_norm.data()
                    ? static_cast<const float*>(lw.ffn_norm.data()) : nullptr;
                kernel_add_rms_norm_to_f16(hidden_p, attn_proj_p, normed_f16_p, fn_p, num_rows, embd_dim, gw.rms_norm_eps);

                if (lw.w_gate_up.mode == QuantMode::Q4 &&
                    (num_rows == 1 ||
                     ((embd_dim % 128 == 0) && (ffn_dim % 128 == 0) &&
                      ((num_rows >= 128 && num_rows % 128 == 0) ||
                       (num_rows >= 64 && num_rows % 64 == 0))))) {
                    kernel_linear_q4_gate_up_swiglu_f16(
                        normed_f16_p,
                        static_cast<const std::uint32_t*>(lw.w_gate_up.data.data()),
                        static_cast<const std::uint16_t*>(lw.w_gate_up.scales.data()),
                        ffn_act_f16_p, num_rows, embd_dim, ffn_dim);
                } else {
                    dispatch_linear_gpu(normed_f16_p, lw.w_gate_up, ffn_gu_p, num_rows);
                    kernel_swiglu_split_to_f16(ffn_gu_p, ffn_act_f16_p, num_rows, ffn_dim);
                }
                dispatch_linear_gpu(ffn_act_f16_p, lw.w_down, ffn_down_p, num_rows);
                if (layer + 1 == n_layers) {
                    kernel_add_f32(hidden_p, ffn_down_p, num_rows * embd_dim);
                }
            }

            const float* out_n_p = gw.output_norm_f32.data()
                ? static_cast<const float*>(gw.output_norm_f32.data()) : nullptr;
            if (is_decode_step) {
                kernel_rms_norm_to_f16(hidden_p, last_normed_f16_p, out_n_p, B, embd_dim, gw.rms_norm_eps);
            } else {
                kernel_gather_rows_f32(hidden_p, last_rows_p, last_hidden_p, B, embd_dim);
                kernel_rms_norm_to_f16(last_hidden_p, last_normed_f16_p, out_n_p, B, embd_dim, gw.rms_norm_eps);
            }
            dispatch_linear_gpu(last_normed_f16_p, gw.lm_head, logits_p, B);

            if (do_argmax) {
                kernel_argmax_f32(logits_p, argmax_p, B, vocab_size);
            }
        };

        auto& q_sycl = get_sycl_queue();
        q_sycl.memcpy(ws.meta_dev, ws.meta_host, total_meta_ints * sizeof(std::int32_t));

        bool launched_via_graph = false;
        if (is_decode_step && do_argmax && !ws.graph_disabled) {
            const bool key_match = (ws.graph_b == B &&
                                    ws.graph_max_pages == bt_stride &&
                                    ws.graph_kv_ptr == kv_pool_p &&
                                    ws.graph_gw_ptr == &gw &&
                                    ws.graph_alloc_gen == ws.alloc_gen &&
                                    ws.graph_argmax == do_argmax);
            if (!key_match) {
                ws.invalidate_graph();
                ws.graph_b = B;
                ws.graph_max_pages = bt_stride;
                ws.graph_kv_ptr = kv_pool_p;
                ws.graph_gw_ptr = &gw;
                ws.graph_alloc_gen = ws.alloc_gen;
                ws.graph_argmax = do_argmax;
            }
            if (ws.decode_graph) {
                try {
                    q_sycl.ext_oneapi_graph(*ws.decode_graph);
                    launched_via_graph = true;
                } catch (const std::exception& e) {
                    std::cerr << "Runtime: SYCL command_graph replay failed (" << e.what()
                              << "), falling back to eager launch\n";
                    ws.decode_graph.reset();
                    ws.graph_disabled = true;
                }
            } else if (ws.graph_warmed) {
                try {
                    namespace syclexp = sycl::ext::oneapi::experimental;
                    q_sycl.wait_and_throw();
                    syclexp::command_graph<syclexp::graph_state::modifiable> g(
                        q_sycl.get_context(), q_sycl.get_device(),
                        {syclexp::property::graph::assume_buffer_outlives_graph{}});
                    g.begin_recording(q_sycl);
                    emit_kernels();
                    g.end_recording();
                    auto exec = g.finalize();
                    ws.decode_graph = std::make_unique<GPUWorkspace::ExecGraph>(std::move(exec));
                    q_sycl.ext_oneapi_graph(*ws.decode_graph);
                    launched_via_graph = true;
                } catch (const std::exception& e) {
                    std::cerr << "Runtime: SYCL command_graph record failed (" << e.what()
                              << "), falling back to eager launch\n";
                    ws.decode_graph.reset();
                    ws.graph_disabled = true;
                }
            } else {
                ws.graph_warmed = true;
            }
        }

        if (!launched_via_graph) {
            emit_kernels();
        }

        if (do_argmax) {
            next_tokens_per_seq->resize(B);
            ws.argmax_out.device_to_host(next_tokens_per_seq->data(), B * sizeof(std::int32_t));
        } else {
            std::vector<float> b_logits(B * vocab_size);
            ws.logits.device_to_host(b_logits.data(), b_logits.size() * sizeof(float));
            last_logits_per_seq->resize(B);
            for (std::size_t s = 0; s < B; ++s) {
                (*last_logits_per_seq)[s].assign(
                    b_logits.begin() + static_cast<std::ptrdiff_t>(s * vocab_size),
                    b_logits.begin() + static_cast<std::ptrdiff_t>((s + 1) * vocab_size));
            }
        }

        for (std::size_t s = 0; s < B; ++s) {
            sequences_.at(batch.seq_ids[s]).num_cached_tokens += batch.token_chunks[s].size();
        }
        return true;
    }
#endif

    // CPU reference paged KV path (identical layout & semantics; supports KV-FP16 and KV-Q8)
    const std::size_t embd_dim = static_cast<std::size_t>(model_->embedding_dim());
    const std::size_t n_layers = static_cast<std::size_t>(model_->n_layers());
    const std::size_t n_heads = static_cast<std::size_t>(model_->n_heads());
    const std::size_t n_kv_heads = static_cast<std::size_t>(
        model_->n_kv_heads() > 0 ? model_->n_kv_heads() : model_->n_heads());
    const std::size_t head_dim = embd_dim / n_heads;
    const std::size_t kv_dim = n_kv_heads * head_dim;
    const bool kv_q8 = (kv_quant_ == KVQuantMode::Q8 && kv_q8_scales_ != nullptr);
    const std::size_t kv_half_stride = page_tokens * kv_dim;
    const std::size_t layer_stride = 2 * kv_half_stride;
    const std::size_t page_stride = n_layers * layer_stride;
    const std::size_t q8_ng = kv_q8_ng_;
    const std::size_t q8_scale_tok = n_kv_heads * q8_ng;
    const std::size_t q8_scale_half = page_tokens * q8_scale_tok;
    const std::size_t q8_scale_layer = 2 * q8_scale_half;
    const std::size_t q8_scale_page = n_layers * q8_scale_layer;
    const std::size_t gqa_group = n_heads / n_kv_heads;

    const auto* embd_t = model_->get_tensor("token_embd.weight");
    const auto* embd_info = model_->get_tensor_info("token_embd.weight");
    const float* embd = cpu_f32_tensor("token_embd.weight");
    if (!embd) return false;
    const std::size_t vocab_size = static_cast<std::size_t>(
        embd_t ? embd_t->shape()[0] : (embd_info ? embd_info->dims[0] : 0));
    const float rms_eps = model_->rms_norm_eps();

    auto* kv_pool_u16 = static_cast<std::uint16_t*>(kv_cache_->pool_base());
    auto* kv_code_u8 = static_cast<std::uint8_t*>(kv_cache_->pool_base());
    auto* kv_scale_u16 = kv_q8 ? static_cast<std::uint16_t*>(kv_q8_scales_->data()) : nullptr;

    std::vector<float> hidden(num_rows * embd_dim, 0.0f);
    for (std::size_t r = 0; r < num_rows; ++r) {
        std::int32_t tok = flat_tokens[r];
        if (tok >= 0 && static_cast<std::size_t>(tok) < vocab_size) {
            std::memcpy(&hidden[r * embd_dim], embd + static_cast<std::size_t>(tok) * embd_dim,
                        embd_dim * sizeof(float));
        }
    }

    for (std::size_t layer = 0; layer < n_layers; ++layer) {
        const std::string lprefix = model_->has_tensor("blk." + std::to_string(layer) + ".attn_q.weight")
            ? ("blk." + std::to_string(layer) + ".") : ("layers." + std::to_string(layer) + ".");
        const bool std_blk = (lprefix[0] == 'b');

        std::vector<float> normed(num_rows * embd_dim, 0.0f);
        const float* attn_norm_w = cpu_f32_tensor(
            lprefix + (std_blk ? "attn_norm.weight" : "attention_norm.weight"));
        for (std::size_t r = 0; r < num_rows; ++r) {
            CPUKernels::rms_norm_f32(&hidden[r * embd_dim], &normed[r * embd_dim], attn_norm_w, embd_dim, rms_eps);
        }

        const float* wq = cpu_f32_tensor(lprefix + (std_blk ? "attn_q.weight" : "attention_wq.weight"));
        const float* wk = cpu_f32_tensor(lprefix + (std_blk ? "attn_k.weight" : "attention_wk.weight"));
        const float* wv = cpu_f32_tensor(lprefix + (std_blk ? "attn_v.weight" : "attention_wv.weight"));
        const float* wo = cpu_f32_tensor(lprefix + (std_blk ? "attn_output.weight" : "attention_wo.weight"));
        if (!wq || !wk || !wv || !wo) return false;

        std::vector<float> q(num_rows * embd_dim, 0.0f);
        std::vector<float> k(num_rows * kv_dim, 0.0f);
        std::vector<float> v(num_rows * kv_dim, 0.0f);
        for (std::size_t r = 0; r < num_rows; ++r) {
            CPUKernels::linear_f32(&normed[r * embd_dim], wq, nullptr, &q[r * embd_dim], embd_dim, embd_dim);
            CPUKernels::linear_f32(&normed[r * embd_dim], wk, nullptr, &k[r * kv_dim], embd_dim, kv_dim);
            CPUKernels::linear_f32(&normed[r * embd_dim], wv, nullptr, &v[r * kv_dim], embd_dim, kv_dim);
        }

        // Batched RoPE matching model architecture + optional rope_freqs
        const std::size_t half = head_dim / 2;
        const bool neox = model_->rope_neox();
        const float* rf = model_->rope_freqs_data();
        const float theta_base = model_->rope_theta();
        for (std::size_t r = 0; r < num_rows; ++r) {
            const float pos = static_cast<float>(flat_positions[r]);
            for (std::size_t i = 0; i < half; ++i) {
                float inv_freq = 1.0f / std::pow(theta_base, (2.0f * static_cast<float>(i)) / static_cast<float>(head_dim));
                if (rf && rf[i] != 0.0f) inv_freq /= rf[i];
                const float theta = pos * inv_freq;
                const float cos_t = std::cos(theta);
                const float sin_t = std::sin(theta);
                const std::size_t i0 = neox ? i : (2u * i);
                const std::size_t i1 = neox ? (i + half) : (2u * i + 1u);
                for (std::size_t h = 0; h < n_heads; ++h) {
                    float* qr = &q[r * embd_dim + h * head_dim];
                    float q0 = qr[i0], q1 = qr[i1];
                    qr[i0] = q0 * cos_t - q1 * sin_t;
                    qr[i1] = q0 * sin_t + q1 * cos_t;
                }
                for (std::size_t h = 0; h < n_kv_heads; ++h) {
                    float* kr = &k[r * kv_dim + h * head_dim];
                    float k0 = kr[i0], k1 = kr[i1];
                    kr[i0] = k0 * cos_t - k1 * sin_t;
                    kr[i1] = k0 * sin_t + k1 * cos_t;
                }
            }
        }

        // Write K/V to paged pool (FP16 or KV-Q8)
        for (std::size_t r = 0; r < num_rows; ++r) {
            const std::size_t phys_page = static_cast<std::size_t>(flat_slot_pages[r]);
            const std::size_t offset = static_cast<std::size_t>(flat_slot_offsets[r]);
            if (kv_q8) {
                const std::size_t cbase = phys_page * page_stride + layer * layer_stride + offset * kv_dim;
                const std::size_t sbase = phys_page * q8_scale_page + layer * q8_scale_layer + offset * q8_scale_tok;
                for (int is_v = 0; is_v < 2; ++is_v) {
                    const float* src = (is_v == 0 ? &k[r * kv_dim] : &v[r * kv_dim]);
                    std::uint8_t* cdst = kv_code_u8 + cbase + static_cast<std::size_t>(is_v) * kv_half_stride;
                    std::uint16_t* sdst = kv_scale_u16 + sbase + static_cast<std::size_t>(is_v) * q8_scale_half;
                    for (std::size_t h = 0; h < n_kv_heads; ++h) {
                        const float* hv = src + h * head_dim;
                        for (std::size_t g = 0; g < q8_ng; ++g) {
                            const std::size_t d0 = g * 64;
                            const std::size_t d1 = std::min(head_dim, d0 + 64);
                            float amax = 0.0f;
                            for (std::size_t d = d0; d < d1; ++d) amax = std::max(amax, std::fabs(hv[d]));
                            const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
                            const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
                            sdst[h * q8_ng + g] = f32_to_fp16_bits(sc);
                            for (std::size_t d = d0; d < d1; ++d) {
                                int qv = static_cast<int>(std::lround(hv[d] * inv));
                                qv = std::clamp(qv, -127, 127);
                                cdst[h * head_dim + d] = static_cast<std::uint8_t>(static_cast<std::int8_t>(qv));
                            }
                        }
                    }
                }
            } else {
                const std::size_t base = phys_page * page_stride + layer * layer_stride + offset * kv_dim;
                for (std::size_t d = 0; d < kv_dim; ++d) {
                    kv_pool_u16[base + d] = f32_to_fp16_bits(k[r * kv_dim + d]);
                    kv_pool_u16[base + kv_half_stride + d] = f32_to_fp16_bits(v[r * kv_dim + d]);
                }
            }
        }

        // Paged causal GQA attention
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        std::vector<float> attn_out(num_rows * embd_dim, 0.0f);
        for (std::size_t r = 0; r < num_rows; ++r) {
            const std::size_t seq_id = static_cast<std::size_t>(flat_row_seq_ids[r]);
            const std::size_t q_pos = static_cast<std::size_t>(flat_positions[r]);
            const std::int32_t* bt = block_tables.data() + seq_id * max_pages_per_seq;
            std::vector<float> scores(q_pos + 1);
            for (std::size_t h = 0; h < n_heads; ++h) {
                const std::size_t kv_h = h / gqa_group;
                const float* qv = &q[r * embd_dim + h * head_dim];
                float max_s = -1e30f;
                for (std::size_t kp = 0; kp <= q_pos; ++kp) {
                    const std::size_t phys = static_cast<std::size_t>(bt[kp / page_tokens]);
                    const std::size_t off = kp % page_tokens;
                    float dot = 0.0f;
                    if (kv_q8) {
                        const std::size_t cb = phys * page_stride + layer * layer_stride + off * kv_dim + kv_h * head_dim;
                        const std::size_t sb = phys * q8_scale_page + layer * q8_scale_layer + off * q8_scale_tok + kv_h * q8_ng;
                        for (std::size_t g = 0; g < q8_ng; ++g) {
                            const float sc = fp16_bits_to_f32(kv_scale_u16[sb + g]);
                            const std::size_t d0 = g * 64;
                            const std::size_t d1 = std::min(head_dim, d0 + 64);
                            float gdot = 0.0f;
                            for (std::size_t d = d0; d < d1; ++d) {
                                gdot += qv[d] * static_cast<float>(static_cast<std::int8_t>(kv_code_u8[cb + d]));
                            }
                            dot += gdot * sc;
                        }
                    } else {
                        const std::size_t base = phys * page_stride + layer * layer_stride + off * kv_dim + kv_h * head_dim;
                        for (std::size_t d = 0; d < head_dim; ++d) {
                            dot += qv[d] * fp16_bits_to_f32(kv_pool_u16[base + d]);
                        }
                    }
                    float sc = dot * scale;
                    scores[kp] = sc;
                    if (sc > max_s) max_s = sc;
                }
                float sum = 0.0f;
                for (std::size_t kp = 0; kp <= q_pos; ++kp) {
                    scores[kp] = std::exp(scores[kp] - max_s);
                    sum += scores[kp];
                }
                float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
                float* ov = &attn_out[r * embd_dim + h * head_dim];
                if (kv_q8) {
                    std::fill(ov, ov + head_dim, 0.0f);
                    for (std::size_t kp = 0; kp <= q_pos; ++kp) {
                        const std::size_t phys = static_cast<std::size_t>(bt[kp / page_tokens]);
                        const std::size_t off = kp % page_tokens;
                        const std::size_t cb = phys * page_stride + layer * layer_stride + kv_half_stride + off * kv_dim + kv_h * head_dim;
                        const std::size_t sb = phys * q8_scale_page + layer * q8_scale_layer + q8_scale_half + off * q8_scale_tok + kv_h * q8_ng;
                        const float p = scores[kp];
                        for (std::size_t g = 0; g < q8_ng; ++g) {
                            const float sc = fp16_bits_to_f32(kv_scale_u16[sb + g]);
                            const std::size_t d0 = g * 64;
                            const std::size_t d1 = std::min(head_dim, d0 + 64);
                            for (std::size_t d = d0; d < d1; ++d) {
                                ov[d] += p * static_cast<float>(static_cast<std::int8_t>(kv_code_u8[cb + d])) * sc;
                            }
                        }
                    }
                    for (std::size_t d = 0; d < head_dim; ++d) ov[d] *= inv;
                } else {
                    for (std::size_t d = 0; d < head_dim; ++d) {
                        float acc = 0.0f;
                        for (std::size_t kp = 0; kp <= q_pos; ++kp) {
                            const std::size_t phys = static_cast<std::size_t>(bt[kp / page_tokens]);
                            const std::size_t off = kp % page_tokens;
                            const std::size_t vb = phys * page_stride + layer * layer_stride + kv_half_stride + off * kv_dim + kv_h * head_dim;
                            acc += scores[kp] * fp16_bits_to_f32(kv_pool_u16[vb + d]);
                        }
                        ov[d] = acc * inv;
                    }
                }
            }
        }

        std::vector<float> attn_proj(num_rows * embd_dim, 0.0f);
        for (std::size_t r = 0; r < num_rows; ++r) {
            CPUKernels::linear_f32(&attn_out[r * embd_dim], wo, nullptr, &attn_proj[r * embd_dim], embd_dim, embd_dim);
        }
        for (std::size_t i = 0; i < num_rows * embd_dim; ++i) hidden[i] += attn_proj[i];

        std::fill(normed.begin(), normed.end(), 0.0f);
        const float* ffn_norm_w = cpu_f32_tensor(lprefix + "ffn_norm.weight");
        for (std::size_t r = 0; r < num_rows; ++r) {
            CPUKernels::rms_norm_f32(&hidden[r * embd_dim], &normed[r * embd_dim], ffn_norm_w, embd_dim, rms_eps);
        }

        const float* w_up = cpu_f32_tensor(lprefix + (std_blk ? "ffn_up.weight" : "feed_forward_w1.weight"));
        const float* w_gate = cpu_f32_tensor(lprefix + (std_blk ? "ffn_gate.weight" : "feed_forward_w2.weight"));
        const float* w_down = cpu_f32_tensor(lprefix + (std_blk ? "ffn_down.weight" : "feed_forward_w3.weight"));
        if (!w_up || !w_gate || !w_down) continue;

        const std::size_t ffn_dim = static_cast<std::size_t>(
            model_->ffn_dim() > 0 ? model_->ffn_dim() : embd_dim * 4);
        std::vector<float> ffn_up(ffn_dim), ffn_gate(ffn_dim), ffn_act(ffn_dim), ffn_down(embd_dim);
        for (std::size_t r = 0; r < num_rows; ++r) {
            CPUKernels::linear_f32(&normed[r * embd_dim], w_up, nullptr, ffn_up.data(), embd_dim, ffn_dim);
            CPUKernels::linear_f32(&normed[r * embd_dim], w_gate, nullptr, ffn_gate.data(), embd_dim, ffn_dim);
            for (std::size_t d = 0; d < ffn_dim; ++d) {
                float g = ffn_gate[d];
                ffn_act[d] = (g / (1.0f + std::exp(-g))) * ffn_up[d];
            }
            CPUKernels::linear_f32(ffn_act.data(), w_down, nullptr, ffn_down.data(), ffn_dim, embd_dim);
            for (std::size_t d = 0; d < embd_dim; ++d) hidden[r * embd_dim + d] += ffn_down[d];
        }
    }

    const float* final_norm_w = cpu_f32_tensor(
        model_->has_tensor("output_norm.weight") ? "output_norm.weight" : "norm.weight");
    const float* lm_head = cpu_f32_tensor(
        model_->has_tensor("output.weight") ? "output.weight" : "token_embd.weight");
    if (last_logits_per_seq) last_logits_per_seq->resize(B);
    if (next_tokens_per_seq) next_tokens_per_seq->resize(B);
    std::vector<float> fn(embd_dim);
    std::vector<float> row_logits(vocab_size);
    for (std::size_t s = 0; s < B; ++s) {
        const std::size_t r = last_row_index[s];
        CPUKernels::rms_norm_f32(&hidden[r * embd_dim], fn.data(), final_norm_w, embd_dim, rms_eps);
        row_logits.assign(vocab_size, 0.0f);
        CPUKernels::linear_f32(fn.data(), lm_head, nullptr, row_logits.data(), embd_dim, vocab_size);
        if (last_logits_per_seq) {
            (*last_logits_per_seq)[s] = row_logits;
        }
        if (next_tokens_per_seq) {
            auto it = std::max_element(row_logits.begin(), row_logits.end());
            (*next_tokens_per_seq)[s] = static_cast<std::int32_t>(std::distance(row_logits.begin(), it));
        }
        sequences_.at(batch.seq_ids[s]).num_cached_tokens += batch.token_chunks[s].size();
    }
    return true;
}

bool Runtime::forward_tokens(const std::vector<std::int32_t>& tokens, std::vector<float>& logits) {
    if (model_ && model_->is_qwen4() && qwen4_engine_) {
        qwen4_engine_->reset_sequence(0);
        std::vector<float> last;
        if (!qwen4_engine_->forward(tokens, last, 0, &logits)) return false;
        return true;
    }
    if (using_gpu()) {
        return forward_gpu(tokens, logits);
    }
    return forward_cpu(tokens, logits);
}

InferenceResponse Runtime::infer(const InferenceRequest& req) {
    InferenceResponse resp;
    auto start = std::chrono::high_resolution_clock::now();

    if (!model_loaded_ || !model_) {
        std::cerr << "Runtime: no model loaded\n";
        return resp;
    }

    std::vector<float> logits;
    if (!forward_tokens(req.input_tokens, logits)) {
        std::cerr << "Runtime: forward pass failed\n";
        return resp;
    }

    auto end = std::chrono::high_resolution_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(end - start).count();

    int vocab_size = static_cast<int>(logits.size() / req.input_tokens.size());
    const float* last_logits = &logits[(req.input_tokens.size() - 1) * vocab_size];

    SamplingParams default_params;
    int next_token = sample_token(last_logits, vocab_size, default_params);

    resp.prefill_ms = prefill_ms;
    resp.decode_ms = 0.0;
    resp.total_tokens = 1;
    resp.output_tokens.push_back(next_token);

    std::cout << "Runtime (" << (using_gpu() ? "GPU SYCL/XMX" : "CPU")
              << ", " << quant_mode_name(quant_mode_)
              << "): inference done in " << prefill_ms << " ms, next token: "
              << next_token << "\n";
    return resp;
}

std::vector<std::int32_t> Runtime::tokenize(const std::string& text) const {
    if (!tokenizer_) return {};
    return tokenizer_->encode(text, true, false, true);
}

std::string Runtime::format_chat_prompt(const std::string& system_prompt,
                                        const std::string& user_prompt) const {
    if (!tokenizer_) return user_prompt;
    return tokenizer_->format_chat_prompt(system_prompt, user_prompt);
}

bool Runtime::prepare() {
    if (!model_loaded_ || !model_) return false;
    if (model_->is_qwen4()) {
        return qwen4_engine_ != nullptr;
    }
    if (!ensure_kv_cache()) return false;
    if (using_gpu()) {
        return ensure_gpu_weights();
    }
    return true;
}

bool Runtime::prefill_prompt(int seq_id, const std::vector<std::int32_t>& prompt_tokens,
                             std::int32_t& last_token,
                             std::vector<float>* last_logits) {
    if (!model_loaded_ || !model_ || prompt_tokens.empty()) return false;
    const std::size_t shared = reuse_prefix_cache(seq_id, prompt_tokens);
    std::vector<std::int32_t> chunk(prompt_tokens.begin() + static_cast<std::ptrdiff_t>(shared),
                                    prompt_tokens.end());
    if (chunk.empty()) return false;
    BatchStepInput batch;
    batch.seq_ids.push_back(seq_id);
    batch.token_chunks.push_back(std::move(chunk));
    if (last_logits) {
        std::vector<std::vector<float>> outs;
        if (!forward_batch_paged(batch, outs) || outs.empty()) return false;
        auto it = std::max_element(outs[0].begin(), outs[0].end());
        last_token = static_cast<std::int32_t>(std::distance(outs[0].begin(), it));
        *last_logits = std::move(outs[0]);
    } else {
        std::vector<std::int32_t> next_ids;
        if (!forward_batch_paged_argmax(batch, next_ids) || next_ids.empty()) return false;
        last_token = next_ids[0];
    }
    if (shared < prompt_tokens.size()) {
        commit_prefix_cache(seq_id, prompt_tokens);
    }
    return true;
}

std::vector<std::int32_t> suffix_ngram_draft(const std::vector<std::int32_t>& history,
                                             int draft_k, int min_match = 3, int max_n = 8) {
    std::vector<std::int32_t> out;
    if (draft_k <= 0 || static_cast<int>(history.size()) <= min_match) return out;
    const int len = static_cast<int>(history.size());
    const int upper_n = std::min(max_n, len - 1);
    for (int n = upper_n; n >= min_match; --n) {
        for (int pos = len - n - 1; pos >= 0; --pos) {
            bool match = true;
            for (int k = 0; k < n; ++k) {
                if (history[static_cast<std::size_t>(pos + k)] !=
                    history[static_cast<std::size_t>(len - n + k)]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                const int avail = std::min(draft_k, len - (pos + n));
                if (avail > 0) {
                    out.reserve(static_cast<std::size_t>(avail));
                    for (int d = 0; d < avail; ++d) {
                        out.push_back(history[static_cast<std::size_t>(pos + n + d)]);
                    }
                    return out;
                }
            }
        }
    }
    return out;
}

void compute_target_probs(const float* logits, int vocab, const SamplingParams& params,
                          std::vector<float>& probs) {
    probs.assign(static_cast<std::size_t>(vocab), 0.0f);
    if (vocab <= 0) return;
    if (params.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < vocab; ++i) {
            if (logits[i] > logits[best]) best = i;
        }
        probs[static_cast<std::size_t>(best)] = 1.0f;
        return;
    }
    const float inv_t = 1.0f / params.temperature;
    float mx = logits[0] * inv_t;
    for (int i = 1; i < vocab; ++i) {
        const float v = logits[i] * inv_t;
        if (v > mx) mx = v;
    }
    double sum = 0.0;
    for (int i = 0; i < vocab; ++i) {
        const float e = std::exp(logits[i] * inv_t - mx);
        probs[static_cast<std::size_t>(i)] = e;
        sum += e;
    }
    if (sum <= 0.0) { probs[0] = 1.0f; return; }
    const float inv_s = static_cast<float>(1.0 / sum);
    for (int i = 0; i < vocab; ++i) probs[static_cast<std::size_t>(i)] *= inv_s;
    if (params.top_k > 0 && params.top_k < vocab) {
        std::vector<int> idx(static_cast<std::size_t>(vocab));
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + params.top_k, idx.end(),
                          [&](int a, int b) { return probs[static_cast<std::size_t>(a)] > probs[static_cast<std::size_t>(b)]; });
        std::vector<float> kept(static_cast<std::size_t>(vocab), 0.0f);
        double ksum = 0.0;
        for (int i = 0; i < params.top_k; ++i) {
            const int id = idx[static_cast<std::size_t>(i)];
            kept[static_cast<std::size_t>(id)] = probs[static_cast<std::size_t>(id)];
            ksum += probs[static_cast<std::size_t>(id)];
        }
        if (ksum > 0.0) {
            const float ik = static_cast<float>(1.0 / ksum);
            for (int i = 0; i < params.top_k; ++i) {
                kept[static_cast<std::size_t>(idx[static_cast<std::size_t>(i)])] *= ik;
            }
        }
        probs.swap(kept);
    }
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        std::vector<int> idx(static_cast<std::size_t>(vocab));
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(),
                  [&](int a, int b) { return probs[static_cast<std::size_t>(a)] > probs[static_cast<std::size_t>(b)]; });
        std::vector<float> kept(static_cast<std::size_t>(vocab), 0.0f);
        double cum = 0.0;
        for (int i = 0; i < vocab; ++i) {
            const int id = idx[static_cast<std::size_t>(i)];
            const float pv = probs[static_cast<std::size_t>(id)];
            if (pv <= 0.0f) break;
            kept[static_cast<std::size_t>(id)] = pv;
            cum += pv;
            if (cum >= static_cast<double>(params.top_p)) break;
        }
        if (cum > 0.0) {
            const float ic = static_cast<float>(1.0 / cum);
            for (float& x : kept) x *= ic;
        }
        probs.swap(kept);
    }
}

int sample_from_probs(const std::vector<float>& probs, std::mt19937& rng) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const double r = u01(rng);
    double cum = 0.0;
    int last_nz = 0;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0f) {
            last_nz = static_cast<int>(i);
            cum += probs[i];
            if (r <= cum) return static_cast<int>(i);
        }
    }
    return last_nz;
}

std::string Runtime::generate_stream(const std::string& prompt, int max_new_tokens,
                                     const SamplingParams& params,
                                     const std::function<void(const std::string&)>& on_text) {
    if (!tokenizer_) {
        std::cerr << "Runtime: no tokenizer loaded\n";
        return "";
    }

    auto tokens = tokenizer_->encode(prompt, true, false, true);
    if (tokens.empty() || max_new_tokens <= 0) {
        return "";
    }

    int seq_id = create_sequence();
    if (seq_id < 0) {
        std::cerr << "Runtime: failed to allocate KV sequence\n";
        return "";
    }

    last_prefill_ms_ = 0.0;
    last_decode_ms_ = 0.0;
    last_decode_tokens_ = 0;
    last_prompt_tokens_ = tokens.size();
    last_decode_step_ms_.clear();
    last_decode_step_ms_.reserve(static_cast<std::size_t>(max_new_tokens));
    last_spec_stats_ = SpecStats{};
    if (qwen4_engine_) qwen4_engine_->reset_backend_subprofile();

    const std::size_t shared = reuse_prefix_cache(seq_id, tokens);
    std::string full_output;
    std::vector<std::int32_t> step_tokens(
        tokens.begin() + static_cast<std::ptrdiff_t>(shared), tokens.end());
    SamplingParams cur_params = params;

    const bool is_qwen4_gpu = (model_ && model_->is_qwen4() && qwen4_engine_ &&
                               qwen4_engine_->has_backend() && using_gpu());
    const bool is_qwen4_model = (model_ && model_->is_qwen4());
    const int eos_id_all = tokenizer_->eos_id();
    auto is_stop_token = [&](std::int32_t tok) -> bool {
        return tok == eos_id_all || (is_qwen4_model && (tok == 248044 || tok == 248046));
    };
    const int spec_mode = (is_qwen4_gpu && !logits_hook_) ? qwen4_engine_->spec_mode() : 0;
    const int spec_k_cfg = is_qwen4_gpu ? std::clamp(qwen4_engine_->spec_draft_k(), 1, (spec_mode == 4) ? 7 : 4) : 1;

    if (spec_mode > 0) {
        // ---- Phase D (v1.0.5): Speculative Decode (MTP / suffix n-gram / hybrid) ----
        std::mt19937 rng(static_cast<std::uint32_t>(params.seed));
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        const bool want_logits = (cur_params.temperature > 0.0f);
        const int vocab = static_cast<int>(qwen4_engine_->config().vocab_size);

        // Prefill + first emitted token via existing path.
        int first_tok = -1;
        {
            const auto t0 = std::chrono::high_resolution_clock::now();
            if (!want_logits) {
                bool ok = true;
                if (step_tokens.size() > 1) {
                    std::vector<std::int32_t> prefix(step_tokens.begin(), step_tokens.end() - 1);
                    ok = qwen4_engine_->forward_prefill_only(seq_id, prefix);
                }
                if (ok) {
                    std::int32_t got = -1;
                    ok = qwen4_engine_->forward_token_argmax(seq_id, step_tokens.back(), std::span<float>(), got);
                    first_tok = got;
                }
                if (!ok || first_tok < 0) {
                    std::cerr << "Runtime: qwen4 spec prefill failed\n";
                    free_sequence(seq_id);
                    return "";
                }
            } else {
                BatchStepInput batch;
                batch.seq_ids.push_back(seq_id);
                batch.token_chunks.push_back(step_tokens);
                std::vector<std::vector<float>> logits_per_seq;
                if (!forward_batch_paged(batch, logits_per_seq) || logits_per_seq.empty()) {
                    std::cerr << "Runtime: qwen4 spec prefill failed\n";
                    free_sequence(seq_id);
                    return "";
                }
                cur_params.seed = params.seed;
                if (logits_hook_ && !logits_per_seq[0].empty()) {
                    logits_hook_(logits_per_seq[0].data(), static_cast<int>(logits_per_seq[0].size()));
                }
                first_tok = sample_token(logits_per_seq[0].data(),
                                         static_cast<int>(logits_per_seq[0].size()), cur_params);
            }
            const auto t1 = std::chrono::high_resolution_clock::now();
            last_prefill_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        if (shared < tokens.size()) commit_prefix_cache(seq_id, tokens);
        if (is_stop_token(first_tok)) {
            free_sequence(seq_id);
            return full_output;
        }
        std::string piece0 = tokenizer_->decode({first_tok}, true);
#ifdef BATTLEMAGE_DEBUG_TRACE
        if (rt_getenv_eq1("BATTLEMAGE_TOKEN_TRACE")) {
            std::fprintf(stderr, "[tok] first id=%d piece=%s\n", first_tok, piece0.c_str());
        }
#endif
        full_output += piece0;
        if (on_text && !piece0.empty()) on_text(piece0);
        if (token_hook_ && !token_hook_(first_tok, 1)) {
            free_sequence(seq_id);
            return full_output;
        }

        std::vector<std::int32_t> history = tokens;
        history.push_back(first_tok);
        int emitted = 1;

        // 16-round rolling acceptance guard for MTP.
        std::size_t mtp_ring_d[16] = {};
        std::size_t mtp_ring_a[16] = {};
        std::size_t mtp_ring_n = 0;
        int mtp_pause = 0;
        const bool spec_backoff_on = []() {
            char* p = nullptr;
            std::size_t len = 0;
#ifdef _WIN32
            if (_dupenv_s(&p, &len, "BATTLEMAGE_SPEC_BACKOFF") == 0 && p != nullptr) {
                const bool off = (p[0] == '0');
                std::free(p);
                return !off;
            }
            return true;
#else
            const char* e = std::getenv("BATTLEMAGE_SPEC_BACKOFF");
            return !(e && e[0] == '0');
#endif
        }();
        const bool copy_wide = []() {
#ifdef _WIN32
            char* p = nullptr;
            std::size_t len = 0;
            if (_dupenv_s(&p, &len, "BATTLEMAGE_SPEC_COPY_WIDE") == 0 && p != nullptr) {
                const bool on = (p[0] == '1');
                std::free(p);
                return on;
            }
            return false;
#else
            const char* e = std::getenv("BATTLEMAGE_SPEC_COPY_WIDE");
            return e && e[0] == '1';
#endif
        }();
        const int copy_max_k = [copy_wide]() {
            const int lim = copy_wide ? 31 : 7;
            int k = lim;
#ifdef _WIN32
            char* p = nullptr;
            std::size_t len = 0;
            if (_dupenv_s(&p, &len, "BATTLEMAGE_SPEC_COPY_MAX_K") == 0 && p != nullptr) {
                k = std::atoi(p);
                std::free(p);
            } else if (_dupenv_s(&p, &len, "BATTLEMAGE_SPEC_COPY_K") == 0 && p != nullptr) {
                k = std::atoi(p);
                std::free(p);
            }
#else
            if (const char* e = std::getenv("BATTLEMAGE_SPEC_COPY_MAX_K")) k = std::atoi(e);
            else if (const char* e2 = std::getenv("BATTLEMAGE_SPEC_COPY_K")) k = std::atoi(e2);
#endif
            return std::clamp(k, 1, lim);
        }();
        const int copy_min_order = []() {
            int mo = 4;
#ifdef _WIN32
            char* p = nullptr;
            std::size_t len = 0;
            if (_dupenv_s(&p, &len, "BATTLEMAGE_SPEC_COPY_MIN") == 0 && p != nullptr) {
                mo = std::atoi(p);
                std::free(p);
            }
#else
            if (const char* e = std::getenv("BATTLEMAGE_SPEC_COPY_MIN")) mo = std::atoi(e);
#endif
            return std::clamp(mo, 3, 16);
        }();
        CopySuffixDrafter copy_drafter(CopyDrafterConfig{copy_max_k, 16, 17, copy_min_order});
        std::size_t copy_observed = 0;
        if (spec_mode == 2 || spec_mode == 3) {
            // Seed prompt tokens (leaving history.back() unobserved as the live anchor).
            if (history.size() > 1) {
                copy_drafter.ingest_prompt(history.data(), history.size() - 1);
                copy_observed = history.size() - 1;
            }
        }
        std::vector<float> p_probs, q_probs, res_probs;
        const bool df_adaptive = (spec_mode == 4) && rt_getenv_eq1("BATTLEMAGE_DFLASH_ADAPTIVE");
        int cur_df_k = std::min(spec_k_cfg, 4);
        int df_zero_streak = 0;
        std::size_t df_prev_misses = 0;
        std::size_t df_observed = 0;
        if (spec_mode == 4) {
            Qwen4BackendStats bs{};
            qwen4_engine_->get_backend_stats(bs);
            df_prev_misses = bs.cpu_misses + bs.disk_hits;
        }

        auto emit_one_ar = [&]() -> bool {
            const auto st0 = std::chrono::high_resolution_clock::now();
            int nt = -1;
            if (!want_logits) {
                std::int32_t got = -1;
                if (!qwen4_engine_->forward_token_argmax(seq_id, history.back(), std::span<float>(), got) || got < 0) {
                    return false;
                }
                nt = got;
            } else {
                BatchStepInput batch;
                batch.seq_ids.push_back(seq_id);
                batch.token_chunks.push_back({history.back()});
                std::vector<std::vector<float>> logits_per_seq;
                if (!forward_batch_paged(batch, logits_per_seq) || logits_per_seq.empty()) return false;
                cur_params.seed = params.seed + emitted;
                if (logits_hook_ && !logits_per_seq[0].empty()) {
                    logits_hook_(logits_per_seq[0].data(), static_cast<int>(logits_per_seq[0].size()));
                }
                nt = sample_token(logits_per_seq[0].data(),
                                  static_cast<int>(logits_per_seq[0].size()), cur_params);
            }
            const auto st1 = std::chrono::high_resolution_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(st1 - st0).count();
            last_decode_ms_ += ms;
            last_decode_step_ms_.push_back(ms);
            ++last_decode_tokens_;
            if (is_stop_token(nt)) { emitted = max_new_tokens; return true; }
            std::string piece = tokenizer_->decode({nt}, true);
            full_output += piece;
            if (on_text && !piece.empty()) on_text(piece);
            history.push_back(nt);
            ++emitted;
            if (token_hook_ && !token_hook_(nt, static_cast<std::size_t>(emitted))) {
                emitted = max_new_tokens;
                return true;
            }
            return true;
        };

        while (emitted < max_new_tokens) {
            const int active_k = (spec_mode == 4 && df_adaptive) ? cur_df_k : spec_k_cfg;
            const int draft_k = std::min(active_k, max_new_tokens - emitted - 1);
            if (draft_k <= 0) {
                if (!emit_one_ar()) break;
                continue;
            }

            const auto st0 = std::chrono::high_resolution_clock::now();
            const std::int64_t draft_pos = static_cast<std::int64_t>(history.size()) - 1;
            std::vector<std::int32_t> drafts;
            std::vector<std::vector<float>> q_logits;
            std::vector<std::vector<std::pair<std::int32_t, float>>> df_q_sparse;
            bool used_ngram = false;
            bool used_mtp = false;
            bool used_dflash = false;
#ifdef BATTLEMAGE_DEBUG_TRACE
            double t_after_draft = 0.0;
#endif

            if (spec_mode == 4 && qwen4_engine_->has_dflash()) {
                if (history.size() > 1 && df_observed < history.size() - 1) {
                    qwen4_engine_->dflash_observe_tokens(history.data() + df_observed,
                                                         history.size() - 1 - df_observed);
                    df_observed = history.size() - 1;
                }
                const float df_temp = want_logits ? cur_params.temperature : 0.0f;
                const std::uint64_t df_seed = static_cast<std::uint64_t>(params.seed) * 1315423911ull +
                                              static_cast<std::uint64_t>(draft_pos);
                if (qwen4_engine_->dflash_draft_tokens(draft_pos, history.back(), draft_k, drafts,
                                                       df_temp, cur_params.top_p, cur_params.top_k,
                                                       df_seed, want_logits ? &df_q_sparse : nullptr) &&
                    !drafts.empty()) {
                    used_dflash = true;
                }
#ifdef BATTLEMAGE_DEBUG_TRACE
                t_after_draft = std::chrono::duration<double, std::milli>(
                    std::chrono::high_resolution_clock::now() - st0).count();
#endif
            }

            if (!used_dflash && (spec_mode == 2 || spec_mode == 3)) {
                if (history.size() > 1 && copy_observed < history.size() - 1) {
                    copy_drafter.observe_tokens(history.data() + copy_observed,
                                                (history.size() - 1) - copy_observed);
                    copy_observed = history.size() - 1;
                }
                const int copy_cap = std::min(copy_max_k, max_new_tokens - emitted - 1);
                if (copy_cap > 0 && copy_drafter.propose(history.back(), copy_cap, drafts) > 0) {
                    used_ngram = true;
                    // Keep the 64-slot MTP h ring fresh in hybrid mode.
                    if (spec_mode == 3 && qwen4_engine_->has_mtp()) {
                        const std::int64_t kv_len = qwen4_engine_->mtp_kv_len();
                        if (draft_pos - kv_len >= 40) {
                            std::vector<std::int32_t> cu(
                                history.begin() + static_cast<std::ptrdiff_t>(kv_len),
                                history.begin() + static_cast<std::ptrdiff_t>(draft_pos));
                            std::int32_t dummy_tok = 0;
                            qwen4_engine_->mtp_draft_step(cu, 0, history.back(), kv_len, false, false, dummy_tok, nullptr);
                        }
                    }
                }
            }

            if (drafts.empty() && (spec_mode == 1 || spec_mode == 3) && qwen4_engine_->has_mtp()) {
                if (mtp_pause > 0) {
                    --mtp_pause;
                    ++last_spec_stats_.mtp_paused_tokens;
                } else {
                    const std::int64_t kv_len = qwen4_engine_->mtp_kv_len();
                    if (kv_len >= 0 && kv_len <= draft_pos) {
                        std::vector<std::int32_t> cu;
                        if (kv_len < draft_pos) {
                            cu.assign(history.begin() + static_cast<std::ptrdiff_t>(kv_len),
                                      history.begin() + static_cast<std::ptrdiff_t>(draft_pos));
                        }
                        drafts.reserve(static_cast<std::size_t>(draft_k));
                        if (want_logits) q_logits.resize(static_cast<std::size_t>(draft_k));
                        bool ok_d = true;
                        std::int32_t d0 = -1;
                        ok_d = qwen4_engine_->mtp_draft_step(
                            cu, 0, history.back(), kv_len, false, want_logits, d0,
                            want_logits ? &q_logits[0] : nullptr);
                        if (ok_d && d0 >= 0) {
                            if (want_logits && static_cast<int>(q_logits[0].size()) == vocab) {
                                compute_target_probs(q_logits[0].data(), vocab, cur_params, q_probs);
                                d0 = sample_from_probs(q_probs, rng);
                            }
                            drafts.push_back(d0);
                            for (int d = 1; d < draft_k; ++d) {
                                std::int32_t dj = -1;
                                if (!qwen4_engine_->mtp_draft_step(
                                        {}, 0, drafts.back(), draft_pos + d, true, want_logits, dj,
                                        want_logits ? &q_logits[static_cast<std::size_t>(d)] : nullptr) || dj < 0) {
                                    ok_d = false;
                                    break;
                                }
                                if (want_logits && static_cast<int>(q_logits[static_cast<std::size_t>(d)].size()) == vocab) {
                                    compute_target_probs(q_logits[static_cast<std::size_t>(d)].data(), vocab, cur_params, q_probs);
                                    dj = sample_from_probs(q_probs, rng);
                                }
                                drafts.push_back(dj);
                            }
                        }
                        if (ok_d && !drafts.empty()) {
                            used_mtp = true;
                        } else {
                            drafts.clear();
                        }
                    }
                }
            }

            if (drafts.empty()) {
                if (!emit_one_ar()) break;
                continue;
            }

            // Build verification batch [current_tok, draft_0, ..., draft_{k-1}].
            std::vector<std::int32_t> v_tokens;
            v_tokens.reserve(1 + drafts.size());
            v_tokens.push_back(history.back());
            for (std::int32_t dt : drafts) v_tokens.push_back(dt);

            std::vector<std::int32_t> v_argmax;
            std::vector<float> v_logits;
            if (!qwen4_engine_->forward_verify_batch(
                    seq_id, v_tokens, !want_logits, v_argmax, want_logits ? &v_logits : nullptr)) {
                std::cerr << "Runtime: forward_verify_batch failed; falling back to AR\n";
                if (!emit_one_ar()) break;
                continue;
            }

            int n_acc = 0;
            std::int32_t t_bonus = -1;
            const int k_drafted = static_cast<int>(drafts.size());
            if (!want_logits) {
                while (n_acc < k_drafted && v_argmax[static_cast<std::size_t>(n_acc)] == drafts[static_cast<std::size_t>(n_acc)]) {
                    ++n_acc;
                }
                t_bonus = v_argmax[static_cast<std::size_t>(n_acc)];
#ifdef BATTLEMAGE_DEBUG_TRACE
                if (rt_getenv_eq1("BATTLEMAGE_TOKEN_TRACE")) {
                    std::fprintf(stderr, "[verify] pos=%lld drafts=[", static_cast<long long>(draft_pos));
                    for (int di = 0; di < k_drafted; ++di) std::fprintf(stderr, "%s%d", di ? "," : "", drafts[static_cast<std::size_t>(di)]);
                    std::fprintf(stderr, "] argmax=[");
                    for (int di = 0; di <= k_drafted; ++di) std::fprintf(stderr, "%s%d", di ? "," : "", v_argmax[static_cast<std::size_t>(di)]);
                    std::fprintf(stderr, "] n_acc=%d bonus=%d\n", n_acc, t_bonus);
                }
#endif
            } else {
                // Exact Leviathan/Chen rejection sampling.
                bool rejected = false;
                for (int j = 0; j < k_drafted; ++j) {
                    const float* pl = v_logits.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(vocab);
                    compute_target_probs(pl, vocab, cur_params, p_probs);
                    const std::int32_t dj = drafts[static_cast<std::size_t>(j)];
                    if (used_mtp && static_cast<std::size_t>(j) < q_logits.size() &&
                        static_cast<int>(q_logits[static_cast<std::size_t>(j)].size()) == vocab) {
                        compute_target_probs(q_logits[static_cast<std::size_t>(j)].data(), vocab, cur_params, q_probs);
                    } else if (used_dflash && static_cast<std::size_t>(j) < df_q_sparse.size() &&
                               !df_q_sparse[static_cast<std::size_t>(j)].empty()) {
                        q_probs.assign(static_cast<std::size_t>(vocab), 0.0f);
                        for (const auto& pr : df_q_sparse[static_cast<std::size_t>(j)]) {
                            if (pr.first >= 0 && pr.first < vocab) {
                                q_probs[static_cast<std::size_t>(pr.first)] += pr.second;
                            }
                        }
                    } else {
                        q_probs.assign(static_cast<std::size_t>(vocab), 0.0f);
                        if (dj >= 0 && dj < vocab) q_probs[static_cast<std::size_t>(dj)] = 1.0f;
                    }
                    const double pj = (dj >= 0 && dj < vocab) ? p_probs[static_cast<std::size_t>(dj)] : 0.0;
                    const double qj = (dj >= 0 && dj < vocab) ? q_probs[static_cast<std::size_t>(dj)] : 0.0;
                    const double alpha = (qj > 0.0) ? std::min(1.0, pj / qj) : 0.0;
                    if (u01(rng) < alpha) {
                        ++n_acc;
                    } else {
                        res_probs.assign(static_cast<std::size_t>(vocab), 0.0f);
                        double rsum = 0.0;
                        for (int v = 0; v < vocab; ++v) {
                            const float d = p_probs[static_cast<std::size_t>(v)] - q_probs[static_cast<std::size_t>(v)];
                            if (d > 0.0f) { res_probs[static_cast<std::size_t>(v)] = d; rsum += d; }
                        }
                        if (rsum > 0.0) {
                            const float ir = static_cast<float>(1.0 / rsum);
                            for (float& x : res_probs) x *= ir;
                            t_bonus = sample_from_probs(res_probs, rng);
                        } else {
                            t_bonus = sample_from_probs(p_probs, rng);
                        }
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    const float* pl = v_logits.data() + static_cast<std::size_t>(k_drafted) * static_cast<std::size_t>(vocab);
                    compute_target_probs(pl, vocab, cur_params, p_probs);
                    t_bonus = sample_from_probs(p_probs, rng);
                }
            }

            if (!qwen4_engine_->commit_verify_accept(seq_id, v_tokens, n_acc)) {
                std::cerr << "Runtime: commit_verify_accept failed\n";
                break;
            }
            const auto st1 = std::chrono::high_resolution_clock::now();
            const double round_ms = std::chrono::duration<double, std::milli>(st1 - st0).count();

            last_spec_stats_.rounds++;
            last_spec_stats_.drafted += static_cast<std::size_t>(k_drafted);
            last_spec_stats_.accepted += static_cast<std::size_t>(n_acc);
            if (used_ngram) {
                last_spec_stats_.ngram_rounds++;
                last_spec_stats_.ngram_accepted += static_cast<std::size_t>(n_acc);
                copy_drafter.record_copy_outcome(k_drafted, n_acc);
            }
            if (used_mtp) {
                last_spec_stats_.mtp_rounds++;
                last_spec_stats_.mtp_accepted += static_cast<std::size_t>(n_acc);
                const std::size_t idx = mtp_ring_n & 15u;
                mtp_ring_d[idx] = static_cast<std::size_t>(k_drafted);
                mtp_ring_a[idx] = static_cast<std::size_t>(n_acc);
                ++mtp_ring_n;
                if (spec_backoff_on && mtp_ring_n >= 16) {
                    std::size_t sd = 0, sa = 0;
                    for (int i = 0; i < 16; ++i) { sd += mtp_ring_d[i]; sa += mtp_ring_a[i]; }
                    if (sd > 0 && static_cast<double>(sa) / static_cast<double>(sd) < 0.25) {
                        mtp_pause = 32;
                        mtp_ring_n = 0;
                    }
                }
            }
            if (used_dflash) {
                last_spec_stats_.dflash_rounds++;
                last_spec_stats_.dflash_accepted += static_cast<std::size_t>(n_acc);
                if (df_adaptive) {
                    Qwen4BackendStats bs{};
                    qwen4_engine_->get_backend_stats(bs);
                    const std::size_t cur_misses = bs.cpu_misses + bs.disk_hits;
                    const std::size_t delta_misses = (cur_misses >= df_prev_misses) ? (cur_misses - df_prev_misses) : 0;
                    df_prev_misses = cur_misses;
                    if (delta_misses > 0) {
                        cur_df_k = std::max(1, cur_df_k / 2);
                        df_zero_streak = 0;
                    } else if (n_acc == k_drafted) {
                        cur_df_k = std::min(spec_k_cfg, cur_df_k + 2);
                        df_zero_streak = 0;
                    } else if (n_acc >= 2) {
                        cur_df_k = std::min(spec_k_cfg, std::max(cur_df_k, n_acc + 2));
                        df_zero_streak = 0;
                    } else if (n_acc == 0) {
                        ++df_zero_streak;
                        if (df_zero_streak >= 2) cur_df_k = std::max(1, cur_df_k - 1);
                    } else {
                        df_zero_streak = 0;
                        if (cur_df_k > 3) --cur_df_k;
                    }
                }
#ifdef BATTLEMAGE_DEBUG_TRACE
                if (rt_getenv_eq1("BATTLEMAGE_DFLASH_DEBUG")) {
                    std::fprintf(stderr,
                                 "[df-round] pos=%lld drafted=%d accepted=%d draft_ms=%.2f verify_ms=%.2f round_ms=%.2f\n",
                                 static_cast<long long>(draft_pos), k_drafted, n_acc,
                                 t_after_draft,
                                 round_ms - t_after_draft,
                                 round_ms);
                }
#endif
            }

            int emitted_this = 0;
            bool hit_eos = false;
            bool hook_stop = false;
            for (int j = 0; j < n_acc && emitted < max_new_tokens; ++j) {
                const std::int32_t tk = drafts[static_cast<std::size_t>(j)];
                if (is_stop_token(tk)) { hit_eos = true; break; }
                std::string piece = tokenizer_->decode({tk}, true);
                full_output += piece;
                if (on_text && !piece.empty()) on_text(piece);
                history.push_back(tk);
                ++emitted;
                ++emitted_this;
                if (token_hook_ && !token_hook_(tk, static_cast<std::size_t>(emitted))) {
                    hook_stop = true;
                    break;
                }
            }
            if (!hit_eos && !hook_stop && emitted < max_new_tokens) {
                if (is_stop_token(t_bonus)) {
                    hit_eos = true;
                } else {
                    std::string piece = tokenizer_->decode({t_bonus}, true);
                    full_output += piece;
                    if (on_text && !piece.empty()) on_text(piece);
                    history.push_back(t_bonus);
                    ++emitted;
                    ++emitted_this;
                    if (token_hook_ && !token_hook_(t_bonus, static_cast<std::size_t>(emitted))) {
                        hook_stop = true;
                    }
                }
            }
            last_decode_ms_ += round_ms;
            if (emitted_this > 0) {
                const double per_tok = round_ms / static_cast<double>(emitted_this);
                for (int j = 0; j < emitted_this; ++j) last_decode_step_ms_.push_back(per_tok);
                last_decode_tokens_ += static_cast<std::size_t>(emitted_this);
            }
            if (hook_stop) break;
            if (hit_eos) break;
        }

        free_sequence(seq_id);
        return full_output;
    }

    for (int i = 0; i < max_new_tokens; ++i) {
        const auto step_t0 = std::chrono::high_resolution_clock::now();
        std::vector<std::int32_t> next_ids;
        if (cur_params.temperature <= 0.0f && !logits_hook_) {
            if (model_ && model_->is_qwen4() && qwen4_engine_ && qwen4_engine_->has_backend() && using_gpu()) {
                std::int32_t got = -1;
                bool ok = true;
                if (step_tokens.size() > 1) {
                    std::vector<std::int32_t> prefix(step_tokens.begin(), step_tokens.end() - 1);
                    ok = qwen4_engine_->forward_prefill_only(seq_id, prefix);
                }
                if (ok) {
                    ok = qwen4_engine_->forward_token_argmax(seq_id, step_tokens.back(), std::span<float>(), got);
                }
                if (ok && got >= 0) next_ids.push_back(got);
                else {
                    std::cerr << "Runtime: qwen4 argmax forward failed at step " << i << "\n";
                    break;
                }
            } else {
                BatchStepInput batch;
                batch.seq_ids.push_back(seq_id);
                batch.token_chunks.push_back(step_tokens);
                if (!forward_batch_paged_argmax(batch, next_ids) || next_ids.empty()) {
                    std::cerr << "Runtime: paged argmax failed at step " << i << "\n";
                    break;
                }
            }
        } else {
            BatchStepInput batch;
            batch.seq_ids.push_back(seq_id);
            batch.token_chunks.push_back(step_tokens);
            std::vector<std::vector<float>> logits_per_seq;
            if (!forward_batch_paged(batch, logits_per_seq) || logits_per_seq.empty()) {
                std::cerr << "Runtime: paged forward failed at step " << i << "\n";
                break;
            }
            cur_params.seed = params.seed + i;
            if (logits_hook_ && !logits_per_seq[0].empty()) {
                logits_hook_(logits_per_seq[0].data(), static_cast<int>(logits_per_seq[0].size()));
            }
            next_ids.push_back(sample_token(logits_per_seq[0].data(),
                                            static_cast<int>(logits_per_seq[0].size()),
                                            cur_params));
        }
        const auto step_t1 = std::chrono::high_resolution_clock::now();
        const double step_ms = std::chrono::duration<double, std::milli>(step_t1 - step_t0).count();
        if (i == 0) {
            last_prefill_ms_ = step_ms;
        } else {
            last_decode_ms_ += step_ms;
            last_decode_step_ms_.push_back(step_ms);
            ++last_decode_tokens_;
        }

        if (i == 0 && shared < tokens.size()) {
            commit_prefix_cache(seq_id, tokens);
        }

        int next_token = next_ids[0];
#ifdef BATTLEMAGE_DEBUG_TRACE
        if (rt_getenv_eq1("BATTLEMAGE_TOKEN_TRACE")) {
            std::fprintf(stderr, "[ar] pos=%zu tok=%d\n", tokens.size() + i, next_token);
        }
#endif
        if (is_stop_token(next_token)) break;

        std::string piece = tokenizer_->decode({next_token}, true);
        full_output += piece;
        if (on_text && !piece.empty()) {
            on_text(piece);
        }
        if (token_hook_ && !token_hook_(next_token, static_cast<std::size_t>(i + 1))) {
            break;
        }
        step_tokens = {next_token};
    }

    free_sequence(seq_id);
    return full_output;
}

ModelSeams Runtime::model_seams() const {
    ModelSeams s;
    if (!model_) return s;
    const Qwen4Config* cfg = model_->is_qwen4() ? &model_->qwen4_config() : nullptr;
    if (cfg && cfg->valid) {
        s.family = "qwen4exp";
        s.n_layers = static_cast<int>(cfg->n_layers);
        s.embd_dim = static_cast<int>(cfg->embd_dim);
        s.vocab_size = static_cast<int>(cfg->vocab_size);
        s.residual.streams = static_cast<int>(cfg->hc_count);
        s.residual.low_rank = static_cast<int>(cfg->hc_low_rank);
        s.residual.has_hc = cfg->hc_count > 0;
        s.recurrent.kind = MixerKind::GDN_1STEP;
        s.recurrent.state_size = static_cast<int>(cfg->ssm_state_size);
        s.recurrent.group_count = static_cast<int>(cfg->ssm_group_count);
        s.recurrent.dt_rank = static_cast<int>(cfg->ssm_dt_rank);
        s.recurrent.conv_kernel = static_cast<int>(cfg->ssm_conv_kernel);
        s.attention.n_heads = static_cast<int>(cfg->n_heads);
        s.attention.n_kv = static_cast<int>(cfg->n_kv_heads);
        s.attention.head_dim = static_cast<int>(cfg->head_dim);
        s.attention.indexer_heads = static_cast<int>(cfg->indexer_n_head);
        s.attention.indexer_dim = static_cast<int>(cfg->indexer_head_dim);
        s.attention.indexer_top_k = static_cast<int>(cfg->indexer_top_k);
        s.attention.indexer_kpool = static_cast<int>(cfg->indexer_kpool);
        s.attention.rope_dim = static_cast<int>(cfg->rope_dim);
        s.moe.n_expert = static_cast<int>(cfg->n_expert);
        s.moe.n_used = static_cast<int>(cfg->n_expert_used);
        s.moe.ffn_dim = static_cast<int>(cfg->ffn_exp_dim);
        s.moe.shexp_dim = static_cast<int>(cfg->ffn_shexp_dim);
        s.moe.block_count = static_cast<int>(cfg->n_layers);
        for (int il = 0; il < static_cast<int>(cfg->n_layers) && il < static_cast<int>(cfg->is_recurrent.size()); ++il) {
            if (cfg->is_recurrent[static_cast<std::size_t>(il)]) ++s.recurrent.layers;
            else ++s.attention.layers;
        }
        for (std::int64_t pl : cfg->ple_layers) {
            if (pl >= 0 && pl < cfg->n_layers) { s.ple.enabled = true; ++s.ple.layers; }
        }
        s.ple.ngram_size = static_cast<int>(cfg->ple_ngram_size);
        s.ple.n_heads = static_cast<int>(cfg->ple_n_heads);
        s.ple.head_dim = static_cast<int>(cfg->ple_head_dim);
        s.ple.ple_layers = cfg->ple_layers;
        s.spec.has_mtp = cfg->n_nextn > 0;
        s.spec.mtp_block = static_cast<int>(cfg->n_layers);
        return s;
    }
    s.family = "generic";
    s.n_layers = static_cast<int>(model_->n_layers());
    s.embd_dim = static_cast<int>(model_->embedding_dim());
    s.vocab_size = s.embd_dim; // generic fallback; tokenizer carries exact vocab
    s.residual = ResidualSpec{1, 0, false};
    return s;
}

std::string Runtime::generate(const std::string& prompt, int max_new_tokens,
                              const SamplingParams& params) {
    return generate_stream(prompt, max_new_tokens, params, nullptr);
}

std::string Runtime::chat(const std::string& user_prompt, const std::string& system_prompt,
                          int max_new_tokens, const SamplingParams& params) {
    if (!tokenizer_) {
        std::cerr << "Runtime: no tokenizer loaded\n";
        return "";
    }
    std::string formatted = tokenizer_->format_chat_prompt(system_prompt, user_prompt);
    return generate_stream(formatted, max_new_tokens, params, nullptr);
}

bool Runtime::get_qwen4_stats(Qwen4BackendStats& out) const {
    if (!qwen4_engine_ || !qwen4_engine_->has_backend()) return false;
    qwen4_engine_->get_backend_stats(out);
    return true;
}

bool Runtime::get_qwen4_subprofile(Qwen4Subprofile& out) const {
    if (!qwen4_engine_ || !qwen4_engine_->has_backend()) return false;
    qwen4_engine_->get_backend_subprofile(out);
    return true;
}

void Runtime::drain_backend_promotions() {
    if (qwen4_engine_) qwen4_engine_->drain_backend_promotions();
}

} // namespace battlemage
