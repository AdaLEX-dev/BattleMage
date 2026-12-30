#include "qwen4_cpu.h"

#include "quant.h"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <thread>

namespace battlemage {
inline const char* bm_getenv_cstr(const char* name) {
#ifdef _WIN32
    thread_local std::string bufs[8];
    thread_local unsigned next_slot = 0;
    char* p = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&p, &len, name) == 0 && p != nullptr) {
        std::string& s = bufs[next_slot++ & 7u];
        s.assign(p);
        std::free(p);
        return s.c_str();
    }
    return nullptr;
#else
    return std::getenv(name);
#endif
}


namespace {

double g_gdn_proj_ms = 0, g_gdn_state_ms = 0, g_gdn_out_ms = 0;
double g_ple_emb_ms = 0, g_ple_rest_ms = 0;
double now_ms_dbg() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now().time_since_epoch()).count();
}

// Lightweight persistent thread pool for CPU-side state math (GDN heads etc.).
class CpuPool {
public:
    CpuPool() {
        unsigned n = std::max(1u, std::thread::hardware_concurrency());
        n_ = std::min(n, 12u);
        for (unsigned i = 0; i < n_ - 1; ++i) workers_.emplace_back([this] { work(); });
    }
    ~CpuPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& t : workers_) if (t.joinable()) t.join();
    }
    void run(std::size_t total, const std::function<void(std::size_t)>& fn) {
        if (total == 0) return;
        if (n_ <= 1 || total == 1) {
            for (std::size_t i = 0; i < total; ++i) fn(i);
            return;
        }
        std::unique_lock<std::mutex> lk(mu_);
        fn_ = &fn;
        total_ = total;
        next_.store(0);
        done_ = 0;
        ++gen_;
        lk.unlock();
        cv_.notify_all();
        consume();
        lk.lock();
        done_cv_.wait(lk, [&] { return done_ == n_ - 1; });
    }
private:
    void consume() {
        const auto* fn = fn_;
        const std::size_t total = total_;
        for (;;) {
            const std::size_t i = next_.fetch_add(1);
            if (i >= total) break;
            (*fn)(i);
        }
    }
    void work() {
        std::uint64_t seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
            if (stop_) return;
            seen = gen_;
            lk.unlock();
            consume();
            lk.lock();
            if (++done_ == n_ - 1) done_cv_.notify_one();
        }
    }
    unsigned n_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    const std::function<void(std::size_t)>* fn_ = nullptr;
    std::size_t total_ = 0;
    std::atomic<std::size_t> next_{0};
    std::size_t done_ = 0;
    std::uint64_t gen_ = 0;
    bool stop_ = false;
};
CpuPool& cpu_pool() {
    static CpuPool pool;
    return pool;
}

#if defined(__AVX2__)
inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}
inline float dot_f32_avx2(const float* a, const float* b, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float s = hsum256_ps(acc);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

// Fast vectorized SiLU on n elements (n multiple of 8 typical; handles remainder scalar).
// Uses exp(x) = exp2(x * log2(e)) via a minimax polynomial on [-0.5,0.5] with range reduction.
inline __m256 exp256_ps(__m256 x) {
    const __m256 hi = _mm256_set1_ps(88.3762626647949f);
    const __m256 lo = _mm256_set1_ps(-88.3762626647949f);
    x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 c1 = _mm256_set1_ps(0.693359375f);
    const __m256 c2 = _mm256_set1_ps(-2.12194440e-4f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 t = _mm256_fnmadd_ps(fx, c1, x);
    t = _mm256_fnmadd_ps(fx, c2, t);
    const __m256 p0 = _mm256_set1_ps(1.9875691500e-4f);
    const __m256 p1 = _mm256_set1_ps(1.3981999507e-3f);
    const __m256 p2 = _mm256_set1_ps(8.3334519073e-3f);
    const __m256 p3 = _mm256_set1_ps(4.1665795894e-2f);
    const __m256 p4 = _mm256_set1_ps(1.6666665459e-1f);
    const __m256 p5 = _mm256_set1_ps(5.0000001201e-1f);
    __m256 y = _mm256_fmadd_ps(p0, t, p1);
    y = _mm256_fmadd_ps(y, t, p2);
    y = _mm256_fmadd_ps(y, t, p3);
    y = _mm256_fmadd_ps(y, t, p4);
    y = _mm256_fmadd_ps(y, t, p5);
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(t, t), _mm256_add_ps(t, _mm256_set1_ps(1.0f)));
    const __m256i emm0 = _mm256_cvtps_epi32(fx);
    const __m256i emm = _mm256_add_epi32(emm0, _mm256_set1_epi32(127));
    const __m256 e2 = _mm256_castsi256_ps(_mm256_slli_epi32(emm, 23));
    return _mm256_mul_ps(y, e2);
}
inline void sigmoid_inplace_f32(float* x, int n) {
    int i = 0;
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 neg = _mm256_sub_ps(zero, v);
        __m256 e = exp256_ps(neg);
        _mm256_storeu_ps(x + i, _mm256_div_ps(one, _mm256_add_ps(one, e)));
    }
    for (; i < n; ++i) x[i] = 1.0f / (1.0f + std::exp(-x[i]));
}
// out[i] = x[i] * sigmoid(x[i]) for n elements (AVX2 fast path).
inline void silu_f32_vec(const float* src, float* dst, int n) {
    int i = 0;
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(src + i);
        __m256 neg = _mm256_sub_ps(zero, v);
        __m256 e = exp256_ps(neg);
        _mm256_storeu_ps(dst + i, _mm256_div_ps(v, _mm256_add_ps(one, e)));
    }
    for (; i < n; ++i) dst[i] = src[i] / (1.0f + std::exp(-src[i]));
}
#else
inline float dot_f32_avx2(const float* a, const float* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(s);
}
inline void sigmoid_inplace_f32(float* x, int n) {
    for (int i = 0; i < n; ++i) x[i] = 1.0f / (1.0f + std::exp(-x[i]));
}
inline void silu_f32_vec(const float* src, float* dst, int n) {
    for (int i = 0; i < n; ++i) dst[i] = src[i] / (1.0f + std::exp(-src[i]));
}
#endif

float sigmoidf_fast(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + std::exp(-x));
    }
    const float e = std::exp(x);
    return e / (1.0f + e);
}

float silu_f(float x) { return x * sigmoidf_fast(x); }

float softplus_f(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

void linear_f32(const float* x, const float* w, float* y,
                std::size_t in_dim, std::size_t out_dim) {
    for (std::size_t o = 0; o < out_dim; ++o) {
        const float* row = w + o * in_dim;
        double acc = 0.0;
        for (std::size_t i = 0; i < in_dim; ++i) acc += static_cast<double>(x[i]) * row[i];
        y[o] = static_cast<float>(acc);
    }
}

void rms_norm(const float* x, const float* w, float* y, std::size_t n, float eps) {
    double ss = 0.0;
    for (std::size_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
    if (w) {
        for (std::size_t i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
    } else {
        for (std::size_t i = 0; i < n; ++i) y[i] = x[i] * inv;
    }
}

// ggml build_gdn_l2_norm: rms_norm(x, eps/n) * 1/sqrt(n) == x / sqrt(sum(x^2) + eps)
void l2_norm_gdn(const float* x, float* y, std::size_t n, float eps) {
    double ss = 0.0;
    for (std::size_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss) + eps);
    for (std::size_t i = 0; i < n; ++i) y[i] = x[i] * inv;
}

bool load_f32(const Model* model, const std::string& name, std::vector<float>& out) {
    Tensor t;
    if (!model->load_tensor_f32(name, t)) return false;
    if (t.dtype() != Tensor::DType::F32) return false;
    const std::size_t n = static_cast<std::size_t>(t.numel());
    out.resize(n);
    std::memcpy(out.data(), t.data(), n * sizeof(float));
    return true;
}

// Run a named linear through the optional backend if the weight is resident there; CPU fallback otherwise.
void linear_named(const Qwen4LinearBackend* be, const std::string& name,
                  const float* x, const float* w, float* y,
                  std::size_t in_dim, std::size_t out_dim) {
    if (be && !name.empty() && be->has_weight(name)) {
        // backend_ is logically const in these helpers
        auto* mbe = const_cast<Qwen4LinearBackend*>(be);
        Qwen4LinearJob job;
        job.name = name;
        job.x = x;
        job.in_dim = in_dim;
        job.out_dim = out_dim;
        job.y = y;
        if (mbe->run_batch({job})) return;
    }
    linear_f32(x, w, y, in_dim, out_dim);
}

} // namespace

struct Qwen4CpuEngine::LayerWeights {
    std::vector<float> hc_attn_norm, hc_attn_up, hc_attn_down_inject;
    std::vector<float> hc_ffn_norm, hc_ffn_up, hc_ffn_down_inject;

    bool is_recurrent = false;
    std::vector<float> wqkv_gate;
    std::vector<float> ssm_conv1d, ssm_dt, ssm_a, ssm_ba, ssm_norm, ssm_out;

    std::vector<float> wq, wk, wv, wo;
    std::vector<float> attn_q_norm, attn_k_norm;
    std::vector<float> idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;

    bool is_ple = false;
    std::vector<float> ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;

    std::vector<float> ffn_gate_inp, ffn_gate_inp_shexp;
    std::vector<float> ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
};

Qwen4CpuEngine::Qwen4CpuEngine() = default;
Qwen4CpuEngine::~Qwen4CpuEngine() = default;

bool Qwen4CpuEngine::init(const Model* model) {
    if (!model || !model->is_qwen4()) {
        std::cerr << "Qwen4CpuEngine: model is not qwen4exp\n";
        return false;
    }
    model_ = model;
    cfg_ = model->qwen4_config();
    layers_.clear();
    layers_.resize(static_cast<std::size_t>(cfg_.n_layers));
    seqs_.clear();
    moe_lam_ = 0.0f;
    moe_prot_ = 5;
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_MOE_CBIAS")) moe_lam_ = std::max(0.0f, std::strtof(e, nullptr));
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_MOE_CPROT")) moe_prot_ = std::max(0, std::atoi(e));
    const char* tr_env = bm_getenv_cstr("BATTLEMAGE_QWEN4_TIMING");
    timing_enabled_ = (tr_env && tr_env[0] == '1');
    const char* ag_env = bm_getenv_cstr("BATTLEMAGE_V095_ARGMAX");
    use_gpu_argmax_ = !(ag_env && ag_env[0] == '0');
    graph_cooldown_ = 0;
    return true;
}

Qwen4CpuEngine::SeqState& Qwen4CpuEngine::ensure_seq(int seq_id) {
    auto it = seqs_.find(seq_id);
    if (it != seqs_.end()) return it->second;
    SeqState st;
    const auto nl = static_cast<std::size_t>(cfg_.n_layers);
    st.ssm_state.resize(nl);
    st.conv_hist.resize(nl);
    st.k_cache.resize(nl);
    st.v_cache.resize(nl);
    st.idx_raw.resize(nl);
    st.idx_pooled.resize(nl);
    st.ple_hist.resize(nl);
    for (std::size_t il = 0; il < nl; ++il) {
        if (il < cfg_.is_recurrent.size() && cfg_.is_recurrent[il]) {
            const std::size_t n_v = static_cast<std::size_t>(cfg_.ssm_dt_rank);
            const std::size_t hv = static_cast<std::size_t>(cfg_.ssm_state_size);
            st.ssm_state[il].assign(n_v * hv * hv, 0.0f);
            const std::size_t n_k = static_cast<std::size_t>(cfg_.ssm_group_count);
            const std::size_t conv_channels = 2 * n_k * hv + n_v * hv;
            st.conv_hist[il].assign(static_cast<std::size_t>(std::max<std::int64_t>(cfg_.ssm_conv_kernel - 1, 0)) * conv_channels, 0.0f);
        }
    }
    auto res = seqs_.emplace(seq_id, std::move(st));
    return res.first->second;
}

void Qwen4CpuEngine::reset_sequence(int seq_id) {
    seqs_.erase(seq_id);
    graph_cooldown_ = 0;
    if (backend_) backend_->reset_backend_state();
}

void Qwen4CpuEngine::compute_ple_rows(const SeqState& st, std::int32_t token,
                                      std::vector<std::int64_t>& rows) const {
    const int n_heads_ple = static_cast<int>(cfg_.ple_n_heads);
    const int ngram = static_cast<int>(cfg_.ple_ngram_size);
    const int eos = static_cast<int>(cfg_.ple_eos_token_id);
    const int per_gram = static_cast<int>(cfg_.ple_heads_per_ngram);
    std::vector<std::int64_t> ctx(static_cast<std::size_t>(ngram), 0);
    ctx[0] = token;
    const int n_prev = static_cast<int>(st.prev_tokens.size());
    bool cut = false;
    for (int s = 1; s < ngram; ++s) {
        const int pidx = n_prev - s;
        const std::int32_t t = (pidx >= 0) ? st.prev_tokens[static_cast<std::size_t>(pidx)] : -1;
        if (t < 0 || t == eos) cut = true;
        ctx[static_cast<std::size_t>(s)] = cut ? eos : t;
    }
    rows.assign(static_cast<std::size_t>(n_heads_ple), 0);
    for (int n = 2; n <= ngram; ++n) {
        std::uint64_t mixed = static_cast<std::uint64_t>(ctx[0]) * cfg_.ple_layer_multipliers[0];
        for (int j = 1; j < n; ++j) {
            mixed ^= static_cast<std::uint64_t>(ctx[static_cast<std::size_t>(j)]) *
                     cfg_.ple_layer_multipliers[static_cast<std::size_t>(j)];
        }
        const int base = (n - 2) * per_gram;
        for (int g = 0; g < per_gram; ++g) {
            const int h_i = base + g;
            rows[static_cast<std::size_t>(h_i)] = static_cast<std::int64_t>(
                mixed % cfg_.ple_head_vocab_sizes[static_cast<std::size_t>(h_i)] +
                cfg_.ple_head_offsets[static_cast<std::size_t>(h_i)]);
        }
    }
}

void Qwen4CpuEngine::set_linear_backend(Qwen4LinearBackend* backend) {
    if (backend_ != backend) {
        backend_ = backend;
        for (auto& lw : layers_) lw.reset();
        if (cfg_.valid && cfg_.n_layers > 0 &&
            layers_.size() != static_cast<std::size_t>(cfg_.n_layers)) {
            layers_.resize(static_cast<std::size_t>(cfg_.n_layers));
        }
        head_hc_loaded_ = false;
    }
}

void Qwen4CpuEngine::get_backend_stats(Qwen4BackendStats& out) const {
    out = Qwen4BackendStats{};
    if (backend_) backend_->get_stats(out);
}

void Qwen4CpuEngine::get_backend_subprofile(Qwen4Subprofile& out) const {
    out = Qwen4Subprofile{};
    if (backend_) backend_->get_subprofile(out);
}

void Qwen4CpuEngine::reset_backend_subprofile() {
    if (backend_) backend_->reset_subprofile();
}

void Qwen4CpuEngine::drain_backend_promotions() {
    if (backend_) backend_->drain_promotions();
}

bool Qwen4CpuEngine::load_layer(int il, LayerWeights& lw, bool verbose) const {
    const std::string p = "blk." + std::to_string(il) + ".";
    auto need_vec = [&](const std::string& name, std::vector<float>& out) -> bool {
        if (!load_f32(model_, p + name, out)) {
            std::cerr << "Qwen4CpuEngine: missing/failed tensor " << p + name << "\n";
            return false;
        }
        return true;
    };
    auto need_mat = [&](const std::string& name, std::vector<float>& out) -> bool {
        if (backend_ && backend_->has_weight(p + name)) {
            return true;
        }
        return need_vec(name, out);
    };

    if (!need_vec("hc_attn_norm.weight", lw.hc_attn_norm)) return false;
    if (!need_mat("hc_attn_up.weight", lw.hc_attn_up)) return false;
    if (!need_mat("hc_attn_down_inject.weight", lw.hc_attn_down_inject)) return false;
    if (!need_vec("hc_ffn_norm.weight", lw.hc_ffn_norm)) return false;
    if (!need_mat("hc_ffn_up.weight", lw.hc_ffn_up)) return false;
    if (!need_mat("hc_ffn_down_inject.weight", lw.hc_ffn_down_inject)) return false;

    lw.is_recurrent = (il < static_cast<int>(cfg_.is_recurrent.size())) && cfg_.is_recurrent[static_cast<std::size_t>(il)] != 0;

    if (lw.is_recurrent) {
        if (!need_mat("attn_qkv_gate.weight", lw.wqkv_gate)) return false;
        if (!need_vec("ssm_conv1d.weight", lw.ssm_conv1d)) return false;
        if (!need_vec("ssm_dt.bias", lw.ssm_dt)) return false;
        if (!need_vec("ssm_a", lw.ssm_a)) return false;
        if (!need_mat("ssm_beta_alpha.weight", lw.ssm_ba)) return false;
        if (!need_vec("ssm_norm.weight", lw.ssm_norm)) return false;
        if (!need_mat("ssm_out.weight", lw.ssm_out)) return false;
    } else {
        if (!need_mat("attn_q.weight", lw.wq)) return false;
        if (!need_mat("attn_k.weight", lw.wk)) return false;
        if (!need_mat("attn_v.weight", lw.wv)) return false;
        if (!need_mat("attn_output.weight", lw.wo)) return false;
        if (!need_vec("attn_q_norm.weight", lw.attn_q_norm)) return false;
        if (!need_vec("attn_k_norm.weight", lw.attn_k_norm)) return false;
        if (cfg_.indexer_n_head > 0) {
            if (!need_mat("indexer.q_proj.weight", lw.idx_q_proj)) return false;
            if (!need_mat("indexer.k_proj.weight", lw.idx_k_proj)) return false;
            if (!need_vec("indexer.q_norm.weight", lw.idx_q_norm)) return false;
            if (!need_vec("indexer.k_norm.weight", lw.idx_k_norm)) return false;
        }
    }

    lw.is_ple = false;
    for (std::int64_t pl : cfg_.ple_layers) {
        if (pl == il) lw.is_ple = true;
    }
    if (lw.is_ple) {
        if (!need_mat("ple_key.weight", lw.ple_key)) return false;
        if (!need_mat("ple_value.weight", lw.ple_value)) return false;
        if (!need_vec("ple_norm_key.weight", lw.ple_norm_key)) return false;
        if (!need_vec("ple_norm_query.weight", lw.ple_norm_query)) return false;
        if (!need_vec("ple_norm_conv.weight", lw.ple_norm_conv)) return false;
        if (!need_vec("ple_conv1d.weight", lw.ple_conv1d)) return false;
    }

    if (!need_mat("ffn_gate_inp.weight", lw.ffn_gate_inp)) return false;
    if (!need_vec("ffn_gate_inp_shexp.weight", lw.ffn_gate_inp_shexp)) return false;
    if (!need_mat("ffn_gate_shexp.weight", lw.ffn_gate_shexp)) return false;
    if (!need_mat("ffn_up_shexp.weight", lw.ffn_up_shexp)) return false;
    if (!need_mat("ffn_down_shexp.weight", lw.ffn_down_shexp)) return false;

    if (verbose) {
        std::cout << "  loaded layer " << il << (lw.is_recurrent ? " [GDN]" : " [QSA]")
                  << (lw.is_ple ? " [PLE]" : "") << "\n";
    }
    return true;
}

static void compute_expert_ffn(const Model* model, int il, int expert,
                               const float* x, float weight,
                               std::vector<float>& acc_out,
                               int embd, int n_ff) {
    const std::string p = "blk." + std::to_string(il) + ".";
    std::vector<float> wg, wu, wd;
    // ffn_gate_exps / ffn_up_exps: row-major [n_expert, n_ff, embd]
    if (!model->load_tensor_f32_rows(p + "ffn_gate_exps.weight",
                                     static_cast<std::uint64_t>(expert) * static_cast<std::uint64_t>(n_ff),
                                     static_cast<std::uint64_t>(n_ff), wg)) {
        return;
    }
    if (!model->load_tensor_f32_rows(p + "ffn_up_exps.weight",
                                     static_cast<std::uint64_t>(expert) * static_cast<std::uint64_t>(n_ff),
                                     static_cast<std::uint64_t>(n_ff), wu)) {
        return;
    }
    // ffn_down_exps: row-major [n_expert, embd, n_ff]
    if (!model->load_tensor_f32_rows(p + "ffn_down_exps.weight",
                                     static_cast<std::uint64_t>(expert) * static_cast<std::uint64_t>(embd),
                                     static_cast<std::uint64_t>(embd), wd)) {
        return;
    }

    std::vector<float> gate(static_cast<std::size_t>(n_ff));
    std::vector<float> up(static_cast<std::size_t>(n_ff));
    std::vector<float> act(static_cast<std::size_t>(n_ff));
    std::vector<float> down(static_cast<std::size_t>(embd), 0.0f);
    linear_f32(x, wg.data(), gate.data(), static_cast<std::size_t>(embd), static_cast<std::size_t>(n_ff));
    linear_f32(x, wu.data(), up.data(), static_cast<std::size_t>(embd), static_cast<std::size_t>(n_ff));
    for (int i = 0; i < n_ff; ++i) act[static_cast<std::size_t>(i)] = silu_f(gate[static_cast<std::size_t>(i)]) * up[static_cast<std::size_t>(i)];
    linear_f32(act.data(), wd.data(), down.data(), static_cast<std::size_t>(n_ff), static_cast<std::size_t>(embd));
    for (int i = 0; i < embd; ++i) acc_out[static_cast<std::size_t>(i)] += weight * down[static_cast<std::size_t>(i)];
}

void Qwen4CpuEngine::hc_mix(const std::vector<float>& res_hc,
                            const std::vector<float>& w_norm,
                            const std::vector<float>& w_down,
                            const std::vector<float>& w_up,
                            const std::string& prefix,
                            std::vector<float>& mixed,
                            std::vector<float>& inject,
                            bool has_inject,
                            int hc, int embd, float eps) const {
    const std::size_t hc_dim = static_cast<std::size_t>(hc) * embd;
    const std::size_t hc_lr = static_cast<std::size_t>(cfg_.hc_low_rank);
    mixed.assign(static_cast<std::size_t>(embd), 0.0f);
    inject.assign(static_cast<std::size_t>(hc), 0.0f);
    if (backend_) {
        auto* mbe = const_cast<Qwen4LinearBackend*>(backend_);
        if (mbe->hc_mix_step(prefix, res_hc.data(), w_norm.data(), w_down.data(), w_up.data(),
                             has_inject, hc, embd, static_cast<int>(hc_lr), eps,
                             mixed.data(), inject.data())) {
            return;
        }
    }
    std::vector<float> xn(hc_dim);
    for (int s = 0; s < hc; ++s) {
        const float* xs = res_hc.data() + static_cast<std::size_t>(s) * embd;
        float* ys = xn.data() + static_cast<std::size_t>(s) * embd;
        const float* ws = w_norm.data() + static_cast<std::size_t>(s) * embd;
        double ss = 0.0;
        for (int i = 0; i < embd; ++i) ss += static_cast<double>(xs[i]) * xs[i];
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(embd)) + eps);
        for (int i = 0; i < embd; ++i) ys[i] = xs[i] * inv * ws[i];
    }

    const std::size_t n_lo = hc_lr;
    const std::size_t n_total = hc_lr + (has_inject ? static_cast<std::size_t>(hc) : 0);
    std::vector<float> lo_inject(n_total, 0.0f);
    // w_down rows are [n_total, hc_dim] but the tensor has (hc_lr+hc) rows for layers (or hc_lr for output_hc_down).
    if (has_inject && !prefix.empty()) {
        linear_named(backend_, prefix + "down_inject.weight", xn.data(), w_down.data(), lo_inject.data(),
                     hc_dim, n_total);
        for (std::size_t r = 0; r < n_total; ++r) lo_inject[r] /= static_cast<float>(hc);
    } else {
        // output_hc_down has hc_lr rows (no inject) -> backend name "output_hc_down.weight"
        if (!has_inject && !prefix.empty() && backend_ && backend_->has_weight(prefix + "down.weight")) {
            linear_named(backend_, prefix + "down.weight", xn.data(), w_down.data(), lo_inject.data(),
                         hc_dim, n_total);
            for (std::size_t r = 0; r < n_total; ++r) lo_inject[r] /= static_cast<float>(hc);
        } else {
            for (std::size_t r = 0; r < n_total; ++r) {
                const float* row = w_down.data() + r * hc_dim;
                double acc = 0.0;
                for (std::size_t i = 0; i < hc_dim; ++i) acc += static_cast<double>(xn[i]) * row[i];
                lo_inject[r] = static_cast<float>(acc) / static_cast<float>(hc);
            }
        }
    }
    inject.assign(static_cast<std::size_t>(hc), 0.0f);
    if (has_inject) {
        for (int s = 0; s < hc; ++s) {
            inject[static_cast<std::size_t>(s)] = 2.0f * sigmoidf_fast(lo_inject[hc_lr + static_cast<std::size_t>(s)]);
        }
    }

    std::vector<float> lo(n_lo);
    for (std::size_t i = 0; i < n_lo; ++i) lo[i] = silu_f(lo_inject[i]);

    // w_up is [hc_dim, hc_lr] row-major
    std::vector<float> gate(hc_dim, 0.0f);
    if (!prefix.empty()) {
        linear_named(backend_, prefix + "up.weight", lo.data(), w_up.data(), gate.data(), hc_lr, hc_dim);
    } else {
        for (std::size_t r = 0; r < hc_dim; ++r) {
            const float* row = w_up.data() + r * hc_lr;
            double acc = 0.0;
            for (std::size_t i = 0; i < hc_lr; ++i) acc += static_cast<double>(lo[i]) * row[i];
            gate[r] = static_cast<float>(acc);
        }
    }

    mixed.assign(static_cast<std::size_t>(embd), 0.0f);
    for (int s = 0; s < hc; ++s) {
        const float* xs = xn.data() + static_cast<std::size_t>(s) * embd;
        const float* gs = gate.data() + static_cast<std::size_t>(s) * embd;
        for (int i = 0; i < embd; ++i) {
            mixed[static_cast<std::size_t>(i)] += xs[i] * sigmoidf_fast(gs[i]);
        }
    }
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (int i = 0; i < embd; ++i) mixed[static_cast<std::size_t>(i)] *= inv_hc;
}

void Qwen4CpuEngine::hc_combine(std::vector<float>& res_hc,
                                const std::vector<float>& block_out,
                                const std::vector<float>& inject,
                                int hc, int embd) const {
    for (int s = 0; s < hc; ++s) {
        const float w = inject.empty() ? 1.0f : inject[static_cast<std::size_t>(s)];
        float* rs = res_hc.data() + static_cast<std::size_t>(s) * embd;
        for (int i = 0; i < embd; ++i) rs[i] += block_out[static_cast<std::size_t>(i)] * w;
    }
}

void Qwen4CpuEngine::apply_imrope_head(float* x, int head_dim, int rope_dim,
                                       float freq_base, double pos) {
    (void)head_dim;
    const int half = rope_dim / 2;
    const double inv_base = 1.0 / static_cast<double>(freq_base);
    for (int i = 0; i < half; ++i) {
        const double freq = std::pow(inv_base, (2.0 * static_cast<double>(i)) / static_cast<double>(rope_dim));
        const double theta = pos * freq;
        const float c = static_cast<float>(std::cos(theta));
        const float s = static_cast<float>(std::sin(theta));
        const float x0 = x[i];
        const float x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
    }
}

// Precomputed RoPE (partial mRoPE, NEOX pairs) cos/sin table for a single (pos, rope_dim).
// Avoids recomputing pow/cos/sin per head (kernels call apply for ~22 heads per QSA layer).
struct MropeTable {
    int half = 0;
    std::vector<float> c, s;
    void build(int rope_dim, float freq_base, double pos) {
        half = rope_dim / 2;
        c.resize(static_cast<std::size_t>(half));
        s.resize(static_cast<std::size_t>(half));
        const double inv_base = 1.0 / static_cast<double>(freq_base);
        for (int i = 0; i < half; ++i) {
            const double freq = std::pow(inv_base, (2.0 * static_cast<double>(i)) / static_cast<double>(rope_dim));
            const double theta = pos * freq;
            c[static_cast<std::size_t>(i)] = static_cast<float>(std::cos(theta));
            s[static_cast<std::size_t>(i)] = static_cast<float>(std::sin(theta));
        }
    }
    inline void apply(float* x) const {
        for (int i = 0; i < half; ++i) {
            const float x0 = x[i];
            const float x1 = x[i + half];
            const float ci = c[static_cast<std::size_t>(i)];
            const float si = s[static_cast<std::size_t>(i)];
            x[i] = x0 * ci - x1 * si;
            x[i + half] = x0 * si + x1 * ci;
        }
    }
};

bool Qwen4CpuEngine::forward(const std::vector<std::int32_t>& tokens,
                             std::vector<float>& last_logits,
                             int seq_id,
                             std::vector<float>* all_logits,
                             bool verbose) {
    if (!model_ || tokens.empty()) return false;
    if (all_logits) all_logits->clear();
    // Chunked GPU prefill fast path for multi-token prompts (requires all layers pre-loaded or
    // loads layers once up front so W4A8 chunk path can run per layer across the whole chunk).
    if (all_logits == nullptr && backend_ && backend_->has_experts() &&
        tokens.size() >= 4 && !verbose) {
        const char* penv = bm_getenv_cstr("BATTLEMAGE_V095_PREFILL");
        const bool prefill_on = (!penv || penv[0] != '0');
        if (prefill_on) {
            bool layers_ok = true;
            for (int il = 0; il < static_cast<int>(cfg_.n_layers); ++il) {
                if (!layers_[static_cast<std::size_t>(il)]) {
                    auto lw = std::make_unique<LayerWeights>();
                    if (!load_layer(il, *lw, false)) { layers_ok = false; break; }
                    layers_[static_cast<std::size_t>(il)] = std::move(lw);
                }
            }
            if (layers_ok) {
                std::vector<float> chunk_last;
                if (forward_prefill_chunked(seq_id, tokens, chunk_last, 0, true)) {
                    last_logits = std::move(chunk_last);
                    return true;
                }
            }
        }
    }
    for (const auto tok : tokens) {
        std::vector<float> logits;
        if (!forward_token(seq_id, tok, logits, verbose)) return false;
        if (all_logits) {
            all_logits->insert(all_logits->end(), logits.begin(), logits.end());
        }
        last_logits = std::move(logits);
    }
    return true;
}

bool Qwen4CpuEngine::forward_prefill_only(int seq_id, const std::vector<std::int32_t>& tokens) {
    if (!model_ || tokens.empty()) return false;
    if (backend_ && backend_->has_experts() && tokens.size() >= 4) {
        const char* penv = bm_getenv_cstr("BATTLEMAGE_V095_PREFILL");
        const bool prefill_on = (!penv || penv[0] != '0');
        if (prefill_on) {
            bool layers_ok = true;
            for (int il = 0; il < static_cast<int>(cfg_.n_layers); ++il) {
                if (!layers_[static_cast<std::size_t>(il)]) {
                    auto lw = std::make_unique<LayerWeights>();
                    if (!load_layer(il, *lw, false)) { layers_ok = false; break; }
                    layers_[static_cast<std::size_t>(il)] = std::move(lw);
                }
            }
            if (layers_ok) {
                std::vector<float> dummy;
                if (forward_prefill_chunked(seq_id, tokens, dummy, 0, false)) return true;
            }
        }
    }
    std::vector<float> dummy;
    return forward(tokens, dummy, seq_id, nullptr, false);
}

bool Qwen4CpuEngine::forward_prefill_chunked(int seq_id, const std::vector<std::int32_t>& tokens,
                                             std::vector<float>& last_logits, int chunk_size,
                                             bool compute_logits) {
    if (!backend_ || tokens.empty()) return false;
    const int embd = static_cast<int>(cfg_.embd_dim);
    const int hc = static_cast<int>(cfg_.hc_count);
    const int hc_lr = static_cast<int>(cfg_.hc_low_rank);
    const int vocab = static_cast<int>(cfg_.vocab_size);
    const int n_heads = static_cast<int>(cfg_.n_heads);
    const int n_kv = static_cast<int>(cfg_.n_kv_heads);
    const int hd = static_cast<int>(cfg_.head_dim);
    const int idx_h = static_cast<int>(cfg_.indexer_n_head);
    const int idx_dim = static_cast<int>(cfg_.indexer_head_dim);
    const int kpool = static_cast<int>(cfg_.indexer_kpool);
    const int top_k = static_cast<int>(cfg_.indexer_top_k);
    const int rope_dim = static_cast<int>(cfg_.rope_dim);
    const int n_k = static_cast<int>(cfg_.ssm_group_count);
    const int n_v = static_cast<int>(cfg_.ssm_dt_rank);
    const int S = static_cast<int>(cfg_.ssm_state_size);
    const int d_conv = static_cast<int>(cfg_.ssm_conv_kernel);
    const int n_heads_ple = static_cast<int>(cfg_.ple_n_heads);
    const int hd_ple = static_cast<int>(cfg_.ple_head_dim);
    const int ngram = static_cast<int>(cfg_.ple_ngram_size);
    const int kern = static_cast<int>(cfg_.ple_conv_kernel);

    SeqState& st = ensure_seq(seq_id);
    if (!head_hc_loaded_) {
        if (!load_f32(model_, "output_hc_norm.weight", head_hc_norm_) ||
            !load_f32(model_, "output_hc_up.weight", head_hc_up_) ||
            !load_f32(model_, "output_hc_down.weight", head_hc_down_)) {
            return false;
        }
        head_hc_loaded_ = true;
    }
    if (chunk_size <= 0) {
        chunk_size = 512;
        if (const char* ce = bm_getenv_cstr("BATTLEMAGE_PREFILL_CHUNK")) {
            const int v = std::atoi(ce);
            if (v > 0) chunk_size = v;
        }
        chunk_size = std::clamp(chunk_size, 1, 1024);
    }
    const auto t_prefill_wall0 = std::chrono::high_resolution_clock::now();

    // v0.9.8 Layer-Major full-prompt prefill path (each non-VRAM expert loaded once per layer).
    bool use_layer_major = (tokens.size() >= 512);
    if (const char* lm = bm_getenv_cstr("BATTLEMAGE_PREFILL_LAYER_MAJOR")) {
        if (lm[0] == '0') use_layer_major = false;
        else if (lm[0] == '1') use_layer_major = true;
        else if (const char* c = bm_getenv_cstr("BATTLEMAGE_PREFILL_CHUNK")) {
            const int v = std::atoi(c);
            if (v > 0) use_layer_major = (tokens.size() >= static_cast<std::size_t>(v));
        }
    }
    const char* l2strip_env = bm_getenv_cstr("BATTLEMAGE_EXL3_PREF_L2STRIP");
    const bool exl3_l2strip_on = (!l2strip_env || l2strip_env[0] != '0');
    if (use_layer_major && backend_ && (!backend_->exl3_active() || exl3_l2strip_on)) {
        // Macro-window cap prevents [N, hc, embd] residual allocation exploding at 96K+ ctx.
        std::size_t lm_max_tokens = (backend_->exl3_active() && (st.num_tokens + tokens.size() > 32768u))
                                        ? 2048u : 4096u;
        if (const char* mw = bm_getenv_cstr("BATTLEMAGE_PREFILL_LM_MAX_TOKENS")) {
            const int v = std::atoi(mw);
            if (v > 0) lm_max_tokens = static_cast<std::size_t>(std::clamp(v, 512, 8192));
        }
        bool lm_ok = true;
        for (std::size_t w0 = 0; w0 < tokens.size(); w0 += lm_max_tokens) {
            const std::size_t wn = std::min(lm_max_tokens, tokens.size() - w0);
            const bool is_final_win = (w0 + wn == tokens.size());
            std::vector<std::int32_t> win_tokens(
                tokens.begin() + static_cast<std::ptrdiff_t>(w0),
                tokens.begin() + static_cast<std::ptrdiff_t>(w0 + wn));
            const std::int64_t pos0 = st.num_tokens;
            if (!backend_->prefill_full_begin(win_tokens, pos0, static_cast<int>(wn), hc, embd)) {
                lm_ok = false;
                break;
            }
            std::vector<std::int64_t> ple_rows_all(wn * static_cast<std::size_t>(n_heads_ple));
            {
                const auto t_ple0 = std::chrono::high_resolution_clock::now();
                std::vector<std::int32_t> wprev = st.prev_tokens;
                for (std::size_t t = 0; t < wn; ++t) {
                    std::vector<std::int64_t> rr;
                    compute_ple_rows(st, win_tokens[t], rr);
                    std::memcpy(ple_rows_all.data() + t * static_cast<std::size_t>(n_heads_ple),
                                rr.data(), static_cast<std::size_t>(n_heads_ple) * sizeof(std::int64_t));
                    const int n_keep = std::max<int>(ngram - 1, 0);
                    st.prev_tokens.push_back(win_tokens[t]);
                    if (static_cast<int>(st.prev_tokens.size()) > n_keep) {
                        st.prev_tokens.erase(st.prev_tokens.begin());
                    }
                }
                st.prev_tokens = std::move(wprev);
                backend_->add_prefill_ple_rows_ms(std::chrono::duration<double, std::milli>(
                    std::chrono::high_resolution_clock::now() - t_ple0).count());
            }

            constexpr int SUB = 512;
            for (int il = 0; il < static_cast<int>(cfg_.n_layers); ++il) {
                const LayerWeights& lw = *layers_[static_cast<std::size_t>(il)];
                for (std::size_t t0 = 0; t0 < wn; t0 += static_cast<std::size_t>(SUB)) {
                    const int m = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(SUB), wn - t0));
                    const std::int64_t sp0 = pos0 + static_cast<std::int64_t>(t0);
                    if (!backend_->prefill_full_set_slice(static_cast<int>(t0), m, hc, embd)) return false;
                    if (lw.is_ple) {
                        if (!backend_->prefill_chunk_ple(
                                il, m,
                                ple_rows_all.data() + t0 * static_cast<std::size_t>(n_heads_ple),
                                n_heads_ple, hd_ple,
                                lw.ple_norm_key.data(), lw.ple_norm_query.data(),
                                lw.ple_norm_conv.data(), lw.ple_conv1d.data(),
                                hc, embd, ngram, kern, cfg_.rms_eps, sp0 == 0)) {
                            return false;
                        }
                    }
                    if (lw.is_recurrent) {
                        if (!backend_->prefill_chunk_gdn(
                                il, sp0, m,
                                lw.hc_attn_norm.data(),
                                lw.ssm_conv1d.data(), lw.ssm_dt.data(), lw.ssm_a.data(),
                                lw.ssm_norm.data(), hc, embd, hc_lr, n_k, n_v, S,
                                d_conv, cfg_.rms_eps)) {
                            return false;
                        }
                    } else {
                        if (!backend_->prefill_chunk_qsa(
                                il, sp0, m,
                                lw.hc_attn_norm.data(),
                                lw.idx_k_norm.data(), lw.idx_q_norm.data(),
                                lw.attn_q_norm.data(), lw.attn_k_norm.data(),
                                hc, embd, hc_lr, n_heads, n_kv, hd,
                                idx_h, idx_dim, kpool, top_k,
                                rope_dim, cfg_.rope_theta, cfg_.rms_eps)) {
                            return false;
                        }
                    }
                }
                if (!backend_->prefill_full_layer_moe(il, static_cast<int>(wn), lw.hc_ffn_norm.data(),
                                                      moe_lam_, moe_prot_)) {
                    return false;
                }
            }
            if (backend_->has_mtp()) {
                backend_->mtp_prefill_catchup(win_tokens, pos0, static_cast<int>(wn));
            }

            // Advance sequence state for this macro-window.
            for (std::int32_t tok : win_tokens) {
                st.num_tokens++;
                const int n_keep = std::max<int>(ngram - 1, 0);
                st.prev_tokens.push_back(tok);
                if (static_cast<int>(st.prev_tokens.size()) > n_keep) {
                    st.prev_tokens.erase(st.prev_tokens.begin());
                }
            }
            if (is_final_win && compute_logits) {
                std::vector<float> chunk_last;
                if (!backend_->prefill_full_end(static_cast<int>(wn), hc, embd, chunk_last)) {
                    return false;
                }
                backend_->set_token_pos(pos0 + static_cast<std::int64_t>(wn) - 1);
                last_logits.assign(static_cast<std::size_t>(vocab), 0.0f);
                const auto t_lm0 = std::chrono::high_resolution_clock::now();
                backend_->output_hc_lm_dev_step(head_hc_norm_.data(), hc, embd, hc_lr,
                                                cfg_.rms_eps, vocab, last_logits.data());
                backend_->add_prefill_lm_ms(std::chrono::duration<double, std::milli>(
                    std::chrono::high_resolution_clock::now() - t_lm0).count());
            }
        }
        if (lm_ok) {
            backend_->add_prefill_wall_ms(std::chrono::duration<double, std::milli>(
                std::chrono::high_resolution_clock::now() - t_prefill_wall0).count());
            return compute_logits ? !last_logits.empty() : true;
        }
    }

    for (std::size_t t0 = 0; t0 < tokens.size(); t0 += static_cast<std::size_t>(chunk_size)) {
        const std::size_t mc = std::min<std::size_t>(static_cast<std::size_t>(chunk_size), tokens.size() - t0);
        const bool is_final = (t0 + mc == tokens.size());
        std::vector<std::int32_t> chunk_toks(tokens.begin() + static_cast<std::ptrdiff_t>(t0),
                                             tokens.begin() + static_cast<std::ptrdiff_t>(t0 + mc));
        const std::int64_t pos0 = st.num_tokens;
        if (!backend_->prefill_chunk_begin(chunk_toks, pos0, static_cast<int>(mc), hc, embd)) return false;

        // Precompute PLE hash rows for all tokens in this chunk (sequentially advancing prev_tokens).
        std::vector<std::int64_t> ple_rows_all(mc * static_cast<std::size_t>(n_heads_ple));
        {
            const auto t_ple0 = std::chrono::high_resolution_clock::now();
            std::vector<std::int32_t> saved_prev = st.prev_tokens;
            for (std::size_t t = 0; t < mc; ++t) {
                std::vector<std::int64_t> rr;
                compute_ple_rows(st, chunk_toks[t], rr);
                std::memcpy(ple_rows_all.data() + t * static_cast<std::size_t>(n_heads_ple),
                            rr.data(), static_cast<std::size_t>(n_heads_ple) * sizeof(std::int64_t));
                const int n_keep = std::max<int>(ngram - 1, 0);
                st.prev_tokens.push_back(chunk_toks[t]);
                if (static_cast<int>(st.prev_tokens.size()) > n_keep) {
                    st.prev_tokens.erase(st.prev_tokens.begin());
                }
            }
            st.prev_tokens = std::move(saved_prev);
            if (backend_) {
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::high_resolution_clock::now() - t_ple0).count();
                backend_->add_prefill_ple_rows_ms(ms);
            }
        }

        for (int il = 0; il < static_cast<int>(cfg_.n_layers); ++il) {
            const LayerWeights& lw = *layers_[static_cast<std::size_t>(il)];
            if (lw.is_ple) {
                if (!backend_->prefill_chunk_ple(il, static_cast<int>(mc), ple_rows_all.data(),
                                                 n_heads_ple, hd_ple,
                                                 lw.ple_norm_key.data(), lw.ple_norm_query.data(),
                                                 lw.ple_norm_conv.data(), lw.ple_conv1d.data(),
                                                 hc, embd, ngram, kern, cfg_.rms_eps, pos0 == 0)) {
                    return false;
                }
            }
            if (lw.is_recurrent) {
                if (!backend_->prefill_chunk_gdn(il, pos0, static_cast<int>(mc),
                                                 lw.hc_attn_norm.data(),
                                                 lw.ssm_conv1d.data(), lw.ssm_dt.data(), lw.ssm_a.data(),
                                                 lw.ssm_norm.data(), hc, embd, hc_lr, n_k, n_v, S,
                                                 d_conv, cfg_.rms_eps)) {
                    return false;
                }
            } else {
                if (!backend_->prefill_chunk_qsa(il, pos0, static_cast<int>(mc),
                                                 lw.hc_attn_norm.data(),
                                                 lw.idx_k_norm.data(), lw.idx_q_norm.data(),
                                                 lw.attn_q_norm.data(), lw.attn_k_norm.data(),
                                                 hc, embd, hc_lr, n_heads, n_kv, hd,
                                                 idx_h, idx_dim, kpool, top_k,
                                                 rope_dim, cfg_.rope_theta, cfg_.rms_eps)) {
                    return false;
                }
            }
            if (!backend_->prefill_chunk_moe(il, static_cast<int>(mc), lw.hc_ffn_norm.data(),
                                             moe_lam_, moe_prot_)) {
                return false;
            }
        }
        if (backend_->has_mtp()) {
            backend_->mtp_prefill_catchup(chunk_toks, pos0, static_cast<int>(mc));
        }

        // Advance sequence state (num_tokens, prev_tokens) after successful chunk.
        for (std::int32_t tok : chunk_toks) {
            st.num_tokens++;
            const int n_keep = std::max<int>(ngram - 1, 0);
            st.prev_tokens.push_back(tok);
            if (static_cast<int>(st.prev_tokens.size()) > n_keep) {
                st.prev_tokens.erase(st.prev_tokens.begin());
            }
        }
        if (is_final && compute_logits) {
            std::vector<float> chunk_last;
            if (!backend_->prefill_chunk_end(static_cast<int>(mc), hc, embd, hc_lr,
                                             cfg_.rms_eps, vocab, chunk_last)) {
                return false;
            }
            backend_->set_token_pos(pos0 + static_cast<std::int64_t>(mc) - 1);
            last_logits.assign(static_cast<std::size_t>(vocab), 0.0f);
            const auto t_lm0 = std::chrono::high_resolution_clock::now();
            backend_->output_hc_lm_dev_step(head_hc_norm_.data(), hc, embd, hc_lr,
                                            cfg_.rms_eps, vocab, last_logits.data());
            backend_->add_prefill_lm_ms(std::chrono::duration<double, std::milli>(
                std::chrono::high_resolution_clock::now() - t_lm0).count());
        }
    }
    if (backend_) {
        backend_->add_prefill_wall_ms(std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t_prefill_wall0).count());
    }
    return compute_logits ? !last_logits.empty() : true;
}

bool Qwen4CpuEngine::forward_token(int seq_id, std::int32_t token,
                                   std::vector<float>& logits, bool verbose) {
    return forward_token_impl(seq_id, token, logits, verbose, nullptr);
}

bool Qwen4CpuEngine::forward_token_argmax(int seq_id, std::int32_t token,
                                          std::span<float> logits_out, std::int32_t& out_token) {
    std::vector<float> logits;
    bool ok = false;
    if (backend_) {
        ok = forward_token_impl(seq_id, token, logits, false, &out_token);
        if (ok) return true;
    }
    ok = forward_token_impl(seq_id, token, logits, false, nullptr);
    if (!ok) return false;
    if (!logits.empty()) {
        auto it = std::max_element(logits.begin(), logits.end());
        out_token = static_cast<std::int32_t>(std::distance(logits.begin(), it));
        if (!logits_out.empty()) {
            const std::size_t n = std::min(logits_out.size(), logits.size());
            std::memcpy(logits_out.data(), logits.data(), n * sizeof(float));
        }
        return true;
    }
    return false;
}

void Qwen4CpuEngine::ple_layer(const LayerWeights& lw, SeqState& st, int il,
                               std::int32_t token, std::vector<float>& res_hc) const {
    const int embd = static_cast<int>(cfg_.embd_dim);
    const int hc = static_cast<int>(cfg_.hc_count);
    const int hc_dim = hc * embd;
    const int n_heads = static_cast<int>(cfg_.ple_n_heads);
    const int head_dim = static_cast<int>(cfg_.ple_head_dim);
    const int ngram = static_cast<int>(cfg_.ple_ngram_size);
    const int eos = static_cast<int>(cfg_.ple_eos_token_id);
    const int per_gram = static_cast<int>(cfg_.ple_heads_per_ngram);

    // n-gram hashes
    std::vector<std::int64_t> ctx(static_cast<std::size_t>(ngram), 0);
    ctx[0] = token;
    const int n_prev = static_cast<int>(st.prev_tokens.size());
    bool cut = false;
    for (int s = 1; s < ngram; ++s) {
        const int pidx = n_prev - s;
        const std::int32_t t = (pidx >= 0) ? st.prev_tokens[static_cast<std::size_t>(pidx)] : -1;
        if (t < 0 || t == eos) cut = true;
        ctx[static_cast<std::size_t>(s)] = cut ? eos : t;
    }

    std::vector<std::int64_t> rows(static_cast<std::size_t>(n_heads), 0);
    for (int n = 2; n <= ngram; ++n) {
        std::uint64_t mixed = static_cast<std::uint64_t>(ctx[0]) * cfg_.ple_layer_multipliers[0];
        for (int j = 1; j < n; ++j) {
            mixed ^= static_cast<std::uint64_t>(ctx[static_cast<std::size_t>(j)]) *
                     cfg_.ple_layer_multipliers[static_cast<std::size_t>(j)];
        }
        const int base = (n - 2) * per_gram;
        for (int g = 0; g < per_gram; ++g) {
            const int h_i = base + g;
            rows[static_cast<std::size_t>(h_i)] = static_cast<std::int64_t>(
                mixed % cfg_.ple_head_vocab_sizes[static_cast<std::size_t>(h_i)] +
                cfg_.ple_head_offsets[static_cast<std::size_t>(h_i)]);
        }
    }

    const int ple_in = n_heads * head_dim;
    const std::string lpfx = "blk." + std::to_string(il) + ".";
    std::vector<float> emb(static_cast<std::size_t>(ple_in), 0.0f);
    std::vector<float> key(static_cast<std::size_t>(hc_dim), 0.0f);
    std::vector<float> value(static_cast<std::size_t>(embd), 0.0f);
    bool ple_done = false;
    const double pt0 = now_ms_dbg();
    if (backend_) {
        auto* mbe = const_cast<Qwen4LinearBackend*>(backend_);
        ple_done = mbe->ple_forward_step(il, rows.data(), n_heads, head_dim, hc_dim, embd,
                                         emb.data(), key.data(), value.data());
    }
    const double pt1 = now_ms_dbg();
    g_ple_emb_ms += pt1 - pt0;
    if (!ple_done) {
        for (int h = 0; h < n_heads; ++h) {
            const std::int64_t r = rows[static_cast<std::size_t>(h)];
            if (r < 0 || r >= cfg_.ple_rows) continue;
            std::vector<float> row_f;
            if (model_->load_tensor_f32_rows("per_layer_token_embd.weight",
                                             static_cast<std::uint64_t>(r), 1, row_f)) {
                std::memcpy(emb.data() + static_cast<std::size_t>(h) * head_dim,
                            row_f.data(), static_cast<std::size_t>(head_dim) * sizeof(float));
            }
        }
        if (backend_ && backend_->has_weight(lpfx + "ple_key.weight") &&
            backend_->has_weight(lpfx + "ple_value.weight")) {
            std::vector<Qwen4LinearJob> jobs(2);
            jobs[0].name = lpfx + "ple_key.weight";
            jobs[0].x = emb.data();
            jobs[0].in_dim = static_cast<std::size_t>(ple_in);
            jobs[0].out_dim = static_cast<std::size_t>(hc_dim);
            jobs[0].y = key.data();
            jobs[1].name = lpfx + "ple_value.weight";
            jobs[1].x = emb.data();
            jobs[1].in_dim = static_cast<std::size_t>(ple_in);
            jobs[1].out_dim = static_cast<std::size_t>(embd);
            jobs[1].y = value.data();
            const_cast<Qwen4LinearBackend*>(backend_)->run_batch(jobs);
        } else {
            linear_named(backend_, lpfx + "ple_key.weight", emb.data(), lw.ple_key.data(), key.data(),
                         static_cast<std::size_t>(ple_in), static_cast<std::size_t>(hc_dim));
            linear_named(backend_, lpfx + "ple_value.weight", emb.data(), lw.ple_value.data(), value.data(),
                         static_cast<std::size_t>(ple_in), static_cast<std::size_t>(embd));
        }
    }

    std::vector<float> key_n(static_cast<std::size_t>(hc_dim));
    std::vector<float> query_n(static_cast<std::size_t>(hc_dim));
    const float eps = cfg_.rms_eps;
    for (int s = 0; s < hc; ++s) {
        rms_norm(key.data() + static_cast<std::size_t>(s) * embd,
                 lw.ple_norm_key.data() + static_cast<std::size_t>(s) * embd,
                 key_n.data() + static_cast<std::size_t>(s) * embd, static_cast<std::size_t>(embd), eps);
        rms_norm(res_hc.data() + static_cast<std::size_t>(s) * embd,
                 lw.ple_norm_query.data() + static_cast<std::size_t>(s) * embd,
                 query_n.data() + static_cast<std::size_t>(s) * embd, static_cast<std::size_t>(embd), eps);
    }

    // gated[s, i] = value[i] * sigmoid(sgn(s_dot)*sqrt(max(|s_dot|,1e-6))), s_dot = dot(key_n_s, query_n_s)/sqrt(embd)
    std::vector<float> gated(static_cast<std::size_t>(hc_dim), 0.0f);
    const float inv_sqrt_embd = 1.0f / std::sqrt(static_cast<float>(embd));
    for (int s = 0; s < hc; ++s) {
        const float* ks = key_n.data() + static_cast<std::size_t>(s) * embd;
        const float* qs = query_n.data() + static_cast<std::size_t>(s) * embd;
        double acc = 0.0;
        for (int i = 0; i < embd; ++i) acc += static_cast<double>(ks[i]) * qs[i];
        const float sv = static_cast<float>(acc) * inv_sqrt_embd;
        const float mag = std::sqrt(std::max(std::fabs(sv), 1e-6f));
        const float sgn = (sv > 0.0f) ? 1.0f : ((sv < 0.0f) ? -1.0f : 0.0f);
        const float g = sigmoidf_fast(sgn * mag);
        float* gs = gated.data() + static_cast<std::size_t>(s) * embd;
        for (int i = 0; i < embd; ++i) gs[i] = value[static_cast<std::size_t>(i)] * g;
    }

    // grouped norm per stream with ple_norm_conv
    std::vector<float> normed(static_cast<std::size_t>(hc_dim));
    for (int s = 0; s < hc; ++s) {
        rms_norm(gated.data() + static_cast<std::size_t>(s) * embd,
                 lw.ple_norm_conv.data() + static_cast<std::size_t>(s) * embd,
                 normed.data() + static_cast<std::size_t>(s) * embd, static_cast<std::size_t>(embd), eps);
    }

    // dilated depthwise causal conv: P[0..hist-1] = hist, P[hist] = normed
    // conv_out[c] = sum_{k=0..kern-1} w[c*kern + k] * P[k*dil]
    const int kern = static_cast<int>(cfg_.ple_conv_kernel);
    const int dil = ngram;
    const int hist_len = (kern - 1) * dil;
    auto& hist = st.ple_hist[static_cast<std::size_t>(il)];
    const std::size_t want_hist = static_cast<std::size_t>(hist_len);
    if (hist.size() > want_hist) {
        hist.erase(hist.begin(), hist.begin() + static_cast<std::ptrdiff_t>(hist.size() - want_hist));
    }
    while (hist.size() < want_hist) {
        hist.insert(hist.begin(), std::vector<float>(static_cast<std::size_t>(hc_dim), 0.0f));
    }

    std::vector<float> conv_out(static_cast<std::size_t>(hc_dim), 0.0f);
    for (int c = 0; c < hc_dim; ++c) {
        const float* wc = &lw.ple_conv1d[static_cast<std::size_t>(c) * kern];
        double acc = 0.0;
        for (int k = 0; k < kern; ++k) {
            const int idx = k * dil;
            const float v = (idx == hist_len) ? normed[static_cast<std::size_t>(c)]
                                              : hist[static_cast<std::size_t>(idx)][static_cast<std::size_t>(c)];
            acc += static_cast<double>(wc[k]) * v;
        }
        conv_out[static_cast<std::size_t>(c)] = static_cast<float>(acc);
    }
    silu_f32_vec(conv_out.data(), conv_out.data(), hc_dim);

    if (hist_len > 0) {
        hist.erase(hist.begin());
        hist.push_back(normed);
    }

    for (int i = 0; i < hc_dim; ++i) {
        res_hc[static_cast<std::size_t>(i)] += gated[static_cast<std::size_t>(i)] + conv_out[static_cast<std::size_t>(i)];
    }
    (void)pt1;
    g_ple_rest_ms += now_ms_dbg() - pt1;
}

void Qwen4CpuEngine::linear_attn_layer(const LayerWeights& lw, SeqState& st, int il,
                                       const float* cur, std::vector<float>& out) const {
    const int embd = static_cast<int>(cfg_.embd_dim);
    const int n_k = static_cast<int>(cfg_.ssm_group_count);
    const int n_v = static_cast<int>(cfg_.ssm_dt_rank);
    const int hk_dim = static_cast<int>(cfg_.ssm_state_size);
    const int hv_dim = static_cast<int>(cfg_.ssm_state_size);
    const int key_dim = n_k * hk_dim;
    const int val_dim = n_v * hv_dim;
    const int qkv_dim = 2 * key_dim + val_dim;
    const int z_dim = val_dim;
    const int conv_channels = qkv_dim;
    const int d_conv = static_cast<int>(cfg_.ssm_conv_kernel);

    const int qkvz_rows = qkv_dim + z_dim;
    const std::string lpfx = "blk." + std::to_string(il) + ".";
    const double d0 = now_ms_dbg();
    // Fully fused GPU GDN layer (all state/hist on device, one sync).
    if (backend_) {
        auto* mbe = const_cast<Qwen4LinearBackend*>(backend_);
        out.assign(static_cast<std::size_t>(embd), 0.0f);
        if (mbe->gdn_layer_step(il, st.num_tokens, cur, lw.ssm_conv1d.data(), lw.ssm_dt.data(),
                                lw.ssm_a.data(), lw.ssm_norm.data(), embd, n_k, n_v, hv_dim,
                                d_conv, cfg_.rms_eps, out.data())) {
            g_gdn_proj_ms += now_ms_dbg() - d0;
            return;
        }
    }
    std::vector<float> qkvz(static_cast<std::size_t>(qkvz_rows));
    std::vector<float> ba(static_cast<std::size_t>(2 * n_v));
    if (backend_ && backend_->has_weight(lpfx + "attn_qkv_gate.weight") &&
        backend_->has_weight(lpfx + "ssm_beta_alpha.weight")) {
        std::vector<Qwen4LinearJob> jobs(2);
        jobs[0].name = lpfx + "attn_qkv_gate.weight";
        jobs[0].x = cur;
        jobs[0].in_dim = static_cast<std::size_t>(embd);
        jobs[0].out_dim = static_cast<std::size_t>(qkvz_rows);
        jobs[0].y = qkvz.data();
        jobs[1].name = lpfx + "ssm_beta_alpha.weight";
        jobs[1].x = cur;
        jobs[1].in_dim = static_cast<std::size_t>(embd);
        jobs[1].out_dim = static_cast<std::size_t>(2 * n_v);
        jobs[1].y = ba.data();
        const_cast<Qwen4LinearBackend*>(backend_)->run_batch(jobs);
    } else {
        linear_named(backend_, lpfx + "attn_qkv_gate.weight", cur, lw.wqkv_gate.data(), qkvz.data(),
                     static_cast<std::size_t>(embd), static_cast<std::size_t>(qkvz_rows));
        linear_named(backend_, lpfx + "ssm_beta_alpha.weight", cur, lw.ssm_ba.data(), ba.data(),
                     static_cast<std::size_t>(embd), static_cast<std::size_t>(2 * n_v));
    }
    const double d1 = now_ms_dbg();
    g_gdn_proj_ms += d1 - d0;
    const float* qkv_raw = qkvz.data();
    const float* z_raw = qkvz.data() + qkv_dim;
    std::vector<float> beta(static_cast<std::size_t>(n_v));
    std::vector<float> gate(static_cast<std::size_t>(n_v));
    for (int h = 0; h < n_v; ++h) {
        beta[static_cast<std::size_t>(h)] = sigmoidf_fast(ba[static_cast<std::size_t>(h)]);
        const float alpha = ba[static_cast<std::size_t>(n_v + h)];
        const float sp = softplus_f(alpha + lw.ssm_dt[static_cast<std::size_t>(h)]);
        gate[static_cast<std::size_t>(h)] = sp * lw.ssm_a[static_cast<std::size_t>(h)];
    }

    // conv1d over [hist_old (d_conv-1 rows); qkv_raw]
    auto& hist = st.conv_hist[static_cast<std::size_t>(il)];
    const int hist_rows = std::max(d_conv - 1, 0);
    std::vector<float> conv_buf(static_cast<std::size_t>(hist_rows + 1) * conv_channels);
    for (int t = 0; t < hist_rows; ++t) {
        std::memcpy(conv_buf.data() + static_cast<std::size_t>(t) * conv_channels,
                    hist.data() + static_cast<std::size_t>(t) * conv_channels,
                    static_cast<std::size_t>(conv_channels) * sizeof(float));
    }
    std::memcpy(conv_buf.data() + static_cast<std::size_t>(hist_rows) * conv_channels,
                qkv_raw, static_cast<std::size_t>(conv_channels) * sizeof(float));

    std::vector<float> conv_out(static_cast<std::size_t>(conv_channels));
    for (int c = 0; c < conv_channels; ++c) {
        const float* wc = &lw.ssm_conv1d[static_cast<std::size_t>(c) * d_conv];
        double acc = 0.0;
        for (int k = 0; k < d_conv; ++k) {
            acc += static_cast<double>(wc[k]) * conv_buf[static_cast<std::size_t>(k) * conv_channels + c];
        }
        conv_out[static_cast<std::size_t>(c)] = static_cast<float>(acc);
    }
    silu_f32_vec(conv_out.data(), conv_out.data(), conv_channels);
    if (hist_rows > 0) {
        for (int t = 0; t < hist_rows - 1; ++t) {
            std::memcpy(hist.data() + static_cast<std::size_t>(t) * conv_channels,
                        hist.data() + static_cast<std::size_t>(t + 1) * conv_channels,
                        static_cast<std::size_t>(conv_channels) * sizeof(float));
        }
        std::memcpy(hist.data() + static_cast<std::size_t>(hist_rows - 1) * conv_channels,
                    qkv_raw, static_cast<std::size_t>(conv_channels) * sizeof(float));
    }

    const float* q_conv = conv_out.data();
    const float* k_conv = conv_out.data() + key_dim;
    const float* v_conv = conv_out.data() + 2 * key_dim;

    std::vector<float> qn(static_cast<std::size_t>(key_dim));
    std::vector<float> kn(static_cast<std::size_t>(key_dim));
    for (int h = 0; h < n_k; ++h) {
        l2_norm_gdn(q_conv + h * hk_dim, qn.data() + h * hk_dim, static_cast<std::size_t>(hk_dim), cfg_.rms_eps);
        l2_norm_gdn(k_conv + h * hk_dim, kn.data() + h * hk_dim, static_cast<std::size_t>(hk_dim), cfg_.rms_eps);
    }

    auto& state = st.ssm_state[static_cast<std::size_t>(il)];
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(hv_dim));
    std::vector<float> attn_out(static_cast<std::size_t>(val_dim), 0.0f);
    // Parallel over the n_v state heads; each head's SxS matrix is updated in a single
    // cache-resident pass per row (decay + dot + delta update + output dot) instead of four
    // separate full-matrix sweeps (4x63 MB -> ~63 MB of memory traffic per layer).
    const float* qn_data = qn.data();
    const float* kn_data = kn.data();
    const float* v_conv_data = v_conv;
    float* state_data = state.data();
    float* attn_out_data = attn_out.data();
    const float* gate_data = gate.data();
    const float* beta_data = beta.data();
    cpu_pool().run(static_cast<std::size_t>(n_v), [&](std::size_t h) {
        const int hi = static_cast<int>(h);
        const float g = std::exp(gate_data[hi]);
        const float b = beta_data[hi];
        const int kh = hi % n_k;
        const float* qh = qn_data + static_cast<std::size_t>(kh) * hk_dim;
        const float* khp = kn_data + static_cast<std::size_t>(kh) * hk_dim;
        const float* vh = v_conv_data + static_cast<std::size_t>(hi) * hv_dim;
        float* M = state_data + static_cast<std::size_t>(hi) * hv_dim * hv_dim;
        float* oh = attn_out_data + static_cast<std::size_t>(hi) * hv_dim;
        const int S = hv_dim;
        for (int j = 0; j < S; ++j) {
            float* row = M + static_cast<std::size_t>(j) * S;
            float dot = 0.0f;
#if defined(__AVX2__)
            const __m256 vg = _mm256_set1_ps(g);
            const __m256 kvec0 = _mm256_loadu_ps(khp);
            __m256 acc = _mm256_setzero_ps();
            int i = 0;
            for (; i + 8 <= S; i += 8) {
                __m256 rv = _mm256_mul_ps(_mm256_loadu_ps(row + i), vg);
                _mm256_storeu_ps(row + i, rv);
                acc = _mm256_fmadd_ps(rv, _mm256_loadu_ps(khp + i), acc);
            }
            dot = hsum256_ps(acc);
            for (; i < S; ++i) {
                const float rv = row[i] * g;
                row[i] = rv;
                dot += rv * khp[i];
            }
            (void)kvec0;
            const float dj = (vh[j] - dot) * b;
            const __m256 vd = _mm256_set1_ps(dj);
            const __m256 qv = _mm256_loadu_ps(qh);
            __m256 oacc = _mm256_setzero_ps();
            i = 0;
            for (; i + 8 <= S; i += 8) {
                __m256 rv = _mm256_fmadd_ps(_mm256_loadu_ps(khp + i), vd, _mm256_loadu_ps(row + i));
                _mm256_storeu_ps(row + i, rv);
                oacc = _mm256_fmadd_ps(rv, _mm256_loadu_ps(qh + i), oacc);
            }
            float od = hsum256_ps(oacc);
            for (; i < S; ++i) {
                const float rv = row[i] + khp[i] * dj;
                row[i] = rv;
                od += rv * qh[i];
            }
            (void)qv;
            oh[j] = od * q_scale;
#else
            for (int i = 0; i < S; ++i) {
                const float rv = row[i] * g;
                row[i] = rv;
                dot += rv * khp[i];
            }
            const float dj = (vh[j] - dot) * b;
            float od = 0.0f;
            for (int i = 0; i < S; ++i) {
                const float rv = row[i] + khp[i] * dj;
                row[i] = rv;
                od += rv * qh[i];
            }
            oh[j] = od * q_scale;
#endif
        }
    });

    std::vector<float> normed(static_cast<std::size_t>(val_dim));
    {
        for (int h = 0; h < n_v; ++h) {
            const float* oh = attn_out.data() + static_cast<std::size_t>(h) * hv_dim;
            float* nh = normed.data() + static_cast<std::size_t>(h) * hv_dim;
            float ss = dot_f32_avx2(oh, oh, hv_dim);
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(hv_dim) + cfg_.rms_eps);
            for (int i = 0; i < hv_dim; ++i) nh[i] = oh[i] * inv * lw.ssm_norm[static_cast<std::size_t>(i)];
        }
        std::vector<float> sig(static_cast<std::size_t>(val_dim));
        std::memcpy(sig.data(), z_raw, static_cast<std::size_t>(val_dim) * sizeof(float));
        sigmoid_inplace_f32(sig.data(), val_dim);
        for (std::size_t i = 0; i < normed.size(); ++i) normed[i] *= sig[i];
    }

    out.assign(static_cast<std::size_t>(embd), 0.0f);
    const double d2 = now_ms_dbg();
    g_gdn_state_ms += d2 - d1;
    linear_named(backend_, lpfx + "ssm_out.weight", normed.data(), lw.ssm_out.data(), out.data(),
                 static_cast<std::size_t>(val_dim), static_cast<std::size_t>(embd));
    g_gdn_out_ms += now_ms_dbg() - d2;
}

void Qwen4CpuEngine::full_attn_layer(const LayerWeights& lw, SeqState& st, int il,
                                     const float* cur, std::int64_t pos, std::vector<float>& out) const {
    const int embd = static_cast<int>(cfg_.embd_dim);
    const int n_heads = static_cast<int>(cfg_.n_heads);
    const int n_kv = static_cast<int>(cfg_.n_kv_heads);
    const int hd = static_cast<int>(cfg_.head_dim);
    const int kv_dim = n_kv * hd;
    const int qg_dim = 2 * n_heads * hd;
    const int gqa = n_heads / n_kv;
    const int idx_dim = static_cast<int>(cfg_.indexer_head_dim);
    const int idx_h = static_cast<int>(cfg_.indexer_n_head);
    const int kpool = static_cast<int>(cfg_.indexer_kpool);
    const int top_k = static_cast<int>(cfg_.indexer_top_k);
    const int rope_dim = static_cast<int>(cfg_.rope_dim);

    const int64_t total_tok = st.num_tokens + 1;
    const std::string lpfx = "blk." + std::to_string(il) + ".";
    std::vector<std::uint8_t> keep_mask;

    // Pre-build RoPE twiddle tables for this position once per layer.
    MropeTable rope_pos;
    rope_pos.build(rope_dim, cfg_.rope_theta, static_cast<double>(pos));

    // Batch all independent input projections (cur) into a single GPU sync when the backend
    // holds them: indexer.k_proj (if any), attn_q, attn_k, attn_v.
    const bool batched_proj = (backend_ && backend_->has_weight(lpfx + "attn_q.weight") &&
                               backend_->has_weight(lpfx + "attn_k.weight") &&
                               backend_->has_weight(lpfx + "attn_v.weight"));
    std::vector<float> qgate(static_cast<std::size_t>(qg_dim));
    std::vector<float> kcur(static_cast<std::size_t>(kv_dim));
    std::vector<float> vcur(static_cast<std::size_t>(kv_dim));
    std::vector<float> idx_kraw;
    std::vector<float> idx_q;
    if (idx_h > 0 && idx_dim > 0) {
        idx_kraw.assign(static_cast<std::size_t>(idx_dim), 0.0f);
        idx_q.assign(static_cast<std::size_t>(idx_h) * static_cast<std::size_t>(idx_dim), 0.0f);
    }
    const bool have_idx_k = (idx_h > 0 && idx_dim > 0 && backend_ &&
                             backend_->has_weight(lpfx + "indexer.k_proj.weight"));
    const bool have_idx_q = (idx_h > 0 && idx_dim > 0 && backend_ &&
                             backend_->has_weight(lpfx + "indexer.q_proj.weight"));
    if (batched_proj) {
        std::vector<Qwen4LinearJob> jobs;
        jobs.reserve(5);
        if (have_idx_k) {
            Qwen4LinearJob j;
            j.name = lpfx + "indexer.k_proj.weight";
            j.x = cur;
            j.in_dim = static_cast<std::size_t>(embd);
            j.out_dim = static_cast<std::size_t>(idx_dim);
            j.y = idx_kraw.data();
            jobs.push_back(std::move(j));
        }
        if (have_idx_q) {
            Qwen4LinearJob j;
            j.name = lpfx + "indexer.q_proj.weight";
            j.x = cur;
            j.in_dim = static_cast<std::size_t>(embd);
            j.out_dim = static_cast<std::size_t>(idx_h) * static_cast<std::size_t>(idx_dim);
            j.y = idx_q.data();
            jobs.push_back(std::move(j));
        }
        {
            Qwen4LinearJob j;
            j.name = lpfx + "attn_q.weight";
            j.x = cur;
            j.in_dim = static_cast<std::size_t>(embd);
            j.out_dim = static_cast<std::size_t>(qg_dim);
            j.y = qgate.data();
            jobs.push_back(std::move(j));
        }
        {
            Qwen4LinearJob j;
            j.name = lpfx + "attn_k.weight";
            j.x = cur;
            j.in_dim = static_cast<std::size_t>(embd);
            j.out_dim = static_cast<std::size_t>(kv_dim);
            j.y = kcur.data();
            jobs.push_back(std::move(j));
        }
        {
            Qwen4LinearJob j;
            j.name = lpfx + "attn_v.weight";
            j.x = cur;
            j.in_dim = static_cast<std::size_t>(embd);
            j.out_dim = static_cast<std::size_t>(kv_dim);
            j.y = vcur.data();
            jobs.push_back(std::move(j));
        }
        if (!const_cast<Qwen4LinearBackend*>(backend_)->run_batch(jobs)) {
            std::cerr << "Qwen4CpuEngine: batched QSA projection failed\n";
        }
    }

    if (idx_h > 0 && idx_dim > 0) {
        if (!batched_proj) {
            linear_named(backend_, lpfx + "indexer.k_proj.weight", cur, lw.idx_k_proj.data(),
                         idx_kraw.data(), static_cast<std::size_t>(embd), static_cast<std::size_t>(idx_dim));
        }
        auto& idx_raw_cache = st.idx_raw[static_cast<std::size_t>(il)];
        idx_raw_cache.insert(idx_raw_cache.end(), idx_kraw.begin(), idx_kraw.end());

        auto& idx_pool = st.idx_pooled[static_cast<std::size_t>(il)];
        if (kpool > 0) {
            const std::size_t n_blocks_new = static_cast<std::size_t>(total_tok / kpool);
            const std::size_t n_blocks_old = idx_pool.size() / static_cast<std::size_t>(idx_dim);
            for (std::size_t b = n_blocks_old; b < n_blocks_new; ++b) {
                std::vector<float> pooled(static_cast<std::size_t>(idx_dim), 0.0f);
                for (int m = 0; m < kpool; ++m) {
                    const std::size_t tok_i = b * static_cast<std::size_t>(kpool) + static_cast<std::size_t>(m);
                    const float* rk = &idx_raw_cache[tok_i * static_cast<std::size_t>(idx_dim)];
                    for (int d = 0; d < idx_dim; ++d) pooled[static_cast<std::size_t>(d)] += rk[d];
                }
                const float inv_k = 1.0f / static_cast<float>(kpool);
                for (int d = 0; d < idx_dim; ++d) pooled[static_cast<std::size_t>(d)] *= inv_k;
                rms_norm(pooled.data(), lw.idx_k_norm.data(), pooled.data(),
                         static_cast<std::size_t>(idx_dim), cfg_.rms_eps);
                MropeTable rope_b;
                rope_b.build(rope_dim, cfg_.rope_theta, static_cast<double>(b * static_cast<std::size_t>(kpool)));
                rope_b.apply(pooled.data());
                idx_pool.insert(idx_pool.end(), pooled.begin(), pooled.end());
            }
        }

        if (!batched_proj) {
            linear_named(backend_, lpfx + "indexer.q_proj.weight", cur, lw.idx_q_proj.data(), idx_q.data(),
                         static_cast<std::size_t>(embd),
                         static_cast<std::size_t>(idx_h) * static_cast<std::size_t>(idx_dim));
        }
        for (int h = 0; h < idx_h; ++h) {
            float* qh = idx_q.data() + static_cast<std::size_t>(h) * idx_dim;
            rms_norm(qh, lw.idx_q_norm.data(), qh, static_cast<std::size_t>(idx_dim), cfg_.rms_eps);
            rope_pos.apply(qh);
        }

        const std::size_t n_pool = idx_pool.size() / static_cast<std::size_t>(idx_dim);
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(idx_dim));
        std::vector<std::pair<float, std::size_t>> scores(n_pool);
        for (std::size_t b = 0; b < n_pool; ++b) {
            const float* kb = &idx_pool[b * static_cast<std::size_t>(idx_dim)];
            float score = 0.0f;
            for (int h = 0; h < idx_h; ++h) {
                const float* qh = idx_q.data() + static_cast<std::size_t>(h) * static_cast<std::size_t>(idx_dim);
                const float dot = dot_f32_avx2(qh, kb, idx_dim);
                if (dot > 0.0f) score += dot;
            }
            scores[b] = {score * inv_sqrt_d, b};
        }
        const std::size_t n_top_blocks = std::min<std::size_t>(
            n_pool, std::max<std::size_t>(0, static_cast<std::size_t>(top_k) / static_cast<std::size_t>(std::max(kpool, 1))));
        if (n_top_blocks > 0) {
            std::partial_sort(scores.begin(), scores.begin() + static_cast<std::ptrdiff_t>(n_top_blocks),
                              scores.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        }

        keep_mask.assign(static_cast<std::size_t>(total_tok), 0);
        const std::size_t complete_cells = n_pool * static_cast<std::size_t>(std::max(kpool, 1));
        for (std::size_t c = complete_cells; c < static_cast<std::size_t>(total_tok); ++c) {
            keep_mask[c] = 1;
        }
        if (top_k >= static_cast<int>(complete_cells)) {
            std::fill(keep_mask.begin(), keep_mask.end(), 1);
        } else {
            for (std::size_t i = 0; i < n_top_blocks; ++i) {
                const std::size_t b = scores[i].second;
                for (int m = 0; m < kpool; ++m) {
                    keep_mask[b * static_cast<std::size_t>(kpool) + static_cast<std::size_t>(m)] = 1;
                }
            }
            keep_mask[static_cast<std::size_t>(pos)] = 1;
        }
    }

    if (!batched_proj) {
        linear_named(backend_, lpfx + "attn_q.weight", cur, lw.wq.data(), qgate.data(),
                     static_cast<std::size_t>(embd), static_cast<std::size_t>(qg_dim));
        linear_named(backend_, lpfx + "attn_k.weight", cur, lw.wk.data(), kcur.data(),
                     static_cast<std::size_t>(embd), static_cast<std::size_t>(kv_dim));
        linear_named(backend_, lpfx + "attn_v.weight", cur, lw.wv.data(), vcur.data(),
                     static_cast<std::size_t>(embd), static_cast<std::size_t>(kv_dim));
    }

    std::vector<float> qnorm_q(static_cast<std::size_t>(n_heads * hd));
    std::vector<float> gate_q(static_cast<std::size_t>(n_heads * hd));
    for (int h = 0; h < n_heads; ++h) {
        const float* qraw = qgate.data() + static_cast<std::size_t>(h) * 2 * hd;
        const float* graw = qraw + hd;
        float* qd = qnorm_q.data() + static_cast<std::size_t>(h) * hd;
        std::memcpy(gate_q.data() + static_cast<std::size_t>(h) * hd, graw,
                    static_cast<std::size_t>(hd) * sizeof(float));
        rms_norm(qraw, lw.attn_q_norm.data(), qd, static_cast<std::size_t>(hd), cfg_.rms_eps);
        rope_pos.apply(qd);
    }
    std::vector<float> knorm(static_cast<std::size_t>(kv_dim));
    for (int h = 0; h < n_kv; ++h) {
        float* kd = knorm.data() + static_cast<std::size_t>(h) * hd;
        rms_norm(kcur.data() + static_cast<std::size_t>(h) * hd, lw.attn_k_norm.data(), kd,
                 static_cast<std::size_t>(hd), cfg_.rms_eps);
        rope_pos.apply(kd);
    }

    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> attn_out(static_cast<std::size_t>(n_heads * hd), 0.0f);
    std::vector<float> gated(static_cast<std::size_t>(n_heads * hd));
    bool gpu_qsa = false;
    if (backend_) {
        auto* mbe = const_cast<Qwen4LinearBackend*>(backend_);
        gpu_qsa = mbe->qsa_attention_step(
            il, pos, qnorm_q.data(), knorm.data(), vcur.data(), gate_q.data(),
            keep_mask.empty() ? nullptr : keep_mask.data(), static_cast<std::size_t>(total_tok),
            n_heads, n_kv, hd, gated.data());
    }
    if (!gpu_qsa) {
    auto& kc = st.k_cache[static_cast<std::size_t>(il)];
    auto& vc = st.v_cache[static_cast<std::size_t>(il)];
    kc.insert(kc.end(), knorm.begin(), knorm.end());
    vc.insert(vc.end(), vcur.begin(), vcur.end());

    std::vector<float> scores_all;
    for (int h = 0; h < n_heads; ++h) {
        const int kv_h = h / gqa;
        const float* qh = qnorm_q.data() + static_cast<std::size_t>(h) * hd;
        scores_all.assign(static_cast<std::size_t>(total_tok), -std::numeric_limits<float>::infinity());
        float max_s = -std::numeric_limits<float>::infinity();
        for (int64_t t = 0; t < total_tok; ++t) {
            if (!keep_mask.empty() && !keep_mask[static_cast<std::size_t>(t)]) continue;
            const float* kt = &kc[static_cast<std::size_t>(t) * kv_dim + kv_h * hd];
            const float s = dot_f32_avx2(qh, kt, hd) * kq_scale;
            scores_all[static_cast<std::size_t>(t)] = s;
            if (s > max_s) max_s = s;
        }
        double sum = 0.0;
        for (int64_t t = 0; t < total_tok; ++t) {
            float& s = scores_all[static_cast<std::size_t>(t)];
            if (s == -std::numeric_limits<float>::infinity()) continue;
            s = std::exp(s - max_s);
            sum += s;
        }
        const float inv_sum = sum > 0.0 ? static_cast<float>(1.0 / sum) : 0.0f;
        float* oh = attn_out.data() + static_cast<std::size_t>(h) * hd;
        for (int64_t t = 0; t < total_tok; ++t) {
            const float e = scores_all[static_cast<std::size_t>(t)];
            if (e == -std::numeric_limits<float>::infinity() || e == 0.0f) continue;
            const float p = e * inv_sum;
            const float* vt = &vc[static_cast<std::size_t>(t) * kv_dim + kv_h * hd];
#if defined(__AVX2__)
            const __m256 vp = _mm256_set1_ps(p);
            int d = 0;
            for (; d + 8 <= hd; d += 8) {
                _mm256_storeu_ps(oh + d,
                    _mm256_fmadd_ps(vp, _mm256_loadu_ps(vt + d), _mm256_loadu_ps(oh + d)));
            }
            for (; d < hd; ++d) oh[d] += p * vt[d];
#else
            for (int d = 0; d < hd; ++d) oh[d] += p * vt[d];
#endif
        }
    }

    for (std::size_t i = 0; i < gated.size(); ++i) {
        gated[i] = attn_out[i] * sigmoidf_fast(gate_q[i]);
    }
    }

    out.assign(static_cast<std::size_t>(embd), 0.0f);
    linear_named(backend_, lpfx + "attn_output.weight", gated.data(), lw.wo.data(), out.data(),
                 static_cast<std::size_t>(n_heads * hd), static_cast<std::size_t>(embd));
}

void Qwen4CpuEngine::moe_ffn_layer(const LayerWeights& lw, int il, const float* cur,
                                   std::vector<float>& out) const {
    const int embd = static_cast<int>(cfg_.embd_dim);
    const int n_exp = static_cast<int>(cfg_.n_expert);
    const int n_used = static_cast<int>(cfg_.n_expert_used);
    const int n_ff = static_cast<int>(cfg_.ffn_exp_dim);
    const int n_ff_sh = static_cast<int>(cfg_.ffn_shexp_dim);

    const std::string lpfx = "blk." + std::to_string(il) + ".";
    // Fast path: fully fused MoE layer on the GPU (router + experts + shared expert, ~2 syncs).
    {
        float lam = 0.0f;
        int prot = 5;
        if (const char* e = bm_getenv_cstr("BATTLEMAGE_MOE_CBIAS")) lam = std::max(0.0f, std::strtof(e, nullptr));
        if (const char* e = bm_getenv_cstr("BATTLEMAGE_MOE_CPROT")) prot = std::max(0, std::atoi(e));
        if (backend_ && backend_->has_experts()) {
            out.assign(static_cast<std::size_t>(embd), 0.0f);
            auto* mbe = const_cast<Qwen4LinearBackend*>(backend_);
            if (mbe->moe_layer_step(il, cur, embd, n_ff, n_ff_sh, lam, prot, out.data())) {
                return;
            }
        }
    }
    std::vector<float> raw_router(static_cast<std::size_t>(n_exp));
    linear_named(backend_, lpfx + "ffn_gate_inp.weight", cur, lw.ffn_gate_inp.data(), raw_router.data(),
                 static_cast<std::size_t>(embd), static_cast<std::size_t>(n_exp));
    float max_r = -std::numeric_limits<float>::infinity();
    for (float r : raw_router) max_r = std::max(max_r, r);
    std::vector<float> router(static_cast<std::size_t>(n_exp));
    std::vector<float> raw_p(static_cast<std::size_t>(n_exp)); // unnormalized softmax exp(x-max)
    double sum_e = 0.0;
    for (int e = 0; e < n_exp; ++e) {
        const float pv = std::exp(raw_router[static_cast<std::size_t>(e)] - max_r);
        raw_p[static_cast<std::size_t>(e)] = pv;
        router[static_cast<std::size_t>(e)] = pv;
        sum_e += pv;
    }
    const float inv_sum = sum_e > 0.0 ? static_cast<float>(1.0 / sum_e) : 0.0f;
    for (float& r : router) r *= inv_sum;

    // LocalMaxxer-style resident-expert routing bias (model.rs route_biased):
    //   keep top `prot` experts unbiased; re-rank the remaining experts with a bonus
    //   +lam*(max_p - min_p) on unnormalized softmax p for experts resident in VRAM.
    // Disabled by default (lam=0) to preserve exact quality; opt-in via BATTLEMAGE_MOE_CBIAS.
    float lam = 0.0f;
    int prot = 5;
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_MOE_CBIAS")) lam = std::max(0.0f, std::strtof(e, nullptr));
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_MOE_CPROT")) prot = std::max(0, std::atoi(e));
    const bool use_bias = (lam > 0.0f && backend_ && backend_->has_experts() && n_used > 1);

    std::vector<int> order(static_cast<std::size_t>(n_exp));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const float ra = raw_p[static_cast<std::size_t>(a)];
        const float rb = raw_p[static_cast<std::size_t>(b)];
        if (ra != rb) return ra > rb;
        return a < b;
    });
    if (use_bias) {
        float lo = raw_p[0], hi = raw_p[0];
        for (float v : raw_p) { lo = std::min(lo, v); hi = std::max(hi, v); }
        const float bias = lam * (hi - lo);
        const int keep = std::min(prot, n_used);
        if (bias > 0.0f && keep < n_used) {
            std::vector<std::uint8_t> resident(static_cast<std::size_t>(n_exp), 0);
            for (int e = 0; e < n_exp; ++e) {
                resident[static_cast<std::size_t>(e)] = backend_->is_expert_resident(il, e) ? 1 : 0;
            }
            auto score = [&](int e) {
                const float s = raw_p[static_cast<std::size_t>(e)];
                return resident[static_cast<std::size_t>(e)] ? (s + bias) : s;
            };
            std::sort(order.begin() + keep, order.end(), [&](int a, int b) {
                const float sa = score(a);
                const float sb = score(b);
                if (sa != sb) return sa > sb;
                return a < b;
            });
        }
    }

    std::vector<int> sel(static_cast<std::size_t>(n_used));
    std::vector<float> wts(static_cast<std::size_t>(n_used));
    double wsum = 0.0;
    for (int i = 0; i < n_used; ++i) {
        sel[static_cast<std::size_t>(i)] = order[static_cast<std::size_t>(i)];
        wts[static_cast<std::size_t>(i)] = router[static_cast<std::size_t>(order[static_cast<std::size_t>(i)])];
        wsum += wts[static_cast<std::size_t>(i)];
    }
    if (wsum > 0.0) {
        for (float& w : wts) w = static_cast<float>(w / wsum);
    }

    out.assign(static_cast<std::size_t>(embd), 0.0f);
    if (backend_ && backend_->has_experts() &&
        backend_->expert_ffn_layer(il, sel, wts, cur, out.data(), embd, n_ff)) {
        // handled by hybrid GPU/CPU backend
    } else if (backend_ && backend_->has_experts()) {
        // Prefetch all selected experts (gate/up) once, then batch all gate+up in one sync.
        std::vector<std::tuple<int,int,int>> prefetch;
        prefetch.reserve(static_cast<std::size_t>(n_used) * 3);
        for (int i = 0; i < n_used; ++i) {
            const int e = sel[static_cast<std::size_t>(i)];
            prefetch.emplace_back(il, e, 0);
            prefetch.emplace_back(il, e, 1);
            prefetch.emplace_back(il, e, 2);
        }
        backend_->prefetch_experts(prefetch);

        const std::size_t nu = static_cast<std::size_t>(n_used);
        const std::size_t nff = static_cast<std::size_t>(n_ff);
        std::vector<std::vector<float>> gates(nu, std::vector<float>(nff));
        std::vector<std::vector<float>> ups(nu, std::vector<float>(nff));
        std::vector<std::vector<float>> acts(nu, std::vector<float>(nff));
        std::vector<std::vector<float>> downs(nu, std::vector<float>(embd));

        std::vector<Qwen4LinearJob> gu_jobs;
        gu_jobs.reserve(nu * 2);
        for (std::size_t i = 0; i < nu; ++i) {
            const int e = sel[i];
            Qwen4LinearJob jg;
            jg.layer = il; jg.expert = e; jg.kind = 0; jg.x = cur;
            jg.in_dim = static_cast<std::size_t>(embd); jg.out_dim = nff; jg.y = gates[i].data();
            Qwen4LinearJob ju = jg; ju.kind = 1; ju.y = ups[i].data();
            gu_jobs.push_back(std::move(jg));
            gu_jobs.push_back(std::move(ju));
        }
        const bool gu_ok = backend_->run_batch(gu_jobs);
        bool down_ok = false;
        if (gu_ok) {
            for (std::size_t i = 0; i < nu; ++i) {
                for (std::size_t d = 0; d < nff; ++d) {
                    acts[i][d] = silu_f(gates[i][d]) * ups[i][d];
                }
            }
            std::vector<Qwen4LinearJob> d_jobs;
            d_jobs.reserve(nu);
            for (std::size_t i = 0; i < nu; ++i) {
                Qwen4LinearJob jd;
                jd.layer = il; jd.expert = sel[i]; jd.kind = 2; jd.x = acts[i].data();
                jd.in_dim = nff; jd.out_dim = static_cast<std::size_t>(embd); jd.y = downs[i].data();
                d_jobs.push_back(std::move(jd));
            }
            down_ok = backend_->run_batch(d_jobs);
        }
        if (gu_ok && down_ok) {
            for (std::size_t i = 0; i < nu; ++i) {
                const float w = wts[i];
                for (int d = 0; d < embd; ++d) {
                    out[static_cast<std::size_t>(d)] += w * downs[i][static_cast<std::size_t>(d)];
                }
            }
        } else {
            out.assign(static_cast<std::size_t>(embd), 0.0f);
            for (int i = 0; i < n_used; ++i) {
                compute_expert_ffn(model_, il, sel[static_cast<std::size_t>(i)], cur,
                                   wts[static_cast<std::size_t>(i)], out, embd, n_ff);
            }
        }
    } else {
        for (int i = 0; i < n_used; ++i) {
            compute_expert_ffn(model_, il, sel[static_cast<std::size_t>(i)], cur,
                               wts[static_cast<std::size_t>(i)], out, embd, n_ff);
        }
    }

    if (!lw.ffn_gate_shexp.empty() ||
        (backend_ && backend_->has_weight(lpfx + "ffn_gate_shexp.weight"))) {
        std::vector<float> gate(static_cast<std::size_t>(n_ff_sh));
        std::vector<float> up(static_cast<std::size_t>(n_ff_sh));
        std::vector<float> act(static_cast<std::size_t>(n_ff_sh));
        std::vector<float> down(static_cast<std::size_t>(embd), 0.0f);
        if (backend_ && backend_->has_weight(lpfx + "ffn_gate_shexp.weight") &&
            backend_->has_weight(lpfx + "ffn_up_shexp.weight")) {
            std::vector<Qwen4LinearJob> jobs(2);
            jobs[0].name = lpfx + "ffn_gate_shexp.weight";
            jobs[0].x = cur;
            jobs[0].in_dim = static_cast<std::size_t>(embd);
            jobs[0].out_dim = static_cast<std::size_t>(n_ff_sh);
            jobs[0].y = gate.data();
            jobs[1].name = lpfx + "ffn_up_shexp.weight";
            jobs[1].x = cur;
            jobs[1].in_dim = static_cast<std::size_t>(embd);
            jobs[1].out_dim = static_cast<std::size_t>(n_ff_sh);
            jobs[1].y = up.data();
            const_cast<Qwen4LinearBackend*>(backend_)->run_batch(jobs);
        } else {
            linear_named(backend_, lpfx + "ffn_gate_shexp.weight", cur, lw.ffn_gate_shexp.data(), gate.data(),
                         static_cast<std::size_t>(embd), static_cast<std::size_t>(n_ff_sh));
            linear_named(backend_, lpfx + "ffn_up_shexp.weight", cur, lw.ffn_up_shexp.data(), up.data(),
                         static_cast<std::size_t>(embd), static_cast<std::size_t>(n_ff_sh));
        }
        for (int i = 0; i < n_ff_sh; ++i) {
            act[static_cast<std::size_t>(i)] = silu_f(gate[static_cast<std::size_t>(i)]) * up[static_cast<std::size_t>(i)];
        }
        linear_named(backend_, lpfx + "ffn_down_shexp.weight", act.data(), lw.ffn_down_shexp.data(), down.data(),
                     static_cast<std::size_t>(n_ff_sh), static_cast<std::size_t>(embd));
        double sg = 0.0;
        for (int i = 0; i < embd; ++i) {
            sg += static_cast<double>(cur[i]) * lw.ffn_gate_inp_shexp[static_cast<std::size_t>(i)];
        }
        const float share = sigmoidf_fast(static_cast<float>(sg));
        for (int i = 0; i < embd; ++i) out[static_cast<std::size_t>(i)] += down[static_cast<std::size_t>(i)] * share;
    }
}

bool Qwen4CpuEngine::forward_token_impl(int seq_id, std::int32_t token,
                                        std::vector<float>& logits, bool verbose,
                                        std::int32_t* argmax_out) {
    const bool timing = timing_enabled_;
    const auto t_start = timing ? std::chrono::high_resolution_clock::now()
                                : std::chrono::high_resolution_clock::time_point{};
    SeqState& st = ensure_seq(seq_id);
    const int embd = static_cast<int>(cfg_.embd_dim);
    const int hc = static_cast<int>(cfg_.hc_count);
    const int hc_dim = hc * embd;
    const int hc_lr = static_cast<int>(cfg_.hc_low_rank);
    const int n_ff = static_cast<int>(cfg_.ffn_exp_dim);
    const int n_ff_sh = static_cast<int>(cfg_.ffn_shexp_dim);
    const int vocab = static_cast<int>(cfg_.vocab_size);
    const std::int64_t pos = st.num_tokens;
    const float moe_lam = moe_lam_;
    const int moe_prot = moe_prot_;
    const bool want_argmax = (argmax_out != nullptr && use_gpu_argmax_);

    std::vector<float> emb;
    if (!model_->load_tensor_f32_rows("token_embd.weight", static_cast<std::uint64_t>(token), 1, emb)) {
        std::cerr << "Qwen4CpuEngine: failed embedding gather for token " << token << "\n";
        return false;
    }
    if (static_cast<int>(emb.size()) != embd) {
        std::cerr << "Qwen4CpuEngine: unexpected embedding size " << emb.size() << "\n";
        return false;
    }

    auto advance_seq_state = [&]() {
        st.num_tokens++;
        const int n_prev_keep = std::max<int>(static_cast<int>(cfg_.ple_ngram_size) - 1, 0);
        st.prev_tokens.push_back(token);
        if (static_cast<int>(st.prev_tokens.size()) > n_prev_keep) {
            st.prev_tokens.erase(st.prev_tokens.begin(),
                                 st.prev_tokens.begin() + static_cast<std::ptrdiff_t>(st.prev_tokens.size() - n_prev_keep));
        }
    };

    auto finish_graph_output = [&]() {
        backend_->graph_commit_usage();
        if (want_argmax) {
            *argmax_out = backend_->graph_last_argmax();
            logits.clear();
        } else {
            std::size_t n_log = 0;
            const float* lp = backend_->graph_last_logits(&n_log);
            if (lp && n_log >= static_cast<std::size_t>(vocab)) {
                logits.assign(lp, lp + static_cast<std::size_t>(vocab));
            }
            if (argmax_out && !logits.empty()) {
                auto it = std::max_element(logits.begin(), logits.end());
                *argmax_out = static_cast<std::int32_t>(std::distance(logits.begin(), it));
            }
        }
        advance_seq_state();
        if (backend_ && backend_->has_mtp()) {
            backend_->mtp_sync_last_trunk_h(pos);
        }
        if (timing) {
            const auto t_end = std::chrono::high_resolution_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
            std::cout << "  [qwen4 graph] pos=" << pos << " tok=" << token
                      << " time=" << ms << " ms argmax=" << (want_argmax ? 1 : 0) << "\n";
        }
    };

    bool force_safe = false;
    bool recording_this_token = false;
    std::vector<float> res_hc(static_cast<std::size_t>(hc_dim));
    bool res_on_dev = false;
    if (backend_ && backend_->graph_enabled() && !verbose && graph_cooldown_ == 0) {
        const bool can_replay = backend_->graph_can_replay(
            want_argmax, pos, moe_lam, moe_prot, hc, embd, hc_lr, vocab);
        const bool can_capture = !can_replay && backend_->graph_can_capture(pos, vocab) && head_hc_loaded_;
        bool layers_ready = true;
        if (can_capture) {
            for (int il = 0; il < static_cast<int>(cfg_.n_layers); ++il) {
                if (!layers_[static_cast<std::size_t>(il)]) { layers_ready = false; break; }
            }
        }
        if (can_replay || (can_capture && layers_ready)) {
            if (can_replay && backend_->ple_overlap_enabled() && backend_->ple_gpu_enabled() &&
                !cfg_.ple_layers.empty() && backend_->graph_has_ple_split(want_argmax)) {
                if (backend_->graph_prepare_token(emb.data(), hc, embd, pos) &&
                    backend_->graph_launch_pre_ple(want_argmax)) {
                    // CPU gathers PLE n-gram rows straight into pinned staging WHILE GPU executes Layer 0.
                    bool ple_ok = true;
                    const int n_heads_ple = static_cast<int>(cfg_.ple_n_heads);
                    const int hd_ple = static_cast<int>(cfg_.ple_head_dim);
                    compute_ple_rows(st, token, ple_rows_scratch_);
                    for (std::int64_t pl : cfg_.ple_layers) {
                        if (!backend_->ple_gather_emb_to_pinned(
                                static_cast<int>(pl), ple_rows_scratch_.data(), n_heads_ple, hd_ple)) {
                            ple_ok = false;
                            break;
                        }
                    }
                    if (!ple_ok) {
                        backend_->restore_recurrent_state();
                        graph_cooldown_ = 3;
                        goto run_eager;
                    }
                    bool had_miss = false;
                    if (backend_->graph_launch_post_ple_and_wait(want_argmax, had_miss)) {
                        if (!had_miss) {
                            finish_graph_output();
                            return true;
                        }
                        backend_->restore_recurrent_state();
                        graph_cooldown_ = 3;
                        goto run_eager;
                    }
                }
            } else {
                bool ple_ok = true;
                if (backend_->ple_gpu_enabled() && !cfg_.ple_layers.empty()) {
                    const int n_heads_ple = static_cast<int>(cfg_.ple_n_heads);
                    const int hd_ple = static_cast<int>(cfg_.ple_head_dim);
                    compute_ple_rows(st, token, ple_rows_scratch_);
                    for (std::int64_t pl : cfg_.ple_layers) {
                        if (!backend_->ple_gather_emb_to_pinned(
                                static_cast<int>(pl), ple_rows_scratch_.data(), n_heads_ple, hd_ple)) {
                            ple_ok = false;
                            break;
                        }
                    }
                }
                if (ple_ok && backend_->graph_prepare_token(emb.data(), hc, embd, pos)) {
                    if (can_replay) {
                        bool had_miss = false;
                        if (backend_->graph_launch_and_wait(want_argmax, had_miss)) {
                            if (!had_miss) {
                                finish_graph_output();
                                return true;
                            }
                            backend_->restore_recurrent_state();
                            graph_cooldown_ = 3;
                            goto run_eager;
                        }
                    } else if (backend_->graph_begin_capture(want_argmax, moe_lam, moe_prot,
                                                             hc, embd, hc_lr, vocab, pos)) {
                        recording_this_token = true;
                    }
                }
            }
        }
    }

run_eager:
    res_on_dev = false;
    auto abort_recording_if_active = [&]() {
        if (recording_this_token) {
            backend_->graph_abort_capture();
            backend_->graph_invalidate();
            recording_this_token = false;
        }
    };
    auto ensure_res_on_dev = [&]() -> bool {
        if (!backend_) return false;
        if (res_on_dev) return true;
        res_on_dev = backend_->upload_res_hc(res_hc.data(), hc, embd);
        return res_on_dev;
    };
    auto ensure_res_on_host = [&]() {
        if (!res_on_dev) return;
        if (backend_ && backend_->download_res_hc(res_hc.data(), hc, embd)) {
            res_on_dev = false;
        }
    };
    if (backend_ && backend_->begin_token_res_hc(emb.data(), hc, embd)) {
        if (!recording_this_token) backend_->set_token_pos(pos);
        res_on_dev = true;
    } else {
        abort_recording_if_active();
        for (int s = 0; s < hc; ++s) {
            std::memcpy(res_hc.data() + static_cast<std::size_t>(s) * embd, emb.data(),
                        static_cast<std::size_t>(embd) * sizeof(float));
        }
    }

    std::vector<float> mixed, inject, block_out;
    double t_hc = 0.0, t_attn = 0.0, t_ffn = 0.0, t_ple = 0.0;
    double t_gdn = 0.0, t_qsa = 0.0;
    const auto now_ms = []() {
        return std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now().time_since_epoch()).count();
    };
    bool all_gpu_ok = (backend_ != nullptr) && res_on_dev;
    std::vector<std::int64_t> ple_rows_buf;
    std::vector<float> ple_emb_buf;

    for (int il = 0; il < static_cast<int>(cfg_.n_layers); ++il) {
        if (!layers_[static_cast<std::size_t>(il)]) {
            auto lw = std::make_unique<LayerWeights>();
            if (!load_layer(il, *lw, verbose)) {
                abort_recording_if_active();
                if (force_safe) backend_->set_force_safe_moe(false);
                return false;
            }
            layers_[static_cast<std::size_t>(il)] = std::move(lw);
        }
        const LayerWeights& lw = *layers_[static_cast<std::size_t>(il)];

        const std::string lpfx = "blk." + std::to_string(il) + ".";
        if (lw.is_ple) {
            if (recording_this_token && il > 0 && backend_ && backend_->ple_overlap_enabled()) {
                if (!backend_->graph_split_before_ple(il) && !backend_->graph_is_recording()) {
                    recording_this_token = false;
                    backend_->graph_invalidate();
                    return false;
                }
            }
            const double t0 = timing ? now_ms() : 0.0;
            bool ple_done = false;
            if (backend_ && backend_->ple_gpu_enabled()) {
                const int n_heads_ple = static_cast<int>(cfg_.ple_n_heads);
                const int hd_ple = static_cast<int>(cfg_.ple_head_dim);
                const int ngram = static_cast<int>(cfg_.ple_ngram_size);
                bool have_emb = recording_this_token;
                if (!have_emb) {
                    const double tr0 = (backend_ && backend_->subprofile_enabled() && pos >= 4) ? now_ms() : 0.0;
                    compute_ple_rows(st, token, ple_rows_buf);
                    if (tr0 > 0.0) backend_->add_ple_rows_ms(now_ms() - tr0);
                    ple_emb_buf.resize(static_cast<std::size_t>(n_heads_ple) * static_cast<std::size_t>(hd_ple));
                    have_emb = backend_->ple_gather_emb(ple_rows_buf.data(), n_heads_ple, hd_ple, ple_emb_buf.data());
                }
                if (have_emb &&
                    backend_->ple_full_dev_step(
                        il, recording_this_token ? nullptr : ple_emb_buf.data(),
                        lw.ple_norm_key.data(), lw.ple_norm_query.data(),
                        lw.ple_norm_conv.data(), lw.ple_conv1d.data(),
                        hc, embd, n_heads_ple, hd_ple, cfg_.rms_eps,
                        ngram, static_cast<int>(cfg_.ple_conv_kernel), pos == 0)) {
                    ple_done = true;
                    if (timing) {
                        const double dt = now_ms() - t0;
                        t_ple += dt;
                        g_ple_emb_ms += dt;
                        g_ple_rest_ms += dt;
                    }
                }
            }
            if (!ple_done) {
                if (recording_this_token) {
                    abort_recording_if_active();
                    if (force_safe) backend_->set_force_safe_moe(false);
                    return false;
                }
                all_gpu_ok = false;
                ensure_res_on_host();
                const double t1 = timing ? now_ms() : 0.0;
                ple_layer(lw, st, il, token, res_hc);
                if (timing) t_ple += now_ms() - t1;
            }
        }

        // ---- Attention sub-block (GDN or QSA) ----
        bool attn_done_dev = false;
        if (lw.is_recurrent && backend_) {
            const double t0 = now_ms();
            if (ensure_res_on_dev() &&
                backend_->gdn_hc_dev_step(il, pos, lw.hc_attn_norm.data(),
                                          lw.ssm_conv1d.data(), lw.ssm_dt.data(),
                                          lw.ssm_a.data(), lw.ssm_norm.data(),
                                          hc, embd, hc_lr,
                                          static_cast<int>(cfg_.ssm_group_count),
                                          static_cast<int>(cfg_.ssm_dt_rank),
                                          static_cast<int>(cfg_.ssm_state_size),
                                          static_cast<int>(cfg_.ssm_conv_kernel),
                                          cfg_.rms_eps)) {
                const double dt = now_ms() - t0;
                t_gdn += dt;
                t_attn += dt;
                attn_done_dev = true;
            }
        } else if (!lw.is_recurrent && backend_) {
            const double t0 = now_ms();
            const int n_heads = static_cast<int>(cfg_.n_heads);
            const int n_kv = static_cast<int>(cfg_.n_kv_heads);
            const int hd = static_cast<int>(cfg_.head_dim);
            const int kv_dim = n_kv * hd;
            const int qg_dim = 2 * n_heads * hd;
            const int idx_dim = static_cast<int>(cfg_.indexer_head_dim);
            const int idx_h = static_cast<int>(cfg_.indexer_n_head);
            const int kpool = static_cast<int>(cfg_.indexer_kpool);
            const int top_k = static_cast<int>(cfg_.indexer_top_k);
            const int rope_dim = static_cast<int>(cfg_.rope_dim);
            const int64_t total_tok = pos + 1;

            // v0.9.5 zero-sync GPU QSA path (all projections, indexer, mRoPE, top-k, attention,
            // output projection and HC combine on GPU with zero host round-trips).
            const bool qsa_full_ok = (ensure_res_on_dev() &&
                backend_->qsa_full_dev_step(
                    il, pos, lw.hc_attn_norm.data(),
                    lw.idx_k_norm.data(), lw.idx_q_norm.data(),
                    lw.attn_q_norm.data(), lw.attn_k_norm.data(),
                    hc, embd, hc_lr,
                    n_heads, n_kv, hd,
                    idx_h, idx_dim, kpool, top_k,
                    rope_dim, cfg_.rope_theta, cfg_.rms_eps));
            if (qsa_full_ok) {
                const double dt = now_ms() - t0;
                t_qsa += dt;
                t_attn += dt;
                attn_done_dev = true;
            } else {
            std::vector<float> qgate(static_cast<std::size_t>(qg_dim));
            std::vector<float> kcur(static_cast<std::size_t>(kv_dim));
            std::vector<float> vcur(static_cast<std::size_t>(kv_dim));
            std::vector<float> idx_kraw, idx_q;
            const bool do_idx = (idx_h > 0 && idx_dim > 0);
            if (do_idx) {
                idx_kraw.assign(static_cast<std::size_t>(idx_dim), 0.0f);
                idx_q.assign(static_cast<std::size_t>(idx_h) * static_cast<std::size_t>(idx_dim), 0.0f);
            }
            if (ensure_res_on_dev() &&
                backend_->qsa_hc_proj_dev_step(
                    il, lw.hc_attn_norm.data(), hc, embd, hc_lr, cfg_.rms_eps,
                    do_idx ? idx_kraw.data() : nullptr, do_idx ? idx_dim : 0,
                    do_idx ? idx_q.data() : nullptr, do_idx ? (idx_h * idx_dim) : 0,
                    qgate.data(), qg_dim, kcur.data(), kv_dim, vcur.data(), kv_dim)) {
                MropeTable rope_pos;
                rope_pos.build(rope_dim, cfg_.rope_theta, static_cast<double>(pos));
                std::vector<std::uint8_t> keep_mask;
                if (do_idx) {
                    auto& idx_raw_cache = st.idx_raw[static_cast<std::size_t>(il)];
                    idx_raw_cache.insert(idx_raw_cache.end(), idx_kraw.begin(), idx_kraw.end());
                    auto& idx_pool = st.idx_pooled[static_cast<std::size_t>(il)];
                    if (kpool > 0) {
                        const std::size_t n_blocks_new = static_cast<std::size_t>(total_tok / kpool);
                        const std::size_t n_blocks_old = idx_pool.size() / static_cast<std::size_t>(idx_dim);
                        for (std::size_t b = n_blocks_old; b < n_blocks_new; ++b) {
                            std::vector<float> pooled(static_cast<std::size_t>(idx_dim), 0.0f);
                            for (int m = 0; m < kpool; ++m) {
                                const std::size_t tok_i = b * static_cast<std::size_t>(kpool) + static_cast<std::size_t>(m);
                                const float* rk = &idx_raw_cache[tok_i * static_cast<std::size_t>(idx_dim)];
                                for (int d = 0; d < idx_dim; ++d) pooled[static_cast<std::size_t>(d)] += rk[d];
                            }
                            const float inv_k = 1.0f / static_cast<float>(kpool);
                            for (int d = 0; d < idx_dim; ++d) pooled[static_cast<std::size_t>(d)] *= inv_k;
                            rms_norm(pooled.data(), lw.idx_k_norm.data(), pooled.data(),
                                     static_cast<std::size_t>(idx_dim), cfg_.rms_eps);
                            MropeTable rope_b;
                            rope_b.build(rope_dim, cfg_.rope_theta, static_cast<double>(b * static_cast<std::size_t>(kpool)));
                            rope_b.apply(pooled.data());
                            idx_pool.insert(idx_pool.end(), pooled.begin(), pooled.end());
                        }
                    }
                    for (int h = 0; h < idx_h; ++h) {
                        float* qh = idx_q.data() + static_cast<std::size_t>(h) * idx_dim;
                        rms_norm(qh, lw.idx_q_norm.data(), qh, static_cast<std::size_t>(idx_dim), cfg_.rms_eps);
                        rope_pos.apply(qh);
                    }
                    const std::size_t n_pool = idx_pool.size() / static_cast<std::size_t>(idx_dim);
                    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(idx_dim));
                    std::vector<std::pair<float, std::size_t>> scores(n_pool);
                    for (std::size_t b = 0; b < n_pool; ++b) {
                        const float* kb = &idx_pool[b * static_cast<std::size_t>(idx_dim)];
                        float score = 0.0f;
                        for (int h = 0; h < idx_h; ++h) {
                            const float* qh = idx_q.data() + static_cast<std::size_t>(h) * static_cast<std::size_t>(idx_dim);
                            const float dot = dot_f32_avx2(qh, kb, idx_dim);
                            if (dot > 0.0f) score += dot;
                        }
                        scores[b] = {score * inv_sqrt_d, b};
                    }
                    const std::size_t n_top_blocks = std::min<std::size_t>(
                        n_pool, static_cast<std::size_t>(top_k) / static_cast<std::size_t>(std::max(kpool, 1)));
                    if (n_top_blocks > 0) {
                        std::partial_sort(scores.begin(), scores.begin() + static_cast<std::ptrdiff_t>(n_top_blocks),
                                          scores.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                    }
                    keep_mask.assign(static_cast<std::size_t>(total_tok), 0);
                    const std::size_t complete_cells = n_pool * static_cast<std::size_t>(std::max(kpool, 1));
                    for (std::size_t c = complete_cells; c < static_cast<std::size_t>(total_tok); ++c) keep_mask[c] = 1;
                    if (top_k >= static_cast<int>(complete_cells)) {
                        std::fill(keep_mask.begin(), keep_mask.end(), 1);
                    } else {
                        for (std::size_t i = 0; i < n_top_blocks; ++i) {
                            const std::size_t b = scores[i].second;
                            for (int m = 0; m < kpool; ++m) {
                                keep_mask[b * static_cast<std::size_t>(kpool) + static_cast<std::size_t>(m)] = 1;
                            }
                        }
                        keep_mask[static_cast<std::size_t>(pos)] = 1;
                    }
                }
                std::vector<float> qnorm_q(static_cast<std::size_t>(n_heads * hd));
                std::vector<float> gate_q(static_cast<std::size_t>(n_heads * hd));
                for (int h = 0; h < n_heads; ++h) {
                    const float* qraw = qgate.data() + static_cast<std::size_t>(h) * 2 * hd;
                    const float* graw = qraw + hd;
                    float* qd = qnorm_q.data() + static_cast<std::size_t>(h) * hd;
                    std::memcpy(gate_q.data() + static_cast<std::size_t>(h) * hd, graw,
                                static_cast<std::size_t>(hd) * sizeof(float));
                    rms_norm(qraw, lw.attn_q_norm.data(), qd, static_cast<std::size_t>(hd), cfg_.rms_eps);
                    rope_pos.apply(qd);
                }
                std::vector<float> knorm(static_cast<std::size_t>(kv_dim));
                for (int h = 0; h < n_kv; ++h) {
                    float* kd = knorm.data() + static_cast<std::size_t>(h) * hd;
                    rms_norm(kcur.data() + static_cast<std::size_t>(h) * hd, lw.attn_k_norm.data(), kd,
                             static_cast<std::size_t>(hd), cfg_.rms_eps);
                    rope_pos.apply(kd);
                }
                if (backend_->qsa_attn_out_combine_dev_step(
                        il, pos, qnorm_q.data(), knorm.data(), vcur.data(), gate_q.data(),
                        keep_mask.empty() ? nullptr : keep_mask.data(),
                        static_cast<std::size_t>(total_tok), n_heads, n_kv, hd, hc, embd)) {
                    const double dt = now_ms() - t0;
                    t_qsa += dt;
                    t_attn += dt;
                    attn_done_dev = true;
                }
            }
            }
        }
        if (!attn_done_dev) {
            if (recording_this_token) {
                abort_recording_if_active();
                if (force_safe) backend_->set_force_safe_moe(false);
                return false;
            }
            all_gpu_ok = false;
            ensure_res_on_host();
            {
                const double t0 = now_ms();
                hc_mix(res_hc, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up, lpfx + "hc_attn_",
                       mixed, inject, true, hc, embd, cfg_.rms_eps);
                t_hc += now_ms() - t0;
            }
            {
                const double t0 = now_ms();
                if (lw.is_recurrent) {
                    linear_attn_layer(lw, st, il, mixed.data(), block_out);
                    t_gdn += now_ms() - t0;
                } else {
                    full_attn_layer(lw, st, il, mixed.data(), pos, block_out);
                    t_qsa += now_ms() - t0;
                }
                t_attn += now_ms() - t0;
            }
            hc_combine(res_hc, block_out, inject, hc, embd);
        }

        // ---- FFN (MoE) sub-block ----
        bool ffn_done_dev = false;
        if (backend_ && backend_->has_experts()) {
            const double t0 = now_ms();
            if (ensure_res_on_dev() &&
                backend_->moe_hc_dev_step(il, lw.hc_ffn_norm.data(), hc, embd, hc_lr,
                                          cfg_.rms_eps, n_ff, n_ff_sh, moe_lam, moe_prot)) {
                t_ffn += now_ms() - t0;
                ffn_done_dev = true;
            }
        }
        if (!ffn_done_dev) {
            if (recording_this_token) {
                abort_recording_if_active();
                if (force_safe) backend_->set_force_safe_moe(false);
                return false;
            }
            all_gpu_ok = false;
            ensure_res_on_host();
            {
                const double t0 = now_ms();
                hc_mix(res_hc, lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up, lpfx + "hc_ffn_",
                       mixed, inject, true, hc, embd, cfg_.rms_eps);
                t_hc += now_ms() - t0;
            }
            {
                const double t0 = now_ms();
                moe_ffn_layer(lw, il, mixed.data(), block_out);
                t_ffn += now_ms() - t0;
            }
            hc_combine(res_hc, block_out, inject, hc, embd);
        }

        if (verbose) {
            ensure_res_on_host();
            double norm2 = 0.0;
            for (float v : res_hc) norm2 += static_cast<double>(v) * v;
            std::cout << "  layer " << il << " res_hc L2=" << std::sqrt(norm2)
                      << " first=" << res_hc[0] << "\n";
        }
    }
    const double t_lm_start = timing ? now_ms() : 0.0;

    if (!head_hc_loaded_) {
        const bool need_up = !(backend_ && backend_->has_weight("output_hc_up.weight"));
        const bool need_down = !(backend_ && backend_->has_weight("output_hc_down.weight"));
        if (!load_f32(model_, "output_hc_norm.weight", head_hc_norm_) ||
            (need_up && !load_f32(model_, "output_hc_up.weight", head_hc_up_)) ||
            (need_down && !load_f32(model_, "output_hc_down.weight", head_hc_down_))) {
            abort_recording_if_active();
            if (force_safe) backend_->set_force_safe_moe(false);
            std::cerr << "Qwen4CpuEngine: missing output HC mixer weights\n";
            return false;
        }
        head_hc_loaded_ = true;
    }

    bool lm_done_dev = false;
    bool lm_argmax_gpu = false;
    if (want_argmax && backend_ && ensure_res_on_dev()) {
        if (backend_->output_hc_lm_argmax_dev_step(head_hc_norm_.data(), hc, embd, hc_lr,
                                                   cfg_.rms_eps, vocab, argmax_out)) {
            lm_done_dev = true;
            lm_argmax_gpu = true;
            logits.clear();
        }
    }
    if (!lm_done_dev) {
        if (!recording_this_token) logits.assign(static_cast<std::size_t>(vocab), 0.0f);
        if (backend_ && ensure_res_on_dev()) {
            lm_done_dev = backend_->output_hc_lm_dev_step(head_hc_norm_.data(), hc, embd, hc_lr,
                                                          cfg_.rms_eps, vocab,
                                                          recording_this_token ? nullptr : logits.data());
        }
    }
    if (recording_this_token) {
        if (!lm_done_dev) {
            abort_recording_if_active();
            if (force_safe) backend_->set_force_safe_moe(false);
            return false;
        }
        if (!backend_->graph_end_capture()) {
            if (force_safe) backend_->set_force_safe_moe(false);
            return false;
        }
        if (backend_->graph_needs_second_bank_capture(want_argmax)) {
            if (backend_->graph_begin_second_bank_capture(want_argmax, moe_lam, moe_prot,
                                                          hc, embd, hc_lr, vocab, pos)) {
                recording_this_token = true;
                goto run_eager;
            }
        }
        recording_this_token = false;
        bool had_miss = false;
        if (backend_->graph_launch_and_wait(want_argmax, had_miss)) {
            if (!had_miss) {
                finish_graph_output();
                return true;
            }
            backend_->restore_recurrent_state();
            graph_cooldown_ = 3;
            goto run_eager;
        }
        return false;
    }
    if (!lm_done_dev) {
        all_gpu_ok = false;
        if (logits.empty()) logits.assign(static_cast<std::size_t>(vocab), 0.0f);
        ensure_res_on_host();
        hc_mix(res_hc, head_hc_norm_, head_hc_down_, head_hc_up_, "output_hc_",
               mixed, inject, false, hc, embd, cfg_.rms_eps);
        if (backend_ && backend_->has_weight("output.weight")) {
            Qwen4LinearJob j;
            j.name = "output.weight";
            j.x = mixed.data();
            j.in_dim = static_cast<std::size_t>(embd);
            j.out_dim = static_cast<std::size_t>(vocab);
            j.y = logits.data();
            if (!backend_->run_batch({j})) {
                if (force_safe) backend_->set_force_safe_moe(false);
                return false;
            }
        } else {
            constexpr int chunk = 4096;
            for (int r0 = 0; r0 < vocab; r0 += chunk) {
                const int n = std::min<int>(chunk, vocab - r0);
                std::vector<float> wrows;
                if (!model_->load_tensor_f32_rows("output.weight", static_cast<std::uint64_t>(r0),
                                                  static_cast<std::uint64_t>(n), wrows)) {
                    if (force_safe) backend_->set_force_safe_moe(false);
                    std::cerr << "Qwen4CpuEngine: failed output.weight rows " << r0 << "\n";
                    return false;
                }
                for (int r = 0; r < n; ++r) {
                    const float* row = wrows.data() + static_cast<std::size_t>(r) * embd;
                    double acc = 0.0;
                    for (int i = 0; i < embd; ++i) acc += static_cast<double>(mixed[static_cast<std::size_t>(i)]) * row[i];
                    logits[static_cast<std::size_t>(r0 + r)] = static_cast<float>(acc);
                }
            }
        }
    }

    if (argmax_out && !lm_argmax_gpu && !logits.empty()) {
        auto it = std::max_element(logits.begin(), logits.end());
        *argmax_out = static_cast<std::int32_t>(std::distance(logits.begin(), it));
    }

    if (backend_ && all_gpu_ok && lm_done_dev) {
        backend_->mark_graph_buffers_warmed();
        if (graph_cooldown_ > 0) {
            const bool eager_had_miss = backend_->take_and_clear_moe_miss_flag();
            if (eager_had_miss) graph_cooldown_ = 3;
            else --graph_cooldown_;
        }
    }
    if (force_safe) backend_->set_force_safe_moe(false);

    if (backend_ && backend_->has_mtp() && res_on_dev) {
        backend_->mtp_sync_last_trunk_h(pos);
    }
    advance_seq_state();
    if (timing) {
        const double t_lm = now_ms() - t_lm_start;
        const auto t_end = std::chrono::high_resolution_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        double gpu_batch_ms = 0.0, moe_ms = 0.0;
        std::size_t gpu_calls = 0, moe_s = 0;
        if (backend_) {
            gpu_batch_ms = backend_->take_batch_ms();
            gpu_calls = backend_->take_batch_calls();
            moe_ms = backend_->take_moe_ms();
            moe_s = backend_->take_moe_syncs();
        }
        std::cout << "  [qwen4 token] pos=" << pos << " tok=" << token
                  << " time=" << ms << " ms"
                  << " (hc=" << t_hc << " attn=" << t_attn
                  << "[gdn=" << t_gdn << ",qsa=" << t_qsa << "] ffn=" << t_ffn
                  << " ple=" << t_ple << " lm=" << t_lm
                  << " | gpu_batch=" << gpu_batch_ms << "/" << gpu_calls
                  << " moe_gpu=" << moe_ms << "/" << moe_s << ")"
                  << " backend=" << (backend_ ? "gpu" : "cpu") << "\n";
        std::cout << "    [sub] gdn_proj=" << g_gdn_proj_ms << " gdn_state=" << g_gdn_state_ms
                  << " gdn_out=" << g_gdn_out_ms
                  << " ple_emb=" << g_ple_emb_ms
                  << " ple_rest=" << g_ple_rest_ms << "\n";
        g_gdn_proj_ms = g_gdn_state_ms = g_gdn_out_ms = 0.0;
        g_ple_emb_ms = g_ple_rest_ms = 0.0;
    }
    return true;
}

bool Qwen4CpuEngine::has_mtp() const {
    return backend_ && backend_->has_mtp();
}

int Qwen4CpuEngine::spec_mode() const {
    return backend_ ? backend_->spec_mode() : 0;
}

int Qwen4CpuEngine::spec_draft_k() const {
    return backend_ ? backend_->spec_draft_k() : 2;
}

std::int64_t Qwen4CpuEngine::mtp_kv_len() const {
    return backend_ ? backend_->mtp_kv_len() : 0;
}

bool Qwen4CpuEngine::mtp_draft_step(const std::vector<std::int32_t>& catchup_tokens,
                                    int n_catchup_from_verify,
                                    std::int32_t draft_in_tok,
                                    std::int64_t pos0,
                                    bool use_last_mtp_h,
                                    bool want_logits,
                                    std::int32_t& out_tok,
                                    std::vector<float>* out_logits) {
    if (!backend_ || !backend_->has_mtp()) return false;
    return backend_->mtp_draft_step(catchup_tokens, n_catchup_from_verify, draft_in_tok,
                                    pos0, use_last_mtp_h, want_logits, out_tok, out_logits);
}

bool Qwen4CpuEngine::forward_verify_batch(int seq_id,
                                          const std::vector<std::int32_t>& tokens,
                                          bool want_argmax,
                                          std::vector<std::int32_t>& out_argmax,
                                          std::vector<float>* out_logits) {
    if (!backend_ || !model_ || tokens.empty() || tokens.size() > 32) return false;
    SeqState& st = ensure_seq(seq_id);
    std::vector<std::int64_t> ple_rows_all;
    if (!cfg_.ple_layers.empty()) {
        const int n_heads_ple = static_cast<int>(cfg_.ple_n_heads);
        const int ngram = static_cast<int>(cfg_.ple_ngram_size);
        const int n_keep = std::max<int>(ngram - 1, 0);
        ple_rows_all.resize(tokens.size() * static_cast<std::size_t>(n_heads_ple));
        std::vector<std::int32_t> saved_prev = st.prev_tokens;
        std::vector<std::int64_t> rr;
        for (std::size_t t = 0; t < tokens.size(); ++t) {
            compute_ple_rows(st, tokens[t], rr);
            std::memcpy(ple_rows_all.data() + t * static_cast<std::size_t>(n_heads_ple),
                        rr.data(), static_cast<std::size_t>(n_heads_ple) * sizeof(std::int64_t));
            st.prev_tokens.push_back(tokens[t]);
            if (static_cast<int>(st.prev_tokens.size()) > n_keep) {
                st.prev_tokens.erase(st.prev_tokens.begin());
            }
        }
        st.prev_tokens = std::move(saved_prev);
    }
    return backend_->verify_trunk_batch(tokens, st.num_tokens, ple_rows_all,
                                        want_argmax, out_argmax, out_logits);
}

bool Qwen4CpuEngine::commit_verify_accept(int seq_id,
                                          const std::vector<std::int32_t>& tokens,
                                          int accepted_idx) {
    if (!backend_ || tokens.empty() || accepted_idx < 0 ||
        accepted_idx >= static_cast<int>(tokens.size())) return false;
    SeqState& st = ensure_seq(seq_id);
    if (!backend_->verify_commit_accept(accepted_idx, static_cast<int>(tokens.size()), st.num_tokens)) {
        return false;
    }
    const int n_keep = std::max<int>(static_cast<int>(cfg_.ple_ngram_size) - 1, 0);
    for (int i = 0; i <= accepted_idx; ++i) {
        st.num_tokens++;
        st.prev_tokens.push_back(tokens[static_cast<std::size_t>(i)]);
        if (static_cast<int>(st.prev_tokens.size()) > n_keep) {
            st.prev_tokens.erase(st.prev_tokens.begin());
        }
    }
    return true;
}

bool Qwen4CpuEngine::has_dflash() const {
    return backend_ && backend_->has_dflash();
}

void Qwen4CpuEngine::dflash_observe_tokens(const std::int32_t* tokens, std::size_t count) {
    if (backend_ && tokens && count > 0) backend_->dflash_observe_tokens(tokens, count);
}

bool Qwen4CpuEngine::dflash_draft_tokens(std::int64_t anchor_pos, std::int32_t anchor_tok,
                                         int k, std::vector<std::int32_t>& out_drafts,
                                         float temperature, float top_p,
                                         int top_k, std::uint64_t seed,
                                         std::vector<std::vector<std::pair<std::int32_t, float>>>* out_q_sparse) {
    if (!backend_ || !backend_->has_dflash()) return false;
    return backend_->dflash_draft_tokens(anchor_pos, anchor_tok, k, out_drafts,
                                         temperature, top_p, top_k, seed, out_q_sparse);
}

void Qwen4CpuEngine::dflash_reset_state() {
    if (backend_) backend_->dflash_reset_state();
}

} // namespace battlemage
