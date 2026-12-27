#ifdef BATTLEMAGE_USE_SYCL
#include "qwen4_gpu.h"

#include "cpu_kernels.h"
#include "kernels.h"
#include "quant.h"

#include <battlemage/memory.h>
#include <battlemage/sycl_context.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <list>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace battlemage {

namespace {

struct ResidentW {
    std::size_t rows = 0;
    std::size_t cols = 0;
    Buffer packed;   // [rows * (cols/32) * 4] uint32 BMG-Q4
    Buffer scales;   // [rows * (cols/32)] uint16 fp16
    std::size_t bytes() const { return packed.size() + scales.size(); }
};

std::string expert_key(int il, int expert, int kind) {
    return "blk." + std::to_string(il) + ".exps." + std::to_string(kind) + "." + std::to_string(expert);
}

std::string expert_tensor_name(int il, int kind) {
    const char* suffix = (kind == 0) ? "ffn_gate_exps.weight"
                       : (kind == 1) ? "ffn_up_exps.weight"
                                     : "ffn_down_exps.weight";
    return "blk." + std::to_string(il) + "." + suffix;
}

// Build a BMG-Q4 ResidentW from a model tensor, dequantizing in row chunks to bound RAM.
bool build_resident_from_tensor(const Model* model, const std::string& name,
                                ResidentW& out, bool verbose) {
    const TensorInfo* ti = model->get_tensor_info(name);
    if (!ti || ti->dims.size() < 2) return false;
    const std::size_t rows = static_cast<std::size_t>(ti->dims[ti->dims.size() - 2]);
    const std::size_t cols = static_cast<std::size_t>(ti->dims[ti->dims.size() - 1]);
    if (rows == 0 || cols == 0 || (cols % BMG_QUANT_GROUP) != 0) return false;

    const std::size_t groups_per_row = cols / BMG_QUANT_GROUP;
    std::vector<std::uint32_t> packed_all(rows * groups_per_row * 4);
    std::vector<std::uint16_t> scales_all(rows * groups_per_row);

    constexpr std::size_t CHUNK_ROWS = 4096;
    std::vector<float> chunk;
    for (std::size_t r0 = 0; r0 < rows; r0 += CHUNK_ROWS) {
        const std::size_t n = std::min(CHUNK_ROWS, rows - r0);
        if (!model->load_tensor_f32_rows(name, r0, n, chunk)) {
            std::cerr << "Qwen4GpuBackend: failed to load rows of " << name << "\n";
            return false;
        }
        auto q = quantize_matrix_bmg_q4(chunk.data(), n, cols);
        std::memcpy(packed_all.data() + r0 * groups_per_row * 4,
                    q.packed.data(), q.packed.size() * sizeof(std::uint32_t));
        std::memcpy(scales_all.data() + r0 * groups_per_row,
                    q.scales.data(), q.scales.size() * sizeof(std::uint16_t));
    }

    out.rows = rows;
    out.cols = cols;
    out.packed = Buffer(packed_all.size() * sizeof(std::uint32_t));
    out.packed.host_to_device(packed_all.data(), out.packed.size());
    out.scales = Buffer(scales_all.size() * sizeof(std::uint16_t));
    out.scales.host_to_device(scales_all.data(), out.scales.size());
    if (verbose) {
        std::cout << "  [GPU resident] " << name << " [" << rows << "x" << cols
                  << "] " << (out.bytes() / (1024.0 * 1024.0)) << " MiB\n";
    }
    return true;
}

} // namespace

namespace {

// Lightweight persistent thread pool for expert micro-batching (avoids per-layer thread spawn).
class ExpertPool {
public:
    explicit ExpertPool(unsigned n_threads) : n_(std::max(1u, n_threads)) {
        for (unsigned i = 0; i < n_ - 1; ++i) {
            workers_.emplace_back([this] { worker_loop(); });
        }
    }
    ~ExpertPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
            next_ = 0;
        }
        cv_.notify_all();
        for (auto& t : workers_) if (t.joinable()) t.join();
    }
    // Run fn(task_idx) for task_idx in [0, n). Blocks until all complete.
    void parallel_for(std::size_t n, const std::function<void(std::size_t)>& fn) {
        if (n == 0) return;
        if (n_ <= 1 || n == 1) {
            for (std::size_t i = 0; i < n; ++i) fn(i);
            return;
        }
        std::unique_lock<std::mutex> lk(mu_);
        fn_ = &fn;
        total_ = n;
        next_.store(0);
        done_ = 0;
        ++gen_;
        lk.unlock();
        cv_.notify_all();
        // Main thread participates
        run_tasks();
        lk.lock();
        const std::size_t n_workers = static_cast<std::size_t>(n_ - 1);
        done_cv_.wait(lk, [&] { return done_ == n_workers; });
    }
private:
    void run_tasks() {
        const auto* fn = fn_;
        const std::size_t total = total_;
        for (;;) {
            const std::size_t i = next_.fetch_add(1);
            if (i >= total) break;
            (*fn)(i);
        }
    }
    void worker_loop() {
        std::uint64_t seen_gen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || gen_ != seen_gen; });
            if (stop_) return;
            seen_gen = gen_;
            lk.unlock();
            run_tasks();
            lk.lock();
            if (++done_ == static_cast<std::size_t>(n_ - 1)) done_cv_.notify_one();
        }
    }
    unsigned n_;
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

} // namespace

struct Qwen4GpuBackend::Impl {
    struct ExpertEntry {
        ResidentW w;
        std::list<std::string>::iterator lru_it;
    };

    const Model* model = nullptr;
    bool verbose = true;
    std::unordered_map<std::string, ResidentW> resident;
    std::unordered_map<std::string, ExpertEntry> experts;
    std::list<std::string> expert_lru;
    std::size_t expert_bytes = 0;
    std::size_t expert_budget = 8ull * 1024ull * 1024ull * 1024ull;
    std::size_t resident_total = 0;
    std::size_t hits = 0, misses = 0;
    std::size_t cpu_path_calls = 0;
    std::unique_ptr<ExpertPool> pool;
    std::unordered_map<std::uint64_t, int> expert_seen; // (il, expert) -> times seen

    static std::uint64_t exp_seen_key(int il, int ex) {
        return (static_cast<std::uint64_t>(il) << 16) | static_cast<std::uint64_t>(ex);
    }

    // Staging buffers (device + host)
    Buffer x_dev;       // fp16 activations pool
    Buffer y_dev;       // fp32 outputs pool
    std::vector<std::uint16_t> x_host;
    std::vector<float> y_host;
    std::size_t x_cap_halfs = 0, y_cap_floats = 0;

    void ensure_scratch(std::size_t need_x_halfs, std::size_t need_y_floats) {
        if (need_x_halfs > x_cap_halfs) {
            x_cap_halfs = std::max(need_x_halfs, static_cast<std::size_t>(65536));
            x_host.resize(x_cap_halfs);
            x_dev = Buffer(x_cap_halfs * sizeof(std::uint16_t));
        }
        if (need_y_floats > y_cap_floats) {
            y_cap_floats = std::max(need_y_floats, static_cast<std::size_t>(262144));
            y_host.resize(y_cap_floats);
            y_dev = Buffer(y_cap_floats * sizeof(float));
        }
    }

    bool get_or_load_expert(const Model* model, int il, int expert, int kind,
                            const ResidentW*& out_w) {
        const std::string key = expert_key(il, expert, kind);
        auto it = experts.find(key);
        if (it != experts.end()) {
            expert_lru.erase(it->second.lru_it);
            expert_lru.push_back(key);
            it->second.lru_it = std::prev(expert_lru.end());
            ++hits;
            out_w = &it->second.w;
            return true;
        }
        ++misses;
        const std::string tname = expert_tensor_name(il, kind);
        const TensorInfo* ti = model->get_tensor_info(tname);
        if (!ti || ti->dims.size() < 3) return false;
        const std::size_t n_exp = static_cast<std::size_t>(ti->dims[0]);
        if (expert < 0 || static_cast<std::size_t>(expert) >= n_exp) return false;
        const std::size_t rows = static_cast<std::size_t>(ti->dims[1]);
        const std::size_t cols = static_cast<std::size_t>(ti->dims[2]);
        if ((cols % BMG_QUANT_GROUP) != 0) return false;
        const std::size_t groups_per_row = cols / BMG_QUANT_GROUP;
        const std::size_t est_bytes =
            rows * groups_per_row * (4 * sizeof(std::uint32_t) + sizeof(std::uint16_t));
        if (est_bytes > expert_budget) return false;

        // Evict LRU entries to make room
        while (expert_bytes + est_bytes > expert_budget && !expert_lru.empty()) {
            const std::string old = expert_lru.front();
            expert_lru.pop_front();
            auto oit = experts.find(old);
            if (oit != experts.end()) {
                expert_bytes -= oit->second.w.bytes();
                experts.erase(oit);
            }
        }

        const char* timing_env = std::getenv("BATTLEMAGE_QWEN4_TRACE");
        const bool trace = (timing_env && timing_env[0] == '1');
        const auto t0 = std::chrono::high_resolution_clock::now();

        // Parallel raw-slice load -> single-pass GGUF->BMG-Q4 transcode (no intermediate F32).
        const std::uint64_t slice_off = static_cast<std::uint64_t>(expert) * rows;
        const std::size_t bs = GGUFReader::ggml_type_block_size(ti->type);
        const std::size_t bb = GGUFReader::ggml_type_block_bytes(ti->type);
        if ((cols % bs) != 0 || (cols % BMG_QUANT_GROUP) != 0) return false;
        const std::uint64_t row_raw_bytes = (cols / bs) * bb;
        std::vector<std::uint8_t> raw;
        if (!model->load_tensor_raw_range(tname, slice_off * row_raw_bytes,
                                          static_cast<std::size_t>(rows * row_raw_bytes), raw)) {
            return false;
        }
        const auto t1 = std::chrono::high_resolution_clock::now();

        std::vector<std::uint32_t> packed_all(rows * groups_per_row * 4);
        std::vector<std::uint16_t> scales_all(rows * groups_per_row);

        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        const std::size_t n_threads = std::min<std::size_t>(hw, std::max<std::size_t>(1, rows / 64));
        auto worker = [&](std::size_t r_begin, std::size_t r_end) {
            const std::size_t n = r_end - r_begin;
            if (n == 0) return;
            transcode_gguf_to_bmg_q4(ti->type, raw.data() + r_begin * row_raw_bytes, n, cols,
                                     packed_all.data() + r_begin * groups_per_row * 4,
                                     scales_all.data() + r_begin * groups_per_row);
        };
        if (n_threads <= 1) {
            worker(0, rows);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(n_threads);
            const std::size_t chunk = (rows + n_threads - 1) / n_threads;
            for (std::size_t t = 0; t < n_threads; ++t) {
                const std::size_t r0 = t * chunk;
                const std::size_t r1 = std::min(r0 + chunk, rows);
                if (r0 < r1) pool.emplace_back(worker, r0, r1);
            }
            for (auto& th : pool) th.join();
        }
        const auto t2 = std::chrono::high_resolution_clock::now();
        ExpertEntry e;
        e.w.rows = rows;
        e.w.cols = cols;
        e.w.packed = Buffer(packed_all.size() * sizeof(std::uint32_t));
        e.w.packed.host_to_device(packed_all.data(), e.w.packed.size());
        e.w.scales = Buffer(scales_all.size() * sizeof(std::uint16_t));
        e.w.scales.host_to_device(scales_all.data(), e.w.scales.size());
        if (trace) {
            const auto t3 = std::chrono::high_resolution_clock::now();
            const double rd_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double conv_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
            const double up_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
            std::cout << "  [expert miss] L" << il << " e" << expert << " k" << kind
                      << " read=" << rd_ms << "ms conv=" << conv_ms << "ms upload=" << up_ms << "ms"
                      << " (" << n_threads << "t)\n";
        }
        expert_lru.push_back(key);
        e.lru_it = std::prev(expert_lru.end());
        expert_bytes += e.w.bytes();
        auto [ins, ok] = experts.emplace(key, std::move(e));
        (void)ok;
        out_w = &ins->second.w;
        return true;
    }

    // Resolve all missing experts of a request in parallel (one thread per missing slice).
    void prefetch_experts(const Model* model, const std::vector<std::tuple<int, int, int>>& items) {
        std::vector<std::tuple<int, int, int>> missing;
        for (const auto& [il, ex, kind] : items) {
            const std::string key = expert_key(il, ex, kind);
            auto it = experts.find(key);
            if (it != experts.end()) {
                expert_lru.erase(it->second.lru_it);
                expert_lru.push_back(key);
                it->second.lru_it = std::prev(expert_lru.end());
                ++hits;
            } else {
                missing.emplace_back(il, ex, kind);
            }
        }
        if (missing.empty()) return;
        // Load synchronously (thread pool inside get_or_load_expert); for multiple missing slices,
        // we can convert in parallel by spawning threads if budget allows. Keep it simple and
        // sequential per slice but parallel rows (each miss is ~1.5ms now).
        for (const auto& [il, ex, kind] : missing) {
            const ResidentW* dummy = nullptr;
            get_or_load_expert(model, il, ex, kind, dummy);
        }
    }

    bool has_all_slices(int il, int ex) const {
        return experts.find(expert_key(il, ex, 0)) != experts.end() &&
               experts.find(expert_key(il, ex, 1)) != experts.end() &&
               experts.find(expert_key(il, ex, 2)) != experts.end();
    }

    // Compute one expert FFN on CPU directly from raw GGUF bytes via fused quantized GEMV.
    struct RawExpertSlice {
        GGMLType type = GGMLType::F32;
        std::size_t rows = 0, cols = 0;
        const std::uint8_t* ptr = nullptr; // zero-copy mmap pointer (or buf->data())
        std::vector<std::uint8_t> buf;     // fallback buffer if not mapped
        bool loaded = false;
    };

    bool load_raw_expert_slice(const Model* model, int il, int ex, int kind, RawExpertSlice& s) {
        if (s.loaded) return true;
        const std::string tname = expert_tensor_name(il, kind);
        const TensorInfo* ti = model->get_tensor_info(tname);
        if (!ti || ti->dims.size() < 3) return false;
        const std::size_t rows = static_cast<std::size_t>(ti->dims[1]);
        const std::size_t cols = static_cast<std::size_t>(ti->dims[2]);
        const std::size_t bs = GGUFReader::ggml_type_block_size(ti->type);
        const std::size_t bb = GGUFReader::ggml_type_block_bytes(ti->type);
        if ((cols % bs) != 0) return false;
        const std::uint64_t row_bytes = (cols / bs) * bb;
        const std::uint64_t off = static_cast<std::uint64_t>(ex) * rows * row_bytes;
        const std::size_t len = static_cast<std::size_t>(rows * row_bytes);
        s.type = ti->type;
        s.rows = rows;
        s.cols = cols;
        // Hot path: zero-copy memory-mapped pointer
        if (const std::uint8_t* p = model->tensor_raw_ptr(tname, off, len)) {
            s.ptr = p;
            s.loaded = true;
            return true;
        }
        if (!model->load_tensor_raw_range(tname, off, len, s.buf)) return false;
        s.ptr = s.buf.data();
        s.loaded = true;
        return true;
    }

    // CPU fallback for non-cached experts: persistent pool, one fused task per expert (gate+up+SwiGLU+down).
    bool run_expert_layer_cpu(const Model* model, int il, const std::vector<int>& experts_idx,
                              const std::vector<float>& weights, const float* x,
                              float* acc_out, int embd, int n_ff) {
        const std::size_t ne = experts_idx.size();
        if (ne == 0) return true;

        if (!pool) pool = std::make_unique<ExpertPool>(std::max(1u, std::thread::hardware_concurrency()));

        const bool trace = (std::getenv("BATTLEMAGE_QWEN4_TRACE") && std::getenv("BATTLEMAGE_QWEN4_TRACE")[0] == '1');
        ++cpu_path_calls;
        const auto tload0 = std::chrono::high_resolution_clock::now();
        struct ExpRaw { RawExpertSlice sg, su, sd; };
        std::vector<ExpRaw> raw(ne);
        {
            std::vector<std::atomic<int>> failed(1);
            failed[0].store(0);
            pool->parallel_for(ne * 3, [&](std::size_t k) {
                const std::size_t i = k / 3;
                const int kind = static_cast<int>(k % 3);
                RawExpertSlice& dst = (kind == 0) ? raw[i].sg : (kind == 1) ? raw[i].su : raw[i].sd;
                if (!load_raw_expert_slice(model, il, experts_idx[i], kind, dst)) {
                    failed[0].store(1);
                }
            });
            if (failed[0].load()) return false;
        }
        const auto tload1 = std::chrono::high_resolution_clock::now();

        std::vector<std::vector<float>> down(ne, std::vector<float>(static_cast<std::size_t>(embd)));
        pool->parallel_for(ne, [&](std::size_t i) {
            const RawExpertSlice& sg = raw[i].sg;
            const RawExpertSlice& su = raw[i].su;
            const RawExpertSlice& sd = raw[i].sd;
            std::vector<float> gate(static_cast<std::size_t>(n_ff));
            std::vector<float> up(static_cast<std::size_t>(n_ff));
            std::vector<float> act(static_cast<std::size_t>(n_ff));
            gemv_gguf_quant(sg.type, sg.ptr, sg.rows, sg.cols, x, gate.data(), 1);
            gemv_gguf_quant(su.type, su.ptr, su.rows, su.cols, x, up.data(), 1);
            for (int d = 0; d < n_ff; ++d) {
                const float g = gate[static_cast<std::size_t>(d)];
                act[static_cast<std::size_t>(d)] =
                    (g / (1.0f + std::exp(-g))) * up[static_cast<std::size_t>(d)];
            }
            gemv_gguf_quant(sd.type, sd.ptr, sd.rows, sd.cols, act.data(), down[i].data(), 1);
        });

        for (std::size_t i = 0; i < ne; ++i) {
            const float w = weights[i];
            for (int d = 0; d < embd; ++d) {
                acc_out[d] += w * down[i][static_cast<std::size_t>(d)];
            }
        }
        if (trace) {
            const auto tend = std::chrono::high_resolution_clock::now();
            const double load_ms = std::chrono::duration<double, std::milli>(tload1 - tload0).count();
            const double comp_ms = std::chrono::duration<double, std::milli>(tend - tload1).count();
            std::cout << "  [cpu exp] L" << il << " n=" << ne << " load=" << load_ms
                      << "ms comp=" << comp_ms << "ms\n";
        }
        return true;
    }

    bool run_batch(const Model* model, const std::vector<Qwen4LinearJob>& jobs) {
        if (jobs.empty()) return true;
        // Resolve weights first (may load experts and upload)
        std::vector<const ResidentW*> ws(jobs.size(), nullptr);
        std::size_t total_x = 0, total_y = 0;
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            const auto& j = jobs[i];
            const ResidentW* w = nullptr;
            if (j.layer >= 0 && j.expert >= 0) {
                if (!get_or_load_expert(model, j.layer, j.expert, j.kind, w)) return false;
            } else {
                auto it = resident.find(j.name);
                if (it == resident.end()) return false;
                w = &it->second;
            }
            if (w->cols != j.in_dim || w->rows != j.out_dim) {
                std::cerr << "Qwen4GpuBackend: shape mismatch for " << j.name << "\n";
                return false;
            }
            ws[i] = w;
            total_x += j.in_dim;
            total_y += j.out_dim;
        }
        // Align each job's offsets in staging pools
        std::vector<std::size_t> x_off(jobs.size()), y_off(jobs.size());
        std::size_t x_pad = 0, y_pad = 0;
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            x_pad = (x_pad + 15u) & ~std::size_t(15);
            y_pad = (y_pad + 15u) & ~std::size_t(15);
            x_off[i] = x_pad;
            y_off[i] = y_pad;
            x_pad += jobs[i].in_dim;
            y_pad += jobs[i].out_dim;
        }
        ensure_scratch(x_pad, y_pad);

        // Convert inputs to f16 on host
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            const auto& j = jobs[i];
            std::uint16_t* dst = x_host.data() + x_off[i];
            for (std::size_t k = 0; k < j.in_dim; ++k) {
                dst[k] = f32_to_fp16_bits(j.x[k]);
            }
        }

        auto& q = get_sycl_queue();
        q.memcpy(x_dev.data(), x_host.data(), x_pad * sizeof(std::uint16_t));
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            const auto& j = jobs[i];
            const auto* xp = static_cast<const std::uint16_t*>(x_dev.data()) + x_off[i];
            auto* yp = static_cast<float*>(y_dev.data()) + y_off[i];
            kernel_linear_q4_f16_f32(
                xp,
                static_cast<const std::uint32_t*>(ws[i]->packed.data()),
                static_cast<const std::uint16_t*>(ws[i]->scales.data()),
                nullptr, yp, 1, ws[i]->cols, ws[i]->rows);
        }
        q.memcpy(y_host.data(), y_dev.data(), y_pad * sizeof(float)).wait();

        for (std::size_t i = 0; i < jobs.size(); ++i) {
            std::memcpy(jobs[i].y, y_host.data() + y_off[i], jobs[i].out_dim * sizeof(float));
        }
        return true;
    }
};

Qwen4GpuBackend::Qwen4GpuBackend() : impl_(std::make_unique<Impl>()) {}
Qwen4GpuBackend::~Qwen4GpuBackend() = default;

bool Qwen4GpuBackend::init(const Model* model, std::size_t expert_cache_mb, bool verbose) {
    if (!model || !model->is_qwen4()) return false;
    impl_->model = model;
    impl_->verbose = verbose;
    if (const char* env = std::getenv("BATTLEMAGE_EXPERT_CACHE_MB")) {
        const long v = std::atol(env);
        if (v > 0) expert_cache_mb = static_cast<std::size_t>(v);
    }
    impl_->expert_budget = expert_cache_mb * 1024ull * 1024ull;
    impl_->resident.clear();
    impl_->experts.clear();
    impl_->expert_lru.clear();
    impl_->expert_bytes = 0;
    impl_->resident_total = 0;

    const Qwen4Config& cfg = model->qwen4_config();
    std::vector<std::string> names;
    names.push_back("output.weight");
    names.push_back("output_hc_down.weight");
    names.push_back("output_hc_up.weight");
    for (int il = 0; il < static_cast<int>(cfg.n_layers); ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        names.push_back(p + "hc_attn_down_inject.weight");
        names.push_back(p + "hc_attn_up.weight");
        names.push_back(p + "hc_ffn_down_inject.weight");
        names.push_back(p + "hc_ffn_up.weight");
        names.push_back(p + "ffn_gate_inp.weight");
        names.push_back(p + "ffn_gate_shexp.weight");
        names.push_back(p + "ffn_up_shexp.weight");
        names.push_back(p + "ffn_down_shexp.weight");
        const bool recr = il < static_cast<int>(cfg.is_recurrent.size()) && cfg.is_recurrent[static_cast<std::size_t>(il)] != 0;
        if (recr) {
            names.push_back(p + "attn_qkv_gate.weight");
            names.push_back(p + "ssm_beta_alpha.weight");
            names.push_back(p + "ssm_out.weight");
        } else {
            names.push_back(p + "attn_q.weight");
            names.push_back(p + "attn_k.weight");
            names.push_back(p + "attn_v.weight");
            names.push_back(p + "attn_output.weight");
            if (cfg.indexer_n_head > 0) {
                names.push_back(p + "indexer.k_proj.weight");
                names.push_back(p + "indexer.q_proj.weight");
            }
        }
        for (std::int64_t pl : cfg.ple_layers) {
            if (pl == il) {
                names.push_back(p + "ple_key.weight");
                names.push_back(p + "ple_value.weight");
            }
        }
    }

    for (const auto& n : names) {
        if (!model->has_tensor(n)) continue;
        ResidentW rw;
        if (!build_resident_from_tensor(model, n, rw, verbose)) continue;
        impl_->resident_total += rw.bytes();
        impl_->resident.emplace(n, std::move(rw));
    }
    if (verbose) {
        std::cout << "Qwen4GpuBackend: resident " << impl_->resident.size() << " tensors, "
                  << (impl_->resident_total / (1024.0 * 1024.0)) << " MiB VRAM; expert LRU budget "
                  << (impl_->expert_budget / (1024.0 * 1024.0)) << " MiB\n";
    }
    return !impl_->resident.empty();
}

bool Qwen4GpuBackend::has_weight(const std::string& name) const {
    return impl_->resident.find(name) != impl_->resident.end();
}

bool Qwen4GpuBackend::run_batch(const std::vector<Qwen4LinearJob>& jobs) {
    return impl_->run_batch(impl_->model, jobs);
}

void Qwen4GpuBackend::prefetch_experts(const std::vector<std::tuple<int,int,int>>& items) {
    impl_->prefetch_experts(impl_->model, items);
}

bool Qwen4GpuBackend::expert_ffn_layer(int il, const std::vector<int>& experts,
                                       const std::vector<float>& weights, const float* x,
                                       float* acc_out, int embd, int n_ff) {
    auto* impl = impl_.get();
    const std::size_t n = experts.size();
    std::fill(acc_out, acc_out + embd, 0.0f);

    std::vector<int> gpu_idx, cpu_idx;
    std::vector<const ResidentW*> wg(n, nullptr), wu(n, nullptr), wd(n, nullptr);
    for (std::size_t i = 0; i < n; ++i) {
        const int ex = experts[i];
        bool all_cached = true;
        int kinds_hit = 0;
        for (int k = 0; k < 3; ++k) {
            auto it = impl->experts.find(expert_key(il, ex, k));
            if (it != impl->experts.end()) {
                ++kinds_hit;
            } else {
                all_cached = false;
            }
        }
        if (all_cached) {
            gpu_idx.push_back(static_cast<int>(i));
            wg[i] = &impl->experts.at(expert_key(il, ex, 0)).w;
            wu[i] = &impl->experts.at(expert_key(il, ex, 1)).w;
            wd[i] = &impl->experts.at(expert_key(il, ex, 2)).w;
            for (int k = 0; k < 3; ++k) {
                auto& e = impl->experts.at(expert_key(il, ex, k));
                impl->expert_lru.erase(e.lru_it);
                impl->expert_lru.push_back(expert_key(il, ex, k));
                e.lru_it = std::prev(impl->expert_lru.end());
            }
            impl->hits += 3;
        } else {
            cpu_idx.push_back(static_cast<int>(i));
            // Promote to VRAM only after being seen a 2nd time (hot experts), to avoid
            // paying transcode+upload on one-off experts that would be faster on AVX2 CPU.
            const int seen = ++impl->expert_seen[Impl::exp_seen_key(il, ex)];
            const std::size_t per_expert_bytes = 3 * 600 * 1024; // ~1.77 MB budget per expert
            if (seen >= 2 && impl->expert_bytes + per_expert_bytes < impl->expert_budget) {
                bool loaded_ok = true;
                for (int k = 0; k < 3; ++k) {
                    if (impl->experts.find(expert_key(il, ex, k)) == impl->experts.end()) {
                        const ResidentW* dummy = nullptr;
                        if (!impl->get_or_load_expert(impl->model, il, ex, k, dummy)) {
                            loaded_ok = false;
                            break;
                        }
                    }
                }
                if (loaded_ok && impl->has_all_slices(il, ex)) {
                    gpu_idx.push_back(static_cast<int>(i));
                    wg[i] = &impl->experts.at(expert_key(il, ex, 0)).w;
                    wu[i] = &impl->experts.at(expert_key(il, ex, 1)).w;
                    wd[i] = &impl->experts.at(expert_key(il, ex, 2)).w;
                    cpu_idx.pop_back();
                } else {
                    impl->misses += 3;
                }
            } else {
                impl->misses += 3;
            }
        }
    }

    // CPU fused path for uncached experts (raw GGUF -> quantized GEMV, parallel)
    if (!cpu_idx.empty()) {
        std::vector<int> c_ex;
        std::vector<float> c_w;
        for (int i : cpu_idx) {
            c_ex.push_back(experts[static_cast<std::size_t>(i)]);
            c_w.push_back(weights[static_cast<std::size_t>(i)]);
        }
        if (!impl->run_expert_layer_cpu(impl->model, il, c_ex, c_w, x, acc_out, embd, n_ff)) {
            std::cerr << "Qwen4GpuBackend: cpu expert path failed at L" << il << "\n";
            return false;
        }
    }

    // GPU batched path for cached experts
    if (!gpu_idx.empty()) {
        const std::size_t gn = gpu_idx.size();
        const std::size_t nff = static_cast<std::size_t>(n_ff);
        std::vector<std::vector<float>> gates(gn, std::vector<float>(nff));
        std::vector<std::vector<float>> ups(gn, std::vector<float>(nff));
        std::vector<std::vector<float>> acts(gn, std::vector<float>(nff));
        std::vector<std::vector<float>> downs(gn, std::vector<float>(static_cast<std::size_t>(embd)));

        std::vector<Qwen4LinearJob> gu_jobs;
        gu_jobs.reserve(gn * 2);
        for (std::size_t j = 0; j < gn; ++j) {
            const std::size_t i = static_cast<std::size_t>(gpu_idx[j]);
            Qwen4LinearJob jg;
            jg.layer = il; jg.expert = experts[i]; jg.kind = 0; jg.x = x;
            jg.in_dim = static_cast<std::size_t>(embd); jg.out_dim = nff; jg.y = gates[j].data();
            Qwen4LinearJob ju = jg; ju.kind = 1; ju.y = ups[j].data();
            gu_jobs.push_back(std::move(jg));
            gu_jobs.push_back(std::move(ju));
        }
        if (!impl->run_batch(impl->model, gu_jobs)) return false;
        for (std::size_t j = 0; j < gn; ++j) {
            for (std::size_t d = 0; d < nff; ++d) {
                const float g = gates[j][d];
                acts[j][d] = (g / (1.0f + std::exp(-g))) * ups[j][d];
            }
        }
        std::vector<Qwen4LinearJob> d_jobs;
        d_jobs.reserve(gn);
        for (std::size_t j = 0; j < gn; ++j) {
            const std::size_t i = static_cast<std::size_t>(gpu_idx[j]);
            Qwen4LinearJob jd;
            jd.layer = il; jd.expert = experts[i]; jd.kind = 2; jd.x = acts[j].data();
            jd.in_dim = nff; jd.out_dim = static_cast<std::size_t>(embd); jd.y = downs[j].data();
            d_jobs.push_back(std::move(jd));
        }
        if (!impl->run_batch(impl->model, d_jobs)) return false;
        for (std::size_t j = 0; j < gn; ++j) {
            const std::size_t i = static_cast<std::size_t>(gpu_idx[j]);
            const float w = weights[i];
            for (int d = 0; d < embd; ++d) {
                acc_out[d] += w * downs[j][static_cast<std::size_t>(d)];
            }
        }
    }
    return true;
}

std::size_t Qwen4GpuBackend::resident_bytes() const { return impl_->resident_total; }
std::size_t Qwen4GpuBackend::expert_cache_bytes() const { return impl_->expert_bytes; }
std::size_t Qwen4GpuBackend::expert_misses() const { return impl_->misses; }
std::size_t Qwen4GpuBackend::expert_hits() const { return impl_->hits; }

} // namespace battlemage
#endif // BATTLEMAGE_USE_SYCL
