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
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <list>
#include <map>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace battlemage {

namespace {

struct ResidentW {
    std::size_t rows = 0;
    std::size_t cols = 0;
    Buffer packed;   // [rows * (cols/32) * 4] uint32 BMG-Q4
    Buffer scales;   // [rows * (cols/32)] uint16 fp16
    std::size_t bytes() const { return packed.size() + scales.size(); }
};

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

// Lightweight persistent thread pool for expert micro-batching.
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
        }
        cv_.notify_all();
        for (auto& t : workers_) if (t.joinable()) t.join();
    }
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

bool is_kquant(GGMLType t) {
    return t == GGMLType::Q4_K || t == GGMLType::Q5_K ||
           t == GGMLType::Q6_K || t == GGMLType::IQ4_XS;
}

// Adaptive host RAM slice cache budget based on currently available system RAM.
std::size_t default_ram_budget() {
    std::size_t avail_mb = 4096;
#ifdef _WIN32
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st) && st.ullAvailPhys > (3ull << 30)) {
        avail_mb = static_cast<std::size_t>((st.ullAvailPhys - (3ull << 30)) >> 20);
    }
#else
    avail_mb = 6144;
#endif
    // Cap at 10 GiB, floor at 1 GiB.
    avail_mb = std::min<std::size_t>(avail_mb, 10240);
    avail_mb = std::max<std::size_t>(avail_mb, 1024);
    return avail_mb << 20;
}

// Read/write LocalMaxxer-compatible expert-usage.bin [u32 n_layer][u32 n_expert][f32 counts...].
bool read_usage_file(const std::string& path, int nl, int ne, std::vector<float>& out) {
    if (path.empty()) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::uint32_t hdr[2] = {0, 0};
    if (!f.read(reinterpret_cast<char*>(hdr), 8)) return false;
    if (hdr[0] != static_cast<std::uint32_t>(nl) || hdr[1] != static_cast<std::uint32_t>(ne)) return false;
    const std::size_t n = static_cast<std::size_t>(nl) * static_cast<std::size_t>(ne);
    std::vector<float> v(n);
    if (!f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)))) return false;
    for (float x : v) {
        if (!std::isfinite(x) || x < 0.0f) return false;
    }
    out = std::move(v);
    return true;
}

void write_usage_file(const std::string& path, int nl, int ne, const std::vector<float>& v) {
    if (path.empty() || v.size() != static_cast<std::size_t>(nl) * static_cast<std::size_t>(ne)) return;
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return;
        const std::uint32_t hdr[2] = {static_cast<std::uint32_t>(nl), static_cast<std::uint32_t>(ne)};
        f.write(reinterpret_cast<const char*>(hdr), 8);
        f.write(reinterpret_cast<const char*>(v.data()),
                static_cast<std::streamsize>(v.size() * sizeof(float)));
        if (!f) return;
    }
    std::remove(path.c_str());
    std::rename(tmp.c_str(), path.c_str());
}

} // namespace

struct Qwen4GpuBackend::Impl {
    const Model* model = nullptr;
    bool verbose = true;

    // Non-expert resident weights (BMG-Q4)
    std::unordered_map<std::string, ResidentW> resident;
    std::size_t resident_total = 0;

    // ---- Per-layer BMG-Q4 VRAM expert slot pools ----
    // Each slot holds one expert: gate[B, ffn, embd], up[B, ffn, embd], down[B, embd, ffn],
    // each stored as BMG-Q4 (packed uint32 + fp16 scales, group-32).
    struct LayerSlots {
        std::size_t g_rows = 0, g_cols = 0, g_bytes = 0, g_packed_bytes = 0, g_scales_bytes = 0, g_off = 0;
        std::size_t u_rows = 0, u_cols = 0, u_bytes = 0, u_packed_bytes = 0, u_scales_bytes = 0, u_off = 0;
        std::size_t d_rows = 0, d_cols = 0, d_bytes = 0, d_packed_bytes = 0, d_scales_bytes = 0, d_off = 0;
        std::size_t slot_size = 0;
        std::uint64_t base_off = 0;
        int n_slots = 0;
        std::vector<int> owner;       // [n_slots] expert index or -1
        std::vector<int> expert_slot; // [n_experts] slot or -1
    };
    std::vector<LayerSlots> layer_slots;
    std::unique_ptr<Buffer> raw_arena;   // now BMG-Q4 expert arena
    std::size_t raw_arena_size = 0;
    std::size_t raw_arena_used = 0;
    std::size_t raw_resident_experts = 0;
    std::size_t expert_budget = 8704ull * 1024ull * 1024ull;
    int n_layers = 0;
    int n_experts = 0;
    // Source GGUF quant types/geometry for transcoding + CPU-miss fallback (per layer).
    struct LayerSrcTypes {
        GGMLType g, u, d;
        std::size_t g_rows = 0, g_cols = 0, g_row_bytes = 0;
        std::size_t u_rows = 0, u_cols = 0, u_row_bytes = 0;
        std::size_t d_rows = 0, d_cols = 0, d_row_bytes = 0;
    };
    std::vector<LayerSrcTypes> layer_src_types;

    // Usage statistics (persisted across sessions, LocalMaxxer compatible)
    std::vector<float> usage; // [n_layers * n_experts]
    std::string usage_path;

    std::size_t hits = 0, misses = 0;
    std::size_t cpu_batches = 0, gpu_batches = 0, promotes = 0, swaps = 0;
    std::size_t gpu_experts_launched = 0;
    double gpu_trace_ms = 0.0;
    double t_gdn_h2d_ms = 0.0, t_gdn_kernel_ms = 0.0;
    double batch_ms_acc = 0.0, moe_ms_acc = 0.0;
    std::size_t batch_calls_acc = 0, moe_syncs_acc = 0;
    double t_promote_ms = 0.0, t_cpu_load_ms = 0.0, t_cpu_comp_ms = 0.0, t_gpu_launch_ms = 0.0,
           t_gpu_sync_ms = 0.0, t_misc_ms = 0.0;
    std::size_t cpu_miss_experts = 0, promoted_this_tok = 0;
    std::size_t layer_hits_last = 0, layer_misses_last = 0;
    double layer_ms_last = 0.0;
    std::size_t total_sync_calls = 0;

    // ---- Host RAM raw-slice cache (for CPU misses) ----
    struct RamEntry {
        std::shared_ptr<std::uint8_t[]> data;
        std::size_t size = 0;
        std::list<std::uint64_t>::iterator lru_it;
    };
    std::unordered_map<std::uint64_t, RamEntry> ram_cache;
    std::list<std::uint64_t> ram_lru;
    std::size_t ram_bytes = 0;
    std::size_t ram_budget = 6ull * 1024ull * 1024ull * 1024ull;
    std::size_t ram_hits = 0, ram_misses = 0;

    // GPU GDN recurrent states: one Buffer per layer (lazily allocated on first GDN layer use).
    std::vector<std::unique_ptr<Buffer>> gdn_states;
    std::vector<std::unique_ptr<Buffer>> gdn_conv_hist; // [d_conv-1, conv_channels] per layer
    Buffer gdn_in_dev;   // staging for qn+kn+v+z+gate+beta+norm
    Buffer gdn_out_dev;  // staging for state-update output (n_v*S floats)
    Buffer gdn_norm_f16; // fp16 normed activation for ssm_out
    Buffer gdn_final_out;// fp32 ssm_out output (embd floats)
    std::size_t gdn_in_cap = 0, gdn_out_cap = 0, gdn_norm_cap = 0, gdn_final_cap = 0;
    // Fused GDN layer staging:
    Buffer gdn_qkvz_dev, gdn_ba_dev, gdn_qn_dev, gdn_kn_dev, gdn_vc_dev, gdn_beta_dev,
           gdn_gate_dev, gdn_w_dev;
    std::size_t gdn_qkvz_cap = 0, gdn_ba_cap = 0, gdn_head_cap = 0, gdn_w_cap = 0;
    std::vector<float> gdn_pack_host;
    // Cached per-layer constant GDN weights on device: [conv_w, dt, a, ssm_norm].
    struct GdnStatic { std::unique_ptr<Buffer> buf; std::size_t floats = 0; };
    std::vector<GdnStatic> gdn_static;

    // GPU QSA KV caches (fp32) per layer and staging buffers.
    struct QsaLayer {
        std::unique_ptr<Buffer> k, v;
        std::size_t cap_tok = 0;
    };
    std::vector<QsaLayer> qsa_layers;
    Buffer qsa_in_dev, qsa_mask_dev, qsa_out_dev;
    std::size_t qsa_in_cap = 0, qsa_mask_cap = 0, qsa_out_cap = 0;
    std::size_t qsa_max_tok = 0;

    // HC merged-mix staging buffers (reused across layers).
    Buffer hc_res_dev, hc_x_f16, hc_x_f32, hc_down_out, hc_lo_f16, hc_inject, hc_gate_out, hc_mixed;
    std::size_t hc_cap_hc = 0, hc_cap_embd = 0, hc_cap_lr = 0, hc_cap_total = 0;
    std::vector<float> hc_inject_host, hc_mixed_host;
    // Cached device copies of host-side w_norm vectors per prefix (hc_attn_/hc_ffn_/output_hc_).
    std::unordered_map<std::string, std::unique_ptr<Buffer>> hc_norm_dev;
    // Cached resolved pointers for HC up/down ResidentW per prefix (avoid map lookups each call).
    struct HcWeights { const ResidentW* down = nullptr; const ResidentW* up = nullptr; };
    std::unordered_map<std::string, HcWeights> hc_cache;

    // Fused MoE layer staging buffers.
    struct MoeStatic {
        const ResidentW* router = nullptr;
        const ResidentW* sh_gate = nullptr;
        const ResidentW* sh_up = nullptr;
        const ResidentW* sh_down = nullptr;
        const ResidentW* rot = nullptr; // unused placeholder
        std::unique_ptr<Buffer> gate_inp_shexp_dev;
        bool resolved = false;
    };
    std::vector<MoeStatic> moe_static;
    Buffer moe_cur_f16, moe_router_dev, moe_router_host_buf, moe_sh_gate_dev, moe_sh_up_dev,
           moe_sh_act_f16, moe_sh_down_dev, moe_routed_dev, moe_out_dev, moe_share_dev,
           moe_gate_shexp_bias_dev;
    std::size_t moe_sh_cap = 0, moe_router_cap = 0;
    std::vector<float> moe_router_host, moe_out_host;
    std::vector<std::uint32_t> moe_desc_host; // persistent staging for async desc upload
    std::vector<float> moe_gate_shexp_cache;  // unused
    // Cache of ffn_gate_inp_shexp vectors per layer (embd floats each).
    std::vector<std::vector<float>> sh_gate_inp_vec;

    std::unique_ptr<ExpertPool> pool;

    // GPU staging
    Buffer x_dev_f16;
    Buffer y_dev_f32;
    Buffer desc_dev;
    std::vector<std::uint16_t> x_host_f16;
    std::vector<float> y_host_f32;

    static std::uint64_t ram_key(int il, int ex, int kind) {
        return (static_cast<std::uint64_t>(il) << 24) |
               (static_cast<std::uint64_t>(ex) << 2) |
               static_cast<std::uint64_t>(kind);
    }

    void ensure_gpu_staging(std::size_t embd, std::size_t max_experts) {
        if (x_dev_f16.size() < embd * sizeof(std::uint16_t)) {
            x_dev_f16 = Buffer(embd * sizeof(std::uint16_t));
            x_host_f16.resize(embd);
        }
        if (y_dev_f32.size() < embd * sizeof(float)) {
            y_dev_f32 = Buffer(embd * sizeof(float));
            y_host_f32.resize(embd);
        }
        const std::size_t desc_bytes = max_experts * 16 * sizeof(std::uint32_t);
        if (desc_dev.size() < desc_bytes) {
            desc_dev = Buffer(desc_bytes);
        }
    }

    // Loader for raw slice: tries RAM cache, then mmap copy into RAM cache.
    // If cache_in_ram is false, returns the mmap pointer directly (for VRAM warm-fill).
    const std::uint8_t* get_ram_slice(const std::string& tname, int il, int ex, int kind,
                                      std::uint64_t off, std::size_t len,
                                      std::shared_ptr<std::uint8_t[]>* hold,
                                      bool cache_in_ram = true) {
        if (hold) hold->reset();
        if (!cache_in_ram) {
            if (const std::uint8_t* p = model->tensor_raw_ptr(tname, off, len)) return p;
            return nullptr;
        }
        const std::uint64_t key = ram_key(il, ex, kind);
        auto it = ram_cache.find(key);
        if (it != ram_cache.end()) {
            ram_lru.erase(it->second.lru_it);
            ram_lru.push_back(key);
            it->second.lru_it = std::prev(ram_lru.end());
            ++ram_hits;
            if (hold) *hold = it->second.data;
            return it->second.data.get();
        }
        ++ram_misses;
        if (len <= ram_budget) {
            while (ram_bytes + len > ram_budget && !ram_lru.empty()) {
                const std::uint64_t old = ram_lru.front();
                ram_lru.pop_front();
                auto oit = ram_cache.find(old);
                if (oit != ram_cache.end()) {
                    ram_bytes -= oit->second.size;
                    ram_cache.erase(oit);
                }
            }
            auto buf = std::shared_ptr<std::uint8_t[]>(new std::uint8_t[len]);
            if (const std::uint8_t* p = model->tensor_raw_ptr(tname, off, len)) {
                std::memcpy(buf.get(), p, len);
            } else {
                std::vector<std::uint8_t> tmp;
                if (!model->load_tensor_raw_range(tname, off, len, tmp)) return nullptr;
                std::memcpy(buf.get(), tmp.data(), len);
            }
            const std::uint8_t* ptr = buf.get();
            ram_lru.push_back(key);
            RamEntry e;
            e.data = buf;
            e.size = len;
            e.lru_it = std::prev(ram_lru.end());
            ram_bytes += len;
            ram_cache.emplace(key, std::move(e));
            if (hold) *hold = std::move(buf);
            return ptr;
        }
        return model->tensor_raw_ptr(tname, off, len);
    }

    // Parallel variant: transcodes the 3 matrices of one expert concurrently (used by promoter thread).
    bool transcode_expert_host_parallel(int il, int ex, std::uint8_t* dst_host) {
        const LayerSlots& L = layer_slots[static_cast<std::size_t>(il)];
        const LayerSrcTypes& st = layer_src_types[static_cast<std::size_t>(il)];
        auto raw_geom = [](GGMLType ty, std::size_t rows, std::size_t cols,
                           std::size_t& bytes) -> bool {
            const std::size_t bs = GGUFReader::ggml_type_block_size(ty);
            const std::size_t bb = GGUFReader::ggml_type_block_bytes(ty);
            if (bs == 0 || (cols % bs) != 0) return false;
            bytes = rows * (cols / bs) * bb;
            return true;
        };
        std::size_t raw_sz[3];
        raw_geom(st.g, L.g_rows, L.g_cols, raw_sz[0]);
        raw_geom(st.u, L.u_rows, L.u_cols, raw_sz[1]);
        raw_geom(st.d, L.d_rows, L.d_cols, raw_sz[2]);
        const GGMLType types[3] = {st.g, st.u, st.d};
        const std::size_t rows[3] = {L.g_rows, L.u_rows, L.d_rows};
        const std::size_t cols[3] = {L.g_cols, L.u_cols, L.d_cols};
        const std::uint64_t dst_off[3] = {L.g_off, L.u_off, L.d_off};
        const std::uint64_t dst_pb[3] = {L.g_packed_bytes, L.u_packed_bytes, L.d_packed_bytes};
        const std::string tnames[3] = {
            expert_tensor_name(il, 0), expert_tensor_name(il, 1), expert_tensor_name(il, 2)
        };
        const std::uint8_t* rawp[3];
        for (int k = 0; k < 3; ++k) {
            rawp[k] = model->tensor_raw_ptr(tnames[k], static_cast<std::uint64_t>(ex) * raw_sz[k], raw_sz[k]);
            if (!rawp[k]) return false;
        }
        std::memset(dst_host, 0, L.slot_size);
        std::atomic<int> failed{0};
        if (promo_pool) {
            promo_pool->parallel_for(3, [&](std::size_t k) {
                transcode_gguf_to_bmg_q4(
                    types[k], rawp[k], rows[k], cols[k],
                    reinterpret_cast<std::uint32_t*>(dst_host + dst_off[k]),
                    reinterpret_cast<std::uint16_t*>(dst_host + dst_off[k] + dst_pb[k]));
            });
        } else {
            for (int k = 0; k < 3; ++k) {
                transcode_gguf_to_bmg_q4(
                    types[k], rawp[k], rows[k], cols[k],
                    reinterpret_cast<std::uint32_t*>(dst_host + dst_off[k]),
                    reinterpret_cast<std::uint16_t*>(dst_host + dst_off[k] + dst_pb[k]));
            }
        }
        (void)failed;
        return true;
    }

    // Transcode one expert's 3 GGUF quant slices to BMG-Q4 into `dst_host` (L.slot_size bytes).
    // Thread-safe (reads only immutable model metadata + ram_cache under external serialization;
    // callers pre-load raw slices or pass cache_ram=false for mmap reads).
    bool transcode_expert_host(int il, int ex, std::uint8_t* dst_host, bool cache_ram) {
        const LayerSlots& L = layer_slots[static_cast<std::size_t>(il)];
        const LayerSrcTypes& st = layer_src_types[static_cast<std::size_t>(il)];
        auto raw_geom = [](GGMLType ty, std::size_t rows, std::size_t cols,
                           std::size_t& row_bytes, std::size_t& bytes) -> bool {
            const std::size_t bs = GGUFReader::ggml_type_block_size(ty);
            const std::size_t bb = GGUFReader::ggml_type_block_bytes(ty);
            if (bs == 0 || (cols % bs) != 0) return false;
            row_bytes = (cols / bs) * bb;
            bytes = rows * row_bytes;
            return true;
        };
        std::size_t raw_rb[3], raw_sz[3];
        raw_geom(st.g, L.g_rows, L.g_cols, raw_rb[0], raw_sz[0]);
        raw_geom(st.u, L.u_rows, L.u_cols, raw_rb[1], raw_sz[1]);
        raw_geom(st.d, L.d_rows, L.d_cols, raw_rb[2], raw_sz[2]);
        struct Part {
            int kind;
            GGMLType src_type;
            std::size_t rows, cols, raw_bytes;
            std::uint64_t dst_off, dst_packed_bytes;
        };
        const Part parts[3] = {
            {0, st.g, L.g_rows, L.g_cols, raw_sz[0], L.g_off, L.g_packed_bytes},
            {1, st.u, L.u_rows, L.u_cols, raw_sz[1], L.u_off, L.u_packed_bytes},
            {2, st.d, L.d_rows, L.d_cols, raw_sz[2], L.d_off, L.d_packed_bytes},
        };
        const std::string tnames[3] = {
            expert_tensor_name(il, 0), expert_tensor_name(il, 1), expert_tensor_name(il, 2)
        };
        const std::uint8_t* rawp[3] = {nullptr, nullptr, nullptr};
        std::shared_ptr<std::uint8_t[]> holds[3];
        for (int k = 0; k < 3; ++k) {
            const std::uint64_t src_off = static_cast<std::uint64_t>(ex) * raw_sz[k];
            if (cache_ram) {
                rawp[k] = get_ram_slice(tnames[k], il, ex, k, src_off, raw_sz[k], &holds[k], true);
            } else {
                rawp[k] = model->tensor_raw_ptr(tnames[k], src_off, raw_sz[k]);
                if (!rawp[k]) rawp[k] = get_ram_slice(tnames[k], il, ex, k, src_off, raw_sz[k], &holds[k], true);
            }
            if (!rawp[k]) return false;
        }
        std::memset(dst_host, 0, L.slot_size);
        for (int k = 0; k < 3; ++k) {
            transcode_gguf_to_bmg_q4(
                parts[k].src_type, rawp[k], parts[k].rows, parts[k].cols,
                reinterpret_cast<std::uint32_t*>(dst_host + parts[k].dst_off),
                reinterpret_cast<std::uint16_t*>(dst_host + parts[k].dst_off + parts[k].dst_packed_bytes));
        }
        return true;
    }

    // Transcode one expert's 3 GGUF quant slices to BMG-Q4 and copy into slot `slot` of layer `il`.
    bool copy_expert_to_slot(int il, int ex, int slot, bool cache_ram) {
        LayerSlots& L = layer_slots[static_cast<std::size_t>(il)];
        const std::uint64_t slot_base = L.base_off + static_cast<std::uint64_t>(slot) * L.slot_size;
        auto& q = get_sycl_queue();
        std::uint8_t* arena = static_cast<std::uint8_t*>(raw_arena->data());
        std::vector<std::uint8_t> host(L.slot_size);
        if (!transcode_expert_host(il, ex, host.data(), cache_ram)) return false;
        q.memcpy(arena + slot_base, host.data(), L.slot_size).wait();
        return true;
    }

    bool is_expert_resident(int il, int ex) const {
        if (il < 0 || il >= n_layers || ex < 0 || ex >= n_experts) return false;
        const LayerSlots& L = layer_slots[static_cast<std::size_t>(il)];
        return L.expert_slot[static_cast<std::size_t>(ex)] >= 0;
    }

    // Background promoter: transcodes missing experts to BMG-Q4 and uploads them to free slots
    // without blocking the token loop. Main thread only pushes request keys; GPU upload happens
    // on the main thread (slot allocation + memcpy) after the background transcode completes.
    struct PromoReq {
        int il;
        int ex;
        float count;
        std::vector<std::uint8_t> packed;
        bool ready = false;
        bool failed = false;
    };
    std::mutex promo_mu;
    std::condition_variable promo_cv;
    std::deque<PromoReq*> promo_queue;
    std::vector<std::unique_ptr<PromoReq>> promo_storage;
    std::thread promo_thread;
    std::atomic<bool> promo_stop{false};
    std::atomic<int> promo_pending{0};
    std::unique_ptr<ExpertPool> promo_pool;
    std::vector<std::uint8_t> promo_inflight; // main-thread only

    void start_promoter() {
        promo_stop.store(false);
        promo_thread = std::thread([this] { promoter_loop(); });
    }
    void stop_promoter() {
        promo_stop.store(true);
        promo_cv.notify_all();
        if (promo_thread.joinable()) promo_thread.join();
    }
    void promoter_loop() {
        promo_pool = std::make_unique<ExpertPool>(2);
        for (;;) {
            PromoReq* req = nullptr;
            {
                std::unique_lock<std::mutex> lk(promo_mu);
                promo_cv.wait(lk, [&] { return promo_stop.load() || !promo_queue.empty(); });
                if (promo_stop.load() && promo_queue.empty()) break;
                req = promo_queue.front();
                promo_queue.pop_front();
            }
            PromoReq r;
            r.il = req->il;
            r.ex = req->ex;
            {
                const LayerSlots& L = layer_slots[static_cast<std::size_t>(r.il)];
                r.packed.resize(L.slot_size);
            }
            r.failed = !transcode_expert_host(r.il, r.ex, r.packed.data(), false);
            r.ready = !r.failed;
            {
                std::lock_guard<std::mutex> lk(promo_mu);
                *req = std::move(r);
            }
            --promo_pending;
        }
        promo_pool.reset();
    }
    // Called on main thread: promote any finished background transcodes into VRAM slots.
    void poll_promotions() {
        if (promo_pending.load() <= 0 && promo_storage.empty()) return;
        std::lock_guard<std::mutex> lk(promo_mu);
        for (auto& up : promo_storage) {
            PromoReq& r = *up;
            if (!r.ready) continue;
            r.ready = false;
            if (r.failed) continue;
            LayerSlots& L = layer_slots[static_cast<std::size_t>(r.il)];
            if (L.expert_slot[static_cast<std::size_t>(r.ex)] >= 0) continue;
            int slot = -1;
            for (int s = 0; s < L.n_slots; ++s) {
                if (L.owner[static_cast<std::size_t>(s)] < 0) { slot = s; break; }
            }
            if (slot < 0) {
                // Replace lowest-usage resident if the new expert is clearly hotter.
                int min_s = -1;
                float min_c = 1e30f;
                for (int s = 0; s < L.n_slots; ++s) {
                    const int e_old = L.owner[static_cast<std::size_t>(s)];
                    const float c = usage[static_cast<std::size_t>(r.il) * static_cast<std::size_t>(n_experts) +
                                          static_cast<std::size_t>(e_old)];
                    if (c < min_c) { min_c = c; min_s = s; }
                }
                if (min_s < 0) continue;
                const int old_e = L.owner[static_cast<std::size_t>(min_s)];
                if (old_e >= 0) L.expert_slot[static_cast<std::size_t>(old_e)] = -1;
                L.owner[static_cast<std::size_t>(min_s)] = -1;
                ++swaps;
                slot = min_s;
            }
            const std::uint64_t slot_base = L.base_off + static_cast<std::uint64_t>(slot) * L.slot_size;
            auto* arena = static_cast<std::uint8_t*>(raw_arena->data());
            get_sycl_queue().memcpy(arena + slot_base, r.packed.data(), L.slot_size);
            L.owner[static_cast<std::size_t>(slot)] = r.ex;
            L.expert_slot[static_cast<std::size_t>(r.ex)] = slot;
            ++raw_resident_experts;
            ++promotes;
        }
    }
    // Queue an expert for background transcoding (dedup per (il, ex) via promo_inflight).
    void enqueue_promotion(int il, int ex, float count) {
        const std::size_t idx = static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts) +
                                static_cast<std::size_t>(ex);
        if (promo_inflight.empty()) promo_inflight.assign(
            static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(n_experts), 0);
        if (promo_inflight[idx] != 0) return;
        promo_inflight[idx] = 1;
        auto req = std::make_unique<PromoReq>();
        req->il = il;
        req->ex = ex;
        req->count = count;
        PromoReq* p = req.get();
        promo_storage.push_back(std::move(req));
        ++promo_pending;
        {
            std::lock_guard<std::mutex> lk(promo_mu);
            promo_queue.push_back(p);
        }
        promo_cv.notify_one();
    }

    // Try to make expert resident: use free slot, or replace lowest-usage resident if clearly hotter.
    bool try_promote_expert(int il, int ex, float count) {
        LayerSlots& L = layer_slots[static_cast<std::size_t>(il)];
        if (L.expert_slot[static_cast<std::size_t>(ex)] >= 0) return true;
        if (L.n_slots <= 0 || !raw_arena) return false;
        int slot = -1;
        for (int s = 0; s < L.n_slots; ++s) {
            if (L.owner[static_cast<std::size_t>(s)] < 0) { slot = s; break; }
        }
        if (slot < 0) {
            int min_s = -1;
            float min_c = 1e30f;
            for (int s = 0; s < L.n_slots; ++s) {
                const int e_old = L.owner[static_cast<std::size_t>(s)];
                const float c = usage[static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts) +
                                      static_cast<std::size_t>(e_old)];
                if (c < min_c) { min_c = c; min_s = s; }
            }
            if (min_s < 0) return false;
            if (count <= min_c * 1.15f + 0.5f) return false;
            const int old_e = L.owner[static_cast<std::size_t>(min_s)];
            L.expert_slot[static_cast<std::size_t>(old_e)] = -1;
            L.owner[static_cast<std::size_t>(min_s)] = -1;
            ++swaps;
            slot = min_s;
        }
        if (!copy_expert_to_slot(il, ex, slot, true)) return false;
        L.owner[static_cast<std::size_t>(slot)] = ex;
        L.expert_slot[static_cast<std::size_t>(ex)] = slot;
        ++raw_resident_experts;
        ++promotes;
        return true;
    }

    // CPU fused micro-batch for uncached experts: Q8_K activation quantized once, shared across
    // all rows/experts; parallel over (expert x row-chunk) and (out-row-chunk x experts).
    bool run_cpu_microbatch(int il, const std::vector<int>& experts_idx,
                            const std::vector<float>& weights, const float* x,
                            float* acc_out, int embd, int n_ff) {
        const std::size_t ne = experts_idx.size();
        if (ne == 0) return true;
        if (!pool) pool = std::make_unique<ExpertPool>(std::max(1u, std::thread::hardware_concurrency()));
        const LayerSlots& L = layer_slots[static_cast<std::size_t>(il)];
        const LayerSrcTypes& ST = layer_src_types[static_cast<std::size_t>(il)];
        const float* urow = usage.data() + static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts);

        struct ExpPtr {
            const std::uint8_t* g = nullptr;
            const std::uint8_t* u = nullptr;
            const std::uint8_t* d = nullptr;
            std::shared_ptr<std::uint8_t[]> hg, hu, hd;
        };
        std::vector<ExpPtr> raw(ne);
        const std::uint64_t ex_src_scale_g = static_cast<std::uint64_t>(ST.g_rows) * ST.g_row_bytes;
        const std::uint64_t ex_src_scale_u = static_cast<std::uint64_t>(ST.u_rows) * ST.u_row_bytes;
        const std::uint64_t ex_src_scale_d = static_cast<std::uint64_t>(ST.d_rows) * ST.d_row_bytes;
        const std::size_t lens_src[3] = {ex_src_scale_g, ex_src_scale_u, ex_src_scale_d};
        const std::uint64_t scale_src[3] = {ex_src_scale_g, ex_src_scale_u, ex_src_scale_d};
        for (std::size_t i = 0; i < ne; ++i) {
            const int ex = experts_idx[i];
            const std::string tnames[3] = {
                expert_tensor_name(il, 0), expert_tensor_name(il, 1), expert_tensor_name(il, 2)
            };
            const std::uint8_t* ptrs[3] = {nullptr, nullptr, nullptr};
            std::shared_ptr<std::uint8_t[]>* holds[3] = {&raw[i].hg, &raw[i].hu, &raw[i].hd};
            // Cache every missed slice in RAM so repeated misses / promotions read from RAM
            // instead of re-faulting the GGUF mmap from NVMe.
            const bool cache_ram = true;
            for (int k = 0; k < 3; ++k) {
                const std::uint64_t off = static_cast<std::uint64_t>(ex) * scale_src[k];
                ptrs[k] = get_ram_slice(tnames[k], il, ex, k, off, lens_src[k], holds[k], cache_ram);
                if (!ptrs[k]) return false;
            }
            raw[i].g = ptrs[0];
            raw[i].u = ptrs[1];
            raw[i].d = ptrs[2];
        }
        (void)urow;

        const bool fast = is_kquant(ST.g) && is_kquant(ST.u) && is_kquant(ST.d) &&
                          (embd % 256) == 0 && (n_ff % 256) == 0;
        if (!fast) {
            // Generic fallback: per-expert gemv_gguf_quant
            std::vector<std::vector<float>> down(ne, std::vector<float>(static_cast<std::size_t>(embd)));
            pool->parallel_for(ne, [&](std::size_t i) {
                std::vector<float> gate(static_cast<std::size_t>(n_ff));
                std::vector<float> up(static_cast<std::size_t>(n_ff));
                std::vector<float> act(static_cast<std::size_t>(n_ff));
                gemv_gguf_quant(ST.g, raw[i].g, static_cast<std::size_t>(n_ff),
                                static_cast<std::size_t>(embd), x, gate.data(), 1);
                gemv_gguf_quant(ST.u, raw[i].u, static_cast<std::size_t>(n_ff),
                                static_cast<std::size_t>(embd), x, up.data(), 1);
                for (int d = 0; d < n_ff; ++d) {
                    const float g = gate[static_cast<std::size_t>(d)];
                    act[static_cast<std::size_t>(d)] =
                        (g / (1.0f + std::exp(-g))) * up[static_cast<std::size_t>(d)];
                }
                gemv_gguf_quant(ST.d, raw[i].d, static_cast<std::size_t>(embd),
                                static_cast<std::size_t>(n_ff), act.data(), down[i].data(), 1);
            });
            for (std::size_t i = 0; i < ne; ++i) {
                const float w = weights[i];
                for (int d = 0; d < embd; ++d) {
                    acc_out[d] += w * down[i][static_cast<std::size_t>(d)];
                }
            }
            return true;
        }

        Q8KVec qx;
        quantize_q8k_vec(x, static_cast<std::size_t>(embd), qx);
        std::vector<float> mid(ne * static_cast<std::size_t>(n_ff));

        constexpr int CH1 = 32;
        const int per1 = (n_ff + CH1 - 1) / CH1;
        pool->parallel_for(ne * static_cast<std::size_t>(per1), [&](std::size_t t) {
            const std::size_t i = t / static_cast<std::size_t>(per1);
            const int r0 = static_cast<int>(t % static_cast<std::size_t>(per1)) * CH1;
            const int r1 = std::min(r0 + CH1, n_ff);
            float* mid_i = mid.data() + i * static_cast<std::size_t>(n_ff);
            for (int r = r0; r < r1; ++r) {
                const std::uint8_t* rg = raw[i].g + static_cast<std::size_t>(r) * ST.g_row_bytes;
                const std::uint8_t* ru = raw[i].u + static_cast<std::size_t>(r) * ST.u_row_bytes;
                const float g = dot_gguf_q8k_row(ST.g, rg, static_cast<std::size_t>(embd), qx);
                const float u = dot_gguf_q8k_row(ST.u, ru, static_cast<std::size_t>(embd), qx);
                mid_i[r] = (g / (1.0f + std::exp(-g))) * u;
            }
        });

        std::vector<Q8KVec> qm(ne);
        pool->parallel_for(ne, [&](std::size_t i) {
            quantize_q8k_vec(mid.data() + i * static_cast<std::size_t>(n_ff),
                             static_cast<std::size_t>(n_ff), qm[i]);
        });

        constexpr int CH2 = 64;
        const int per2 = (embd + CH2 - 1) / CH2;
        pool->parallel_for(static_cast<std::size_t>(per2), [&](std::size_t t) {
            const int r0 = static_cast<int>(t) * CH2;
            const int r1 = std::min(r0 + CH2, embd);
            for (int r = r0; r < r1; ++r) {
                float acc = 0.0f;
                for (std::size_t i = 0; i < ne; ++i) {
                    const std::uint8_t* rd = raw[i].d + static_cast<std::size_t>(r) * ST.d_row_bytes;
                    acc += weights[i] * dot_gguf_q8k_row(ST.d, rd, static_cast<std::size_t>(n_ff), qm[i]);
                }
                acc_out[r] += acc;
            }
        });
        return true;
    }

    // ---- Non-expert BMG-Q4 batch path ----
    bool run_batch(const Model* model, const std::vector<Qwen4LinearJob>& jobs) {
        (void)model;
        if (jobs.empty()) return true;
        const auto tb0 = std::chrono::high_resolution_clock::now();
        bool res = run_batch_impl(model, jobs);
        const auto tb1 = std::chrono::high_resolution_clock::now();
        batch_ms_acc += std::chrono::duration<double, std::milli>(tb1 - tb0).count();
        ++batch_calls_acc;
        return res;
    }

    bool run_batch_impl(const Model* model, const std::vector<Qwen4LinearJob>& jobs) {
        (void)model;
        std::vector<const ResidentW*> ws(jobs.size(), nullptr);
        std::size_t x_pad = 0, y_pad = 0;
        std::vector<std::size_t> x_off(jobs.size()), y_off(jobs.size());
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            const auto& j = jobs[i];
            auto it = resident.find(j.name);
            if (it == resident.end()) return false;
            const ResidentW* w = &it->second;
            if (w->cols != j.in_dim || w->rows != j.out_dim) {
                std::cerr << "Qwen4GpuBackend: shape mismatch for " << j.name << "\n";
                return false;
            }
            ws[i] = w;
            x_pad = (x_pad + 15u) & ~std::size_t(15);
            y_pad = (y_pad + 15u) & ~std::size_t(15);
            x_off[i] = x_pad;
            y_off[i] = y_pad;
            x_pad += j.in_dim;
            y_pad += j.out_dim;
        }
        if (x_pad > x_host_f16.size() || y_pad > y_host_f32.size()) {
            if (x_pad > x_host_f16.size()) {
                x_host_f16.resize(x_pad);
                x_dev_f16 = Buffer(x_pad * sizeof(std::uint16_t));
            }
            if (y_pad > y_host_f32.size()) {
                y_host_f32.resize(y_pad);
                y_dev_f32 = Buffer(y_pad * sizeof(float));
            }
        }
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            const auto& j = jobs[i];
            std::uint16_t* dst = x_host_f16.data() + x_off[i];
            for (std::size_t k = 0; k < j.in_dim; ++k) dst[k] = f32_to_fp16_bits(j.x[k]);
        }
        auto& q = get_sycl_queue();
        q.memcpy(x_dev_f16.data(), x_host_f16.data(), x_pad * sizeof(std::uint16_t));
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            const auto& j = jobs[i];
            const auto* xp = static_cast<const std::uint16_t*>(x_dev_f16.data()) + x_off[i];
            auto* yp = static_cast<float*>(y_dev_f32.data()) + y_off[i];
            kernel_linear_q4_f16_f32(
                xp, static_cast<const std::uint32_t*>(ws[i]->packed.data()),
                static_cast<const std::uint16_t*>(ws[i]->scales.data()),
                nullptr, yp, 1, ws[i]->cols, ws[i]->rows);
        }
        q.memcpy(y_host_f32.data(), y_dev_f32.data(), y_pad * sizeof(float)).wait();
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            std::memcpy(jobs[i].y, y_host_f32.data() + y_off[i], jobs[i].out_dim * sizeof(float));
        }
        return true;
    }

    void warm_fill_from_usage() {
        // Synchronous parallel warm-fill at startup: sort experts by usage per layer, transcode
        // up to each layer's slot capacity in parallel using the CPU pool, then upload per layer.
        if (!raw_arena || usage.empty()) return;
        if (!pool) pool = std::make_unique<ExpertPool>(std::max(1u, std::thread::hardware_concurrency()));
        const auto t0 = std::chrono::high_resolution_clock::now();
        std::vector<std::pair<float, int>> cand(static_cast<std::size_t>(n_experts));
        std::size_t filled = 0;
        std::uint8_t* arena = static_cast<std::uint8_t*>(raw_arena->data());
        auto& q = get_sycl_queue();
        for (int il = 0; il < n_layers; ++il) {
            LayerSlots& L = layer_slots[static_cast<std::size_t>(il)];
            if (L.n_slots <= 0) continue;
            const float* urow = usage.data() + static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts);
            for (int e = 0; e < n_experts; ++e) cand[static_cast<std::size_t>(e)] = {urow[e], e};
            std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            std::vector<int> picks;
            picks.reserve(static_cast<std::size_t>(L.n_slots));
            for (const auto& pr : cand) {
                if (pr.first <= 0.0f || static_cast<int>(picks.size()) >= L.n_slots) break;
                picks.push_back(pr.second);
            }
            if (picks.empty()) continue;
            std::vector<std::uint8_t> host(picks.size() * L.slot_size);
            std::vector<int> ok(picks.size(), 1);
            // Transcode 3 matrices per expert in parallel across the pool.
            pool->parallel_for(picks.size() * 3, [&](std::size_t t) {
                const std::size_t pi = t / 3;
                const int kind = static_cast<int>(t % 3);
                const int ex = picks[pi];
                const LayerSrcTypes& st = layer_src_types[static_cast<std::size_t>(il)];
                GGMLType ty;
                std::size_t rows, cols;
                std::uint64_t dst_off, dst_pb;
                if (kind == 0) { ty = st.g; rows = L.g_rows; cols = L.g_cols; dst_off = L.g_off; dst_pb = L.g_packed_bytes; }
                else if (kind == 1) { ty = st.u; rows = L.u_rows; cols = L.u_cols; dst_off = L.u_off; dst_pb = L.u_packed_bytes; }
                else { ty = st.d; rows = L.d_rows; cols = L.d_cols; dst_off = L.d_off; dst_pb = L.d_packed_bytes; }
                const std::size_t bs = GGUFReader::ggml_type_block_size(ty);
                const std::size_t bb = GGUFReader::ggml_type_block_bytes(ty);
                const std::size_t raw_bytes = rows * (cols / bs) * bb;
                const std::uint8_t* raw = model->tensor_raw_ptr(
                    expert_tensor_name(il, kind), static_cast<std::uint64_t>(ex) * raw_bytes, raw_bytes);
                if (!raw) { ok[pi] = 0; return; }
                std::uint8_t* dst = host.data() + pi * L.slot_size;
                transcode_gguf_to_bmg_q4(
                    ty, raw, rows, cols,
                    reinterpret_cast<std::uint32_t*>(dst + dst_off),
                    reinterpret_cast<std::uint16_t*>(dst + dst_off + dst_pb));
            });
            q.memcpy(arena + L.base_off, host.data(), picks.size() * L.slot_size).wait();
            for (std::size_t pi = 0; pi < picks.size(); ++pi) {
                if (!ok[pi]) continue;
                const int ex = picks[pi];
                L.owner[pi] = ex;
                L.expert_slot[static_cast<std::size_t>(ex)] = static_cast<int>(pi);
                ++filled;
            }
        }
        raw_resident_experts = filled;
        const auto t1 = std::chrono::high_resolution_clock::now();
        if (verbose) {
            std::cout << "Qwen4GpuBackend: warm-filled " << filled << " experts from usage ("
                      << std::chrono::duration<double, std::milli>(t1 - t0).count() << " ms)\n";
        }
    }
};

Qwen4GpuBackend::Qwen4GpuBackend() : impl_(std::make_unique<Impl>()) {}
Qwen4GpuBackend::~Qwen4GpuBackend() {
    Impl& im = *impl_;
    im.stop_promoter();
    if (!im.usage_path.empty() && !im.usage.empty() && im.n_layers > 0 && im.n_experts > 0) {
        write_usage_file(im.usage_path, im.n_layers, im.n_experts, im.usage);
    }
}

bool Qwen4GpuBackend::init(const Model* model, std::size_t expert_cache_mb, bool verbose) {
    if (!model || !model->is_qwen4()) return false;
    Impl& im = *impl_;
    im.model = model;
    im.verbose = verbose;
    if (const char* env = std::getenv("BATTLEMAGE_EXPERT_CACHE_MB")) {
        const long v = std::atol(env);
        if (v > 0) expert_cache_mb = static_cast<std::size_t>(v);
    }
    im.expert_budget = expert_cache_mb * 1024ull * 1024ull;
    im.ram_budget = default_ram_budget();
    if (const char* env = std::getenv("BATTLEMAGE_RAM_CACHE_MB")) {
        const long v = std::atol(env);
        if (v > 0) im.ram_budget = static_cast<std::size_t>(v) * 1024ull * 1024ull;
    }
    im.resident.clear();
    im.hc_cache.clear();
    im.hc_norm_dev.clear();
    im.gdn_static.clear();
    im.layer_slots.clear();
    im.raw_arena.reset();
    im.raw_arena_size = 0;
    im.raw_arena_used = 0;
    im.raw_resident_experts = 0;
    im.ram_cache.clear();
    im.ram_lru.clear();
    im.ram_bytes = 0;
    im.resident_total = 0;
    im.hits = im.misses = 0;
    im.ram_hits = im.ram_misses = 0;
    im.cpu_batches = im.gpu_batches = im.promotes = im.swaps = 0;

    const Qwen4Config& cfg = model->qwen4_config();
    im.n_layers = static_cast<int>(cfg.n_layers);
    im.n_experts = static_cast<int>(cfg.n_expert);
    im.usage.assign(static_cast<std::size_t>(im.n_layers) * static_cast<std::size_t>(im.n_experts), 0.0f);

    // Usage persistence path: next to the GGUF file.
    std::string base = model->gguf_path();
    if (!base.empty()) {
        const std::size_t slash = base.find_last_of("/\\");
        if (slash != std::string::npos) base = base.substr(0, slash + 1);
        else base = "";
        im.usage_path = base + "expert-usage.bin";
    }
    if (const char* env = std::getenv("BATTLEMAGE_EXPERT_USAGE")) {
        if (env[0] == '0') im.usage_path.clear();
        else if (env[0] != '\0') im.usage_path = env;
    }
    {
        std::vector<float> loaded;
        if (read_usage_file(im.usage_path, im.n_layers, im.n_experts, loaded)) {
            im.usage = std::move(loaded);
            if (verbose) std::cout << "Qwen4GpuBackend: loaded expert usage from " << im.usage_path << "\n";
        }
    }

    // Build per-layer expert slot geometry and allocate VRAM arena.
    std::vector<std::string> names;
    names.push_back("output.weight");
    names.push_back("output_hc_down.weight");
    names.push_back("output_hc_up.weight");
    for (int il = 0; il < im.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        names.push_back(p + "hc_attn_down_inject.weight");
        names.push_back(p + "hc_attn_up.weight");
        names.push_back(p + "hc_ffn_down_inject.weight");
        names.push_back(p + "hc_ffn_up.weight");
        names.push_back(p + "ffn_gate_inp.weight");
        names.push_back(p + "ffn_gate_shexp.weight");
        names.push_back(p + "ffn_up_shexp.weight");
        names.push_back(p + "ffn_down_shexp.weight");
        const bool recr = il < static_cast<int>(cfg.is_recurrent.size()) &&
                          cfg.is_recurrent[static_cast<std::size_t>(il)] != 0;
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
        im.resident_total += rw.bytes();
        im.resident.emplace(n, std::move(rw));
    }

    // Compute layer slot geometry (BMG-Q4 layout: packed uint32 + fp16 scales per group-32).
    im.layer_slots.resize(static_cast<std::size_t>(im.n_layers));
    im.layer_src_types.resize(static_cast<std::size_t>(im.n_layers));
    auto align256 = [](std::size_t v) { return (v + 255u) & ~std::size_t(255u); };
    std::size_t per_layer_budget = im.expert_budget / static_cast<std::size_t>(std::max(1, im.n_layers));
    std::uint64_t arena_cursor = 0;
    std::size_t slots_total = 0;
    for (int il = 0; il < im.n_layers; ++il) {
        Impl::LayerSlots& L = im.layer_slots[static_cast<std::size_t>(il)];
        Impl::LayerSrcTypes& ST = im.layer_src_types[static_cast<std::size_t>(il)];
        const TensorInfo* tg = model->get_tensor_info(expert_tensor_name(il, 0));
        const TensorInfo* tu = model->get_tensor_info(expert_tensor_name(il, 1));
        const TensorInfo* td = model->get_tensor_info(expert_tensor_name(il, 2));
        L.expert_slot.assign(static_cast<std::size_t>(im.n_experts), -1);
        if (!tg || !tu || !td || tg->dims.size() < 3 || tu->dims.size() < 3 || td->dims.size() < 3) continue;
        auto geom = [](const TensorInfo* ti, GGMLType& ty, std::size_t& rows, std::size_t& cols,
                       std::size_t& row_bytes, std::size_t& packed_bytes, std::size_t& scales_bytes,
                       std::size_t& bytes) {
            ty = ti->type;
            rows = static_cast<std::size_t>(ti->dims[ti->dims.size() - 2]);
            cols = static_cast<std::size_t>(ti->dims[ti->dims.size() - 1]);
            const std::size_t bs = GGUFReader::ggml_type_block_size(ty);
            const std::size_t bb = GGUFReader::ggml_type_block_bytes(ty);
            row_bytes = (bs > 0 && (cols % bs) == 0) ? (cols / bs) * bb : 0;
            if ((cols % 32) != 0) { rows = 0; return; }
            const std::size_t groups = cols / 32;
            const std::size_t raw_pb = rows * groups * 16;
            packed_bytes = (raw_pb + 255u) & ~std::size_t(255u);
            scales_bytes = rows * groups * 2;
            bytes = packed_bytes + scales_bytes;
        };
        geom(tg, ST.g, L.g_rows, L.g_cols, ST.g_row_bytes, L.g_packed_bytes, L.g_scales_bytes, L.g_bytes);
        geom(tu, ST.u, L.u_rows, L.u_cols, ST.u_row_bytes, L.u_packed_bytes, L.u_scales_bytes, L.u_bytes);
        geom(td, ST.d, L.d_rows, L.d_cols, ST.d_row_bytes, L.d_packed_bytes, L.d_scales_bytes, L.d_bytes);
        ST.g_rows = L.g_rows; ST.g_cols = L.g_cols;
        ST.u_rows = L.u_rows; ST.u_cols = L.u_cols;
        ST.d_rows = L.d_rows; ST.d_cols = L.d_cols;
        if (L.g_bytes == 0 || L.u_bytes == 0 || L.d_bytes == 0) continue;
        L.g_off = 0;
        L.u_off = align256(L.g_bytes);
        L.d_off = L.u_off + align256(L.u_bytes);
        L.slot_size = align256(L.d_off + L.d_bytes);
        if (per_layer_budget < L.slot_size) continue;
        L.n_slots = static_cast<int>(per_layer_budget / L.slot_size);
        L.base_off = arena_cursor;
        L.owner.assign(static_cast<std::size_t>(L.n_slots), -1);
        arena_cursor += static_cast<std::uint64_t>(L.n_slots) * L.slot_size;
        slots_total += static_cast<std::size_t>(L.n_slots);
    }
    im.raw_arena_size = static_cast<std::size_t>(arena_cursor);
    if (im.raw_arena_size > 0 && im.expert_budget > 0) {
        try {
            im.raw_arena = std::make_unique<Buffer>(im.raw_arena_size);
        } catch (const std::exception& e) {
            std::cerr << "Qwen4GpuBackend: failed to allocate expert arena: " << e.what() << "\n";
            im.layer_slots.clear();
            im.raw_arena_size = 0;
        }
    }
    if (verbose) {
        std::cout << "Qwen4GpuBackend: resident " << im.resident.size() << " tensors, "
                  << (im.resident_total / (1024.0 * 1024.0)) << " MiB VRAM; raw expert arena "
                  << (im.raw_arena_size / (1024.0 * 1024.0)) << " MiB (" << slots_total
                  << " expert slots); RAM slice cache "
                  << (im.ram_budget / (1024.0 * 1024.0)) << " MiB\n";
    }
    // Pre-touch all expert tensors' mmap mappings on the main thread (initializes mappings_ once)
    // so the background promoter thread can read raw pointers safely.
    for (int il = 0; il < im.n_layers; ++il) {
        for (int kind = 0; kind < 3; ++kind) {
            (void)model->tensor_raw_ptr(expert_tensor_name(il, kind), 0, 1);
        }
    }
    im.warm_fill_from_usage();
    im.start_promoter();
    return !im.resident.empty();
}

bool Qwen4GpuBackend::has_weight(const std::string& name) const {
    return impl_->resident.find(name) != impl_->resident.end();
}

bool Qwen4GpuBackend::is_expert_resident(int il, int ex) const {
    return impl_->is_expert_resident(il, ex);
}

bool Qwen4GpuBackend::gdn_tail_step(int il, std::int64_t pos, const float* qn, const float* kn,
                                    const float* v, const float* z_raw, const float* gate,
                                    const float* beta, const float* ssm_norm, int n_v, int n_k,
                                    int S, int embd, float eps, float* out) {
    Impl& im = *impl_;
    if (il < 0 || il >= im.n_layers || n_v <= 0 || S <= 0) return false;
    const bool trace = (std::getenv("BATTLEMAGE_QWEN4_TIMING") &&
                        std::getenv("BATTLEMAGE_QWEN4_TIMING")[0] == '1');
    const std::string out_name = "blk." + std::to_string(il) + ".ssm_out.weight";
    auto it_w = im.resident.find(out_name);
    if (it_w == im.resident.end()) return false;
    const ResidentW& wo = it_w->second;
    const std::size_t nv_f = static_cast<std::size_t>(n_v) * static_cast<std::size_t>(S);
    const std::size_t nk_f = static_cast<std::size_t>(n_k) * static_cast<std::size_t>(S);
    if (im.gdn_states.empty()) im.gdn_states.resize(static_cast<std::size_t>(im.n_layers));
    auto& st = im.gdn_states[static_cast<std::size_t>(il)];
    const std::size_t state_floats = nv_f * static_cast<std::size_t>(S);
    if (!st || st->size() < state_floats * sizeof(float)) {
        st = std::make_unique<Buffer>(state_floats * sizeof(float));
    }
    // Pack all inputs into one host vector -> single H2D copy.
    const std::size_t off_q = 0;
    const std::size_t off_k = nk_f;
    const std::size_t off_v = 2 * nk_f;
    const std::size_t off_z = off_v + nv_f;
    const std::size_t off_gate = off_z + nv_f;
    const std::size_t off_beta = off_gate + static_cast<std::size_t>(n_v);
    const std::size_t off_norm = off_beta + static_cast<std::size_t>(n_v);
    const std::size_t in_floats = off_norm + static_cast<std::size_t>(S);
    static std::vector<float> pack; // reused, single-threaded inference
    pack.resize(in_floats);
    std::memcpy(pack.data() + off_q, qn, nk_f * sizeof(float));
    std::memcpy(pack.data() + off_k, kn, nk_f * sizeof(float));
    std::memcpy(pack.data() + off_v, v, nv_f * sizeof(float));
    std::memcpy(pack.data() + off_z, z_raw, nv_f * sizeof(float));
    std::memcpy(pack.data() + off_gate, gate, static_cast<std::size_t>(n_v) * sizeof(float));
    std::memcpy(pack.data() + off_beta, beta, static_cast<std::size_t>(n_v) * sizeof(float));
    std::memcpy(pack.data() + off_norm, ssm_norm, static_cast<std::size_t>(S) * sizeof(float));
    if (im.gdn_in_cap < in_floats) {
        im.gdn_in_dev = Buffer(in_floats * sizeof(float));
        im.gdn_in_cap = in_floats;
    }
    if (im.gdn_out_cap < nv_f) {
        im.gdn_out_dev = Buffer(nv_f * sizeof(float));
        im.gdn_out_cap = nv_f;
    }
    if (im.gdn_norm_cap < nv_f) {
        im.gdn_norm_f16 = Buffer(nv_f * sizeof(std::uint16_t));
        im.gdn_norm_cap = nv_f;
    }
    if (im.gdn_final_cap < static_cast<std::size_t>(embd)) {
        im.gdn_final_out = Buffer(static_cast<std::size_t>(embd) * sizeof(float));
        im.gdn_final_cap = static_cast<std::size_t>(embd);
    }
    auto& q = get_sycl_queue();
    float* in = static_cast<float*>(im.gdn_in_dev.data());
    const auto tt0 = std::chrono::high_resolution_clock::now();
    q.memcpy(in, pack.data(), in_floats * sizeof(float)).wait();
    const auto tt1 = std::chrono::high_resolution_clock::now();
    kernel_gdn_state_update_f32(
        static_cast<float*>(st->data()), in + off_q, in + off_k, in + off_v,
        in + off_gate, in + off_beta, static_cast<float*>(im.gdn_out_dev.data()),
        static_cast<std::size_t>(n_v), static_cast<std::size_t>(n_k),
        static_cast<std::size_t>(S), pos == 0);
    kernel_gdn_norm_gate_f16(
        static_cast<const float*>(im.gdn_out_dev.data()), in + off_z, in + off_norm,
        static_cast<std::uint16_t*>(im.gdn_norm_f16.data()),
        static_cast<std::size_t>(n_v), static_cast<std::size_t>(S), eps);
    kernel_linear_q4_f16_f32(
        static_cast<const std::uint16_t*>(im.gdn_norm_f16.data()),
        static_cast<const std::uint32_t*>(wo.packed.data()),
        static_cast<const std::uint16_t*>(wo.scales.data()),
        nullptr, static_cast<float*>(im.gdn_final_out.data()),
        1, wo.cols, wo.rows);
    q.memcpy(out, im.gdn_final_out.data(), static_cast<std::size_t>(embd) * sizeof(float)).wait();
    const auto tt2 = std::chrono::high_resolution_clock::now();
    if (trace) {
        im.t_gdn_h2d_ms += std::chrono::duration<double, std::milli>(tt1 - tt0).count();
        im.t_gdn_kernel_ms += std::chrono::duration<double, std::milli>(tt2 - tt1).count();
    }
    return true;
}

bool Qwen4GpuBackend::gdn_layer_step(int il, std::int64_t pos, const float* cur,
                                     const float* conv_w, const float* dt, const float* a,
                                     const float* ssm_norm, int embd, int n_k, int n_v,
                                     int S, int d_conv, float eps, float* out) {
    Impl& im = *impl_;
    if (il < 0 || il >= im.n_layers || n_k <= 0 || n_v <= 0 || S <= 0) return false;
    const std::string lpfx = "blk." + std::to_string(il) + ".";
    auto it_qkv = im.resident.find(lpfx + "attn_qkv_gate.weight");
    auto it_ba = im.resident.find(lpfx + "ssm_beta_alpha.weight");
    auto it_out = im.resident.find(lpfx + "ssm_out.weight");
    if (it_qkv == im.resident.end() || it_ba == im.resident.end() || it_out == im.resident.end())
        return false;
    const ResidentW& wqkv = it_qkv->second;
    const ResidentW& wba = it_ba->second;
    const ResidentW& wout = it_out->second;
    const int key_dim = n_k * S;
    const int val_dim = n_v * S;
    const int qkv_dim = 2 * key_dim + val_dim;
    const int z_dim = val_dim;
    const int qkvz_rows = qkv_dim + z_dim;
    const int conv_channels = qkv_dim;
    const int hist_rows = d_conv - 1;

    // Single H2D upload: cur fp16 + conv_w + dt + a + ssm_norm.
    const std::size_t n_cur_f16 = static_cast<std::size_t>(embd);
    const std::size_t n_convw = static_cast<std::size_t>(conv_channels) * static_cast<std::size_t>(d_conv);
    const std::size_t n_dt = static_cast<std::size_t>(n_v);
    const std::size_t n_norm = static_cast<std::size_t>(S);
    const std::size_t cur_f16_off = 0;
    const std::size_t convw_off = (n_cur_f16 + 1u) & ~std::size_t(1u);
    const std::size_t dt_off = convw_off + n_convw;
    const std::size_t a_off = dt_off + n_dt;
    const std::size_t norm_off = a_off + n_dt;
    const std::size_t total_f16_slots = norm_off + n_norm; // in fp16 units for the f16 buffer
    // Pack per-layer constant GDN weights once into a persistent device buffer.
    const std::size_t w_floats = n_convw + 2 * n_dt + n_norm;
    if (im.gdn_static.empty()) im.gdn_static.resize(static_cast<std::size_t>(im.n_layers));
    auto& gs = im.gdn_static[static_cast<std::size_t>(il)];
    if (!gs.buf || gs.floats < w_floats) {
        gs.buf = std::make_unique<Buffer>(w_floats * sizeof(float));
        gs.floats = w_floats;
        std::vector<float>& wh = im.gdn_pack_host;
        wh.resize(w_floats);
        std::memcpy(wh.data(), conv_w, n_convw * sizeof(float));
        std::memcpy(wh.data() + n_convw, dt, n_dt * sizeof(float));
        std::memcpy(wh.data() + n_convw + n_dt, a, n_dt * sizeof(float));
        std::memcpy(wh.data() + n_convw + 2 * n_dt, ssm_norm, n_norm * sizeof(float));
        gs.buf->host_to_device(wh.data(), w_floats * sizeof(float));
    }

    // x f16 buffer via existing x_dev_f16.
    if (im.x_host_f16.size() < static_cast<std::size_t>(embd)) {
        im.x_host_f16.resize(static_cast<std::size_t>(embd));
        im.x_dev_f16 = Buffer(static_cast<std::size_t>(embd) * sizeof(std::uint16_t));
    }
    for (int k = 0; k < embd; ++k) im.x_host_f16[static_cast<std::size_t>(k)] = f32_to_fp16_bits(cur[k]);

    // Buffers for layer intermediates.
    const std::size_t qkvz_rows_z = static_cast<std::size_t>(qkvz_rows);
    const std::size_t ba_rows_z = static_cast<std::size_t>(2 * n_v);
    if (im.gdn_qkvz_cap < qkvz_rows_z) {
        im.gdn_qkvz_dev = Buffer(qkvz_rows_z * sizeof(float));
        im.gdn_qkvz_cap = qkvz_rows_z;
    }
    if (im.gdn_ba_cap < ba_rows_z) {
        im.gdn_ba_dev = Buffer(ba_rows_z * sizeof(float));
        im.gdn_ba_cap = ba_rows_z;
    }
    const std::size_t key_f = static_cast<std::size_t>(key_dim);
    const std::size_t val_f = static_cast<std::size_t>(val_dim);
    if (im.gdn_qn_dev.size() < key_f * sizeof(float)) {
        im.gdn_qn_dev = Buffer(key_f * sizeof(float));
        im.gdn_kn_dev = Buffer(key_f * sizeof(float));
    }
    if (im.gdn_vc_dev.size() < val_f * sizeof(float)) {
        im.gdn_vc_dev = Buffer(val_f * sizeof(float));
    }
    if (im.gdn_beta_dev.size() < static_cast<std::size_t>(n_v) * sizeof(float)) {
        im.gdn_beta_dev = Buffer(static_cast<std::size_t>(n_v) * sizeof(float));
        im.gdn_gate_dev = Buffer(static_cast<std::size_t>(n_v) * sizeof(float));
    }

    if (im.gdn_states.empty()) im.gdn_states.resize(static_cast<std::size_t>(im.n_layers));
    auto& st = im.gdn_states[static_cast<std::size_t>(il)];
    const std::size_t state_floats = static_cast<std::size_t>(n_v) * static_cast<std::size_t>(S) *
                                     static_cast<std::size_t>(S);
    if (!st || st->size() < state_floats * sizeof(float)) {
        st = std::make_unique<Buffer>(state_floats * sizeof(float));
    }
    if (im.gdn_conv_hist.empty()) im.gdn_conv_hist.resize(static_cast<std::size_t>(im.n_layers));
    auto& ch = im.gdn_conv_hist[static_cast<std::size_t>(il)];
    const std::size_t hist_floats = static_cast<std::size_t>(std::max(hist_rows, 1)) *
                                    static_cast<std::size_t>(conv_channels);
    if (!ch || ch->size() < hist_floats * sizeof(float)) {
        ch = std::make_unique<Buffer>(hist_floats * sizeof(float));
    }
    if (im.gdn_out_cap < static_cast<std::size_t>(val_dim)) {
        im.gdn_out_dev = Buffer(static_cast<std::size_t>(val_dim) * sizeof(float));
        im.gdn_out_cap = static_cast<std::size_t>(val_dim);
    }
    if (im.gdn_norm_cap < static_cast<std::size_t>(val_dim)) {
        im.gdn_norm_f16 = Buffer(static_cast<std::size_t>(val_dim) * sizeof(std::uint16_t));
        im.gdn_norm_cap = static_cast<std::size_t>(val_dim);
    }
    if (im.gdn_final_cap < static_cast<std::size_t>(embd)) {
        im.gdn_final_out = Buffer(static_cast<std::size_t>(embd) * sizeof(float));
        im.gdn_final_cap = static_cast<std::size_t>(embd);
    }

    auto& q = get_sycl_queue();
    q.memcpy(im.x_dev_f16.data(), im.x_host_f16.data(), static_cast<std::size_t>(embd) * sizeof(std::uint16_t)).wait();
    const float* wptr = static_cast<const float*>(gs.buf->data());
    const float* conv_w_d = wptr;
    const float* dt_d = wptr + n_convw;
    const float* a_d = wptr + n_convw + n_dt;
    const float* norm_d = wptr + n_convw + 2 * n_dt;

    // 1. Projections (both on device, ordered by in-order queue).
    kernel_linear_q4_f16_f32(
        static_cast<const std::uint16_t*>(im.x_dev_f16.data()),
        static_cast<const std::uint32_t*>(wqkv.packed.data()),
        static_cast<const std::uint16_t*>(wqkv.scales.data()),
        nullptr, static_cast<float*>(im.gdn_qkvz_dev.data()), 1, wqkv.cols, wqkv.rows);
    kernel_linear_q4_f16_f32(
        static_cast<const std::uint16_t*>(im.x_dev_f16.data()),
        static_cast<const std::uint32_t*>(wba.packed.data()),
        static_cast<const std::uint16_t*>(wba.scales.data()),
        nullptr, static_cast<float*>(im.gdn_ba_dev.data()), 1, wba.cols, wba.rows);
    // 2. Prep: conv1d + silu + hist update + beta/gate + L2 norms.
    kernel_gdn_prep_f32(
        static_cast<const float*>(im.gdn_qkvz_dev.data()),
        static_cast<const float*>(im.gdn_ba_dev.data()),
        conv_w_d, static_cast<float*>(ch->data()),
        dt_d, a_d,
        static_cast<float*>(im.gdn_qn_dev.data()),
        static_cast<float*>(im.gdn_kn_dev.data()),
        static_cast<float*>(im.gdn_vc_dev.data()),
        static_cast<float*>(im.gdn_beta_dev.data()),
        static_cast<float*>(im.gdn_gate_dev.data()),
        qkv_dim, z_dim, conv_channels, n_k, n_v, S, d_conv, eps);
    // 3. State update (resets at pos==0).
    const std::size_t state_off_z = static_cast<std::size_t>(n_v) * static_cast<std::size_t>(S);
    kernel_gdn_state_update_f32(
        static_cast<float*>(st->data()),
        static_cast<const float*>(im.gdn_qn_dev.data()),
        static_cast<const float*>(im.gdn_kn_dev.data()),
        static_cast<const float*>(im.gdn_vc_dev.data()),
        static_cast<const float*>(im.gdn_gate_dev.data()),
        static_cast<const float*>(im.gdn_beta_dev.data()),
        static_cast<float*>(im.gdn_out_dev.data()),
        static_cast<std::size_t>(n_v), static_cast<std::size_t>(n_k),
        static_cast<std::size_t>(S), pos == 0);
    (void)state_off_z;
    // 4. Norm + sigmoid(z) gate -> fp16.
    const float* z_d = static_cast<const float*>(im.gdn_qkvz_dev.data()) + qkv_dim;
    kernel_gdn_norm_gate_f16(
        static_cast<const float*>(im.gdn_out_dev.data()), z_d, norm_d,
        static_cast<std::uint16_t*>(im.gdn_norm_f16.data()),
        static_cast<std::size_t>(n_v), static_cast<std::size_t>(S), eps);
    // 5. ssm_out linear -> fp32.
    kernel_linear_q4_f16_f32(
        static_cast<const std::uint16_t*>(im.gdn_norm_f16.data()),
        static_cast<const std::uint32_t*>(wout.packed.data()),
        static_cast<const std::uint16_t*>(wout.scales.data()),
        nullptr, static_cast<float*>(im.gdn_final_out.data()),
        1, wout.cols, wout.rows);
    q.memcpy(out, im.gdn_final_out.data(), static_cast<std::size_t>(embd) * sizeof(float)).wait();
    return true;
}

bool Qwen4GpuBackend::qsa_attention_step(int il, std::int64_t pos, const float* q_norm,
                                         const float* k_new, const float* v_new,
                                         const float* gate_q, const std::uint8_t* keep_mask,
                                         std::size_t total_tok, int n_heads, int n_kv, int hd,
                                         float* out_gated) {
    Impl& im = *impl_;
    if (il < 0 || il >= im.n_layers || n_heads <= 0 || n_kv <= 0 || hd <= 0) return false;
    if (pos < 0 || static_cast<std::size_t>(pos) >= total_tok) return false;
    const std::size_t kv_dim = static_cast<std::size_t>(n_kv) * static_cast<std::size_t>(hd);
    if (im.qsa_layers.empty()) im.qsa_layers.resize(static_cast<std::size_t>(im.n_layers));
    Impl::QsaLayer& L = im.qsa_layers[static_cast<std::size_t>(il)];
    if (L.cap_tok < total_tok) {
        // Grow to max(total_tok rounded up, current cap*2) so repeated tokens don't realloc.
        const std::size_t new_cap = std::max<std::size_t>(total_tok + 64, L.cap_tok * 2);
        L.k = std::make_unique<Buffer>(new_cap * kv_dim * sizeof(float));
        L.v = std::make_unique<Buffer>(new_cap * kv_dim * sizeof(float));
        L.cap_tok = new_cap;
    }
    // Note: Buffer owns device memory; the kernel appends row `pos` itself (no zeroing needed).
    const std::size_t hd_f = static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(hd);
    const std::size_t in_floats = 3 * hd_f + 2 * kv_dim;
    if (im.qsa_in_cap < in_floats) {
        im.qsa_in_dev = Buffer(in_floats * sizeof(float));
        im.qsa_in_cap = in_floats;
    }
    if (im.qsa_mask_cap < total_tok) {
        im.qsa_mask_dev = Buffer(total_tok);
        im.qsa_mask_cap = total_tok;
    }
    if (im.qsa_out_cap < hd_f) {
        im.qsa_out_dev = Buffer(hd_f * sizeof(float));
        im.qsa_out_cap = hd_f;
    }
    if (im.qsa_max_tok < total_tok) im.qsa_max_tok = total_tok;
    float* in = static_cast<float*>(im.qsa_in_dev.data());
    const std::size_t off_q = 0;
    const std::size_t off_k = hd_f;
    const std::size_t off_v = hd_f + kv_dim;
    const std::size_t off_gate = hd_f + 2 * kv_dim;
    auto& q = get_sycl_queue();
    q.memcpy(in + off_q, q_norm, hd_f * sizeof(float));
    q.memcpy(in + off_k, k_new, kv_dim * sizeof(float));
    q.memcpy(in + off_v, v_new, kv_dim * sizeof(float));
    q.memcpy(in + off_gate, gate_q, hd_f * sizeof(float));
    std::uint8_t* mask_dev = nullptr;
    if (keep_mask) {
        q.memcpy(im.qsa_mask_dev.data(), keep_mask, total_tok).wait();
        mask_dev = static_cast<std::uint8_t*>(im.qsa_mask_dev.data());
    }
    float* out_dev = static_cast<float*>(im.qsa_out_dev.data());
    kernel_qsa_attention_step_f32(
        static_cast<float*>(L.k->data()), static_cast<float*>(L.v->data()), L.cap_tok,
        in + off_q, in + off_k, in + off_v, in + off_gate, mask_dev, out_dev,
        static_cast<std::size_t>(pos), static_cast<std::size_t>(n_heads),
        static_cast<std::size_t>(n_kv), static_cast<std::size_t>(hd));
    q.memcpy(out_gated, out_dev, hd_f * sizeof(float)).wait();
    return true;
}

bool Qwen4GpuBackend::hc_mix_step(const std::string& prefix, const float* res_hc,
                                  const float* w_norm, const float* w_down, const float* w_up,
                                  bool has_inject, int hc, int embd, int hc_lr, float eps,
                                  float* mixed, float* inject) {
    Impl& im = *impl_;
    // Resolve weights once per prefix.
    auto hc_it = im.hc_cache.find(prefix);
    const ResidentW* wd_p = nullptr;
    const ResidentW* wu_p = nullptr;
    if (hc_it == im.hc_cache.end()) {
        const std::string down_name = has_inject ? (prefix + "down_inject.weight")
                                                 : (prefix + "down.weight");
        const std::string up_name = prefix + "up.weight";
        auto it_d = im.resident.find(down_name);
        auto it_u = im.resident.find(up_name);
        if (it_d == im.resident.end() || it_u == im.resident.end()) return false;
        Impl::HcWeights hw;
        hw.down = &it_d->second;
        hw.up = &it_u->second;
        im.hc_cache.emplace(prefix, hw);
        wd_p = hw.down;
        wu_p = hw.up;
    } else {
        wd_p = hc_it->second.down;
        wu_p = hc_it->second.up;
    }
    const ResidentW& wd = *wd_p;
    const ResidentW& wu = *wu_p;
    const std::size_t hc_dim = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
    const std::size_t n_total = static_cast<std::size_t>(hc_lr) + (has_inject ? static_cast<std::size_t>(hc) : 0);
    if (wd.rows != n_total || wd.cols != hc_dim || wu.rows != hc_dim || wu.cols != static_cast<std::size_t>(hc_lr))
        return false;

    if (im.hc_cap_hc < static_cast<std::size_t>(hc) || im.hc_cap_embd < static_cast<std::size_t>(embd) ||
        im.hc_cap_lr < static_cast<std::size_t>(hc_lr) || im.hc_cap_total < n_total) {
        im.hc_res_dev = Buffer(hc_dim * sizeof(float));
        im.hc_x_f16 = Buffer(hc_dim * sizeof(std::uint16_t));
        im.hc_x_f32 = Buffer(hc_dim * sizeof(float));
        im.hc_down_out = Buffer(n_total * sizeof(float));
        im.hc_lo_f16 = Buffer(static_cast<std::size_t>(hc_lr) * sizeof(std::uint16_t));
        im.hc_inject = Buffer(static_cast<std::size_t>(hc) * sizeof(float));
        im.hc_gate_out = Buffer(hc_dim * sizeof(float));
        im.hc_mixed = Buffer(static_cast<std::size_t>(embd) * sizeof(float));
        im.hc_inject_host.resize(static_cast<std::size_t>(hc));
        im.hc_mixed_host.resize(static_cast<std::size_t>(embd));
        im.hc_cap_hc = static_cast<std::size_t>(hc);
        im.hc_cap_embd = static_cast<std::size_t>(embd);
        im.hc_cap_lr = static_cast<std::size_t>(hc_lr);
        im.hc_cap_total = n_total;
    }
    // Upload w_norm once per prefix (host pointer changes per layer; key includes layer index
    // which is embedded in prefix for layers, so each prefix maps to a stable host vector).
    auto nit = im.hc_norm_dev.find(prefix);
    if (nit == im.hc_norm_dev.end() ||
        nit->second->size() < hc_dim * sizeof(float)) {
        auto buf = std::make_unique<Buffer>(hc_dim * sizeof(float));
        buf->host_to_device(w_norm, hc_dim * sizeof(float));
        im.hc_norm_dev[prefix] = std::move(buf);
        nit = im.hc_norm_dev.find(prefix);
    }
    const float* w_norm_dev = static_cast<const float*>(nit->second->data());

    auto& q = get_sycl_queue();
    q.memcpy(im.hc_res_dev.data(), res_hc, hc_dim * sizeof(float));
    // 1. xn = per-stream rmsnorm(res) * w_norm -> f32 + f16, entirely on device.
    kernel_hc_xn_f32_f16(static_cast<const float*>(im.hc_res_dev.data()), w_norm_dev,
                         static_cast<float*>(im.hc_x_f32.data()),
                         static_cast<std::uint16_t*>(im.hc_x_f16.data()),
                         hc, embd, eps);
    // 2. down projection (xn @ w_down^T) -> [n_total] f32
    kernel_linear_q4_f16_f32(
        static_cast<const std::uint16_t*>(im.hc_x_f16.data()),
        static_cast<const std::uint32_t*>(wd.packed.data()),
        static_cast<const std::uint16_t*>(wd.scales.data()),
        nullptr, static_cast<float*>(im.hc_down_out.data()),
        1, wd.cols, wd.rows);
    // 3. post: /hc -> inject + silu(lo) fp16
    kernel_hc_down_post_f32(static_cast<const float*>(im.hc_down_out.data()),
                            static_cast<std::uint16_t*>(im.hc_lo_f16.data()),
                            static_cast<float*>(im.hc_inject.data()),
                            hc, hc_lr, has_inject);
    // 4. up projection (lo @ w_up^T) -> gate [hc_dim] f32
    kernel_linear_q4_f16_f32(
        static_cast<const std::uint16_t*>(im.hc_lo_f16.data()),
        static_cast<const std::uint32_t*>(wu.packed.data()),
        static_cast<const std::uint16_t*>(wu.scales.data()),
        nullptr, static_cast<float*>(im.hc_gate_out.data()),
        1, wu.cols, wu.rows);
    // 5. final mix: mixed[i] = (sum_s xn[s,i] * sigmoid(gate[s,i])) / hc
    kernel_hc_mix_final_f32(static_cast<const float*>(im.hc_x_f32.data()),
                            static_cast<const float*>(im.hc_gate_out.data()),
                            static_cast<float*>(im.hc_mixed.data()), hc, embd);
    // 6. Readback both outputs with one wait.
    if (has_inject) {
        q.memcpy(im.hc_inject_host.data(), im.hc_inject.data(),
                 static_cast<std::size_t>(hc) * sizeof(float));
    }
    q.memcpy(im.hc_mixed_host.data(), im.hc_mixed.data(),
             static_cast<std::size_t>(embd) * sizeof(float)).wait();
    std::memcpy(mixed, im.hc_mixed_host.data(), static_cast<std::size_t>(embd) * sizeof(float));
    if (has_inject) {
        std::memcpy(inject, im.hc_inject_host.data(), static_cast<std::size_t>(hc) * sizeof(float));
    } else {
        std::fill(inject, inject + hc, 0.0f);
    }
    return true;
}

bool Qwen4GpuBackend::ple_forward_step(int il, const std::int64_t* rows, int n_heads, int head_dim,
                                       int hc_dim, int embd, float* emb, float* key,
                                       float* value) {
    Impl& im = *impl_;
    if (!im.model || il < 0 || il >= im.n_layers) return false;
    // Read the n_heads rows from the huge PLE table directly via mmap (raw IQ4_NL rows).
    const std::string tname = "per_layer_token_embd.weight";
    const TensorInfo* ti = im.model->get_tensor_info(tname);
    if (!ti || ti->dims.size() < 2) return false;
    const std::size_t cols = static_cast<std::size_t>(ti->dims[ti->dims.size() - 1]);
    const std::size_t bs = GGUFReader::ggml_type_block_size(ti->type);
    const std::size_t bb = GGUFReader::ggml_type_block_bytes(ti->type);
    const std::size_t row_bytes = (cols / bs) * bb;
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(n_heads) * row_bytes);
    // Parallelize the 16 random row reads (each may trigger a page fault on the huge PLE
    // table on NVMe; doing them sequentially serializes ~16 disk/page-fault latencies).
    if (!im.pool) im.pool = std::make_unique<ExpertPool>(std::max(1u, std::thread::hardware_concurrency()));
    std::vector<int> ok(static_cast<std::size_t>(n_heads), 1);
    im.pool->parallel_for(static_cast<std::size_t>(n_heads), [&](std::size_t h) {
        const std::int64_t r = rows[h];
        if (r < 0) { std::memset(raw.data() + h * row_bytes, 0, row_bytes); return; }
        const std::uint8_t* p = im.model->tensor_raw_ptr(
            tname, static_cast<std::uint64_t>(r) * row_bytes, row_bytes);
        if (p) {
            std::memcpy(raw.data() + h * row_bytes, p, row_bytes);
        } else {
            ok[h] = 0;
        }
    });
    for (int h = 0; h < n_heads; ++h) if (!ok[static_cast<std::size_t>(h)]) return false;
    // Dequantize each row with the generic dequantizer.
    TensorInfo sl = *ti;
    sl.dims = {static_cast<std::int64_t>(n_heads), static_cast<std::int64_t>(cols)};
    Tensor dt;
    if (!dequantize_tensor(sl, raw.data(), dt)) return false;
    std::memcpy(emb, dt.data(), static_cast<std::size_t>(n_heads) * cols * sizeof(float));

    // Then batch ple_key + ple_value through the regular GPU batch path.
    const std::string lpfx = "blk." + std::to_string(il) + ".";
    auto itk = im.resident.find(lpfx + "ple_key.weight");
    auto itv = im.resident.find(lpfx + "ple_value.weight");
    if (itk == im.resident.end() || itv == im.resident.end()) return false;
    std::vector<Qwen4LinearJob> jobs(2);
    jobs[0].name = lpfx + "ple_key.weight";
    jobs[0].x = emb;
    jobs[0].in_dim = static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(head_dim);
    jobs[0].out_dim = static_cast<std::size_t>(hc_dim);
    jobs[0].y = key;
    jobs[1].name = lpfx + "ple_value.weight";
    jobs[1].x = emb;
    jobs[1].in_dim = static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(head_dim);
    jobs[1].out_dim = static_cast<std::size_t>(embd);
    jobs[1].y = value;
    return run_batch(jobs);
}

double Qwen4GpuBackend::take_batch_ms() {
    const double v = impl_->batch_ms_acc;
    impl_->batch_ms_acc = 0.0;
    return v;
}
std::size_t Qwen4GpuBackend::take_batch_calls() {
    const std::size_t v = impl_->batch_calls_acc;
    impl_->batch_calls_acc = 0;
    return v;
}
double Qwen4GpuBackend::take_moe_ms() {
    const double v = impl_->moe_ms_acc;
    impl_->moe_ms_acc = 0.0;
    return v;
}
std::size_t Qwen4GpuBackend::take_moe_syncs() {
    const std::size_t v = impl_->moe_syncs_acc;
    impl_->moe_syncs_acc = 0;
    return v;
}

bool Qwen4GpuBackend::run_batch(const std::vector<Qwen4LinearJob>& jobs) {
    return impl_->run_batch(impl_->model, jobs);
}

void Qwen4GpuBackend::prefetch_experts(const std::vector<std::tuple<int,int,int>>&) {
    // no-op
}

bool Qwen4GpuBackend::expert_ffn_layer(int il, const std::vector<int>& experts,
                                       const std::vector<float>& weights, const float* x,
                                       float* acc_out, int embd, int n_ff) {
    Impl& im = *impl_;
    const std::size_t n = experts.size();
    if (il < 0 || il >= im.n_layers) return false;
    Impl::LayerSlots& L = im.layer_slots[static_cast<std::size_t>(il)];

    // Update usage counts for all routed experts.
    float* urow = im.usage.data() + static_cast<std::size_t>(il) * static_cast<std::size_t>(im.n_experts);
    for (std::size_t i = 0; i < n; ++i) {
        const int ex = experts[i];
        if (ex >= 0 && ex < im.n_experts) urow[ex] += 1.0f;
    }

    struct GpuExp { int ex; float w; std::uint64_t gp, gs, up, us, dp, ds; };
    std::vector<GpuExp> gpu_list;
    std::vector<int> cpu_idx;
    std::vector<float> cpu_w;

    const bool trace = (std::getenv("BATTLEMAGE_QWEN4_TIMING") &&
                        std::getenv("BATTLEMAGE_QWEN4_TIMING")[0] == '1');
    const auto t_layer0 = std::chrono::high_resolution_clock::now();

    const bool gpu_kernel_compatible =
        (im.layer_src_types[static_cast<std::size_t>(il)].g ==
         im.layer_src_types[static_cast<std::size_t>(il)].u);

    std::uint8_t* arena = im.raw_arena ? static_cast<std::uint8_t*>(im.raw_arena->data()) : nullptr;
    // Promote any background-transcoded experts that finished since the last layer.
    im.poll_promotions();

    for (std::size_t i = 0; i < n; ++i) {
        const int ex = experts[i];
        const float w = weights[i];
        int slot = L.expert_slot[static_cast<std::size_t>(ex)];
        if (slot < 0 && gpu_kernel_compatible && im.raw_arena) {
            // Queue background transcode once seen twice (or if usage is already high).
            const float c = urow[ex];
            if (c >= 2.0f) {
                im.enqueue_promotion(il, ex, c);
            }
        }
        if (slot >= 0 && gpu_kernel_compatible && arena) {
            const std::uint64_t sbase = L.base_off + static_cast<std::uint64_t>(slot) * L.slot_size;
            GpuExp ge;
            ge.ex = ex;
            ge.w = w;
            ge.gp = sbase + L.g_off;
            ge.gs = ge.gp + L.g_packed_bytes;
            ge.up = sbase + L.u_off;
            ge.us = ge.up + L.u_packed_bytes;
            ge.dp = sbase + L.d_off;
            ge.ds = ge.dp + L.d_packed_bytes;
            gpu_list.push_back(ge);
            im.hits += 3;
        } else {
            cpu_idx.push_back(ex);
            cpu_w.push_back(w);
            im.misses += 3;
        }
    }

    std::fill(acc_out, acc_out + embd, 0.0f);
    const bool need_cpu = !cpu_idx.empty();
    bool gpu_ok = false;
    const auto tg0 = std::chrono::high_resolution_clock::now();
    if (!gpu_list.empty()) {
        im.ensure_gpu_staging(static_cast<std::size_t>(embd), 8);
        std::vector<std::uint32_t> desc_vec(gpu_list.size() * 16, 0);
        for (std::size_t i = 0; i < gpu_list.size(); ++i) {
            const auto& ge = gpu_list[i];
            auto put64 = [&](int at, std::uint64_t v) {
                desc_vec[i * 16 + at] = static_cast<std::uint32_t>(v & 0xFFFFFFFFu);
                desc_vec[i * 16 + at + 1] = static_cast<std::uint32_t>(v >> 32);
            };
            put64(0, ge.gp); put64(2, ge.gs);
            put64(4, ge.up); put64(6, ge.us);
            put64(8, ge.dp); put64(10, ge.ds);
            desc_vec[i * 16 + 12] = static_cast<std::uint32_t>(ge.ex);
            float w = ge.w;
            std::memcpy(&desc_vec[i * 16 + 13], &w, 4);
        }
        for (int k = 0; k < embd; ++k) im.x_host_f16[static_cast<std::size_t>(k)] = f32_to_fp16_bits(x[k]);
        auto& q = get_sycl_queue();
        q.memcpy(im.x_dev_f16.data(), im.x_host_f16.data(), static_cast<std::size_t>(embd) * sizeof(std::uint16_t));
        q.memcpy(im.desc_dev.data(), desc_vec.data(), desc_vec.size() * sizeof(std::uint32_t)).wait();
        kernel_moe_bmg_q4_f16(
            static_cast<const std::uint16_t*>(im.x_dev_f16.data()),
            arena,
            static_cast<const std::uint32_t*>(im.desc_dev.data()),
            static_cast<float*>(im.y_dev_f32.data()),
            gpu_list.size(), static_cast<std::size_t>(embd), static_cast<std::size_t>(n_ff));
        gpu_ok = true;
        ++im.gpu_batches;
        im.gpu_experts_launched += gpu_list.size();
    }
    if (trace) {
        const auto tg1 = std::chrono::high_resolution_clock::now();
        im.t_gpu_launch_ms += std::chrono::duration<double, std::milli>(tg1 - tg0).count();
    }
    if (il == 0 && im.verbose && trace) {
        std::cout << "  [MoE] hits=" << im.hits << " misses=" << im.misses
                  << " resident=" << im.raw_resident_experts << " promotes=" << im.promotes
                  << " swaps=" << im.swaps << " ram_hit=" << im.ram_hits
                  << " ram_miss=" << im.ram_misses
                  << " gpu_launch_ms=" << im.t_gpu_launch_ms
                  << " gpu_sync_ms=" << im.gpu_trace_ms
                  << " n_sync=" << im.total_sync_calls
                  << " gdn_h2d_ms=" << im.t_gdn_h2d_ms
                  << " gdn_kern_ms=" << im.t_gdn_kernel_ms << "\n";
        im.gpu_trace_ms = 0.0;
        im.t_gpu_launch_ms = 0.0;
        im.total_sync_calls = 0;
        im.t_gdn_h2d_ms = 0.0;
        im.t_gdn_kernel_ms = 0.0;
    }

    if (need_cpu) {
        ++im.cpu_batches;
        if (!im.run_cpu_microbatch(il, cpu_idx, cpu_w, x, acc_out, embd, n_ff)) return false;
    }

    if (gpu_ok) {
        const auto ts0 = std::chrono::high_resolution_clock::now();
        im.y_dev_f32.device_to_host(im.y_host_f32.data(), static_cast<std::size_t>(embd) * sizeof(float));
        for (int d = 0; d < embd; ++d) acc_out[d] += im.y_host_f32[static_cast<std::size_t>(d)];
        const auto ts1 = std::chrono::high_resolution_clock::now();
        if (trace) {
            const double dms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
            im.gpu_trace_ms += dms;
            im.moe_ms_acc += dms;
            ++im.total_sync_calls;
            ++im.moe_syncs_acc;
        }
    }
    if (trace) {
        const auto t_layer1 = std::chrono::high_resolution_clock::now();
        im.layer_hits_last = gpu_list.size();
        im.layer_misses_last = cpu_idx.size();
        im.layer_ms_last = std::chrono::duration<double, std::milli>(t_layer1 - t_layer0).count();
    }
    return true;
}

bool Qwen4GpuBackend::moe_layer_step(int il, const float* cur, int embd, int n_ff,
                                     int n_ff_sh, float lam, int prot, float* out) {
    Impl& im = *impl_;
    if (il < 0 || il >= im.n_layers || embd <= 0 || n_ff <= 0) return false;
    // Resolve per-layer weights once.
    if (im.moe_static.size() < static_cast<std::size_t>(im.n_layers)) {
        im.moe_static.resize(static_cast<std::size_t>(im.n_layers));
    }
    auto& ms = im.moe_static[static_cast<std::size_t>(il)];
    if (!ms.resolved) {
        const std::string lpfx = "blk." + std::to_string(il) + ".";
        auto R = [&](const std::string& n) -> const ResidentW* {
            auto it = im.resident.find(lpfx + n);
            return it == im.resident.end() ? nullptr : &it->second;
        };
        ms.router = R("ffn_gate_inp.weight");
        ms.sh_gate = R("ffn_gate_shexp.weight");
        ms.sh_up = R("ffn_up_shexp.weight");
        ms.sh_down = R("ffn_down_shexp.weight");
        if (!ms.router || !ms.sh_gate || !ms.sh_up || !ms.sh_down) return false;
        ms.resolved = true;
    }
    const ResidentW& wr = *ms.router;
    const ResidentW& wsg = *ms.sh_gate;
    const ResidentW& wsu = *ms.sh_up;
    const ResidentW& wsd = *ms.sh_down;
    const std::size_t embd_z = static_cast<std::size_t>(embd);
    const std::size_t ffn_z = static_cast<std::size_t>(n_ff);
    const std::size_t fsh_z = static_cast<std::size_t>(n_ff_sh);

    // Ensure staging buffers.
    if (im.moe_cur_f16.size() < embd_z * sizeof(std::uint16_t)) {
        im.moe_cur_f16 = Buffer(embd_z * sizeof(std::uint16_t));
    }
    if (im.moe_router_cap < wr.rows) {
        im.moe_router_dev = Buffer(wr.rows * sizeof(float));
        im.moe_router_host.resize(wr.rows);
        im.moe_router_cap = wr.rows;
    }
    if (im.moe_sh_cap < fsh_z) {
        im.moe_sh_gate_dev = Buffer(fsh_z * sizeof(float));
        im.moe_sh_up_dev = Buffer(fsh_z * sizeof(float));
        im.moe_sh_act_f16 = Buffer(fsh_z * sizeof(std::uint16_t));
        im.moe_sh_down_dev = Buffer(embd_z * sizeof(float));
        im.moe_out_host.resize(embd_z);
        im.moe_sh_cap = fsh_z;
    }
    if (im.moe_routed_dev.size() < embd_z * sizeof(float)) {
        im.moe_routed_dev = Buffer(embd_z * sizeof(float));
    }
    if (im.moe_out_dev.size() < embd_z * sizeof(float)) {
        im.moe_out_dev = Buffer(embd_z * sizeof(float));
    }
    // Pack cur→fp16 on host.
    if (im.x_host_f16.size() < embd_z) {
        im.x_host_f16.resize(embd_z);
        im.x_dev_f16 = Buffer(embd_z * sizeof(std::uint16_t));
    }
    for (int k = 0; k < embd; ++k) im.x_host_f16[static_cast<std::size_t>(k)] = f32_to_fp16_bits(cur[k]);
    // Also compute shexp gate scalar share = sigmoid(dot(cur, ffn_gate_inp_shexp)) on host.
    float share = 1.0f;
    {
        if (im.sh_gate_inp_vec.size() < static_cast<std::size_t>(im.n_layers)) {
            im.sh_gate_inp_vec.resize(static_cast<std::size_t>(im.n_layers));
        }
        auto& gv = im.sh_gate_inp_vec[static_cast<std::size_t>(il)];
        if (gv.empty() && im.model) {
            const std::string sn = "blk." + std::to_string(il) + ".ffn_gate_inp_shexp.weight";
            if (im.model->has_tensor(sn)) {
                std::vector<float> v;
                if (im.model->load_tensor_f32_rows(sn, 0, 1, v) && v.size() == embd_z) gv = std::move(v);
            }
        }
        if (!gv.empty()) {
            double sg = 0.0;
            for (int i = 0; i < embd; ++i) sg += static_cast<double>(cur[i]) * gv[static_cast<std::size_t>(i)];
            share = 1.0f / (1.0f + std::exp(-static_cast<float>(sg)));
        }
    }

    auto& q = get_sycl_queue();
    const auto* cur16 = static_cast<const std::uint16_t*>(im.moe_cur_f16.data());
    // Async copy (in-order queue orders subsequent kernels after it; host buffer is persistent).
    q.memcpy(im.moe_cur_f16.data(), im.x_host_f16.data(), embd_z * sizeof(std::uint16_t));

    // Phase A: enqueue router + shared expert chain; get event on router D2H copy.
    auto* router_dev = static_cast<float*>(im.moe_router_dev.data());
    kernel_linear_q4_f16_f32(
        cur16, static_cast<const std::uint32_t*>(wr.packed.data()),
        static_cast<const std::uint16_t*>(wr.scales.data()),
        nullptr, router_dev, 1, wr.cols, wr.rows);
    auto ev_router = q.memcpy(im.moe_router_host.data(), router_dev,
                              wr.rows * sizeof(float));
    // Shared expert: gate + up → swiglu → down (all on device, overlap with host routing).
    kernel_linear_q4_f16_f32(
        cur16, static_cast<const std::uint32_t*>(wsg.packed.data()),
        static_cast<const std::uint16_t*>(wsg.scales.data()),
        nullptr, static_cast<float*>(im.moe_sh_gate_dev.data()), 1, wsg.cols, wsg.rows);
    kernel_linear_q4_f16_f32(
        cur16, static_cast<const std::uint32_t*>(wsu.packed.data()),
        static_cast<const std::uint16_t*>(wsu.scales.data()),
        nullptr, static_cast<float*>(im.moe_sh_up_dev.data()), 1, wsu.cols, wsu.rows);
    kernel_moe_shexp_swiglu_f16(
        static_cast<const float*>(im.moe_sh_gate_dev.data()),
        static_cast<const float*>(im.moe_sh_up_dev.data()),
        static_cast<std::uint16_t*>(im.moe_sh_act_f16.data()), fsh_z);
    kernel_linear_q4_f16_f32(
        static_cast<const std::uint16_t*>(im.moe_sh_act_f16.data()),
        static_cast<const std::uint32_t*>(wsd.packed.data()),
        static_cast<const std::uint16_t*>(wsd.scales.data()),
        nullptr, static_cast<float*>(im.moe_sh_down_dev.data()), 1, wsd.cols, wsd.rows);

    // Wait only for router results (shared expert runs in parallel on GPU).
    ev_router.wait();

    // Phase B: routing on host (softmax + LocalMaxxer bias toward resident experts).
    const int n_exp = static_cast<int>(wr.rows);
    const int n_used = static_cast<int>(im.model->qwen4_config().n_expert_used);
    std::vector<float> raw_p(static_cast<std::size_t>(n_exp));
    std::vector<float> router_p(static_cast<std::size_t>(n_exp));
    float mx = -1e30f;
    for (int e = 0; e < n_exp; ++e) mx = std::max(mx, im.moe_router_host[static_cast<std::size_t>(e)]);
    double se = 0.0;
    for (int e = 0; e < n_exp; ++e) {
        const float pv = std::exp(im.moe_router_host[static_cast<std::size_t>(e)] - mx);
        raw_p[static_cast<std::size_t>(e)] = pv;
        router_p[static_cast<std::size_t>(e)] = pv;
        se += pv;
    }
    const float inv_se = se > 0.0 ? static_cast<float>(1.0 / se) : 0.0f;
    for (float& r : router_p) r *= inv_se;
    std::vector<int> order(static_cast<std::size_t>(n_exp));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const float ra = raw_p[static_cast<std::size_t>(a)];
        const float rb = raw_p[static_cast<std::size_t>(b)];
        if (ra != rb) return ra > rb;
        return a < b;
    });
    if (lam > 0.0f && n_used > 1 && prot < n_used) {
        float lo = raw_p[0], hi = raw_p[0];
        for (float v : raw_p) { lo = std::min(lo, v); hi = std::max(hi, v); }
        const float bias = lam * (hi - lo);
        const int keep = std::max(0, prot);
        if (bias > 0.0f) {
            std::vector<std::uint8_t> resident(static_cast<std::size_t>(n_exp), 0);
            for (int e = 0; e < n_exp; ++e) resident[static_cast<std::size_t>(e)] = im.is_expert_resident(il, e) ? 1 : 0;
            auto score = [&](int e) {
                const float s = raw_p[static_cast<std::size_t>(e)];
                return resident[static_cast<std::size_t>(e)] ? (s + bias) : s;
            };
            std::sort(order.begin() + keep, order.end(), [&](int a, int b) {
                const float sa = score(a), sb = score(b);
                if (sa != sb) return sa > sb;
                return a < b;
            });
        }
    }
    float* urow = im.usage.data() + static_cast<std::size_t>(il) * static_cast<std::size_t>(n_exp);
    const Impl::LayerSlots& L = im.layer_slots[static_cast<std::size_t>(il)];
    std::vector<int> sel(static_cast<std::size_t>(n_used));
    std::vector<float> wts(static_cast<std::size_t>(n_used));
    double wsum = 0.0;
    bool all_resident = true;
    for (int i = 0; i < n_used; ++i) {
        const int e = order[static_cast<std::size_t>(i)];
        sel[static_cast<std::size_t>(i)] = e;
        wts[static_cast<std::size_t>(i)] = router_p[static_cast<std::size_t>(e)];
        urow[e] += 1.0f;
        wsum += wts[static_cast<std::size_t>(i)];
        if (L.expert_slot[static_cast<std::size_t>(e)] < 0) all_resident = false;
    }
    if (!all_resident) {
        // Record usage for remaining experts and ask caller to use the hybrid path (avoid
        // double-counting: subtract what we already added, caller will re-add).
        for (int i = 0; i < n_used; ++i) urow[sel[static_cast<std::size_t>(i)]] -= 1.0f;
        q.wait(); // consume shared-expert work queued above
        return false;
    }
    if (wsum > 0.0) for (float& w : wts) w = static_cast<float>(w / wsum);
    // Any pending background promotions?
    im.poll_promotions();

    // Build descriptor & enqueue MoE kernel + combine, then single wait.
    const std::uint64_t sbase_arena = 0;
    (void)sbase_arena;
    const std::size_t desc_bytes = static_cast<std::size_t>(n_used) * 16 * sizeof(std::uint32_t);
    if (im.desc_dev.size() < desc_bytes) {
        im.desc_dev = Buffer(desc_bytes);
    }
    std::vector<std::uint32_t>& desc_vec = im.moe_desc_host;
    desc_vec.assign(static_cast<std::size_t>(n_used) * 16, 0);
    for (int i = 0; i < n_used; ++i) {
        const int e = sel[static_cast<std::size_t>(i)];
        const int slot = L.expert_slot[static_cast<std::size_t>(e)];
        const std::uint64_t sbase = L.base_off + static_cast<std::uint64_t>(slot) * L.slot_size;
        const std::uint64_t gp = sbase + L.g_off, gs = gp + L.g_packed_bytes;
        const std::uint64_t up = sbase + L.u_off, us = up + L.u_packed_bytes;
        const std::uint64_t dp = sbase + L.d_off, ds = dp + L.d_packed_bytes;
        auto put64 = [&](int at, std::uint64_t v) {
            desc_vec[static_cast<std::size_t>(i) * 16 + at] = static_cast<std::uint32_t>(v & 0xFFFFFFFFu);
            desc_vec[static_cast<std::size_t>(i) * 16 + at + 1] = static_cast<std::uint32_t>(v >> 32);
        };
        put64(0, gp); put64(2, gs);
        put64(4, up); put64(6, us);
        put64(8, dp); put64(10, ds);
        desc_vec[static_cast<std::size_t>(i) * 16 + 12] = static_cast<std::uint32_t>(e);
        float w = wts[static_cast<std::size_t>(i)];
        std::memcpy(&desc_vec[static_cast<std::size_t>(i) * 16 + 13], &w, 4);
    }
    // Async desc upload: in-order queue ensures the MoE kernel sees the copy; host vector persists.
    q.memcpy(im.desc_dev.data(), desc_vec.data(), desc_vec.size() * sizeof(std::uint32_t));
    kernel_moe_bmg_q4_f16(cur16, static_cast<const std::uint8_t*>(im.raw_arena->data()),
                          static_cast<const std::uint32_t*>(im.desc_dev.data()),
                          static_cast<float*>(im.moe_routed_dev.data()),
                          static_cast<std::size_t>(n_used), embd_z, ffn_z);
    kernel_moe_combine_f32(static_cast<const float*>(im.moe_routed_dev.data()),
                           static_cast<const float*>(im.moe_sh_down_dev.data()),
                           share, static_cast<float*>(im.moe_out_dev.data()), embd_z);
    q.memcpy(im.moe_out_host.data(), im.moe_out_dev.data(), embd_z * sizeof(float)).wait();
    std::memcpy(out, im.moe_out_host.data(), embd_z * sizeof(float));
    im.hits += static_cast<std::size_t>(n_used) * 3;
    return true;
}

std::size_t Qwen4GpuBackend::resident_bytes() const { return impl_->resident_total; }
std::size_t Qwen4GpuBackend::expert_cache_bytes() const { return impl_->raw_arena_used; }
std::size_t Qwen4GpuBackend::expert_misses() const { return impl_->misses; }
std::size_t Qwen4GpuBackend::expert_hits() const { return impl_->hits; }

} // namespace battlemage
#endif // BATTLEMAGE_USE_SYCL
