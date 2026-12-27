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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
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

// RAII pinned host USM buffer (sycl::malloc_host) for fast async H2D/D2H transfers.
// Always store as a member of Impl (never static) so it is freed before SYCLContext teardown.
template <typename T>
class PinnedBuf {
public:
    PinnedBuf() = default;
    ~PinnedBuf() { release(); }
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;
    PinnedBuf(PinnedBuf&& o) noexcept
        : ptr_(std::exchange(o.ptr_, nullptr)), cap_(std::exchange(o.cap_, 0)) {}
    PinnedBuf& operator=(PinnedBuf&& o) noexcept {
        if (this != &o) {
            release();
            ptr_ = std::exchange(o.ptr_, nullptr);
            cap_ = std::exchange(o.cap_, 0);
        }
        return *this;
    }
    void ensure(std::size_t n) {
        if (n <= cap_) return;
        release();
        if (has_sycl_gpu()) {
            auto& q = get_sycl_queue();
            ptr_ = sycl::malloc_host<T>(n, q);
            if (!ptr_) throw std::runtime_error("PinnedBuf: sycl::malloc_host failed");
        } else {
            ptr_ = static_cast<T*>(std::malloc(n * sizeof(T)));
            if (!ptr_) throw std::runtime_error("PinnedBuf: malloc failed");
        }
        cap_ = n;
    }
    void release() noexcept {
        if (!ptr_) return;
        if (has_sycl_gpu()) {
            auto& q = get_sycl_queue();
            try { q.wait(); } catch (...) {}
            sycl::free(ptr_, q);
        } else {
            std::free(ptr_);
        }
        ptr_ = nullptr;
        cap_ = 0;
    }
    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    std::size_t capacity() const noexcept { return cap_; }
    T& operator[](std::size_t i) noexcept { return ptr_[i]; }
    const T& operator[](std::size_t i) const noexcept { return ptr_[i]; }
private:
    T* ptr_ = nullptr;
    std::size_t cap_ = 0;
};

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
                                std::vector<std::uint32_t>& packed_all,
                                std::vector<std::uint16_t>& scales_all,
                                std::size_t& out_rows, std::size_t& out_cols) {
    const TensorInfo* ti = model->get_tensor_info(name);
    if (!ti || ti->dims.size() < 2) return false;
    const std::size_t rows = static_cast<std::size_t>(ti->dims[ti->dims.size() - 2]);
    const std::size_t cols = static_cast<std::size_t>(ti->dims[ti->dims.size() - 1]);
    if (rows == 0 || cols == 0 || (cols % BMG_QUANT_GROUP) != 0) return false;

    const std::size_t groups_per_row = cols / BMG_QUANT_GROUP;
    packed_all.resize(rows * groups_per_row * 4);
    scales_all.resize(rows * groups_per_row);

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
    out_rows = rows;
    out_cols = cols;
    return true;
}

bool can_fast_transcode(GGMLType t, std::size_t cols) {
    switch (t) {
        case GGMLType::Q4_0:
        case GGMLType::Q8_0:
        case GGMLType::IQ4_NL:
        case GGMLType::Q4_K:
        case GGMLType::Q5_K:
        case GGMLType::Q6_K:
        case GGMLType::IQ4_XS:
        case GGMLType::F32:
        case GGMLType::F16:
        case GGMLType::BF16:
            break;
        default:
            return false;
    }
    const std::size_t bs = GGUFReader::ggml_type_block_size(t);
    return bs > 0 && (cols % bs) == 0;
}

// 64-bit random-access binary file wrapper (handles >4 GiB .bmgq4 files on Windows).
class LargeBinaryFile {
public:
    LargeBinaryFile() = default;
    ~LargeBinaryFile() { close(); }
    LargeBinaryFile(const LargeBinaryFile&) = delete;
    LargeBinaryFile& operator=(const LargeBinaryFile&) = delete;

    bool is_open() const {
#ifdef _WIN32
        return h_ != INVALID_HANDLE_VALUE;
#else
        return fp_ != nullptr;
#endif
    }

    bool open_read(const std::string& path) {
        close();
#ifdef _WIN32
        h_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                         OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        return h_ != INVALID_HANDLE_VALUE;
#else
        fp_ = std::fopen(path.c_str(), "rb");
        return fp_ != nullptr;
#endif
    }

    bool open_readwrite_existing(const std::string& path) {
        close();
#ifdef _WIN32
        h_ = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                         OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        return h_ != INVALID_HANDLE_VALUE;
#else
        fp_ = std::fopen(path.c_str(), "r+b");
        return fp_ != nullptr;
#endif
    }

    bool create_readwrite(const std::string& path) {
        close();
#ifdef _WIN32
        h_ = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                         CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        return h_ != INVALID_HANDLE_VALUE;
#else
        fp_ = std::fopen(path.c_str(), "w+b");
        return fp_ != nullptr;
#endif
    }

    void close() {
#ifdef _WIN32
        if (h_ != INVALID_HANDLE_VALUE) {
            CloseHandle(h_);
            h_ = INVALID_HANDLE_VALUE;
        }
#else
        if (fp_) {
            std::fclose(fp_);
            fp_ = nullptr;
        }
#endif
    }

    std::uint64_t size() const {
        if (!is_open()) return 0;
#ifdef _WIN32
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(h_, &li) || li.QuadPart < 0) return 0;
        return static_cast<std::uint64_t>(li.QuadPart);
#else
        if (fseeko(fp_, 0, SEEK_END) != 0) return 0;
        const off_t pos = ftello(fp_);
        return pos > 0 ? static_cast<std::uint64_t>(pos) : 0;
#endif
    }

    bool read_at(std::uint64_t off, void* dst, std::size_t len) const {
        if (!is_open()) return false;
        if (len == 0) return true;
        auto* out = static_cast<std::uint8_t*>(dst);
#ifdef _WIN32
        LARGE_INTEGER li{};
        li.QuadPart = static_cast<LONGLONG>(off);
        if (!SetFilePointerEx(h_, li, nullptr, FILE_BEGIN)) return false;
        std::size_t done = 0;
        while (done < len) {
            const DWORD chunk = static_cast<DWORD>(std::min<std::size_t>(len - done, 1u << 28));
            DWORD got = 0;
            if (!ReadFile(h_, out + done, chunk, &got, nullptr) || got == 0) return false;
            done += got;
        }
        return true;
#else
        if (fseeko(fp_, static_cast<off_t>(off), SEEK_SET) != 0) return false;
        return std::fread(out, 1, len, fp_) == len;
#endif
    }

    bool write_at(std::uint64_t off, const void* src, std::size_t len) {
        if (!is_open()) return false;
        if (len == 0) return true;
        const auto* in = static_cast<const std::uint8_t*>(src);
#ifdef _WIN32
        LARGE_INTEGER li{};
        li.QuadPart = static_cast<LONGLONG>(off);
        if (!SetFilePointerEx(h_, li, nullptr, FILE_BEGIN)) return false;
        std::size_t done = 0;
        while (done < len) {
            const DWORD chunk = static_cast<DWORD>(std::min<std::size_t>(len - done, 1u << 28));
            DWORD put = 0;
            if (!WriteFile(h_, in + done, chunk, &put, nullptr) || put == 0) return false;
            done += put;
        }
        return true;
#else
        if (fseeko(fp_, static_cast<off_t>(off), SEEK_SET) != 0) return false;
        return std::fwrite(in, 1, len, fp_) == len;
#endif
    }

    void flush() {
        if (!is_open()) return;
#ifdef _WIN32
        FlushFileBuffers(h_);
#else
        std::fflush(fp_);
#endif
    }

private:
#ifdef _WIN32
    HANDLE h_ = INVALID_HANDLE_VALUE;
#else
    std::FILE* fp_ = nullptr;
#endif
};

struct ResidentCacheHeader {
    char magic[8];
    std::uint64_t fingerprint = 0;
    std::uint32_t count = 0;
    std::uint32_t reserved = 0;
    std::uint64_t total_payload_bytes = 0;
};
static_assert(sizeof(ResidentCacheHeader) == 32, "ResidentCacheHeader size");

struct ExpertCacheHeader {
    char magic[8];
    std::uint64_t fingerprint = 0;
    std::uint32_t n_layers = 0;
    std::uint32_t n_experts = 0;
    std::uint64_t slot_size_0 = 0;
};
static_assert(sizeof(ExpertCacheHeader) == 32, "ExpertCacheHeader size");

struct ExpertCacheIndexEntry {
    std::uint64_t file_offset = 0;
    std::uint32_t byte_size = 0;
    std::uint32_t flags = 0;
};
static_assert(sizeof(ExpertCacheIndexEntry) == 16, "ExpertCacheIndexEntry size");

std::uint64_t compute_model_fingerprint(const Model* model) {
    auto mix = [](std::uint64_t h, std::uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (i * 8)) & 0xFFull;
            h *= 1099511628211ull;
        }
        return h;
    };
    auto mix_str = [](std::uint64_t h, const std::string& s) {
        for (unsigned char c : s) {
            h ^= c;
            h *= 1099511628211ull;
        }
        h ^= 0xFFull;
        h *= 1099511628211ull;
        return h;
    };
    std::uint64_t h = 14695981039346656037ull;
    h = mix(h, 0x5157343000000001ull); // layout version
    const Qwen4Config& c = model->qwen4_config();
    h = mix(h, static_cast<std::uint64_t>(c.n_layers));
    h = mix(h, static_cast<std::uint64_t>(c.embd_dim));
    h = mix(h, static_cast<std::uint64_t>(c.vocab_size));
    h = mix(h, static_cast<std::uint64_t>(c.n_expert));
    h = mix(h, static_cast<std::uint64_t>(c.n_expert_used));
    h = mix(h, static_cast<std::uint64_t>(c.ffn_exp_dim));
    h = mix(h, static_cast<std::uint64_t>(c.ffn_shexp_dim));
    h = mix(h, static_cast<std::uint64_t>(c.hc_count));
    h = mix(h, static_cast<std::uint64_t>(c.hc_low_rank));
    h = mix(h, static_cast<std::uint64_t>(model->num_tensors()));
    if (!model->gguf_path().empty()) {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(model->gguf_path(), ec);
        if (!ec) h = mix(h, static_cast<std::uint64_t>(sz));
    }
    const int last_l = static_cast<int>(std::max<std::int64_t>(0, c.n_layers - 1));
    const std::string keys[] = {
        "output.weight",
        "blk.0.attn_qkv_gate.weight",
        "blk.0.ffn_gate_exps.weight",
        "blk." + std::to_string(last_l) + ".ffn_down_exps.weight"
    };
    for (const auto& k : keys) {
        if (const TensorInfo* ti = model->get_tensor_info(k)) {
            h = mix_str(h, k);
            h = mix(h, static_cast<std::uint64_t>(ti->type));
            h = mix(h, ti->size_bytes);
            for (std::int64_t d : ti->dims) h = mix(h, static_cast<std::uint64_t>(d));
        }
    }
    return h;
}

// 16 GB-safe default pinned BMG-Q4 spillover pool budget (0 if RAM is tight).
std::size_t default_pinned_spill_budget() {
#ifdef _WIN32
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (!GlobalMemoryStatusEx(&st)) return 0;
    const std::size_t avail_mb = static_cast<std::size_t>(st.ullAvailPhys >> 20);
    const std::size_t total_mb = static_cast<std::size_t>(st.ullTotalPhys >> 20);
    if (avail_mb <= 2560) return 0;
    const std::size_t mb = std::min({std::size_t(2560), avail_mb * 30 / 100, total_mb * 20 / 100});
    return mb << 20;
#else
    return 2048ull << 20;
#endif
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
    std::size_t vram_ex_hits = 0, spill_ex_hits = 0, disk_ex_hits = 0, cpu_ex_misses = 0;
    std::size_t cpu_batches = 0, gpu_batches = 0, promotes = 0, swaps = 0;
    std::size_t gpu_experts_launched = 0;
    double gpu_trace_ms = 0.0;
    double batch_ms_acc = 0.0, moe_ms_acc = 0.0;
    std::size_t batch_calls_acc = 0, moe_syncs_acc = 0;
    double t_gpu_launch_ms = 0.0;
    std::size_t total_sync_calls = 0;

    // ---- Disk cache (.bmgq4) state ----
    bool bmg_cache_enabled = true;
    std::uint64_t model_fingerprint = 0;
    std::string resident_cache_path;
    std::string expert_cache_path;
    PinnedBuf<std::uint8_t> io_stage;

    LargeBinaryFile exp_disk_file;
    std::mutex exp_disk_mu;
    std::vector<ExpertCacheIndexEntry> exp_disk_index;
    std::uint64_t exp_disk_end = 0;
    bool exp_disk_open = false;
    bool exp_disk_dirty = false;

    // ---- VRAM scratch ring (inside raw_arena) for spillover streaming ----
    std::uint64_t scratch_base_off = 0;
    std::size_t scratch_slot_size = 0;
    int scratch_n_slots = 0;

    // ---- Bounded pinned host BMG-Q4 spillover pool (LRU) ----
    PinnedBuf<std::uint8_t> spill_pool;
    std::size_t spill_slot_size = 0;
    int spill_n_slots = 0;
    std::vector<std::uint64_t> spill_owner;
    std::unordered_map<std::uint64_t, int> spill_map;
    std::list<int> spill_lru;
    std::vector<std::list<int>::iterator> spill_lru_it;
    std::vector<std::uint64_t> spill_touch_seq;
    std::uint64_t spill_seq_counter = 0;

    static std::uint64_t spill_key(int il, int ex) {
        return (static_cast<std::uint64_t>(il) << 24) | static_cast<std::uint64_t>(ex);
    }

    void close_expert_disk_cache() {
        flush_expert_disk_index();
        std::lock_guard<std::mutex> lk(exp_disk_mu);
        exp_disk_file.close();
        exp_disk_open = false;
        exp_disk_dirty = false;
        exp_disk_index.clear();
        exp_disk_end = 0;
    }

    void open_expert_disk_cache() {
        close_expert_disk_cache();
        if (!bmg_cache_enabled || expert_cache_path.empty() || !raw_arena ||
            layer_slots.empty() || n_layers <= 0 || n_experts <= 0) {
            return;
        }
        const std::size_t slot0 = layer_slots[0].slot_size;
        if (slot0 == 0) return;
        const std::size_t total_entries = static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(n_experts);
        const std::uint64_t header_bytes = sizeof(ExpertCacheHeader) +
                                           static_cast<std::uint64_t>(total_entries) * sizeof(ExpertCacheIndexEntry);
        std::lock_guard<std::mutex> lk(exp_disk_mu);
        bool valid = false;
        if (exp_disk_file.open_readwrite_existing(expert_cache_path)) {
            const std::uint64_t fsz = exp_disk_file.size();
            ExpertCacheHeader hdr{};
            if (fsz >= header_bytes && exp_disk_file.read_at(0, &hdr, sizeof(hdr)) &&
                std::memcmp(hdr.magic, "BMGE0001", 8) == 0 &&
                hdr.fingerprint == model_fingerprint &&
                hdr.n_layers == static_cast<std::uint32_t>(n_layers) &&
                hdr.n_experts == static_cast<std::uint32_t>(n_experts) &&
                hdr.slot_size_0 == slot0) {
                exp_disk_index.resize(total_entries);
                if (exp_disk_file.read_at(sizeof(hdr), exp_disk_index.data(),
                                          total_entries * sizeof(ExpertCacheIndexEntry))) {
                    std::size_t valid_count = 0;
                    for (int il = 0; il < n_layers; ++il) {
                        const std::size_t sz = layer_slots[static_cast<std::size_t>(il)].slot_size;
                        for (int ex = 0; ex < n_experts; ++ex) {
                            auto& ent = exp_disk_index[static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts) +
                                                       static_cast<std::size_t>(ex)];
                            if (ent.file_offset >= header_bytes && ent.byte_size == sz &&
                                ent.file_offset + ent.byte_size <= fsz) {
                                ++valid_count;
                            } else {
                                ent = ExpertCacheIndexEntry{};
                            }
                        }
                    }
                    exp_disk_end = fsz;
                    exp_disk_open = true;
                    valid = true;
                    if (verbose) {
                        std::cout << "Qwen4GpuBackend: opened expert disk cache " << expert_cache_path
                                  << " (" << valid_count << "/" << total_entries << " cached experts, "
                                  << (fsz / (1024.0 * 1024.0)) << " MiB)\n";
                    }
                }
            }
            if (!valid) exp_disk_file.close();
        }
        if (!valid) {
            if (!exp_disk_file.create_readwrite(expert_cache_path)) {
                if (verbose) std::cerr << "Qwen4GpuBackend: failed to create " << expert_cache_path << "\n";
                return;
            }
            ExpertCacheHeader hdr{};
            std::memcpy(hdr.magic, "BMGE0001", 8);
            hdr.fingerprint = model_fingerprint;
            hdr.n_layers = static_cast<std::uint32_t>(n_layers);
            hdr.n_experts = static_cast<std::uint32_t>(n_experts);
            hdr.slot_size_0 = slot0;
            exp_disk_index.assign(total_entries, ExpertCacheIndexEntry{});
            if (!exp_disk_file.write_at(0, &hdr, sizeof(hdr)) ||
                !exp_disk_file.write_at(sizeof(hdr), exp_disk_index.data(),
                                        total_entries * sizeof(ExpertCacheIndexEntry))) {
                exp_disk_file.close();
                exp_disk_index.clear();
                return;
            }
            exp_disk_file.flush();
            exp_disk_end = header_bytes;
            exp_disk_open = true;
            exp_disk_dirty = false;
        }
    }

    bool has_expert_on_disk(int il, int ex) const {
        if (!exp_disk_open || il < 0 || il >= n_layers || ex < 0 || ex >= n_experts) return false;
        const auto& ent = exp_disk_index[static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts) +
                                         static_cast<std::size_t>(ex)];
        return ent.file_offset != 0 && ent.byte_size > 0;
    }

    std::uint64_t expert_disk_offset(int il, int ex) const {
        if (!exp_disk_open || il < 0 || il >= n_layers || ex < 0 || ex >= n_experts) return 0;
        return exp_disk_index[static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts) +
                              static_cast<std::size_t>(ex)].file_offset;
    }

    bool read_expert_from_disk(int il, int ex, std::uint8_t* dst, std::size_t expected_size) {
        std::lock_guard<std::mutex> lk(exp_disk_mu);
        if (!exp_disk_open || il < 0 || il >= n_layers || ex < 0 || ex >= n_experts) return false;
        const auto& ent = exp_disk_index[static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts) +
                                         static_cast<std::size_t>(ex)];
        if (ent.file_offset == 0 || ent.byte_size != expected_size) return false;
        return exp_disk_file.read_at(ent.file_offset, dst, expected_size);
    }

    bool append_expert_to_disk(int il, int ex, const std::uint8_t* src, std::size_t size) {
        std::lock_guard<std::mutex> lk(exp_disk_mu);
        if (!exp_disk_open || il < 0 || il >= n_layers || ex < 0 || ex >= n_experts || size == 0) return false;
        const std::size_t idx = static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts) +
                                static_cast<std::size_t>(ex);
        if (exp_disk_index[idx].file_offset != 0) return true;
        if (!exp_disk_file.write_at(exp_disk_end, src, size)) return false;
        exp_disk_index[idx].file_offset = exp_disk_end;
        exp_disk_index[idx].byte_size = static_cast<std::uint32_t>(size);
        exp_disk_index[idx].flags = 0;
        exp_disk_end += size;
        exp_disk_dirty = true;
        return true;
    }

    void flush_expert_disk_index() {
        std::lock_guard<std::mutex> lk(exp_disk_mu);
        if (!exp_disk_open || !exp_disk_dirty || exp_disk_index.empty()) return;
        ExpertCacheHeader hdr{};
        std::memcpy(hdr.magic, "BMGE0001", 8);
        hdr.fingerprint = model_fingerprint;
        hdr.n_layers = static_cast<std::uint32_t>(n_layers);
        hdr.n_experts = static_cast<std::uint32_t>(n_experts);
        hdr.slot_size_0 = layer_slots.empty() ? 0 : layer_slots[0].slot_size;
        if (exp_disk_file.write_at(0, &hdr, sizeof(hdr)) &&
            exp_disk_file.write_at(sizeof(hdr), exp_disk_index.data(),
                                   exp_disk_index.size() * sizeof(ExpertCacheIndexEntry))) {
            exp_disk_file.flush();
            exp_disk_dirty = false;
        }
    }

    void release_spill_pool() {
        spill_pool.release();
        spill_slot_size = 0;
        spill_n_slots = 0;
        spill_owner.clear();
        spill_map.clear();
        spill_lru.clear();
        spill_lru_it.clear();
        spill_touch_seq.clear();
        spill_seq_counter = 0;
    }

    void init_spill_pool(std::size_t budget_bytes, std::size_t slot_size) {
        release_spill_pool();
        if (budget_bytes == 0 || slot_size == 0) return;
        int slots = static_cast<int>(budget_bytes / slot_size);
        while (slots >= 8) {
            try {
                spill_pool.ensure(static_cast<std::size_t>(slots) * slot_size);
                spill_slot_size = slot_size;
                spill_n_slots = slots;
                spill_owner.assign(static_cast<std::size_t>(slots), UINT64_MAX);
                spill_lru_it.resize(static_cast<std::size_t>(slots));
                spill_touch_seq.assign(static_cast<std::size_t>(slots), 0);
                spill_seq_counter = 1;
                spill_lru.clear();
                spill_map.clear();
                for (int s = 0; s < slots; ++s) {
                    spill_lru.push_back(s);
                    spill_lru_it[static_cast<std::size_t>(s)] = std::prev(spill_lru.end());
                }
                return;
            } catch (const std::exception&) {
                spill_pool.release();
                slots /= 2;
            }
        }
    }

    std::uint8_t* spill_find(int il, int ex) {
        if (spill_n_slots <= 0) return nullptr;
        auto it = spill_map.find(spill_key(il, ex));
        if (it == spill_map.end()) return nullptr;
        const int s = it->second;
        spill_lru.splice(spill_lru.end(), spill_lru, spill_lru_it[static_cast<std::size_t>(s)]);
        spill_touch_seq[static_cast<std::size_t>(s)] = spill_seq_counter;
        return spill_pool.data() + static_cast<std::size_t>(s) * spill_slot_size;
    }

    std::pair<int, std::uint8_t*> spill_alloc(int il, int ex) {
        if (spill_n_slots <= 0) return {-1, nullptr};
        const std::uint64_t k = spill_key(il, ex);
        auto existing = spill_map.find(k);
        if (existing != spill_map.end()) {
            const int s = existing->second;
            spill_lru.splice(spill_lru.end(), spill_lru, spill_lru_it[static_cast<std::size_t>(s)]);
            spill_touch_seq[static_cast<std::size_t>(s)] = spill_seq_counter;
            return {s, spill_pool.data() + static_cast<std::size_t>(s) * spill_slot_size};
        }
        int chosen = -1;
        for (int s : spill_lru) {
            if (spill_owner[static_cast<std::size_t>(s)] == UINT64_MAX) {
                chosen = s;
                break;
            }
        }
        if (chosen < 0) {
            for (int s : spill_lru) {
                if (spill_touch_seq[static_cast<std::size_t>(s)] != spill_seq_counter) {
                    chosen = s;
                    break;
                }
            }
        }
        if (chosen < 0) return {-1, nullptr};
        const std::uint64_t old_k = spill_owner[static_cast<std::size_t>(chosen)];
        if (old_k != UINT64_MAX) spill_map.erase(old_k);
        spill_owner[static_cast<std::size_t>(chosen)] = k;
        spill_map[k] = chosen;
        spill_lru.splice(spill_lru.end(), spill_lru, spill_lru_it[static_cast<std::size_t>(chosen)]);
        spill_touch_seq[static_cast<std::size_t>(chosen)] = spill_seq_counter;
        return {chosen, spill_pool.data() + static_cast<std::size_t>(chosen) * spill_slot_size};
    }

    void spill_insert(int il, int ex, const std::uint8_t* data, std::size_t size) {
        if (spill_n_slots <= 0 || !data || size > spill_slot_size) return;
        auto pr = spill_alloc(il, ex);
        if (pr.first >= 0 && pr.second) {
            std::memcpy(pr.second, data, size);
        }
    }

    bool load_or_build_residents(const std::vector<std::string>& valid_names) {
        const auto t0 = std::chrono::high_resolution_clock::now();
        const bool verbose_tensors = (std::getenv("BATTLEMAGE_VERBOSE_LOAD") &&
                                      std::getenv("BATTLEMAGE_VERBOSE_LOAD")[0] == '1');
        // Try loading from qwen4-resident.bmgq4 first.
        if (bmg_cache_enabled && !resident_cache_path.empty()) {
            LargeBinaryFile rf;
            if (rf.open_read(resident_cache_path)) {
                const std::uint64_t fsz = rf.size();
                ResidentCacheHeader hdr{};
                if (fsz >= sizeof(hdr) && rf.read_at(0, &hdr, sizeof(hdr)) &&
                    std::memcmp(hdr.magic, "BMGR0001", 8) == 0 &&
                    hdr.fingerprint == model_fingerprint &&
                    hdr.count == static_cast<std::uint32_t>(valid_names.size()) &&
                    fsz == sizeof(hdr) + hdr.total_payload_bytes) {
                    auto& q = get_sycl_queue();
                    std::uint64_t off = sizeof(hdr);
                    bool ok = true;
                    std::size_t total_bytes = 0;
                    for (std::uint32_t i = 0; i < hdr.count; ++i) {
                        std::uint32_t nlen = 0;
                        if (off + 4 > fsz || !rf.read_at(off, &nlen, 4) || nlen == 0 || nlen > 512) { ok = false; break; }
                        off += 4;
                        std::string tname(nlen, '\0');
                        if (off + nlen + 32 > fsz || !rf.read_at(off, tname.data(), nlen)) { ok = false; break; }
                        off += nlen;
                        if (tname != valid_names[i]) { ok = false; break; }
                        std::uint64_t meta[4] = {0, 0, 0, 0};
                        if (!rf.read_at(off, meta, 32)) { ok = false; break; }
                        off += 32;
                        const std::size_t rows = static_cast<std::size_t>(meta[0]);
                        const std::size_t cols = static_cast<std::size_t>(meta[1]);
                        const std::size_t pbytes = static_cast<std::size_t>(meta[2]);
                        const std::size_t sbytes = static_cast<std::size_t>(meta[3]);
                        if (off + pbytes + sbytes > fsz || pbytes == 0 || sbytes == 0) { ok = false; break; }
                        io_stage.ensure(std::max(pbytes, sbytes));
                        if (!rf.read_at(off, io_stage.data(), pbytes)) { ok = false; break; }
                        off += pbytes;
                        ResidentW rw;
                        rw.rows = rows;
                        rw.cols = cols;
                        rw.packed = Buffer(pbytes);
                        q.memcpy(rw.packed.data(), io_stage.data(), pbytes).wait();
                        if (!rf.read_at(off, io_stage.data(), sbytes)) { ok = false; break; }
                        off += sbytes;
                        rw.scales = Buffer(sbytes);
                        q.memcpy(rw.scales.data(), io_stage.data(), sbytes).wait();
                        total_bytes += rw.bytes();
                        resident.emplace(std::move(tname), std::move(rw));
                    }
                    if (ok && off == fsz) {
                        resident_total = total_bytes;
                        const auto t1 = std::chrono::high_resolution_clock::now();
                        if (verbose) {
                            std::cout << "Qwen4GpuBackend: loaded " << resident.size()
                                      << " resident tensors (" << (resident_total / (1024.0 * 1024.0))
                                      << " MiB) from cache in "
                                      << std::chrono::duration<double, std::milli>(t1 - t0).count() << " ms\n";
                        }
                        return true;
                    }
                    resident.clear();
                    resident_total = 0;
                }
            }
        }

        // Cache miss/disabled: build in parallel using im.pool and save atomically.
        const std::string tmp_path = resident_cache_path + ".tmp";
        LargeBinaryFile wf;
        bool write_cache = bmg_cache_enabled && !resident_cache_path.empty() && wf.create_readwrite(tmp_path);
        std::uint64_t woff = sizeof(ResidentCacheHeader);
        if (write_cache) {
            ResidentCacheHeader placeholder{};
            std::memcpy(placeholder.magic, "BMGR0001", 8);
            if (!wf.write_at(0, &placeholder, sizeof(placeholder))) write_cache = false;
        }
        auto& q = get_sycl_queue();
        std::vector<std::uint32_t> packed_all;
        std::vector<std::uint16_t> scales_all;
        std::uint32_t built_count = 0;
        for (const auto& name : valid_names) {
            const TensorInfo* ti = model->get_tensor_info(name);
            if (!ti || ti->dims.size() < 2) continue;
            const std::size_t rows = static_cast<std::size_t>(ti->dims[ti->dims.size() - 2]);
            const std::size_t cols = static_cast<std::size_t>(ti->dims[ti->dims.size() - 1]);
            bool built = false;
            if (can_fast_transcode(ti->type, cols)) {
                const std::size_t bs = GGUFReader::ggml_type_block_size(ti->type);
                const std::size_t bb = GGUFReader::ggml_type_block_bytes(ti->type);
                const std::size_t row_bytes = (cols / bs) * bb;
                const std::size_t raw_bytes = rows * row_bytes;
                if (const std::uint8_t* raw = model->tensor_raw_ptr(name, 0, raw_bytes)) {
                    const std::size_t groups_per_row = cols / BMG_QUANT_GROUP;
                    packed_all.resize(rows * groups_per_row * 4);
                    scales_all.resize(rows * groups_per_row);
                    constexpr std::size_t CHUNK_ROWS = 256;
                    const std::size_t n_chunks = (rows + CHUNK_ROWS - 1) / CHUNK_ROWS;
                    pool->parallel_for(n_chunks, [&](std::size_t ci) {
                        const std::size_t r0 = ci * CHUNK_ROWS;
                        const std::size_t nr = std::min(CHUNK_ROWS, rows - r0);
                        transcode_gguf_to_bmg_q4(
                            ti->type, raw + r0 * row_bytes, nr, cols,
                            packed_all.data() + r0 * groups_per_row * 4,
                            scales_all.data() + r0 * groups_per_row);
                    });
                    built = true;
                }
            }
            std::size_t out_rows = rows, out_cols = cols;
            if (!built) {
                if (!build_resident_from_tensor(model, name, packed_all, scales_all, out_rows, out_cols)) {
                    if (write_cache) { wf.close(); std::remove(tmp_path.c_str()); write_cache = false; }
                    continue;
                }
            }
            const std::size_t pbytes = packed_all.size() * sizeof(std::uint32_t);
            const std::size_t sbytes = scales_all.size() * sizeof(std::uint16_t);
            io_stage.ensure(std::max(pbytes, sbytes));
            ResidentW rw;
            rw.rows = out_rows;
            rw.cols = out_cols;
            rw.packed = Buffer(pbytes);
            std::memcpy(io_stage.data(), packed_all.data(), pbytes);
            q.memcpy(rw.packed.data(), io_stage.data(), pbytes).wait();
            rw.scales = Buffer(sbytes);
            std::memcpy(io_stage.data(), scales_all.data(), sbytes);
            q.memcpy(rw.scales.data(), io_stage.data(), sbytes).wait();
            if (write_cache) {
                const std::uint32_t nlen = static_cast<std::uint32_t>(name.size());
                const std::uint64_t meta[4] = {out_rows, out_cols, pbytes, sbytes};
                if (!wf.write_at(woff, &nlen, 4) ||
                    !wf.write_at(woff + 4, name.data(), nlen) ||
                    !wf.write_at(woff + 4 + nlen, meta, 32) ||
                    !wf.write_at(woff + 4 + nlen + 32, packed_all.data(), pbytes) ||
                    !wf.write_at(woff + 4 + nlen + 32 + pbytes, scales_all.data(), sbytes)) {
                    wf.close();
                    std::remove(tmp_path.c_str());
                    write_cache = false;
                } else {
                    woff += 4 + nlen + 32 + pbytes + sbytes;
                }
            }
            resident_total += rw.bytes();
            if (verbose_tensors) {
                std::cout << "  [GPU resident] " << name << " [" << out_rows << "x" << out_cols
                          << "] " << (rw.bytes() / (1024.0 * 1024.0)) << " MiB\n";
            }
            resident.emplace(name, std::move(rw));
            ++built_count;
        }
        if (write_cache) {
            ResidentCacheHeader hdr{};
            std::memcpy(hdr.magic, "BMGR0001", 8);
            hdr.fingerprint = model_fingerprint;
            hdr.count = built_count;
            hdr.reserved = 0;
            hdr.total_payload_bytes = woff - sizeof(ResidentCacheHeader);
            if (wf.write_at(0, &hdr, sizeof(hdr))) {
                wf.flush();
                wf.close();
                std::remove(resident_cache_path.c_str());
                std::rename(tmp_path.c_str(), resident_cache_path.c_str());
            } else {
                wf.close();
                std::remove(tmp_path.c_str());
                write_cache = false;
            }
        }
        const auto t1 = std::chrono::high_resolution_clock::now();
        if (verbose) {
            std::cout << "Qwen4GpuBackend: built " << resident.size()
                      << " resident tensors (" << (resident_total / (1024.0 * 1024.0))
                      << " MiB) in " << std::chrono::duration<double, std::milli>(t1 - t0).count()
                      << " ms" << (write_cache ? " [saved cache]\n" : "\n");
        }
        return !resident.empty();
    }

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
    Buffer gdn_out_dev;  // staging for state-update output (n_v*S floats)
    Buffer gdn_norm_f16; // fp16 normed activation for ssm_out
    Buffer gdn_final_out;// fp32 ssm_out output (embd floats)
    std::size_t gdn_out_cap = 0, gdn_norm_cap = 0, gdn_final_cap = 0;
    // Fused GDN layer staging:
    Buffer gdn_qkvz_dev, gdn_ba_dev, gdn_qn_dev, gdn_kn_dev, gdn_vc_dev, gdn_beta_dev,
           gdn_gate_dev;
    std::size_t gdn_qkvz_cap = 0, gdn_ba_cap = 0;
    std::vector<float> gdn_pack_host;
    // Cached per-layer constant GDN weights on device: [conv_w, dt, a, ssm_norm] + ResidentW ptrs.
    struct GdnStatic {
        std::unique_ptr<Buffer> buf;
        std::size_t floats = 0;
        const ResidentW* wqkv = nullptr;
        const ResidentW* wba = nullptr;
        const ResidentW* wout = nullptr;
        bool resolved = false;
    };
    std::vector<GdnStatic> gdn_static;

    // GPU QSA KV caches (fp32) per layer and staging buffers.
    struct QsaLayer {
        std::unique_ptr<Buffer> k, v;
        std::size_t cap_tok = 0;
    };
    struct QsaStatic {
        const ResidentW* wq = nullptr;
        const ResidentW* wk = nullptr;
        const ResidentW* wv = nullptr;
        const ResidentW* wo = nullptr;
        const ResidentW* w_idx_k = nullptr;
        const ResidentW* w_idx_q = nullptr;
        bool resolved = false;
    };
    std::vector<QsaLayer> qsa_layers;
    std::vector<QsaStatic> qsa_static;
    Buffer qsa_in_dev, qsa_mask_dev, qsa_out_dev, qsa_proj_dev, qsa_gated_f16;
    std::size_t qsa_in_cap = 0, qsa_mask_cap = 0, qsa_out_cap = 0, qsa_proj_cap = 0, qsa_gated_cap = 0;
    PinnedBuf<float> qsa_proj_host, qsa_in_host;
    PinnedBuf<std::uint8_t> qsa_mask_host;

    // HC merged-mix staging buffers (reused across layers).
    Buffer hc_emb_dev, hc_res_dev, hc_x_f16, hc_x_f32, hc_down_out, hc_lo_f16,
           hc_inject, hc_gate_out, hc_mixed, hc_mixed_f16;
    PinnedBuf<float> emb_host, res_hc_host, hc_inject_host, hc_mixed_host;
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
        std::unique_ptr<Buffer> gate_inp_shexp_dev;
        bool resolved = false;
    };
    std::vector<MoeStatic> moe_static;
    Buffer moe_cur_f16, moe_router_dev, moe_sh_gate_dev, moe_sh_up_dev,
           moe_sh_act_f16, moe_sh_down_dev, moe_routed_dev, moe_out_dev, moe_cpu_dev;
    std::size_t moe_sh_cap = 0, moe_router_cap = 0, moe_desc_stride_u32 = 0;
    PinnedBuf<float> moe_router_host, moe_out_host, moe_cpu_host;
    PinnedBuf<std::uint32_t> moe_desc_host_ring; // per-layer slice avoids async DMA aliasing
    // Cache of ffn_gate_inp_shexp vectors per layer (embd floats each).
    std::vector<std::vector<float>> sh_gate_inp_vec;
    // Reusable routing scratch buffers (zero per-layer heap allocs).
    std::vector<float> route_raw_p, route_p;
    std::vector<int> route_order;
    std::vector<std::uint8_t> route_res;

    // LM head staging.
    const ResidentW* lm_head_w = nullptr;
    Buffer lm_out_dev;
    std::size_t lm_out_cap = 0;
    PinnedBuf<float> lm_out_host;

    std::unique_ptr<ExpertPool> pool;

    // GPU staging (pinned USM host buffers for fast async transfers).
    Buffer x_dev_f16;
    Buffer y_dev_f32;
    Buffer desc_dev;
    PinnedBuf<std::uint16_t> x_host_f16;
    PinnedBuf<float> y_host_f32;

    static std::uint64_t ram_key(int il, int ex, int kind) {
        return (static_cast<std::uint64_t>(il) << 24) |
               (static_cast<std::uint64_t>(ex) << 2) |
               static_cast<std::uint64_t>(kind);
    }

    void ensure_gpu_staging(std::size_t embd, std::size_t max_experts) {
        if (x_dev_f16.size() < embd * sizeof(std::uint16_t)) {
            x_dev_f16 = Buffer(embd * sizeof(std::uint16_t));
        }
        x_host_f16.ensure(embd);
        if (y_dev_f32.size() < embd * sizeof(float)) {
            y_dev_f32 = Buffer(embd * sizeof(float));
        }
        y_host_f32.ensure(embd);
        const std::size_t desc_bytes = max_experts * 16 * sizeof(std::uint32_t);
        if (desc_dev.size() < desc_bytes) {
            desc_dev = Buffer(desc_bytes);
        }
    }

    void ensure_hc_buffers(int hc, int embd, int hc_lr, std::size_t n_total) {
        const std::size_t hc_dim = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
        if (hc_emb_dev.size() < static_cast<std::size_t>(embd) * sizeof(float)) {
            hc_emb_dev = Buffer(static_cast<std::size_t>(embd) * sizeof(float));
            emb_host.ensure(static_cast<std::size_t>(embd));
        }
        if (hc_res_dev.size() < hc_dim * sizeof(float)) {
            hc_res_dev = Buffer(hc_dim * sizeof(float));
            res_hc_host.ensure(hc_dim);
        }
        if (hc_x_f16.size() < hc_dim * sizeof(std::uint16_t)) {
            hc_x_f16 = Buffer(hc_dim * sizeof(std::uint16_t));
        }
        if (hc_x_f32.size() < hc_dim * sizeof(float)) {
            hc_x_f32 = Buffer(hc_dim * sizeof(float));
        }
        if (hc_down_out.size() < n_total * sizeof(float)) {
            hc_down_out = Buffer(n_total * sizeof(float));
        }
        if (hc_lo_f16.size() < static_cast<std::size_t>(hc_lr) * sizeof(std::uint16_t)) {
            hc_lo_f16 = Buffer(static_cast<std::size_t>(hc_lr) * sizeof(std::uint16_t));
        }
        if (hc_inject.size() < static_cast<std::size_t>(hc) * sizeof(float)) {
            hc_inject = Buffer(static_cast<std::size_t>(hc) * sizeof(float));
            hc_inject_host.ensure(static_cast<std::size_t>(hc));
        }
        if (hc_gate_out.size() < hc_dim * sizeof(float)) {
            hc_gate_out = Buffer(hc_dim * sizeof(float));
        }
        if (hc_mixed.size() < static_cast<std::size_t>(embd) * sizeof(float)) {
            hc_mixed = Buffer(static_cast<std::size_t>(embd) * sizeof(float));
            hc_mixed_host.ensure(static_cast<std::size_t>(embd));
        }
        if (hc_mixed_f16.size() < static_cast<std::size_t>(embd) * sizeof(std::uint16_t)) {
            hc_mixed_f16 = Buffer(static_cast<std::size_t>(embd) * sizeof(std::uint16_t));
        }
    }

    // Grow QSA K/V device cache without losing previously written rows [0..pos).
    void ensure_qsa_kv(QsaLayer& L, std::size_t pos, std::size_t total_tok, std::size_t kv_dim) {
        if (L.cap_tok >= total_tok) return;
        const std::size_t new_cap = std::max<std::size_t>({total_tok + 256, L.cap_tok * 2, std::size_t(512)});
        auto new_k = std::make_unique<Buffer>(new_cap * kv_dim * sizeof(float));
        auto new_v = std::make_unique<Buffer>(new_cap * kv_dim * sizeof(float));
        if (L.k && L.v && L.cap_tok > 0 && pos > 0) {
            const std::size_t copy_bytes = std::min<std::size_t>(pos, L.cap_tok) * kv_dim * sizeof(float);
            auto& q = get_sycl_queue();
            q.memcpy(new_k->data(), L.k->data(), copy_bytes);
            q.memcpy(new_v->data(), L.v->data(), copy_bytes).wait();
        }
        L.k = std::move(new_k);
        L.v = std::move(new_v);
        L.cap_tok = new_cap;
    }

    // Enqueue HC mix reading `hc_res_dev`, leaving `hc_inject`, optional `hc_mixed` (f32),
    // and `out_f16` (fp16) on device with zero waits.
    bool enqueue_hc_mix_dev(const std::string& prefix, const float* w_norm, bool has_inject,
                            int hc, int embd, int hc_lr, float eps,
                            bool write_f32, std::uint16_t* out_f16) {
        auto hc_it = hc_cache.find(prefix);
        const ResidentW* wd_p = nullptr;
        const ResidentW* wu_p = nullptr;
        if (hc_it == hc_cache.end()) {
            const std::string down_name = has_inject ? (prefix + "down_inject.weight")
                                                     : (prefix + "down.weight");
            const std::string up_name = prefix + "up.weight";
            auto it_d = resident.find(down_name);
            auto it_u = resident.find(up_name);
            if (it_d == resident.end() || it_u == resident.end()) return false;
            HcWeights hw{&it_d->second, &it_u->second};
            hc_cache.emplace(prefix, hw);
            wd_p = hw.down;
            wu_p = hw.up;
        } else {
            wd_p = hc_it->second.down;
            wu_p = hc_it->second.up;
        }
        const ResidentW& wd = *wd_p;
        const ResidentW& wu = *wu_p;
        const std::size_t hc_dim = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
        const std::size_t n_total = static_cast<std::size_t>(hc_lr) +
                                    (has_inject ? static_cast<std::size_t>(hc) : 0);
        if (wd.rows != n_total || wd.cols != hc_dim ||
            wu.rows != hc_dim || wu.cols != static_cast<std::size_t>(hc_lr)) {
            return false;
        }
        ensure_hc_buffers(hc, embd, hc_lr, n_total);
        auto nit = hc_norm_dev.find(prefix);
        if (nit == hc_norm_dev.end() || nit->second->size() < hc_dim * sizeof(float)) {
            auto buf = std::make_unique<Buffer>(hc_dim * sizeof(float));
            buf->host_to_device(w_norm, hc_dim * sizeof(float));
            hc_norm_dev[prefix] = std::move(buf);
            nit = hc_norm_dev.find(prefix);
        }
        const float* w_norm_dev = static_cast<const float*>(nit->second->data());
        kernel_hc_xn_f32_f16(static_cast<const float*>(hc_res_dev.data()), w_norm_dev,
                             static_cast<float*>(hc_x_f32.data()),
                             static_cast<std::uint16_t*>(hc_x_f16.data()), hc, embd, eps);
        kernel_linear_q4_f16_f32(
            static_cast<const std::uint16_t*>(hc_x_f16.data()),
            static_cast<const std::uint32_t*>(wd.packed.data()),
            static_cast<const std::uint16_t*>(wd.scales.data()),
            nullptr, static_cast<float*>(hc_down_out.data()), 1, wd.cols, wd.rows);
        kernel_hc_down_post_f32(static_cast<const float*>(hc_down_out.data()),
                                static_cast<std::uint16_t*>(hc_lo_f16.data()),
                                static_cast<float*>(hc_inject.data()), hc, hc_lr, has_inject);
        kernel_linear_q4_f16_f32(
            static_cast<const std::uint16_t*>(hc_lo_f16.data()),
            static_cast<const std::uint32_t*>(wu.packed.data()),
            static_cast<const std::uint16_t*>(wu.scales.data()),
            nullptr, static_cast<float*>(hc_gate_out.data()), 1, wu.cols, wu.rows);
        kernel_hc_mix_final_f32_f16(static_cast<const float*>(hc_x_f32.data()),
                                    static_cast<const float*>(hc_gate_out.data()),
                                    write_f32 ? static_cast<float*>(hc_mixed.data()) : nullptr,
                                    out_f16, hc, embd);
        return true;
    }

    const GdnStatic* resolve_gdn_static(int il, const float* conv_w, const float* dt,
                                        const float* a, const float* ssm_norm,
                                        int conv_channels, int d_conv, int n_v, int S) {
        if (gdn_static.empty()) gdn_static.resize(static_cast<std::size_t>(n_layers));
        auto& gs = gdn_static[static_cast<std::size_t>(il)];
        if (!gs.resolved) {
            const std::string lpfx = "blk." + std::to_string(il) + ".";
            auto it_qkv = resident.find(lpfx + "attn_qkv_gate.weight");
            auto it_ba = resident.find(lpfx + "ssm_beta_alpha.weight");
            auto it_out = resident.find(lpfx + "ssm_out.weight");
            if (it_qkv == resident.end() || it_ba == resident.end() || it_out == resident.end())
                return nullptr;
            gs.wqkv = &it_qkv->second;
            gs.wba = &it_ba->second;
            gs.wout = &it_out->second;
            gs.resolved = true;
        }
        const std::size_t n_convw = static_cast<std::size_t>(conv_channels) * static_cast<std::size_t>(d_conv);
        const std::size_t n_dt = static_cast<std::size_t>(n_v);
        const std::size_t n_norm = static_cast<std::size_t>(S);
        const std::size_t w_floats = n_convw + 2 * n_dt + n_norm;
        if (!gs.buf || gs.floats < w_floats) {
            gs.buf = std::make_unique<Buffer>(w_floats * sizeof(float));
            gs.floats = w_floats;
            gdn_pack_host.resize(w_floats);
            std::memcpy(gdn_pack_host.data(), conv_w, n_convw * sizeof(float));
            std::memcpy(gdn_pack_host.data() + n_convw, dt, n_dt * sizeof(float));
            std::memcpy(gdn_pack_host.data() + n_convw + n_dt, a, n_dt * sizeof(float));
            std::memcpy(gdn_pack_host.data() + n_convw + 2 * n_dt, ssm_norm, n_norm * sizeof(float));
            gs.buf->host_to_device(gdn_pack_host.data(), w_floats * sizeof(float));
        }
        return &gs;
    }

    const QsaStatic* resolve_qsa_static(int il) {
        if (qsa_static.empty()) qsa_static.resize(static_cast<std::size_t>(n_layers));
        auto& qs = qsa_static[static_cast<std::size_t>(il)];
        if (!qs.resolved) {
            const std::string lpfx = "blk." + std::to_string(il) + ".";
            auto R = [&](const std::string& n) -> const ResidentW* {
                auto it = resident.find(lpfx + n);
                return it == resident.end() ? nullptr : &it->second;
            };
            qs.wq = R("attn_q.weight");
            qs.wk = R("attn_k.weight");
            qs.wv = R("attn_v.weight");
            qs.wo = R("attn_output.weight");
            qs.w_idx_k = R("indexer.k_proj.weight");
            qs.w_idx_q = R("indexer.q_proj.weight");
            if (!qs.wq || !qs.wk || !qs.wv || !qs.wo) return nullptr;
            qs.resolved = true;
        }
        return &qs;
    }

    const MoeStatic* resolve_moe_static(int il, std::size_t embd_z) {
        if (moe_static.size() < static_cast<std::size_t>(n_layers)) {
            moe_static.resize(static_cast<std::size_t>(n_layers));
        }
        auto& ms = moe_static[static_cast<std::size_t>(il)];
        if (!ms.resolved) {
            const std::string lpfx = "blk." + std::to_string(il) + ".";
            auto R = [&](const std::string& n) -> const ResidentW* {
                auto it = resident.find(lpfx + n);
                return it == resident.end() ? nullptr : &it->second;
            };
            ms.router = R("ffn_gate_inp.weight");
            ms.sh_gate = R("ffn_gate_shexp.weight");
            ms.sh_up = R("ffn_up_shexp.weight");
            ms.sh_down = R("ffn_down_shexp.weight");
            if (!ms.router || !ms.sh_gate || !ms.sh_up || !ms.sh_down) return nullptr;
            if (model) {
                const std::string sn = lpfx + "ffn_gate_inp_shexp.weight";
                if (model->has_tensor(sn)) {
                    std::vector<float> v;
                    if (model->load_tensor_f32_rows(sn, 0, 1, v) && v.size() == embd_z) {
                        ms.gate_inp_shexp_dev = std::make_unique<Buffer>(embd_z * sizeof(float));
                        ms.gate_inp_shexp_dev->host_to_device(v.data(), embd_z * sizeof(float));
                        if (sh_gate_inp_vec.size() < static_cast<std::size_t>(n_layers)) {
                            sh_gate_inp_vec.resize(static_cast<std::size_t>(n_layers));
                        }
                        sh_gate_inp_vec[static_cast<std::size_t>(il)] = std::move(v);
                    }
                }
            }
            ms.resolved = true;
        }
        return &ms;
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
        int il = 0;
        int ex = 0;
        float count = 0.0f;
        std::vector<std::uint8_t> packed;
        bool ready = false;
        bool failed = false;
        bool done = false;
        bool consumed = false;
    };
    std::mutex promo_mu;
    std::condition_variable promo_cv;
    std::deque<PromoReq*> promo_queue;
    std::vector<std::unique_ptr<PromoReq>> promo_storage;
    std::thread promo_thread;
    std::atomic<bool> promo_stop{false};
    std::atomic<int> promo_pending{0};
    std::atomic<int> promo_ready_count{0};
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
            r.count = req->count;
            {
                const LayerSlots& L = layer_slots[static_cast<std::size_t>(r.il)];
                r.packed.resize(L.slot_size);
            }
            r.failed = !transcode_expert_host(r.il, r.ex, r.packed.data(), false);
            r.ready = !r.failed;
            r.done = true;
            if (r.failed) {
                r.packed.clear();
                r.packed.shrink_to_fit();
            }
            {
                std::lock_guard<std::mutex> lk(promo_mu);
                *req = std::move(r);
                promo_ready_count.fetch_add(1, std::memory_order_release);
            }
            --promo_pending;
        }
        promo_pool.reset();
    }
    // Called on main thread: promote any finished background transcodes into VRAM slots.
    void poll_promotions() {
        if (promo_ready_count.load(std::memory_order_acquire) == 0) return;
        std::lock_guard<std::mutex> lk(promo_mu);
        for (auto& up : promo_storage) {
            PromoReq& r = *up;
            if (!r.done) continue;
            r.done = false;
            r.consumed = true;
            promo_ready_count.fetch_sub(1, std::memory_order_relaxed);
            const std::size_t idx = static_cast<std::size_t>(r.il) * static_cast<std::size_t>(n_experts) +
                                    static_cast<std::size_t>(r.ex);
            if (r.failed || !r.ready) {
                if (idx < promo_inflight.size()) promo_inflight[idx] = 0;
                r.ready = false;
                r.packed.clear();
                r.packed.shrink_to_fit();
                continue;
            }
            r.ready = false;
            LayerSlots& L = layer_slots[static_cast<std::size_t>(r.il)];
            if (exp_disk_open && r.packed.size() == L.slot_size) {
                append_expert_to_disk(r.il, r.ex, r.packed.data(), L.slot_size);
            }
            if (L.expert_slot[static_cast<std::size_t>(r.ex)] >= 0 || L.n_slots <= 0 || !raw_arena) {
                r.packed.clear();
                r.packed.shrink_to_fit();
                continue;
            }
            int slot = -1;
            for (int s = 0; s < L.n_slots; ++s) {
                if (L.owner[static_cast<std::size_t>(s)] < 0) { slot = s; break; }
            }
            bool evicted = false;
            if (slot < 0) {
                // Replace lowest-usage resident only if the new expert is clearly hotter.
                int min_s = -1;
                float min_c = 1e30f;
                for (int s = 0; s < L.n_slots; ++s) {
                    const int e_old = L.owner[static_cast<std::size_t>(s)];
                    const float c = usage[static_cast<std::size_t>(r.il) * static_cast<std::size_t>(n_experts) +
                                          static_cast<std::size_t>(e_old)];
                    if (c < min_c) { min_c = c; min_s = s; }
                }
                if (min_s < 0 || r.count <= min_c * 1.15f + 0.5f) {
                    if (spill_n_slots > 0 && r.packed.size() == L.slot_size) {
                        spill_insert(r.il, r.ex, r.packed.data(), L.slot_size);
                    }
                    r.packed.clear();
                    r.packed.shrink_to_fit();
                    if (idx < promo_inflight.size()) promo_inflight[idx] = 0;
                    continue;
                }
                const int old_e = L.owner[static_cast<std::size_t>(min_s)];
                if (old_e >= 0) {
                    L.expert_slot[static_cast<std::size_t>(old_e)] = -1;
                    const std::size_t old_idx = static_cast<std::size_t>(r.il) * static_cast<std::size_t>(n_experts) +
                                                static_cast<std::size_t>(old_e);
                    if (old_idx < promo_inflight.size()) promo_inflight[old_idx] = 0;
                }
                L.owner[static_cast<std::size_t>(min_s)] = -1;
                ++swaps;
                slot = min_s;
                evicted = true;
            }
            const std::uint64_t slot_base = L.base_off + static_cast<std::uint64_t>(slot) * L.slot_size;
            auto* arena = static_cast<std::uint8_t*>(raw_arena->data());
            get_sycl_queue().memcpy(arena + slot_base, r.packed.data(), L.slot_size).wait();
            r.packed.clear();
            r.packed.shrink_to_fit();
            L.owner[static_cast<std::size_t>(slot)] = r.ex;
            L.expert_slot[static_cast<std::size_t>(r.ex)] = slot;
            if (!evicted) ++raw_resident_experts;
            ++promotes;
        }
        promo_storage.erase(
            std::remove_if(promo_storage.begin(), promo_storage.end(),
                           [](const std::unique_ptr<PromoReq>& up) {
                               return up->consumed;
                           }),
            promo_storage.end());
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
        if (x_pad > x_host_f16.capacity() || y_pad > y_host_f32.capacity()) {
            if (x_pad > x_host_f16.capacity()) {
                x_host_f16.ensure(x_pad);
                x_dev_f16 = Buffer(x_pad * sizeof(std::uint16_t));
            }
            if (y_pad > y_host_f32.capacity()) {
                y_host_f32.ensure(y_pad);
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
        // Synchronous warm-fill at startup: read disk-cached experts sorted by file offset,
        // transcode only uncached experts in parallel via the CPU pool, append them to the
        // .bmgq4 disk cache, upload to VRAM in pinned chunks, then pre-fill pinned spillover.
        if (!raw_arena || usage.empty()) return;
        if (!pool) pool = std::make_unique<ExpertPool>(std::max(1u, std::thread::hardware_concurrency()));
        const auto t0 = std::chrono::high_resolution_clock::now();
        std::vector<std::pair<float, int>> cand(static_cast<std::size_t>(n_experts));
        std::size_t filled = 0, from_disk = 0, transcoded = 0, spill_filled = 0;
        std::uint8_t* arena = static_cast<std::uint8_t*>(raw_arena->data());
        auto& q = get_sycl_queue();
        constexpr std::size_t UPLOAD_CHUNK_SLOTS = 32;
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
            struct DiskPick { std::size_t pi; int ex; std::uint64_t off; };
            std::vector<DiskPick> disk_picks;
            std::vector<std::size_t> transcode_picks;
            disk_picks.reserve(picks.size());
            for (std::size_t pi = 0; pi < picks.size(); ++pi) {
                const int ex = picks[pi];
                if (has_expert_on_disk(il, ex)) {
                    disk_picks.push_back({pi, ex, expert_disk_offset(il, ex)});
                } else {
                    transcode_picks.push_back(pi);
                }
            }
            // Read cached experts in ascending file-offset order for sequential NVMe bandwidth.
            std::sort(disk_picks.begin(), disk_picks.end(),
                      [](const DiskPick& a, const DiskPick& b) { return a.off < b.off; });
            for (const auto& dp : disk_picks) {
                std::uint8_t* dst = host.data() + dp.pi * L.slot_size;
                if (read_expert_from_disk(il, dp.ex, dst, L.slot_size)) {
                    ++from_disk;
                } else {
                    transcode_picks.push_back(dp.pi);
                }
            }
            // Transcode only uncached experts (3 matrices per expert in parallel).
            if (!transcode_picks.empty()) {
                pool->parallel_for(transcode_picks.size() * 3, [&](std::size_t t) {
                    const std::size_t pi = transcode_picks[t / 3];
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
                for (std::size_t pi : transcode_picks) {
                    if (!ok[pi]) continue;
                    ++transcoded;
                    if (exp_disk_open) {
                        append_expert_to_disk(il, picks[pi], host.data() + pi * L.slot_size, L.slot_size);
                    }
                }
            }
            // Upload to VRAM in pinned staging chunks (avoids extra 220+ MiB pinned alloc).
            const std::size_t chunk_slots = std::min(UPLOAD_CHUNK_SLOTS, picks.size());
            io_stage.ensure(chunk_slots * L.slot_size);
            for (std::size_t p0 = 0; p0 < picks.size(); p0 += chunk_slots) {
                const std::size_t pn = std::min(chunk_slots, picks.size() - p0);
                const std::size_t bytes = pn * L.slot_size;
                std::memcpy(io_stage.data(), host.data() + p0 * L.slot_size, bytes);
                q.memcpy(arena + L.base_off + p0 * L.slot_size, io_stage.data(), bytes).wait();
            }
            for (std::size_t pi = 0; pi < picks.size(); ++pi) {
                if (!ok[pi]) continue;
                const int ex = picks[pi];
                L.owner[pi] = ex;
                L.expert_slot[static_cast<std::size_t>(ex)] = static_cast<int>(pi);
                ++filled;
            }
        }
        // Pre-fill pinned spillover pool with hottest non-VRAM experts already cached on disk.
        if (spill_n_slots > 0 && exp_disk_open) {
            struct SpillCand { float count; int il; int ex; std::uint64_t off; };
            std::vector<SpillCand> scands;
            for (int il = 0; il < n_layers; ++il) {
                const LayerSlots& L = layer_slots[static_cast<std::size_t>(il)];
                if (L.slot_size == 0 || L.slot_size > spill_slot_size) continue;
                const float* urow = usage.data() + static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts);
                for (int ex = 0; ex < n_experts; ++ex) {
                    if (L.expert_slot[static_cast<std::size_t>(ex)] >= 0) continue;
                    if (!has_expert_on_disk(il, ex)) continue;
                    scands.push_back({urow[ex], il, ex, expert_disk_offset(il, ex)});
                }
            }
            std::sort(scands.begin(), scands.end(), [](const SpillCand& a, const SpillCand& b) {
                if (a.count != b.count) return a.count > b.count;
                return a.off < b.off;
            });
            if (static_cast<int>(scands.size()) > spill_n_slots) {
                scands.resize(static_cast<std::size_t>(spill_n_slots));
            }
            // Read in ascending file-offset order for sequential NVMe bandwidth.
            std::sort(scands.begin(), scands.end(),
                      [](const SpillCand& a, const SpillCand& b) { return a.off < b.off; });
            for (const auto& sc : scands) {
                const std::size_t sz = layer_slots[static_cast<std::size_t>(sc.il)].slot_size;
                auto pr = spill_alloc(sc.il, sc.ex);
                if (pr.first >= 0 && pr.second && read_expert_from_disk(sc.il, sc.ex, pr.second, sz)) {
                    ++spill_filled;
                }
            }
        }
        flush_expert_disk_index();
        raw_resident_experts = filled;
        const auto t1 = std::chrono::high_resolution_clock::now();
        if (verbose) {
            std::cout << "Qwen4GpuBackend: warm-filled " << filled << " VRAM experts ("
                      << from_disk << " from disk, " << transcoded << " transcoded) + "
                      << spill_filled << " pinned spillover experts in "
                      << std::chrono::duration<double, std::milli>(t1 - t0).count() << " ms\n";
        }
    }
};

Qwen4GpuBackend::Qwen4GpuBackend() : impl_(std::make_unique<Impl>()) {}
Qwen4GpuBackend::~Qwen4GpuBackend() {
    Impl& im = *impl_;
    im.stop_promoter();
    im.close_expert_disk_cache();
    if (!im.usage_path.empty() && !im.usage.empty() && im.n_layers > 0 && im.n_experts > 0) {
        write_usage_file(im.usage_path, im.n_layers, im.n_experts, im.usage);
    }
    if (im.verbose && (im.vram_ex_hits + im.spill_ex_hits + im.disk_ex_hits + im.cpu_ex_misses) > 0) {
        std::cout << "[Qwen4GpuBackend stats] vram_hits=" << im.vram_ex_hits
                  << " spill_hits=" << im.spill_ex_hits
                  << " disk_hits=" << im.disk_ex_hits
                  << " cpu_misses=" << im.cpu_ex_misses
                  << " promotes=" << im.promotes
                  << " swaps=" << im.swaps << "\n";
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
    const char* ram_env = std::getenv("BATTLEMAGE_RAM_CACHE_MB");
    const bool ram_env_set = (ram_env && std::atol(ram_env) > 0);
    im.ram_budget = ram_env_set ? (static_cast<std::size_t>(std::atol(ram_env)) * 1024ull * 1024ull)
                                : default_ram_budget();
    im.bmg_cache_enabled = true;
    if (const char* env = std::getenv("BATTLEMAGE_BMG_CACHE")) {
        if (env[0] == '0') im.bmg_cache_enabled = false;
    }
    im.close_expert_disk_cache();
    im.release_spill_pool();
    im.resident.clear();
    im.hc_cache.clear();
    im.hc_norm_dev.clear();
    im.gdn_static.clear();
    im.qsa_static.clear();
    im.qsa_layers.clear();
    im.moe_static.clear();
    im.lm_head_w = nullptr;
    im.layer_slots.clear();
    im.raw_arena.reset();
    im.raw_arena_size = 0;
    im.raw_arena_used = 0;
    im.raw_resident_experts = 0;
    im.scratch_base_off = 0;
    im.scratch_slot_size = 0;
    im.scratch_n_slots = 0;
    im.ram_cache.clear();
    im.ram_lru.clear();
    im.ram_bytes = 0;
    im.resident_total = 0;
    im.hits = im.misses = 0;
    im.vram_ex_hits = im.spill_ex_hits = im.disk_ex_hits = im.cpu_ex_misses = 0;
    im.ram_hits = im.ram_misses = 0;
    im.cpu_batches = im.gpu_batches = im.promotes = im.swaps = 0;

    const Qwen4Config& cfg = model->qwen4_config();
    im.n_layers = static_cast<int>(cfg.n_layers);
    im.n_experts = static_cast<int>(cfg.n_expert);
    im.usage.assign(static_cast<std::size_t>(im.n_layers) * static_cast<std::size_t>(im.n_experts), 0.0f);
    im.model_fingerprint = compute_model_fingerprint(model);

    // Usage and .bmgq4 disk cache paths: next to the GGUF file.
    std::string base = model->gguf_path();
    im.resident_cache_path.clear();
    im.expert_cache_path.clear();
    if (!base.empty()) {
        const std::size_t slash = base.find_last_of("/\\");
        if (slash != std::string::npos) base = base.substr(0, slash + 1);
        else base = "";
        im.usage_path = base + "expert-usage.bin";
        im.resident_cache_path = base + "qwen4-resident.bmgq4";
        im.expert_cache_path = base + "qwen4-experts.bmgq4";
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

    if (!im.pool) im.pool = std::make_unique<ExpertPool>(std::max(1u, std::thread::hardware_concurrency()));

    // Collect valid non-expert resident tensor names.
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
    std::vector<std::string> valid_names;
    valid_names.reserve(names.size());
    for (const auto& n : names) {
        const TensorInfo* ti = model->get_tensor_info(n);
        if (!ti || ti->dims.size() < 2) continue;
        const std::size_t rows = static_cast<std::size_t>(ti->dims[ti->dims.size() - 2]);
        const std::size_t cols = static_cast<std::size_t>(ti->dims[ti->dims.size() - 1]);
        if (rows == 0 || cols == 0 || (cols % BMG_QUANT_GROUP) != 0) continue;
        valid_names.push_back(n);
    }
    // Pre-touch shard mmap on main thread before any parallel resident transcode.
    if (!valid_names.empty()) {
        (void)model->tensor_raw_ptr(valid_names[0], 0, 1);
    }
    im.load_or_build_residents(valid_names);

    // Compute layer slot geometry (BMG-Q4 layout: packed uint32 + fp16 scales per group-32).
    im.layer_slots.resize(static_cast<std::size_t>(im.n_layers));
    im.layer_src_types.resize(static_cast<std::size_t>(im.n_layers));
    auto align256 = [](std::size_t v) { return (v + 255u) & ~std::size_t(255u); };
    std::size_t max_slot_size = 0;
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
        max_slot_size = std::max(max_slot_size, L.slot_size);
    }

    // Reserve VRAM scratch ring inside raw_arena when not all experts fit in VRAM.
    const int req_scratch = std::max<int>(8, static_cast<int>(cfg.n_expert_used));
    const bool need_scratch = (max_slot_size > 0) &&
        (static_cast<std::uint64_t>(im.n_layers) * static_cast<std::uint64_t>(im.n_experts) * max_slot_size >
         im.expert_budget);
    std::size_t scratch_bytes = 0;
    if (need_scratch && im.expert_budget > static_cast<std::size_t>(req_scratch) * max_slot_size * 2) {
        im.scratch_n_slots = req_scratch;
        im.scratch_slot_size = max_slot_size;
        scratch_bytes = static_cast<std::size_t>(req_scratch) * max_slot_size;
    }
    const std::size_t per_layer_budget =
        (im.expert_budget > scratch_bytes ? (im.expert_budget - scratch_bytes) : 0) /
        static_cast<std::size_t>(std::max(1, im.n_layers));
    std::uint64_t arena_cursor = 0;
    std::size_t slots_total = 0;
    for (int il = 0; il < im.n_layers; ++il) {
        Impl::LayerSlots& L = im.layer_slots[static_cast<std::size_t>(il)];
        if (L.slot_size == 0 || per_layer_budget < L.slot_size) continue;
        L.n_slots = std::min<int>(im.n_experts, static_cast<int>(per_layer_budget / L.slot_size));
        L.base_off = arena_cursor;
        L.owner.assign(static_cast<std::size_t>(L.n_slots), -1);
        arena_cursor += static_cast<std::uint64_t>(L.n_slots) * L.slot_size;
        slots_total += static_cast<std::size_t>(L.n_slots);
    }
    if (im.scratch_n_slots > 0) {
        im.scratch_base_off = arena_cursor;
        arena_cursor += static_cast<std::uint64_t>(scratch_bytes);
    }
    im.raw_arena_size = static_cast<std::size_t>(arena_cursor);
    if (im.raw_arena_size > 0 && im.expert_budget > 0) {
        try {
            im.raw_arena = std::make_unique<Buffer>(im.raw_arena_size);
        } catch (const std::exception& e) {
            std::cerr << "Qwen4GpuBackend: failed to allocate expert arena: " << e.what() << "\n";
            im.layer_slots.clear();
            im.raw_arena_size = 0;
            im.scratch_n_slots = 0;
            im.scratch_slot_size = 0;
            im.scratch_base_off = 0;
        }
    }

    // Allocate 16 GB-safe pinned host BMG-Q4 spillover pool if spillover is enabled.
    if (im.scratch_n_slots > 0 && im.raw_arena && max_slot_size > 0) {
        std::size_t spill_budget = default_pinned_spill_budget();
        if (const char* env = std::getenv("BATTLEMAGE_PINNED_EXPERT_MB")) {
            const long v = std::atol(env);
            spill_budget = (v > 0) ? (static_cast<std::size_t>(v) * 1024ull * 1024ull) : 0;
        }
        im.init_spill_pool(spill_budget, max_slot_size);
        if (im.spill_n_slots > 0 && !ram_env_set) {
            im.ram_budget = std::min<std::size_t>(im.ram_budget, 1536ull << 20);
        }
    }

    if (verbose) {
        std::cout << "Qwen4GpuBackend: resident " << im.resident.size() << " tensors, "
                  << (im.resident_total / (1024.0 * 1024.0)) << " MiB VRAM; expert arena "
                  << (im.raw_arena_size / (1024.0 * 1024.0)) << " MiB (" << slots_total
                  << " slots + " << im.scratch_n_slots << " scratch); pinned spill "
                  << ((static_cast<std::size_t>(im.spill_n_slots) * im.spill_slot_size) / (1024.0 * 1024.0))
                  << " MiB (" << im.spill_n_slots << " slots); RAM slice cache "
                  << (im.ram_budget / (1024.0 * 1024.0)) << " MiB\n";
    }
    // Pre-touch all expert tensors' mmap mappings on the main thread (initializes mappings_ once)
    // so the background promoter thread can read raw pointers safely.
    for (int il = 0; il < im.n_layers; ++il) {
        for (int kind = 0; kind < 3; ++kind) {
            (void)model->tensor_raw_ptr(expert_tensor_name(il, kind), 0, 1);
        }
    }
    im.open_expert_disk_cache();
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

bool Qwen4GpuBackend::begin_token_res_hc(const float* emb, int hc, int embd) {
    if (!emb || hc <= 0 || embd <= 0) return false;
    Impl& im = *impl_;
    const std::size_t hc_dim = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
    im.ensure_hc_buffers(hc, embd, 0, 0);
    std::memcpy(im.emb_host.data(), emb, static_cast<std::size_t>(embd) * sizeof(float));
    auto& q = get_sycl_queue();
    q.memcpy(im.hc_emb_dev.data(), im.emb_host.data(), static_cast<std::size_t>(embd) * sizeof(float));
    kernel_hc_broadcast_f32(static_cast<const float*>(im.hc_emb_dev.data()),
                            static_cast<float*>(im.hc_res_dev.data()), hc, embd);
    return true;
}

bool Qwen4GpuBackend::upload_res_hc(const float* res_hc, int hc, int embd) {
    if (!res_hc || hc <= 0 || embd <= 0) return false;
    Impl& im = *impl_;
    const std::size_t hc_dim = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
    if (im.hc_res_dev.size() < hc_dim * sizeof(float)) {
        im.hc_res_dev = Buffer(hc_dim * sizeof(float));
    }
    im.res_hc_host.ensure(hc_dim);
    std::memcpy(im.res_hc_host.data(), res_hc, hc_dim * sizeof(float));
    get_sycl_queue().memcpy(im.hc_res_dev.data(), im.res_hc_host.data(), hc_dim * sizeof(float));
    return true;
}

bool Qwen4GpuBackend::download_res_hc(float* res_hc, int hc, int embd) {
    if (!res_hc || hc <= 0 || embd <= 0) return false;
    Impl& im = *impl_;
    const std::size_t hc_dim = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
    if (im.hc_res_dev.size() < hc_dim * sizeof(float)) return false;
    im.res_hc_host.ensure(hc_dim);
    get_sycl_queue().memcpy(im.res_hc_host.data(), im.hc_res_dev.data(), hc_dim * sizeof(float)).wait();
    std::memcpy(res_hc, im.res_hc_host.data(), hc_dim * sizeof(float));
    return true;
}

bool Qwen4GpuBackend::gdn_hc_dev_step(int il, std::int64_t pos, const float* hc_norm,
                                      const float* conv_w, const float* dt, const float* a,
                                      const float* ssm_norm, int hc, int embd, int hc_lr,
                                      int n_k, int n_v, int S, int d_conv, float eps) {
    Impl& im = *impl_;
    if (il < 0 || il >= im.n_layers || n_k <= 0 || n_v <= 0 || S <= 0) return false;
    const int key_dim = n_k * S;
    const int val_dim = n_v * S;
    const int qkv_dim = 2 * key_dim + val_dim;
    const int z_dim = val_dim;
    const int qkvz_rows = qkv_dim + z_dim;
    const int conv_channels = qkv_dim;
    const int hist_rows = d_conv - 1;

    const Impl::GdnStatic* gs = im.resolve_gdn_static(il, conv_w, dt, a, ssm_norm,
                                                      conv_channels, d_conv, n_v, S);
    if (!gs) return false;
    const std::size_t hc_n_total = static_cast<std::size_t>(hc_lr) + static_cast<std::size_t>(hc);
    im.ensure_hc_buffers(hc, embd, hc_lr, hc_n_total);
    const std::string hc_prefix = "blk." + std::to_string(il) + ".hc_attn_";
    if (!im.enqueue_hc_mix_dev(hc_prefix, hc_norm, true, hc, embd, hc_lr, eps,
                               false, static_cast<std::uint16_t*>(im.hc_mixed_f16.data()))) {
        return false;
    }

    const std::size_t n_convw = static_cast<std::size_t>(conv_channels) * static_cast<std::size_t>(d_conv);
    const std::size_t n_dt = static_cast<std::size_t>(n_v);
    const std::size_t qkvz_rows_z = static_cast<std::size_t>(qkvz_rows);
    const std::size_t ba_rows_z = static_cast<std::size_t>(2 * n_v);
    if (im.gdn_qkvz_cap < qkvz_rows_z) { im.gdn_qkvz_dev = Buffer(qkvz_rows_z * sizeof(float)); im.gdn_qkvz_cap = qkvz_rows_z; }
    if (im.gdn_ba_cap < ba_rows_z) { im.gdn_ba_dev = Buffer(ba_rows_z * sizeof(float)); im.gdn_ba_cap = ba_rows_z; }
    const std::size_t key_f = static_cast<std::size_t>(key_dim);
    const std::size_t val_f = static_cast<std::size_t>(val_dim);
    if (im.gdn_qn_dev.size() < key_f * sizeof(float)) {
        im.gdn_qn_dev = Buffer(key_f * sizeof(float));
        im.gdn_kn_dev = Buffer(key_f * sizeof(float));
    }
    if (im.gdn_vc_dev.size() < val_f * sizeof(float)) im.gdn_vc_dev = Buffer(val_f * sizeof(float));
    if (im.gdn_beta_dev.size() < n_dt * sizeof(float)) {
        im.gdn_beta_dev = Buffer(n_dt * sizeof(float));
        im.gdn_gate_dev = Buffer(n_dt * sizeof(float));
    }
    if (im.gdn_states.empty()) im.gdn_states.resize(static_cast<std::size_t>(im.n_layers));
    auto& st = im.gdn_states[static_cast<std::size_t>(il)];
    const std::size_t state_floats = val_f * static_cast<std::size_t>(S);
    if (!st || st->size() < state_floats * sizeof(float)) st = std::make_unique<Buffer>(state_floats * sizeof(float));
    if (im.gdn_conv_hist.empty()) im.gdn_conv_hist.resize(static_cast<std::size_t>(im.n_layers));
    auto& ch = im.gdn_conv_hist[static_cast<std::size_t>(il)];
    const std::size_t hist_floats = static_cast<std::size_t>(std::max(hist_rows, 1)) * static_cast<std::size_t>(conv_channels);
    if (!ch || ch->size() < hist_floats * sizeof(float)) ch = std::make_unique<Buffer>(hist_floats * sizeof(float));
    if (im.gdn_out_cap < val_f) { im.gdn_out_dev = Buffer(val_f * sizeof(float)); im.gdn_out_cap = val_f; }
    if (im.gdn_norm_cap < val_f) { im.gdn_norm_f16 = Buffer(val_f * sizeof(std::uint16_t)); im.gdn_norm_cap = val_f; }
    if (im.gdn_final_cap < static_cast<std::size_t>(embd)) { im.gdn_final_out = Buffer(static_cast<std::size_t>(embd) * sizeof(float)); im.gdn_final_cap = static_cast<std::size_t>(embd); }

    const float* wptr = static_cast<const float*>(gs->buf->data());
    const float* conv_w_d = wptr;
    const float* dt_d = wptr + n_convw;
    const float* a_d = wptr + n_convw + n_dt;
    const float* norm_d = wptr + n_convw + 2 * n_dt;
    const auto* x16 = static_cast<const std::uint16_t*>(im.hc_mixed_f16.data());
    const ResidentW& wqkv = *gs->wqkv;
    const ResidentW& wba = *gs->wba;
    const ResidentW& wout = *gs->wout;

    kernel_linear_q4_f16_f32(x16, static_cast<const std::uint32_t*>(wqkv.packed.data()),
                             static_cast<const std::uint16_t*>(wqkv.scales.data()),
                             nullptr, static_cast<float*>(im.gdn_qkvz_dev.data()), 1, wqkv.cols, wqkv.rows);
    kernel_linear_q4_f16_f32(x16, static_cast<const std::uint32_t*>(wba.packed.data()),
                             static_cast<const std::uint16_t*>(wba.scales.data()),
                             nullptr, static_cast<float*>(im.gdn_ba_dev.data()), 1, wba.cols, wba.rows);
    kernel_gdn_prep_f32(
        static_cast<const float*>(im.gdn_qkvz_dev.data()),
        static_cast<const float*>(im.gdn_ba_dev.data()),
        conv_w_d, static_cast<float*>(ch->data()), dt_d, a_d,
        static_cast<float*>(im.gdn_qn_dev.data()),
        static_cast<float*>(im.gdn_kn_dev.data()),
        static_cast<float*>(im.gdn_vc_dev.data()),
        static_cast<float*>(im.gdn_beta_dev.data()),
        static_cast<float*>(im.gdn_gate_dev.data()),
        qkv_dim, z_dim, conv_channels, n_k, n_v, S, d_conv, eps, pos == 0);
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
    const float* z_d = static_cast<const float*>(im.gdn_qkvz_dev.data()) + qkv_dim;
    kernel_gdn_norm_gate_f16(
        static_cast<const float*>(im.gdn_out_dev.data()), z_d, norm_d,
        static_cast<std::uint16_t*>(im.gdn_norm_f16.data()),
        static_cast<std::size_t>(n_v), static_cast<std::size_t>(S), eps);
    kernel_linear_q4_f16_f32(
        static_cast<const std::uint16_t*>(im.gdn_norm_f16.data()),
        static_cast<const std::uint32_t*>(wout.packed.data()),
        static_cast<const std::uint16_t*>(wout.scales.data()),
        nullptr, static_cast<float*>(im.gdn_final_out.data()), 1, wout.cols, wout.rows);
    kernel_hc_combine_f32(static_cast<float*>(im.hc_res_dev.data()),
                          static_cast<const float*>(im.gdn_final_out.data()),
                          static_cast<const float*>(im.hc_inject.data()), hc, embd);
    return true;
}

bool Qwen4GpuBackend::qsa_hc_proj_dev_step(int il, const float* hc_norm, int hc, int embd,
                                           int hc_lr, float eps,
                                           float* idx_kraw, int idx_dim,
                                           float* idx_q, int idx_q_dim,
                                           float* qgate, int qg_dim,
                                           float* kcur, int kv_dim,
                                           float* vcur, int v_dim) {
    Impl& im = *impl_;
    if (il < 0 || il >= im.n_layers || !qgate || !kcur || !vcur) return false;
    const Impl::QsaStatic* qs = im.resolve_qsa_static(il);
    if (!qs) return false;
    const bool do_idx_k = (idx_kraw != nullptr && idx_dim > 0);
    const bool do_idx_q = (idx_q != nullptr && idx_q_dim > 0);
    if (do_idx_k && !qs->w_idx_k) return false;
    if (do_idx_q && !qs->w_idx_q) return false;

    const std::size_t hc_n_total = static_cast<std::size_t>(hc_lr) + static_cast<std::size_t>(hc);
    im.ensure_hc_buffers(hc, embd, hc_lr, hc_n_total);
    const std::string hc_prefix = "blk." + std::to_string(il) + ".hc_attn_";
    if (!im.enqueue_hc_mix_dev(hc_prefix, hc_norm, true, hc, embd, hc_lr, eps,
                               false, static_cast<std::uint16_t*>(im.hc_mixed_f16.data()))) {
        return false;
    }

    auto align16 = [](std::size_t v) { return (v + 15u) & ~std::size_t(15u); };
    std::size_t off_ik = 0, off_iq = 0, off_q = 0, off_k = 0, off_v = 0, cur = 0;
    if (do_idx_k) { off_ik = cur; cur = align16(cur + static_cast<std::size_t>(idx_dim)); }
    if (do_idx_q) { off_iq = cur; cur = align16(cur + static_cast<std::size_t>(idx_q_dim)); }
    off_q = cur; cur = align16(cur + static_cast<std::size_t>(qg_dim));
    off_k = cur; cur = align16(cur + static_cast<std::size_t>(kv_dim));
    off_v = cur; cur += static_cast<std::size_t>(v_dim);

    if (im.qsa_proj_cap < cur) {
        im.qsa_proj_dev = Buffer(cur * sizeof(float));
        im.qsa_proj_host.ensure(cur);
        im.qsa_proj_cap = cur;
    }
    const auto* x16 = static_cast<const std::uint16_t*>(im.hc_mixed_f16.data());
    auto* pd = static_cast<float*>(im.qsa_proj_dev.data());
    auto launch = [&](const ResidentW* w, std::size_t off) {
        kernel_linear_q4_f16_f32(x16, static_cast<const std::uint32_t*>(w->packed.data()),
                                 static_cast<const std::uint16_t*>(w->scales.data()),
                                 nullptr, pd + off, 1, w->cols, w->rows);
    };
    if (do_idx_k) launch(qs->w_idx_k, off_ik);
    if (do_idx_q) launch(qs->w_idx_q, off_iq);
    launch(qs->wq, off_q);
    launch(qs->wk, off_k);
    launch(qs->wv, off_v);

    get_sycl_queue().memcpy(im.qsa_proj_host.data(), pd, cur * sizeof(float)).wait();
    const float* ph = im.qsa_proj_host.data();
    if (do_idx_k) std::memcpy(idx_kraw, ph + off_ik, static_cast<std::size_t>(idx_dim) * sizeof(float));
    if (do_idx_q) std::memcpy(idx_q, ph + off_iq, static_cast<std::size_t>(idx_q_dim) * sizeof(float));
    std::memcpy(qgate, ph + off_q, static_cast<std::size_t>(qg_dim) * sizeof(float));
    std::memcpy(kcur, ph + off_k, static_cast<std::size_t>(kv_dim) * sizeof(float));
    std::memcpy(vcur, ph + off_v, static_cast<std::size_t>(v_dim) * sizeof(float));
    return true;
}

bool Qwen4GpuBackend::qsa_attn_out_combine_dev_step(int il, std::int64_t pos,
                                                    const float* q_norm, const float* k_new,
                                                    const float* v_new, const float* gate_q,
                                                    const std::uint8_t* keep_mask,
                                                    std::size_t total_tok, int n_heads,
                                                    int n_kv, int hd, int hc, int embd) {
    Impl& im = *impl_;
    if (il < 0 || il >= im.n_layers || n_heads <= 0 || n_kv <= 0 || hd <= 0) return false;
    if (pos < 0 || static_cast<std::size_t>(pos) >= total_tok) return false;
    const Impl::QsaStatic* qs = im.resolve_qsa_static(il);
    if (!qs || !qs->wo) return false;

    const std::size_t kv_dim = static_cast<std::size_t>(n_kv) * static_cast<std::size_t>(hd);
    const std::size_t hd_f = static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(hd);
    if (im.qsa_layers.empty()) im.qsa_layers.resize(static_cast<std::size_t>(im.n_layers));
    Impl::QsaLayer& L = im.qsa_layers[static_cast<std::size_t>(il)];
    im.ensure_qsa_kv(L, static_cast<std::size_t>(pos), total_tok, kv_dim);

    const std::size_t off_q = 0;
    const std::size_t off_k = hd_f;
    const std::size_t off_v = hd_f + kv_dim;
    const std::size_t off_gate = hd_f + 2 * kv_dim;
    const std::size_t in_floats = off_gate + hd_f;
    if (im.qsa_in_cap < in_floats) {
        im.qsa_in_dev = Buffer(in_floats * sizeof(float));
        im.qsa_in_host.ensure(in_floats);
        im.qsa_in_cap = in_floats;
    }
    if (im.qsa_mask_cap < total_tok) {
        im.qsa_mask_dev = Buffer(total_tok);
        im.qsa_mask_host.ensure(total_tok);
        im.qsa_mask_cap = total_tok;
    }
    if (im.qsa_gated_cap < hd_f) {
        im.qsa_gated_f16 = Buffer(hd_f * sizeof(std::uint16_t));
        im.qsa_gated_cap = hd_f;
    }
    if (im.qsa_out_cap < static_cast<std::size_t>(embd)) {
        im.qsa_out_dev = Buffer(static_cast<std::size_t>(embd) * sizeof(float));
        im.qsa_out_cap = static_cast<std::size_t>(embd);
    }

    float* inh = im.qsa_in_host.data();
    std::memcpy(inh + off_q, q_norm, hd_f * sizeof(float));
    std::memcpy(inh + off_k, k_new, kv_dim * sizeof(float));
    std::memcpy(inh + off_v, v_new, kv_dim * sizeof(float));
    std::memcpy(inh + off_gate, gate_q, hd_f * sizeof(float));

    auto& q = get_sycl_queue();
    float* ind = static_cast<float*>(im.qsa_in_dev.data());
    q.memcpy(ind, inh, in_floats * sizeof(float));
    std::uint8_t* mask_dev = nullptr;
    if (keep_mask) {
        std::memcpy(im.qsa_mask_host.data(), keep_mask, total_tok);
        q.memcpy(im.qsa_mask_dev.data(), im.qsa_mask_host.data(), total_tok);
        mask_dev = static_cast<std::uint8_t*>(im.qsa_mask_dev.data());
    }
    kernel_qsa_attention_step_f32(
        static_cast<float*>(L.k->data()), static_cast<float*>(L.v->data()), L.cap_tok,
        ind + off_q, ind + off_k, ind + off_v, ind + off_gate, mask_dev, nullptr,
        static_cast<std::size_t>(pos), static_cast<std::size_t>(n_heads),
        static_cast<std::size_t>(n_kv), static_cast<std::size_t>(hd),
        static_cast<std::uint16_t*>(im.qsa_gated_f16.data()));
    const ResidentW& wo = *qs->wo;
    kernel_linear_q4_f16_f32(
        static_cast<const std::uint16_t*>(im.qsa_gated_f16.data()),
        static_cast<const std::uint32_t*>(wo.packed.data()),
        static_cast<const std::uint16_t*>(wo.scales.data()),
        nullptr, static_cast<float*>(im.qsa_out_dev.data()), 1, wo.cols, wo.rows);
    kernel_hc_combine_f32(static_cast<float*>(im.hc_res_dev.data()),
                          static_cast<const float*>(im.qsa_out_dev.data()),
                          static_cast<const float*>(im.hc_inject.data()), hc, embd);
    return true;
}

bool Qwen4GpuBackend::moe_hc_dev_step(int il, const float* hc_norm, int hc, int embd,
                                      int hc_lr, float eps, int n_ff, int n_ff_sh,
                                      float lam, int prot) {
    Impl& im = *impl_;
    if (il < 0 || il >= im.n_layers || embd <= 0 || n_ff <= 0 || !im.model) return false;
    const std::size_t embd_z = static_cast<std::size_t>(embd);
    const std::size_t ffn_z = static_cast<std::size_t>(n_ff);
    const std::size_t fsh_z = static_cast<std::size_t>(n_ff_sh);
    const Impl::MoeStatic* ms = im.resolve_moe_static(il, embd_z);
    if (!ms) return false;
    const ResidentW& wr = *ms->router;
    const ResidentW& wsg = *ms->sh_gate;
    const ResidentW& wsu = *ms->sh_up;
    const ResidentW& wsd = *ms->sh_down;
    const int n_exp = static_cast<int>(wr.rows);
    const int n_used = static_cast<int>(im.model->qwen4_config().n_expert_used);

    const std::size_t hc_n_total = static_cast<std::size_t>(hc_lr) + static_cast<std::size_t>(hc);
    im.ensure_hc_buffers(hc, embd, hc_lr, hc_n_total);
    if (im.moe_cur_f16.size() < embd_z * sizeof(std::uint16_t)) im.moe_cur_f16 = Buffer(embd_z * sizeof(std::uint16_t));
    if (im.moe_router_cap < wr.rows) {
        im.moe_router_dev = Buffer(wr.rows * sizeof(float));
        im.moe_router_host.ensure(wr.rows);
        im.moe_router_cap = wr.rows;
    }
    if (im.moe_sh_cap < fsh_z) {
        im.moe_sh_gate_dev = Buffer(fsh_z * sizeof(float));
        im.moe_sh_up_dev = Buffer(fsh_z * sizeof(float));
        im.moe_sh_act_f16 = Buffer(fsh_z * sizeof(std::uint16_t));
        im.moe_sh_down_dev = Buffer(embd_z * sizeof(float));
        im.moe_out_host.ensure(embd_z);
        im.moe_sh_cap = fsh_z;
    }
    if (im.moe_routed_dev.size() < embd_z * sizeof(float)) im.moe_routed_dev = Buffer(embd_z * sizeof(float));
    if (im.moe_out_dev.size() < embd_z * sizeof(float)) im.moe_out_dev = Buffer(embd_z * sizeof(float));
    if (im.moe_cpu_dev.size() < embd_z * sizeof(float)) im.moe_cpu_dev = Buffer(embd_z * sizeof(float));
    im.moe_cpu_host.ensure(embd_z);
    const std::size_t desc_stride = static_cast<std::size_t>(std::max(1, n_used)) * 16;
    if (im.moe_desc_stride_u32 < desc_stride) {
        im.moe_desc_stride_u32 = desc_stride;
        im.desc_dev = Buffer(desc_stride * sizeof(std::uint32_t));
        im.moe_desc_host_ring.ensure(static_cast<std::size_t>(std::max(1, im.n_layers)) * desc_stride);
    }

    const std::string hc_prefix = "blk." + std::to_string(il) + ".hc_ffn_";
    if (!im.enqueue_hc_mix_dev(hc_prefix, hc_norm, true, hc, embd, hc_lr, eps,
                               true, static_cast<std::uint16_t*>(im.moe_cur_f16.data()))) {
        return false;
    }

    auto& q = get_sycl_queue();
    const auto* cur16 = static_cast<const std::uint16_t*>(im.moe_cur_f16.data());
    auto* router_dev = static_cast<float*>(im.moe_router_dev.data());
    kernel_linear_q4_f16_f32(cur16, static_cast<const std::uint32_t*>(wr.packed.data()),
                             static_cast<const std::uint16_t*>(wr.scales.data()),
                             nullptr, router_dev, 1, wr.cols, wr.rows);
    auto ev_router = q.memcpy(im.moe_router_host.data(), router_dev, wr.rows * sizeof(float));
    // Overlap shared expert chain with host routing.
    kernel_linear_q4_f16_f32(cur16, static_cast<const std::uint32_t*>(wsg.packed.data()),
                             static_cast<const std::uint16_t*>(wsg.scales.data()),
                             nullptr, static_cast<float*>(im.moe_sh_gate_dev.data()), 1, wsg.cols, wsg.rows);
    kernel_linear_q4_f16_f32(cur16, static_cast<const std::uint32_t*>(wsu.packed.data()),
                             static_cast<const std::uint16_t*>(wsu.scales.data()),
                             nullptr, static_cast<float*>(im.moe_sh_up_dev.data()), 1, wsu.cols, wsu.rows);
    kernel_moe_shexp_swiglu_f16(static_cast<const float*>(im.moe_sh_gate_dev.data()),
                                static_cast<const float*>(im.moe_sh_up_dev.data()),
                                static_cast<std::uint16_t*>(im.moe_sh_act_f16.data()), fsh_z);
    kernel_linear_q4_f16_f32(static_cast<const std::uint16_t*>(im.moe_sh_act_f16.data()),
                             static_cast<const std::uint32_t*>(wsd.packed.data()),
                             static_cast<const std::uint16_t*>(wsd.scales.data()),
                             nullptr, static_cast<float*>(im.moe_sh_down_dev.data()), 1, wsd.cols, wsd.rows);

    ev_router.wait();

    // Host routing with zero heap allocations.
    im.route_raw_p.resize(static_cast<std::size_t>(n_exp));
    im.route_p.resize(static_cast<std::size_t>(n_exp));
    im.route_order.resize(static_cast<std::size_t>(n_exp));
    const float* rh = im.moe_router_host.data();
    float mx = -1e30f;
    for (int e = 0; e < n_exp; ++e) mx = std::max(mx, rh[e]);
    double se = 0.0;
    float lo = 1e30f, hi = -1e30f;
    for (int e = 0; e < n_exp; ++e) {
        const float pv = std::exp(rh[e] - mx);
        im.route_raw_p[static_cast<std::size_t>(e)] = pv;
        im.route_p[static_cast<std::size_t>(e)] = pv;
        se += pv;
        lo = std::min(lo, pv);
        hi = std::max(hi, pv);
        im.route_order[static_cast<std::size_t>(e)] = e;
    }
    const float inv_se = se > 0.0 ? static_cast<float>(1.0 / se) : 0.0f;
    for (int e = 0; e < n_exp; ++e) im.route_p[static_cast<std::size_t>(e)] *= inv_se;

    const int keep = std::min(std::max(0, prot), n_used);
    const bool use_bias = (lam > 0.0f && n_used > 1 && keep < n_used && hi > lo);
    auto cmp_raw = [&](int a, int b) {
        const float ra = im.route_raw_p[static_cast<std::size_t>(a)];
        const float rb = im.route_raw_p[static_cast<std::size_t>(b)];
        if (ra != rb) return ra > rb;
        return a < b;
    };
    const int first_k = use_bias ? keep : n_used;
    if (first_k > 0) {
        std::partial_sort(im.route_order.begin(), im.route_order.begin() + first_k,
                          im.route_order.end(), cmp_raw);
    }
    if (use_bias) {
        const float bias = lam * (hi - lo);
        const Impl::LayerSlots& Lr = im.layer_slots[static_cast<std::size_t>(il)];
        im.route_res.resize(static_cast<std::size_t>(n_exp));
        for (int e = 0; e < n_exp; ++e) {
            im.route_res[static_cast<std::size_t>(e)] =
                (Lr.expert_slot[static_cast<std::size_t>(e)] >= 0) ? 1 : 0;
        }
        auto cmp_bias = [&](int a, int b) {
            const float sa = im.route_raw_p[static_cast<std::size_t>(a)] +
                             (im.route_res[static_cast<std::size_t>(a)] ? bias : 0.0f);
            const float sb = im.route_raw_p[static_cast<std::size_t>(b)] +
                             (im.route_res[static_cast<std::size_t>(b)] ? bias : 0.0f);
            if (sa != sb) return sa > sb;
            return a < b;
        };
        std::partial_sort(im.route_order.begin() + keep, im.route_order.begin() + n_used,
                          im.route_order.end(), cmp_bias);
    }

    float* urow = im.usage.data() + static_cast<std::size_t>(il) * static_cast<std::size_t>(n_exp);
    const Impl::LayerSlots& L = im.layer_slots[static_cast<std::size_t>(il)];
    const bool arena_ok = (L.n_slots > 0 && im.raw_arena != nullptr);
    im.poll_promotions();
    ++im.spill_seq_counter;

    struct ResolvedGpuExp { int ex; float w; std::uint64_t sbase; };
    std::vector<ResolvedGpuExp> gpu_ex;
    std::vector<int> cpu_ex;
    std::vector<float> cpu_w;
    gpu_ex.reserve(static_cast<std::size_t>(n_used));
    int scratch_used = 0;

    double wsum = 0.0;
    for (int i = 0; i < n_used; ++i) wsum += im.route_p[static_cast<std::size_t>(im.route_order[static_cast<std::size_t>(i)])];
    const float inv_wsum = wsum > 0.0 ? static_cast<float>(1.0 / wsum) : 1.0f;

    for (int i = 0; i < n_used; ++i) {
        const int e = im.route_order[static_cast<std::size_t>(i)];
        const float w = im.route_p[static_cast<std::size_t>(e)] * inv_wsum;
        urow[e] += 1.0f;
        const int slot = arena_ok ? L.expert_slot[static_cast<std::size_t>(e)] : -1;
        if (slot >= 0) {
            const std::uint64_t sbase = L.base_off + static_cast<std::uint64_t>(slot) * L.slot_size;
            gpu_ex.push_back({e, w, sbase});
            ++im.vram_ex_hits;
            continue;
        }
        bool streamed = false;
        if (arena_ok && im.scratch_n_slots > 0 && scratch_used < im.scratch_n_slots &&
            im.spill_n_slots > 0 && L.slot_size <= im.scratch_slot_size &&
            L.slot_size <= im.spill_slot_size) {
            // Tier 2: Pinned host BMG-Q4 spillover pool -> async PCIe DMA into VRAM scratch slot.
            if (std::uint8_t* sp = im.spill_find(il, e)) {
                const std::uint64_t sbase = im.scratch_base_off +
                    static_cast<std::uint64_t>(scratch_used++) * im.scratch_slot_size;
                q.memcpy(static_cast<std::uint8_t*>(im.raw_arena->data()) + sbase, sp, L.slot_size);
                gpu_ex.push_back({e, w, sbase});
                ++im.spill_ex_hits;
                streamed = true;
                if (urow[e] >= 4.0f) im.enqueue_promotion(il, e, urow[e]);
            } else if (im.exp_disk_open && im.has_expert_on_disk(il, e)) {
                // Tier 3: NVMe .bmgq4 disk cache -> pinned spillover slot -> async DMA to VRAM scratch.
                auto pr = im.spill_alloc(il, e);
                if (pr.first >= 0 && pr.second && im.read_expert_from_disk(il, e, pr.second, L.slot_size)) {
                    const std::uint64_t sbase = im.scratch_base_off +
                        static_cast<std::uint64_t>(scratch_used++) * im.scratch_slot_size;
                    q.memcpy(static_cast<std::uint8_t*>(im.raw_arena->data()) + sbase, pr.second, L.slot_size);
                    gpu_ex.push_back({e, w, sbase});
                    ++im.disk_ex_hits;
                    streamed = true;
                    if (urow[e] >= 4.0f) im.enqueue_promotion(il, e, urow[e]);
                }
            }
        }
        if (!streamed) {
            // Tier 4: Brand-new cold expert -> CPU AVX2 Q8_K microbatch + background transcode.
            if (arena_ok && (urow[e] >= 2.0f || (im.spill_n_slots > 0 && im.promo_pending.load() < 32))) {
                im.enqueue_promotion(il, e, urow[e]);
            }
            cpu_ex.push_back(e);
            cpu_w.push_back(w);
            ++im.cpu_ex_misses;
        }
    }

    const float* gate_inp_dev = ms->gate_inp_shexp_dev
        ? static_cast<const float*>(ms->gate_inp_shexp_dev->data()) : nullptr;

    auto launch_gpu_experts = [&]() {
        std::uint32_t* desc_slot = im.moe_desc_host_ring.data() +
                                   static_cast<std::size_t>(il) * im.moe_desc_stride_u32;
        const std::size_t ng = gpu_ex.size();
        std::memset(desc_slot, 0, ng * 16 * sizeof(std::uint32_t));
        for (std::size_t i = 0; i < ng; ++i) {
            const auto& ge = gpu_ex[i];
            const std::uint64_t sbase = ge.sbase;
            const std::uint64_t gp = sbase + L.g_off, gs = gp + L.g_packed_bytes;
            const std::uint64_t up = sbase + L.u_off, us = up + L.u_packed_bytes;
            const std::uint64_t dp = sbase + L.d_off, ds = dp + L.d_packed_bytes;
            auto put64 = [&](int at, std::uint64_t v) {
                desc_slot[i * 16 + at] = static_cast<std::uint32_t>(v & 0xFFFFFFFFu);
                desc_slot[i * 16 + at + 1] = static_cast<std::uint32_t>(v >> 32);
            };
            put64(0, gp); put64(2, gs);
            put64(4, up); put64(6, us);
            put64(8, dp); put64(10, ds);
            desc_slot[i * 16 + 12] = static_cast<std::uint32_t>(ge.ex);
            float w = ge.w;
            std::memcpy(&desc_slot[i * 16 + 13], &w, 4);
        }
        q.memcpy(im.desc_dev.data(), desc_slot, ng * 16 * sizeof(std::uint32_t));
        kernel_moe_bmg_q4_f16(cur16, static_cast<const std::uint8_t*>(im.raw_arena->data()),
                              static_cast<const std::uint32_t*>(im.desc_dev.data()),
                              static_cast<float*>(im.moe_routed_dev.data()),
                              ng, embd_z, ffn_z);
    };

    if (cpu_ex.empty()) {
        // All-resident fast path: zero second sync!
        launch_gpu_experts();
        kernel_moe_combine_share_f32(static_cast<const float*>(im.moe_routed_dev.data()),
                                     static_cast<const float*>(im.moe_sh_down_dev.data()),
                                     static_cast<const float*>(im.hc_mixed.data()),
                                     gate_inp_dev,
                                     static_cast<float*>(im.moe_out_dev.data()), embd_z);
        kernel_hc_combine_f32(static_cast<float*>(im.hc_res_dev.data()),
                              static_cast<const float*>(im.moe_out_dev.data()),
                              static_cast<const float*>(im.hc_inject.data()), hc, embd);
        im.hits += gpu_ex.size() * 3;
        return true;
    }

    // Hybrid GPU + CPU miss path: fetch hc_mixed to host, overlap CPU misses with GPU hits + shexp.
    q.memcpy(im.hc_mixed_host.data(), im.hc_mixed.data(), embd_z * sizeof(float)).wait();
    if (!gpu_ex.empty()) {
        launch_gpu_experts();
        kernel_moe_combine_share_f32(static_cast<const float*>(im.moe_routed_dev.data()),
                                     static_cast<const float*>(im.moe_sh_down_dev.data()),
                                     static_cast<const float*>(im.hc_mixed.data()),
                                     gate_inp_dev,
                                     static_cast<float*>(im.moe_out_dev.data()), embd_z);
    } else {
        kernel_moe_combine_share_f32(nullptr,
                                     static_cast<const float*>(im.moe_sh_down_dev.data()),
                                     static_cast<const float*>(im.hc_mixed.data()),
                                     gate_inp_dev,
                                     static_cast<float*>(im.moe_out_dev.data()), embd_z);
    }
    std::fill_n(im.moe_cpu_host.data(), embd_z, 0.0f);
    if (!im.run_cpu_microbatch(il, cpu_ex, cpu_w, im.hc_mixed_host.data(),
                               im.moe_cpu_host.data(), embd, n_ff)) {
        return false;
    }
    q.memcpy(im.moe_cpu_dev.data(), im.moe_cpu_host.data(), embd_z * sizeof(float));
    kernel_add_inplace_f32(static_cast<float*>(im.moe_out_dev.data()),
                           static_cast<const float*>(im.moe_cpu_dev.data()), embd_z);
    kernel_hc_combine_f32(static_cast<float*>(im.hc_res_dev.data()),
                          static_cast<const float*>(im.moe_out_dev.data()),
                          static_cast<const float*>(im.hc_inject.data()), hc, embd);
    im.hits += gpu_ex.size() * 3;
    im.misses += cpu_ex.size() * 3;
    return true;
}

bool Qwen4GpuBackend::output_hc_lm_dev_step(const float* hc_norm, int hc, int embd,
                                            int hc_lr, float eps, int vocab,
                                            float* logits_out) {
    Impl& im = *impl_;
    if (!hc_norm || !logits_out || vocab <= 0) return false;
    if (!im.lm_head_w) {
        auto it = im.resident.find("output.weight");
        if (it == im.resident.end()) return false;
        im.lm_head_w = &it->second;
    }
    const ResidentW& w = *im.lm_head_w;
    if (w.cols != static_cast<std::size_t>(embd) || w.rows != static_cast<std::size_t>(vocab))
        return false;
    im.ensure_hc_buffers(hc, embd, hc_lr, static_cast<std::size_t>(hc_lr));
    if (!im.enqueue_hc_mix_dev("output_hc_", hc_norm, false, hc, embd, hc_lr, eps,
                               false, static_cast<std::uint16_t*>(im.hc_mixed_f16.data()))) {
        return false;
    }
    if (im.lm_out_cap < static_cast<std::size_t>(vocab)) {
        im.lm_out_dev = Buffer(static_cast<std::size_t>(vocab) * sizeof(float));
        im.lm_out_host.ensure(static_cast<std::size_t>(vocab));
        im.lm_out_cap = static_cast<std::size_t>(vocab);
    }
    kernel_linear_q4_f16_f32(static_cast<const std::uint16_t*>(im.hc_mixed_f16.data()),
                             static_cast<const std::uint32_t*>(w.packed.data()),
                             static_cast<const std::uint16_t*>(w.scales.data()),
                             nullptr, static_cast<float*>(im.lm_out_dev.data()), 1, w.cols, w.rows);
    get_sycl_queue().memcpy(im.lm_out_host.data(), im.lm_out_dev.data(),
                            static_cast<std::size_t>(vocab) * sizeof(float)).wait();
    std::memcpy(logits_out, im.lm_out_host.data(), static_cast<std::size_t>(vocab) * sizeof(float));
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

    // x f16 buffer via existing x_dev_f16 (pinned host staging, async H2D).
    if (im.x_dev_f16.size() < static_cast<std::size_t>(embd) * sizeof(std::uint16_t)) {
        im.x_dev_f16 = Buffer(static_cast<std::size_t>(embd) * sizeof(std::uint16_t));
    }
    im.x_host_f16.ensure(static_cast<std::size_t>(embd));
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
    q.memcpy(im.x_dev_f16.data(), im.x_host_f16.data(), static_cast<std::size_t>(embd) * sizeof(std::uint16_t));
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
    // 2. Prep: conv1d + silu + hist update + beta/gate + L2 norms (reset hist at pos==0).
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
        qkv_dim, z_dim, conv_channels, n_k, n_v, S, d_conv, eps, pos == 0);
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
    im.ensure_qsa_kv(L, static_cast<std::size_t>(pos), total_tok, kv_dim);
    const std::size_t hd_f = static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(hd);
    const std::size_t in_floats = 2 * hd_f + 2 * kv_dim;
    if (im.qsa_in_cap < in_floats) {
        im.qsa_in_dev = Buffer(in_floats * sizeof(float));
        im.qsa_in_host.ensure(in_floats);
        im.qsa_in_cap = in_floats;
    }
    if (im.qsa_mask_cap < total_tok) {
        im.qsa_mask_dev = Buffer(total_tok);
        im.qsa_mask_host.ensure(total_tok);
        im.qsa_mask_cap = total_tok;
    }
    if (im.qsa_out_cap < hd_f) {
        im.qsa_out_dev = Buffer(hd_f * sizeof(float));
        im.qsa_out_cap = hd_f;
    }
    float* inh = im.qsa_in_host.data();
    float* in = static_cast<float*>(im.qsa_in_dev.data());
    const std::size_t off_q = 0;
    const std::size_t off_k = hd_f;
    const std::size_t off_v = hd_f + kv_dim;
    const std::size_t off_gate = hd_f + 2 * kv_dim;
    std::memcpy(inh + off_q, q_norm, hd_f * sizeof(float));
    std::memcpy(inh + off_k, k_new, kv_dim * sizeof(float));
    std::memcpy(inh + off_v, v_new, kv_dim * sizeof(float));
    std::memcpy(inh + off_gate, gate_q, hd_f * sizeof(float));
    auto& q = get_sycl_queue();
    q.memcpy(in, inh, in_floats * sizeof(float));
    std::uint8_t* mask_dev = nullptr;
    if (keep_mask) {
        std::memcpy(im.qsa_mask_host.data(), keep_mask, total_tok);
        q.memcpy(im.qsa_mask_dev.data(), im.qsa_mask_host.data(), total_tok);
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
    (void)w_down; (void)w_up;
    Impl& im = *impl_;
    const std::size_t hc_dim = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
    const std::size_t n_total = static_cast<std::size_t>(hc_lr) + (has_inject ? static_cast<std::size_t>(hc) : 0);
    im.ensure_hc_buffers(hc, embd, hc_lr, n_total);
    im.res_hc_host.ensure(hc_dim);
    std::memcpy(im.res_hc_host.data(), res_hc, hc_dim * sizeof(float));
    auto& q = get_sycl_queue();
    q.memcpy(im.hc_res_dev.data(), im.res_hc_host.data(), hc_dim * sizeof(float));
    if (!im.enqueue_hc_mix_dev(prefix, w_norm, has_inject, hc, embd, hc_lr, eps,
                               true, static_cast<std::uint16_t*>(im.hc_mixed_f16.data()))) {
        return false;
    }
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

    const bool gpu_kernel_compatible = (L.n_slots > 0 && im.raw_arena != nullptr);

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
                  << " n_sync=" << im.total_sync_calls << "\n";
        im.gpu_trace_ms = 0.0;
        im.t_gpu_launch_ms = 0.0;
        im.total_sync_calls = 0;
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
    return true;
}

bool Qwen4GpuBackend::moe_layer_step(int il, const float* cur, int embd, int n_ff,
                                     int n_ff_sh, float lam, int prot, float* out) {
    Impl& im = *impl_;
    if (il < 0 || il >= im.n_layers || embd <= 0 || n_ff <= 0 || !im.model) return false;
    const std::size_t embd_z = static_cast<std::size_t>(embd);
    const std::size_t ffn_z = static_cast<std::size_t>(n_ff);
    const std::size_t fsh_z = static_cast<std::size_t>(n_ff_sh);
    const Impl::MoeStatic* ms = im.resolve_moe_static(il, embd_z);
    if (!ms) return false;
    const ResidentW& wr = *ms->router;
    const ResidentW& wsg = *ms->sh_gate;
    const ResidentW& wsu = *ms->sh_up;
    const ResidentW& wsd = *ms->sh_down;
    const int n_exp = static_cast<int>(wr.rows);
    const int n_used = static_cast<int>(im.model->qwen4_config().n_expert_used);

    if (im.moe_cur_f16.size() < embd_z * sizeof(std::uint16_t)) im.moe_cur_f16 = Buffer(embd_z * sizeof(std::uint16_t));
    im.x_host_f16.ensure(embd_z);
    for (int k = 0; k < embd; ++k) im.x_host_f16[static_cast<std::size_t>(k)] = f32_to_fp16_bits(cur[k]);
    if (im.moe_router_cap < wr.rows) {
        im.moe_router_dev = Buffer(wr.rows * sizeof(float));
        im.moe_router_host.ensure(wr.rows);
        im.moe_router_cap = wr.rows;
    }
    if (im.moe_sh_cap < fsh_z) {
        im.moe_sh_gate_dev = Buffer(fsh_z * sizeof(float));
        im.moe_sh_up_dev = Buffer(fsh_z * sizeof(float));
        im.moe_sh_act_f16 = Buffer(fsh_z * sizeof(std::uint16_t));
        im.moe_sh_down_dev = Buffer(embd_z * sizeof(float));
        im.moe_out_host.ensure(embd_z);
        im.moe_sh_cap = fsh_z;
    }
    if (im.moe_routed_dev.size() < embd_z * sizeof(float)) im.moe_routed_dev = Buffer(embd_z * sizeof(float));
    if (im.moe_out_dev.size() < embd_z * sizeof(float)) im.moe_out_dev = Buffer(embd_z * sizeof(float));
    const std::size_t desc_stride = static_cast<std::size_t>(std::max(1, n_used)) * 16;
    if (im.moe_desc_stride_u32 < desc_stride) {
        im.moe_desc_stride_u32 = desc_stride;
        im.desc_dev = Buffer(desc_stride * sizeof(std::uint32_t));
        im.moe_desc_host_ring.ensure(static_cast<std::size_t>(std::max(1, im.n_layers)) * desc_stride);
    }

    float share = 1.0f;
    if (static_cast<std::size_t>(il) < im.sh_gate_inp_vec.size() &&
        im.sh_gate_inp_vec[static_cast<std::size_t>(il)].size() == embd_z) {
        const auto& gv = im.sh_gate_inp_vec[static_cast<std::size_t>(il)];
        double sg = 0.0;
        for (int i = 0; i < embd; ++i) sg += static_cast<double>(cur[i]) * gv[static_cast<std::size_t>(i)];
        share = 1.0f / (1.0f + std::exp(-static_cast<float>(sg)));
    }

    auto& q = get_sycl_queue();
    const auto* cur16 = static_cast<const std::uint16_t*>(im.moe_cur_f16.data());
    q.memcpy(im.moe_cur_f16.data(), im.x_host_f16.data(), embd_z * sizeof(std::uint16_t));
    auto* router_dev = static_cast<float*>(im.moe_router_dev.data());
    kernel_linear_q4_f16_f32(cur16, static_cast<const std::uint32_t*>(wr.packed.data()),
                             static_cast<const std::uint16_t*>(wr.scales.data()),
                             nullptr, router_dev, 1, wr.cols, wr.rows);
    auto ev_router = q.memcpy(im.moe_router_host.data(), router_dev, wr.rows * sizeof(float));
    kernel_linear_q4_f16_f32(cur16, static_cast<const std::uint32_t*>(wsg.packed.data()),
                             static_cast<const std::uint16_t*>(wsg.scales.data()),
                             nullptr, static_cast<float*>(im.moe_sh_gate_dev.data()), 1, wsg.cols, wsg.rows);
    kernel_linear_q4_f16_f32(cur16, static_cast<const std::uint32_t*>(wsu.packed.data()),
                             static_cast<const std::uint16_t*>(wsu.scales.data()),
                             nullptr, static_cast<float*>(im.moe_sh_up_dev.data()), 1, wsu.cols, wsu.rows);
    kernel_moe_shexp_swiglu_f16(static_cast<const float*>(im.moe_sh_gate_dev.data()),
                                static_cast<const float*>(im.moe_sh_up_dev.data()),
                                static_cast<std::uint16_t*>(im.moe_sh_act_f16.data()), fsh_z);
    kernel_linear_q4_f16_f32(static_cast<const std::uint16_t*>(im.moe_sh_act_f16.data()),
                             static_cast<const std::uint32_t*>(wsd.packed.data()),
                             static_cast<const std::uint16_t*>(wsd.scales.data()),
                             nullptr, static_cast<float*>(im.moe_sh_down_dev.data()), 1, wsd.cols, wsd.rows);
    ev_router.wait();

    im.route_raw_p.resize(static_cast<std::size_t>(n_exp));
    im.route_p.resize(static_cast<std::size_t>(n_exp));
    im.route_order.resize(static_cast<std::size_t>(n_exp));
    const float* rh = im.moe_router_host.data();
    float mx = -1e30f;
    for (int e = 0; e < n_exp; ++e) mx = std::max(mx, rh[e]);
    double se = 0.0;
    float lo = 1e30f, hi = -1e30f;
    for (int e = 0; e < n_exp; ++e) {
        const float pv = std::exp(rh[e] - mx);
        im.route_raw_p[static_cast<std::size_t>(e)] = pv;
        im.route_p[static_cast<std::size_t>(e)] = pv;
        se += pv;
        lo = std::min(lo, pv);
        hi = std::max(hi, pv);
        im.route_order[static_cast<std::size_t>(e)] = e;
    }
    const float inv_se = se > 0.0 ? static_cast<float>(1.0 / se) : 0.0f;
    for (int e = 0; e < n_exp; ++e) im.route_p[static_cast<std::size_t>(e)] *= inv_se;

    const int keep = std::min(std::max(0, prot), n_used);
    const bool use_bias = (lam > 0.0f && n_used > 1 && keep < n_used && hi > lo);
    auto cmp_raw = [&](int a, int b) {
        const float ra = im.route_raw_p[static_cast<std::size_t>(a)];
        const float rb = im.route_raw_p[static_cast<std::size_t>(b)];
        if (ra != rb) return ra > rb;
        return a < b;
    };
    const int first_k = use_bias ? keep : n_used;
    if (first_k > 0) {
        std::partial_sort(im.route_order.begin(), im.route_order.begin() + first_k,
                          im.route_order.end(), cmp_raw);
    }
    if (use_bias) {
        const float bias = lam * (hi - lo);
        const Impl::LayerSlots& Lr = im.layer_slots[static_cast<std::size_t>(il)];
        im.route_res.resize(static_cast<std::size_t>(n_exp));
        for (int e = 0; e < n_exp; ++e) {
            im.route_res[static_cast<std::size_t>(e)] =
                (Lr.expert_slot[static_cast<std::size_t>(e)] >= 0) ? 1 : 0;
        }
        auto cmp_bias = [&](int a, int b) {
            const float sa = im.route_raw_p[static_cast<std::size_t>(a)] +
                             (im.route_res[static_cast<std::size_t>(a)] ? bias : 0.0f);
            const float sb = im.route_raw_p[static_cast<std::size_t>(b)] +
                             (im.route_res[static_cast<std::size_t>(b)] ? bias : 0.0f);
            if (sa != sb) return sa > sb;
            return a < b;
        };
        std::partial_sort(im.route_order.begin() + keep, im.route_order.begin() + n_used,
                          im.route_order.end(), cmp_bias);
    }
    float* urow = im.usage.data() + static_cast<std::size_t>(il) * static_cast<std::size_t>(n_exp);
    const Impl::LayerSlots& L = im.layer_slots[static_cast<std::size_t>(il)];
    const bool arena_ok = (L.n_slots > 0 && im.raw_arena != nullptr);
    im.poll_promotions();
    std::vector<int> sel(static_cast<std::size_t>(n_used));
    std::vector<float> wts(static_cast<std::size_t>(n_used));
    double wsum = 0.0;
    bool all_resident = arena_ok;
    for (int i = 0; i < n_used; ++i) {
        const int e = im.route_order[static_cast<std::size_t>(i)];
        sel[static_cast<std::size_t>(i)] = e;
        wts[static_cast<std::size_t>(i)] = im.route_p[static_cast<std::size_t>(e)];
        wsum += wts[static_cast<std::size_t>(i)];
        if (!arena_ok || L.expert_slot[static_cast<std::size_t>(e)] < 0) all_resident = false;
    }
    if (!all_resident) {
        q.wait();
        return false;
    }
    for (int i = 0; i < n_used; ++i) urow[sel[static_cast<std::size_t>(i)]] += 1.0f;
    if (wsum > 0.0) for (float& w : wts) w = static_cast<float>(w / wsum);
    std::uint32_t* desc_slot = im.moe_desc_host_ring.data() +
                               static_cast<std::size_t>(il) * im.moe_desc_stride_u32;
    std::memset(desc_slot, 0, static_cast<std::size_t>(n_used) * 16 * sizeof(std::uint32_t));
    for (int i = 0; i < n_used; ++i) {
        const int e = sel[static_cast<std::size_t>(i)];
        const int slot = L.expert_slot[static_cast<std::size_t>(e)];
        const std::uint64_t sbase = L.base_off + static_cast<std::uint64_t>(slot) * L.slot_size;
        const std::uint64_t gp = sbase + L.g_off, gs = gp + L.g_packed_bytes;
        const std::uint64_t up = sbase + L.u_off, us = up + L.u_packed_bytes;
        const std::uint64_t dp = sbase + L.d_off, ds = dp + L.d_packed_bytes;
        auto put64 = [&](int at, std::uint64_t v) {
            desc_slot[static_cast<std::size_t>(i) * 16 + at] = static_cast<std::uint32_t>(v & 0xFFFFFFFFu);
            desc_slot[static_cast<std::size_t>(i) * 16 + at + 1] = static_cast<std::uint32_t>(v >> 32);
        };
        put64(0, gp); put64(2, gs);
        put64(4, up); put64(6, us);
        put64(8, dp); put64(10, ds);
        desc_slot[static_cast<std::size_t>(i) * 16 + 12] = static_cast<std::uint32_t>(e);
        float w = wts[static_cast<std::size_t>(i)];
        std::memcpy(&desc_slot[static_cast<std::size_t>(i) * 16 + 13], &w, 4);
    }
    q.memcpy(im.desc_dev.data(), desc_slot, static_cast<std::size_t>(n_used) * 16 * sizeof(std::uint32_t));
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
std::size_t Qwen4GpuBackend::expert_cache_bytes() const { return impl_->raw_arena_size; }
std::size_t Qwen4GpuBackend::expert_misses() const { return impl_->misses; }
std::size_t Qwen4GpuBackend::expert_hits() const { return impl_->hits; }

} // namespace battlemage
#endif // BATTLEMAGE_USE_SYCL
