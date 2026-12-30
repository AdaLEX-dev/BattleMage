#ifdef BATTLEMAGE_USE_SYCL
#include "qwen4_gpu.h"

#include "cpu_kernels.h"
#include "kernels.h"
#include "quant.h"
#include "xedraft_ar32.h"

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
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <list>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <dxgi1_4.h>
#endif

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

inline double subprof_now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now().time_since_epoch()).count();
}

void query_dxgi_vram_mb(double& free_mb, double& usage_mb, double& budget_mb) {
    free_mb = 0.0; usage_mb = 0.0; budget_mb = 0.0;
#ifdef _WIN32
    using CreateFactoryFn = HRESULT (WINAPI*)(REFIID, void**);
    static const CreateFactoryFn create_fn = []() -> CreateFactoryFn {
        HMODULE mod = LoadLibraryA("dxgi.dll");
        if (!mod) return nullptr;
        return reinterpret_cast<CreateFactoryFn>(
            reinterpret_cast<void*>(GetProcAddress(mod, "CreateDXGIFactory1")));
    }();
    if (!create_fn) return;
    IDXGIFactory1* fac = nullptr;
    if (FAILED(create_fn(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&fac))) || !fac) return;
    for (UINT i = 0; ; ++i) {
        IDXGIAdapter1* ad1 = nullptr;
        if (fac->EnumAdapters1(i, &ad1) == DXGI_ERROR_NOT_FOUND) break;
        if (!ad1) continue;
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(ad1->GetDesc1(&desc)) && desc.VendorId == 0x8086u &&
            (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0) {
            IDXGIAdapter3* ad3 = nullptr;
            if (SUCCEEDED(ad1->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&ad3))) && ad3) {
                DXGI_QUERY_VIDEO_MEMORY_INFO info{};
                if (SUCCEEDED(ad3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
                    const double scale = 1.0 / (1024.0 * 1024.0);
                    usage_mb = static_cast<double>(info.CurrentUsage) * scale;
                    budget_mb = static_cast<double>(info.Budget) * scale;
                    free_mb = (budget_mb > usage_mb) ? (budget_mb - usage_mb) : 0.0;
                }
                ad3->Release();
                ad1->Release();
                break;
            }
        }
        ad1->Release();
    }
    fac->Release();
#endif
}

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
        case GGMLType::MXFP4:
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
        if (ov_h_ != INVALID_HANDLE_VALUE) {
            CloseHandle(ov_h_);
            ov_h_ = INVALID_HANDLE_VALUE;
        }
#else
        if (fp_) {
            std::fclose(fp_);
            fp_ = nullptr;
        }
#endif
    }

    // Open a second unbuffered overlapped handle for positional parallel reads / writes
    // (does not perturb the shared file pointer used by sequential read_at/write_at).
    bool open_overlapped_read() {
#ifdef _WIN32
        if (ov_h_ != INVALID_HANDLE_VALUE) return true;
        if (h_ == INVALID_HANDLE_VALUE) return false;
        // Re-open by handle path is not trivial; caller uses open_overlapped_read_path instead.
        return false;
#else
        return false;
#endif
    }

    bool open_overlapped_read_path(const std::string& path) {
#ifdef _WIN32
        if (ov_h_ != INVALID_HANDLE_VALUE) return true;
        // Use buffered overlapped flag (NO_BUFFERING requires exact sector-aligned offsets/sizes
        // which vary by expert slot_size; buffered overlapped still gives full concurrent positional I/O).
        ov_h_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                            OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
        return ov_h_ != INVALID_HANDLE_VALUE;
#else
        (void)path;
        return false;
#endif
    }

    bool overlapped_open() const {
#ifdef _WIN32
        return ov_h_ != INVALID_HANDLE_VALUE;
#else
        return false;
#endif
    }

    // Thread-safe positional read on the overlapped handle. Returns bytes read or -1 on error.
    // If `sector_aligned` is true and handle is FILE_FLAG_NO_BUFFERING, offset/len/dst must be
    // sector aligned (caller ensures via aligned buffer); this wrapper handles arbitrary offsets
    // by using the buffered overlapped handle fallback.
    bool read_at_overlapped(std::uint64_t off, void* dst, std::size_t len) const {
        if (len == 0) return true;
#ifdef _WIN32
        if (ov_h_ != INVALID_HANDLE_VALUE) {
            auto* out = static_cast<std::uint8_t*>(dst);
            constexpr std::size_t CHUNK = 1u << 20; // 1 MiB chunks
            std::size_t done = 0;
            while (done < len) {
                const DWORD want = static_cast<DWORD>(std::min<std::size_t>(len - done, CHUNK));
                OVERLAPPED ov{};
                ov.Offset = static_cast<DWORD>((off + done) & 0xFFFFFFFFull);
                ov.OffsetHigh = static_cast<DWORD>(((off + done) >> 32) & 0xFFFFFFFFull);
                HANDLE ev = CreateEventA(nullptr, TRUE, FALSE, nullptr);
                if (!ev) return false;
                ov.hEvent = ev;
                DWORD got = 0;
                BOOL ok = ReadFile(ov_h_, out + done, want, &got, &ov);
                if (!ok) {
                    const DWORD err = GetLastError();
                    if (err == ERROR_IO_PENDING) {
                        if (!GetOverlappedResult(ov_h_, &ov, &got, TRUE)) {
                            CloseHandle(ev);
                            return false;
                        }
                    } else {
                        CloseHandle(ev);
                        return false;
                    }
                }
                CloseHandle(ev);
                if (got == 0) return false;
                done += got;
            }
            return true;
        }
#endif
        return read_at(off, dst, len);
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
    HANDLE ov_h_ = INVALID_HANDLE_VALUE;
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
    // Mix total split-file size (from GGUFReader shard sum) so same-shape quant-tier
    // or ablation swaps cannot silently reuse stale cached weights.
    h = mix(h, model->gguf_total_size());
    if (!model->gguf_path().empty()) {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(model->gguf_path(), ec);
        if (!ec) h = mix(h, static_cast<std::uint64_t>(sz));
    }
    // Mix identity metadata KVs when available.
    if (const GGUFMeta* meta = model->gguf_meta()) {
        for (const auto& kv : meta->kv) {
            if (kv.key == "general.name" || kv.key == "general.quantized_by" ||
                kv.key == "general.file_type" || kv.key == "general.size_label") {
                h = mix_str(h, kv.key);
                h = mix_str(h, kv.string_value);
                h = mix(h, static_cast<std::uint64_t>(kv.int_value));
            }
        }
        // Full tensor table fingerprint: names, GGML types, dims, and byte sizes.
        // Cheap (~912 entries) and isolates stock vs abliterated vs re-quantized files.
        for (const auto& ti : meta->tensors) {
            h = mix_str(h, ti.name);
            h = mix(h, static_cast<std::uint64_t>(ti.type));
            h = mix(h, ti.size_bytes);
            for (std::int64_t d : ti.dims) h = mix(h, static_cast<std::uint64_t>(d));
        }
    }
    // Content sample hash: catches same-shape/same-size weight swaps (e.g. stock vs abliterated
    // checkpoints). Samples 256 bytes at start/mid/end of key non-expert, expert, and MTP tensors.
    const std::string sample_tensors[] = {
        "token_embd.weight",
        "output.weight",
        "blk.0.attn_qkv_gate.weight",
        "blk.0.ffn_gate_exps.weight",
        "blk.10.ffn_down_exps.weight",
        "blk.39.ffn_up_exps.weight",
        "blk.40.nextn.eh_proj.weight"
    };
    const int last_l = static_cast<int>(std::max<std::int64_t>(0, c.n_layers - 1));
    const std::string last_name = (c.n_layers <= 0)
        ? std::string() : ("blk." + std::to_string(last_l) + ".ffn_down_exps.weight");
    auto sample = [&](const std::string& name) {
        if (name.empty()) return;
        const TensorInfo* ti = model->get_tensor_info(name);
        if (!ti || ti->size_bytes < 768) return;
        const std::size_t win = 256;
        const std::uint64_t offs[3] = {0, (ti->size_bytes / 2) & ~std::size_t(255), ti->size_bytes - win};
        for (std::uint64_t off : offs) {
            if (const std::uint8_t* p = model->tensor_raw_ptr(name, off, win)) {
                for (std::size_t i = 0; i < win; ++i) {
                    h ^= p[i];
                    h *= 1099511628211ull;
                }
            }
        }
    };
    for (const auto& s : sample_tensors) sample(s);
    sample(last_name);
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
    if (avail_mb <= 3072) return 0;
    const std::size_t reserve_mb = 3584; // comfortable OS/desktop headroom under 16 GB
    const std::size_t headroom = avail_mb - reserve_mb;
    const std::size_t total_cap = (total_mb > 2048) ? (total_mb * 32 / 100) : 0;
    const std::size_t mb = std::min({std::size_t(5120), headroom, total_cap});
    if (mb < 128) return 0;
    return mb << 20;
#else
    return 3072ull << 20;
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

    // ---- Per-layer BMG-Q4 (+ optional BMG-Q3) VRAM expert slot pools ----
    // Each slot holds one expert: gate[B, ffn, embd], up[B, ffn, embd], down[B, embd, ffn],
    // each stored as BMG-Q4 (packed uint32 + fp16 scales, group-32) or BMG-Q3 (3 u32 + fp16).
    struct LayerSlots {
        std::size_t g_rows = 0, g_cols = 0, g_bytes = 0, g_packed_bytes = 0, g_scales_bytes = 0, g_off = 0;
        std::size_t u_rows = 0, u_cols = 0, u_bytes = 0, u_packed_bytes = 0, u_scales_bytes = 0, u_off = 0;
        std::size_t d_rows = 0, d_cols = 0, d_bytes = 0, d_packed_bytes = 0, d_scales_bytes = 0, d_off = 0;
        std::size_t slot_size = 0;
        std::uint64_t base_off = 0;
        int n_slots = 0;
        std::vector<int> owner;       // [n_slots] expert index or -1
        std::vector<int> expert_slot; // [n_experts] Q4 slot or -1

        // Optional BMG-Q3 VRAM tier (Phase C).
        std::size_t q3_g_bytes = 0, q3_g_packed_bytes = 0, q3_g_scales_bytes = 0, q3_g_off = 0;
        std::size_t q3_u_bytes = 0, q3_u_packed_bytes = 0, q3_u_scales_bytes = 0, q3_u_off = 0;
        std::size_t q3_d_bytes = 0, q3_d_packed_bytes = 0, q3_d_scales_bytes = 0, q3_d_off = 0;
        std::size_t q3_slot_size = 0;
        std::uint64_t q3_base_off = 0;
        int n_q3_slots = 0;
        std::vector<int> q3_owner;       // [n_q3_slots] expert index or -1
        std::vector<int> expert_q3_slot; // [n_experts] Q3 slot or -1

        // Optional BMG-Q2 VRAM tier (Track B).
        std::size_t q2_g_bytes = 0, q2_g_packed_bytes = 0, q2_g_scales_bytes = 0, q2_g_off = 0;
        std::size_t q2_u_bytes = 0, q2_u_packed_bytes = 0, q2_u_scales_bytes = 0, q2_u_off = 0;
        std::size_t q2_d_bytes = 0, q2_d_packed_bytes = 0, q2_d_scales_bytes = 0, q2_d_off = 0;
        std::size_t q2_slot_size = 0;
        std::uint64_t q2_base_off = 0;
        int n_q2_slots = 0;
        std::vector<int> q2_owner;       // [n_q2_slots] expert index or -1
        std::vector<int> expert_q2_slot; // [n_experts] Q2 slot or -1
    };
    int expert_q3_mode = 0;       // 0=all Q4, 1=tiered Q4-hot + Q3-tail, 2=all routed Q3
    int expert_q2_mode = 0;       // 0=off, 1=tiered hot + Q2-tail, 2=all routed Q2
    bool spill_is_q2 = false;     // pinned spillover pool stores BMG-Q2 slots
    bool exl3_active = false;     // 100%-VRAM-resident EXL3 (mul1, 2-bit) routed experts
    bool exl3_wpack_active = false; // repacked BMGEWP01 ESIMD dp4a + XMX DPAS layout
    std::string exl3_path;
    std::string exl3_wpack_path;
    std::unique_ptr<Buffer> exl3_arena;
    std::uint64_t exl3_slot_bytes = 0;
    std::uint64_t exl3_gu_proj_bytes = 0;
    std::uint64_t exl3_gu_tr_bytes = 0;
    std::uint64_t exl3_d_tr_bytes = 0;
    Buffer exl3_m1_mask_dev;
    Buffer exl3_m1_w_dev;
    Buffer exl3_tmp_w_;
    Buffer exl3_tmp_x_;
    Buffer exl3_tmp_xr_;
    Buffer exl3_tmp_yg_;
    Buffer exl3_tmp_yu_;
    Buffer exl3_tmp_y16_;
    Buffer exl3_tmp_af16_;
    Buffer exl3_tmp_df32_;
    Buffer exl3_tmp_df16_;
    Buffer exl3_tmp_out16_;
    Buffer exl3_gather_idx_;
    bool exl3_stream = true;      // v2 raw-layout streaming EXL3 kernels (BATTLEMAGE_EXL3_STREAM=0 -> v1 fallback)
    Buffer exl3_pref_row_tok_;
    Buffer exl3_pref_row_ex_;
    Buffer exl3_pref_blocks_;
    Buffer exl3_pref_xrot_g_;
    Buffer exl3_pref_xrot_u_;
    Buffer exl3_pref_yg_;
    Buffer exl3_pref_yu_;
    Buffer exl3_pref_ard_;
    Buffer exl3_pref_drows_;
    // v1.1 Phase 1 v2: L2-strip EXL3 prefill buffers (zero per-strip sync/atomics)
    Buffer exl3_strip_w_f16_;
    Buffer exl3_strip_ex_ids_;
    Buffer exl3_strip_desc_;
    Buffer exl3_strip_tile_map_;
    Buffer exl3_strip_d_all_f16_;
    Buffer exl3_strip_tok_slot_rows_;
    // v1.1 Phase 1 v3: SLM-reduced row sums for fused BM=32 x BN=32 EXL3->XMX prefill
    Buffer exl3_pref_asum_g_;
    Buffer exl3_pref_asum_u_;
    Buffer exl3_pref_asum_d_;
    double exl3_sp_xrot_ms_ = 0.0, exl3_sp_deq_ms_ = 0.0, exl3_sp_xmx_ms_ = 0.0;
    double exl3_sp_swi_ms_ = 0.0, exl3_sp_post_ms_ = 0.0, exl3_sp_red_ms_ = 0.0;
    double exl3_sp_tail_ms_ = 0.0, exl3_sp_h2d_ms_ = 0.0;
    std::size_t exl3_sp_layers_ = 0, exl3_sp_strips_ = 0;

    void release_exl3_prefill_scratch() {
        if (exl3_strip_d_all_f16_.size() == 0 && exl3_pref_xrot_g_.size() == 0 &&
            exl3_strip_w_f16_.size() == 0) {
            return;
        }
        get_sycl_queue().wait();
        exl3_pref_xrot_g_ = Buffer();
        exl3_pref_xrot_u_ = Buffer();
        exl3_pref_yg_ = Buffer();
        exl3_pref_yu_ = Buffer();
        exl3_pref_ard_ = Buffer();
        exl3_pref_drows_ = Buffer();
        exl3_pref_asum_g_ = Buffer();
        exl3_pref_asum_u_ = Buffer();
        exl3_pref_asum_d_ = Buffer();
        exl3_strip_d_all_f16_ = Buffer();
        exl3_strip_w_f16_ = Buffer();
        exl3_pref_row_tok_ = Buffer();
        exl3_pref_row_ex_ = Buffer();
        exl3_pref_blocks_ = Buffer();
    }
    double expert_q4_hot_frac = 0.50;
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
    struct DiskWriteReq {
        std::size_t idx = 0;
        std::uint64_t offset = 0;
        std::vector<std::uint8_t> data;
    };
    bool bmg_cache_enabled = true;
    std::uint64_t model_fingerprint = 0;
    std::string resident_cache_path;
    std::string expert_cache_path;
    std::string expert_q3_cache_path;
    std::string expert_q2_cache_path;
    PinnedBuf<std::uint8_t> io_stage;

    LargeBinaryFile exp_disk_file;
    mutable std::mutex exp_disk_mu;
    std::vector<ExpertCacheIndexEntry> exp_disk_index;
    std::uint64_t exp_disk_end = 0;
    bool exp_disk_open = false;
    bool exp_disk_dirty = false;

    // Optional BMG-Q3 disk cache (qwen4-experts.bmgq3, magic BMG30001).
    LargeBinaryFile exp_q3_disk_file;
    mutable std::mutex exp_q3_disk_mu;
    std::vector<ExpertCacheIndexEntry> exp_q3_disk_index;
    std::uint64_t exp_q3_disk_end = 0;
    bool exp_q3_disk_open = false;
    bool exp_q3_disk_dirty = false;

    // Optional BMG-Q2 disk cache (qwen4-experts.bmgq2, magic BMG20001).
    LargeBinaryFile exp_q2_disk_file;
    mutable std::mutex exp_q2_disk_mu;
    std::vector<ExpertCacheIndexEntry> exp_q2_disk_index;
    std::uint64_t exp_q2_disk_end = 0;
    bool exp_q2_disk_open = false;
    bool exp_q2_disk_dirty = false;
    // Optional async Q2 disk writer thread.
    std::thread q2_writer_thread;
    std::mutex q2_writer_mu;
    std::condition_variable q2_writer_cv;
    std::deque<DiskWriteReq> q2_writer_queue;
    std::unordered_set<std::size_t> q2_write_pending;
    bool q2_writer_stop = false;
    void q2_writer_loop() {
        for (;;) {
            DiskWriteReq req;
            {
                std::unique_lock<std::mutex> lk(q2_writer_mu);
                q2_writer_cv.wait(lk, [&] { return q2_writer_stop || !q2_writer_queue.empty(); });
                if (q2_writer_queue.empty() && q2_writer_stop) break;
                req = std::move(q2_writer_queue.front());
                q2_writer_queue.pop_front();
            }
            bool ok = false;
            {
                std::lock_guard<std::mutex> lk(exp_q2_disk_mu);
                if (exp_q2_disk_open) ok = exp_q2_disk_file.write_at(req.offset, req.data.data(), req.data.size());
                if (ok && req.idx < exp_q2_disk_index.size()) {
                    exp_q2_disk_index[req.idx].file_offset = req.offset;
                    exp_q2_disk_index[req.idx].byte_size = static_cast<std::uint32_t>(req.data.size());
                    exp_q2_disk_index[req.idx].flags = 0;
                    exp_q2_disk_dirty = true;
                }
                q2_write_pending.erase(req.idx);
            }
        }
    }
    void start_q2_writer() {
        if (q2_writer_thread.joinable()) return;
        q2_writer_stop = false;
        q2_writer_thread = std::thread([this] { q2_writer_loop(); });
    }
    void stop_q2_writer() {
        if (!q2_writer_thread.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(q2_writer_mu);
            q2_writer_stop = true;
        }
        q2_writer_cv.notify_all();
        q2_writer_thread.join();
        q2_write_pending.clear();
    }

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
    int spill_evict_before_layer = -1; // prefer evicting experts from layers < this during Layer-Major prefill
    bool spill_layer_major = false;    // true only during Layer-Major layer (layers never revisited)

    static std::uint64_t spill_key(int il, int ex) {
        return (static_cast<std::uint64_t>(il) << 24) | static_cast<std::uint64_t>(ex);
    }

    // ---- Background disk writer for .bmgq4 append-only cache (keeps write-backs off prefill critical path) ----
    std::thread disk_writer_thread;
    std::mutex disk_writer_mu;
    std::condition_variable disk_writer_cv;
    std::deque<DiskWriteReq> disk_writer_queue;
    std::unordered_set<std::size_t> disk_write_pending;
    bool disk_writer_stop = false;
    double disk_write_bg_ms = 0.0;
    std::atomic<std::size_t> disk_write_bg_done{0};

    void disk_writer_loop() {
        for (;;) {
            DiskWriteReq req;
            {
                std::unique_lock<std::mutex> lk(disk_writer_mu);
                disk_writer_cv.wait(lk, [&] { return disk_writer_stop || !disk_writer_queue.empty(); });
                if (disk_writer_queue.empty() && disk_writer_stop) break;
                req = std::move(disk_writer_queue.front());
                disk_writer_queue.pop_front();
            }
            const auto t0 = std::chrono::high_resolution_clock::now();
            bool ok = false;
            {
                std::lock_guard<std::mutex> lk(exp_disk_mu);
                if (exp_disk_open) ok = exp_disk_file.write_at(req.offset, req.data.data(), req.data.size());
            }
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::high_resolution_clock::now() - t0).count();
            disk_write_bg_ms += ms;
            {
                std::lock_guard<std::mutex> lk(exp_disk_mu);
                if (ok && req.idx < exp_disk_index.size()) {
                    exp_disk_index[req.idx].file_offset = req.offset;
                    exp_disk_index[req.idx].byte_size = static_cast<std::uint32_t>(req.data.size());
                    exp_disk_index[req.idx].flags = 0;
                    exp_disk_dirty = true;
                }
                disk_write_pending.erase(req.idx);
            }
            disk_write_bg_done.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void start_disk_writer() {
        if (disk_writer_thread.joinable()) return;
        disk_writer_stop = false;
        disk_writer_thread = std::thread([this] { disk_writer_loop(); });
    }

    void stop_disk_writer() {
        if (!disk_writer_thread.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(disk_writer_mu);
            disk_writer_stop = true;
        }
        disk_writer_cv.notify_all();
        disk_writer_thread.join();
        disk_write_pending.clear();
    }

    bool append_expert_to_disk_async(int il, int ex, const std::uint8_t* src, std::size_t size) {
        if (!exp_disk_open || il < 0 || il >= n_layers || ex < 0 || ex >= n_experts || size == 0) return false;
        if (spill_is_q2) {
            // Queue Q2 write-back directly to bmgq2 (preserves async off-critical-path semantics).
            const std::size_t idx = static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts) +
                                    static_cast<std::size_t>(ex);
            std::uint64_t reserved_off = 0;
            {
                std::lock_guard<std::mutex> lk(exp_q2_disk_mu);
                if (idx < exp_q2_disk_index.size() && exp_q2_disk_index[idx].file_offset != 0) return true;
                if (q2_write_pending.count(idx) != 0) return true;
                constexpr std::size_t MAX_DISK_WRITER_QUEUE = 48;
                if (q2_write_pending.size() >= MAX_DISK_WRITER_QUEUE) return false;
                reserved_off = exp_q2_disk_end;
                exp_q2_disk_end += size;
                q2_write_pending.insert(idx);
            }
            DiskWriteReq req;
            req.idx = idx;
            req.offset = reserved_off;
            req.data.assign(src, src + size);
            {
                std::lock_guard<std::mutex> lk(q2_writer_mu);
                q2_writer_queue.push_back(std::move(req));
            }
            q2_writer_cv.notify_one();
            start_q2_writer();
            return true;
        }
        const std::size_t idx = static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts) +
                                static_cast<std::size_t>(ex);
        std::uint64_t reserved_off = 0;
        {
            std::lock_guard<std::mutex> lk(exp_disk_mu);
            if (idx < exp_disk_index.size() && exp_disk_index[idx].file_offset != 0) return true;
            if (disk_write_pending.count(idx) != 0) return true;
            // Bound the background writer queue so a cold run cannot queue GiBs in host RAM.
            constexpr std::size_t MAX_DISK_WRITER_QUEUE = 48;
            if (disk_write_pending.size() >= MAX_DISK_WRITER_QUEUE) return false;
            reserved_off = exp_disk_end;
            exp_disk_end += size;
            disk_write_pending.insert(idx);
        }
        DiskWriteReq req;
        req.idx = idx;
        req.offset = reserved_off;
        req.data.assign(src, src + size);
        {
            std::lock_guard<std::mutex> lk(disk_writer_mu);
            disk_writer_queue.push_back(std::move(req));
        }
        disk_writer_cv.notify_one();
        return true;
    }

    void flush_q3_expert_disk_index() {
        std::lock_guard<std::mutex> lk(exp_q3_disk_mu);
        if (!exp_q3_disk_open || !exp_q3_disk_dirty || exp_q3_disk_index.empty()) return;
        ExpertCacheHeader hdr{};
        std::memcpy(hdr.magic, "BMG30001", 8);
        hdr.fingerprint = model_fingerprint;
        hdr.n_layers = static_cast<std::uint32_t>(n_layers);
        hdr.n_experts = static_cast<std::uint32_t>(n_experts);
        hdr.slot_size_0 = layer_slots.empty() ? 0 : layer_slots[0].q3_slot_size;
        if (exp_q3_disk_file.write_at(0, &hdr, sizeof(hdr)) &&
            exp_q3_disk_file.write_at(sizeof(hdr), exp_q3_disk_index.data(),
                                      exp_q3_disk_index.size() * sizeof(ExpertCacheIndexEntry))) {
            exp_q3_disk_file.flush();
            exp_q3_disk_dirty = false;
        }
    }

    void close_q3_expert_disk_cache() {
        flush_q3_expert_disk_index();
        std::lock_guard<std::mutex> lk(exp_q3_disk_mu);
        exp_q3_disk_file.close();
        exp_q3_disk_open = false;
        exp_q3_disk_dirty = false;
        exp_q3_disk_index.clear();
        exp_q3_disk_end = 0;
    }

    void open_q3_expert_disk_cache() {
        close_q3_expert_disk_cache();
        if (expert_q3_mode <= 0 || !bmg_cache_enabled || expert_q3_cache_path.empty() ||
            !raw_arena || layer_slots.empty() || n_layers <= 0 || n_experts <= 0) {
            return;
        }
        const std::size_t slot0 = layer_slots[0].q3_slot_size;
        if (slot0 == 0) return;
        const std::size_t total_entries = static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(n_experts);
        const std::uint64_t header_bytes = sizeof(ExpertCacheHeader) +
                                           static_cast<std::uint64_t>(total_entries) * sizeof(ExpertCacheIndexEntry);
        std::lock_guard<std::mutex> lk(exp_q3_disk_mu);
        bool valid = false;
        if (exp_q3_disk_file.open_readwrite_existing(expert_q3_cache_path)) {
            const std::uint64_t fsz = exp_q3_disk_file.size();
            ExpertCacheHeader hdr{};
            if (fsz >= header_bytes && exp_q3_disk_file.read_at(0, &hdr, sizeof(hdr)) &&
                std::memcmp(hdr.magic, "BMG30001", 8) == 0 &&
                hdr.fingerprint == model_fingerprint &&
                hdr.n_layers == static_cast<std::uint32_t>(n_layers) &&
                hdr.n_experts == static_cast<std::uint32_t>(n_experts) &&
                hdr.slot_size_0 == slot0) {
                exp_q3_disk_index.resize(total_entries);
                if (exp_q3_disk_file.read_at(sizeof(hdr), exp_q3_disk_index.data(),
                                             total_entries * sizeof(ExpertCacheIndexEntry))) {
                    std::size_t valid_count = 0;
                    for (int il = 0; il < n_layers; ++il) {
                        const std::size_t sz = layer_slots[static_cast<std::size_t>(il)].q3_slot_size;
                        for (int ex = 0; ex < n_experts; ++ex) {
                            auto& ent = exp_q3_disk_index[static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts) +
                                                          static_cast<std::size_t>(ex)];
                            if (ent.file_offset >= header_bytes && ent.byte_size == sz &&
                                ent.file_offset + ent.byte_size <= fsz) {
                                ++valid_count;
                            } else {
                                ent = ExpertCacheIndexEntry{};
                            }
                        }
                    }
                    exp_q3_disk_end = fsz;
                    exp_q3_disk_open = true;
                    valid = true;
                    if (verbose) {
                        std::cout << "Qwen4GpuBackend: opened Q3 expert disk cache " << expert_q3_cache_path
                                  << " (" << valid_count << "/" << total_entries << " cached experts, "
                                  << (fsz / (1024.0 * 1024.0)) << " MiB)\n";
                    }
                }
            }
            if (!valid) exp_q3_disk_file.close();
        }
        if (!valid) {
            if (!exp_q3_disk_file.create_readwrite(expert_q3_cache_path)) {
                if (verbose) std::cerr << "Qwen4GpuBackend: failed to create " << expert_q3_cache_path << "\n";
                return;
            }
            ExpertCacheHeader hdr{};
            std::memcpy(hdr.magic, "BMG30001", 8);
            hdr.fingerprint = model_fingerprint;
            hdr.n_layers = static_cast<std::uint32_t>(n_layers);
            hdr.n_experts = static_cast<std::uint32_t>(n_experts);
            hdr.slot_size_0 = slot0;
            exp_q3_disk_index.assign(total_entries, ExpertCacheIndexEntry{});
            if (!exp_q3_disk_file.write_at(0, &hdr, sizeof(hdr)) ||
                !exp_q3_disk_file.write_at(sizeof(hdr), exp_q3_disk_index.data(),
                                           total_entries * sizeof(ExpertCacheIndexEntry))) {
                exp_q3_disk_file.close();
                exp_q3_disk_index.clear();
                return;
            }
            exp_q3_disk_file.flush();
            exp_q3_disk_end = header_bytes;
            exp_q3_disk_open = true;
            exp_q3_disk_dirty = false;
        }
    }

    bool has_q3_expert_on_disk(int il, int ex) const {
        std::lock_guard<std::mutex> lk(exp_q3_disk_mu);
        if (!exp_q3_disk_open || il < 0 || il >= n_layers || ex < 0 || ex >= n_experts) return false;
        const auto& ent = exp_q3_disk_index[static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts) +
                                            static_cast<std::size_t>(ex)];
        return ent.file_offset != 0 && ent.byte_size > 0;
    }

    std::uint64_t q3_expert_disk_offset(int il, int ex) const {
        std::lock_guard<std::mutex> lk(exp_q3_disk_mu);
        if (!exp_q3_disk_open || il < 0 || il >= n_layers || ex < 0 || ex >= n_experts) return 0;
        return exp_q3_disk_index[static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts) +
                                 static_cast<std::size_t>(ex)].file_offset;
    }

    bool read_q3_expert_from_disk(int il, int ex, std::uint8_t* dst, std::size_t expected_size) {
        std::lock_guard<std::mutex> lk(exp_q3_disk_mu);
        if (!exp_q3_disk_open || il < 0 || il >= n_layers || ex < 0 || ex >= n_experts) return false;
        const auto& ent = exp_q3_disk_index[static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts) +
                                            static_cast<std::size_t>(ex)];
        if (ent.file_offset == 0 || ent.byte_size != expected_size) return false;
        return exp_q3_disk_file.read_at(ent.file_offset, dst, expected_size);
    }

    bool append_q3_expert_to_disk(int il, int ex, const std::uint8_t* src, std::size_t size) {
        std::lock_guard<std::mutex> lk(exp_q3_disk_mu);
        if (!exp_q3_disk_open || il < 0 || il >= n_layers || ex < 0 || ex >= n_experts || size == 0) return false;
        const std::size_t idx = static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts) +
                                static_cast<std::size_t>(ex);
        if (exp_q3_disk_index[idx].file_offset != 0) return true;
        if (!exp_q3_disk_file.write_at(exp_q3_disk_end, src, size)) return false;
        exp_q3_disk_index[idx].file_offset = exp_q3_disk_end;
        exp_q3_disk_index[idx].byte_size = static_cast<std::uint32_t>(size);
        exp_q3_disk_index[idx].flags = 0;
        exp_q3_disk_end += size;
        exp_q3_disk_dirty = true;
        return true;
    }

    bool append_q2_expert_to_disk(int il, int ex, const std::uint8_t* src, std::size_t size) {
        std::lock_guard<std::mutex> lk(exp_q2_disk_mu);
        if (!exp_q2_disk_open || il < 0 || il >= n_layers || ex < 0 || ex >= n_experts || size == 0) return false;
        const std::size_t idx = static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts) +
                                static_cast<std::size_t>(ex);
        if (exp_q2_disk_index[idx].file_offset != 0) return true;
        if (!exp_q2_disk_file.write_at(exp_q2_disk_end, src, size)) return false;
        exp_q2_disk_index[idx].file_offset = exp_q2_disk_end;
        exp_q2_disk_index[idx].byte_size = static_cast<std::uint32_t>(size);
        exp_q2_disk_index[idx].flags = 0;
        exp_q2_disk_end += size;
        exp_q2_disk_dirty = true;
        return true;
    }

    void flush_q2_expert_disk_index() {
        std::lock_guard<std::mutex> lk(exp_q2_disk_mu);
        if (!exp_q2_disk_open || !exp_q2_disk_dirty || exp_q2_disk_index.empty()) return;
        ExpertCacheHeader hdr{};
        std::memcpy(hdr.magic, "BMG20001", 8);
        hdr.fingerprint = model_fingerprint;
        hdr.n_layers = static_cast<std::uint32_t>(n_layers);
        hdr.n_experts = static_cast<std::uint32_t>(n_experts);
        hdr.slot_size_0 = layer_slots.empty() ? 0 : layer_slots[0].q2_slot_size;
        if (exp_q2_disk_file.write_at(0, &hdr, sizeof(hdr)) &&
            exp_q2_disk_file.write_at(sizeof(hdr), exp_q2_disk_index.data(),
                                      exp_q2_disk_index.size() * sizeof(ExpertCacheIndexEntry))) {
            exp_q2_disk_file.flush();
            exp_q2_disk_dirty = false;
        }
    }

    void close_q2_expert_disk_cache() {
        stop_q2_writer();
        flush_q2_expert_disk_index();
        std::lock_guard<std::mutex> lk(exp_q2_disk_mu);
        exp_q2_disk_file.close();
        exp_q2_disk_open = false;
        exp_q2_disk_dirty = false;
        exp_q2_disk_index.clear();
        exp_q2_disk_end = 0;
    }

    void open_q2_expert_disk_cache() {
        close_q2_expert_disk_cache();
        if (expert_q2_mode <= 0 || !bmg_cache_enabled || expert_q2_cache_path.empty() ||
            !raw_arena || layer_slots.empty() || n_layers <= 0 || n_experts <= 0) {
            return;
        }
        const std::size_t slot0 = layer_slots[0].q2_slot_size;
        if (slot0 == 0) return;
        const std::size_t total_entries = static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(n_experts);
        const std::uint64_t header_bytes = sizeof(ExpertCacheHeader) +
                                           static_cast<std::uint64_t>(total_entries) * sizeof(ExpertCacheIndexEntry);
        std::lock_guard<std::mutex> lk(exp_q2_disk_mu);
        bool valid = false;
        if (exp_q2_disk_file.open_readwrite_existing(expert_q2_cache_path)) {
            const std::uint64_t fsz = exp_q2_disk_file.size();
            ExpertCacheHeader hdr{};
            if (fsz >= header_bytes && exp_q2_disk_file.read_at(0, &hdr, sizeof(hdr)) &&
                std::memcmp(hdr.magic, "BMG20001", 8) == 0 &&
                hdr.fingerprint == model_fingerprint &&
                hdr.n_layers == static_cast<std::uint32_t>(n_layers) &&
                hdr.n_experts == static_cast<std::uint32_t>(n_experts) &&
                hdr.slot_size_0 == slot0) {
                exp_q2_disk_index.resize(total_entries);
                if (exp_q2_disk_file.read_at(sizeof(hdr), exp_q2_disk_index.data(),
                                             total_entries * sizeof(ExpertCacheIndexEntry))) {
                    std::size_t valid_count = 0;
                    for (int il = 0; il < n_layers; ++il) {
                        const std::size_t sz = layer_slots[static_cast<std::size_t>(il)].q2_slot_size;
                        for (int ex = 0; ex < n_experts; ++ex) {
                            auto& ent = exp_q2_disk_index[static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts) +
                                                          static_cast<std::size_t>(ex)];
                            if (ent.file_offset >= header_bytes && ent.byte_size == sz &&
                                ent.file_offset + ent.byte_size <= fsz) {
                                ++valid_count;
                            } else {
                                ent = ExpertCacheIndexEntry{};
                            }
                        }
                    }
                    exp_q2_disk_end = fsz;
                    exp_q2_disk_open = true;
                    valid = true;
                    if (verbose) {
                        std::cout << "Qwen4GpuBackend: opened Q2 expert disk cache " << expert_q2_cache_path
                                  << " (" << valid_count << "/" << total_entries << " cached experts, "
                                  << (fsz / (1024.0 * 1024.0)) << " MiB)\n";
                    }
                }
            }
            if (!valid) exp_q2_disk_file.close();
        }
        if (!valid) {
            if (!exp_q2_disk_file.create_readwrite(expert_q2_cache_path)) {
                if (verbose) std::cerr << "Qwen4GpuBackend: failed to create " << expert_q2_cache_path << "\n";
                return;
            }
            ExpertCacheHeader hdr{};
            std::memcpy(hdr.magic, "BMG20001", 8);
            hdr.fingerprint = model_fingerprint;
            hdr.n_layers = static_cast<std::uint32_t>(n_layers);
            hdr.n_experts = static_cast<std::uint32_t>(n_experts);
            hdr.slot_size_0 = slot0;
            exp_q2_disk_index.assign(total_entries, ExpertCacheIndexEntry{});
            if (!exp_q2_disk_file.write_at(0, &hdr, sizeof(hdr)) ||
                !exp_q2_disk_file.write_at(sizeof(hdr), exp_q2_disk_index.data(),
                                           total_entries * sizeof(ExpertCacheIndexEntry))) {
                exp_q2_disk_file.close();
                exp_q2_disk_index.clear();
                return;
            }
            exp_q2_disk_file.flush();
            exp_q2_disk_end = header_bytes;
            exp_q2_disk_open = true;
            exp_q2_disk_dirty = false;
        }
        if (exp_q2_disk_open) start_q2_writer();
    }

    bool has_q2_expert_on_disk(int il, int ex) const {
        std::lock_guard<std::mutex> lk(exp_q2_disk_mu);
        if (!exp_q2_disk_open || il < 0 || il >= n_layers || ex < 0 || ex >= n_experts) return false;
        const auto& ent = exp_q2_disk_index[static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts) +
                                            static_cast<std::size_t>(ex)];
        return ent.file_offset != 0 && ent.byte_size > 0;
    }

    std::uint64_t q2_expert_disk_offset(int il, int ex) const {
        std::lock_guard<std::mutex> lk(exp_q2_disk_mu);
        if (!exp_q2_disk_open || il < 0 || il >= n_layers || ex < 0 || ex >= n_experts) return 0;
        return exp_q2_disk_index[static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts) +
                                 static_cast<std::size_t>(ex)].file_offset;
    }

    bool read_q2_expert_from_disk(int il, int ex, std::uint8_t* dst, std::size_t expected_size) {
        std::lock_guard<std::mutex> lk(exp_q2_disk_mu);
        if (!exp_q2_disk_open || il < 0 || il >= n_layers || ex < 0 || ex >= n_experts) return false;
        const auto& ent = exp_q2_disk_index[static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts) +
                                            static_cast<std::size_t>(ex)];
        if (ent.file_offset == 0 || ent.byte_size != expected_size) return false;
        return exp_q2_disk_file.read_at(ent.file_offset, dst, expected_size);
    }

    void close_expert_disk_cache() {
        stop_disk_writer();
        flush_expert_disk_index();
        close_q3_expert_disk_cache();
        close_q2_expert_disk_cache();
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
        {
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
        if (exp_disk_open) start_disk_writer();
        exp_disk_file.open_overlapped_read_path(expert_cache_path);
    }

    bool has_expert_on_disk(int il, int ex) const {
        std::lock_guard<std::mutex> lk(exp_disk_mu);
        if (!exp_disk_open || il < 0 || il >= n_layers || ex < 0 || ex >= n_experts) return false;
        const auto& ent = exp_disk_index[static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts) +
                                         static_cast<std::size_t>(ex)];
        return ent.file_offset != 0 && ent.byte_size > 0;
    }

    std::uint64_t expert_disk_offset(int il, int ex) const {
        std::lock_guard<std::mutex> lk(exp_disk_mu);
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

    // Thread-safe positional read via the dedicated overlapped handle (allows parallel disks I/O).
    // Must be called after open_expert_disk_cache (which opens ov_h_ with FILE_FLAG_OVERLAPPED).
    bool read_expert_from_disk_parallel(int il, int ex, std::uint8_t* dst, std::size_t expected_size) const {
        if (!exp_disk_open || il < 0 || il >= n_layers || ex < 0 || ex >= n_experts) return false;
        const auto& ent = exp_disk_index[static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts) +
                                         static_cast<std::size_t>(ex)];
        if (ent.file_offset == 0 || ent.byte_size != expected_size) return false;
        return exp_disk_file.read_at_overlapped(ent.file_offset, dst, expected_size);
    }

    // Synchronous append to the active disk cache (.bmgq2 in all-Q2 mode, else .bmgq4).
    bool append_expert_to_disk(int il, int ex, const std::uint8_t* src, std::size_t size) {
        if (spill_is_q2) return append_q2_expert_to_disk(il, ex, src, size);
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
        spill_fmt.clear();
        spill_map.clear();
        spill_lru.clear();
        spill_lru_it.clear();
        spill_touch_seq.clear();
        spill_seq_counter = 0;
    }

    // Per-slot spillover format tag: 0 = BMG-Q4, 2 = BMG-Q2 (when spill_is_q2).
    std::vector<std::uint8_t> spill_fmt;
    void init_spill_pool(std::size_t budget_bytes, std::size_t slot_size) {
        release_spill_pool();
        spill_fmt.clear();
        if (budget_bytes == 0 || slot_size == 0) return;
        int slots = static_cast<int>(budget_bytes / slot_size);
        while (slots >= 8) {
            try {
                spill_pool.ensure(static_cast<std::size_t>(slots) * slot_size);
                spill_slot_size = slot_size;
                spill_n_slots = slots;
                spill_owner.assign(static_cast<std::size_t>(slots), UINT64_MAX);
                spill_fmt.assign(static_cast<std::size_t>(slots), spill_is_q2 ? 2u : 0u);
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

    // Return format tag (0=Q4, 2=Q2) for a pinned spillover slot, or 255 if out of range.
    std::uint8_t spill_slot_format(int s) const {
        return (s >= 0 && static_cast<std::size_t>(s) < spill_fmt.size())
            ? spill_fmt[static_cast<std::size_t>(s)] : 0u;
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
        if (chosen < 0 && spill_evict_before_layer > 0) {
            for (int s : spill_lru) {
                const std::uint64_t ok = spill_owner[static_cast<std::size_t>(s)];
                const int owner_layer = (ok == UINT64_MAX) ? -1 : static_cast<int>(ok >> 24);
                if (owner_layer >= 0 && owner_layer < spill_evict_before_layer &&
                    spill_touch_seq[static_cast<std::size_t>(s)] != spill_seq_counter) {
                    chosen = s;
                    break;
                }
            }
            // Allow evicting already-completed non-VRAM layer slots during Layer-Major only
            // (layers are never revisited within a prompt).
            if (chosen < 0 && spill_layer_major) {
                for (int s : spill_lru) {
                    const std::uint64_t ok = spill_owner[static_cast<std::size_t>(s)];
                    const int owner_layer = (ok == UINT64_MAX) ? -1 : static_cast<int>(ok >> 24);
                    if (owner_layer >= 0 && owner_layer < spill_evict_before_layer) {
                        chosen = s;
                        break;
                    }
                }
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
        if (old_k != UINT64_MAX) {
            spill_map.erase(old_k);
            slot_table_dirty = true;
        }
        spill_owner[static_cast<std::size_t>(chosen)] = k;
        if (static_cast<std::size_t>(chosen) < spill_fmt.size()) {
            spill_fmt[static_cast<std::size_t>(chosen)] = spill_is_q2 ? 2u : 0u;
        }
        spill_map[k] = chosen;
        spill_lru.splice(spill_lru.end(), spill_lru, spill_lru_it[static_cast<std::size_t>(chosen)]);
        spill_touch_seq[static_cast<std::size_t>(chosen)] = spill_seq_counter;
        slot_table_dirty = true;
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
        const bool verbose_tensors = (bm_getenv_cstr("BATTLEMAGE_VERBOSE_LOAD") &&
                                      bm_getenv_cstr("BATTLEMAGE_VERBOSE_LOAD")[0] == '1');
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

    // ---- Phase D (v1.0.5): Native blk.40 MTP & multi-snapshot speculative verify state ----
    int spec_mode_ = 0;         // 0=off, 1=MTP, 2=suffix n-gram, 3=hybrid
    int spec_draft_k_ = 2;      // 1..4
    int mtp_req_slots_ = 256;   // BMG-Q4 expert slots reserved in mtp_arena (256 = 100% resident)
    bool mtp_perturb_test_ = false;
    bool verify_w4a8_ = false;  // 0=bit-exact W4A16 low-M; 1=W4A8 XMX low-M
    bool use_verify_graph_ = true;
    int verify_safe_cooldown_ = 0;
    float moe_lam_ = 0.0f;
    int moe_prot_ = 5;
    bool mtp_ready_ = false;
    int mtp_layer_idx_ = -1;    // cfg.n_layers (40 for Qwen4-35B-A3B)
    std::string mtp_res_cache_path_;
    std::string mtp_exp_cache_path_;
    std::unordered_map<std::string, ResidentW> mtp_resident_;
    std::unordered_map<std::string, std::unique_ptr<Buffer>> mtp_norms_dev_;
    std::unique_ptr<Buffer> mtp_gate_inp_shexp_dev_;
    std::vector<float> mtp_gate_inp_shexp_h_;
    std::unique_ptr<Buffer> mtp_arena_;
    LayerSlots mtp_slots_;
    LayerSrcTypes mtp_src_types_;
    Buffer mtp_slot_table_dev_;
    bool mtp_slot_table_dirty_ = true;
    std::uint64_t mtp_lru_tick_ = 0;
    std::vector<std::uint64_t> mtp_slot_tick_;

    Buffer mtp_pending_h_dev_;      // [hc * embd] fp32 latest trunk h_prev
    Buffer mtp_last_h_dev_;         // [hc * embd] fp32 latest blk.40 output h (for chained drafts)
    Buffer mtp_h_ring_dev_;         // [64 * hc * embd] fp32 ring of trunk h by (pos & 63)
    Buffer mtp_eh_in_f16_;          // [M * hc * 2 * embd] fp16
    Buffer mtp_emb_f32_;            // [M * embd] fp32
    Buffer mtp_h_in_f32_;           // [M * hc * embd] fp32
    Buffer mtp_res_dev_;            // [M * hc * embd] fp32
    std::int64_t mtp_kv_len_ = 0;   // valid tokens written in mtp_qsa KV [0..mtp_kv_len_-1]

    // Verify multi-snapshot state & workspace (GDN strictly capped at 8 slots 0..7; PLE & wide copy-verify up to M=32)
    int verify_snap_cap_ = 0; // strictly capped at 8 (slots 0..7)
    int verify_ple_cap_ = 0;  // up to 32 for wide copy-verify
    std::vector<std::unique_ptr<Buffer>> verify_gdn_state_; // [<=8] full pool copy
    std::vector<std::unique_ptr<Buffer>> verify_gdn_hist_;  // [<=8] full pool copy
    std::vector<std::vector<std::unique_ptr<Buffer>>> verify_ple_hist_; // [n_layers][verify_ple_cap_]
    std::vector<std::unique_ptr<Buffer>> verify_ple_pre_hist_; // [n_layers] pre-verify PLE hist (wide mode)
    bool wide_verify_active_ = false;
    int wide_verify_M_ = 0;
    std::int64_t wide_verify_pos0_ = 0;
    int wide_verify_cp_m_[6] = {-1, -1, -1, -1, -1, -1};
    std::vector<std::int32_t> wide_verify_tokens_;
    std::vector<std::int64_t> wide_verify_ple_rows_;
    Buffer verify_trunk_h_dev_;     // [8 * hc * embd] fp32 post-layer-39 res_hc for tokens 0..M-1
    Buffer verify_emb_f32_;         // [8 * embd] fp32
    PinnedBuf<float> verify_emb_host_;
    PinnedBuf<float> verify_logits_host_;
    Buffer verify_res_dev_;         // [8 * hc * embd] fp32
    Buffer verify_logits_dev_;      // [8 * vocab] fp32
    Buffer verify_argmax_dev_;      // [8] i32
    PinnedBuf<std::int32_t> verify_argmax_h_;
    Buffer verify_desc_dev_;        // [max_unique * 16] u32
    Buffer verify_tok_mask_dev_;    // [max_unique] u32
    Buffer verify_tok_w_dev_;       // [max_unique * 8] f32
    Buffer verify_meta_dev_;        // [4] u32
    PinnedBuf<std::uint32_t> verify_meta_h_;
    PinnedBuf<std::uint32_t> verify_sel_h_;
    PinnedBuf<std::uint32_t> verify_miss_tok_h_;
    PinnedBuf<std::uint32_t> verify_miss_ids_h_;
    PinnedBuf<float> verify_miss_w_h_;
    Buffer verify_ple_key_dev_;     // [8 * hc * embd] fp32
    Buffer verify_ple_val_dev_;     // [8 * embd] fp32
    Buffer verify_ple_emb_dev_;     // [8 * ple_in] fp32
    PinnedBuf<float> verify_ple_emb_h_;
    Buffer verify_gdn_qkvz_;        // [8 * qkvz_rows] fp32
    Buffer verify_gdn_ba_;          // [8 * 2*n_v] fp32
    Buffer verify_gdn_qn_;          // [key_dim] fp32
    Buffer verify_gdn_kn_;          // [key_dim] fp32
    Buffer verify_gdn_vc_;          // [val_dim] fp32
    Buffer verify_gdn_beta_;        // [n_v] fp32
    Buffer verify_gdn_gate_;        // [n_v] fp32
    Buffer verify_gdn_oh_;          // [8 * val_dim] fp32
    Buffer verify_gdn_out_f16_;     // [8 * val_dim] fp16
    Buffer verify_moe_corr_dev_;    // [8 * embd] fp32
    Buffer verify_router_dev_;      // [8 * n_experts] fp32
    PinnedBuf<float> verify_moe_corr_h_;
    PinnedBuf<float> verify_hc_mixed_h_;

    bool load_model_f32_vec(const std::string& full_name, std::vector<float>& out) const {
        if (!model || !model->has_tensor(full_name)) return false;
        Tensor t;
        if (!model->load_tensor_f32(full_name, t) || t.dtype() != Tensor::DType::F32) return false;
        const std::size_t n = static_cast<std::size_t>(t.numel());
        out.resize(n);
        std::memcpy(out.data(), t.data(), n * sizeof(float));
        return true;
    }

    void linear_low_m(const std::uint16_t* x_f16, const ResidentW* w,
                      float* y_f32, std::size_t M, bool allow_w4a8) {
        if (!w || M == 0) return;
        if (M > 8 || (allow_w4a8 && verify_w4a8_)) {
            kernel_linear_q4_w4a8_f16_f32(x_f16,
                                          static_cast<const std::uint32_t*>(w->packed.data()),
                                          static_cast<const std::uint16_t*>(w->scales.data()),
                                          y_f32, M, w->cols, w->rows);
        } else {
            kernel_linear_q4_f16_f32(x_f16,
                                     static_cast<const std::uint32_t*>(w->packed.data()),
                                     static_cast<const std::uint16_t*>(w->scales.data()),
                                     nullptr, y_f32, M, w->cols, w->rows);
        }
    }

    // ---- Track C: DFlash-2 (Sagittarius-A) GPU drafter state ----
    // Loaded when BATTLEMAGE_SPEC_MODE=4 and BATTLEMAGE_DFLASH_PATH (or sagittarius-a.gguf next to model) exists.
    struct DFlashLayerGpu {
        ResidentW w_q, w_k, w_v, w_o;
        ResidentW w_gate, w_up, w_down;
        ResidentW w_aconv, w_fconv;
        std::unique_ptr<Buffer> w_aconv_f16, w_fconv_f16; // Glimpse v1 FP16 sensitive conv projs
        std::unique_ptr<Buffer> attn_norm_dev, ffn_norm_dev;
        std::unique_ptr<Buffer> q_norm_dev, k_norm_dev;
        std::unique_ptr<Buffer> a_conv_base_dev, f_conv_base_dev;
        std::unique_ptr<Buffer> inj_gate_dev; // [H] fp32 (Glimpse v1 elementwise gate)
        std::unique_ptr<Buffer> k_ring_dev, v_ring_dev; // [ring_cap, n_kv, 128] fp32
    };
    struct DFlashGpuState {
        bool ready = false;
        bool enabled = false;
        bool is_glimpse = false;
        float proposal_top_p = 0.95f;
        int min_hint_match = 3;
        int copy_inject_min_len = 3;
        int n_layers = 5;
        int hidden = 2048;
        int ffn = 6144;
        int n_heads = 16;
        int n_kv = 2;
        int head_dim = 128;
        int block_size = 8;
        int conv_kernel = 2;
        int conv_group = 16;
        int selector_rank = 256;
        int selector_top_k = 16;
        int sliding_window = 2048;
        int ring_cap = 2048;
        int mask_token_id = 248077;
        float rope_theta = 10000000.0f;
        float rms_eps = 1e-6f;
        float logit_scale = 1.0f;
        std::vector<int> target_layers; // [20, 24, 28, 32, 36]
        std::vector<int> target_slot_of_layer; // n_layers x target index or -1

        std::vector<ResidentW> w_fc_taps; // [n_taps] each [hidden, hidden]
        ResidentW w_sel_h;   // 256 x 2048 (or 768 x 2048 Glimpse)
        std::unique_ptr<Buffer> w_sel_h_f16; // Glimpse v1 FP16 ar_decoder.hidden_proj
        std::unique_ptr<Buffer> enc_norm_dev;   // [hidden] fp32
        std::unique_ptr<Buffer> out_norm_dev;   // [hidden] fp32
        std::unique_ptr<Buffer> inv_freq_dev;   // [64] fp32
        std::vector<DFlashLayerGpu> layers;
        std::vector<int> tap_row_pos = {-1, -1, -1, -1, -1};
        std::vector<std::vector<float>> tap_row_val = std::vector<std::vector<float>>(5);

        // Selector codebooks (mmap-backed MXFP4, decoded on demand)
        const std::uint8_t* pred_raw = nullptr;
        const std::uint8_t* succ_raw = nullptr;
        std::size_t pred_row_bytes = 0;
        std::size_t succ_row_bytes = 0;
        std::unique_ptr<GGUFReader> reader;
        std::unique_ptr<GGUFReader> codebook_reader;
        int pred_tid = -1;
        int succ_tid = -1;

        // Scratch buffers for draft block B<=8
        Buffer h_dev;        // [8, hidden] fp32
        Buffer h_alt_dev;    // [8, hidden] fp32 (Glimpse v1 ping-pong residual)
        Buffer hh_dev;       // [8, hidden] fp32
        Buffer norm_dev;     // [8, hidden] fp32
        Buffer norm2_dev;    // [8, hidden] fp32
        Buffer d_dev;        // [8, hidden] fp32
        Buffer kap_dev;      // [8, 4*128] fp32
        Buffer conv_out_dev; // [8, hidden] fp32
        Buffer d_o_dev;      // [8, hidden] fp32
        Buffer q_dev;        // [8, 16*128] fp32
        Buffer q_out_dev;    // [8, 16*128] fp32
        Buffer kb_dev;       // [8, 2*128] fp32
        Buffer vb_dev;       // [8, 2*128] fp32
        Buffer kb_out_dev;    // [8, 2*128] fp32
        Buffer vb_out_dev;    // [8, 2*128] fp32
        Buffer norm_f16_dev;  // [512, hidden] fp16
        Buffer mlp_act16_dev; // [8, 6144] fp16
        Buffer attn_out_dev; // [8, 16*128] fp32
        Buffer mlp_gate_dev; // [8, 6144] fp32
        Buffer mlp_up_dev;   // [8, 6144] fp32
        Buffer mlp_act_dev;  // [8, 6144] fp32
        // Context ingest / prefill tap accumulation scratch
        Buffer ctx_taps_dev;     // [256, 5*hidden] fp32
        Buffer ctx_taps_f16_dev; // [256, 5*hidden] fp16
        Buffer ctx_fc_dev;   // [256, hidden] fp32
        Buffer ctx_norm_dev; // [256, hidden] fp32
        Buffer ctx_k_dev;    // [256, 2*128] fp32
        Buffer ctx_v_dev;    // [256, 2*128] fp32
        Buffer df_tap_work_dev;  // [512, hidden] fp32 prefill slice mean4
        Buffer df_tap_out_dev;   // [512, hidden] fp32 partial fc
        Buffer df_fc_acc_dev;    // [N_window, hidden] fp32 prefill tap sum
        Buffer verify_acc_dev;   // [8, hidden] fp32 verify tap sum
        Buffer verify_k_dev;     // [8, 2*128] fp32 verify k/v buffer
        Buffer verify_v_dev;     // [8, 2*128] fp32 verify v buffer
        Buffer decode_fc_acc_dev;  // [hidden] fp32 decode tap sum
        Buffer decode_fc_norm_dev; // [hidden] fp32 decode enc norm
        Buffer decode_k_dev;     // [2*128] fp32
        Buffer decode_v_dev;     // [2*128] fp32
        bool df_window_active = false;
        bool df_prefill_full = false;
        int df_window_pos0 = 0;
        int df_window_N = 0;
        // Draft head / selector scratch
        Buffer h_fin_dev;      // [8, hidden] fp32
        Buffer h_norm16_dev;   // [8, hidden] fp16 (for LM head linear)
        Buffer sel_hproj_dev;  // [8, 256] fp32
        Buffer logits_dev;     // [(B-1), vocab] fp32
        Buffer top16_val_dev;  // [8, 16] fp32
        Buffer top16_idx_dev;  // [8, 16] i32
        Buffer top16_val_h;
        Buffer top16_idx_h;
        Buffer sel_hproj_h;
        // Glimpse v1 compact LM head + top-64 + host-RAM AR32 + 16K suffix ring
        ResidentW compact_lm_w;
        std::vector<std::int32_t> compact_vocab_map;
        int compact_vocab_size = 0;
        Buffer top64_val_dev;
        Buffer top64_idx_dev;
        PinnedBuf<float> p_top64_val;
        PinnedBuf<std::int32_t> p_top64_idx;
        std::vector<std::uint16_t> tmp_hproj_bf16;
        XeDraftAR32Weights ar32_w;
        XeDraftAR32Workspace ar32_ws;
        XeDraftHashSuffixRing xe_hash_hist;
        PinnedBuf<float> p_top16_val;
        PinnedBuf<std::int32_t> p_top16_idx;
        PinnedBuf<float> p_sel_hproj;
        PinnedBuf<float> p_emb_host;
        PinnedBuf<std::int64_t> p_anchor_pos;
        std::vector<float> mask_emb_cache;
        std::vector<float> tmp_row_f;
        std::vector<float> tmp_pred_row;
        std::vector<float> tmp_succ_row;
        std::vector<float> tmp_cond;
        bool tap_use_mean = false;
        int layer_shift = 0;
        bool use_w4a8 = false;
        bool tap_capture_decode = false;
        int pending_prefill_pos = -1;
        int pending_prefill_N = 0;
    };
    DFlashGpuState df_gpu;

    void df_linear(const std::uint16_t* x16, const ResidentW& w, float* y, std::size_t m) const {
        if (df_gpu.use_w4a8 && m >= 2) {
            kernel_linear_q4_w4a8_f16_f32(x16,
                                          static_cast<const std::uint32_t*>(w.packed.data()),
                                          static_cast<const std::uint16_t*>(w.scales.data()),
                                          y, m, w.cols, w.rows);
        } else {
            kernel_linear_q4_f16_f32(x16,
                                     static_cast<const std::uint32_t*>(w.packed.data()),
                                     static_cast<const std::uint16_t*>(w.scales.data()),
                                     nullptr, y, m, w.cols, w.rows);
        }
    }

    // Helper to decode one MXFP4 row [selector_rank] from raw pointer into f32 vector.
    static void decode_mxfp4_row_f32(const std::uint8_t* row_raw, int dim, std::vector<float>& out) {
        out.resize(static_cast<std::size_t>(dim));
        const std::size_t nb = static_cast<std::size_t>(dim) / 32u;
        for (std::size_t b = 0; b < nb; ++b) {
            dequantize_gguf_mxfp4(row_raw + b * 17u, out.data() + b * 32u);
        }
    }

    bool load_dflash_gpu(const Model* target_model, const std::string& path) {
        df_gpu = DFlashGpuState{};
        if (path.empty() || !target_model) return false;
        auto rd = std::make_unique<GGUFReader>();
        if (!rd->load(path)) return false;
        auto rdcb = std::make_unique<GGUFReader>();
        if (!rdcb->load(path)) return false;
        const auto& meta = rd->meta();
        auto findkv = [&](const std::string& k) -> const GGUFMetaKV* {
            for (const auto& kv : meta.kv) if (kv.key == k) return &kv;
            return nullptr;
        };
        auto get_i = [&](const std::string& k, int def) -> int {
            const auto* kv = findkv(k);
            return kv ? static_cast<int>(kv->int_value) : def;
        };
        auto get_f = [&](const std::string& k, float def) -> float {
            const auto* kv = findkv(k);
            return kv ? static_cast<float>(kv->float_value) : def;
        };
        df_gpu.n_layers = get_i("dflash.block_count", 5);
        df_gpu.hidden = get_i("dflash.embedding_length", 2048);
        df_gpu.ffn = get_i("dflash.feed_forward_length", 6144);
        df_gpu.n_heads = get_i("dflash.attention.head_count", 16);
        df_gpu.n_kv = get_i("dflash.attention.head_count_kv", 2);
        df_gpu.head_dim = get_i("dflash.attention.key_length", 128);
        df_gpu.block_size = get_i("dflash.block_size", 8);
        df_gpu.conv_kernel = get_i("dflash.conv_kernel_size", 2);
        df_gpu.conv_group = get_i("dflash.conv_group_size", 16);
        df_gpu.selector_rank = get_i("dflash.selector_rank", 256);
        df_gpu.selector_top_k = get_i("dflash.selector_top_k", 16);
        df_gpu.sliding_window = get_i("dflash.attention.sliding_window", 2048);
        df_gpu.rope_theta = get_f("dflash.rope.freq_base", 10000000.0f);
        df_gpu.rms_eps = get_f("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
        df_gpu.logit_scale = get_f("dflash.logit_scale", 1.0f);
        df_gpu.mask_token_id = get_i("tokenizer.ggml.mask_token_id", 248077);
        df_gpu.ring_cap = std::max(2048, df_gpu.sliding_window);
        df_gpu.target_layers.clear();
        if (const auto* kv = findkv("dflash.target_layers")) {
            df_gpu.target_layers.reserve(kv->int_array_values.size());
            for (std::int64_t v : kv->int_array_values) df_gpu.target_layers.push_back(static_cast<int>(v));
        }
        if (df_gpu.target_layers.empty() || df_gpu.n_layers <= 0 || df_gpu.hidden <= 0) return false;
        df_gpu.layer_shift = 0;
        if (const char* es = bm_getenv_cstr("BATTLEMAGE_DFLASH_LAYER_SHIFT")) {
            const int sh = std::atoi(es);
            if (sh == 0 || sh == 1) df_gpu.layer_shift = sh;
        }
        df_gpu.tap_use_mean = false;
        if (const char* et = bm_getenv_cstr("BATTLEMAGE_DFLASH_TAP")) {
            if (std::strcmp(et, "mean") == 0) df_gpu.tap_use_mean = true;
            else if (std::strcmp(et, "mixed") == 0) df_gpu.tap_use_mean = false;
        }
        df_gpu.use_w4a8 = true;
        if (const char* ew = bm_getenv_cstr("BATTLEMAGE_DFLASH_W4A8")) {
            df_gpu.use_w4a8 = (ew[0] != '0');
        }
        int n_qsa_or_gdn_layers = static_cast<int>(target_model->qwen4_config().n_layers);
        df_gpu.target_slot_of_layer.assign(static_cast<std::size_t>(n_qsa_or_gdn_layers), -1);
        for (std::size_t i = 0; i < df_gpu.target_layers.size(); ++i) {
            const int il = df_gpu.target_layers[i] + df_gpu.layer_shift;
            if (il >= 0 && il < n_qsa_or_gdn_layers) df_gpu.target_slot_of_layer[static_cast<std::size_t>(il)] = static_cast<int>(i);
        }

        auto load_res = [&](GGUFReader& r, const std::string& name, ResidentW& dst) -> bool {
            const int idx = r.find_tensor(name);
            if (idx < 0) return false;
            const auto& ti = r.meta().tensors[static_cast<std::size_t>(idx)];
            if (ti.dims.size() < 2) return false;
            const std::size_t rows = static_cast<std::size_t>(ti.dims[ti.dims.size() - 2]);
            const std::size_t cols = static_cast<std::size_t>(ti.dims[ti.dims.size() - 1]);
            if (rows == 0 || cols == 0 || (cols % BMG_QUANT_GROUP) != 0) return false;
            const std::size_t bs = GGUFReader::ggml_type_block_size(ti.type);
            const std::size_t bb = GGUFReader::ggml_type_block_bytes(ti.type);
            if (bs == 0 || (cols % bs) != 0) return false;
            const std::size_t row_bytes = (cols / bs) * bb;
            const std::size_t raw_bytes = rows * row_bytes;
            std::vector<std::uint8_t> raw;
            if (!r.load_tensor_raw(static_cast<std::size_t>(idx), raw) || raw.size() < raw_bytes) return false;
            const std::size_t gpr = cols / BMG_QUANT_GROUP;
            std::vector<std::uint32_t> packed(rows * gpr * 4);
            std::vector<std::uint16_t> scales(rows * gpr);
            if (ti.type == GGMLType::F32 || ti.type == GGMLType::F16 || ti.type == GGMLType::BF16 ||
                ti.type == GGMLType::MXFP4) {
                transcode_gguf_to_bmg_q4(ti.type, raw.data(), rows, cols, packed.data(), scales.data());
            } else {
                Tensor f32t;
                if (!dequantize_tensor(ti, raw.data(), f32t)) return false;
                std::vector<float> f32v(static_cast<std::size_t>(f32t.numel()));
                std::memcpy(f32v.data(), f32t.data(), f32v.size() * sizeof(float));
                transcode_gguf_to_bmg_q4(GGMLType::F32, reinterpret_cast<const std::uint8_t*>(f32v.data()),
                                         rows, cols, packed.data(), scales.data());
            }
            dst.rows = rows;
            dst.cols = cols;
            dst.packed = Buffer(packed.size() * sizeof(std::uint32_t));
            dst.scales = Buffer(scales.size() * sizeof(std::uint16_t));
            dst.packed.host_to_device(packed.data(), dst.packed.size());
            dst.scales.host_to_device(scales.data(), dst.scales.size());
            return true;
        };
        if (!load_res(*rd, "selector_hidden.weight", df_gpu.w_sel_h)) return false;
        auto load_fc_taps = [&]() -> bool {
            const int idx = rd->find_tensor("fc.weight");
            if (idx < 0) return false;
            const auto& ti = rd->meta().tensors[static_cast<std::size_t>(idx)];
            const std::size_t rows = static_cast<std::size_t>(ti.dims[ti.dims.size() - 2]);
            const std::size_t cols = static_cast<std::size_t>(ti.dims[ti.dims.size() - 1]); // 10240
            if (rows != static_cast<std::size_t>(df_gpu.hidden) ||
                cols != static_cast<std::size_t>(df_gpu.target_layers.size()) * static_cast<std::size_t>(df_gpu.hidden)) return false;
            std::vector<std::uint8_t> raw;
            if (!rd->load_tensor_raw(static_cast<std::size_t>(idx), raw)) return false;
            std::vector<float> f32v(rows * cols);
            if (ti.type == GGMLType::F32) {
                std::memcpy(f32v.data(), raw.data(), f32v.size() * sizeof(float));
            } else {
                Tensor t;
                if (!dequantize_tensor(ti, raw.data(), t)) return false;
                std::memcpy(f32v.data(), t.data(), f32v.size() * sizeof(float));
            }
            const std::size_t nt = static_cast<std::size_t>(df_gpu.target_layers.size());
            df_gpu.w_fc_taps.resize(nt);
            for (std::size_t t = 0; t < nt; ++t) {
                // GGUF row-major [rows=2048, cols=10240]: slice columns [t*2048 .. (t+1)*2048)
                std::vector<float> slice(rows * static_cast<std::size_t>(df_gpu.hidden));
                for (std::size_t r = 0; r < rows; ++r) {
                    std::memcpy(slice.data() + r * static_cast<std::size_t>(df_gpu.hidden),
                                f32v.data() + r * cols + t * static_cast<std::size_t>(df_gpu.hidden),
                                static_cast<std::size_t>(df_gpu.hidden) * sizeof(float));
                }
                std::vector<std::uint32_t> packed(static_cast<std::size_t>(df_gpu.hidden) *
                    (static_cast<std::size_t>(df_gpu.hidden) / BMG_QUANT_GROUP) * 4);
                std::vector<std::uint16_t> scales(static_cast<std::size_t>(df_gpu.hidden) *
                    (static_cast<std::size_t>(df_gpu.hidden) / BMG_QUANT_GROUP));
                transcode_gguf_to_bmg_q4(GGMLType::F32, reinterpret_cast<const std::uint8_t*>(slice.data()),
                                         rows, static_cast<std::size_t>(df_gpu.hidden), packed.data(), scales.data());
                df_gpu.w_fc_taps[t].rows = rows;
                df_gpu.w_fc_taps[t].cols = static_cast<std::size_t>(df_gpu.hidden);
                df_gpu.w_fc_taps[t].packed = Buffer(packed.size() * sizeof(std::uint32_t));
                df_gpu.w_fc_taps[t].scales = Buffer(scales.size() * sizeof(std::uint16_t));
                df_gpu.w_fc_taps[t].packed.host_to_device(packed.data(), df_gpu.w_fc_taps[t].packed.size());
                df_gpu.w_fc_taps[t].scales.host_to_device(scales.data(), df_gpu.w_fc_taps[t].scales.size());
            }
            return true;
        };
        if (!load_fc_taps()) return false;

        auto load_f32_vec = [&](const std::string& name, std::vector<float>& out) -> bool {
            const int idx = rd->find_tensor(name);
            if (idx < 0) return false;
            const auto& ti = rd->meta().tensors[static_cast<std::size_t>(idx)];
            std::vector<std::uint8_t> raw;
            if (!rd->load_tensor_raw(static_cast<std::size_t>(idx), raw)) return false;
            Tensor t;
            if (!dequantize_tensor(ti, raw.data(), t)) return false;
            out.resize(static_cast<std::size_t>(t.numel()));
            std::memcpy(out.data(), t.data(), out.size() * sizeof(float));
            return true;
        };
        auto make_dev = [&](const std::vector<float>& v) -> std::unique_ptr<Buffer> {
            auto b = std::make_unique<Buffer>(v.size() * sizeof(float));
            b->host_to_device(v.data(), v.size() * sizeof(float));
            return b;
        };
        std::vector<float> v_enc, v_out;
        if (!load_f32_vec("enc.output_norm.weight", v_enc)) return false;
        if (!load_f32_vec("output_norm.weight", v_out)) return false;
        df_gpu.enc_norm_dev = make_dev(v_enc);
        df_gpu.out_norm_dev = make_dev(v_out);
        std::vector<float> inv_f(64);
        for (int i = 0; i < 64; ++i) inv_f[i] = 1.0f / std::pow(df_gpu.rope_theta, static_cast<float>(2 * i) / 128.0f);
        df_gpu.inv_freq_dev = make_dev(inv_f);

        df_gpu.layers.resize(static_cast<std::size_t>(df_gpu.n_layers));
        for (int il = 0; il < df_gpu.n_layers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            auto& L = df_gpu.layers[static_cast<std::size_t>(il)];
            if (!load_res(*rd, p + "attn_q.weight", L.w_q) ||
                !load_res(*rd, p + "attn_k.weight", L.w_k) ||
                !load_res(*rd, p + "attn_v.weight", L.w_v) ||
                !load_res(*rd, p + "attn_output.weight", L.w_o) ||
                !load_res(*rd, p + "ffn_gate.weight", L.w_gate) ||
                !load_res(*rd, p + "ffn_up.weight", L.w_up) ||
                !load_res(*rd, p + "ffn_down.weight", L.w_down) ||
                !load_res(*rd, p + "attn_conv_proj.weight", L.w_aconv) ||
                !load_res(*rd, p + "ffn_conv_proj.weight", L.w_fconv)) return false;
            std::vector<float> vt;
            if (!load_f32_vec(p + "attn_norm.weight", vt)) return false; L.attn_norm_dev = make_dev(vt);
            if (!load_f32_vec(p + "ffn_norm.weight", vt)) return false; L.ffn_norm_dev = make_dev(vt);
            if (!load_f32_vec(p + "attn_q_norm.weight", vt)) return false; L.q_norm_dev = make_dev(vt);
            if (!load_f32_vec(p + "attn_k_norm.weight", vt)) return false; L.k_norm_dev = make_dev(vt);
            if (!load_f32_vec(p + "attn_conv_base", vt)) return false; L.a_conv_base_dev = make_dev(vt);
            if (!load_f32_vec(p + "ffn_conv_base", vt)) return false; L.f_conv_base_dev = make_dev(vt);
            const std::size_t ring_elems = static_cast<std::size_t>(df_gpu.ring_cap) *
                                           static_cast<std::size_t>(df_gpu.n_kv) *
                                           static_cast<std::size_t>(df_gpu.head_dim);
            L.k_ring_dev = std::make_unique<Buffer>(ring_elems * sizeof(float));
            L.v_ring_dev = std::make_unique<Buffer>(ring_elems * sizeof(float));
            get_sycl_queue().memset(L.k_ring_dev->data(), 0, ring_elems * sizeof(float));
            get_sycl_queue().memset(L.v_ring_dev->data(), 0, ring_elems * sizeof(float));
        }

        // Selector codebooks: mmap via rdcb (kept alive; zero RAM duplication)
        df_gpu.pred_tid = rdcb->find_tensor("selector_predecessor.weight");
        df_gpu.succ_tid = rdcb->find_tensor("selector_successor.weight");
        if (df_gpu.pred_tid < 0 || df_gpu.succ_tid < 0) return false;
        const auto& pti = rdcb->meta().tensors[static_cast<std::size_t>(df_gpu.pred_tid)];
        const auto& sti = rdcb->meta().tensors[static_cast<std::size_t>(df_gpu.succ_tid)];
        if (pti.dims.size() < 2 || sti.dims.size() < 2) return false;
        const std::size_t pbs = GGUFReader::ggml_type_block_size(pti.type);
        const std::size_t pbb = GGUFReader::ggml_type_block_bytes(pti.type);
        const std::size_t sbs = GGUFReader::ggml_type_block_size(sti.type);
        const std::size_t sbb = GGUFReader::ggml_type_block_bytes(sti.type);
        const std::size_t pcols = static_cast<std::size_t>(pti.dims[pti.dims.size() - 1]);
        const std::size_t scols = static_cast<std::size_t>(sti.dims[sti.dims.size() - 1]);
        df_gpu.pred_row_bytes = (pcols / pbs) * pbb;
        df_gpu.succ_row_bytes = (scols / sbs) * sbb;
        df_gpu.codebook_reader = std::move(rdcb);
        df_gpu.pred_raw = static_cast<const std::uint8_t*>(df_gpu.codebook_reader->tensor_raw_ptr(
            static_cast<std::size_t>(df_gpu.pred_tid), 0, 1));
        df_gpu.succ_raw = static_cast<const std::uint8_t*>(df_gpu.codebook_reader->tensor_raw_ptr(
            static_cast<std::size_t>(df_gpu.succ_tid), 0, 1));
        if (!df_gpu.pred_raw || !df_gpu.succ_raw) return false;

        // Allocate scratch buffers
        const std::size_t H = static_cast<std::size_t>(df_gpu.hidden);
        const std::size_t I = static_cast<std::size_t>(df_gpu.ffn);
        const std::size_t Q = static_cast<std::size_t>(df_gpu.n_heads) * static_cast<std::size_t>(df_gpu.head_dim);
        const std::size_t KV = static_cast<std::size_t>(df_gpu.n_kv) * static_cast<std::size_t>(df_gpu.head_dim);
        const std::size_t G = H / static_cast<std::size_t>(df_gpu.conv_group);
        const int n_taps = static_cast<int>(df_gpu.target_layers.size());
        const std::size_t vocab = static_cast<std::size_t>(target_model->qwen4_config().vocab_size);
        df_gpu.h_dev = Buffer(8 * H * sizeof(float));
        df_gpu.hh_dev = Buffer(8 * H * sizeof(float));
        df_gpu.norm_dev = Buffer(8 * H * sizeof(float));
        df_gpu.norm2_dev = Buffer(8 * H * sizeof(float));
        df_gpu.d_dev = Buffer(8 * H * sizeof(float));
        df_gpu.kap_dev = Buffer(8 * 4 * G * sizeof(float));
        df_gpu.conv_out_dev = Buffer(8 * H * sizeof(float));
        df_gpu.d_o_dev = Buffer(8 * H * sizeof(float));
        df_gpu.q_dev = Buffer(8 * Q * sizeof(float));
        df_gpu.q_out_dev = Buffer(8 * Q * sizeof(float));
        df_gpu.kb_dev = Buffer(8 * KV * sizeof(float));
        df_gpu.vb_dev = Buffer(8 * KV * sizeof(float));
        df_gpu.kb_out_dev = Buffer(8 * KV * sizeof(float));
        df_gpu.vb_out_dev = Buffer(8 * KV * sizeof(float));
        df_gpu.norm_f16_dev = Buffer(1024 * H * sizeof(std::uint16_t));
        df_gpu.mlp_act16_dev = Buffer(8 * I * sizeof(std::uint16_t));
        df_gpu.attn_out_dev = Buffer(8 * Q * sizeof(float));
        df_gpu.mlp_gate_dev = Buffer(8 * I * sizeof(float));
        df_gpu.mlp_up_dev = Buffer(8 * I * sizeof(float));
        df_gpu.mlp_act_dev = Buffer(8 * I * sizeof(float));
        constexpr int CTX_CHUNK = 256;
        df_gpu.ctx_taps_dev = Buffer(CTX_CHUNK * static_cast<std::size_t>(n_taps) * H * sizeof(float));
        df_gpu.ctx_taps_f16_dev = Buffer(CTX_CHUNK * static_cast<std::size_t>(n_taps) * H * sizeof(std::uint16_t));
        df_gpu.ctx_fc_dev = Buffer(CTX_CHUNK * H * sizeof(float));
        df_gpu.ctx_norm_dev = Buffer(CTX_CHUNK * H * sizeof(float));
        df_gpu.ctx_k_dev = Buffer(CTX_CHUNK * KV * sizeof(float));
        df_gpu.ctx_v_dev = Buffer(CTX_CHUNK * KV * sizeof(float));
        df_gpu.df_tap_work_dev = Buffer(512 * H * sizeof(float));
        df_gpu.df_tap_out_dev = Buffer(512 * H * sizeof(float));
        df_gpu.df_fc_acc_dev = Buffer(2048 * H * sizeof(float));
        df_gpu.verify_acc_dev = Buffer(8 * H * sizeof(float));
        df_gpu.verify_k_dev = Buffer(8 * KV * sizeof(float));
        df_gpu.verify_v_dev = Buffer(8 * KV * sizeof(float));
        df_gpu.decode_fc_acc_dev = Buffer(H * sizeof(float));
        df_gpu.decode_fc_norm_dev = Buffer(H * sizeof(float));
        df_gpu.decode_k_dev = Buffer(KV * sizeof(float));
        df_gpu.decode_v_dev = Buffer(KV * sizeof(float));
        df_gpu.h_fin_dev = Buffer(8 * H * sizeof(float));
        df_gpu.h_norm16_dev = Buffer(8 * H * sizeof(std::uint16_t));
        df_gpu.sel_hproj_dev = Buffer(8 * static_cast<std::size_t>(df_gpu.selector_rank) * sizeof(float));
        df_gpu.logits_dev = Buffer(7 * vocab * sizeof(float));
        df_gpu.top16_val_dev = Buffer(8 * 16 * sizeof(float));
        df_gpu.top16_idx_dev = Buffer(8 * 16 * sizeof(std::int32_t));
        df_gpu.top16_val_h = Buffer(8 * 16 * sizeof(float));
        df_gpu.top16_idx_h = Buffer(8 * 16 * sizeof(std::int32_t));
        df_gpu.sel_hproj_h = Buffer(8 * static_cast<std::size_t>(df_gpu.selector_rank) * sizeof(float));
        df_gpu.p_top16_val.ensure(8 * 16);
        df_gpu.p_top16_idx.ensure(8 * 16);
        df_gpu.p_sel_hproj.ensure(8 * static_cast<std::size_t>(df_gpu.selector_rank));
        df_gpu.p_emb_host.ensure(8 * H);
        df_gpu.p_anchor_pos.ensure(1);
        df_gpu.p_anchor_pos[0] = 0;
        if (!target_model->load_tensor_f32_rows("token_embd.weight",
                static_cast<std::uint64_t>(df_gpu.mask_token_id), 1, df_gpu.mask_emb_cache) ||
            df_gpu.mask_emb_cache.size() < H) {
            return false;
        }
        for (int r = 1; r < 8; ++r) {
            std::memcpy(df_gpu.p_emb_host.data() + static_cast<std::size_t>(r) * H,
                        df_gpu.mask_emb_cache.data(), H * sizeof(float));
        }
        df_gpu.tmp_row_f.reserve(H);
        df_gpu.tmp_pred_row.reserve(static_cast<std::size_t>(df_gpu.selector_rank));
        df_gpu.tmp_succ_row.reserve(static_cast<std::size_t>(df_gpu.selector_rank));
        df_gpu.tmp_cond.reserve(static_cast<std::size_t>(df_gpu.selector_rank));
        ensure_sycl_scratch_capacity(16ull << 20);
        clear_dflash_graphs();
        kernel_zero_f32(static_cast<float*>(df_gpu.decode_fc_acc_dev.data()), H);
        get_sycl_queue().wait();
        df_gpu.reader = std::move(rd);
        df_gpu.ready = true;
        df_gpu.enabled = true;
        if (verbose) {
            std::cout << "Qwen4GpuBackend: DFlash-2 drafter loaded (" << df_gpu.n_layers << " layers, H="
                      << df_gpu.hidden << ", I=" << df_gpu.ffn << ", block=" << df_gpu.block_size
                      << ", taps=" << n_taps << ", layers=[";
            for (std::size_t i = 0; i < df_gpu.target_layers.size(); ++i) {
                std::cout << (i ? "," : "") << (df_gpu.target_layers[i] + df_gpu.layer_shift);
            }
            std::cout << "], tap=" << (df_gpu.tap_use_mean ? "mean" : "mixed")
                      << ", shift=" << df_gpu.layer_shift
                      << ", w4a8=" << (df_gpu.use_w4a8 ? 1 : 0) << ")\n";
        }
        return true;
    }

    static bool glimpse_is_dir_checkpoint(const std::string& path) {
        if (path.empty()) return false;
        std::error_code ec;
        if (!std::filesystem::is_directory(path, ec)) return false;
        return std::filesystem::exists(path + "/config.json", ec) &&
               std::filesystem::exists(path + "/model.safetensors", ec);
    }

    bool load_glimpse_gpu(const Model* target_model, const std::string& dir) {
        df_gpu = DFlashGpuState{};
        if (dir.empty() || !target_model) return false;
        // Read config.json
        std::ifstream cfg_ifs(dir + "/config.json");
        if (!cfg_ifs) return false;
        const std::string cfg_txt((std::istreambuf_iterator<char>(cfg_ifs)),
                                  std::istreambuf_iterator<char>());
        if (cfg_txt.find("\"xedraft_config\"") == std::string::npos) return false;

        auto json_find_num = [&](const std::string& src, const std::string& key, double def) -> double {
            const std::string pat = "\"" + key + "\"";
            const std::size_t p = src.find(pat);
            if (p == std::string::npos) return def;
            const std::size_t col = src.find(':', p + pat.size());
            if (col == std::string::npos) return def;
            std::size_t i = col + 1;
            while (i < src.size() && (src[i] == ' ' || src[i] == '\t' || src[i] == '\r' || src[i] == '\n')) ++i;
            char* endp = nullptr;
            const double val = std::strtod(src.c_str() + i, &endp);
            return (endp != src.c_str() + i) ? val : def;
        };
        auto json_find_str = [&](const std::string& src, const std::string& key, const std::string& def) -> std::string {
            const std::string pat = "\"" + key + "\"";
            const std::size_t p = src.find(pat);
            if (p == std::string::npos) return def;
            const std::size_t col = src.find(':', p + pat.size());
            if (col == std::string::npos) return def;
            const std::size_t q1 = src.find('"', col + 1);
            if (q1 == std::string::npos) return def;
            const std::size_t q2 = src.find('"', q1 + 1);
            if (q2 == std::string::npos) return def;
            return src.substr(q1 + 1, q2 - q1 - 1);
        };
        auto json_find_int_arr = [&](const std::string& src, const std::string& key) -> std::vector<int> {
            std::vector<int> out;
            const std::string pat = "\"" + key + "\"";
            const std::size_t p = src.find(pat);
            if (p == std::string::npos) return out;
            const std::size_t b1 = src.find('[', p + pat.size());
            const std::size_t b2 = (b1 == std::string::npos) ? std::string::npos : src.find(']', b1 + 1);
            if (b1 == std::string::npos || b2 == std::string::npos) return out;
            const char* s = src.c_str() + b1 + 1;
            const char* e = src.c_str() + b2;
            while (s < e) {
                while (s < e && (*s == ' ' || *s == ',' || *s == '\n' || *s == '\r' || *s == '\t')) ++s;
                if (s >= e) break;
                char* endp = nullptr;
                const long v = std::strtol(s, &endp, 10);
                if (endp == s) break;
                out.push_back(static_cast<int>(v));
                s = endp;
            }
            return out;
        };

        df_gpu.is_glimpse = true;
        df_gpu.n_layers = static_cast<int>(json_find_num(cfg_txt, "num_hidden_layers", 5));
        df_gpu.hidden = static_cast<int>(json_find_num(cfg_txt, "hidden_size", 2048));
        df_gpu.ffn = static_cast<int>(json_find_num(cfg_txt, "intermediate_size", 6144));
        df_gpu.n_heads = static_cast<int>(json_find_num(cfg_txt, "num_attention_heads", 16));
        df_gpu.n_kv = static_cast<int>(json_find_num(cfg_txt, "num_key_value_heads", 2));
        df_gpu.head_dim = static_cast<int>(json_find_num(cfg_txt, "head_dim", 128));
        df_gpu.block_size = static_cast<int>(json_find_num(cfg_txt, "block_size", 8));
        df_gpu.conv_kernel = 2;
        df_gpu.conv_group = static_cast<int>(json_find_num(cfg_txt, "conv_group_size", 16));
        df_gpu.sliding_window = static_cast<int>(json_find_num(cfg_txt, "context_window", 2048));
        df_gpu.ring_cap = std::max(2048, df_gpu.sliding_window);
        df_gpu.rope_theta = static_cast<float>(json_find_num(cfg_txt, "rope_theta", 10000000.0));
        df_gpu.rms_eps = static_cast<float>(json_find_num(cfg_txt, "rms_norm_eps", 1e-6));
        df_gpu.compact_vocab_size = static_cast<int>(json_find_num(cfg_txt, "compact_vocab_size", 65536));
        df_gpu.selector_top_k = static_cast<int>(json_find_num(cfg_txt, "selector_top_k", 64));
        df_gpu.proposal_top_p = static_cast<float>(json_find_num(cfg_txt, "proposal_top_p", 0.95));
        df_gpu.min_hint_match = static_cast<int>(json_find_num(cfg_txt, "min_hint_match", 3));
        df_gpu.copy_inject_min_len = static_cast<int>(json_find_num(cfg_txt, "copy_inject_min_len", 3));
        const int ar_dim = static_cast<int>(json_find_num(cfg_txt, "ar_dim", 256));
        const int ar_ffn = static_cast<int>(json_find_num(cfg_txt, "ar_ffn_dim", 384));
        const int ar_heads = static_cast<int>(json_find_num(cfg_txt, "ar_heads", 4));
        const int ar_cal = static_cast<int>(json_find_num(cfg_txt, "ar_cal_hidden", 64));
        const int suffix_cap = static_cast<int>(json_find_num(cfg_txt, "suffix_ring_cap", 16384));
        df_gpu.selector_rank = 3 * ar_dim; // 768 for ar_decoder.hidden_proj
        const std::string vocab_map_file = json_find_str(cfg_txt, "vocab_map_file", "dflash_vocab_map.i32");
        const std::vector<int> target_ids = json_find_int_arr(cfg_txt, "target_layer_ids");
        if (target_ids.empty() || df_gpu.n_layers <= 0 || df_gpu.hidden <= 0 || df_gpu.selector_top_k != 64) {
            std::cerr << "Qwen4GpuBackend: Glimpse v1 config validation failed\n";
            return false;
        }
        // Official target_layer_ids [19,23,27,31,35] -> tap entering layers [20,24,28,32,36].
        df_gpu.target_layers.clear();
        for (int lid : target_ids) df_gpu.target_layers.push_back(lid + 1);
        df_gpu.layer_shift = 0;
        if (const char* es = bm_getenv_cstr("BATTLEMAGE_DFLASH_LAYER_SHIFT")) {
            const int sh = std::atoi(es);
            if (sh == 0 || sh == 1) df_gpu.layer_shift = sh;
        }
        df_gpu.tap_use_mean = false;
        df_gpu.use_w4a8 = false; // Glimpse v1 is W4A16-QAT; explicit env overrides
        if (const char* ew = bm_getenv_cstr("BATTLEMAGE_DFLASH_W4A8")) {
            df_gpu.use_w4a8 = (ew[0] != '0');
        }
        const int n_t_layers = static_cast<int>(target_model->qwen4_config().n_layers);
        const std::size_t vocab = static_cast<std::size_t>(target_model->qwen4_config().vocab_size);
        df_gpu.target_slot_of_layer.assign(static_cast<std::size_t>(n_t_layers), -1);
        for (std::size_t i = 0; i < df_gpu.target_layers.size(); ++i) {
            const int il = df_gpu.target_layers[i] + df_gpu.layer_shift;
            if (il >= 0 && il < n_t_layers) df_gpu.target_slot_of_layer[static_cast<std::size_t>(il)] = static_cast<int>(i);
        }

        // Load and validate dflash_vocab_map.i32
        {
            std::ifstream vm(dir + "/" + vocab_map_file, std::ios::binary);
            if (!vm) {
                std::cerr << "Qwen4GpuBackend: Glimpse v1 missing vocab map " << vocab_map_file << "\n";
                return false;
            }
            df_gpu.compact_vocab_map.resize(static_cast<std::size_t>(df_gpu.compact_vocab_size));
            if (!vm.read(reinterpret_cast<char*>(df_gpu.compact_vocab_map.data()),
                         static_cast<std::streamsize>(df_gpu.compact_vocab_map.size() * sizeof(std::int32_t)))) {
                return false;
            }
            std::vector<std::uint8_t> seen(vocab, 0);
            for (std::size_t i = 0; i < df_gpu.compact_vocab_map.size(); ++i) {
                const std::int32_t tid = df_gpu.compact_vocab_map[i];
                if (tid < 0 || static_cast<std::size_t>(tid) >= vocab || seen[static_cast<std::size_t>(tid)]) {
                    std::cerr << "Qwen4GpuBackend: Glimpse v1 invalid vocab map entry at " << i << "\n";
                    return false;
                }
                seen[static_cast<std::size_t>(tid)] = 1;
            }
        }

        // Build compact_lm_w [compact_vocab, H] BMG-Q4 from target output.weight
        {
            const ResidentW* lm_src = lm_head_w;
            if (!lm_src) {
                auto it = resident.find("output.weight");
                if (it == resident.end()) return false;
                lm_src = &it->second;
                lm_head_w = lm_src;
            }
            const std::size_t cv = static_cast<std::size_t>(df_gpu.compact_vocab_size);
            const std::size_t H = static_cast<std::size_t>(df_gpu.hidden);
            const std::size_t gpr = H / BMG_QUANT_GROUP;
            const std::size_t p_row_u32 = gpr * 4u;
            const std::size_t s_row_u16 = gpr;
            std::vector<std::uint32_t> full_p(lm_src->rows * p_row_u32);
            std::vector<std::uint16_t> full_s(lm_src->rows * s_row_u16);
            lm_src->packed.device_to_host(full_p.data(), lm_src->packed.size());
            lm_src->scales.device_to_host(full_s.data(), lm_src->scales.size());
            std::vector<std::uint32_t> comp_p(cv * p_row_u32);
            std::vector<std::uint16_t> comp_s(cv * s_row_u16);
            for (std::size_t r = 0; r < cv; ++r) {
                const std::size_t src_r = static_cast<std::size_t>(df_gpu.compact_vocab_map[r]);
                std::memcpy(comp_p.data() + r * p_row_u32, full_p.data() + src_r * p_row_u32,
                            p_row_u32 * sizeof(std::uint32_t));
                std::memcpy(comp_s.data() + r * s_row_u16, full_s.data() + src_r * s_row_u16,
                            s_row_u16 * sizeof(std::uint16_t));
            }
            df_gpu.compact_lm_w.rows = cv;
            df_gpu.compact_lm_w.cols = H;
            df_gpu.compact_lm_w.packed = Buffer(comp_p.size() * sizeof(std::uint32_t));
            df_gpu.compact_lm_w.scales = Buffer(comp_s.size() * sizeof(std::uint16_t));
            df_gpu.compact_lm_w.packed.host_to_device(comp_p.data(), df_gpu.compact_lm_w.packed.size());
            df_gpu.compact_lm_w.scales.host_to_device(comp_s.data(), df_gpu.compact_lm_w.scales.size());
        }

        // Minimal safetensors header parser + on-demand reader
        std::ifstream st_ifs(dir + "/model.safetensors", std::ios::binary);
        if (!st_ifs) return false;
        std::uint64_t hdr_len = 0;
        if (!st_ifs.read(reinterpret_cast<char*>(&hdr_len), 8) || hdr_len == 0 || hdr_len > (64ull << 20)) return false;
        std::string hdr(static_cast<std::size_t>(hdr_len), '\0');
        if (!st_ifs.read(hdr.data(), static_cast<std::streamsize>(hdr_len))) return false;
        const std::uint64_t data_base = 8ull + hdr_len;

        struct StEntry {
            std::string dtype;
            std::vector<std::int64_t> shape;
            std::uint64_t off0 = 0, off1 = 0;
        };
        std::unordered_map<std::string, StEntry> st_map;
        {
            std::size_t pos = 0;
            while (pos < hdr.size()) {
                const std::size_t k1 = hdr.find('"', pos);
                if (k1 == std::string::npos) break;
                const std::size_t k2 = hdr.find('"', k1 + 1);
                if (k2 == std::string::npos) break;
                const std::string key = hdr.substr(k1 + 1, k2 - k1 - 1);
                const std::size_t ob = hdr.find('{', k2 + 1);
                if (ob == std::string::npos) break;
                int depth = 0;
                std::size_t cb = ob;
                for (; cb < hdr.size(); ++cb) {
                    if (hdr[cb] == '{') ++depth;
                    else if (hdr[cb] == '}') { if (--depth == 0) break; }
                }
                if (cb >= hdr.size()) break;
                const std::string obj = hdr.substr(ob, cb - ob + 1);
                if (key != "__metadata__") {
                    StEntry e;
                    e.dtype = json_find_str(obj, "dtype", "");
                    for (int d : json_find_int_arr(obj, "shape")) e.shape.push_back(d);
                    const std::size_t dp = obj.find("\"data_offsets\"");
                    if (dp != std::string::npos) {
                        const std::size_t b1 = obj.find('[', dp);
                        const std::size_t b2 = (b1 == std::string::npos) ? std::string::npos : obj.find(']', b1);
                        if (b1 != std::string::npos && b2 != std::string::npos) {
                            const char* sp = obj.c_str() + b1 + 1;
                            char* ep1 = nullptr;
                            e.off0 = std::strtoull(sp, &ep1, 10);
                            if (ep1) {
                                while (*ep1 == ' ' || *ep1 == ',') ++ep1;
                                e.off1 = std::strtoull(ep1, nullptr, 10);
                            }
                        }
                    }
                    st_map.emplace(key, std::move(e));
                }
                pos = cb + 1;
            }
        }

        auto read_bf16 = [&](const std::string& name, std::vector<std::uint16_t>& out,
                             std::vector<std::int64_t>* out_shape = nullptr) -> bool {
            auto it = st_map.find(name);
            if (it == st_map.end() || it->second.dtype != "BF16") return false;
            const std::uint64_t nb = it->second.off1 - it->second.off0;
            out.resize(static_cast<std::size_t>(nb / 2u));
            st_ifs.seekg(static_cast<std::streamoff>(data_base + it->second.off0));
            if (!st_ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(nb))) return false;
            if (out_shape) *out_shape = it->second.shape;
            return true;
        };
        auto read_f32 = [&](const std::string& name, std::vector<float>& out) -> bool {
            auto it = st_map.find(name);
            if (it == st_map.end() || it->second.dtype != "F32") return false;
            const std::uint64_t nb = it->second.off1 - it->second.off0;
            out.resize(static_cast<std::size_t>(nb / 4u));
            st_ifs.seekg(static_cast<std::streamoff>(data_base + it->second.off0));
            return static_cast<bool>(st_ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(nb)));
        };
        auto load_bf16_as_res = [&](const std::string& name, ResidentW& dst) -> bool {
            std::vector<std::uint16_t> bf;
            std::vector<std::int64_t> sh;
            if (!read_bf16(name, bf, &sh) || sh.size() < 2) return false;
            const std::size_t rows = static_cast<std::size_t>(sh[0]);
            const std::size_t cols = static_cast<std::size_t>(sh[1]);
            if (rows == 0 || cols == 0 || (cols % BMG_QUANT_GROUP) != 0) return false;
            const std::size_t gpr = cols / BMG_QUANT_GROUP;
            std::vector<std::uint32_t> packed(rows * gpr * 4u);
            std::vector<std::uint16_t> scales(rows * gpr);
            transcode_gguf_to_bmg_q4(GGMLType::BF16, reinterpret_cast<const std::uint8_t*>(bf.data()),
                                     rows, cols, packed.data(), scales.data());
            dst.rows = rows;
            dst.cols = cols;
            dst.packed = Buffer(packed.size() * sizeof(std::uint32_t));
            dst.scales = Buffer(scales.size() * sizeof(std::uint16_t));
            dst.packed.host_to_device(packed.data(), dst.packed.size());
            dst.scales.host_to_device(scales.data(), dst.scales.size());
            return true;
        };
        auto make_dev_f32 = [](const std::vector<float>& v) {
            auto b = std::make_unique<Buffer>(v.size() * sizeof(float));
            b->host_to_device(v.data(), b->size());
            return b;
        };
        auto load_bf16_as_f32_dev = [&](const std::string& name, std::unique_ptr<Buffer>& dst) -> bool {
            std::vector<std::uint16_t> bf;
            if (!read_bf16(name, bf)) return false;
            std::vector<float> f(bf.size());
            for (std::size_t i = 0; i < bf.size(); ++i) f[i] = dspine_bf16(bf[i]);
            dst = make_dev_f32(f);
            return true;
        };
        auto load_bf16_as_f16_dev = [&](const std::string& name, std::unique_ptr<Buffer>& dst) -> bool {
            std::vector<std::uint16_t> bf;
            if (!read_bf16(name, bf)) return false;
            std::vector<std::uint16_t> f16(bf.size());
            for (std::size_t i = 0; i < bf.size(); ++i) {
                const sycl::half hv = static_cast<sycl::half>(dspine_bf16(bf[i]));
                std::memcpy(&f16[i], &hv, 2);
            }
            dst = std::make_unique<Buffer>(f16.size() * sizeof(std::uint16_t));
            dst->host_to_device(f16.data(), dst->size());
            return true;
        };

        const std::size_t H = static_cast<std::size_t>(df_gpu.hidden);
        const std::size_t I = static_cast<std::size_t>(df_gpu.ffn);
        const std::size_t Q = static_cast<std::size_t>(df_gpu.n_heads) * static_cast<std::size_t>(df_gpu.head_dim);
        const std::size_t KV = static_cast<std::size_t>(df_gpu.n_kv) * static_cast<std::size_t>(df_gpu.head_dim);
        const std::size_t G = H / static_cast<std::size_t>(df_gpu.conv_group);
        const int n_taps = static_cast<int>(df_gpu.target_layers.size());

        // fc.weight [H, n_taps*H] BF16 -> split into 5 [H, H] BMG-Q4 tap projections
        {
            std::vector<std::uint16_t> fc_bf;
            std::vector<std::int64_t> sh;
            if (!read_bf16("fc.weight", fc_bf, &sh) || sh.size() != 2 ||
                static_cast<std::size_t>(sh[0]) != H ||
                static_cast<std::size_t>(sh[1]) != static_cast<std::size_t>(n_taps) * H) return false;
            const std::size_t cols = static_cast<std::size_t>(n_taps) * H;
            const std::size_t gpr = H / BMG_QUANT_GROUP;
            df_gpu.w_fc_taps.resize(static_cast<std::size_t>(n_taps));
            std::vector<std::uint16_t> slice(H * H);
            std::vector<std::uint32_t> packed(H * gpr * 4u);
            std::vector<std::uint16_t> scales(H * gpr);
            for (int t = 0; t < n_taps; ++t) {
                for (std::size_t r = 0; r < H; ++r) {
                    std::memcpy(slice.data() + r * H,
                                fc_bf.data() + r * cols + static_cast<std::size_t>(t) * H,
                                H * sizeof(std::uint16_t));
                }
                transcode_gguf_to_bmg_q4(GGMLType::BF16, reinterpret_cast<const std::uint8_t*>(slice.data()),
                                         H, H, packed.data(), scales.data());
                auto& dst = df_gpu.w_fc_taps[static_cast<std::size_t>(t)];
                dst.rows = H;
                dst.cols = H;
                dst.packed = Buffer(packed.size() * sizeof(std::uint32_t));
                dst.scales = Buffer(scales.size() * sizeof(std::uint16_t));
                dst.packed.host_to_device(packed.data(), dst.packed.size());
                dst.scales.host_to_device(scales.data(), dst.scales.size());
            }
        }
        if (!load_bf16_as_f32_dev("hidden_norm.weight", df_gpu.enc_norm_dev)) return false;
        if (!load_bf16_as_f32_dev("norm.weight", df_gpu.out_norm_dev)) return false;
        if (!load_bf16_as_res("ar_decoder.hidden_proj.weight", df_gpu.w_sel_h)) return false;
        // Stage 4.4: keep w_sel_h in Q4 W4A8 by default (0.07 ms vs 0.96 ms FP16 XMX!).
        {
            const char* f16_sel = bm_getenv_cstr("BATTLEMAGE_GLIMPSE_F16_SEL");
            if (f16_sel && f16_sel[0] == '1') {
                if (!load_bf16_as_f16_dev("ar_decoder.hidden_proj.weight", df_gpu.w_sel_h_f16)) return false;
            }
        }

        // Precompute inv_freq [64] fp32
        {
            const std::size_t half_d = static_cast<std::size_t>(df_gpu.head_dim) / 2u;
            std::vector<float> inv_f(half_d);
            for (std::size_t i = 0; i < half_d; ++i) {
                inv_f[i] = 1.0f / std::pow(df_gpu.rope_theta,
                    static_cast<float>(2u * i) / static_cast<float>(df_gpu.head_dim));
            }
            df_gpu.inv_freq_dev = make_dev_f32(inv_f);
        }

        // Load 5 layers
        df_gpu.layers.resize(static_cast<std::size_t>(df_gpu.n_layers));
        for (int l = 0; l < df_gpu.n_layers; ++l) {
            auto& L = df_gpu.layers[static_cast<std::size_t>(l)];
            const std::string p = "layers." + std::to_string(l) + ".";
            if (!load_bf16_as_res(p + "self_attn.q_proj.weight", L.w_q) ||
                !load_bf16_as_res(p + "self_attn.k_proj.weight", L.w_k) ||
                !load_bf16_as_res(p + "self_attn.v_proj.weight", L.w_v) ||
                !load_bf16_as_res(p + "self_attn.o_proj.weight", L.w_o) ||
                !load_bf16_as_res(p + "mlp.gate_proj.weight", L.w_gate) ||
                !load_bf16_as_res(p + "mlp.up_proj.weight", L.w_up) ||
                !load_bf16_as_res(p + "mlp.down_proj.weight", L.w_down) ||
                !load_bf16_as_res(p + "attention_conv.kernel_projection.weight", L.w_aconv) ||
                !load_bf16_as_res(p + "mlp_conv.kernel_projection.weight", L.w_fconv) ||
                !load_bf16_as_f16_dev(p + "attention_conv.kernel_projection.weight", L.w_aconv_f16) ||
                !load_bf16_as_f16_dev(p + "mlp_conv.kernel_projection.weight", L.w_fconv_f16) ||
                !load_bf16_as_f32_dev(p + "input_layernorm.weight", L.attn_norm_dev) ||
                !load_bf16_as_f32_dev(p + "post_attention_layernorm.weight", L.ffn_norm_dev) ||
                !load_bf16_as_f32_dev(p + "self_attn.q_norm.weight", L.q_norm_dev) ||
                !load_bf16_as_f32_dev(p + "self_attn.k_norm.weight", L.k_norm_dev) ||
                !load_bf16_as_f32_dev(p + "attention_conv.base_kernel", L.a_conv_base_dev) ||
                !load_bf16_as_f32_dev(p + "mlp_conv.base_kernel", L.f_conv_base_dev) ||
                !load_bf16_as_f32_dev(p + "inj_gate", L.inj_gate_dev)) {
                return false;
            }
            const std::size_t ring_elems = static_cast<std::size_t>(df_gpu.ring_cap) * KV;
            L.k_ring_dev = std::make_unique<Buffer>(ring_elems * sizeof(float));
            L.v_ring_dev = std::make_unique<Buffer>(ring_elems * sizeof(float));
            get_sycl_queue().memset(L.k_ring_dev->data(), 0, ring_elems * sizeof(float));
            get_sycl_queue().memset(L.v_ring_dev->data(), 0, ring_elems * sizeof(float));
        }

        // Load 27 ar_decoder.* tensors into host RAM and prepare INT8
        {
            auto& aw = df_gpu.ar32_w;
            aw = XeDraftAR32Weights{};
            aw.ar_dim = ar_dim;
            aw.n_heads = ar_heads;
            aw.ffn_dim = ar_ffn;
            aw.cal_hidden = ar_cal;
            aw.max_k = df_gpu.block_size - 1;
            aw.vocab_size = static_cast<int>(vocab);
            aw.rms_eps = df_gpu.rms_eps;
            if (!read_bf16("ar_decoder.v_in", aw.v_in_bf16) ||
                !read_bf16("ar_decoder.v_out", aw.v_out_bf16) ||
                !read_f32("ar_decoder.b_out", aw.b_out_f32) ||
                !read_f32("ar_decoder.w_hist", aw.w_hist) ||
                !read_f32("ar_decoder.rms_hist", aw.rms_hist) ||
                !read_f32("ar_decoder.e_depth", aw.e_depth) ||
                !read_f32("ar_decoder.rms_in", aw.rms_in) ||
                !read_f32("ar_decoder.w_rg", aw.w_rg) ||
                !read_f32("ar_decoder.b_rg", aw.b_rg) ||
                !read_f32("ar_decoder.w_h", aw.w_h) ||
                !read_f32("ar_decoder.b_h", aw.b_h) ||
                !read_f32("ar_decoder.w_q", aw.w_q) ||
                !read_f32("ar_decoder.w_k", aw.w_k) ||
                !read_f32("ar_decoder.w_v", aw.w_v) ||
                !read_f32("ar_decoder.w_o", aw.w_o) ||
                !read_f32("ar_decoder.w_gate", aw.w_gate) ||
                !read_f32("ar_decoder.w_up", aw.w_up) ||
                !read_f32("ar_decoder.w_down", aw.w_down) ||
                !read_f32("ar_decoder.rms_out", aw.rms_out) ||
                !read_f32("ar_decoder.w_sel", aw.w_sel) ||
                !read_f32("ar_decoder.w_gamma", aw.w_gamma) ||
                !read_f32("ar_decoder.b_gamma", aw.b_gamma) ||
                !read_f32("ar_decoder.w_cal1", aw.w_cal1) ||
                !read_f32("ar_decoder.b_cal1", aw.b_cal1) ||
                !read_f32("ar_decoder.w_cal2", aw.w_cal2) ||
                !read_f32("ar_decoder.b_cal2", aw.b_cal2)) {
                std::cerr << "Qwen4GpuBackend: Glimpse v1 failed reading ar_decoder.* tensors\n";
                return false;
            }
            aw.prepare_i8(/*release_vout_bf16=*/true);
            df_gpu.xe_hash_hist.init(static_cast<std::uint32_t>(suffix_cap));
        }

        // Precompute slot_embed mask + slot_pos for rows 1..7
        std::vector<std::uint16_t> mask_emb_bf, pos_emb_bf;
        if (!read_bf16("slot_embed.mask_embed", mask_emb_bf) ||
            !read_bf16("slot_embed.slot_pos_embed", pos_emb_bf) ||
            mask_emb_bf.size() < H || pos_emb_bf.size() < 8 * H) {
            return false;
        }

        // Allocate scratch buffers
        df_gpu.h_dev = Buffer(8 * H * sizeof(float));
        df_gpu.h_alt_dev = Buffer(8 * H * sizeof(float));
        df_gpu.hh_dev = Buffer(8 * H * sizeof(float));
        df_gpu.norm_dev = Buffer(8 * H * sizeof(float));
        df_gpu.norm2_dev = Buffer(8 * H * sizeof(float));
        df_gpu.d_dev = Buffer(8 * H * sizeof(float));
        df_gpu.kap_dev = Buffer(8 * 4 * G * sizeof(float));
        df_gpu.conv_out_dev = Buffer(8 * H * sizeof(float));
        df_gpu.d_o_dev = Buffer(8 * H * sizeof(float));
        df_gpu.q_dev = Buffer(8 * Q * sizeof(float));
        df_gpu.q_out_dev = Buffer(8 * Q * sizeof(float));
        df_gpu.kb_dev = Buffer(8 * KV * sizeof(float));
        df_gpu.vb_dev = Buffer(8 * KV * sizeof(float));
        df_gpu.kb_out_dev = Buffer(8 * KV * sizeof(float));
        df_gpu.vb_out_dev = Buffer(8 * KV * sizeof(float));
        df_gpu.norm_f16_dev = Buffer(1024 * H * sizeof(std::uint16_t));
        df_gpu.mlp_act16_dev = Buffer(8 * I * sizeof(std::uint16_t));
        df_gpu.attn_out_dev = Buffer(8 * Q * sizeof(float));
        df_gpu.mlp_gate_dev = Buffer(8 * I * sizeof(float));
        df_gpu.mlp_up_dev = Buffer(8 * I * sizeof(float));
        df_gpu.mlp_act_dev = Buffer(8 * I * sizeof(float));
        constexpr int CTX_CHUNK = 256;
        df_gpu.ctx_taps_dev = Buffer(CTX_CHUNK * static_cast<std::size_t>(n_taps) * H * sizeof(float));
        df_gpu.ctx_taps_f16_dev = Buffer(CTX_CHUNK * static_cast<std::size_t>(n_taps) * H * sizeof(std::uint16_t));
        df_gpu.ctx_fc_dev = Buffer(CTX_CHUNK * H * sizeof(float));
        df_gpu.ctx_norm_dev = Buffer(CTX_CHUNK * H * sizeof(float));
        df_gpu.ctx_k_dev = Buffer(CTX_CHUNK * KV * sizeof(float));
        df_gpu.ctx_v_dev = Buffer(CTX_CHUNK * KV * sizeof(float));
        df_gpu.df_tap_work_dev = Buffer(512 * H * sizeof(float));
        df_gpu.df_tap_out_dev = Buffer(512 * H * sizeof(float));
        df_gpu.df_fc_acc_dev = Buffer(2048 * H * sizeof(float));
        df_gpu.verify_acc_dev = Buffer(8 * H * sizeof(float));
        df_gpu.verify_k_dev = Buffer(8 * KV * sizeof(float));
        df_gpu.verify_v_dev = Buffer(8 * KV * sizeof(float));
        df_gpu.decode_fc_acc_dev = Buffer(H * sizeof(float));
        df_gpu.decode_fc_norm_dev = Buffer(H * sizeof(float));
        df_gpu.decode_k_dev = Buffer(KV * sizeof(float));
        df_gpu.decode_v_dev = Buffer(KV * sizeof(float));
        df_gpu.h_fin_dev = Buffer(8 * H * sizeof(float));
        df_gpu.h_norm16_dev = Buffer(8 * H * sizeof(std::uint16_t));
        df_gpu.sel_hproj_dev = Buffer(8 * static_cast<std::size_t>(df_gpu.selector_rank) * sizeof(float));
        df_gpu.logits_dev = Buffer(7 * static_cast<std::size_t>(df_gpu.compact_vocab_size) * sizeof(float));
        df_gpu.top64_val_dev = Buffer(8 * 64 * sizeof(float));
        df_gpu.top64_idx_dev = Buffer(8 * 64 * sizeof(std::int32_t));
        df_gpu.p_top64_val.ensure(8 * 64);
        df_gpu.p_top64_idx.ensure(8 * 64);
        df_gpu.p_sel_hproj.ensure(8 * static_cast<std::size_t>(df_gpu.selector_rank));
        df_gpu.p_emb_host.ensure(8 * H);
        df_gpu.p_anchor_pos.ensure(1);
        df_gpu.p_anchor_pos[0] = 0;
        for (int r = 1; r < 8; ++r) {
            float* dst = df_gpu.p_emb_host.data() + static_cast<std::size_t>(r) * H;
            const std::uint16_t* pos_r = pos_emb_bf.data() + static_cast<std::size_t>(r) * H;
            for (std::size_t c = 0; c < H; ++c) {
                dst[c] = dspine_bf16(mask_emb_bf[c]) + dspine_bf16(pos_r[c]);
            }
        }
        df_gpu.tmp_row_f.reserve(H);
        df_gpu.tmp_hproj_bf16.resize(static_cast<std::size_t>(df_gpu.selector_rank));
        ensure_sycl_scratch_capacity(16ull << 20);
        clear_dflash_graphs();
        kernel_zero_f32(static_cast<float*>(df_gpu.decode_fc_acc_dev.data()), H);
        get_sycl_queue().wait();
        df_gpu.ready = true;
        df_gpu.enabled = true;
        if (verbose) {
            double free_mb = 0.0, used_mb = 0.0, budget_mb = 0.0;
            query_dxgi_vram_mb(free_mb, used_mb, budget_mb);
            std::cout << "Qwen4GpuBackend: Glimpse v1 loaded (" << df_gpu.n_layers
                      << " layers, H=" << df_gpu.hidden << ", I=" << df_gpu.ffn
                      << ", compact_vocab=" << df_gpu.compact_vocab_size
                      << ", top_k=" << df_gpu.selector_top_k
                      << ", ar32=i8, suffix=" << suffix_cap
                      << ", layers=[";
            for (std::size_t i = 0; i < df_gpu.target_layers.size(); ++i) {
                std::cout << (i ? "," : "") << (df_gpu.target_layers[i] + df_gpu.layer_shift);
            }
            std::cout << "], w4a8=" << (df_gpu.use_w4a8 ? 1 : 0)
                      << ", free_vram=" << std::fixed << std::setprecision(1) << free_mb << " MiB)\n";
        }
        return true;
    }

    void df_capture_tap_auto(int il, float* acc_dev, const float* res_hc_ptr,
                             const float* mixed_f32, int M, int tok_off, int hc, int embd) {
        if (!df_gpu.ready || il < 0 || il >= static_cast<int>(df_gpu.target_slot_of_layer.size())) return;
        const int slot = df_gpu.target_slot_of_layer[static_cast<std::size_t>(il)];
        if (slot < 0 || slot >= static_cast<int>(df_gpu.w_fc_taps.size()) || tok_off < 0) return;
        const std::size_t H = static_cast<std::size_t>(df_gpu.hidden);
        const std::size_t mz = static_cast<std::size_t>(M);
        float* dst_acc = acc_dev + static_cast<std::size_t>(tok_off) * H;
        const float* src_f32 = mixed_f32;
        if (df_gpu.tap_use_mean) {
            if (!res_hc_ptr) return;
            if (df_gpu.df_tap_work_dev.size() < mz * H * sizeof(float)) {
                if (graph_recording) return;
                get_sycl_queue().wait();
                df_gpu.df_tap_work_dev = Buffer(std::max<std::size_t>(512u, mz) * H * sizeof(float));
            }
            kernel_hc_stream_mean_f32(res_hc_ptr, static_cast<float*>(df_gpu.df_tap_work_dev.data()),
                                      M, hc, embd);
            src_f32 = static_cast<const float*>(df_gpu.df_tap_work_dev.data());
        }
        if (!src_f32) return;
        df_accum_tap_acc(dst_acc, src_f32, M, hc, embd, slot);
    }

    void df_capture_tap_slice(int il, const float* mixed_f32, int M, int tok_off, int /*hc*/, int /*embd*/) {
        if (!df_gpu.ready || il < 0 || il >= static_cast<int>(df_gpu.target_slot_of_layer.size())) return;
        const int slot = df_gpu.target_slot_of_layer[static_cast<std::size_t>(il)];
        if (slot < 0 || slot >= static_cast<int>(df_gpu.w_fc_taps.size())) return;
        const std::size_t H = static_cast<std::size_t>(df_gpu.hidden);
        const std::size_t mz = static_cast<std::size_t>(M);
        if (tok_off < 0) return;
        const std::size_t need_tok = static_cast<std::size_t>(tok_off) + mz;
        if (df_gpu.df_fc_acc_dev.size() < need_tok * H * sizeof(float)) {
            get_sycl_queue().wait();
            if (!df_gpu.df_window_active) {
                df_gpu.df_fc_acc_dev = Buffer(std::max<std::size_t>(need_tok, 4096u) * H * sizeof(float));
            } else if (need_tok > 4096u) {
                return;
            }
        }
        if (df_gpu.norm_f16_dev.size() < mz * H * sizeof(std::uint16_t)) {
            get_sycl_queue().wait();
            df_gpu.norm_f16_dev = Buffer(std::max<std::size_t>(1024u, mz) * H * sizeof(std::uint16_t));
        }
        kernel_cast_f32_to_f16(mixed_f32,
                               static_cast<std::uint16_t*>(df_gpu.norm_f16_dev.data()), mz * H);
        const ResidentW& wt = df_gpu.w_fc_taps[static_cast<std::size_t>(slot)];
        kernel_linear_q4_f16_f32(static_cast<const std::uint16_t*>(df_gpu.norm_f16_dev.data()),
                                 static_cast<const std::uint32_t*>(wt.packed.data()),
                                 static_cast<const std::uint16_t*>(wt.scales.data()),
                                 nullptr, static_cast<float*>(df_gpu.df_tap_out_dev.data()),
                                 mz, H, H);
        kernel_add_f32(static_cast<float*>(df_gpu.df_fc_acc_dev.data()) + static_cast<std::size_t>(tok_off) * H,
                       static_cast<const float*>(df_gpu.df_tap_out_dev.data()), mz * H);
    }

    bool df_ingest_fc_rows(const float* fc_acc_dev, int pos0_arg, int N, const std::int64_t* pos_dev) {
        if (!df_gpu.ready || N <= 0) return true;
        const std::size_t H = static_cast<std::size_t>(df_gpu.hidden);
        const std::size_t KV = static_cast<std::size_t>(df_gpu.n_kv) * static_cast<std::size_t>(df_gpu.head_dim);
        const int start = std::max(0, N - df_gpu.ring_cap);
        const int total = N - start;
        // If device pos is supplied, the kernel reads *pos_dev (single-row eager / graph path).
        if (pos_dev) {
            kernel_rms_norm_f32(fc_acc_dev, static_cast<float*>(df_gpu.ctx_norm_dev.data()),
                                static_cast<const float*>(df_gpu.enc_norm_dev->data()),
                                static_cast<std::size_t>(N), H, df_gpu.rms_eps);
            kernel_cast_f32_to_f16(static_cast<const float*>(df_gpu.ctx_norm_dev.data()),
                                   static_cast<std::uint16_t*>(df_gpu.ctx_taps_f16_dev.data()),
                                   static_cast<std::size_t>(N) * H);
            for (int l = 0; l < df_gpu.n_layers; ++l) {
                auto& L = df_gpu.layers[static_cast<std::size_t>(l)];
                kernel_linear_q4_f16_f32(static_cast<const std::uint16_t*>(df_gpu.ctx_taps_f16_dev.data()),
                                         static_cast<const std::uint32_t*>(L.w_k.packed.data()),
                                         static_cast<const std::uint16_t*>(L.w_k.scales.data()),
                                         nullptr, static_cast<float*>(df_gpu.ctx_k_dev.data()),
                                         static_cast<std::size_t>(N), H, KV);
                kernel_linear_q4_f16_f32(static_cast<const std::uint16_t*>(df_gpu.ctx_taps_f16_dev.data()),
                                         static_cast<const std::uint32_t*>(L.w_v.packed.data()),
                                         static_cast<const std::uint16_t*>(L.w_v.scales.data()),
                                         nullptr, static_cast<float*>(df_gpu.ctx_v_dev.data()),
                                         static_cast<std::size_t>(N), H, KV);
                kernel_dflash_ctx_kv_store_f32(static_cast<const float*>(df_gpu.ctx_k_dev.data()),
                                               static_cast<const float*>(df_gpu.ctx_v_dev.data()),
                                               static_cast<const float*>(L.k_norm_dev->data()),
                                               static_cast<const float*>(df_gpu.inv_freq_dev->data()),
                                               static_cast<float*>(L.k_ring_dev->data()),
                                               static_cast<float*>(L.v_ring_dev->data()),
                                               0, N, df_gpu.n_kv, df_gpu.ring_cap, df_gpu.rms_eps, pos_dev);
            }
            return true;
        }
        constexpr int CHUNK = 256;
        for (int off = start; off < N; off += CHUNK) {
            const int m = std::min(CHUNK, N - off);
            const std::size_t mz = static_cast<std::size_t>(m);
            kernel_rms_norm_f32(fc_acc_dev + static_cast<std::size_t>(off) * H,
                                static_cast<float*>(df_gpu.ctx_norm_dev.data()),
                                static_cast<const float*>(df_gpu.enc_norm_dev->data()),
                                mz, H, df_gpu.rms_eps);
            kernel_cast_f32_to_f16(static_cast<const float*>(df_gpu.ctx_norm_dev.data()),
                                   static_cast<std::uint16_t*>(df_gpu.ctx_taps_f16_dev.data()), mz * H);
            for (int l = 0; l < df_gpu.n_layers; ++l) {
                auto& L = df_gpu.layers[static_cast<std::size_t>(l)];
                kernel_linear_q4_f16_f32(static_cast<const std::uint16_t*>(df_gpu.ctx_taps_f16_dev.data()),
                                         static_cast<const std::uint32_t*>(L.w_k.packed.data()),
                                         static_cast<const std::uint16_t*>(L.w_k.scales.data()),
                                         nullptr, static_cast<float*>(df_gpu.ctx_k_dev.data()),
                                         mz, H, KV);
                kernel_linear_q4_f16_f32(static_cast<const std::uint16_t*>(df_gpu.ctx_taps_f16_dev.data()),
                                         static_cast<const std::uint32_t*>(L.w_v.packed.data()),
                                         static_cast<const std::uint16_t*>(L.w_v.scales.data()),
                                         nullptr, static_cast<float*>(df_gpu.ctx_v_dev.data()),
                                         mz, H, KV);
                kernel_dflash_ctx_kv_store_f32(static_cast<const float*>(df_gpu.ctx_k_dev.data()),
                                               static_cast<const float*>(df_gpu.ctx_v_dev.data()),
                                               static_cast<const float*>(L.k_norm_dev->data()),
                                               static_cast<const float*>(df_gpu.inv_freq_dev->data()),
                                               static_cast<float*>(L.k_ring_dev->data()),
                                               static_cast<float*>(L.v_ring_dev->data()),
                                               pos0_arg + off, m, df_gpu.n_kv, df_gpu.ring_cap, df_gpu.rms_eps, nullptr);
            }
        }
        (void)total;
        return true;
    }

    bool df_draft_block(int anchor_pos, std::int32_t anchor_tok, int k,
                        std::vector<std::int32_t>& out_drafts,
                        float temperature = 0.0f, float top_p = 1.0f,
                        int top_k = 0, std::uint64_t seed = 42,
                        std::vector<std::vector<std::pair<std::int32_t, float>>>* out_q_sparse = nullptr) {
        out_drafts.clear();
        if (out_q_sparse) out_q_sparse->clear();
        if (!df_gpu.ready || !model || k <= 0) return false;
        const int B = std::min(k + 1, df_gpu.block_size);
        const int K = B - 1;
        if (B < 2 || B > 8) return false;
        const std::size_t H = static_cast<std::size_t>(df_gpu.hidden);
        const std::size_t I = static_cast<std::size_t>(df_gpu.ffn);
        const std::size_t Q = static_cast<std::size_t>(df_gpu.n_heads) * static_cast<std::size_t>(df_gpu.head_dim);
        const std::size_t Bz = static_cast<std::size_t>(B);
        auto& q = get_sycl_queue();

        const ResidentW* lm_w = lm_head_w;
        if (!lm_w) {
            auto it = resident.find("output.weight");
            if (it == resident.end()) return false;
            lm_w = &it->second;
            lm_head_w = lm_w;
        }
        const std::size_t vocab = lm_w->rows;

        // Gather ONLY anchor row 0; rows 1..7 are pre-populated with mask_emb_cache.
        if (!model->load_tensor_f32_rows("token_embd.weight", static_cast<std::uint64_t>(anchor_tok),
                                         1, df_gpu.tmp_row_f) ||
            df_gpu.tmp_row_f.size() < H) return false;
        std::memcpy(df_gpu.p_emb_host.data(), df_gpu.tmp_row_f.data(), H * sizeof(float));
        df_gpu.p_anchor_pos[0] = static_cast<std::int64_t>(anchor_pos);

        // Pre-reserve scratch for exact 2-stage top-16/top-64 before any graph capture.
        ensure_sycl_scratch_capacity(std::max<std::size_t>(4ull << 20,
            static_cast<std::size_t>(K) * 64u * 64u * (sizeof(float) + sizeof(std::int32_t)) + 65536ull));

        auto enqueue_draft_body = [&](bool graph_mode) {
            const std::int64_t* apos_dev = graph_mode ? df_gpu.p_anchor_pos.data() : nullptr;
            const bool is_gl = df_gpu.is_glimpse;
            q.memcpy(df_gpu.h_dev.data(), df_gpu.p_emb_host.data(), Bz * H * sizeof(float));
            for (int l = 0; l < df_gpu.n_layers; ++l) {
                auto& L = df_gpu.layers[static_cast<std::size_t>(l)];
                float* h_in_ptr = is_gl
                    ? static_cast<float*>(((l & 1) ? df_gpu.h_alt_dev : df_gpu.h_dev).data())
                    : static_cast<float*>(df_gpu.h_dev.data());
                float* h_out_ptr = is_gl
                    ? static_cast<float*>(((l & 1) ? df_gpu.h_dev : df_gpu.h_alt_dev).data())
                    : static_cast<float*>(df_gpu.h_dev.data());
                kernel_rms_norm_f32(h_in_ptr,
                                    static_cast<float*>(df_gpu.norm_dev.data()),
                                    static_cast<const float*>(L.attn_norm_dev->data()), Bz, H, df_gpu.rms_eps);
                kernel_cast_f32_to_f16(static_cast<const float*>(df_gpu.norm_dev.data()),
                                       static_cast<std::uint16_t*>(df_gpu.norm_f16_dev.data()), Bz * H);
                if (is_gl && L.w_aconv_f16) {
                    kernel_linear_xmx_f16_f32(static_cast<const std::uint16_t*>(df_gpu.norm_f16_dev.data()),
                                              static_cast<const std::uint16_t*>(L.w_aconv_f16->data()),
                                              nullptr, static_cast<float*>(df_gpu.d_dev.data()),
                                              Bz, H, 4u * static_cast<std::size_t>(df_gpu.hidden / df_gpu.conv_group));
                } else {
                    df_linear(static_cast<const std::uint16_t*>(df_gpu.norm_f16_dev.data()),
                              L.w_aconv, static_cast<float*>(df_gpu.d_dev.data()), Bz);
                }
                kernel_dflash_gconv_f32(static_cast<const float*>(df_gpu.norm_dev.data()),
                                        static_cast<const float*>(df_gpu.d_dev.data()),
                                        static_cast<const float*>(L.a_conv_base_dev->data()),
                                        nullptr, nullptr, nullptr,
                                        static_cast<float*>(df_gpu.conv_out_dev.data()),
                                        B, df_gpu.hidden, df_gpu.conv_group, 0, df_gpu.rms_eps);
                kernel_cast_f32_to_f16(static_cast<const float*>(df_gpu.conv_out_dev.data()),
                                       static_cast<std::uint16_t*>(df_gpu.norm_f16_dev.data()), Bz * H);
                df_linear(static_cast<const std::uint16_t*>(df_gpu.norm_f16_dev.data()),
                          L.w_q, static_cast<float*>(df_gpu.q_dev.data()), Bz);
                df_linear(static_cast<const std::uint16_t*>(df_gpu.norm_f16_dev.data()),
                          L.w_k, static_cast<float*>(df_gpu.kb_dev.data()), Bz);
                df_linear(static_cast<const std::uint16_t*>(df_gpu.norm_f16_dev.data()),
                          L.w_v, static_cast<float*>(df_gpu.vb_dev.data()), Bz);
                kernel_dflash_qkv_norm_rope_f32(
                    static_cast<const float*>(df_gpu.q_dev.data()),
                    static_cast<const float*>(df_gpu.kb_dev.data()),
                    static_cast<const float*>(df_gpu.vb_dev.data()),
                    static_cast<const float*>(L.q_norm_dev->data()),
                    static_cast<const float*>(L.k_norm_dev->data()),
                    static_cast<const float*>(df_gpu.inv_freq_dev->data()),
                    static_cast<float*>(df_gpu.q_out_dev.data()),
                    static_cast<float*>(df_gpu.kb_out_dev.data()),
                    static_cast<float*>(df_gpu.vb_out_dev.data()),
                    anchor_pos, B, df_gpu.n_heads, df_gpu.n_kv, df_gpu.rms_eps, apos_dev);
                const float attn_scale = 1.0f / std::sqrt(static_cast<float>(df_gpu.head_dim));
                kernel_dflash_attn_f32(
                    static_cast<const float*>(df_gpu.q_out_dev.data()),
                    static_cast<const float*>(L.k_ring_dev->data()),
                    static_cast<const float*>(L.v_ring_dev->data()),
                    static_cast<const float*>(df_gpu.kb_out_dev.data()),
                    static_cast<const float*>(df_gpu.vb_out_dev.data()),
                    static_cast<float*>(df_gpu.attn_out_dev.data()),
                    anchor_pos, B, df_gpu.n_heads, df_gpu.n_kv,
                    df_gpu.sliding_window, df_gpu.ring_cap, attn_scale, apos_dev, is_gl);
                kernel_cast_f32_to_f16(static_cast<const float*>(df_gpu.attn_out_dev.data()),
                                       static_cast<std::uint16_t*>(df_gpu.norm_f16_dev.data()), Bz * Q);
                df_linear(static_cast<const std::uint16_t*>(df_gpu.norm_f16_dev.data()),
                          L.w_o, static_cast<float*>(df_gpu.d_o_dev.data()), Bz);
                if (is_gl) {
                    kernel_dflash_gconv_f32(static_cast<const float*>(df_gpu.d_o_dev.data()),
                                            static_cast<const float*>(df_gpu.d_dev.data()),
                                            static_cast<const float*>(L.a_conv_base_dev->data()),
                                            h_in_ptr,
                                            static_cast<const float*>(L.ffn_norm_dev->data()),
                                            static_cast<float*>(df_gpu.norm2_dev.data()),
                                            h_out_ptr,
                                            B, df_gpu.hidden, df_gpu.conv_group, 1, df_gpu.rms_eps);
                } else {
                    kernel_dflash_gconv_f32(static_cast<const float*>(df_gpu.d_o_dev.data()),
                                            static_cast<const float*>(df_gpu.d_dev.data()),
                                            static_cast<const float*>(L.a_conv_base_dev->data()),
                                            static_cast<const float*>(df_gpu.h_dev.data()),
                                            static_cast<const float*>(L.ffn_norm_dev->data()),
                                            static_cast<float*>(df_gpu.norm2_dev.data()),
                                            static_cast<float*>(df_gpu.hh_dev.data()),
                                            B, df_gpu.hidden, df_gpu.conv_group, 1, df_gpu.rms_eps);
                }
                kernel_cast_f32_to_f16(static_cast<const float*>(df_gpu.norm2_dev.data()),
                                       static_cast<std::uint16_t*>(df_gpu.norm_f16_dev.data()), Bz * H);
                if (is_gl && L.w_fconv_f16) {
                    kernel_linear_xmx_f16_f32(static_cast<const std::uint16_t*>(df_gpu.norm_f16_dev.data()),
                                              static_cast<const std::uint16_t*>(L.w_fconv_f16->data()),
                                              nullptr, static_cast<float*>(df_gpu.d_dev.data()),
                                              Bz, H, 4u * static_cast<std::size_t>(df_gpu.hidden / df_gpu.conv_group));
                } else {
                    df_linear(static_cast<const std::uint16_t*>(df_gpu.norm_f16_dev.data()),
                              L.w_fconv, static_cast<float*>(df_gpu.d_dev.data()), Bz);
                }
                kernel_dflash_gconv_f32(static_cast<const float*>(df_gpu.norm2_dev.data()),
                                        static_cast<const float*>(df_gpu.d_dev.data()),
                                        static_cast<const float*>(L.f_conv_base_dev->data()),
                                        nullptr, nullptr, nullptr,
                                        static_cast<float*>(df_gpu.conv_out_dev.data()),
                                        B, df_gpu.hidden, df_gpu.conv_group, 0, df_gpu.rms_eps);
                kernel_cast_f32_to_f16(static_cast<const float*>(df_gpu.conv_out_dev.data()),
                                       static_cast<std::uint16_t*>(df_gpu.norm_f16_dev.data()), Bz * H);
                df_linear(static_cast<const std::uint16_t*>(df_gpu.norm_f16_dev.data()),
                          L.w_gate, static_cast<float*>(df_gpu.mlp_gate_dev.data()), Bz);
                df_linear(static_cast<const std::uint16_t*>(df_gpu.norm_f16_dev.data()),
                          L.w_up, static_cast<float*>(df_gpu.mlp_up_dev.data()), Bz);
                kernel_swiglu_f32_to_f16(static_cast<const float*>(df_gpu.mlp_gate_dev.data()),
                                         static_cast<const float*>(df_gpu.mlp_up_dev.data()),
                                         static_cast<std::uint16_t*>(df_gpu.mlp_act16_dev.data()), Bz * I);
                df_linear(static_cast<const std::uint16_t*>(df_gpu.mlp_act16_dev.data()),
                          L.w_down, static_cast<float*>(df_gpu.d_o_dev.data()), Bz);
                if (is_gl) {
                    kernel_dflash_gconv_f32(static_cast<const float*>(df_gpu.d_o_dev.data()),
                                            static_cast<const float*>(df_gpu.d_dev.data()),
                                            static_cast<const float*>(L.f_conv_base_dev->data()),
                                            h_out_ptr,
                                            nullptr, nullptr,
                                            h_out_ptr,
                                            B, df_gpu.hidden, df_gpu.conv_group, 1, df_gpu.rms_eps,
                                            h_in_ptr,
                                            static_cast<const float*>(L.inj_gate_dev->data()));
                } else {
                    kernel_dflash_gconv_f32(static_cast<const float*>(df_gpu.d_o_dev.data()),
                                            static_cast<const float*>(df_gpu.d_dev.data()),
                                            static_cast<const float*>(L.f_conv_base_dev->data()),
                                            static_cast<const float*>(df_gpu.hh_dev.data()),
                                            nullptr, nullptr,
                                            static_cast<float*>(df_gpu.h_dev.data()),
                                            B, df_gpu.hidden, df_gpu.conv_group, 1, df_gpu.rms_eps);
                }
            }
            const float* h_final = is_gl
                ? static_cast<const float*>(((df_gpu.n_layers & 1) ? df_gpu.h_alt_dev : df_gpu.h_dev).data())
                : static_cast<const float*>(df_gpu.h_dev.data());
            kernel_rms_norm_f32(h_final,
                                static_cast<float*>(df_gpu.hh_dev.data()),
                                static_cast<const float*>(df_gpu.out_norm_dev->data()), Bz, H, df_gpu.rms_eps);
            q.memcpy(df_gpu.h_fin_dev.data(),
                     static_cast<const float*>(df_gpu.hh_dev.data()) + H,
                     static_cast<std::size_t>(K) * H * sizeof(float));
            kernel_cast_f32_to_f16(static_cast<const float*>(df_gpu.h_fin_dev.data()),
                                   static_cast<std::uint16_t*>(df_gpu.h_norm16_dev.data()),
                                   static_cast<std::size_t>(K) * H);
            if (is_gl) {
                const std::size_t cv = static_cast<std::size_t>(df_gpu.compact_vocab_size);
                df_linear(static_cast<const std::uint16_t*>(df_gpu.h_norm16_dev.data()),
                          df_gpu.compact_lm_w, static_cast<float*>(df_gpu.logits_dev.data()),
                          static_cast<std::size_t>(K));
                kernel_dflash_top64_f32(static_cast<const float*>(df_gpu.logits_dev.data()),
                                        static_cast<float*>(df_gpu.top64_val_dev.data()),
                                        static_cast<std::int32_t*>(df_gpu.top64_idx_dev.data()),
                                        K, cv);
                if (df_gpu.w_sel_h_f16) {
                    kernel_linear_xmx_f16_f32(static_cast<const std::uint16_t*>(df_gpu.h_norm16_dev.data()),
                                              static_cast<const std::uint16_t*>(df_gpu.w_sel_h_f16->data()),
                                              nullptr, static_cast<float*>(df_gpu.sel_hproj_dev.data()),
                                              static_cast<std::size_t>(K), H,
                                              static_cast<std::size_t>(df_gpu.selector_rank));
                } else {
                    df_linear(static_cast<const std::uint16_t*>(df_gpu.h_norm16_dev.data()),
                              df_gpu.w_sel_h, static_cast<float*>(df_gpu.sel_hproj_dev.data()),
                              static_cast<std::size_t>(K));
                }
                q.memcpy(df_gpu.p_top64_val.data(), df_gpu.top64_val_dev.data(),
                         static_cast<std::size_t>(K) * 64u * sizeof(float));
                q.memcpy(df_gpu.p_top64_idx.data(), df_gpu.top64_idx_dev.data(),
                         static_cast<std::size_t>(K) * 64u * sizeof(std::int32_t));
                q.memcpy(df_gpu.p_sel_hproj.data(), df_gpu.sel_hproj_dev.data(),
                         static_cast<std::size_t>(K) * static_cast<std::size_t>(df_gpu.selector_rank) * sizeof(float));
            } else {
                df_linear(static_cast<const std::uint16_t*>(df_gpu.h_norm16_dev.data()),
                          *lm_w, static_cast<float*>(df_gpu.logits_dev.data()),
                          static_cast<std::size_t>(K));
                kernel_dflash_top16_f32(static_cast<const float*>(df_gpu.logits_dev.data()),
                                        static_cast<float*>(df_gpu.top16_val_dev.data()),
                                        static_cast<std::int32_t*>(df_gpu.top16_idx_dev.data()),
                                        K, vocab);
                df_linear(static_cast<const std::uint16_t*>(df_gpu.h_norm16_dev.data()),
                          df_gpu.w_sel_h, static_cast<float*>(df_gpu.sel_hproj_dev.data()),
                          static_cast<std::size_t>(K));
                q.memcpy(df_gpu.p_top16_val.data(), df_gpu.top16_val_dev.data(),
                         static_cast<std::size_t>(K) * 16 * sizeof(float));
                q.memcpy(df_gpu.p_top16_idx.data(), df_gpu.top16_idx_dev.data(),
                         static_cast<std::size_t>(K) * 16 * sizeof(std::int32_t));
                q.memcpy(df_gpu.p_sel_hproj.data(), df_gpu.sel_hproj_dev.data(),
                         static_cast<std::size_t>(K) * static_cast<std::size_t>(df_gpu.selector_rank) * sizeof(float));
            }
        };

        bool ran_graph = false;
        if (use_command_graph) {
            void* cur_scratch = get_sycl_scratch(1);
            auto& slot = df_draft_graphs_[B];
            if (!slot.valid || slot.vocab != static_cast<int>(vocab) ||
                slot.use_w4a8 != df_gpu.use_w4a8 || slot.is_glimpse != df_gpu.is_glimpse ||
                slot.scratch_ptr != cur_scratch) {
                try {
                    q.wait();
                    namespace syclexp = sycl::ext::oneapi::experimental;
                    syclexp::command_graph<syclexp::graph_state::modifiable> g(
                        q.get_context(), q.get_device(),
                        sycl::property_list{syclexp::property::graph::assume_buffer_outlives_graph{}});
                    g.begin_recording(q);
                    enqueue_draft_body(true);
                    g.end_recording();
                    slot.exec.emplace(g.finalize());
                    slot.vocab = static_cast<int>(vocab);
                    slot.use_w4a8 = df_gpu.use_w4a8;
                    slot.is_glimpse = df_gpu.is_glimpse;
                    slot.scratch_ptr = cur_scratch;
                    slot.valid = true;
                } catch (const std::exception& e) {
                    if (verbose) {
                        std::cerr << "Qwen4GpuBackend: DFlash draft graph capture failed (B=" << B
                                  << "): " << e.what() << "; using eager draft.\n";
                    }
                    slot.valid = false;
                    slot.exec.reset();
                }
            }
            if (slot.valid && slot.exec.has_value()) {
                q.ext_oneapi_graph(*slot.exec).wait();
                ran_graph = true;
            }
        }
        if (!ran_graph) {
            enqueue_draft_body(false);
            q.wait();
        }

        // Host selector / AR32 decoding
        if (df_gpu.is_glimpse) {
            const int R = df_gpu.selector_rank;
            const int TK = 64;
            const int cv = df_gpu.compact_vocab_size;
            const float eff_top_p = (top_p > 0.0f && top_p < 1.0f)
                ? std::min(top_p, df_gpu.proposal_top_p) : df_gpu.proposal_top_p;
            xedraft_ar32_warm_start(df_gpu.ar32_w, df_gpu.ar32_ws, K,
                                    df_gpu.xe_hash_hist.recent(1),
                                    df_gpu.xe_hash_hist.recent(0));
            std::int32_t pending[16];
            pending[0] = anchor_tok;
            int local_ids[64];
            float sel_scores[64];
            int order[64];
            float probs[64];
            out_drafts.reserve(static_cast<std::size_t>(K));
            if (out_q_sparse) out_q_sparse->reserve(static_cast<std::size_t>(K));
            std::mt19937_64 df_rng(seed);
            std::uniform_real_distribution<double> df_u01(0.0, 1.0);
            for (int step = 0; step < K; ++step) {
                const float* raw_vals = df_gpu.p_top64_val.data() + static_cast<std::size_t>(step) * 64u;
                const std::int32_t* raw_ids = df_gpu.p_top64_idx.data() + static_cast<std::size_t>(step) * 64u;
                const float* hproj = df_gpu.p_sel_hproj.data() + static_cast<std::size_t>(step) * static_cast<std::size_t>(R);
                for (int ci = 0; ci < TK; ++ci) {
                    const std::int32_t cid = raw_ids[ci];
                    local_ids[ci] = (cid >= 0 && cid < cv)
                        ? df_gpu.compact_vocab_map[static_cast<std::size_t>(cid)] : -1;
                }
                for (int r = 0; r < R; ++r) {
                    df_gpu.tmp_hproj_bf16[static_cast<std::size_t>(r)] = dspine_f32_to_bf16(hproj[r]);
                }
                int copy_len = 0;
                const int copy_tok = df_gpu.xe_hash_hist.match_next(
                    pending, 1 + step, std::max(3, df_gpu.min_hint_match), copy_len);
                (void)xedraft_ar32_step(df_gpu.ar32_w, df_gpu.ar32_ws, step, pending[step],
                                        df_gpu.tmp_hproj_bf16.data(), local_ids, raw_vals, TK,
                                        copy_tok, copy_len, df_gpu.copy_inject_min_len, sel_scores);
                int best_ci = 0;
                float best_s = -std::numeric_limits<float>::infinity();
                for (int ci = 0; ci < TK; ++ci) {
                    if (local_ids[ci] >= 0 && sel_scores[ci] > best_s) {
                        best_s = sel_scores[ci];
                        best_ci = ci;
                    }
                }
                int picked_ci = best_ci;
                if (temperature > 0.0f && std::isfinite(best_s)) {
                    int n_ord = 0;
                    for (int ci = 0; ci < TK; ++ci) {
                        if (local_ids[ci] >= 0 && std::isfinite(sel_scores[ci])) order[n_ord++] = ci;
                    }
                    std::sort(order, order + n_ord, [&](int a, int b) { return sel_scores[a] > sel_scores[b]; });
                    if (top_k > 0 && top_k < n_ord) n_ord = top_k;
                    const float inv_t = 1.0f / temperature;
                    const float max_s = (n_ord > 0) ? sel_scores[order[0]] : 0.0f;
                    double sum_e = 0.0;
                    for (int oi = 0; oi < n_ord; ++oi) {
                        const int ci = order[oi];
                        const double ev = std::exp(static_cast<double>(sel_scores[ci] - max_s) * static_cast<double>(inv_t));
                        probs[ci] = static_cast<float>(ev);
                        sum_e += ev;
                    }
                    if (sum_e > 0.0 && n_ord > 0) {
                        const float inv_s = static_cast<float>(1.0 / sum_e);
                        for (int oi = 0; oi < n_ord; ++oi) probs[order[oi]] *= inv_s;
                        if (eff_top_p > 0.0f && eff_top_p < 1.0f) {
                            double cum = 0.0;
                            int keep_n = n_ord;
                            for (int oi = 0; oi < n_ord; ++oi) {
                                cum += static_cast<double>(probs[order[oi]]);
                                if (cum >= static_cast<double>(eff_top_p)) { keep_n = oi + 1; break; }
                            }
                            n_ord = keep_n;
                            double re_sum = 0.0;
                            for (int oi = 0; oi < n_ord; ++oi) re_sum += static_cast<double>(probs[order[oi]]);
                            if (re_sum > 0.0) {
                                const float inv_r = static_cast<float>(1.0 / re_sum);
                                for (int oi = 0; oi < n_ord; ++oi) probs[order[oi]] *= inv_r;
                            }
                        }
                        const double u = df_u01(df_rng);
                        double cdf = 0.0;
                        picked_ci = order[n_ord - 1];
                        for (int oi = 0; oi < n_ord; ++oi) {
                            cdf += static_cast<double>(probs[order[oi]]);
                            if (u < cdf) { picked_ci = order[oi]; break; }
                        }
                        if (out_q_sparse) {
                            std::vector<std::pair<std::int32_t, float>> sp;
                            sp.reserve(static_cast<std::size_t>(n_ord));
                            for (int oi = 0; oi < n_ord; ++oi) {
                                const int ci = order[oi];
                                if (probs[ci] > 0.0f) sp.emplace_back(local_ids[ci], probs[ci]);
                            }
                            out_q_sparse->push_back(std::move(sp));
                        }
                    } else if (out_q_sparse) {
                        out_q_sparse->push_back({{local_ids[picked_ci], 1.0f}});
                    }
                } else if (out_q_sparse) {
                    out_q_sparse->push_back({{local_ids[picked_ci], 1.0f}});
                }
                const std::int32_t picked = local_ids[picked_ci];
                out_drafts.push_back(picked);
                pending[1 + step] = picked;
            }
            return !out_drafts.empty();
        }
        const int R = df_gpu.selector_rank;
        const int TK = df_gpu.selector_top_k;
        auto& pred_row = df_gpu.tmp_pred_row;
        auto& succ_row = df_gpu.tmp_succ_row;
        auto& cond = df_gpu.tmp_cond;
        std::int32_t predecessor = anchor_tok;
        out_drafts.reserve(static_cast<std::size_t>(K));
        if (out_q_sparse) out_q_sparse->reserve(static_cast<std::size_t>(K));
        std::vector<float> scores(static_cast<std::size_t>(TK));
        std::vector<int> order(static_cast<std::size_t>(TK));
        std::vector<float> probs(static_cast<std::size_t>(TK));
        std::mt19937_64 df_rng(seed);
        std::uniform_real_distribution<double> df_u01(0.0, 1.0);
        for (int step = 0; step < K; ++step) {
            const float* unary = df_gpu.p_top16_val.data() + static_cast<std::size_t>(step) * 16u;
            const std::int32_t* cand = df_gpu.p_top16_idx.data() + static_cast<std::size_t>(step) * 16u;
            const float* hproj = df_gpu.p_sel_hproj.data() + static_cast<std::size_t>(step) * static_cast<std::size_t>(R);
            if (predecessor < 0 || static_cast<std::size_t>(predecessor) >= vocab) predecessor = 0;
            decode_mxfp4_row_f32(df_gpu.pred_raw + static_cast<std::size_t>(predecessor) * df_gpu.pred_row_bytes, R, pred_row);
            cond.resize(static_cast<std::size_t>(R));
            for (int r = 0; r < R; ++r) cond[static_cast<std::size_t>(r)] = pred_row[static_cast<std::size_t>(r)] * hproj[r];
            int best_idx = 0;
            float best_score = -std::numeric_limits<float>::infinity();
            for (int ci = 0; ci < TK; ++ci) {
                const std::int32_t cid = cand[ci];
                if (cid < 0 || static_cast<std::size_t>(cid) >= vocab) {
                    scores[static_cast<std::size_t>(ci)] = -std::numeric_limits<float>::infinity();
                    continue;
                }
                decode_mxfp4_row_f32(df_gpu.succ_raw + static_cast<std::size_t>(cid) * df_gpu.succ_row_bytes, R, succ_row);
                float edge = 0.0f;
                for (int r = 0; r < R; ++r) edge += cond[static_cast<std::size_t>(r)] * succ_row[static_cast<std::size_t>(r)];
                const float sc = unary[ci] + edge;
                scores[static_cast<std::size_t>(ci)] = sc;
                if (sc > best_score) { best_score = sc; best_idx = ci; }
            }
            int picked_ci = best_idx;
            if (temperature > 0.0f && std::isfinite(best_score)) {
                const float inv_t = 1.0f / temperature;
                order.clear();
                for (int ci = 0; ci < TK; ++ci) {
                    if (std::isfinite(scores[static_cast<std::size_t>(ci)])) order.push_back(ci);
                }
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    return scores[static_cast<std::size_t>(a)] > scores[static_cast<std::size_t>(b)];
                });
                if (top_k > 0 && static_cast<std::size_t>(top_k) < order.size()) {
                    order.resize(static_cast<std::size_t>(top_k));
                }
                double sum_e = 0.0;
                probs.assign(static_cast<std::size_t>(TK), 0.0f);
                const float max_s = order.empty() ? 0.0f : scores[static_cast<std::size_t>(order[0])];
                for (int ci : order) {
                    const double ev = std::exp(static_cast<double>(scores[static_cast<std::size_t>(ci)] - max_s) *
                                               static_cast<double>(inv_t));
                    probs[static_cast<std::size_t>(ci)] = static_cast<float>(ev);
                    sum_e += ev;
                }
                if (sum_e > 0.0) {
                    const float inv_sum = static_cast<float>(1.0 / sum_e);
                    for (int ci : order) probs[static_cast<std::size_t>(ci)] *= inv_sum;
                    if (top_p > 0.0f && top_p < 1.0f) {
                        double cum = 0.0;
                        std::size_t keep_n = order.size();
                        for (std::size_t oi = 0; oi < order.size(); ++oi) {
                            cum += static_cast<double>(probs[static_cast<std::size_t>(order[oi])]);
                            if (cum >= static_cast<double>(top_p)) {
                                keep_n = oi + 1;
                                break;
                            }
                        }
                        for (std::size_t oi = keep_n; oi < order.size(); ++oi) {
                            probs[static_cast<std::size_t>(order[oi])] = 0.0f;
                        }
                        order.resize(keep_n);
                        double re_sum = 0.0;
                        for (int ci : order) re_sum += static_cast<double>(probs[static_cast<std::size_t>(ci)]);
                        if (re_sum > 0.0) {
                            const float inv_r = static_cast<float>(1.0 / re_sum);
                            for (int ci : order) probs[static_cast<std::size_t>(ci)] *= inv_r;
                        }
                    }
                    const double u = df_u01(df_rng);
                    double cdf = 0.0;
                    picked_ci = order.back();
                    for (int ci : order) {
                        cdf += static_cast<double>(probs[static_cast<std::size_t>(ci)]);
                        if (u < cdf) { picked_ci = ci; break; }
                    }
                    if (out_q_sparse) {
                        std::vector<std::pair<std::int32_t, float>> sp;
                        sp.reserve(order.size());
                        for (int ci : order) {
                            const float pv = probs[static_cast<std::size_t>(ci)];
                            if (pv > 0.0f) sp.emplace_back(cand[ci], pv);
                        }
                        out_q_sparse->push_back(std::move(sp));
                    }
                } else if (out_q_sparse) {
                    out_q_sparse->push_back({{cand[picked_ci], 1.0f}});
                }
            } else if (out_q_sparse) {
                out_q_sparse->push_back({{cand[picked_ci], 1.0f}});
            }
            const std::int32_t picked = cand[picked_ci];
            out_drafts.push_back(picked);
            predecessor = picked;
        }
#ifdef BATTLEMAGE_DEBUG_TRACE
        const char* dbg_env = bm_getenv_cstr("BATTLEMAGE_DFLASH_DEBUG");
        if (dbg_env && dbg_env[0] == '1') {
            std::fprintf(stderr, "[df-debug] anchor_pos=%d anchor_tok=%d drafts=", anchor_pos, anchor_tok);
            for (int i = 0; i < static_cast<int>(out_drafts.size()); ++i) std::fprintf(stderr, "%d ", out_drafts[i]);
            std::fprintf(stderr, " top0=");
            for (int i = 0; i < 5; ++i) std::fprintf(stderr, "(%d:%.2f) ", df_gpu.p_top16_idx[static_cast<std::size_t>(i)], df_gpu.p_top16_val[static_cast<std::size_t>(i)]);
            std::fprintf(stderr, "\n");
        }
#endif
        return !out_drafts.empty();
    }

    void df_reset_state() {
        if (!df_gpu.ready) return;
        auto& q = get_sycl_queue();
        for (auto& L : df_gpu.layers) {
            if (L.k_ring_dev && L.k_ring_dev->size() > 0) q.memset(L.k_ring_dev->data(), 0, L.k_ring_dev->size());
            if (L.v_ring_dev && L.v_ring_dev->size() > 0) q.memset(L.v_ring_dev->data(), 0, L.v_ring_dev->size());
        }
        if (df_gpu.decode_fc_acc_dev.size() > 0) {
            q.memset(df_gpu.decode_fc_acc_dev.data(), 0, df_gpu.decode_fc_acc_dev.size());
        }
        df_gpu.tap_capture_decode = false;
        if (df_gpu.is_glimpse) df_gpu.xe_hash_hist.reset();
        q.wait();
    }

    void df_accum_tap_acc(float* acc_dev, const float* mixed_f32, int M, int /*hc*/, int /*embd*/, int slot) {
        if (!df_gpu.ready || slot < 0 || slot >= static_cast<int>(df_gpu.w_fc_taps.size())) return;
        const std::size_t H = static_cast<std::size_t>(df_gpu.hidden);
        const std::size_t mz = static_cast<std::size_t>(M);
        if (df_gpu.norm_f16_dev.size() < mz * H * sizeof(std::uint16_t)) {
            get_sycl_queue().wait();
            df_gpu.norm_f16_dev = Buffer(std::max<std::size_t>(1024u, mz) * H * sizeof(std::uint16_t));
        }
        kernel_cast_f32_to_f16(mixed_f32,
                               static_cast<std::uint16_t*>(df_gpu.norm_f16_dev.data()), mz * H);
        const ResidentW& wt = df_gpu.w_fc_taps[static_cast<std::size_t>(slot)];
        kernel_linear_q4_f16_f32(static_cast<const std::uint16_t*>(df_gpu.norm_f16_dev.data()),
                                 static_cast<const std::uint32_t*>(wt.packed.data()),
                                 static_cast<const std::uint16_t*>(wt.scales.data()),
                                 nullptr, static_cast<float*>(df_gpu.df_tap_out_dev.data()),
                                 mz, H, H);
        kernel_add_f32(acc_dev, static_cast<const float*>(df_gpu.df_tap_out_dev.data()), mz * H);
    }
    // Accumulate target layer tap for single-token decode into decode_fc_acc_dev.
    void df_decode_layer_tap(int il, bool has_mixed_dev, int hc, int embd) {
        if (!df_gpu.ready || il < 0 || il >= static_cast<int>(df_gpu.target_slot_of_layer.size())) return;
        const int slot = df_gpu.target_slot_of_layer[static_cast<std::size_t>(il)];
        if (slot < 0) return;
        if (!has_mixed_dev) return;
        df_accum_tap_acc(static_cast<float*>(df_gpu.decode_fc_acc_dev.data()),
                         static_cast<const float*>(hc_mixed.data()), 1, hc, embd, slot);
    }
    void df_finish_decode_token(int pos) {
        if (!df_gpu.ready || pos < 0) return;
        const std::size_t H = static_cast<std::size_t>(df_gpu.hidden);
        df_ingest_fc_rows(static_cast<const float*>(df_gpu.decode_fc_acc_dev.data()), pos, 1, nullptr);
        kernel_zero_f32(static_cast<float*>(df_gpu.decode_fc_acc_dev.data()), H);
    }

    void clear_mtp_state() {
        mtp_kv_len_ = 0;
        mtp_slot_table_dirty_ = true;
    }

    const ResidentW* mtp_w(const std::string& suffix) const {
        const std::string full = "blk." + std::to_string(mtp_layer_idx_) + "." + suffix;
        auto it = mtp_resident_.find(full);
        return it == mtp_resident_.end() ? nullptr : &it->second;
    }

    const float* mtp_norm_ptr(const std::string& suffix, std::size_t expected_elems) {
        const std::string full = "blk." + std::to_string(mtp_layer_idx_) + "." + suffix;
        auto it = mtp_norms_dev_.find(full);
        if (it != mtp_norms_dev_.end() && it->second && it->second->size() >= expected_elems * sizeof(float)) {
            return static_cast<const float*>(it->second->data());
        }
        std::vector<float> v;
        if (!load_model_f32_vec(full, v) || v.size() < expected_elems) return nullptr;
        auto buf = std::make_unique<Buffer>(expected_elems * sizeof(float));
        buf->host_to_device(v.data(), expected_elems * sizeof(float));
        const float* ptr = static_cast<const float*>(buf->data());
        mtp_norms_dev_[full] = std::move(buf);
        return ptr;
    }

    void ensure_mtp_h_buffers(int hc, int embd) {
        const std::size_t hc_dim = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
        if (mtp_pending_h_dev_.size() < hc_dim * sizeof(float)) {
            mtp_pending_h_dev_ = Buffer(hc_dim * sizeof(float));
            get_sycl_queue().memset(mtp_pending_h_dev_.data(), 0, hc_dim * sizeof(float)).wait();
        }
        if (mtp_last_h_dev_.size() < hc_dim * sizeof(float)) {
            mtp_last_h_dev_ = Buffer(hc_dim * sizeof(float));
            get_sycl_queue().memset(mtp_last_h_dev_.data(), 0, hc_dim * sizeof(float)).wait();
        }
        if (mtp_h_ring_dev_.size() < 64u * hc_dim * sizeof(float)) {
            mtp_h_ring_dev_ = Buffer(64u * hc_dim * sizeof(float));
            get_sycl_queue().memset(mtp_h_ring_dev_.data(), 0, 64u * hc_dim * sizeof(float)).wait();
        }
    }

    void ensure_mtp_kv(std::size_t total_tok, int n_kv, int hd, int idx_dim, int kpool, bool do_idx) {
        if (mtp_qsa_.kv_cap_tok >= total_tok) return;
        auto& q = get_sycl_queue();
        const std::size_t kv_dim = static_cast<std::size_t>(n_kv) * static_cast<std::size_t>(hd);
        const std::size_t kp_sz = static_cast<std::size_t>(std::max(kpool, 1));
        std::size_t cap = std::max<std::size_t>(512, mtp_qsa_.kv_cap_tok);
        if (mtp_qsa_.kv_cap_tok == 0 && target_ctx_hint >= 16384u &&
            target_ctx_hint >= total_tok && target_ctx_hint <= 131072u) {
            cap = target_ctx_hint;
        }
        while (cap < total_tok) cap += std::max<std::size_t>(512, cap / 2);
        cap = (cap + 511u) & ~std::size_t(511u);
        const std::size_t need_blk = (cap / kp_sz) + 32;
        const std::size_t ring_tok = ((std::max<std::size_t>(1024u, 512u + kp_sz) + kp_sz - 1u) / kp_sz) * kp_sz;
        if (!mtp_qsa_.idx_raw || mtp_qsa_.idx_raw_cap_tok < ring_tok) {
            mtp_qsa_.idx_raw = std::make_unique<Buffer>(
                ring_tok * static_cast<std::size_t>(std::max(idx_dim, 1)) * sizeof(float));
            mtp_qsa_.idx_raw_cap_tok = ring_tok;
        }
        auto new_pool = std::make_unique<Buffer>(
            need_blk * static_cast<std::size_t>(std::max(idx_dim, 1)) * sizeof(float));
        if (mtp_qsa_.idx_pool && mtp_qsa_.idx_pool_cap_blk > 0 && mtp_kv_len_ > 0) {
            const std::size_t cp_blk = std::min<std::size_t>(
                static_cast<std::size_t>(mtp_kv_len_) / kp_sz, mtp_qsa_.idx_pool_cap_blk);
            if (cp_blk > 0) {
                q.memcpy(new_pool->data(), mtp_qsa_.idx_pool->data(),
                         cp_blk * static_cast<std::size_t>(std::max(idx_dim, 1)) * sizeof(float));
            }
        }
        const std::size_t ng = (static_cast<std::size_t>(hd) + 63u) / 64u;
        const std::size_t sc_pt = static_cast<std::size_t>(std::max(n_kv, 1)) * std::max<std::size_t>(ng, 1);
        std::unique_ptr<Buffer> new_k, new_v, new_kc, new_vc, new_ks, new_vs;
        if (qsa_kv_q8) {
            new_kc = std::make_unique<Buffer>(cap * kv_dim * sizeof(std::int8_t));
            new_vc = std::make_unique<Buffer>(cap * kv_dim * sizeof(std::int8_t));
            new_ks = std::make_unique<Buffer>(cap * sc_pt * sizeof(std::uint16_t));
            new_vs = std::make_unique<Buffer>(cap * sc_pt * sizeof(std::uint16_t));
            if (mtp_qsa_.k_code && mtp_qsa_.v_code && mtp_qsa_.kv_cap_tok > 0 && mtp_kv_len_ > 0) {
                const std::size_t ct = std::min<std::size_t>(
                    static_cast<std::size_t>(mtp_kv_len_), mtp_qsa_.kv_cap_tok);
                q.memcpy(new_kc->data(), mtp_qsa_.k_code->data(), ct * kv_dim);
                q.memcpy(new_vc->data(), mtp_qsa_.v_code->data(), ct * kv_dim);
                if (mtp_qsa_.k_scale && mtp_qsa_.v_scale) {
                    q.memcpy(new_ks->data(), mtp_qsa_.k_scale->data(), ct * sc_pt * 2);
                    q.memcpy(new_vs->data(), mtp_qsa_.v_scale->data(), ct * sc_pt * 2);
                }
            }
        } else {
            new_k = std::make_unique<Buffer>(cap * kv_dim * sizeof(float));
            new_v = std::make_unique<Buffer>(cap * kv_dim * sizeof(float));
            if (mtp_qsa_.k_cache && mtp_qsa_.v_cache && mtp_qsa_.kv_cap_tok > 0 && mtp_kv_len_ > 0) {
                const std::size_t cp = std::min<std::size_t>(
                    static_cast<std::size_t>(mtp_kv_len_), mtp_qsa_.kv_cap_tok) * kv_dim * sizeof(float);
                q.memcpy(new_k->data(), mtp_qsa_.k_cache->data(), cp);
                q.memcpy(new_v->data(), mtp_qsa_.v_cache->data(), cp);
            }
        }
        q.wait();
        mtp_qsa_.idx_pool = std::move(new_pool);
        mtp_qsa_.idx_pool_cap_blk = need_blk;
        mtp_qsa_.k_cache = std::move(new_k);
        mtp_qsa_.v_cache = std::move(new_v);
        mtp_qsa_.k_code = std::move(new_kc);
        mtp_qsa_.v_code = std::move(new_vc);
        mtp_qsa_.k_scale = std::move(new_ks);
        mtp_qsa_.v_scale = std::move(new_vs);
        mtp_qsa_.kv_cap_tok = cap;
        mtp_qsa_.keep_mask_dev = Buffer(cap);
        mtp_qsa_.mask_cap = cap;
        if (do_idx && (!mtp_qsa_.idx_scores || mtp_qsa_.idx_scores_cap < need_blk)) {
            mtp_qsa_.idx_scores = std::make_unique<Buffer>(need_blk * sizeof(float));
            mtp_qsa_.idx_scores_cap = need_blk;
        }
    }

    bool load_or_build_mtp_residents(const std::vector<std::string>& valid_names) {
        if (valid_names.empty()) return false;
        auto& q = get_sycl_queue();
        if (bmg_cache_enabled && !mtp_res_cache_path_.empty()) {
            LargeBinaryFile rf;
            if (rf.open_read(mtp_res_cache_path_)) {
                const std::uint64_t fsz = rf.size();
                ResidentCacheHeader hdr{};
                if (fsz >= sizeof(hdr) && rf.read_at(0, &hdr, sizeof(hdr)) &&
                    std::memcmp(hdr.magic, "BMGR0001", 8) == 0 &&
                    hdr.fingerprint == model_fingerprint &&
                    hdr.count == static_cast<std::uint32_t>(valid_names.size()) &&
                    fsz == sizeof(hdr) + hdr.total_payload_bytes) {
                    std::uint64_t off = sizeof(hdr);
                    bool ok = true;
                    for (std::uint32_t i = 0; i < hdr.count; ++i) {
                        std::uint32_t nlen = 0;
                        if (off + 4 > fsz || !rf.read_at(off, &nlen, 4) || nlen == 0 || nlen > 512) { ok = false; break; }
                        off += 4;
                        std::string tname(nlen, '\0');
                        if (off + nlen + 32 > fsz || !rf.read_at(off, tname.data(), nlen)) { ok = false; break; }
                        off += nlen;
                        if (tname != valid_names[i]) { ok = false; break; }
                        std::uint64_t meta[4] = {};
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
                        rw.rows = rows; rw.cols = cols;
                        rw.packed = Buffer(pbytes);
                        q.memcpy(rw.packed.data(), io_stage.data(), pbytes).wait();
                        if (!rf.read_at(off, io_stage.data(), sbytes)) { ok = false; break; }
                        off += sbytes;
                        rw.scales = Buffer(sbytes);
                        q.memcpy(rw.scales.data(), io_stage.data(), sbytes).wait();
                        mtp_resident_.emplace(std::move(tname), std::move(rw));
                    }
                    if (ok && off == fsz) {
                        if (verbose) {
                            std::cout << "Qwen4GpuBackend: loaded " << mtp_resident_.size()
                                      << " MTP resident tensors from " << mtp_res_cache_path_ << "\n";
                        }
                        return true;
                    }
                    mtp_resident_.clear();
                }
            }
        }
        const std::string tmp_path = mtp_res_cache_path_ + ".tmp";
        LargeBinaryFile wf;
        bool write_cache = bmg_cache_enabled && !mtp_res_cache_path_.empty() && wf.create_readwrite(tmp_path);
        std::uint64_t woff = sizeof(ResidentCacheHeader);
        if (write_cache) {
            ResidentCacheHeader ph{};
            std::memcpy(ph.magic, "BMGR0001", 8);
            if (!wf.write_at(0, &ph, sizeof(ph))) write_cache = false;
        }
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
                    const std::size_t gpr = cols / BMG_QUANT_GROUP;
                    packed_all.resize(rows * gpr * 4);
                    scales_all.resize(rows * gpr);
                    transcode_gguf_to_bmg_q4(ti->type, raw, rows, cols, packed_all.data(), scales_all.data());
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
            const std::size_t pbytes = packed_all.size() * 4;
            const std::size_t sbytes = scales_all.size() * 2;
            io_stage.ensure(std::max(pbytes, sbytes));
            ResidentW rw;
            rw.rows = out_rows; rw.cols = out_cols;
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
            mtp_resident_.emplace(name, std::move(rw));
            ++built_count;
        }
        if (write_cache) {
            ResidentCacheHeader hdr{};
            std::memcpy(hdr.magic, "BMGR0001", 8);
            hdr.fingerprint = model_fingerprint;
            hdr.count = built_count;
            hdr.total_payload_bytes = woff - sizeof(ResidentCacheHeader);
            if (wf.write_at(0, &hdr, sizeof(hdr))) {
                wf.flush();
                wf.close();
                std::remove(mtp_res_cache_path_.c_str());
                std::rename(tmp_path.c_str(), mtp_res_cache_path_.c_str());
            } else {
                wf.close();
                std::remove(tmp_path.c_str());
            }
        }
        if (verbose) {
            std::cout << "Qwen4GpuBackend: built " << mtp_resident_.size() << " MTP resident tensors\n";
        }
        return !mtp_resident_.empty();
    }

    bool init_mtp_block() {
        mtp_ready_ = false;
        mtp_resident_.clear();
        mtp_norms_dev_.clear();
        mtp_arena_.reset();
        mtp_gate_inp_shexp_dev_.reset();
        mtp_gate_inp_shexp_h_.clear();
        mtp_qsa_ = QsaFullState{};
        mtp_slots_ = LayerSlots{};
        mtp_src_types_ = LayerSrcTypes{};
        mtp_slot_table_dev_ = Buffer();
        mtp_slot_table_dirty_ = true;
        mtp_kv_len_ = 0;

        const bool want_load = (spec_mode_ == 1 || spec_mode_ == 3 ||
                                (bm_getenv_cstr("BATTLEMAGE_MTP_LOAD") && bm_getenv_cstr("BATTLEMAGE_MTP_LOAD")[0] == '1'));
        if (!want_load || !model) return false;
        const Qwen4Config& cfg = model->qwen4_config();
        mtp_layer_idx_ = n_layers;
        const std::string p = "blk." + std::to_string(mtp_layer_idx_) + ".";
        if (!model->has_tensor(p + "nextn.eh_proj.weight") ||
            !model->has_tensor(p + "nextn.enorm.weight") ||
            !model->has_tensor(p + "nextn.hnorm.weight") ||
            !model->has_tensor(p + "nextn.hc_head_norm.weight")) {
            if (verbose) {
                std::cout << "Qwen4GpuBackend: MTP block " << p << " not present in model; MTP disabled\n";
            }
            return false;
        }
        std::vector<std::string> names = {
            p + "hc_attn_down_inject.weight", p + "hc_attn_up.weight",
            p + "hc_ffn_down_inject.weight", p + "hc_ffn_up.weight",
            p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight", p + "attn_output.weight",
            p + "ffn_gate_inp.weight", p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight", p + "ffn_down_shexp.weight",
            p + "nextn.eh_proj.weight", p + "nextn.hc_head_down.weight", p + "nextn.hc_head_up.weight",
        };
        if (cfg.indexer_n_head > 0) {
            names.push_back(p + "indexer.k_proj.weight");
            names.push_back(p + "indexer.q_proj.weight");
        }
        std::vector<std::string> valid;
        for (const auto& n : names) {
            const TensorInfo* ti = model->get_tensor_info(n);
            if (!ti || ti->dims.size() < 2) continue;
            const std::size_t rows = static_cast<std::size_t>(ti->dims[ti->dims.size() - 2]);
            const std::size_t cols = static_cast<std::size_t>(ti->dims[ti->dims.size() - 1]);
            if (rows > 0 && cols > 0 && (cols % BMG_QUANT_GROUP) == 0) valid.push_back(n);
        }
        if (!load_or_build_mtp_residents(valid)) return false;
        if (!mtp_w("nextn.eh_proj.weight") || !mtp_w("attn_q.weight") || !mtp_w("attn_output.weight") ||
            !mtp_w("ffn_gate_inp.weight") || !mtp_w("nextn.hc_head_down.weight") || !mtp_w("nextn.hc_head_up.weight")) {
            return false;
        }
        const std::string sn = p + "ffn_gate_inp_shexp.weight";
        if (model->has_tensor(sn)) {
            std::vector<float> v;
            if (model->load_tensor_f32_rows(sn, 0, 1, v) && v.size() == static_cast<std::size_t>(cfg.embd_dim)) {
                mtp_gate_inp_shexp_dev_ = std::make_unique<Buffer>(v.size() * sizeof(float));
                mtp_gate_inp_shexp_dev_->host_to_device(v.data(), v.size() * sizeof(float));
                mtp_gate_inp_shexp_h_ = std::move(v);
            }
        }
        // Expert arena for blk.40 (BMG-Q4 LRU).
        auto align256 = [](std::size_t v) { return (v + 255u) & ~std::size_t(255u); };
        const TensorInfo* tg = model->get_tensor_info(p + "ffn_gate_exps.weight");
        const TensorInfo* tu = model->get_tensor_info(p + "ffn_up_exps.weight");
        const TensorInfo* td = model->get_tensor_info(p + "ffn_down_exps.weight");
        if (!tg || !tu || !td || tg->dims.size() < 3 || tu->dims.size() < 3 || td->dims.size() < 3) return false;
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
            packed_bytes = (rows * groups * 16 + 255u) & ~std::size_t(255u);
            scales_bytes = rows * groups * 2;
            bytes = packed_bytes + scales_bytes;
        };
        geom(tg, mtp_src_types_.g, mtp_slots_.g_rows, mtp_slots_.g_cols, mtp_src_types_.g_row_bytes,
             mtp_slots_.g_packed_bytes, mtp_slots_.g_scales_bytes, mtp_slots_.g_bytes);
        geom(tu, mtp_src_types_.u, mtp_slots_.u_rows, mtp_slots_.u_cols, mtp_src_types_.u_row_bytes,
             mtp_slots_.u_packed_bytes, mtp_slots_.u_scales_bytes, mtp_slots_.u_bytes);
        geom(td, mtp_src_types_.d, mtp_slots_.d_rows, mtp_slots_.d_cols, mtp_src_types_.d_row_bytes,
             mtp_slots_.d_packed_bytes, mtp_slots_.d_scales_bytes, mtp_slots_.d_bytes);
        mtp_src_types_.g_rows = mtp_slots_.g_rows; mtp_src_types_.g_cols = mtp_slots_.g_cols;
        mtp_src_types_.u_rows = mtp_slots_.u_rows; mtp_src_types_.u_cols = mtp_slots_.u_cols;
        mtp_src_types_.d_rows = mtp_slots_.d_rows; mtp_src_types_.d_cols = mtp_slots_.d_cols;
        mtp_slots_.g_off = 0;
        mtp_slots_.u_off = align256(mtp_slots_.g_bytes);
        mtp_slots_.d_off = mtp_slots_.u_off + align256(mtp_slots_.u_bytes);
        mtp_slots_.slot_size = align256(mtp_slots_.d_off + mtp_slots_.d_bytes);
        mtp_slots_.base_off = 0;
        mtp_slots_.n_slots = std::min<int>(n_experts, std::max<int>(8, mtp_req_slots_));
        mtp_slots_.owner.assign(static_cast<std::size_t>(mtp_slots_.n_slots), -1);
        mtp_slots_.expert_slot.assign(static_cast<std::size_t>(n_experts), -1);
        mtp_slot_tick_.assign(static_cast<std::size_t>(mtp_slots_.n_slots), 0);
        mtp_arena_ = std::make_unique<Buffer>(
            static_cast<std::size_t>(mtp_slots_.n_slots) * mtp_slots_.slot_size);
        mtp_slot_table_dev_ = Buffer(static_cast<std::size_t>(n_experts) * sizeof(std::uint32_t));
        mtp_slot_table_dirty_ = true;

        // Pre-fill blk.40 expert arena from disk cache (BMGM0001) or parallel wave transcode.
        const int n_fill = mtp_slots_.n_slots;
        const std::uint64_t total_exp_bytes = static_cast<std::uint64_t>(n_fill) * mtp_slots_.slot_size;
        struct MtpExpCacheHeader {
            char magic[8];
            std::uint64_t fingerprint;
            std::uint32_t n_slots;
            std::uint32_t pad;
            std::uint64_t slot_size;
        };
        bool loaded_cache = false;
        const auto t_mtp0 = std::chrono::high_resolution_clock::now();
        if (bmg_cache_enabled && !mtp_exp_cache_path_.empty()) {
            LargeBinaryFile rf;
            MtpExpCacheHeader hdr{};
            if (rf.open_read(mtp_exp_cache_path_) &&
                rf.size() == sizeof(hdr) + total_exp_bytes &&
                rf.read_at(0, &hdr, sizeof(hdr)) &&
                std::memcmp(hdr.magic, "BMGM0001", 8) == 0 &&
                hdr.fingerprint == model_fingerprint &&
                hdr.n_slots == static_cast<std::uint32_t>(n_fill) &&
                hdr.slot_size == mtp_slots_.slot_size) {
                const std::uint64_t chunk_bytes = 64ull << 20;
                io_stage.ensure(static_cast<std::size_t>(std::min<std::uint64_t>(chunk_bytes, total_exp_bytes)));
                std::uint64_t done = 0;
                bool ok = true;
                while (done < total_exp_bytes) {
                    const std::size_t take = static_cast<std::size_t>(std::min<std::uint64_t>(chunk_bytes, total_exp_bytes - done));
                    if (!rf.read_at(sizeof(hdr) + done, io_stage.data(), take)) { ok = false; break; }
                    get_sycl_queue().memcpy(static_cast<std::uint8_t*>(mtp_arena_->data()) + done,
                                            io_stage.data(), take).wait();
                    done += take;
                }
                if (ok) {
                    loaded_cache = true;
                }
            }
        }
        if (!loaded_cache) {
            if (!pool) pool = std::make_unique<ExpertPool>(std::max(1u, std::thread::hardware_concurrency()));
            for (int k = 0; k < 3; ++k) (void)model->tensor_raw_ptr(expert_tensor_name(mtp_layer_idx_, k), 0, 1);
            const std::string tmp_path = mtp_exp_cache_path_ + ".tmp";
            LargeBinaryFile wf;
            bool write_cache = bmg_cache_enabled && !mtp_exp_cache_path_.empty() && wf.create_readwrite(tmp_path);
            if (write_cache) {
                MtpExpCacheHeader ph{};
                std::memcpy(ph.magic, "BMGM0001", 8);
                ph.fingerprint = model_fingerprint;
                ph.n_slots = static_cast<std::uint32_t>(n_fill);
                ph.slot_size = mtp_slots_.slot_size;
                if (!wf.write_at(0, &ph, sizeof(ph))) write_cache = false;
            }
            const GGMLType tys[3] = {mtp_src_types_.g, mtp_src_types_.u, mtp_src_types_.d};
            const std::size_t rows[3] = {mtp_slots_.g_rows, mtp_slots_.u_rows, mtp_slots_.d_rows};
            const std::size_t cols[3] = {mtp_slots_.g_cols, mtp_slots_.u_cols, mtp_slots_.d_cols};
            const std::size_t rbs[3] = {mtp_src_types_.g_row_bytes, mtp_src_types_.u_row_bytes, mtp_src_types_.d_row_bytes};
            const std::size_t offs[3] = {mtp_slots_.g_off, mtp_slots_.u_off, mtp_slots_.d_off};
            const std::size_t pbs[3] = {mtp_slots_.g_packed_bytes, mtp_slots_.u_packed_bytes, mtp_slots_.d_packed_bytes};
            const std::string tnames[3] = {
                expert_tensor_name(mtp_layer_idx_, 0),
                expert_tensor_name(mtp_layer_idx_, 1),
                expert_tensor_name(mtp_layer_idx_, 2)
            };
            constexpr int WAVE = 32;
            std::vector<std::uint8_t> wave_host(static_cast<std::size_t>(WAVE) * mtp_slots_.slot_size);
            std::uint64_t woff = sizeof(MtpExpCacheHeader);
            for (int e0 = 0; e0 < n_fill; e0 += WAVE) {
                const int en = std::min(WAVE, n_fill - e0);
                std::atomic<int> fail{0};
                pool->parallel_for(static_cast<std::size_t>(en), [&](std::size_t wi) {
                    const int ex = e0 + static_cast<int>(wi);
                    std::uint8_t* dst = wave_host.data() + wi * mtp_slots_.slot_size;
                    for (int k = 0; k < 3; ++k) {
                        const std::size_t sz = rows[k] * rbs[k];
                        const std::uint8_t* raw = model->tensor_raw_ptr(
                            tnames[k], static_cast<std::uint64_t>(ex) * sz, sz);
                        if (!raw) { fail.store(1); return; }
                        transcode_gguf_to_bmg_q4(tys[k], raw, rows[k], cols[k],
                                                 reinterpret_cast<std::uint32_t*>(dst + offs[k]),
                                                 reinterpret_cast<std::uint16_t*>(dst + offs[k] + pbs[k]));
                    }
                });
                if (fail.load() != 0) {
                    if (write_cache) { wf.close(); std::remove(tmp_path.c_str()); }
                    return false;
                }
                const std::size_t wbytes = static_cast<std::size_t>(en) * mtp_slots_.slot_size;
                get_sycl_queue().memcpy(static_cast<std::uint8_t*>(mtp_arena_->data()) +
                                            static_cast<std::size_t>(e0) * mtp_slots_.slot_size,
                                        wave_host.data(), wbytes).wait();
                if (write_cache) {
                    if (!wf.write_at(woff, wave_host.data(), wbytes)) {
                        wf.close();
                        std::remove(tmp_path.c_str());
                        write_cache = false;
                    } else {
                        woff += wbytes;
                    }
                }
            }
            if (write_cache) {
                wf.flush();
                wf.close();
                std::remove(mtp_exp_cache_path_.c_str());
                std::rename(tmp_path.c_str(), mtp_exp_cache_path_.c_str());
            }
        }
        for (int s = 0; s < n_fill; ++s) {
            mtp_slots_.owner[static_cast<std::size_t>(s)] = s;
            mtp_slots_.expert_slot[static_cast<std::size_t>(s)] = s;
            mtp_slot_tick_[static_cast<std::size_t>(s)] = ++mtp_lru_tick_;
        }
        mtp_slot_table_dirty_ = true;
        flush_mtp_slot_table_if_dirty();
        const double mtp_ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t_mtp0).count();
        mtp_ready_ = true;
        if (verbose) {
            std::cout << std::fixed << std::setprecision(1)
                      << "Qwen4GpuBackend: MTP blk." << mtp_layer_idx_ << " ready ("
                      << mtp_slots_.n_slots << " Q4 slots, "
                      << (total_exp_bytes / (1024.0 * 1024.0))
                      << " MiB VRAM, " << (loaded_cache ? "cache" : "transcoded")
                      << " in " << mtp_ms << " ms)\n";
        }
        return true;
    }

    void flush_mtp_slot_table_if_dirty() {
        if (!mtp_slot_table_dirty_ || mtp_slot_table_dev_.size() == 0) return;
        std::vector<std::uint32_t> tab(static_cast<std::size_t>(n_experts), 0xFFFFFFFFu);
        for (int e = 0; e < n_experts; ++e) {
            const int sl = mtp_slots_.expert_slot[static_cast<std::size_t>(e)];
            if (sl >= 0) tab[static_cast<std::size_t>(e)] = static_cast<std::uint32_t>(sl);
        }
        mtp_slot_table_dev_.host_to_device(tab.data(), tab.size() * sizeof(std::uint32_t));
        mtp_slot_table_dirty_ = false;
    }

    bool promote_mtp_expert_sync(int ex) {
        if (!mtp_ready_ || !mtp_arena_ || ex < 0 || ex >= n_experts) return false;
        const int existing = mtp_slots_.expert_slot[static_cast<std::size_t>(ex)];
        if (existing >= 0) {
            mtp_slot_tick_[static_cast<std::size_t>(existing)] = ++mtp_lru_tick_;
            return true;
        }
        int slot = -1;
        for (int s = 0; s < mtp_slots_.n_slots; ++s) {
            if (mtp_slots_.owner[static_cast<std::size_t>(s)] < 0) { slot = s; break; }
        }
        if (slot < 0) {
            std::uint64_t best_t = UINT64_MAX;
            for (int s = 0; s < mtp_slots_.n_slots; ++s) {
                if (mtp_slot_tick_[static_cast<std::size_t>(s)] < best_t) {
                    best_t = mtp_slot_tick_[static_cast<std::size_t>(s)];
                    slot = s;
                }
            }
            const int old_e = mtp_slots_.owner[static_cast<std::size_t>(slot)];
            if (old_e >= 0) mtp_slots_.expert_slot[static_cast<std::size_t>(old_e)] = -1;
        }
        std::vector<std::uint8_t> host(mtp_slots_.slot_size, 0);
        const GGMLType tys[3] = {mtp_src_types_.g, mtp_src_types_.u, mtp_src_types_.d};
        const std::size_t rows[3] = {mtp_slots_.g_rows, mtp_slots_.u_rows, mtp_slots_.d_rows};
        const std::size_t cols[3] = {mtp_slots_.g_cols, mtp_slots_.u_cols, mtp_slots_.d_cols};
        const std::size_t rbs[3] = {mtp_src_types_.g_row_bytes, mtp_src_types_.u_row_bytes, mtp_src_types_.d_row_bytes};
        const std::size_t offs[3] = {mtp_slots_.g_off, mtp_slots_.u_off, mtp_slots_.d_off};
        const std::size_t pbs[3] = {mtp_slots_.g_packed_bytes, mtp_slots_.u_packed_bytes, mtp_slots_.d_packed_bytes};
        for (int k = 0; k < 3; ++k) {
            const std::size_t sz = rows[k] * rbs[k];
            const std::uint8_t* raw = model->tensor_raw_ptr(
                expert_tensor_name(mtp_layer_idx_, k), static_cast<std::uint64_t>(ex) * sz, sz);
            if (!raw) return false;
            transcode_gguf_to_bmg_q4(tys[k], raw, rows[k], cols[k],
                                     reinterpret_cast<std::uint32_t*>(host.data() + offs[k]),
                                     reinterpret_cast<std::uint16_t*>(host.data() + offs[k] + pbs[k]));
        }
        get_sycl_queue().memcpy(static_cast<std::uint8_t*>(mtp_arena_->data()) +
                                    static_cast<std::size_t>(slot) * mtp_slots_.slot_size,
                                host.data(), mtp_slots_.slot_size).wait();
        mtp_slots_.owner[static_cast<std::size_t>(slot)] = ex;
        mtp_slots_.expert_slot[static_cast<std::size_t>(ex)] = slot;
        mtp_slot_tick_[static_cast<std::size_t>(slot)] = ++mtp_lru_tick_;
        mtp_slot_table_dirty_ = true;
        return true;
    }

    static void compute_wide_cp_m(int M, int cp_m[6]) {
        cp_m[0] = -1;
        for (int c = 1; c <= 4; ++c) {
            cp_m[c] = (c * M) / 5 - 1;
        }
        cp_m[5] = M - 1;
    }

    bool ensure_verify_buffers(int M, int hc, int embd, int n_used, int vocab) {
        const std::size_t hc_dim = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
        const std::size_t Mz = static_cast<std::size_t>(std::max(M, 8));
        // GDN state pool is ~30 MiB/slot on Qwen4-35B-A3B: strictly cap at 8 slots (0..7).
        const int gdn_cap = std::min(std::max(M, spec_draft_k_ + 1), 8);
        if (verify_snap_cap_ < gdn_cap) {
            verify_snap_cap_ = gdn_cap;
            verify_gdn_state_.resize(static_cast<std::size_t>(verify_snap_cap_));
            verify_gdn_hist_.resize(static_cast<std::size_t>(verify_snap_cap_));
        }
        const int ple_cap = std::max(M, spec_draft_k_ + 1);
        if (verify_ple_cap_ < ple_cap) {
            verify_ple_cap_ = ple_cap;
            verify_ple_hist_.resize(static_cast<std::size_t>(n_layers));
            for (int il = 0; il < n_layers; ++il) {
                verify_ple_hist_[static_cast<std::size_t>(il)].resize(static_cast<std::size_t>(verify_ple_cap_));
            }
            verify_ple_pre_hist_.resize(static_cast<std::size_t>(n_layers));
        }
        if (gdn_state_pool.size() > 0) {
            for (int m = 0; m < verify_snap_cap_; ++m) {
                if (!verify_gdn_state_[static_cast<std::size_t>(m)] ||
                    verify_gdn_state_[static_cast<std::size_t>(m)]->size() < gdn_state_pool.size()) {
                    verify_gdn_state_[static_cast<std::size_t>(m)] = std::make_unique<Buffer>(gdn_state_pool.size());
                }
            }
        }
        if (gdn_hist_pool.size() > 0) {
            for (int m = 0; m < verify_snap_cap_; ++m) {
                if (!verify_gdn_hist_[static_cast<std::size_t>(m)] ||
                    verify_gdn_hist_[static_cast<std::size_t>(m)]->size() < gdn_hist_pool.size()) {
                    verify_gdn_hist_[static_cast<std::size_t>(m)] = std::make_unique<Buffer>(gdn_hist_pool.size());
                }
            }
        }
        auto grow_vbuf = [&](Buffer& b, std::size_t need) {
            if (b.size() < need) {
                clear_graphs();
                b = Buffer(need);
            }
        };
        const std::size_t max_u = 8u * static_cast<std::size_t>(std::max(n_used, 16)) + 2u;
        grow_vbuf(verify_trunk_h_dev_, Mz * hc_dim * sizeof(float));
        grow_vbuf(verify_emb_f32_, Mz * static_cast<std::size_t>(embd) * sizeof(float));
        grow_vbuf(verify_res_dev_, Mz * hc_dim * sizeof(float));
        grow_vbuf(verify_logits_dev_, Mz * static_cast<std::size_t>(vocab) * sizeof(float));
        grow_vbuf(verify_argmax_dev_, Mz * sizeof(std::int32_t));
        verify_argmax_h_.ensure(Mz);
        grow_vbuf(verify_desc_dev_, max_u * 16 * sizeof(std::uint32_t));
        grow_vbuf(verify_tok_mask_dev_, max_u * sizeof(std::uint32_t));
        grow_vbuf(verify_tok_w_dev_, max_u * 8 * sizeof(float));
        grow_vbuf(verify_meta_dev_, 16);
        verify_meta_h_.ensure(4);
        verify_sel_h_.ensure(8u * static_cast<std::size_t>(std::max(n_used, 16)));
        verify_miss_tok_h_.ensure(max_u);
        verify_miss_ids_h_.ensure(max_u);
        verify_miss_w_h_.ensure(max_u);
        grow_vbuf(verify_moe_corr_dev_, Mz * static_cast<std::size_t>(embd) * sizeof(float));
        grow_vbuf(verify_router_dev_, Mz * static_cast<std::size_t>(std::max(n_experts, 1)) * sizeof(float));
        verify_moe_corr_h_.ensure(Mz * static_cast<std::size_t>(embd));
        verify_hc_mixed_h_.ensure(Mz * static_cast<std::size_t>(embd));
        for (int il = 0; il < n_layers; ++il) {
            if (static_cast<std::size_t>(il) >= ple_dev.size()) break;
            const auto& pl = ple_dev[static_cast<std::size_t>(il)];
            if (!pl.hist_dev || pl.hist_cap <= 0) continue;
            const std::size_t hb = static_cast<std::size_t>(pl.hist_cap) * sizeof(float);
            for (int m = 0; m < verify_ple_cap_; ++m) {
                auto& vb = verify_ple_hist_[static_cast<std::size_t>(il)][static_cast<std::size_t>(m)];
                if (!vb || vb->size() < hb) vb = std::make_unique<Buffer>(hb);
            }
            auto& pb = verify_ple_pre_hist_[static_cast<std::size_t>(il)];
            if (!pb || pb->size() < hb) pb = std::make_unique<Buffer>(hb);
        }
        return true;
    }

    bool ensure_trunk_hc_norm(const std::string& prefix, std::size_t hc_dim) {
        auto it = hc_norm_dev.find(prefix);
        if (it != hc_norm_dev.end() && it->second && it->second->size() >= hc_dim * sizeof(float)) return true;
        std::vector<float> v;
        if (!load_model_f32_vec(prefix + "norm.weight", v) || v.size() < hc_dim) return false;
        auto buf = std::make_unique<Buffer>(hc_dim * sizeof(float));
        buf->host_to_device(v.data(), hc_dim * sizeof(float));
        hc_norm_dev[prefix] = std::move(buf);
        return true;
    }

    void prefill_hc_mix_mtp(const std::string& suffix, const float* w_norm_dev,
                            float* res_ptr, int M, int hc, int embd, int hc_lr,
                            bool has_inject, float eps, bool allow_w4a8 = true) {
        const ResidentW* wd = mtp_w(has_inject ? (suffix + "down_inject.weight") : (suffix + "down.weight"));
        const ResidentW* wu = mtp_w(suffix + "up.weight");
        if (!wd || !wu || !w_norm_dev) return;
        const std::size_t hc_dim = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
        const std::size_t n_total = static_cast<std::size_t>(hc_lr) + (has_inject ? static_cast<std::size_t>(hc) : 0);
        const std::size_t mc = static_cast<std::size_t>(std::max(M, 8));
        bool grew = false;
        auto grow_hc = [&](Buffer& b, std::size_t need) {
            if (b.size() < need) {
                clear_graphs();
                b = Buffer(need);
                grew = true;
            }
        };
        grow_hc(pre_hc_xn_f32, mc * hc_dim * sizeof(float));
        grow_hc(pre_hc_xn_f16, mc * hc_dim * sizeof(uint16_t));
        grow_hc(pre_hc_down, mc * n_total * sizeof(float));
        grow_hc(pre_hc_lo_f16, mc * static_cast<std::size_t>(hc_lr) * sizeof(uint16_t));
        grow_hc(pre_hc_gate, mc * hc_dim * sizeof(float));
        grow_hc(pre_hc_mixed_f32, mc * static_cast<std::size_t>(embd) * sizeof(float));
        grow_hc(pre_hc_mixed_f16, mc * static_cast<std::size_t>(embd) * sizeof(uint16_t));
        grow_hc(pre_inject, mc * static_cast<std::size_t>(hc) * sizeof(float));
        if (grew) clear_graphs();
        static const bool hc_fused_batch = []() {
            const char* e = bm_getenv_cstr("BATTLEMAGE_HC_FUSED_BATCH");
            return !(e && e[0] == '0');
        }();
        if (M == 1 && use_hc3) {
            kernel_hc_xn_f32_f16(res_ptr, w_norm_dev,
                                 static_cast<float*>(pre_hc_xn_f32.data()),
                                 static_cast<std::uint16_t*>(pre_hc_xn_f16.data()),
                                 hc, embd, eps);
            kernel_hc_wd_post_q4_f16(static_cast<const std::uint16_t*>(pre_hc_xn_f16.data()),
                                     static_cast<const std::uint32_t*>(wd->packed.data()),
                                     static_cast<const std::uint16_t*>(wd->scales.data()),
                                     static_cast<std::uint16_t*>(pre_hc_lo_f16.data()),
                                     static_cast<float*>(pre_inject.data()),
                                     hc, embd, hc_lr, has_inject);
            kernel_hc_wu_mix_q4_f16(static_cast<const std::uint16_t*>(pre_hc_lo_f16.data()),
                                    static_cast<const float*>(pre_hc_xn_f32.data()),
                                    static_cast<const std::uint32_t*>(wu->packed.data()),
                                    static_cast<const std::uint16_t*>(wu->scales.data()),
                                    static_cast<float*>(pre_hc_mixed_f32.data()),
                                    static_cast<std::uint16_t*>(pre_hc_mixed_f16.data()),
                                    hc, embd, hc_lr);
            return;
        }
        if (hc_fused_batch && M >= 2 && M <= 8) {
            kernel_hc_xn_batch_f32_f16(res_ptr, w_norm_dev,
                                       static_cast<float*>(pre_hc_xn_f32.data()),
                                       static_cast<std::uint16_t*>(pre_hc_xn_f16.data()),
                                       M, hc, embd, eps);
            kernel_hc_wd_post_batch_q4_f16(static_cast<const std::uint16_t*>(pre_hc_xn_f16.data()),
                                           static_cast<const std::uint32_t*>(wd->packed.data()),
                                           static_cast<const std::uint16_t*>(wd->scales.data()),
                                           static_cast<std::uint16_t*>(pre_hc_lo_f16.data()),
                                           static_cast<float*>(pre_inject.data()),
                                           M, hc, embd, hc_lr, has_inject);
            kernel_hc_wu_mix_batch_q4_f16(static_cast<const std::uint16_t*>(pre_hc_lo_f16.data()),
                                          static_cast<const float*>(pre_hc_xn_f32.data()),
                                          static_cast<const std::uint32_t*>(wu->packed.data()),
                                          static_cast<const std::uint16_t*>(wu->scales.data()),
                                          static_cast<float*>(pre_hc_mixed_f32.data()),
                                          static_cast<std::uint16_t*>(pre_hc_mixed_f16.data()),
                                          M, hc, embd, hc_lr);
            return;
        }
        kernel_hc_xn_batch_f32_f16(res_ptr, w_norm_dev,
                                   static_cast<float*>(pre_hc_xn_f32.data()),
                                   static_cast<std::uint16_t*>(pre_hc_xn_f16.data()),
                                   M, hc, embd, eps);
        linear_low_m(static_cast<const std::uint16_t*>(pre_hc_xn_f16.data()), wd,
                     static_cast<float*>(pre_hc_down.data()), mc, allow_w4a8);
        kernel_hc_down_post_batch_f32(static_cast<const float*>(pre_hc_down.data()),
                                      static_cast<std::uint16_t*>(pre_hc_lo_f16.data()),
                                      static_cast<float*>(pre_inject.data()),
                                      M, hc, hc_lr, has_inject);
        linear_low_m(static_cast<const std::uint16_t*>(pre_hc_lo_f16.data()), wu,
                     static_cast<float*>(pre_hc_gate.data()), mc, allow_w4a8);
        kernel_hc_mix_final_batch_f32(static_cast<const float*>(pre_hc_xn_f32.data()),
                                      static_cast<const float*>(pre_hc_gate.data()),
                                      static_cast<float*>(pre_hc_mixed_f32.data()),
                                      static_cast<std::uint16_t*>(pre_hc_mixed_f16.data()),
                                      M, hc, embd);
    }

    bool prefill_hc_mix_verify(const std::string& prefix, float* res_ptr, int M, int hc,
                               int embd, int hc_lr, bool has_inject, float eps) {
        const std::size_t hc_dim = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
        if (!ensure_trunk_hc_norm(prefix, hc_dim)) return false;
        const float* w_norm_dev = static_cast<const float*>(hc_norm_dev[prefix]->data());
        auto it_d = resident.find(has_inject ? (prefix + "down_inject.weight") : (prefix + "down.weight"));
        auto it_u = resident.find(prefix + "up.weight");
        if (it_d == resident.end() || it_u == resident.end()) return false;
        const ResidentW* wd = &it_d->second;
        const ResidentW* wu = &it_u->second;
        const std::size_t n_total = static_cast<std::size_t>(hc_lr) + (has_inject ? static_cast<std::size_t>(hc) : 0);
        const std::size_t mc = static_cast<std::size_t>(std::max(M, 8));
        bool grew = false;
        auto grow_hc = [&](Buffer& b, std::size_t need) {
            if (b.size() < need) {
                clear_graphs();
                b = Buffer(need);
                grew = true;
            }
        };
        grow_hc(pre_hc_xn_f32, mc * hc_dim * sizeof(float));
        grow_hc(pre_hc_xn_f16, mc * hc_dim * sizeof(uint16_t));
        grow_hc(pre_hc_down, mc * n_total * sizeof(float));
        grow_hc(pre_hc_lo_f16, mc * static_cast<std::size_t>(hc_lr) * sizeof(uint16_t));
        grow_hc(pre_hc_gate, mc * hc_dim * sizeof(float));
        grow_hc(pre_hc_mixed_f32, mc * static_cast<std::size_t>(embd) * sizeof(float));
        grow_hc(pre_hc_mixed_f16, mc * static_cast<std::size_t>(embd) * sizeof(uint16_t));
        grow_hc(pre_inject, mc * static_cast<std::size_t>(hc) * sizeof(float));
        if (grew) clear_graphs();
        static const bool hc_fused_batch = []() {
            const char* e = bm_getenv_cstr("BATTLEMAGE_HC_FUSED_BATCH");
            return !(e && e[0] == '0');
        }();
        if (M == 1 && use_hc3) {
            kernel_hc_xn_f32_f16(res_ptr, w_norm_dev,
                                 static_cast<float*>(pre_hc_xn_f32.data()),
                                 static_cast<std::uint16_t*>(pre_hc_xn_f16.data()),
                                 hc, embd, eps);
            kernel_hc_wd_post_q4_f16(static_cast<const std::uint16_t*>(pre_hc_xn_f16.data()),
                                     static_cast<const std::uint32_t*>(wd->packed.data()),
                                     static_cast<const std::uint16_t*>(wd->scales.data()),
                                     static_cast<std::uint16_t*>(pre_hc_lo_f16.data()),
                                     static_cast<float*>(pre_inject.data()),
                                     hc, embd, hc_lr, has_inject);
            kernel_hc_wu_mix_q4_f16(static_cast<const std::uint16_t*>(pre_hc_lo_f16.data()),
                                    static_cast<const float*>(pre_hc_xn_f32.data()),
                                    static_cast<const std::uint32_t*>(wu->packed.data()),
                                    static_cast<const std::uint16_t*>(wu->scales.data()),
                                    static_cast<float*>(pre_hc_mixed_f32.data()),
                                    static_cast<std::uint16_t*>(pre_hc_mixed_f16.data()),
                                    hc, embd, hc_lr);
            return true;
        }
        if (hc_fused_batch && M >= 2 && M <= 8) {
            kernel_hc_xn_batch_f32_f16(res_ptr, w_norm_dev,
                                       static_cast<float*>(pre_hc_xn_f32.data()),
                                       static_cast<std::uint16_t*>(pre_hc_xn_f16.data()),
                                       M, hc, embd, eps);
            kernel_hc_wd_post_batch_q4_f16(static_cast<const std::uint16_t*>(pre_hc_xn_f16.data()),
                                           static_cast<const std::uint32_t*>(wd->packed.data()),
                                           static_cast<const std::uint16_t*>(wd->scales.data()),
                                           static_cast<std::uint16_t*>(pre_hc_lo_f16.data()),
                                           static_cast<float*>(pre_inject.data()),
                                           M, hc, embd, hc_lr, has_inject);
            kernel_hc_wu_mix_batch_q4_f16(static_cast<const std::uint16_t*>(pre_hc_lo_f16.data()),
                                          static_cast<const float*>(pre_hc_xn_f32.data()),
                                          static_cast<const std::uint32_t*>(wu->packed.data()),
                                          static_cast<const std::uint16_t*>(wu->scales.data()),
                                          static_cast<float*>(pre_hc_mixed_f32.data()),
                                          static_cast<std::uint16_t*>(pre_hc_mixed_f16.data()),
                                          M, hc, embd, hc_lr);
            return true;
        }
        kernel_hc_xn_batch_f32_f16(res_ptr, w_norm_dev,
                                   static_cast<float*>(pre_hc_xn_f32.data()),
                                   static_cast<std::uint16_t*>(pre_hc_xn_f16.data()),
                                   M, hc, embd, eps);
        linear_low_m(static_cast<const std::uint16_t*>(pre_hc_xn_f16.data()), wd,
                     static_cast<float*>(pre_hc_down.data()), mc, true);
        kernel_hc_down_post_batch_f32(static_cast<const float*>(pre_hc_down.data()),
                                      static_cast<std::uint16_t*>(pre_hc_lo_f16.data()),
                                      static_cast<float*>(pre_inject.data()),
                                      M, hc, hc_lr, has_inject);
        linear_low_m(static_cast<const std::uint16_t*>(pre_hc_lo_f16.data()), wu,
                     static_cast<float*>(pre_hc_gate.data()), mc, true);
        kernel_hc_mix_final_batch_f32(static_cast<const float*>(pre_hc_xn_f32.data()),
                                      static_cast<const float*>(pre_hc_gate.data()),
                                      static_cast<float*>(pre_hc_mixed_f32.data()),
                                      static_cast<std::uint16_t*>(pre_hc_mixed_f16.data()),
                                      M, hc, embd);
        return true;
    }

    // ---- v0.9.5 Zero-Sync QSA & PLE state ----
    // Per-layer resident QSA static weights + caches (zero per-token host round-trips).
    struct QsaFullState {
        const ResidentW* w_idx_k = nullptr;
        const ResidentW* w_idx_q = nullptr;
        const ResidentW* wq = nullptr;
        const ResidentW* wk = nullptr;
        const ResidentW* wv = nullptr;
        const ResidentW* wo = nullptr;
        std::unique_ptr<Buffer> idx_raw;   // [(max_tok) * idx_dim] fp32
        std::unique_ptr<Buffer> idx_pool;  // [(max_tok/kpool + 16) * idx_dim] fp32
        std::size_t idx_raw_cap_tok = 0;
        std::size_t idx_pool_cap_blk = 0;
        Buffer proj_dev;   // [idx_dim + idx_h*idx_dim + 2*n_heads*hd + 2*kv_dim] fp32
        Buffer idx_q_norm_dev;
        Buffer qnorm_dev, gate_q_dev, knorm_dev, keep_mask_dev;
        std::size_t proj_cap = 0, qnorm_cap = 0, knorm_cap = 0, mask_cap = 0;
        std::unique_ptr<Buffer> k_cache, v_cache; // QSA fp32 KV cache per layer
        std::unique_ptr<Buffer> k_code, v_code;   // QSA KV-Q8 int8 codes (Phase C)
        std::unique_ptr<Buffer> k_scale, v_scale; // QSA KV-Q8 fp16 per-64 group scales
        std::size_t kv_cap_tok = 0;
        std::unique_ptr<Buffer> idx_scores; // scratch for top-k block scores
        std::size_t idx_scores_cap = 0;
        Buffer sel_groups_dev;              // [8 * n_top_cap] int32 for graph-safe sparse-list decode/verify
        std::size_t sel_groups_cap = 0;
        // Device copies of norm weights (for graph replay).
        std::unique_ptr<Buffer> idx_k_norm_dev, idx_q_norm_dev_w, attn_q_norm_dev, attn_k_norm_dev;
        bool resolved = false;
    };
    std::vector<QsaFullState> qsa_full;
    QsaFullState mtp_qsa_;

    // Per-layer PLE device state + per-sequence PLE history handled in backend (single-seq fast path).
    struct PleLayerDev {
        const ResidentW* w_key = nullptr;
        const ResidentW* w_value = nullptr;
        std::unique_ptr<Buffer> norm_key_dev;
        std::unique_ptr<Buffer> norm_query_dev;
        std::unique_ptr<Buffer> norm_conv_dev;
        std::unique_ptr<Buffer> conv_w_dev;
        std::unique_ptr<Buffer> hist_dev;  // [(kern-1)*ngram, hc*embd] fp32
        Buffer gated_scratch;              // [hc*embd]
        Buffer normed_scratch;             // [hc*embd]
        Buffer key_dev;                    // [hc*embd]
        Buffer value_dev;                  // [embd]
        std::size_t gated_cap = 0, normed_cap = 0, key_cap = 0, value_cap = 0;
        int hist_cap = 0;
        bool resolved = false;
    };
    std::vector<PleLayerDev> ple_dev;

    // Helper: ensure VRAM MoE slot table and flat pinned meta/sel/miss buffers exist.
    void ensure_moe_device_tables() {
        if (static_cast<int>(moe_sel_ids_pinned.size()) < n_layers) {
            moe_sel_ids_pinned.resize(static_cast<std::size_t>(n_layers));
            moe_miss_ids_pinned.resize(static_cast<std::size_t>(n_layers));
            moe_miss_w_pinned.resize(static_cast<std::size_t>(n_layers));
            moe_meta_ring.ensure(static_cast<std::size_t>(std::max(1, n_layers)) * 8);
        }
        const std::size_t total_tab = static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(n_experts);
        if (moe_slot_table_dev.size() < total_tab * sizeof(std::uint32_t)) {
            moe_slot_table_dev = Buffer(total_tab * sizeof(std::uint32_t));
            slot_table_dirty = true;
        }
        if (moe_meta_dev.size() < 16) moe_meta_dev = Buffer(16);
    }

    // Upload [n_layers * n_experts] slot table to VRAM only when residency/spill changed.
    // Values: [0 .. n_slots-1] = VRAM BMG-Q4 slot index;
    //         [0x40000000 | q3_slot] = VRAM BMG-Q3 slot index (bit 30 set, bit 31 clear);
    //         [0x20000000 | q2_slot] = VRAM BMG-Q2 slot (bit 29 set, bit 30/31 clear);
    //         [0x80000000 | spill_slot] = pinned spillover Q4 slot (bit 31 set);
    //         [0xA0000000 | spill_slot] = pinned spillover Q2 slot (bit 31 + bit 29 set);
    //         0xFFFFFFFF = miss (not currently resident in VRAM or pinned spillover).
    void flush_slot_table_if_dirty() {
        ensure_moe_device_tables();
        if (!slot_table_dirty) return;
        const std::size_t total_tab = static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(n_experts);
        std::vector<std::uint32_t> host_tab(total_tab);
        for (int il = 0; il < n_layers; ++il) {
            const LayerSlots& L = layer_slots[static_cast<std::size_t>(il)];
            std::uint32_t* dp = host_tab.data() + static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts);
            for (int e = 0; e < n_experts; ++e) {
                const int sl = L.expert_slot[static_cast<std::size_t>(e)];
                if (sl >= 0) {
                    dp[e] = static_cast<std::uint32_t>(sl);
                } else if (static_cast<std::size_t>(e) < L.expert_q3_slot.size() &&
                           L.expert_q3_slot[static_cast<std::size_t>(e)] >= 0) {
                    dp[e] = 0x40000000u | static_cast<std::uint32_t>(L.expert_q3_slot[static_cast<std::size_t>(e)]);
                } else if (static_cast<std::size_t>(e) < L.expert_q2_slot.size() &&
                           L.expert_q2_slot[static_cast<std::size_t>(e)] >= 0) {
                    dp[e] = 0x20000000u | static_cast<std::uint32_t>(L.expert_q2_slot[static_cast<std::size_t>(e)]);
                } else {
                    auto it = spill_map.find(spill_key(il, e));
                    if (it != spill_map.end()) {
                        dp[e] = (spill_is_q2 ? 0xA0000000u : 0x80000000u) |
                                static_cast<std::uint32_t>(it->second);
                    } else {
                        dp[e] = 0xFFFFFFFFu;
                    }
                }
            }
        }
        moe_slot_table_dev.host_to_device(host_tab.data(), total_tab * sizeof(std::uint32_t));
        slot_table_dirty = false;
    }

    void refresh_moe_slot_tables() {
        flush_slot_table_if_dirty();
        for (int il = 0; il < n_layers; ++il) {
            moe_sel_ids_pinned[static_cast<std::size_t>(il)].ensure(16);
            moe_miss_ids_pinned[static_cast<std::size_t>(il)].ensure(16);
            moe_miss_w_pinned[static_cast<std::size_t>(il)].ensure(16);
        }
    }

    // Count how many experts in layer `il` are NOT in VRAM (Q4/Q3/Q2) or pinned spillover.
    int layer_miss_count(int il) const {
        if (exl3_active) return 0;
        const LayerSlots& L = layer_slots[static_cast<std::size_t>(il)];
        int miss = 0;
        for (int e = 0; e < n_experts; ++e) {
            const bool in_q4 = L.expert_slot[static_cast<std::size_t>(e)] >= 0;
            const bool in_q3 = static_cast<std::size_t>(e) < L.expert_q3_slot.size() &&
                               L.expert_q3_slot[static_cast<std::size_t>(e)] >= 0;
            const bool in_q2 = static_cast<std::size_t>(e) < L.expert_q2_slot.size() &&
                               L.expert_q2_slot[static_cast<std::size_t>(e)] >= 0;
            if (!in_q4 && !in_q3 && !in_q2 &&
                spill_map.find(spill_key(il, e)) == spill_map.end()) {
                ++miss;
            }
        }
        return miss;
    }

    bool all_experts_covered() const {
        for (int il = 0; il < n_layers; ++il) {
            if (layer_miss_count(il) > 0) return false;
        }
        return true;
    }

    // LM head greedy argmax buffers.
    Buffer lm_argmax_dev;
    PinnedBuf<std::int32_t> lm_argmax_host;
    PinnedBuf<std::uint32_t> moe_meta_ring; // per-layer 8 u32 pinned meta (CPU-readable)
    Buffer moe_meta_dev;                    // 16-byte VRAM copy for dyn_hc n_exp_dev read
    Buffer moe_slot_table_dev;              // [n_layers * n_experts] u32 slot table in VRAM
    bool slot_table_dirty = true;
    PinnedBuf<std::int64_t> pos_pinned;
    PinnedBuf<std::int32_t> reset_flag_pinned;
    PinnedBuf<std::uint32_t> moe_miss_flag_pinned;
    bool force_safe_moe = false;
    std::int64_t current_pos = -1;

    // Contiguous GDN recurrent state & conv-hist pools (30 MiB FP16 state + ~2.8 MiB hist).
    // Two banks (primary = bank 0, snap = bank 1) double as zero-copy ping-pong buffers in graphs.
    bool gdn_fp16_state = true;
    bool use_pingpong = true;
    int state_bank = 0;
    int recording_src_bank = 0;
    bool last_graph_was_pingpong = false;
    int n_gdn_layers = 0;
    std::vector<int> gdn_layer_slot; // [n_layers] -> 0..n_gdn_layers-1, or -1 if QSA
    Buffer gdn_state_pool;
    Buffer gdn_hist_pool;
    Buffer gdn_state_snap_pool;
    Buffer gdn_hist_snap_pool;
    std::size_t gdn_state_layer_bytes = 0;
    std::size_t gdn_hist_layer_bytes = 0;
    std::vector<std::unique_ptr<Buffer>> ple_hist_snap;
    bool has_snapshot = false;

    void ensure_gdn_pools(int n_v, int S, int conv_channels, int hist_rows) {
        if (n_gdn_layers <= 0) return;
        const std::size_t elem_sz = gdn_fp16_state ? sizeof(std::uint16_t) : sizeof(float);
        const std::size_t st_raw = static_cast<std::size_t>(n_v) * static_cast<std::size_t>(S) *
                                   static_cast<std::size_t>(S) * elem_sz;
        const std::size_t st_aligned = (st_raw + 255u) & ~std::size_t(255u);
        const std::size_t need_st = st_aligned * static_cast<std::size_t>(n_gdn_layers);
        if (gdn_state_pool.size() < need_st) {
            gdn_state_pool = Buffer(need_st);
            gdn_state_layer_bytes = st_aligned;
            gdn_state_snap_pool = Buffer();
            has_snapshot = false;
        }
        const std::size_t h_raw = static_cast<std::size_t>(std::max(hist_rows, 1)) *
                                  static_cast<std::size_t>(conv_channels) * sizeof(float);
        const std::size_t h_aligned = (h_raw + 255u) & ~std::size_t(255u);
        const std::size_t need_h = h_aligned * static_cast<std::size_t>(n_gdn_layers);
        if (gdn_hist_pool.size() < need_h) {
            gdn_hist_pool = Buffer(need_h);
            gdn_hist_layer_bytes = h_aligned;
            gdn_hist_snap_pool = Buffer();
            has_snapshot = false;
        }
    }

    void* gdn_state_ptr_bank(int il, int bank) {
        if (il < 0 || il >= static_cast<int>(gdn_layer_slot.size())) return nullptr;
        const int slot = gdn_layer_slot[static_cast<std::size_t>(il)];
        Buffer& pool = (bank == 1) ? gdn_state_snap_pool : gdn_state_pool;
        if (slot < 0 || !pool.data()) return nullptr;
        return static_cast<std::uint8_t*>(pool.data()) +
               static_cast<std::size_t>(slot) * gdn_state_layer_bytes;
    }

    float* gdn_hist_ptr_bank(int il, int bank) {
        if (il < 0 || il >= static_cast<int>(gdn_layer_slot.size())) return nullptr;
        const int slot = gdn_layer_slot[static_cast<std::size_t>(il)];
        Buffer& pool = (bank == 1) ? gdn_hist_snap_pool : gdn_hist_pool;
        if (slot < 0 || !pool.data()) return nullptr;
        return reinterpret_cast<float*>(
            static_cast<std::uint8_t*>(pool.data()) +
            static_cast<std::size_t>(slot) * gdn_hist_layer_bytes);
    }

    float* ple_hist_ptr_bank(int il, int bank) {
        if (il < 0 || il >= static_cast<int>(ple_dev.size())) return nullptr;
        if (bank == 1) {
            if (il >= static_cast<int>(ple_hist_snap.size()) || !ple_hist_snap[static_cast<std::size_t>(il)]) {
                return nullptr;
            }
            return static_cast<float*>(ple_hist_snap[static_cast<std::size_t>(il)]->data());
        }
        return ple_dev[static_cast<std::size_t>(il)].hist_dev
            ? static_cast<float*>(ple_dev[static_cast<std::size_t>(il)].hist_dev->data())
            : nullptr;
    }

    void* gdn_state_ptr(int il) { return gdn_state_ptr_bank(il, state_bank); }
    float* gdn_hist_ptr(int il) { return gdn_hist_ptr_bank(il, state_bank); }

    void ensure_snapshot_pools() {
        if (gdn_state_pool.size() > 0 && gdn_state_snap_pool.size() < gdn_state_pool.size()) {
            gdn_state_snap_pool = Buffer(gdn_state_pool.size());
        }
        if (gdn_hist_pool.size() > 0 && gdn_hist_snap_pool.size() < gdn_hist_pool.size()) {
            gdn_hist_snap_pool = Buffer(gdn_hist_pool.size());
        }
        if (ple_hist_snap.size() < ple_dev.size()) {
            ple_hist_snap.resize(ple_dev.size());
        }
        for (std::size_t i = 0; i < ple_dev.size(); ++i) {
            if (!ple_dev[i].hist_dev || ple_dev[i].hist_cap <= 0) continue;
            const std::size_t bytes = static_cast<std::size_t>(ple_dev[i].hist_cap) * sizeof(float);
            if (!ple_hist_snap[i] || ple_hist_snap[i]->size() < bytes) {
                ple_hist_snap[i] = std::make_unique<Buffer>(bytes);
            }
        }
    }

    void enqueue_snapshot_recurrent_state_async() {
        auto& q = get_sycl_queue();
        if (gdn_state_pool.size() > 0 && gdn_state_snap_pool.size() >= gdn_state_pool.size()) {
            q.memcpy(gdn_state_snap_pool.data(), gdn_state_pool.data(), gdn_state_pool.size());
        }
        if (gdn_hist_pool.size() > 0 && gdn_hist_snap_pool.size() >= gdn_hist_pool.size()) {
            q.memcpy(gdn_hist_snap_pool.data(), gdn_hist_pool.data(), gdn_hist_pool.size());
        }
        for (std::size_t i = 0; i < ple_dev.size() && i < ple_hist_snap.size(); ++i) {
            if (!ple_dev[i].hist_dev || !ple_hist_snap[i] || ple_dev[i].hist_cap <= 0) continue;
            q.memcpy(ple_hist_snap[i]->data(), ple_dev[i].hist_dev->data(),
                     static_cast<std::size_t>(ple_dev[i].hist_cap) * sizeof(float));
        }
        has_snapshot = true;
    }

    // ---- v0.9.7/0.9.8 Chunked Prefill device buffers + diagnostics ----
    bool prefill_enabled = true;
    bool qsa_kv_q8 = true;
    bool qsa_sparse_decode = true;
    bool qsa_idx_fp16 = true;
    bool qsa_tile8_union = true;
    bool pre_prof = false;
    double pre_prof_wall_ms = 0.0;
    double pre_prof_emb_ms = 0.0, pre_prof_ple_ms = 0.0, pre_prof_ple_rows_ms = 0.0;
    double pre_prof_emb_alloc_ms = 0.0, pre_prof_emb_gather_ms = 0.0, pre_prof_emb_bcast_ms = 0.0;
    double pre_prof_emb_h2d_ms = 0.0, pre_prof_emb_kern_ms = 0.0;
    double pre_prof_ple_gather_ms = 0.0, pre_prof_ple_lin_ms = 0.0, pre_prof_ple_post_ms = 0.0;
    double pre_prof_gdn_ms = 0.0, pre_prof_gdn_hc_ms = 0.0, pre_prof_gdn_proj_ms = 0.0;
    double pre_prof_gdn_prep_ms = 0.0, pre_prof_gdn_wy_ms = 0.0, pre_prof_gdn_out_ms = 0.0;
    double pre_prof_qsa_ms = 0.0, pre_prof_qsa_hc_ms = 0.0, pre_prof_qsa_proj_idx_ms = 0.0;
    double pre_prof_qsa_proj_qkv_ms = 0.0, pre_prof_qsa_norm_rope_ms = 0.0;
    double pre_prof_qsa_topk_ms = 0.0, pre_prof_qsa_attn_ms = 0.0, pre_prof_qsa_wo_ms = 0.0;
    double pre_prof_moe_ms = 0.0, pre_prof_moe_hc_ms = 0.0, pre_prof_moe_router_ms = 0.0;
    double pre_prof_moe_bucket_ms = 0.0, pre_prof_moe_vram_ms = 0.0, pre_prof_moe_nonvram_ms = 0.0;
    double pre_prof_moe_epilogue_ms = 0.0, pre_prof_moe_h2d_wait_ms = 0.0;
    double pre_prof_nv_t2_ms = 0.0, pre_prof_nv_t3_ms = 0.0, pre_prof_nv_t4_ms = 0.0;
    double pre_prof_nv_spill_ms = 0.0, pre_prof_nv_wait_ms = 0.0, pre_prof_nv_disp_ms = 0.0;
    double pre_prof_disk_wb_ms = 0.0, pre_prof_end_ms = 0.0, pre_prof_lm_ms = 0.0;
    double pre_prof_w0_gather_ms = 0.0, pre_prof_w0_qx_ms = 0.0, pre_prof_w0_gateup_ms = 0.0;
    double pre_prof_w0_qa_ms = 0.0, pre_prof_w0_down_ms = 0.0, pre_prof_w0_accum_ms = 0.0;
    double pre_prof_w0_tail_ms = 0.0;
    std::size_t pre_prof_nv_t2_n = 0, pre_prof_nv_t3_n = 0, pre_prof_nv_t4_n = 0, pre_prof_nv_waves = 0;
    std::size_t pre_prof_unique_nonvram = 0, pre_prof_total_nonvram = 0, pre_prof_disk_wb_n = 0;
    std::vector<std::uint8_t> pre_seen_nonvram;
    std::size_t pre_prof_tokens = 0, pre_prof_chunks = 0;
    int pre_M = 0;
    std::int64_t pre_pos0 = 0;
    std::vector<std::int32_t> pre_tokens_host;
    // Pointer to the active residual slice [pre_M * hc * embd] fp32.
    // Chunk-major points at pre_hc_res_dev; Layer-Major points into pre_hc_res_full at t0.
    float* pre_res_slice_base = nullptr;
    // v0.9.8 Layer-Major full-prompt state
    int pre_full_N = 0;
    std::int64_t pre_full_pos0 = 0;
    std::size_t target_ctx_hint = 0;
    Buffer pre_hc_res_full;      // [N * hc * embd] fp32 full prompt residual stream
    Buffer pre_full_mixed_f16;   // [N * embd] fp16 MoE inputs for all tokens
    Buffer pre_full_out;         // [N * embd] fp32 MoE output accumulator (init'd with shared expert)
    Buffer pre_full_inject;      // [N * hc] fp32 HC inject gates per token
    Buffer pre_full_sel_w;       // [N * n_used] fp32 router weights per token
    Buffer pre_full_sel_ids;     // [N * n_used] u32 router expert ids per token
    Buffer pre_full_tok_map;     // [BATCH_ROWS_CAP * n_used] i32 batch accum row map
    Buffer pre_full_touched;     // [BATCH_ROWS_CAP] i32 batch touched global token ids
    // Pinned host staging for Layer-Major batch metadata uploads (double-buffered).
    PinnedBuf<std::uint32_t> pre_full_desc_h[2];
    PinnedBuf<std::int32_t> pre_full_tok_ids_h[2];
    PinnedBuf<std::uint32_t> pre_full_tile_grp_h[2];
    PinnedBuf<std::uint32_t> pre_full_tail_meta_h[2];
    PinnedBuf<std::int32_t> pre_full_tok_map_h[2];
    PinnedBuf<std::int32_t> pre_full_touched_h[2];
    PinnedBuf<std::uint32_t> pre_full_sel_ids_h;
    PinnedBuf<float> pre_full_sel_w_h;
    sycl::event pre_full_meta_ev[2];
    bool pre_full_meta_busy[2] = {false, false};
    int pre_full_meta_slot = 0;
    sycl::event pre_wave_ev[2];
    bool pre_wave_busy[2] = {false, false};
    int pre_wave_parity = 0;
    std::size_t pre_qsa_kv_target = 0;
    PinnedBuf<float> pre_emb_host;
    Buffer pre_emb_f32;          // [M * embd] fp32
    PinnedBuf<std::uint16_t> pre_ple_emb_host;
    Buffer pre_hc_res_dev;       // [M * hc * embd] fp32
    Buffer pre_hc_xn_f32;        // [M * hc * embd] fp32
    Buffer pre_hc_xn_f16;        // [M * hc * embd] fp16
    Buffer pre_hc_down;          // [M * n_total] fp32
    Buffer pre_hc_lo_f16;        // [M * hc_lr] fp16
    Buffer pre_hc_gate;          // [M * hc * embd] fp32
    Buffer pre_hc_mixed_f32;     // [M * embd] fp32
    Buffer pre_hc_mixed_f16;     // [M * embd] fp16
    Buffer pre_inject;           // [M * hc] fp32
    Buffer pre_block_out;        // [M * embd] fp32
    Buffer pre_qkvz;             // [M * qkvz_rows] fp32
    Buffer pre_ba;               // [M * 2*n_v] fp32
    Buffer pre_qn, pre_kn;       // [M * n_k*S] fp32
    Buffer pre_vconv;            // [M * n_v*S] fp32
    Buffer pre_beta, pre_gate;   // [M * n_v] fp32
    Buffer pre_gdn_out;          // [M * n_v*S] fp32
    Buffer pre_gdn_norm_f16;     // [M * n_v*S] fp16
    Buffer pre_block_f16;        // [M * embd] fp16
    Buffer pre_gate_up;          // [M * 2*n_ff] fp32
    Buffer pre_hist_tmp;         // [hist_rows * conv_channels] fp32
    Buffer pre_ple_key, pre_ple_val; // [M * hc*embd], [M * embd]
    Buffer pre_ple_gated, pre_ple_normed; // [M * hc * embd]
    Buffer pre_ple_emb_f32;      // [M * n_heads*hd] fp16
    // QSA chunk buffers
    Buffer pre_qsa_proj;         // [M * proj_stride] fp32
    Buffer pre_qsa_idx_raw;      // [M * idx_dim] fp32
    Buffer pre_qsa_idx_q_norm;   // [M * idx_h*idx_dim] fp32
    Buffer pre_qsa_qgate;        // [M * 2*n_heads*hd] fp32
    Buffer pre_qsa_kcur;         // [M * n_kv*hd] fp32
    Buffer pre_qsa_vcur;         // [M * n_kv*hd] fp32
    Buffer pre_qsa_mask;         // [M * max_tok] u8
    Buffer pre_qsa_sel_groups;   // [M * n_top_cap] i32 (Stage 4.6 compact sparse QSA list)
    Buffer pre_qsa_qnorm, pre_qsa_gate_q; // [M * n_heads*hd] fp32
    Buffer pre_qsa_knorm;        // [M * n_kv*hd] fp32
    Buffer pre_qsa_gated_f16;    // [M * n_heads*hd] fp16
    Buffer pre_qsa_scores;       // scratch for batch indexer
    // MoE chunk buffers
    Buffer pre_moe_cur_f16;      // [M * embd] fp16
    Buffer pre_moe_router;       // [M * n_exp] fp32
    Buffer pre_moe_sel_ids;      // [M * n_used] u32
    Buffer pre_moe_sel_w;        // [M * n_used] fp32
    PinnedBuf<std::uint32_t> pre_moe_sel_ids_h;
    PinnedBuf<float> pre_moe_sel_w_h;
    Buffer pre_moe_tok_slot_rows; // [M * n_used] i32
    Buffer pre_moe_down_rows;    // [total_pad_rows * embd] fp32
    Buffer pre_moe_out;          // [M * embd] fp32
    Buffer pre_moe_sh_gate, pre_moe_sh_up; // [M * fsh] fp32
    Buffer pre_moe_sh_act_f16;   // [M * fsh] fp16
    Buffer pre_moe_sh_down;      // [M * embd] fp32
    Buffer pre_moe_share;        // [M] fp32
    Buffer pre_moe_x_grp_f16;    // [total_pad_rows * embd] fp16
    Buffer pre_moe_x_q8_tile;    // [total_tiles * ng_e * 64] i32
    Buffer pre_moe_x_q8_scales;  // [total_tiles * ng_e * 8] fp32
    Buffer pre_moe_act_f16;      // [total_pad_rows * ffn] fp16
    Buffer pre_moe_act_q8_tile;  // [total_tiles * ng_f * 64] i32
    Buffer pre_moe_act_q8_scales;// [total_tiles * ng_f * 8] fp32
    Buffer pre_moe_grp_desc;     // [max_grp * 16] u32
    Buffer pre_moe_grp_tok_ids;  // [total_pad_rows] i32
    Buffer pre_moe_tile_grp;     // [total_tiles] u32
    Buffer pre_moe_tail_meta;    // [total_items * 4] u32
    PinnedBuf<std::uint8_t> pre_moe_stage_host[2];
    Buffer pre_moe_stage_dev;
    Buffer pre_moe_stage_dev_b;
    std::unique_ptr<sycl::queue> pre_h2d_queue;
    Buffer pre_moe_q3_offs_dev;
    Buffer pre_lm_in_f16;        // [embd] fp16
    std::vector<float> prelm_out_host;

    Buffer pre_gdn_state_f32;    // [n_v*S*S] fp32 shadow state for WY update
    Buffer pre_gdn_state_cast16; // [n_v*S*S] fp16 staging for cast back
    std::vector<std::vector<float>> ple_hist_host;
    std::vector<std::vector<float>> gdn_fp32_shadow;
    Buffer pre_packed_hist;
    std::uint32_t* get_ext_ptr(Buffer& b) { return static_cast<std::uint32_t*>(b.data()); }
    // Per-layer MoE pinned host outputs written by GPU router kernel.
    std::vector<PinnedBuf<std::uint32_t>> moe_sel_ids_pinned;
    std::vector<PinnedBuf<std::uint32_t>> moe_miss_ids_pinned;
    std::vector<PinnedBuf<float>> moe_miss_w_pinned;
    // Per-layer pinned staging for PLE input emb (graph-safe).
    std::vector<PinnedBuf<float>> ple_emb_host_by_layer;

    // SYCL command_graph capture/replay state (slot 0 = full logits, slot 1 = greedy argmax).
    using SyclGraphMod = sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::modifiable>;
    using SyclGraphExec = sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::executable>;
    struct CapturedGraph {
        bool valid = false;
        std::optional<SyclGraphExec> exec;
        std::optional<SyclGraphExec> pre_ple_exec;
        int split_before_layer = -1;
        bool argmax_mode = false;
        std::size_t min_qsa_kv_cap = 0;
        std::size_t min_qsa_mask_cap = 0;
        float lam = 0.0f;
        int prot = 0;
        int hc = 0;
        int embd = 0;
        int hc_lr = 0;
        int vocab = 0;
        bool has_snap_in_graph = false;
        bool is_pingpong = false;
    };
    CapturedGraph graph_slots[2][2]; // [argmax_mode][src_bank]
    struct VerifyGraphSlot {
        std::optional<SyclGraphExec> exec;
        int vocab = 0;
        float lam = 0.0f;
        int prot = 0;
        std::size_t min_qsa_kv_cap = 0;
        std::size_t min_qsa_mask_cap = 0;
        bool df_ready = false;
        bool df_tap_mean = false;
        void* scratch_ptr = nullptr;
        bool valid = false;
    };
    VerifyGraphSlot verify_graphs_[9][2][2]; // [M in 0..8][bank][want_argmax]
    struct DfDraftGraphSlot {
        std::optional<SyclGraphExec> exec;
        int vocab = 0;
        bool use_w4a8 = false;
        bool is_glimpse = false;
        void* scratch_ptr = nullptr;
        bool valid = false;
    };
    DfDraftGraphSlot df_draft_graphs_[9]; // [B in 0..8]

    void clear_dflash_graphs() {
        for (int b = 0; b < 9; ++b) {
            df_draft_graphs_[b].valid = false;
            df_draft_graphs_[b].exec.reset();
        }
    }
    std::optional<SyclGraphMod> active_mod_graph;
    std::optional<SyclGraphExec> pending_pre_ple_exec;
    CapturedGraph pending_graph_meta;
    int pending_graph_slot = 0;
    bool use_command_graph = true;
    bool use_ple_overlap = true;
    bool graph_recording = false;
    bool graph_buffers_warmed = false;
    bool graph_warned_disabled = false;

    void clear_graphs() {
        const bool any_active =
            active_mod_graph.has_value() || pending_pre_ple_exec.has_value() ||
            graph_slots[0][0].valid || graph_slots[0][1].valid ||
            graph_slots[1][0].valid || graph_slots[1][1].valid ||
            graph_recording;
        if (any_active) {
            try { get_sycl_queue().wait(); } catch (...) {}
        }
        for (int i = 0; i < 2; ++i) {
            for (int b = 0; b < 2; ++b) {
                graph_slots[i][b].valid = false;
                graph_slots[i][b].exec.reset();
                graph_slots[i][b].pre_ple_exec.reset();
                graph_slots[i][b].split_before_layer = -1;
                graph_slots[i][b].is_pingpong = false;
            }
        }
        for (int m = 0; m < 9; ++m) {
            for (int b = 0; b < 2; ++b) {
                for (int a = 0; a < 2; ++a) {
                    verify_graphs_[m][b][a].valid = false;
                    verify_graphs_[m][b][a].exec.reset();
                }
            }
        }
        clear_dflash_graphs();
        pending_pre_ple_exec.reset();
        active_mod_graph.reset();
        graph_recording = false;
        recording_src_bank = state_bank;
    }

    bool dbg_disable_moe_gpu = false;
    bool dbg_disable_ple_gpu = false;
    bool dbg_disable_qsa_gpu = false;
    bool dbg_hcfuse = false;
    bool use_hc3 = true;
    bool dbg_timing = false;
    bool subprofile = false;
    mutable Qwen4Subprofile subprof{};
    bool prof_active() const { return subprofile && current_pos >= 4 && !graph_recording; }

    // Cached PLE embedding table metadata (avoids 16x linear find_tensor scans/token).
    const std::uint8_t* ple_table_base = nullptr;
    GGMLType ple_table_type = GGMLType::F32;
    std::size_t ple_table_cols = 0;
    std::size_t ple_table_row_bytes = 0;
    std::size_t ple_table_rows = 0;

    // Last seen token position for diagnostics.
    std::int64_t last_seen_pos = -1;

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
    mutable std::mutex ram_cache_mu;

    // GPU GDN staging buffers (state/hist live in contiguous pools above).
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

    // GPU QSA KV caches (fp32 or KV-Q8) per layer and staging buffers.
    struct QsaLayer {
        std::unique_ptr<Buffer> k, v;
        std::unique_ptr<Buffer> k_code, v_code, k_scale, v_scale;
        std::size_t cap_tok = 0;
        std::size_t scale_stride = 0;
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
    bool zero_d2h = false;
    Buffer lm_top64_val_dev, lm_top64_idx_dev;
    PinnedBuf<float> lm_top64_val_host;
    PinnedBuf<std::int32_t> lm_top64_idx_host;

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
    void ensure_qsa_kv(QsaLayer& L, std::size_t pos, std::size_t total_tok,
                       std::size_t kv_dim, int n_kv, int hd) {
        const std::size_t ng = (static_cast<std::size_t>(hd) + 63u) / 64u;
        L.scale_stride = static_cast<std::size_t>(std::max(n_kv, 1)) * std::max<std::size_t>(ng, 1);
        const std::size_t scale_per_tok = L.scale_stride;
        const bool q8 = qsa_kv_q8;
        if (L.cap_tok >= total_tok) return;
        const std::size_t new_cap = std::max<std::size_t>({total_tok + 256, L.cap_tok * 2, std::size_t(512)});
        if (q8) {
            auto new_kc = std::make_unique<Buffer>(new_cap * kv_dim * sizeof(std::int8_t));
            auto new_vc = std::make_unique<Buffer>(new_cap * kv_dim * sizeof(std::int8_t));
            auto new_ks = std::make_unique<Buffer>(new_cap * scale_per_tok * sizeof(std::uint16_t));
            auto new_vs = std::make_unique<Buffer>(new_cap * scale_per_tok * sizeof(std::uint16_t));
            if (L.k_code && L.v_code && L.cap_tok > 0 && pos > 0) {
                const std::size_t copy_tok = std::min<std::size_t>(pos, L.cap_tok);
                auto& q = get_sycl_queue();
                q.memcpy(new_kc->data(), L.k_code->data(), copy_tok * kv_dim * sizeof(std::int8_t));
                q.memcpy(new_vc->data(), L.v_code->data(), copy_tok * kv_dim * sizeof(std::int8_t));
                if (L.k_scale && L.v_scale) {
                    q.memcpy(new_ks->data(), L.k_scale->data(), copy_tok * scale_per_tok * sizeof(std::uint16_t));
                    q.memcpy(new_vs->data(), L.v_scale->data(), copy_tok * scale_per_tok * sizeof(std::uint16_t));
                }
                q.wait();
            }
            L.k_code = std::move(new_kc);
            L.v_code = std::move(new_vc);
            L.k_scale = std::move(new_ks);
            L.v_scale = std::move(new_vs);
            L.k.reset();
            L.v.reset();
        } else {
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
            L.k_code.reset(); L.v_code.reset(); L.k_scale.reset(); L.v_scale.reset();
        }
        L.cap_tok = new_cap;
    }

    // Enqueue HC mix reading `hc_res_dev`, leaving `hc_inject`, optional `hc_mixed` (f32),
    // and `out_f16` (fp16) on device with zero waits.
    bool enqueue_hc_mix_dev(const std::string& prefix, const float* w_norm, bool has_inject,
                            int hc, int embd, int hc_lr, float eps,
                            bool write_f32, std::uint16_t* out_f16,
                            double* hc_total_sink = nullptr,
                            bool prof_hc_parts = false) {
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
        const bool do_prof = (hc_total_sink != nullptr && prof_active());
        double tp0 = 0.0;
        if (do_prof) { get_sycl_queue().wait(); tp0 = subprof_now_ms(); }
        if (dbg_hcfuse) {
            kernel_hc_xn_wd_q4_f32(static_cast<const float*>(hc_res_dev.data()), w_norm_dev,
                                   static_cast<float*>(hc_x_f32.data()),
                                   static_cast<const std::uint32_t*>(wd.packed.data()),
                                   static_cast<const std::uint16_t*>(wd.scales.data()),
                                   static_cast<float*>(hc_down_out.data()),
                                   hc, embd, n_total, eps);
            kernel_hc_up_mix_q4_f32(static_cast<const float*>(hc_down_out.data()),
                                    static_cast<const float*>(hc_x_f32.data()),
                                    static_cast<const std::uint32_t*>(wu.packed.data()),
                                    static_cast<const std::uint16_t*>(wu.scales.data()),
                                    static_cast<float*>(hc_inject.data()),
                                    write_f32 ? static_cast<float*>(hc_mixed.data()) : nullptr,
                                    out_f16, hc, embd, hc_lr, has_inject);
        } else if (use_hc3) {
            kernel_hc_xn_f32_f16(static_cast<const float*>(hc_res_dev.data()), w_norm_dev,
                                 static_cast<float*>(hc_x_f32.data()),
                                 static_cast<std::uint16_t*>(hc_x_f16.data()), hc, embd, eps);
            double tp1 = 0.0;
            if (do_prof && prof_hc_parts) {
                get_sycl_queue().wait();
                tp1 = subprof_now_ms();
                subprof.ffn_hc_xn_ms += tp1 - tp0;
            }
            kernel_hc_wd_post_q4_f16(static_cast<const std::uint16_t*>(hc_x_f16.data()),
                                     static_cast<const std::uint32_t*>(wd.packed.data()),
                                     static_cast<const std::uint16_t*>(wd.scales.data()),
                                     static_cast<std::uint16_t*>(hc_lo_f16.data()),
                                     static_cast<float*>(hc_inject.data()),
                                     hc, embd, hc_lr, has_inject);
            double tp2 = 0.0;
            if (do_prof && prof_hc_parts) {
                get_sycl_queue().wait();
                tp2 = subprof_now_ms();
                subprof.ffn_hc_wd_ms += tp2 - tp1;
            }
            static const bool hc_fused_m1 = []() {
                const char* e = bm_getenv_cstr("BATTLEMAGE_HC_FUSED_M1");
                return e && e[0] == '1';
            }();
            if (hc_fused_m1) {
                kernel_hc_wu_mix_batch_q4_f16(static_cast<const std::uint16_t*>(hc_lo_f16.data()),
                                              static_cast<const float*>(hc_x_f32.data()),
                                              static_cast<const std::uint32_t*>(wu.packed.data()),
                                              static_cast<const std::uint16_t*>(wu.scales.data()),
                                              write_f32 ? static_cast<float*>(hc_mixed.data()) : nullptr,
                                              out_f16, 1, hc, embd, hc_lr);
            } else {
                kernel_hc_wu_mix_q4_f16(static_cast<const std::uint16_t*>(hc_lo_f16.data()),
                                        static_cast<const float*>(hc_x_f32.data()),
                                        static_cast<const std::uint32_t*>(wu.packed.data()),
                                        static_cast<const std::uint16_t*>(wu.scales.data()),
                                        write_f32 ? static_cast<float*>(hc_mixed.data()) : nullptr,
                                        out_f16, hc, embd, hc_lr);
            }
            if (do_prof && prof_hc_parts) {
                get_sycl_queue().wait();
                const double tp3 = subprof_now_ms();
                subprof.ffn_hc_wu_ms += tp3 - tp2;
            }
        } else {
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
        }
        if (do_prof) {
            get_sycl_queue().wait();
            *hc_total_sink += subprof_now_ms() - tp0;
        }
        return true;
    }

    const QsaFullState* resolve_qsa_full(int il) {
        if (qsa_full.empty()) qsa_full.resize(static_cast<std::size_t>(n_layers));
        auto& qs = qsa_full[static_cast<std::size_t>(il)];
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

    const PleLayerDev* resolve_ple_dev(int il) {
        if (ple_dev.empty()) ple_dev.resize(static_cast<std::size_t>(n_layers));
        auto& p = ple_dev[static_cast<std::size_t>(il)];
        if (!p.resolved) {
            const std::string lpfx = "blk." + std::to_string(il) + ".";
            auto itk = resident.find(lpfx + "ple_key.weight");
            auto itv = resident.find(lpfx + "ple_value.weight");
            if (itk == resident.end() || itv == resident.end()) return nullptr;
            p.w_key = &itk->second;
            p.w_value = &itv->second;
            p.resolved = true;
        }
        return &p;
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
        {
            std::lock_guard<std::mutex> lk(ram_cache_mu);
            auto it = ram_cache.find(key);
            if (it != ram_cache.end()) {
                ram_lru.erase(it->second.lru_it);
                ram_lru.push_back(key);
                it->second.lru_it = std::prev(ram_lru.end());
                ++ram_hits;
                if (hold) *hold = it->second.data;
                return it->second.data.get();
            }
        }
        if (len > ram_budget) return model->tensor_raw_ptr(tname, off, len);
        auto buf = std::shared_ptr<std::uint8_t[]>(new std::uint8_t[len]);
        if (const std::uint8_t* p = model->tensor_raw_ptr(tname, off, len)) {
            std::memcpy(buf.get(), p, len);
        } else {
            std::vector<std::uint8_t> tmp;
            if (!model->load_tensor_raw_range(tname, off, len, tmp)) return nullptr;
            std::memcpy(buf.get(), tmp.data(), len);
        }
        const std::uint8_t* ptr = buf.get();
        {
            std::lock_guard<std::mutex> lk(ram_cache_mu);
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
            while (ram_bytes + len > ram_budget && !ram_lru.empty()) {
                const std::uint64_t old = ram_lru.front();
                ram_lru.pop_front();
                auto oit = ram_cache.find(old);
                if (oit != ram_cache.end()) {
                    ram_bytes -= oit->second.size;
                    ram_cache.erase(oit);
                }
            }
            ram_lru.push_back(key);
            RamEntry e;
            e.data = buf;
            e.size = len;
            e.lru_it = std::prev(ram_lru.end());
            ram_bytes += len;
            ram_cache.emplace(key, std::move(e));
        }
        if (hold) *hold = std::move(buf);
        return ptr;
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

    // Transcode one expert's 3 GGUF quant slices to BMG-Q4 (or BMG-Q2 in all-Q2 mode) into `dst_host`.
    // Thread-safe (reads only immutable model metadata + ram_cache under external serialization;
    // callers pre-load raw slices or pass cache_ram=false for mmap reads).
    bool transcode_expert_host(int il, int ex, std::uint8_t* dst_host, bool cache_ram) {
        const LayerSlots& L = layer_slots[static_cast<std::size_t>(il)];
        const LayerSrcTypes& st = layer_src_types[static_cast<std::size_t>(il)];
        const bool q2 = (expert_q2_mode == 2) && L.q2_slot_size > 0;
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
        const std::size_t slot_tot = q2 ? L.q2_slot_size : L.slot_size;
        const Part parts[3] = {
            {0, st.g, L.g_rows, L.g_cols, raw_sz[0], q2 ? L.q2_g_off : L.g_off, q2 ? L.q2_g_packed_bytes : L.g_packed_bytes},
            {1, st.u, L.u_rows, L.u_cols, raw_sz[1], q2 ? L.q2_u_off : L.u_off, q2 ? L.q2_u_packed_bytes : L.u_packed_bytes},
            {2, st.d, L.d_rows, L.d_cols, raw_sz[2], q2 ? L.q2_d_off : L.d_off, q2 ? L.q2_d_packed_bytes : L.d_packed_bytes},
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
        std::memset(dst_host, 0, slot_tot);
        for (int k = 0; k < 3; ++k) {
            if (q2) {
                transcode_gguf_to_bmg_q2(
                    parts[k].src_type, rawp[k], parts[k].rows, parts[k].cols,
                    reinterpret_cast<std::uint32_t*>(dst_host + parts[k].dst_off),
                    reinterpret_cast<std::uint16_t*>(dst_host + parts[k].dst_off + parts[k].dst_packed_bytes));
            } else {
                transcode_gguf_to_bmg_q4(
                    parts[k].src_type, rawp[k], parts[k].rows, parts[k].cols,
                    reinterpret_cast<std::uint32_t*>(dst_host + parts[k].dst_off),
                    reinterpret_cast<std::uint16_t*>(dst_host + parts[k].dst_off + parts[k].dst_packed_bytes));
            }
        }
        return true;
    }

    // Transcode a single tensor part (0=gate, 1=up, 2=down) of an expert into `dst_host`.
    // Safe to call concurrently for different `dst_host` / different `part` values.
    bool transcode_expert_host_part(int il, int ex, std::uint8_t* dst_host, int part, bool cache_ram) {
        const LayerSlots& L = layer_slots[static_cast<std::size_t>(il)];
        const LayerSrcTypes& st = layer_src_types[static_cast<std::size_t>(il)];
        const bool q2 = (expert_q2_mode == 2) && L.q2_slot_size > 0;
        const auto raw_geom = [](GGMLType ty, std::size_t rows, std::size_t cols,
                                 std::size_t& row_bytes, std::size_t& bytes) -> bool {
            const std::size_t bs = GGUFReader::ggml_type_block_size(ty);
            const std::size_t bb = GGUFReader::ggml_type_block_bytes(ty);
            if (bs == 0 || (cols % bs) != 0) return false;
            row_bytes = (cols / bs) * bb;
            bytes = rows * row_bytes;
            return true;
        };
        GGMLType src_type = st.g;
        std::size_t rows = L.g_rows, cols = L.g_cols, dst_off = q2 ? L.q2_g_off : L.g_off,
                    dst_pb = q2 ? L.q2_g_packed_bytes : L.g_packed_bytes;
        std::size_t off1 = q2 ? L.q2_u_off : L.u_off, off2 = q2 ? L.q2_d_off : L.d_off;
        std::size_t slot_tot = q2 ? L.q2_slot_size : L.slot_size;
        if (part == 1) { src_type = st.u; rows = L.u_rows; cols = L.u_cols; dst_off = off1;
                         dst_pb = q2 ? L.q2_u_packed_bytes : L.u_packed_bytes; }
        else if (part == 2) { src_type = st.d; rows = L.d_rows; cols = L.d_cols; dst_off = off2;
                              dst_pb = q2 ? L.q2_d_packed_bytes : L.d_packed_bytes; }
        std::size_t raw_rb = 0, raw_sz = 0;
        if (!raw_geom(src_type, rows, cols, raw_rb, raw_sz) || raw_sz == 0) return false;
        const std::string tname = expert_tensor_name(il, part);
        const std::uint64_t src_off = static_cast<std::uint64_t>(ex) * raw_sz;
        std::shared_ptr<std::uint8_t[]> hold;
        const std::uint8_t* rawp = nullptr;
        if (cache_ram) {
            rawp = get_ram_slice(tname, il, ex, part, src_off, raw_sz, &hold, true);
        } else {
            rawp = model->tensor_raw_ptr(tname, src_off, raw_sz);
            if (!rawp) rawp = get_ram_slice(tname, il, ex, part, src_off, raw_sz, &hold, true);
        }
        if (!rawp) return false;
        const std::size_t groups = cols / 32;
        const std::size_t raw_pb = rows * groups * (q2 ? 8 : 16);
        // Zero this part's own disjoint range [dst_off, part_end) only (safe for parallel
        // 3-part transcode across threads — never clears sibling parts).
        const std::size_t part_end = (part == 0) ? off1
                                    : (part == 1) ? off2
                                                  : slot_tot;
        if (part_end > dst_off) {
            std::memset(dst_host + dst_off, 0, part_end - dst_off);
        }
        if (raw_pb < dst_pb) {
            std::memset(dst_host + dst_off + raw_pb, 0, dst_pb - raw_pb);
        }
        if (q2) {
            transcode_gguf_to_bmg_q2(
                src_type, rawp, rows, cols,
                reinterpret_cast<std::uint32_t*>(dst_host + dst_off),
                reinterpret_cast<std::uint16_t*>(dst_host + dst_off + dst_pb));
        } else {
            transcode_gguf_to_bmg_q4(
                src_type, rawp, rows, cols,
                reinterpret_cast<std::uint32_t*>(dst_host + dst_off),
                reinterpret_cast<std::uint16_t*>(dst_host + dst_off + dst_pb));
        }
        return true;
    }

    // Transcode one expert's 3 GGUF quant slices to BMG-Q4/Q2 and copy into slot `slot` of layer `il`.
    bool copy_expert_to_slot(int il, int ex, int slot, bool cache_ram) {
        LayerSlots& L = layer_slots[static_cast<std::size_t>(il)];
        const bool q2 = (expert_q2_mode == 2) && L.q2_slot_size > 0;
        const std::size_t slot_sz = q2 ? L.q2_slot_size : L.slot_size;
        const std::uint64_t slot_base = (q2 ? L.q2_base_off : L.base_off) +
                                        static_cast<std::uint64_t>(slot) * slot_sz;
        auto& q = get_sycl_queue();
        std::uint8_t* arena = static_cast<std::uint8_t*>(raw_arena->data());
        std::vector<std::uint8_t> host(slot_sz);
        if (!transcode_expert_host(il, ex, host.data(), cache_ram)) return false;
        q.memcpy(arena + slot_base, host.data(), slot_sz).wait();
        return true;
    }

    bool is_expert_resident(int il, int ex) const {
        if (il < 0 || il >= n_layers || ex < 0 || ex >= n_experts) return false;
        const LayerSlots& L = layer_slots[static_cast<std::size_t>(il)];
        if (L.expert_slot[static_cast<std::size_t>(ex)] >= 0) return true;
        if (static_cast<std::size_t>(ex) < L.expert_q3_slot.size() &&
            L.expert_q3_slot[static_cast<std::size_t>(ex)] >= 0) return true;
        return static_cast<std::size_t>(ex) < L.expert_q2_slot.size() &&
               L.expert_q2_slot[static_cast<std::size_t>(ex)] >= 0;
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
                const bool q2 = (expert_q2_mode == 2) && L.q2_slot_size > 0;
                r.packed.resize(q2 ? L.q2_slot_size : L.slot_size);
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
            const bool q2 = (expert_q2_mode == 2) && L.q2_slot_size > 0;
            const std::size_t slot_sz = q2 ? L.q2_slot_size : L.slot_size;
            if (exp_disk_open && r.packed.size() == L.slot_size) {
                append_expert_to_disk(r.il, r.ex, r.packed.data(), L.slot_size);
            } else if (q2 && exp_q2_disk_open && r.packed.size() == slot_sz) {
                append_q2_expert_to_disk(r.il, r.ex, r.packed.data(), slot_sz);
            }
            if (L.expert_slot[static_cast<std::size_t>(r.ex)] >= 0 ||
                (static_cast<std::size_t>(r.ex) < L.expert_q3_slot.size() &&
                 L.expert_q3_slot[static_cast<std::size_t>(r.ex)] >= 0) ||
                (static_cast<std::size_t>(r.ex) < L.expert_q2_slot.size() &&
                 L.expert_q2_slot[static_cast<std::size_t>(r.ex)] >= 0)) {
                r.packed.clear();
                r.packed.shrink_to_fit();
                continue;
            }
            int slot = -1;
            if (q2) {
                for (int s = 0; s < L.n_q2_slots; ++s) {
                    if (L.q2_owner[static_cast<std::size_t>(s)] < 0) { slot = s; break; }
                }
                if (slot < 0) {
                    // No free Q2 slot; park in pinned spillover if space.
                    if (spill_n_slots > 0 && spill_is_q2 && r.packed.size() == slot_sz) {
                        spill_insert(r.il, r.ex, r.packed.data(), slot_sz);
                    }
                    r.packed.clear();
                    r.packed.shrink_to_fit();
                    if (idx < promo_inflight.size()) promo_inflight[idx] = 0;
                    continue;
                }
                const std::uint64_t slot_base = L.q2_base_off + static_cast<std::uint64_t>(slot) * slot_sz;
                auto* arena = static_cast<std::uint8_t*>(raw_arena->data());
                get_sycl_queue().memcpy(arena + slot_base, r.packed.data(), slot_sz).wait();
                r.packed.clear();
                r.packed.shrink_to_fit();
                L.q2_owner[static_cast<std::size_t>(slot)] = r.ex;
                L.expert_q2_slot[static_cast<std::size_t>(r.ex)] = slot;
                slot_table_dirty = true;
                ++raw_resident_experts;
                ++promotes;
                continue;
            }
            if (L.n_slots <= 0 || !raw_arena) {
                r.packed.clear();
                r.packed.shrink_to_fit();
                continue;
            }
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
            slot_table_dirty = true;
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
        if (il < 0 || il >= n_layers || ex < 0 || ex >= n_experts) return;
        const LayerSlots& L = layer_slots[static_cast<std::size_t>(il)];
        if ((L.n_slots <= 0 && L.n_q2_slots <= 0) || L.expert_slot[static_cast<std::size_t>(ex)] >= 0 ||
            (static_cast<std::size_t>(ex) < L.expert_q3_slot.size() &&
             L.expert_q3_slot[static_cast<std::size_t>(ex)] >= 0) ||
            (static_cast<std::size_t>(ex) < L.expert_q2_slot.size() &&
             L.expert_q2_slot[static_cast<std::size_t>(ex)] >= 0)) {
            return;
        }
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
        if (static_cast<std::size_t>(ex) < L.expert_q3_slot.size() &&
            L.expert_q3_slot[static_cast<std::size_t>(ex)] >= 0) return true;
        if (static_cast<std::size_t>(ex) < L.expert_q2_slot.size() &&
            L.expert_q2_slot[static_cast<std::size_t>(ex)] >= 0) return true;
        const bool q2 = (expert_q2_mode == 2) && L.n_q2_slots > 0;
        if (!q2 && L.n_slots <= 0) return false;
        if (q2 && L.n_q2_slots <= 0) return false;
        if (!raw_arena) return false;
        slot_table_dirty = true;
        int slot = -1;
        if (q2) {
            for (int s = 0; s < L.n_q2_slots; ++s) {
                if (L.q2_owner[static_cast<std::size_t>(s)] < 0) { slot = s; break; }
            }
            if (slot < 0) return false;
            if (!copy_expert_to_slot(il, ex, slot, true)) return false;
            L.q2_owner[static_cast<std::size_t>(slot)] = ex;
            L.expert_q2_slot[static_cast<std::size_t>(ex)] = slot;
            ++raw_resident_experts;
            ++promotes;
            return true;
        }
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

    void prefill_hc_mix_chunk(const std::string& prefix, const float* w_norm,
                              int M, int hc, int embd, int hc_lr, bool has_inject, float eps,
                              double* prof_sink = nullptr) {
        const double thc0 = (prof_sink && pre_prof) ? subprof_now_ms() : 0.0;
        auto hc_it = hc_cache.find(prefix);
        const ResidentW* wd_p = nullptr;
        const ResidentW* wu_p = nullptr;
        if (hc_it == hc_cache.end()) {
            const std::string down_name = has_inject ? (prefix + "down_inject.weight") : (prefix + "down.weight");
            auto it_d = resident.find(down_name);
            auto it_u = resident.find(prefix + "up.weight");
            if (it_d == resident.end() || it_u == resident.end()) return;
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
        const std::size_t n_total = static_cast<std::size_t>(hc_lr) + (has_inject ? static_cast<std::size_t>(hc) : 0);
        auto nit = hc_norm_dev.find(prefix);
        if (nit == hc_norm_dev.end() || nit->second->size() < hc_dim * sizeof(float)) {
            auto buf = std::make_unique<Buffer>(hc_dim * sizeof(float));
            buf->host_to_device(w_norm, hc_dim * sizeof(float));
            hc_norm_dev[prefix] = std::move(buf);
            nit = hc_norm_dev.find(prefix);
        }
        const float* w_norm_dev = static_cast<const float*>(nit->second->data());
        const std::size_t mc = static_cast<std::size_t>(std::max(M, 8));
        bool grew = false;
        auto grow_hc = [&](Buffer& b, std::size_t need) {
            if (b.size() < need) {
                clear_graphs();
                b = Buffer(need);
                grew = true;
            }
        };
        grow_hc(pre_hc_xn_f32, mc * hc_dim * sizeof(float));
        grow_hc(pre_hc_xn_f16, mc * hc_dim * sizeof(uint16_t));
        grow_hc(pre_hc_down, mc * n_total * sizeof(float));
        grow_hc(pre_hc_lo_f16, mc * static_cast<std::size_t>(hc_lr) * sizeof(uint16_t));
        grow_hc(pre_hc_gate, mc * hc_dim * sizeof(float));
        grow_hc(pre_hc_mixed_f32, mc * static_cast<std::size_t>(embd) * sizeof(float));
        grow_hc(pre_hc_mixed_f16, mc * static_cast<std::size_t>(embd) * sizeof(uint16_t));
        grow_hc(pre_inject, mc * static_cast<std::size_t>(hc) * sizeof(float));
        if (grew) clear_graphs();
        kernel_hc_xn_batch_f32_f16(pre_res_slice_base ? pre_res_slice_base
                                                       : static_cast<const float*>(pre_hc_res_dev.data()),
                                   w_norm_dev,
                                   static_cast<float*>(pre_hc_xn_f32.data()),
                                   static_cast<std::uint16_t*>(pre_hc_xn_f16.data()),
                                   M, hc, embd, eps);
        kernel_linear_q4_w4a8_f16_f32(static_cast<const std::uint16_t*>(pre_hc_xn_f16.data()),
                                      static_cast<const std::uint32_t*>(wd.packed.data()),
                                      static_cast<const std::uint16_t*>(wd.scales.data()),
                                      static_cast<float*>(pre_hc_down.data()),
                                      mc, wd.cols, wd.rows);
        kernel_hc_down_post_batch_f32(static_cast<const float*>(pre_hc_down.data()),
                                      static_cast<std::uint16_t*>(pre_hc_lo_f16.data()),
                                      static_cast<float*>(pre_inject.data()),
                                      M, hc, hc_lr, has_inject);
        kernel_linear_q4_w4a8_f16_f32(static_cast<const std::uint16_t*>(pre_hc_lo_f16.data()),
                                      static_cast<const std::uint32_t*>(wu.packed.data()),
                                      static_cast<const std::uint16_t*>(wu.scales.data()),
                                      static_cast<float*>(pre_hc_gate.data()),
                                      mc, wu.cols, wu.rows);
        kernel_hc_mix_final_batch_f32(static_cast<const float*>(pre_hc_xn_f32.data()),
                                      static_cast<const float*>(pre_hc_gate.data()),
                                      static_cast<float*>(pre_hc_mixed_f32.data()),
                                      static_cast<std::uint16_t*>(pre_hc_mixed_f16.data()),
                                      M, hc, embd);
        if (prof_sink && pre_prof) {
            get_sycl_queue().wait();
            *prof_sink += subprof_now_ms() - thc0;
        }
    }

    void warm_fill_from_usage() {
        // Double-buffered warm-fill at startup: read disk-cached experts sorted by file offset
        // directly into alternating pinned staging buffers so NVMe reads overlap with async H2D DMA.
        if (!raw_arena || usage.empty()) return;
        if (!pool) pool = std::make_unique<ExpertPool>(std::max(1u, std::thread::hardware_concurrency()));
        const auto t0 = std::chrono::high_resolution_clock::now();
        std::vector<std::pair<float, int>> cand(static_cast<std::size_t>(n_experts));
        std::size_t filled = 0, filled_q3 = 0, filled_q2 = 0, from_disk = 0, transcoded = 0,
                    q3_from_disk = 0, q3_transcoded = 0, q2_from_disk = 0, q2_transcoded = 0, spill_filled = 0;
        std::uint8_t* arena = static_cast<std::uint8_t*>(raw_arena->data());
        auto& q = get_sycl_queue();
        constexpr std::size_t UPLOAD_CHUNK_SLOTS = 32;
        std::size_t max_slot_sz = 0;
        std::size_t max_q3_slot_sz = 0;
        std::size_t max_q2_slot_sz = 0;
        for (int il = 0; il < n_layers; ++il) {
            max_slot_sz = std::max(max_slot_sz, layer_slots[static_cast<std::size_t>(il)].slot_size);
            max_q3_slot_sz = std::max(max_q3_slot_sz, layer_slots[static_cast<std::size_t>(il)].q3_slot_size);
            max_q2_slot_sz = std::max(max_q2_slot_sz, layer_slots[static_cast<std::size_t>(il)].q2_slot_size);
        }
        PinnedBuf<std::uint8_t> stage[2];
        const std::size_t stage_slot_sz = std::max({max_slot_sz, max_q3_slot_sz, max_q2_slot_sz});
        if (stage_slot_sz > 0) {
            stage[0].ensure(UPLOAD_CHUNK_SLOTS * stage_slot_sz);
            stage[1].ensure(UPLOAD_CHUNK_SLOTS * stage_slot_sz);
        }
        sycl::event ev[2];
        bool has_ev[2] = {false, false};
        int buf_idx = 0;
        auto wait_buf = [&](int bi) {
            if (has_ev[bi]) { ev[bi].wait(); has_ev[bi] = false; }
        };

        for (int il = 0; il < n_layers; ++il) {
            LayerSlots& L = layer_slots[static_cast<std::size_t>(il)];
            if (L.n_slots <= 0 && L.n_q3_slots <= 0 && L.n_q2_slots <= 0) continue;
            const float* urow = usage.data() + static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts);
            for (int e = 0; e < n_experts; ++e) cand[static_cast<std::size_t>(e)] = {urow[e], e};
            std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            std::vector<int> picks;
            picks.reserve(static_cast<std::size_t>(std::max(0, L.n_slots)));
            for (const auto& pr : cand) {
                if ((pr.first <= 0.0f && !exp_disk_open) || static_cast<int>(picks.size()) >= L.n_slots) break;
                picks.push_back(pr.second);
            }
            std::vector<int> q3_picks;
            if (L.n_q3_slots > 0 && L.q3_slot_size > 0) {
                q3_picks.reserve(static_cast<std::size_t>(L.n_q3_slots));
                const std::size_t start_idx = picks.size();
                for (std::size_t ci = start_idx; ci < cand.size() && static_cast<int>(q3_picks.size()) < L.n_q3_slots; ++ci) {
                    if (cand[ci].first <= 0.0f && !(exp_q3_disk_open && expert_q3_mode == 2)) break;
                    q3_picks.push_back(cand[ci].second);
                }
            }
            std::vector<int> q2_picks;
            if (L.n_q2_slots > 0 && L.q2_slot_size > 0) {
                q2_picks.reserve(static_cast<std::size_t>(L.n_q2_slots));
                const std::size_t start_idx = picks.size() + q3_picks.size();
                for (std::size_t ci = start_idx;
                     ci < cand.size() && static_cast<int>(q2_picks.size()) < L.n_q2_slots; ++ci) {
                    if (cand[ci].first <= 0.0f && expert_q2_mode != 2) break;
                    q2_picks.push_back(cand[ci].second);
                }
            }
            if (picks.empty() && q3_picks.empty() && q2_picks.empty()) continue;
            struct DiskPick { int ex; std::uint64_t off; };
            std::vector<DiskPick> disk_picks;
            std::vector<int> transcode_picks;
            disk_picks.reserve(picks.size());
            for (int ex : picks) {
                if (has_expert_on_disk(il, ex)) {
                    disk_picks.push_back({ex, expert_disk_offset(il, ex)});
                } else {
                    transcode_picks.push_back(ex);
                }
            }
            // Read cached experts in ascending file-offset order for sequential NVMe bandwidth.
            std::sort(disk_picks.begin(), disk_picks.end(),
                      [](const DiskPick& a, const DiskPick& b) { return a.off < b.off; });
            std::size_t slot_cursor = 0;
            for (std::size_t p0 = 0; p0 < disk_picks.size(); p0 += UPLOAD_CHUNK_SLOTS) {
                const std::size_t pn = std::min(UPLOAD_CHUNK_SLOTS, disk_picks.size() - p0);
                wait_buf(buf_idx);
                std::uint8_t* dst_base = stage[buf_idx].data();
                std::size_t ok_cnt = 0;
                const std::size_t slot_start = slot_cursor;
                for (std::size_t k = 0; k < pn; ++k) {
                    const int ex = disk_picks[p0 + k].ex;
                    if (read_expert_from_disk(il, ex, dst_base + ok_cnt * L.slot_size, L.slot_size)) {
                        const std::size_t sl = slot_start + ok_cnt;
                        L.owner[sl] = ex;
                        L.expert_slot[static_cast<std::size_t>(ex)] = static_cast<int>(sl);
                        ++ok_cnt;
                        ++from_disk;
                        ++filled;
                    } else {
                        transcode_picks.push_back(ex);
                    }
                }
                if (ok_cnt > 0) {
                    ev[buf_idx] = q.memcpy(arena + L.base_off + slot_start * L.slot_size,
                                           dst_base, ok_cnt * L.slot_size);
                    has_ev[buf_idx] = true;
                    slot_cursor += ok_cnt;
                    buf_idx ^= 1;
                }
            }
            // Transcode uncached experts directly into alternating pinned staging buffers.
            if (!transcode_picks.empty()) {
                const LayerSrcTypes& st = layer_src_types[static_cast<std::size_t>(il)];
                for (std::size_t p0 = 0; p0 < transcode_picks.size(); p0 += UPLOAD_CHUNK_SLOTS) {
                    const std::size_t pn = std::min(UPLOAD_CHUNK_SLOTS, transcode_picks.size() - p0);
                    wait_buf(buf_idx);
                    std::uint8_t* dst_base = stage[buf_idx].data();
                    std::vector<int> ok(pn, 1);
                    pool->parallel_for(pn * 3, [&](std::size_t t) {
                        const std::size_t ci = t / 3;
                        const int kind = static_cast<int>(t % 3);
                        const int ex = transcode_picks[p0 + ci];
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
                        if (!raw) { ok[ci] = 0; return; }
                        std::uint8_t* dst = dst_base + ci * L.slot_size;
                        transcode_gguf_to_bmg_q4(
                            ty, raw, rows, cols,
                            reinterpret_cast<std::uint32_t*>(dst + dst_off),
                            reinterpret_cast<std::uint16_t*>(dst + dst_off + dst_pb));
                    });
                    // Compact any failed entries before DMA and append valid ones to disk cache.
                    std::size_t ok_cnt = 0;
                    const std::size_t slot_start = slot_cursor;
                    for (std::size_t ci = 0; ci < pn; ++ci) {
                        if (!ok[ci]) continue;
                        const int ex = transcode_picks[p0 + ci];
                        std::uint8_t* src_p = dst_base + ci * L.slot_size;
                        if (exp_disk_open) append_expert_to_disk(il, ex, src_p, L.slot_size);
                        if (ok_cnt != ci) std::memcpy(dst_base + ok_cnt * L.slot_size, src_p, L.slot_size);
                        const std::size_t sl = slot_start + ok_cnt;
                        L.owner[sl] = ex;
                        L.expert_slot[static_cast<std::size_t>(ex)] = static_cast<int>(sl);
                        ++ok_cnt;
                        ++transcoded;
                        ++filled;
                    }
                    if (ok_cnt > 0) {
                        ev[buf_idx] = q.memcpy(arena + L.base_off + slot_start * L.slot_size,
                                               dst_base, ok_cnt * L.slot_size);
                        has_ev[buf_idx] = true;
                        slot_cursor += ok_cnt;
                        buf_idx ^= 1;
                    }
                }
            }
            // Optional BMG-Q3 warm tier fill (uses separate qwen4-experts.bmgq3 disk cache).
            if (!q3_picks.empty()) {
                std::vector<DiskPick> q3_disk_picks;
                std::vector<int> q3_transcode_picks;
                q3_disk_picks.reserve(q3_picks.size());
                for (int ex : q3_picks) {
                    if (has_q3_expert_on_disk(il, ex)) {
                        q3_disk_picks.push_back({ex, q3_expert_disk_offset(il, ex)});
                    } else {
                        q3_transcode_picks.push_back(ex);
                    }
                }
                std::sort(q3_disk_picks.begin(), q3_disk_picks.end(),
                          [](const DiskPick& a, const DiskPick& b) { return a.off < b.off; });
                std::size_t q3_cursor = 0;
                for (std::size_t p0 = 0; p0 < q3_disk_picks.size(); p0 += UPLOAD_CHUNK_SLOTS) {
                    const std::size_t pn = std::min(UPLOAD_CHUNK_SLOTS, q3_disk_picks.size() - p0);
                    wait_buf(buf_idx);
                    std::uint8_t* dst_base = stage[buf_idx].data();
                    std::size_t ok_cnt = 0;
                    const std::size_t slot_start = q3_cursor;
                    for (std::size_t k = 0; k < pn; ++k) {
                        const int ex = q3_disk_picks[p0 + k].ex;
                        if (read_q3_expert_from_disk(il, ex, dst_base + ok_cnt * L.q3_slot_size, L.q3_slot_size)) {
                            const std::size_t sl = slot_start + ok_cnt;
                            L.q3_owner[sl] = ex;
                            L.expert_q3_slot[static_cast<std::size_t>(ex)] = static_cast<int>(sl);
                            ++ok_cnt;
                            ++q3_from_disk;
                            ++filled_q3;
                        } else {
                            q3_transcode_picks.push_back(ex);
                        }
                    }
                    if (ok_cnt > 0) {
                        ev[buf_idx] = q.memcpy(arena + L.q3_base_off + slot_start * L.q3_slot_size,
                                               dst_base, ok_cnt * L.q3_slot_size);
                        has_ev[buf_idx] = true;
                        q3_cursor += ok_cnt;
                        buf_idx ^= 1;
                    }
                }
                if (!q3_transcode_picks.empty()) {
                    const LayerSrcTypes& st = layer_src_types[static_cast<std::size_t>(il)];
                    for (std::size_t p0 = 0; p0 < q3_transcode_picks.size(); p0 += UPLOAD_CHUNK_SLOTS) {
                        const std::size_t pn = std::min(UPLOAD_CHUNK_SLOTS, q3_transcode_picks.size() - p0);
                        wait_buf(buf_idx);
                        std::uint8_t* dst_base = stage[buf_idx].data();
                        std::memset(dst_base, 0, pn * L.q3_slot_size);
                        std::vector<int> ok(pn, 1);
                        pool->parallel_for(pn * 3, [&](std::size_t t) {
                            const std::size_t ci = t / 3;
                            const int kind = static_cast<int>(t % 3);
                            const int ex = q3_transcode_picks[p0 + ci];
                            GGMLType ty;
                            std::size_t rows, cols;
                            std::uint64_t dst_off, dst_pb;
                            if (kind == 0) { ty = st.g; rows = L.g_rows; cols = L.g_cols; dst_off = L.q3_g_off; dst_pb = L.q3_g_packed_bytes; }
                            else if (kind == 1) { ty = st.u; rows = L.u_rows; cols = L.u_cols; dst_off = L.q3_u_off; dst_pb = L.q3_u_packed_bytes; }
                            else { ty = st.d; rows = L.d_rows; cols = L.d_cols; dst_off = L.q3_d_off; dst_pb = L.q3_d_packed_bytes; }
                            const std::size_t bs = GGUFReader::ggml_type_block_size(ty);
                            const std::size_t bb = GGUFReader::ggml_type_block_bytes(ty);
                            const std::size_t raw_bytes = rows * (cols / bs) * bb;
                            const std::uint8_t* raw = model->tensor_raw_ptr(
                                expert_tensor_name(il, kind), static_cast<std::uint64_t>(ex) * raw_bytes, raw_bytes);
                            if (!raw) { ok[ci] = 0; return; }
                            std::uint8_t* dst = dst_base + ci * L.q3_slot_size;
                            transcode_gguf_to_bmg_q3(
                                ty, raw, rows, cols,
                                reinterpret_cast<std::uint32_t*>(dst + dst_off),
                                reinterpret_cast<std::uint16_t*>(dst + dst_off + dst_pb));
                        });
                        std::size_t ok_cnt = 0;
                        const std::size_t slot_start = q3_cursor;
                        for (std::size_t ci = 0; ci < pn; ++ci) {
                            if (!ok[ci]) continue;
                            const int ex = q3_transcode_picks[p0 + ci];
                            std::uint8_t* src_p = dst_base + ci * L.q3_slot_size;
                            if (exp_q3_disk_open) append_q3_expert_to_disk(il, ex, src_p, L.q3_slot_size);
                            if (ok_cnt != ci) std::memcpy(dst_base + ok_cnt * L.q3_slot_size, src_p, L.q3_slot_size);
                            const std::size_t sl = slot_start + ok_cnt;
                            L.q3_owner[sl] = ex;
                            L.expert_q3_slot[static_cast<std::size_t>(ex)] = static_cast<int>(sl);
                            ++ok_cnt;
                            ++q3_transcoded;
                            ++filled_q3;
                        }
                        if (ok_cnt > 0) {
                            ev[buf_idx] = q.memcpy(arena + L.q3_base_off + slot_start * L.q3_slot_size,
                                                   dst_base, ok_cnt * L.q3_slot_size);
                            has_ev[buf_idx] = true;
                            q3_cursor += ok_cnt;
                            buf_idx ^= 1;
                        }
                    }
                }
            }
            // Optional BMG-Q2 warm tier fill (uses separate qwen4-experts.bmgq2 disk cache).
            if (!q2_picks.empty()) {
                std::vector<DiskPick> q2_disk_picks;
                std::vector<int> q2_transcode_picks;
                q2_disk_picks.reserve(q2_picks.size());
                for (int ex : q2_picks) {
                    if (has_q2_expert_on_disk(il, ex)) {
                        q2_disk_picks.push_back({ex, q2_expert_disk_offset(il, ex)});
                    } else {
                        q2_transcode_picks.push_back(ex);
                    }
                }
                std::sort(q2_disk_picks.begin(), q2_disk_picks.end(),
                          [](const DiskPick& a, const DiskPick& b) { return a.off < b.off; });
                std::size_t q2_cursor = 0;
                for (std::size_t p0 = 0; p0 < q2_disk_picks.size(); p0 += UPLOAD_CHUNK_SLOTS) {
                    const std::size_t pn = std::min(UPLOAD_CHUNK_SLOTS, q2_disk_picks.size() - p0);
                    wait_buf(buf_idx);
                    std::uint8_t* dst_base = stage[buf_idx].data();
                    std::size_t ok_cnt = 0;
                    const std::size_t slot_start = q2_cursor;
                    for (std::size_t k = 0; k < pn; ++k) {
                        const int ex = q2_disk_picks[p0 + k].ex;
                        if (read_q2_expert_from_disk(il, ex, dst_base + ok_cnt * L.q2_slot_size, L.q2_slot_size)) {
                            const std::size_t sl = slot_start + ok_cnt;
                            L.q2_owner[sl] = ex;
                            L.expert_q2_slot[static_cast<std::size_t>(ex)] = static_cast<int>(sl);
                            ++ok_cnt;
                            ++q2_from_disk;
                            ++filled_q2;
                        } else {
                            q2_transcode_picks.push_back(ex);
                        }
                    }
                    if (ok_cnt > 0) {
                        ev[buf_idx] = q.memcpy(arena + L.q2_base_off + slot_start * L.q2_slot_size,
                                               dst_base, ok_cnt * L.q2_slot_size);
                        has_ev[buf_idx] = true;
                        q2_cursor += ok_cnt;
                        buf_idx ^= 1;
                    }
                }
                if (!q2_transcode_picks.empty()) {
                    const LayerSrcTypes& st = layer_src_types[static_cast<std::size_t>(il)];
                    for (std::size_t p0 = 0; p0 < q2_transcode_picks.size(); p0 += UPLOAD_CHUNK_SLOTS) {
                        const std::size_t pn = std::min(UPLOAD_CHUNK_SLOTS, q2_transcode_picks.size() - p0);
                        wait_buf(buf_idx);
                        std::uint8_t* dst_base = stage[buf_idx].data();
                        std::memset(dst_base, 0, pn * L.q2_slot_size);
                        std::vector<int> ok(pn, 1);
                        pool->parallel_for(pn * 3, [&](std::size_t t) {
                            const std::size_t ci = t / 3;
                            const int kind = static_cast<int>(t % 3);
                            const int ex = q2_transcode_picks[p0 + ci];
                            GGMLType ty;
                            std::size_t rows, cols;
                            std::uint64_t dst_off, dst_pb;
                            if (kind == 0) { ty = st.g; rows = L.g_rows; cols = L.g_cols; dst_off = L.q2_g_off; dst_pb = L.q2_g_packed_bytes; }
                            else if (kind == 1) { ty = st.u; rows = L.u_rows; cols = L.u_cols; dst_off = L.q2_u_off; dst_pb = L.q2_u_packed_bytes; }
                            else { ty = st.d; rows = L.d_rows; cols = L.d_cols; dst_off = L.q2_d_off; dst_pb = L.q2_d_packed_bytes; }
                            const std::size_t bs = GGUFReader::ggml_type_block_size(ty);
                            const std::size_t bb = GGUFReader::ggml_type_block_bytes(ty);
                            const std::size_t raw_bytes = rows * (cols / bs) * bb;
                            const std::uint8_t* raw = model->tensor_raw_ptr(
                                expert_tensor_name(il, kind), static_cast<std::uint64_t>(ex) * raw_bytes, raw_bytes);
                            if (!raw) { ok[ci] = 0; return; }
                            std::uint8_t* dst = dst_base + ci * L.q2_slot_size;
                            transcode_gguf_to_bmg_q2(
                                ty, raw, rows, cols,
                                reinterpret_cast<std::uint32_t*>(dst + dst_off),
                                reinterpret_cast<std::uint16_t*>(dst + dst_off + dst_pb));
                        });
                        std::size_t ok_cnt = 0;
                        const std::size_t slot_start = q2_cursor;
                        for (std::size_t ci = 0; ci < pn; ++ci) {
                            if (!ok[ci]) continue;
                            const int ex = q2_transcode_picks[p0 + ci];
                            std::uint8_t* src_p = dst_base + ci * L.q2_slot_size;
                            if (exp_q2_disk_open) append_q2_expert_to_disk(il, ex, src_p, L.q2_slot_size);
                            if (ok_cnt != ci) std::memcpy(dst_base + ok_cnt * L.q2_slot_size, src_p, L.q2_slot_size);
                            const std::size_t sl = slot_start + ok_cnt;
                            L.q2_owner[sl] = ex;
                            L.expert_q2_slot[static_cast<std::size_t>(ex)] = static_cast<int>(sl);
                            ++ok_cnt;
                            ++q2_transcoded;
                            ++filled_q2;
                        }
                        if (ok_cnt > 0) {
                            ev[buf_idx] = q.memcpy(arena + L.q2_base_off + slot_start * L.q2_slot_size,
                                                   dst_base, ok_cnt * L.q2_slot_size);
                            has_ev[buf_idx] = true;
                            q2_cursor += ok_cnt;
                            buf_idx ^= 1;
                        }
                    }
                }
            }
        }
        wait_buf(0);
        wait_buf(1);
        // Pre-fill pinned spillover pool with hottest non-VRAM experts already cached on disk.
        if (spill_n_slots > 0 && ((spill_is_q2 && exp_q2_disk_open) || (!spill_is_q2 && exp_disk_open))) {
            struct SpillCand { float count; int il; int ex; std::uint64_t off; };
            std::vector<SpillCand> scands;
            for (int il = 0; il < n_layers; ++il) {
                const LayerSlots& L = layer_slots[static_cast<std::size_t>(il)];
                const std::size_t sz = spill_is_q2 ? L.q2_slot_size : L.slot_size;
                if (sz == 0 || sz > spill_slot_size) continue;
                const float* urow = usage.data() + static_cast<std::size_t>(il) * static_cast<std::size_t>(n_experts);
                for (int ex = 0; ex < n_experts; ++ex) {
                    if (L.expert_slot[static_cast<std::size_t>(ex)] >= 0) continue;
                    if (static_cast<std::size_t>(ex) < L.expert_q3_slot.size() &&
                        L.expert_q3_slot[static_cast<std::size_t>(ex)] >= 0) continue;
                    if (static_cast<std::size_t>(ex) < L.expert_q2_slot.size() &&
                        L.expert_q2_slot[static_cast<std::size_t>(ex)] >= 0) continue;
                    if (spill_is_q2) {
                        if (!has_q2_expert_on_disk(il, ex)) continue;
                        scands.push_back({urow[ex], il, ex, q2_expert_disk_offset(il, ex)});
                    } else {
                        if (!has_expert_on_disk(il, ex)) continue;
                        scands.push_back({urow[ex], il, ex, expert_disk_offset(il, ex)});
                    }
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
                const std::size_t sz = spill_is_q2
                    ? layer_slots[static_cast<std::size_t>(sc.il)].q2_slot_size
                    : layer_slots[static_cast<std::size_t>(sc.il)].slot_size;
                auto pr = spill_alloc(sc.il, sc.ex);
                if (pr.first >= 0 && pr.second &&
                    (spill_is_q2 ? read_q2_expert_from_disk(sc.il, sc.ex, pr.second, sz)
                                 : read_expert_from_disk(sc.il, sc.ex, pr.second, sz))) {
                    ++spill_filled;
                }
            }
        }
        // Optional one-time full Q2 disk-cache completion (all layers x experts, even usage=0).
        if (expert_q2_mode == 2 && exp_q2_disk_open &&
            bm_getenv_cstr("BATTLEMAGE_Q2_FILL_CACHE") &&
            bm_getenv_cstr("BATTLEMAGE_Q2_FILL_CACHE")[0] == '1') {
            std::size_t filled_missing = 0;
            for (int il = 0; il < n_layers; ++il) {
                const LayerSlots& L = layer_slots[static_cast<std::size_t>(il)];
                if (L.q2_slot_size == 0) continue;
                const LayerSrcTypes& st = layer_src_types[static_cast<std::size_t>(il)];
                std::vector<int> missing;
                for (int ex = 0; ex < n_experts; ++ex) {
                    if (!has_q2_expert_on_disk(il, ex)) missing.push_back(ex);
                }
                for (std::size_t p0 = 0; p0 < missing.size(); p0 += UPLOAD_CHUNK_SLOTS) {
                    const std::size_t pn = std::min(UPLOAD_CHUNK_SLOTS, missing.size() - p0);
                    std::vector<std::uint8_t> tmp(pn * L.q2_slot_size, 0);
                    std::vector<int> ok(pn * 3, 1);
                    pool->parallel_for(pn * 3, [&](std::size_t t) {
                        const std::size_t ci = t / 3;
                        const int kind = static_cast<int>(t % 3);
                        const int ex = missing[p0 + ci];
                        GGMLType ty;
                        std::size_t rows, cols;
                        std::uint64_t dst_off, dst_pb;
                        if (kind == 0) { ty = st.g; rows = L.g_rows; cols = L.g_cols; dst_off = L.q2_g_off; dst_pb = L.q2_g_packed_bytes; }
                        else if (kind == 1) { ty = st.u; rows = L.u_rows; cols = L.u_cols; dst_off = L.q2_u_off; dst_pb = L.q2_u_packed_bytes; }
                        else { ty = st.d; rows = L.d_rows; cols = L.d_cols; dst_off = L.q2_d_off; dst_pb = L.q2_d_packed_bytes; }
                        const std::size_t bs = GGUFReader::ggml_type_block_size(ty);
                        const std::size_t bb = GGUFReader::ggml_type_block_bytes(ty);
                        const std::size_t raw_bytes = rows * (cols / bs) * bb;
                        const std::uint8_t* raw = model->tensor_raw_ptr(
                            expert_tensor_name(il, kind),
                            static_cast<std::uint64_t>(ex) * raw_bytes, raw_bytes);
                        if (!raw) { ok[ci * 3 + kind] = 0; return; }
                        std::uint8_t* dst = tmp.data() + ci * L.q2_slot_size;
                        transcode_gguf_to_bmg_q2(
                            ty, raw, rows, cols,
                            reinterpret_cast<std::uint32_t*>(dst + dst_off),
                            reinterpret_cast<std::uint16_t*>(dst + dst_off + dst_pb));
                    });
                    for (std::size_t ci = 0; ci < pn; ++ci) {
                        if (ok[ci * 3 + 0] && ok[ci * 3 + 1] && ok[ci * 3 + 2] &&
                            append_q2_expert_to_disk(il, missing[p0 + ci],
                                                     tmp.data() + ci * L.q2_slot_size,
                                                     L.q2_slot_size)) {
                            ++filled_missing;
                        }
                    }
                }
            }
            if (verbose) {
                std::cout << "Qwen4GpuBackend: Q2 fill-cache completed " << filled_missing
                          << " missing experts\n";
            }
        }
        flush_expert_disk_index();
        flush_q3_expert_disk_index();
        flush_q2_expert_disk_index();
        raw_resident_experts = filled + filled_q3 + filled_q2;
        slot_table_dirty = true;
        const auto t1 = std::chrono::high_resolution_clock::now();
        if (verbose) {
            std::cout << "Qwen4GpuBackend: warm-filled " << filled << " Q4 VRAM experts ("
                      << from_disk << " from disk, " << transcoded << " transcoded)";
            if (filled_q3 > 0 || expert_q3_mode > 0) {
                std::cout << " + " << filled_q3 << " Q3 VRAM experts ("
                          << q3_from_disk << " from disk, " << q3_transcoded << " transcoded)";
            }
            if (filled_q2 > 0 || expert_q2_mode > 0) {
                std::cout << " + " << filled_q2 << " Q2 VRAM experts ("
                          << q2_from_disk << " from disk, " << q2_transcoded << " transcoded)";
            }
            std::cout << " + " << spill_filled << " pinned spillover experts in "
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
    if (im.verbose && im.pre_prof && im.pre_prof_tokens > 0) {
        const double total = im.pre_prof_emb_ms + im.pre_prof_ple_ms + im.pre_prof_gdn_ms +
                             im.pre_prof_qsa_ms + im.pre_prof_moe_ms + im.pre_prof_lm_ms;
        std::cout << std::fixed << std::setprecision(2)
                  << "[PrefillProfile " << im.pre_prof_tokens << " tok, " << im.pre_prof_chunks << " chunks]"
                  << " wall=" << im.pre_prof_wall_ms
                  << " emb=" << im.pre_prof_emb_ms
                  << " ple=" << im.pre_prof_ple_ms
                  << " gdn=" << im.pre_prof_gdn_ms
                  << " qsa=" << im.pre_prof_qsa_ms
                  << " moe=" << im.pre_prof_moe_ms
                  << " (vram=" << im.pre_prof_moe_vram_ms
                  << " nonvram=" << im.pre_prof_moe_nonvram_ms << ")"
                  << " end=" << im.pre_prof_lm_ms
                  << " sum=" << total << " ms\n";
        std::cout << std::fixed << std::setprecision(2)
                  << "[PrefillProfile Breaks]"
                  << " hc(gdn=" << im.pre_prof_gdn_hc_ms
                  << " qsa=" << im.pre_prof_qsa_hc_ms
                  << " moe=" << im.pre_prof_moe_hc_ms << ")"
                  << " ple(rows=" << im.pre_prof_ple_rows_ms
                  << " gather=" << im.pre_prof_ple_gather_ms
                  << " lin=" << im.pre_prof_ple_lin_ms
                  << " post=" << im.pre_prof_ple_post_ms << ")"
                  << " moe(router=" << im.pre_prof_moe_router_ms
                  << " bucket=" << im.pre_prof_moe_bucket_ms
                  << " epilogue=" << im.pre_prof_moe_epilogue_ms
                  << " h2d_wait=" << im.pre_prof_moe_h2d_wait_ms << ")"
                  << " end_d2d=" << im.pre_prof_end_ms
                  << " lm=" << im.pre_prof_lm_ms
                  << " disk_wb=" << im.pre_prof_disk_wb_ms << "ms(" << im.pre_prof_disk_wb_n << ")\n";
        std::cout << std::fixed << std::setprecision(2)
                  << "[PrefillProfile Unique] unique_nonvram=" << im.pre_prof_unique_nonvram
                  << " total_nonvram=" << im.pre_prof_total_nonvram
                  << " dup=" << (im.pre_prof_total_nonvram >= im.pre_prof_unique_nonvram
                                    ? im.pre_prof_total_nonvram - im.pre_prof_unique_nonvram : 0)
                  << "\n";
        if (im.pre_prof) {
        std::cout << std::fixed << std::setprecision(2)
                  << "[PrefillProfile Emb] alloc=" << im.pre_prof_emb_alloc_ms
                  << " gather=" << im.pre_prof_emb_gather_ms
                  << " h2d=" << im.pre_prof_emb_h2d_ms
                  << " kern=" << im.pre_prof_emb_kern_ms
                  << " bcast=" << im.pre_prof_emb_bcast_ms << " ms\n";
    }
    if (im.pre_prof_w0_gather_ms + im.pre_prof_w0_gateup_ms + im.pre_prof_w0_down_ms > 0.0) {
            std::cout << std::fixed << std::setprecision(2)
                      << "[PrefillProfile W0] gather=" << im.pre_prof_w0_gather_ms
                      << " qx=" << im.pre_prof_w0_qx_ms
                      << " gateup=" << im.pre_prof_w0_gateup_ms
                      << " qa=" << im.pre_prof_w0_qa_ms
                      << " down=" << im.pre_prof_w0_down_ms
                      << " tail=" << im.pre_prof_w0_tail_ms
                      << " accum=" << im.pre_prof_w0_accum_ms
                      << " ms\n";
        }
        if (im.pre_prof_gdn_ms > 0.0) {
            std::cout << std::fixed << std::setprecision(2)
                      << "[PrefillProfile GDN] proj=" << im.pre_prof_gdn_proj_ms
                      << " prep=" << im.pre_prof_gdn_prep_ms
                      << " wy=" << im.pre_prof_gdn_wy_ms
                      << " out=" << im.pre_prof_gdn_out_ms << " ms\n";
        }
        if (im.pre_prof_qsa_ms > 0.0) {
            std::cout << std::fixed << std::setprecision(2)
                      << "[PrefillProfile QSA] proj_idx=" << im.pre_prof_qsa_proj_idx_ms
                      << " proj_qkv=" << im.pre_prof_qsa_proj_qkv_ms
                      << " norm_rope=" << im.pre_prof_qsa_norm_rope_ms
                      << " topk=" << im.pre_prof_qsa_topk_ms
                      << " attn=" << im.pre_prof_qsa_attn_ms
                      << " wo=" << im.pre_prof_qsa_wo_ms << " ms\n";
        }
        if (im.pre_prof_nv_waves > 0) {
            std::cout << "[PrefillProfile NonVram] waves=" << im.pre_prof_nv_waves
                      << " t2=" << im.pre_prof_nv_t2_ms << "ms(" << im.pre_prof_nv_t2_n << ")"
                      << " t3=" << im.pre_prof_nv_t3_ms << "ms(" << im.pre_prof_nv_t3_n << ")"
                      << " t4=" << im.pre_prof_nv_t4_ms << "ms(" << im.pre_prof_nv_t4_n << ")"
                      << " spill=" << im.pre_prof_nv_spill_ms << "ms"
                      << " wait=" << im.pre_prof_nv_wait_ms << "ms"
                      << " disp=" << im.pre_prof_nv_disp_ms << "ms\n";
        }
    }
    if (im.verbose && im.subprofile && im.subprof.tokens_profiled > 0) {
        const auto& sp = im.subprof;
        const double inv = 1.0 / static_cast<double>(sp.tokens_profiled);
        std::cout << std::fixed << std::setprecision(3)
                  << "[Qwen4Subprofile avg over " << sp.tokens_profiled << " tok (pos>=4)]\n"
                  << "  PLE (1L):  rows=" << sp.ple_rows_ms * inv
                  << " prefetch=" << sp.ple_prefetch_ms * inv
                  << " dequant=" << sp.ple_dequant_ms * inv
                  << " h2d_f16=" << sp.ple_h2d_f16_ms * inv
                  << " kv_lin=" << sp.ple_key_val_ms * inv
                  << " post=" << sp.ple_post_ms * inv << " ms\n"
                  << "  FFN (40L): hc=" << sp.ffn_hc_mix_ms * inv
                  << " (xn=" << sp.ffn_hc_xn_ms * inv
                  << " wd=" << sp.ffn_hc_wd_ms * inv
                  << " wu=" << sp.ffn_hc_wu_ms * inv << ")"
                  << " router_gemv=" << sp.ffn_router_gemv_ms * inv
                  << " router_topk=" << sp.ffn_router_topk_ms * inv
                  << " moe_p1=" << sp.ffn_moe_p1_ms * inv
                  << " moe_p2=" << sp.ffn_moe_p2_ms * inv
                  << " miss=" << sp.ffn_moe_miss_ms * inv << " ms\n"
                  << "  QSA (10L): hc=" << sp.qsa_hc_mix_ms * inv
                  << " proj_idx=" << sp.qsa_proj_idx_ms * inv
                  << " proj_qkv=" << sp.qsa_proj_qkv_ms * inv
                  << " prep_norm=" << sp.qsa_prep_norm_ms * inv
                  << " idx_topk=" << sp.qsa_indexer_topk_ms * inv
                  << " attn=" << sp.qsa_attn_ms * inv
                  << " wo_comb=" << sp.qsa_wo_combine_ms * inv << " ms\n"
                  << "  GDN (30L): hc=" << sp.gdn_hc_mix_ms * inv
                  << " proj=" << sp.gdn_proj_ms * inv
                  << " prep=" << sp.gdn_prep_ms * inv
                  << " state=" << sp.gdn_state_ms * inv
                  << " norm_gate=" << sp.gdn_norm_gate_ms * inv
                  << " out_comb=" << sp.gdn_out_combine_ms * inv << " ms\n"
                  << "  LM+SNAP:   hc=" << sp.lm_hc_mix_ms * inv
                  << " head=" << sp.lm_head_ms * inv
                  << " argmax=" << sp.lm_argmax_ms * inv
                  << " graph_snap=" << sp.graph_snap_ms * inv << " ms\n";
    }
}

bool Qwen4GpuBackend::init(const Model* model, std::size_t expert_cache_mb, bool verbose,
                           std::size_t target_ctx) {
    if (!model || !model->is_qwen4()) return false;
    Impl& im = *impl_;
    im.stop_promoter();
    im.stop_disk_writer();
    im.model = model;
    im.verbose = verbose;
    im.target_ctx_hint = target_ctx;
    const std::size_t expert_cache_mb_cap = expert_cache_mb;
    const bool expert_cache_env_set = [&]() {
        if (const char* env = bm_getenv_cstr("BATTLEMAGE_EXPERT_CACHE_MB")) {
            const long v = std::atol(env);
            if (v > 0) {
                expert_cache_mb = static_cast<std::size_t>(v);
                return true;
            }
        }
        return false;
    }();
    const char* lm_env = bm_getenv_cstr("BATTLEMAGE_PREFILL_LAYER_MAJOR");
    const bool layer_major_on = (!lm_env || lm_env[0] != '0');
    if (!expert_cache_env_set && layer_major_on && expert_cache_mb >= 4096) {
        expert_cache_mb -= 256; // legacy fallback reserve for full-prompt residual stream
    }
    im.qsa_kv_q8 = true;
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_QSA_KV_Q8")) im.qsa_kv_q8 = (e[0] != '0');
    im.qsa_sparse_decode = true;
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_QSA_SPARSE_DECODE")) im.qsa_sparse_decode = (e[0] != '0');
    im.qsa_idx_fp16 = im.qsa_sparse_decode && im.qsa_kv_q8;
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_QSA_IDX_FP16")) im.qsa_idx_fp16 = (e[0] != '0') && im.qsa_sparse_decode && im.qsa_kv_q8;
    im.qsa_tile8_union = false;
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_QSA_TILE8_UNION")) im.qsa_tile8_union = (e[0] == '1');
    im.expert_budget = expert_cache_mb * 1024ull * 1024ull;
    const char* ram_env = bm_getenv_cstr("BATTLEMAGE_RAM_CACHE_MB");
    const bool ram_env_set = (ram_env && std::atol(ram_env) > 0);
    im.ram_budget = ram_env_set ? (static_cast<std::size_t>(std::atol(ram_env)) * 1024ull * 1024ull)
                                : default_ram_budget();
    im.bmg_cache_enabled = true;
    if (const char* env = bm_getenv_cstr("BATTLEMAGE_BMG_CACHE")) {
        if (env[0] == '0') im.bmg_cache_enabled = false;
    }
    im.close_expert_disk_cache();
    im.release_spill_pool();
    im.clear_graphs();
    im.graph_buffers_warmed = false;
    im.graph_warned_disabled = false;
    im.gdn_state_pool = Buffer();
    im.gdn_hist_pool = Buffer();
    im.gdn_state_snap_pool = Buffer();
    im.gdn_hist_snap_pool = Buffer();
    im.gdn_state_layer_bytes = 0;
    im.gdn_hist_layer_bytes = 0;
    im.ple_hist_snap.clear();
    im.ple_emb_host_by_layer.clear();
    im.has_snapshot = false;
    im.state_bank = 0;
    im.recording_src_bank = 0;
    im.last_graph_was_pingpong = false;
    im.resident.clear();
    im.hc_cache.clear();
    im.hc_norm_dev.clear();
    im.gdn_static.clear();
    im.qsa_static.clear();
    im.qsa_full.clear();
    im.qsa_layers.clear();
    im.ple_dev.clear();
    im.moe_static.clear();
    im.lm_head_w = nullptr;
    im.layer_slots.clear();
    im.raw_arena.reset();
    im.pre_h2d_queue.reset();
    im.pre_moe_stage_dev_b = Buffer();
    im.mtp_ready_ = false;
    im.mtp_resident_.clear();
    im.mtp_norms_dev_.clear();
    im.mtp_arena_.reset();
    im.mtp_qsa_ = Impl::QsaFullState{};
    im.mtp_kv_len_ = 0;
    im.verify_snap_cap_ = 0;
    im.verify_ple_cap_ = 0;
    im.verify_gdn_state_.clear();
    im.verify_gdn_hist_.clear();
    im.verify_ple_hist_.clear();
    im.verify_ple_pre_hist_.clear();
    im.wide_verify_active_ = false;
    im.wide_verify_M_ = 0;
    im.wide_verify_tokens_.clear();
    im.wide_verify_ple_rows_.clear();
    im.raw_arena_size = 0;
    im.raw_arena_used = 0;
    im.raw_resident_experts = 0;
    im.scratch_base_off = 0;
    im.scratch_slot_size = 0;
    im.scratch_n_slots = 0;
    {
        std::lock_guard<std::mutex> lk(im.ram_cache_mu);
        im.ram_cache.clear();
        im.ram_lru.clear();
        im.ram_bytes = 0;
    }
    im.resident_total = 0;
    im.hits = im.misses = 0;
    im.vram_ex_hits = im.spill_ex_hits = im.disk_ex_hits = im.cpu_ex_misses = 0;
    im.ram_hits = im.ram_misses = 0;
    im.cpu_batches = im.gpu_batches = im.promotes = im.swaps = 0;

    const Qwen4Config& cfg = model->qwen4_config();
    im.n_layers = static_cast<int>(cfg.n_layers);
    im.n_experts = static_cast<int>(cfg.n_expert);
    im.gdn_layer_slot.assign(static_cast<std::size_t>(im.n_layers), -1);
    im.n_gdn_layers = 0;
    for (int il = 0; il < im.n_layers; ++il) {
        const bool recr = il < static_cast<int>(cfg.is_recurrent.size()) &&
                          cfg.is_recurrent[static_cast<std::size_t>(il)] != 0;
        if (recr) im.gdn_layer_slot[static_cast<std::size_t>(il)] = im.n_gdn_layers++;
    }
    im.ple_emb_host_by_layer.resize(static_cast<std::size_t>(im.n_layers));
    im.usage.assign(static_cast<std::size_t>(im.n_layers) * static_cast<std::size_t>(im.n_experts), 0.0f);
    im.model_fingerprint = compute_model_fingerprint(model);

    // Usage and .bmgq4 / .bmgq3 / .bmgq2 disk cache paths: next to the GGUF file.
    im.expert_q3_mode = 0;
    im.expert_q2_mode = 0;
    im.spill_is_q2 = false;
    if (const char* env = bm_getenv_cstr("BATTLEMAGE_EXPERT_Q3")) {
        const int m = std::atoi(env);
        if (m == 1 || m == 2) im.expert_q3_mode = m;
    }
    if (const char* env = bm_getenv_cstr("BATTLEMAGE_EXPERT_Q2")) {
        const int m = std::atoi(env);
        if (m == 1 || m == 2) im.expert_q2_mode = m;
    }
    if (const char* env = bm_getenv_cstr("BATTLEMAGE_EXPERT_MODEL")) {
        std::string mv(env);
        while (!mv.empty() && (mv.back() == ' ' || mv.back() == '\t' || mv.back() == '\r' || mv.back() == '\n')) mv.pop_back();
        if (mv == "q2") { im.expert_q2_mode = 2; im.expert_q3_mode = 0; }
        else if (mv == "q3") { im.expert_q3_mode = 2; im.expert_q2_mode = 0; }
        else if (mv == "q4") { im.expert_q3_mode = 0; im.expert_q2_mode = 0; }
    }
    if (im.expert_q2_mode == 2) im.expert_q3_mode = 0;
    im.expert_q4_hot_frac = 0.50;
    if (const char* env = bm_getenv_cstr("BATTLEMAGE_EXPERT_Q4_HOT_FRAC")) {
        const double f = std::atof(env);
        if (f >= 0.10 && f <= 0.90) im.expert_q4_hot_frac = f;
    }
    std::string base = model->gguf_path();
    im.resident_cache_path.clear();
    im.expert_cache_path.clear();
    im.expert_q3_cache_path.clear();
    im.expert_q2_cache_path.clear();
    im.mtp_res_cache_path_.clear();
    im.spec_mode_ = 0;
    im.spec_draft_k_ = 2;
    im.mtp_req_slots_ = 256;
    im.mtp_perturb_test_ = false;
    im.use_verify_graph_ = true;
    im.verify_safe_cooldown_ = 0;
    if (const char* env = bm_getenv_cstr("BATTLEMAGE_SPEC_MODE")) {
        const int m = std::atoi(env);
        if (m >= 0 && m <= 4) im.spec_mode_ = m;
    }
    bool df_spec_k_set = false;
    if (const char* env = bm_getenv_cstr("BATTLEMAGE_SPEC_DRAFT_K")) {
        const int k = std::atoi(env);
        const int kmax = (im.spec_mode_ == 4) ? 7 : 4;
        if (k >= 1 && k <= kmax) { im.spec_draft_k_ = k; df_spec_k_set = true; }
    }
    if (im.spec_mode_ == 4 && !df_spec_k_set) im.spec_draft_k_ = 7;
    if (const char* env = bm_getenv_cstr("BATTLEMAGE_MTP_EXPERT_SLOTS")) {
        const int s = std::atoi(env);
        if (s >= 8 && s <= 256) im.mtp_req_slots_ = s;
    }
    if (const char* env = bm_getenv_cstr("BATTLEMAGE_MTP_PERTURB_TEST")) {
        im.mtp_perturb_test_ = (env[0] == '1');
    }
    if (const char* env = bm_getenv_cstr("BATTLEMAGE_VERIFY_GRAPH")) {
        im.use_verify_graph_ = (env[0] != '0');
    }
    im.verify_w4a8_ = false;
    if (const char* env = bm_getenv_cstr("BATTLEMAGE_VERIFY_W4A8")) {
        im.verify_w4a8_ = (env[0] == '1');
    }
    im.zero_d2h = false;
    if (const char* env = bm_getenv_cstr("BATTLEMAGE_ZERO_D2H")) {
        im.zero_d2h = (env[0] == '1');
    }
    im.moe_lam_ = 0.0f;
    im.moe_prot_ = 5;
    if (const char* env = bm_getenv_cstr("BATTLEMAGE_MOE_CBIAS")) im.moe_lam_ = std::max(0.0f, std::strtof(env, nullptr));
    if (const char* env = bm_getenv_cstr("BATTLEMAGE_MOE_CPROT")) im.moe_prot_ = std::max(0, std::atoi(env));
    if (!base.empty()) {
        const std::size_t slash = base.find_last_of("/\\");
        if (slash != std::string::npos) base = base.substr(0, slash + 1);
        else base = "";
        im.usage_path = base + "expert-usage.bin";
        im.resident_cache_path = base + "qwen4-resident.bmgq4";
        im.expert_cache_path = base + "qwen4-experts.bmgq4";
        im.expert_q3_cache_path = base + "qwen4-experts.bmgq3";
        im.expert_q2_cache_path = base + "qwen4-experts.bmgq2";
        im.exl3_path = base + "qwen4-experts.bmgexl3";
        im.exl3_wpack_path = base + "qwen4-experts-wpack.bmgexl3";
        im.mtp_res_cache_path_ = base + "qwen4-mtp-res.bmgq4";
        im.mtp_exp_cache_path_ = base + "qwen4-mtp-experts.bmgq4";
    }
    if (const char* env = bm_getenv_cstr("BATTLEMAGE_EXPERT_CACHE_PATH")) {
        if (env[0] == '0') {
            im.expert_cache_path.clear();
            im.expert_q3_cache_path.clear();
            im.expert_q2_cache_path.clear();
        } else if (env[0] != '\0') {
            im.expert_cache_path = env;
            const std::string ep(env);
            if (ep.size() > 6 && ep.substr(ep.size() - 6) == ".bmgq4") {
                im.expert_q3_cache_path = ep.substr(0, ep.size() - 6) + ".bmgq3";
                im.expert_q2_cache_path = ep.substr(0, ep.size() - 6) + ".bmgq2";
            } else {
                im.expert_q3_cache_path = ep + ".bmgq3";
                im.expert_q2_cache_path = ep + ".bmgq2";
            }
        }
    }
    if (const char* env = bm_getenv_cstr("BATTLEMAGE_EXPERT_USAGE")) {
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

    // Phase C (v1.0.0): DXGI-queried dynamic expert arena sizing AFTER resident weights allocate.
    const char* dxgi_env = bm_getenv_cstr("BATTLEMAGE_DXGI_ARENA");
    const bool use_dxgi_arena = (!dxgi_env || dxgi_env[0] != '0');
    if (!expert_cache_env_set && use_dxgi_arena) {
        double free_mb = 0.0, usage_mb = 0.0, budget_mb = 0.0;
        query_dxgi_vram_mb(free_mb, usage_mb, budget_mb);
        if (free_mb > 0.0 && budget_mb > 0.0) {
            double os_margin_mb = 384.0;
            if (const char* e = bm_getenv_cstr("BATTLEMAGE_VRAM_RESERVE_MB")) {
                const double v = std::atof(e);
                if (v >= 0.0) os_margin_mb = v;
            }
            const std::size_t eff_ctx_tmp = std::max<std::size_t>(target_ctx, 4096);
            const double lm_ws_mb = layer_major_on
                ? (eff_ctx_tmp <= 4096 ? 192.0 : (eff_ctx_tmp <= 16384 ? 320.0 : 512.0))
                : 192.0;
            const double gdn_misc_mb = 96.0;
            const bool want_mtp_res = (im.spec_mode_ == 1 || im.spec_mode_ == 3 ||
                (bm_getenv_cstr("BATTLEMAGE_MTP_LOAD") && bm_getenv_cstr("BATTLEMAGE_MTP_LOAD")[0] == '1'));
            const double mtp_res_mb = want_mtp_res
                ? (static_cast<double>(im.mtp_req_slots_) * 1.69 + 32.0) : 0.0;
            const double verify_snap_mb = (im.spec_mode_ > 0)
                ? (static_cast<double>(std::max(1, im.spec_draft_k_) + 1) * 32.0 + 16.0) : 0.0;
            const double dflash_mb = (im.spec_mode_ == 4) ? 215.0 : 0.0;
            std::size_t n_qsa_layers = 0;
            for (int il = 0; il < im.n_layers; ++il) {
                const bool recr = il < static_cast<int>(cfg.is_recurrent.size()) &&
                                  cfg.is_recurrent[static_cast<std::size_t>(il)] != 0;
                if (!recr) ++n_qsa_layers;
            }
            const std::size_t eff_ctx = std::max<std::size_t>(target_ctx, 4096);
            const std::size_t ng_kv = (static_cast<std::size_t>(cfg.head_dim) + 63u) / 64u;
            const std::size_t kv_dim_cfg = static_cast<std::size_t>(cfg.n_kv_heads) * static_cast<std::size_t>(cfg.head_dim);
            const double kv_per_tok_bytes = static_cast<double>(n_qsa_layers) * (
                (im.qsa_kv_q8
                    ? (2.0 * static_cast<double>(kv_dim_cfg) +
                       2.0 * static_cast<double>(cfg.n_kv_heads * ng_kv) * 2.0)
                    : (2.0 * static_cast<double>(kv_dim_cfg) * 4.0)) +
                (static_cast<double>(cfg.indexer_head_dim) * 4.0) /
                    static_cast<double>(std::max<std::int64_t>(1, cfg.indexer_kpool)) +
                1.0); // keep_mask_dev
            const double kv_est_mb = (kv_per_tok_bytes * static_cast<double>(eff_ctx) * 1.25) / (1024.0 * 1024.0);
            const double reserve_mb = os_margin_mb + lm_ws_mb + gdn_misc_mb + mtp_res_mb + verify_snap_mb + dflash_mb + kv_est_mb;
            const double raw_auto = std::floor(std::max(0.0, free_mb - reserve_mb));
            const std::size_t auto_mb = std::clamp<std::size_t>(
                static_cast<std::size_t>(raw_auto),
                512u,
                std::max<std::size_t>(512u, expert_cache_mb_cap));
            im.expert_budget = auto_mb * 1024ull * 1024ull;
            if (verbose) {
                std::cout << std::fixed << std::setprecision(1)
                          << "Qwen4GpuBackend: DXGI arena sizing (ctx=" << eff_ctx
                          << ", kv=" << (im.qsa_kv_q8 ? "Q8" : "F32")
                          << "): free=" << free_mb << " MiB (usage=" << usage_mb
                          << ", budget=" << budget_mb << "), reserve=" << reserve_mb
                          << " MiB (os=" << os_margin_mb << " ws=" << lm_ws_mb
                          << " gdn=" << gdn_misc_mb << " kv_est=" << kv_est_mb
                          << ") -> arena_budget=" << auto_mb << " MiB\n";
            }
        }
    }

    // Compute layer slot geometry (BMG-Q4 + optional BMG-Q3 layout, group-32).
    im.layer_slots.resize(static_cast<std::size_t>(im.n_layers));
    im.layer_src_types.resize(static_cast<std::size_t>(im.n_layers));
    auto align256 = [](std::size_t v) { return (v + 255u) & ~std::size_t(255u); };
    std::size_t max_slot_size = 0;
    std::size_t max_q3_slot_size = 0;
    std::size_t max_q2_slot_size = 0;
    for (int il = 0; il < im.n_layers; ++il) {
        Impl::LayerSlots& L = im.layer_slots[static_cast<std::size_t>(il)];
        Impl::LayerSrcTypes& ST = im.layer_src_types[static_cast<std::size_t>(il)];
        const TensorInfo* tg = model->get_tensor_info(expert_tensor_name(il, 0));
        const TensorInfo* tu = model->get_tensor_info(expert_tensor_name(il, 1));
        const TensorInfo* td = model->get_tensor_info(expert_tensor_name(il, 2));
        L.expert_slot.assign(static_cast<std::size_t>(im.n_experts), -1);
        L.expert_q3_slot.assign(static_cast<std::size_t>(im.n_experts), -1);
        L.expert_q2_slot.assign(static_cast<std::size_t>(im.n_experts), -1);
        if (!tg || !tu || !td || tg->dims.size() < 3 || tu->dims.size() < 3 || td->dims.size() < 3) continue;
        auto geom = [](const TensorInfo* ti, GGMLType& ty, std::size_t& rows, std::size_t& cols,
                       std::size_t& row_bytes, std::size_t& packed_bytes, std::size_t& scales_bytes,
                       std::size_t& bytes, std::size_t& q3_pb, std::size_t& q3_sb, std::size_t& q3_bytes,
                       std::size_t& q2_pb, std::size_t& q2_sb, std::size_t& q2_bytes) {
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
            const std::size_t raw_q3_pb = rows * groups * 12;
            q3_pb = (raw_q3_pb + 255u) & ~std::size_t(255u);
            q3_sb = scales_bytes;
            q3_bytes = q3_pb + q3_sb;
            const std::size_t raw_q2_pb = rows * groups * 8;
            q2_pb = (raw_q2_pb + 255u) & ~std::size_t(255u);
            q2_sb = scales_bytes;
            q2_bytes = q2_pb + q2_sb;
        };
        geom(tg, ST.g, L.g_rows, L.g_cols, ST.g_row_bytes, L.g_packed_bytes, L.g_scales_bytes, L.g_bytes,
             L.q3_g_packed_bytes, L.q3_g_scales_bytes, L.q3_g_bytes,
             L.q2_g_packed_bytes, L.q2_g_scales_bytes, L.q2_g_bytes);
        geom(tu, ST.u, L.u_rows, L.u_cols, ST.u_row_bytes, L.u_packed_bytes, L.u_scales_bytes, L.u_bytes,
             L.q3_u_packed_bytes, L.q3_u_scales_bytes, L.q3_u_bytes,
             L.q2_u_packed_bytes, L.q2_u_scales_bytes, L.q2_u_bytes);
        geom(td, ST.d, L.d_rows, L.d_cols, ST.d_row_bytes, L.d_packed_bytes, L.d_scales_bytes, L.d_bytes,
             L.q3_d_packed_bytes, L.q3_d_scales_bytes, L.q3_d_bytes,
             L.q2_d_packed_bytes, L.q2_d_scales_bytes, L.q2_d_bytes);
        ST.g_rows = L.g_rows; ST.g_cols = L.g_cols;
        ST.u_rows = L.u_rows; ST.u_cols = L.u_cols;
        ST.d_rows = L.d_rows; ST.d_cols = L.d_cols;
        if (L.g_bytes == 0 || L.u_bytes == 0 || L.d_bytes == 0) continue;
        L.g_off = 0;
        L.u_off = align256(L.g_bytes);
        L.d_off = L.u_off + align256(L.u_bytes);
        L.slot_size = align256(L.d_off + L.d_bytes);
        max_slot_size = std::max(max_slot_size, L.slot_size);
        L.q3_g_off = 0;
        L.q3_u_off = align256(L.q3_g_bytes);
        L.q3_d_off = L.q3_u_off + align256(L.q3_u_bytes);
        L.q3_slot_size = align256(L.q3_d_off + L.q3_d_bytes);
        max_q3_slot_size = std::max(max_q3_slot_size, L.q3_slot_size);
        L.q2_g_off = 0;
        L.q2_u_off = align256(L.q2_g_bytes);
        L.q2_d_off = L.q2_u_off + align256(L.q2_u_bytes);
        L.q2_slot_size = align256(L.q2_d_off + L.q2_d_bytes);
        max_q2_slot_size = std::max(max_q2_slot_size, L.q2_slot_size);
    }

    // Optional 100%-VRAM-resident EXL3 (mul1, 2-bit) routed expert arena.
    im.exl3_active = false;
    im.exl3_wpack_active = false;
    im.exl3_stream = true;
    if (const char* es = bm_getenv_cstr("BATTLEMAGE_EXL3_STREAM")) im.exl3_stream = (es[0] != '0');
    int exl3_wpack_env = -1; // -1 = auto (use wpack if file exists), 0 = force raw, 1 = require wpack
    if (const char* ew = bm_getenv_cstr("BATTLEMAGE_EXL3_WPACK")) {
        if (ew[0] == '0') exl3_wpack_env = 0;
        else if (ew[0] == '1') exl3_wpack_env = 1;
    }
    if (!im.exl3_stream) exl3_wpack_env = 0;
    if (const char* e3 = bm_getenv_cstr("BATTLEMAGE_EXPERT_EXL3"); e3 && e3[0] != '\0' && e3[0] != '0') {
        std::string ep = (std::strcmp(e3, "1") == 0) ? im.exl3_path : std::string(e3);
        if (exl3_wpack_env != 0 && std::strcmp(e3, "1") == 0 && !im.exl3_wpack_path.empty()) {
            LargeBinaryFile wf;
            if (wf.open_readwrite_existing(im.exl3_wpack_path)) {
                ep = im.exl3_wpack_path;
            }
        }
        LargeBinaryFile ef;
        if (ef.open_readwrite_existing(ep)) {
            struct Exl3Hdr {
                char magic[8];
                std::uint32_t version, bits, nl, ne, embd, ffn, slot_bytes;
                char reserved[28];
            } hdr{};
            const std::uint64_t fsz = ef.size();
            const std::uint64_t exp_embd = static_cast<std::uint64_t>(cfg.embd_dim);
            const std::uint64_t exp_ffn = static_cast<std::uint64_t>(cfg.ffn_exp_dim);
            const std::uint64_t gu_tr = (exp_embd / 16u) * (exp_ffn / 16u) * 64u;
            const std::uint64_t d_tr = (exp_ffn / 16u) * (exp_embd / 16u) * 64u;
            const std::uint64_t gu_pb = gu_tr + (exp_embd + exp_ffn) * 2u;
            const std::uint64_t exp_slot = 3u * gu_pb;
            const std::uint64_t need_bytes = static_cast<std::uint64_t>(im.n_layers) *
                                             static_cast<std::uint64_t>(im.n_experts) * exp_slot;
            if (fsz >= 64u + need_bytes && ef.read_at(0, &hdr, sizeof(hdr)) &&
                (std::memcmp(hdr.magic, "BMGEEXL3", 8) == 0 ||
                 std::memcmp(hdr.magic, "BMGEWP01", 8) == 0) &&
                hdr.version == 1u && hdr.bits == 2u &&
                hdr.nl == static_cast<std::uint32_t>(im.n_layers) &&
                hdr.ne == static_cast<std::uint32_t>(im.n_experts) &&
                hdr.embd == static_cast<std::uint32_t>(exp_embd) &&
                hdr.ffn == static_cast<std::uint32_t>(exp_ffn) &&
                hdr.slot_bytes == static_cast<std::uint32_t>(exp_slot) &&
                gu_tr == d_tr) {
                const bool is_wpack = (std::memcmp(hdr.magic, "BMGEWP01", 8) == 0);
                try {
                    const auto t_e0 = std::chrono::high_resolution_clock::now();
                    im.exl3_arena = std::make_unique<Buffer>(static_cast<std::size_t>(need_bytes));
                    const std::size_t CHUNK = 64ull << 20;
                    PinnedBuf<std::uint8_t> stg;
                    stg.ensure(CHUNK);
                    auto& q_ld = get_sycl_queue();
                    for (std::uint64_t off = 0; off < need_bytes; off += CHUNK) {
                        const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(CHUNK, need_bytes - off));
                        if (!ef.read_at(64u + off, stg.data(), n)) {
                            throw std::runtime_error("short read at offset " + std::to_string(off));
                        }
                        q_ld.memcpy(static_cast<std::uint8_t*>(im.exl3_arena->data()) + off, stg.data(), n).wait();
                    }
                    im.exl3_slot_bytes = exp_slot;
                    im.exl3_gu_proj_bytes = gu_pb;
                    im.exl3_gu_tr_bytes = gu_tr;
                    im.exl3_d_tr_bytes = d_tr;
                    im.exl3_m1_mask_dev = Buffer(64u * sizeof(std::uint32_t));
                    im.exl3_m1_w_dev = Buffer(64u * 8u * sizeof(float));
                    im.exl3_active = true;
                    im.exl3_wpack_active = is_wpack && (exl3_wpack_env != 0);
                    im.expert_budget = 0;
                    const double ms_ld = std::chrono::duration<double, std::milli>(
                        std::chrono::high_resolution_clock::now() - t_e0).count();
                    std::cout << std::fixed << std::setprecision(1)
                              << "Qwen4GpuBackend: loaded EXL3-2bit "
                              << (im.exl3_wpack_active ? "W_pack " : "")
                              << "arena "
                              << (static_cast<double>(need_bytes) / (1024.0 * 1024.0))
                              << " MiB (" << (im.n_layers * im.n_experts) << "/"
                              << (im.n_layers * im.n_experts) << " experts, 0 spill) from "
                              << ep << " in " << ms_ld << " ms\n";
                    if (verbose) {
                        double free_mb = 0.0, used_mb = 0.0, bud_mb = 0.0;
                        query_dxgi_vram_mb(free_mb, used_mb, bud_mb);
                        if (bud_mb > 0.0) {
                            std::cout << "Qwen4GpuBackend: EXL3 post-load VRAM usage=" << used_mb
                                      << " MiB / budget=" << bud_mb << " MiB (free="
                                      << free_mb << " MiB)\n";
                        }
                    }
                } catch (const std::exception& ex_err) {
                    std::cerr << "Qwen4GpuBackend: EXL3 load failed (" << ex_err.what() << "); falling back.\n";
                    im.exl3_arena.reset();
                    im.exl3_active = false;
                }
            } else {
                std::cerr << "Qwen4GpuBackend: invalid EXL3 cache header/size: " << ep << "\n";
            }
            ef.close();
        } else {
            std::cerr << "Qwen4GpuBackend: cannot open EXL3 cache: " << ep << "\n";
        }
    }

    // Reserve VRAM scratch ring inside raw_arena when not all experts fit in VRAM.
    const int req_scratch = std::max<int>(8, static_cast<int>(cfg.n_expert_used));
    const std::size_t ref_slot_sz = (im.expert_q2_mode == 2) ? max_q2_slot_size :
        ((im.expert_q3_mode == 2) ? max_q3_slot_size : max_slot_size);
    const bool need_scratch = (max_slot_size > 0) &&
        (static_cast<std::uint64_t>(im.n_layers) * static_cast<std::uint64_t>(im.n_experts) * ref_slot_sz >
         im.expert_budget);
    std::size_t scratch_bytes = 0;
    if (need_scratch && im.expert_budget > static_cast<std::size_t>(req_scratch) * max_slot_size * 2) {
        im.scratch_n_slots = req_scratch;
        im.scratch_slot_size = (im.expert_q2_mode == 2) ? max_q2_slot_size : max_slot_size;
        scratch_bytes = static_cast<std::size_t>(req_scratch) * im.scratch_slot_size;
    }
    const std::size_t per_layer_budget =
        (im.expert_budget > scratch_bytes ? (im.expert_budget - scratch_bytes) : 0) /
        static_cast<std::size_t>(std::max(1, im.n_layers));
    std::uint64_t arena_cursor = 0;
    std::size_t slots_total = 0;
    std::size_t q3_slots_total = 0;
    std::size_t q2_slots_total = 0;
    for (int il = 0; il < im.n_layers; ++il) {
        Impl::LayerSlots& L = im.layer_slots[static_cast<std::size_t>(il)];
        if (L.slot_size == 0) continue;
        if (im.expert_q2_mode == 2 && L.q2_slot_size > 0) {
            L.n_slots = 0;
            L.base_off = arena_cursor;
            L.q2_base_off = arena_cursor;
            if (per_layer_budget >= L.q2_slot_size) {
                L.n_q2_slots = std::min<int>(im.n_experts, static_cast<int>(per_layer_budget / L.q2_slot_size));
                L.q2_owner.assign(static_cast<std::size_t>(L.n_q2_slots), -1);
                arena_cursor += static_cast<std::uint64_t>(L.n_q2_slots) * L.q2_slot_size;
                q2_slots_total += static_cast<std::size_t>(L.n_q2_slots);
            }
        } else if (im.expert_q3_mode == 2 && L.q3_slot_size > 0) {
            L.n_slots = 0;
            L.base_off = arena_cursor;
            if (per_layer_budget >= L.q3_slot_size) {
                L.n_q3_slots = std::min<int>(im.n_experts, static_cast<int>(per_layer_budget / L.q3_slot_size));
                L.q3_base_off = arena_cursor;
                L.q3_owner.assign(static_cast<std::size_t>(L.n_q3_slots), -1);
                arena_cursor += static_cast<std::uint64_t>(L.n_q3_slots) * L.q3_slot_size;
                q3_slots_total += static_cast<std::size_t>(L.n_q3_slots);
            }
        } else if ((im.expert_q3_mode == 1 || im.expert_q2_mode == 1) &&
                   (L.q3_slot_size > 0 || L.q2_slot_size > 0)) {
            const std::size_t q4_budget = static_cast<std::size_t>(
                static_cast<double>(per_layer_budget) * im.expert_q4_hot_frac);
            L.base_off = arena_cursor;
            if (q4_budget >= L.slot_size) {
                L.n_slots = std::min<int>(im.n_experts, static_cast<int>(q4_budget / L.slot_size));
                L.owner.assign(static_cast<std::size_t>(L.n_slots), -1);
                arena_cursor += static_cast<std::uint64_t>(L.n_slots) * L.slot_size;
                slots_total += static_cast<std::size_t>(L.n_slots);
            }
            const std::size_t used_q4 = static_cast<std::size_t>(L.n_slots) * L.slot_size;
            const std::size_t rem_budget = (per_layer_budget > used_q4) ? (per_layer_budget - used_q4) : 0;
            if (im.expert_q3_mode == 1 && L.q3_slot_size > 0) {
                const int max_q3 = std::max(0, im.n_experts - L.n_slots);
                L.q3_base_off = arena_cursor;
                if (max_q3 > 0 && rem_budget >= L.q3_slot_size) {
                    L.n_q3_slots = std::min<int>(max_q3, static_cast<int>(rem_budget / L.q3_slot_size));
                    L.q3_owner.assign(static_cast<std::size_t>(L.n_q3_slots), -1);
                    arena_cursor += static_cast<std::uint64_t>(L.n_q3_slots) * L.q3_slot_size;
                    q3_slots_total += static_cast<std::size_t>(L.n_q3_slots);
                }
            } else if (im.expert_q2_mode == 1 && L.q2_slot_size > 0) {
                const int max_q2 = std::max(0, im.n_experts - L.n_slots);
                L.q2_base_off = arena_cursor;
                if (max_q2 > 0 && rem_budget >= L.q2_slot_size) {
                    L.n_q2_slots = std::min<int>(max_q2, static_cast<int>(rem_budget / L.q2_slot_size));
                    L.q2_owner.assign(static_cast<std::size_t>(L.n_q2_slots), -1);
                    arena_cursor += static_cast<std::uint64_t>(L.n_q2_slots) * L.q2_slot_size;
                    q2_slots_total += static_cast<std::size_t>(L.n_q2_slots);
                }
            }
        } else {
            if (per_layer_budget < L.slot_size) continue;
            L.n_slots = std::min<int>(im.n_experts, static_cast<int>(per_layer_budget / L.slot_size));
            L.base_off = arena_cursor;
            L.owner.assign(static_cast<std::size_t>(L.n_slots), -1);
            arena_cursor += static_cast<std::uint64_t>(L.n_slots) * L.slot_size;
            slots_total += static_cast<std::size_t>(L.n_slots);
        }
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

    // Allocate 16 GB-safe pinned host spillover pool if spillover is enabled.
    im.spill_is_q2 = (im.expert_q2_mode == 2);
    const std::size_t spill_slot_sz = im.spill_is_q2 ? max_q2_slot_size : max_slot_size;
    if (im.scratch_n_slots > 0 && im.raw_arena && spill_slot_sz > 0) {
        std::size_t spill_budget = default_pinned_spill_budget();
        if (const char* env = bm_getenv_cstr("BATTLEMAGE_PINNED_EXPERT_MB")) {
            const long v = std::atol(env);
            spill_budget = (v > 0) ? (static_cast<std::size_t>(v) * 1024ull * 1024ull) : 0;
        }
        im.init_spill_pool(spill_budget, spill_slot_sz);
        if (im.spill_n_slots > 0 && !ram_env_set) {
            im.ram_budget = std::min<std::size_t>(im.ram_budget, 1536ull << 20);
        }
    }

    if (verbose) {
        std::cout << "Qwen4GpuBackend: resident " << im.resident.size() << " tensors, "
                  << (im.resident_total / (1024.0 * 1024.0)) << " MiB VRAM; expert arena "
                  << (im.raw_arena_size / (1024.0 * 1024.0)) << " MiB (" << slots_total
                  << " Q4 slots";
        if (q3_slots_total > 0 || im.expert_q3_mode > 0) {
            std::cout << " + " << q3_slots_total << " Q3 slots [mode=" << im.expert_q3_mode
                      << ", q4_frac=" << im.expert_q4_hot_frac << "]";
        }
        if (q2_slots_total > 0 || im.expert_q2_mode > 0) {
            std::cout << " + " << q2_slots_total << " Q2 slots [mode=" << im.expert_q2_mode << "]";
        }
        std::cout << " + " << im.scratch_n_slots << " scratch); pinned spill "
                  << ((static_cast<std::size_t>(im.spill_n_slots) * im.spill_slot_size) / (1024.0 * 1024.0))
                  << " MiB (" << im.spill_n_slots << " " << (im.spill_is_q2 ? "Q2 " : "Q4 ") << "slots); RAM slice cache "
                  << (im.ram_budget / (1024.0 * 1024.0)) << " MiB\n";
    }
    // Pre-touch all expert tensors' and PLE table mmap mappings on the main thread
    // so parallel gather and background promoter threads read raw pointers safely.
    for (int il = 0; il < im.n_layers; ++il) {
        for (int kind = 0; kind < 3; ++kind) {
            (void)model->tensor_raw_ptr(expert_tensor_name(il, kind), 0, 1);
        }
    }
    im.ple_table_base = nullptr;
    im.ple_table_cols = 0;
    im.ple_table_row_bytes = 0;
    im.ple_table_rows = 0;
    if (const TensorInfo* ti = model->get_tensor_info("per_layer_token_embd.weight");
        ti && ti->dims.size() >= 2) {
        const std::size_t cols = static_cast<std::size_t>(ti->dims[ti->dims.size() - 1]);
        const std::size_t rows = static_cast<std::size_t>(ti->dims[ti->dims.size() - 2]);
        const std::size_t bs = GGUFReader::ggml_type_block_size(ti->type);
        const std::size_t bb = GGUFReader::ggml_type_block_bytes(ti->type);
        if (bs > 0 && (cols % bs) == 0 && rows > 0) {
            const std::size_t row_bytes = (cols / bs) * bb;
            if (const std::uint8_t* p = model->tensor_raw_ptr("per_layer_token_embd.weight", 0, row_bytes)) {
                im.ple_table_base = p;
                im.ple_table_type = ti->type;
                im.ple_table_cols = cols;
                im.ple_table_row_bytes = row_bytes;
                im.ple_table_rows = rows;
            }
        }
    }
    if (!im.exl3_active) {
        im.open_expert_disk_cache();
        if (im.expert_q3_mode > 0) im.open_q3_expert_disk_cache();
        if (im.expert_q2_mode > 0) im.open_q2_expert_disk_cache();
    }
    if (const char* vc = bm_getenv_cstr("BATTLEMAGE_VERIFY_EXPERT_CACHE"); vc && (vc[0] == '1' || vc[0] == 'a')) {
        const bool check_all = (vc[0] == 'a');
        const bool is_q2 = (im.expert_q2_mode == 2);
        const bool do_repair = (bm_getenv_cstr("BATTLEMAGE_REPAIR_EXPERT_CACHE") &&
                                bm_getenv_cstr("BATTLEMAGE_REPAIR_EXPERT_CACHE")[0] == '1');
        if (!im.pool) im.pool = std::make_unique<ExpertPool>(std::max(1u, std::thread::hardware_concurrency()));
        struct Job { int il; int ex; std::size_t sz; std::uint64_t off; };
        std::vector<Job> jobs;
        for (int il = 0; il < im.n_layers; ++il) {
            const Impl::LayerSlots& L = im.layer_slots[static_cast<std::size_t>(il)];
            const std::size_t sz = is_q2 ? L.q2_slot_size : L.slot_size;
            if (sz == 0) continue;
            const int step = check_all ? 1 : 40;
            for (int ex = 0; ex < im.n_experts; ex += step) {
                const bool has = is_q2 ? im.has_q2_expert_on_disk(il, ex) : im.has_expert_on_disk(il, ex);
                if (!has) continue;
                const std::uint64_t off = is_q2 ? im.q2_expert_disk_offset(il, ex) : im.expert_disk_offset(il, ex);
                jobs.push_back({il, ex, sz, off});
            }
        }
        std::atomic<std::size_t> bad_cnt{0}, repaired_cnt{0};
        std::mutex fix_mu;
        im.pool->parallel_for(jobs.size(), [&](std::size_t ji) {
            const Job& jb = jobs[ji];
            std::vector<std::uint8_t> cached(jb.sz), ref(jb.sz);
            const bool rd_ok = is_q2
                ? im.read_q2_expert_from_disk(jb.il, jb.ex, cached.data(), jb.sz)
                : im.read_expert_from_disk(jb.il, jb.ex, cached.data(), jb.sz);
            if (!rd_ok) return;
            if (!im.transcode_expert_host(jb.il, jb.ex, ref.data(), false)) return;
            if (std::memcmp(cached.data(), ref.data(), jb.sz) != 0) {
                bad_cnt.fetch_add(1, std::memory_order_relaxed);
                if (do_repair) {
                    std::lock_guard<std::mutex> lk(fix_mu);
                    if (is_q2) {
                        std::lock_guard<std::mutex> dlk(im.exp_q2_disk_mu);
                        if (im.exp_q2_disk_file.write_at(jb.off, ref.data(), jb.sz)) repaired_cnt.fetch_add(1);
                    } else {
                        std::lock_guard<std::mutex> dlk(im.exp_disk_mu);
                        if (im.exp_disk_file.write_at(jb.off, ref.data(), jb.sz)) repaired_cnt.fetch_add(1);
                    }
                }
            }
        });
        if (do_repair && repaired_cnt.load() > 0) {
            if (is_q2) { std::lock_guard<std::mutex> dlk(im.exp_q2_disk_mu); im.exp_q2_disk_file.flush(); }
            else { std::lock_guard<std::mutex> dlk(im.exp_disk_mu); im.exp_disk_file.flush(); }
        }
        std::cout << "[VerifyCache " << (is_q2 ? "Q2" : "Q4") << "] checked=" << jobs.size()
                  << " bad=" << bad_cnt.load() << " repaired=" << repaired_cnt.load() << "\n";
        std::cout.flush();
    }
    if (!im.exl3_active) {
        im.warm_fill_from_usage();
    }
    im.refresh_moe_slot_tables();
    im.init_mtp_block();
    std::string df_path;
    if (const char* env = bm_getenv_cstr("BATTLEMAGE_DFLASH_PATH")) {
        if (env[0] != '\0') df_path = env;
    }
    const bool want_glimpse = []() {
        const char* g = bm_getenv_cstr("BATTLEMAGE_GLIMPSE");
        return g && g[0] == '1';
    }();
    if (df_path.empty() && !model->gguf_path().empty()) {
        const std::size_t sl = model->gguf_path().find_last_of("/\\");
        const std::string dir = (sl == std::string::npos) ? std::string() : model->gguf_path().substr(0, sl + 1);
        if (want_glimpse) {
            const std::string gcand = dir + "glimpse-v1";
            if (Impl::glimpse_is_dir_checkpoint(gcand)) df_path = gcand;
        }
        if (df_path.empty()) {
            const std::string cand = dir + "sagittarius-a.gguf";
            std::error_code ec;
            if (std::filesystem::exists(cand, ec)) df_path = cand;
        }
    }
    if (im.spec_mode_ == 4 && !df_path.empty()) {
        if (Impl::glimpse_is_dir_checkpoint(df_path)) {
            im.load_glimpse_gpu(model, df_path);
        } else {
            im.load_dflash_gpu(model, df_path);
        }
    }
    im.pos_pinned.ensure(1);
    im.pos_pinned[0] = -1;
    im.reset_flag_pinned.ensure(1);
    im.reset_flag_pinned[0] = 1;
    im.moe_miss_flag_pinned.ensure(1);
    im.moe_miss_flag_pinned[0] = 0;
    im.dbg_disable_moe_gpu = false;
    im.dbg_disable_ple_gpu = false;
    im.dbg_disable_qsa_gpu = false;
    im.dbg_hcfuse = false;
    im.use_hc3 = true;
    im.dbg_timing = false;
    im.subprofile = false;
    im.subprof = Qwen4Subprofile{};
        im.use_command_graph = true;
    im.use_ple_overlap = true;
    im.use_pingpong = true;
    im.gdn_fp16_state = true;
    im.prefill_enabled = true;
    im.pre_prof = false;
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_QSA_KV_Q8")) im.qsa_kv_q8 = (e[0] != '0');
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_QSA_SPARSE_DECODE")) im.qsa_sparse_decode = (e[0] != '0');
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_QSA_IDX_FP16")) im.qsa_idx_fp16 = (e[0] != '0') && im.qsa_sparse_decode && im.qsa_kv_q8;
    else im.qsa_idx_fp16 = im.qsa_idx_fp16 && im.qsa_sparse_decode && im.qsa_kv_q8;
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_QSA_TILE8_UNION")) im.qsa_tile8_union = (e[0] == '1');
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_V095_PREFILL")) im.prefill_enabled = (e[0] != '0');
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_PREFILL_PROFILE")) im.pre_prof = (e[0] == '1');
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_V095_MOE")) im.dbg_disable_moe_gpu = (e[0] == '0');
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_V095_PLE")) im.dbg_disable_ple_gpu = (e[0] == '0');
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_V095_PLE_OVERLAP")) im.use_ple_overlap = (e[0] != '0');
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_V095_PINGPONG")) im.use_pingpong = (e[0] != '0');
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_V095_QSA")) im.dbg_disable_qsa_gpu = (e[0] == '0');
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_V095_HCFUSE")) im.dbg_hcfuse = (e[0] == '1');
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_V095_HC3")) im.use_hc3 = (e[0] != '0');
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_QWEN4_TIMING")) im.dbg_timing = (e[0] == '1');
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_QWEN4_SUBPROFILE")) im.subprofile = (e[0] == '1');
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_V095_GRAPH")) im.use_command_graph = (e[0] != '0');
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_GDN_FP32_STATE")) im.gdn_fp16_state = (e[0] != '1');
    if (im.subprofile) im.use_command_graph = false;
    bool warmup_kernels = true;
    if (const char* e = bm_getenv_cstr("BATTLEMAGE_WARMUP_KERNELS")) warmup_kernels = (e[0] != '0');
    if (warmup_kernels && !im.resident.empty()) {
        // Trigger one-time Level Zero kernel module JIT/load during init() instead of
        // paying ~120 ms inside the first prefill layer's hc(gdn) timing.
        const auto& cfg_w = model->qwen4_config();
        const int whc = static_cast<int>(std::max<std::int64_t>(1, cfg_w.hc_count));
        const int wembd = static_cast<int>(std::max<std::int64_t>(32, cfg_w.embd_dim));
        const int wlr = static_cast<int>(std::max<std::int64_t>(32, cfg_w.hc_low_rank));
        const std::size_t whc_dim = static_cast<std::size_t>(whc) * static_cast<std::size_t>(wembd);
        const auto it_w = im.resident.find("blk.0.hc_attn_down_inject.weight");
        const ResidentW* rw = (it_w != im.resident.end()) ? &it_w->second : &im.resident.begin()->second;
        if (rw && rw->cols >= 32 && rw->rows >= 1) {
            const std::size_t need = (whc_dim * 8u + static_cast<std::size_t>(wlr) * 8u +
                                      rw->cols * 4u + rw->rows * 4u + 1024u) * sizeof(float);
            Buffer tmp_warm(need);
            std::uint8_t* scr = static_cast<std::uint8_t*>(tmp_warm.data());
            auto* f_emb = reinterpret_cast<float*>(scr);
            auto* f_res = f_emb + whc_dim;
            auto* f_xn = f_res + whc_dim;
            auto* f_down = f_xn + whc_dim;
            auto* f_out = f_down + std::max<std::size_t>(static_cast<std::size_t>(wlr) + static_cast<std::size_t>(whc), rw->rows);
            auto* h_xn = reinterpret_cast<std::uint16_t*>(f_out + std::max<std::size_t>(whc_dim, rw->rows));
            auto* h_lo = h_xn + std::max<std::size_t>(whc_dim, rw->cols);
            auto& qw = get_sycl_queue();
            qw.memset(scr, 0, need);
            kernel_hc_broadcast_batch_f32(f_emb, f_res, 1, whc, wembd);
            kernel_hc_xn_batch_f32_f16(f_res, f_emb, f_xn, h_xn, 1, whc, wembd, cfg_w.rms_eps);
            kernel_linear_q4_w4a8_f16_f32(h_xn,
                                          static_cast<const std::uint32_t*>(rw->packed.data()),
                                          static_cast<const std::uint16_t*>(rw->scales.data()),
                                          f_out, 1, rw->cols, rw->rows);
            kernel_hc_down_post_batch_f32(f_down, h_lo, f_emb, 1, whc, wlr, true);
            kernel_hc_mix_final_batch_f32(f_xn, f_res, f_out, h_xn, 1, whc, wembd);
            qw.wait();
        }
    }
    im.start_promoter();
    return !im.resident.empty();
}

bool Qwen4GpuBackend::has_weight(const std::string& name) const {
    return impl_->resident.find(name) != impl_->resident.end();
}

bool Qwen4GpuBackend::qsa_full_dev_step(int il, std::int64_t pos, const float* hc_norm,
                                        const float* idx_k_norm, const float* idx_q_norm_w,
                                        const float* attn_q_norm, const float* attn_k_norm,
                                        int hc, int embd, int hc_lr,
                                        int n_heads, int n_kv, int hd,
                                        int idx_h, int idx_dim, int kpool, int top_k,
                                        int rope_dim, float rope_theta, float eps) {
    Impl& im = *impl_;
    if (il < 0 || il >= im.n_layers || embd <= 0 || n_heads <= 0 || n_kv <= 0 || hd <= 0) return false;
    if (im.dbg_disable_qsa_gpu) return false;
    const Impl::QsaFullState* qs = im.resolve_qsa_full(il);
    if (!qs) return false;
    const std::size_t hc_n_total = static_cast<std::size_t>(hc_lr) + static_cast<std::size_t>(hc);
    im.ensure_hc_buffers(hc, embd, hc_lr, hc_n_total);
    const std::string hc_prefix = "blk." + std::to_string(il) + ".hc_attn_";
    const bool do_prof = im.prof_active();
    const bool df_tap = im.df_gpu.ready &&
                        il < static_cast<int>(im.df_gpu.target_slot_of_layer.size()) &&
                        im.df_gpu.target_slot_of_layer[static_cast<std::size_t>(il)] >= 0;
    if (!im.enqueue_hc_mix_dev(hc_prefix, hc_norm, true, hc, embd, hc_lr, eps,
                               df_tap && !im.df_gpu.tap_use_mean,
                               static_cast<std::uint16_t*>(im.hc_mixed_f16.data()),
                               do_prof ? &im.subprof.qsa_hc_mix_ms : nullptr)) {
        return false;
    }
    if (df_tap) {
        im.df_capture_tap_auto(il, static_cast<float*>(im.df_gpu.decode_fc_acc_dev.data()),
                               static_cast<const float*>(im.hc_res_dev.data()),
                               static_cast<const float*>(im.hc_mixed.data()), 1, 0, hc, embd);
    }

    auto align16 = [](std::size_t v) { return (v + 15u) & ~std::size_t(15u); };
    const std::size_t kv_dim = static_cast<std::size_t>(n_kv) * static_cast<std::size_t>(hd);
    const std::size_t qg_dim = 2 * static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(hd);
    const std::size_t hd_f = static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(hd);
    const bool do_idx = (idx_h > 0 && idx_dim > 0 && qs->w_idx_k && qs->w_idx_q);
    const std::size_t idx_q_dim = do_idx ? (static_cast<std::size_t>(idx_h) * static_cast<std::size_t>(idx_dim)) : 0;

    std::size_t off_ik = 0, off_iq = 0, off_q = 0, off_k = 0, off_v = 0, cur = 0;
    if (do_idx) { off_ik = cur; cur = align16(cur + static_cast<std::size_t>(idx_dim)); }
    if (do_idx) { off_iq = cur; cur = align16(cur + idx_q_dim); }
    off_q = cur; cur = align16(cur + qg_dim);
    off_k = cur; cur = align16(cur + kv_dim);
    off_v = cur; cur += kv_dim;

    Impl::QsaFullState& mut_qs = im.qsa_full[static_cast<std::size_t>(il)];
    if (mut_qs.proj_cap < cur) {
        mut_qs.proj_dev = Buffer(cur * sizeof(float));
        mut_qs.proj_cap = cur;
    }
    const std::size_t total_tok = static_cast<std::size_t>(pos) + 1;
    // Unified power-of-2 capacity across KV, idx_raw, idx_pool, keep_mask, and idx_scores.
    const std::size_t kp_sz = static_cast<std::size_t>(std::max(kpool, 1));
    std::size_t cur_cap = mut_qs.kv_cap_tok;
    if (cur_cap < total_tok) {
        if (im.graph_recording) return false; // never reallocate during graph recording
        std::size_t cap = std::max<std::size_t>(256, cur_cap * 2);
        while (cap < total_tok) cap *= 2;
        const std::size_t need_blk = (cap / kp_sz) + 16;
        if (do_idx) {
            const std::size_t ring_tok = ((std::max<std::size_t>(1024u, 512u + kp_sz) + kp_sz - 1u) / kp_sz) * kp_sz;
            if (!mut_qs.idx_raw || mut_qs.idx_raw_cap_tok < ring_tok) {
                mut_qs.idx_raw = std::make_unique<Buffer>(ring_tok * static_cast<std::size_t>(idx_dim) * sizeof(float));
                mut_qs.idx_raw_cap_tok = ring_tok;
            }

            const std::size_t ip_eb = im.qsa_idx_fp16 ? sizeof(std::uint16_t) : sizeof(float);
            auto new_pool = std::make_unique<Buffer>(need_blk * static_cast<std::size_t>(idx_dim) * ip_eb);
            if (mut_qs.idx_pool && mut_qs.idx_pool_cap_blk > 0 && pos > 0) {
                const std::size_t old_blk = static_cast<std::size_t>(pos) / kp_sz;
                const std::size_t cp_blk = std::min<std::size_t>(old_blk, mut_qs.idx_pool_cap_blk);
                if (cp_blk > 0) {
                    get_sycl_queue().memcpy(new_pool->data(), mut_qs.idx_pool->data(),
                                            cp_blk * static_cast<std::size_t>(idx_dim) * ip_eb).wait();
                }
            }
            mut_qs.idx_pool = std::move(new_pool);
            mut_qs.idx_pool_cap_blk = need_blk;

            if (!mut_qs.idx_scores || mut_qs.idx_scores_cap < need_blk) {
                mut_qs.idx_scores = std::make_unique<Buffer>(need_blk * sizeof(float));
                mut_qs.idx_scores_cap = need_blk;
            }
            const std::size_t need_sg = 8u * static_cast<std::size_t>(std::max(1, top_k / std::max(kpool, 1)));
            if (mut_qs.sel_groups_cap < need_sg) {
                mut_qs.sel_groups_dev = Buffer(need_sg * sizeof(std::int32_t));
                mut_qs.sel_groups_cap = need_sg;
            }
        }
        mut_qs.keep_mask_dev = Buffer(cap);
        mut_qs.mask_cap = cap;

        const std::size_t ng = (static_cast<std::size_t>(hd) + 63u) / 64u;
        const std::size_t scale_per_tok = static_cast<std::size_t>(std::max(n_kv, 1)) * std::max<std::size_t>(ng, 1);
        std::unique_ptr<Buffer> new_k, new_v, new_kc, new_vc, new_ks, new_vs;
        if (im.qsa_kv_q8) {
            new_kc = std::make_unique<Buffer>(cap * kv_dim * sizeof(std::int8_t));
            new_vc = std::make_unique<Buffer>(cap * kv_dim * sizeof(std::int8_t));
            new_ks = std::make_unique<Buffer>(cap * scale_per_tok * sizeof(std::uint16_t));
            new_vs = std::make_unique<Buffer>(cap * scale_per_tok * sizeof(std::uint16_t));
            if (mut_qs.k_code && mut_qs.v_code && mut_qs.kv_cap_tok > 0 && pos > 0) {
                const std::size_t copy_tok = std::min<std::size_t>(static_cast<std::size_t>(pos), mut_qs.kv_cap_tok);
                auto& q = get_sycl_queue();
                q.memcpy(new_kc->data(), mut_qs.k_code->data(), copy_tok * kv_dim * sizeof(std::int8_t));
                q.memcpy(new_vc->data(), mut_qs.v_code->data(), copy_tok * kv_dim * sizeof(std::int8_t));
                if (mut_qs.k_scale && mut_qs.v_scale) {
                    q.memcpy(new_ks->data(), mut_qs.k_scale->data(), copy_tok * scale_per_tok * sizeof(std::uint16_t));
                    q.memcpy(new_vs->data(), mut_qs.v_scale->data(), copy_tok * scale_per_tok * sizeof(std::uint16_t));
                }
                q.wait();
            }
        } else {
            new_k = std::make_unique<Buffer>(cap * kv_dim * sizeof(float));
            new_v = std::make_unique<Buffer>(cap * kv_dim * sizeof(float));
            if (mut_qs.k_cache && mut_qs.v_cache && mut_qs.kv_cap_tok > 0 && pos > 0) {
                const std::size_t cp = std::min<std::size_t>(static_cast<std::size_t>(pos), mut_qs.kv_cap_tok) * kv_dim * sizeof(float);
                auto& q = get_sycl_queue();
                q.memcpy(new_k->data(), mut_qs.k_cache->data(), cp);
                q.memcpy(new_v->data(), mut_qs.v_cache->data(), cp).wait();
            }
        }
        mut_qs.k_cache = std::move(new_k);
        mut_qs.v_cache = std::move(new_v);
        mut_qs.k_code = std::move(new_kc);
        mut_qs.v_code = std::move(new_vc);
        mut_qs.k_scale = std::move(new_ks);
        mut_qs.v_scale = std::move(new_vs);
        mut_qs.kv_cap_tok = cap;
    }
    if (mut_qs.qnorm_cap < hd_f) {
        mut_qs.qnorm_dev = Buffer(hd_f * sizeof(float));
        mut_qs.gate_q_dev = Buffer(hd_f * sizeof(float));
        mut_qs.qnorm_cap = hd_f;
    }
    if (mut_qs.knorm_cap < kv_dim) {
        mut_qs.knorm_dev = Buffer(kv_dim * sizeof(float));
        mut_qs.knorm_cap = kv_dim;
    }
    if (im.qsa_gated_cap < hd_f) {
        im.qsa_gated_f16 = Buffer(hd_f * sizeof(std::uint16_t));
        im.qsa_gated_cap = hd_f;
    }
    if (im.qsa_out_cap < static_cast<std::size_t>(embd)) {
        im.qsa_out_dev = Buffer(static_cast<std::size_t>(embd) * sizeof(float));
        im.qsa_out_cap = static_cast<std::size_t>(embd);
    }
    if (do_idx) {
        const std::size_t iq_n = static_cast<std::size_t>(idx_h) * static_cast<std::size_t>(idx_dim);
        if (mut_qs.idx_q_norm_dev.size() < iq_n * sizeof(float)) {
            mut_qs.idx_q_norm_dev = Buffer(iq_n * sizeof(float));
        }
        if (!mut_qs.idx_k_norm_dev) {
            mut_qs.idx_k_norm_dev = std::make_unique<Buffer>(static_cast<std::size_t>(idx_dim) * sizeof(float));
            mut_qs.idx_k_norm_dev->host_to_device(idx_k_norm, static_cast<std::size_t>(idx_dim) * sizeof(float));
        }
        if (!mut_qs.idx_q_norm_dev_w) {
            mut_qs.idx_q_norm_dev_w = std::make_unique<Buffer>(static_cast<std::size_t>(idx_dim) * sizeof(float));
            mut_qs.idx_q_norm_dev_w->host_to_device(idx_q_norm_w, static_cast<std::size_t>(idx_dim) * sizeof(float));
        }
    }
    if (!mut_qs.attn_q_norm_dev) {
        mut_qs.attn_q_norm_dev = std::make_unique<Buffer>(static_cast<std::size_t>(hd) * sizeof(float));
        mut_qs.attn_q_norm_dev->host_to_device(attn_q_norm, static_cast<std::size_t>(hd) * sizeof(float));
    }
    if (!mut_qs.attn_k_norm_dev) {
        mut_qs.attn_k_norm_dev = std::make_unique<Buffer>(static_cast<std::size_t>(hd) * sizeof(float));
        mut_qs.attn_k_norm_dev->host_to_device(attn_k_norm, static_cast<std::size_t>(hd) * sizeof(float));
    }

    // Projections on GPU.
    const auto* x16 = static_cast<const std::uint16_t*>(im.hc_mixed_f16.data());
    auto* pd = static_cast<float*>(mut_qs.proj_dev.data());
    auto launch = [&](const ResidentW* w, std::size_t off) {
        kernel_linear_q4_f16_f32(x16, static_cast<const std::uint32_t*>(w->packed.data()),
                                 static_cast<const std::uint16_t*>(w->scales.data()),
                                 nullptr, pd + off, 1, w->cols, w->rows);
    };
    if (do_idx) {
        double t0 = 0.0;
        if (do_prof) { get_sycl_queue().wait(); t0 = subprof_now_ms(); }
        launch(qs->w_idx_k, off_ik);
        launch(qs->w_idx_q, off_iq);
        if (do_prof) { get_sycl_queue().wait(); im.subprof.qsa_proj_idx_ms += subprof_now_ms() - t0; }
    }
    {
        double t0 = 0.0;
        if (do_prof) { get_sycl_queue().wait(); t0 = subprof_now_ms(); }
        launch(qs->wq, off_q);
        launch(qs->wk, off_k);
        launch(qs->wv, off_v);
        if (do_prof) { get_sycl_queue().wait(); im.subprof.qsa_proj_qkv_ms += subprof_now_ms() - t0; }
    }

    // QSA prep/norm/imrope + indexer/top-k + attention + wo + HC combine, all on GPU.
    const std::int64_t* pdev = im.graph_recording ? im.pos_pinned.data() : nullptr;
    const std::size_t pos_arg = im.graph_recording ? 0u : static_cast<std::size_t>(pos);
    const bool use_sparse_dec = do_idx && im.qsa_sparse_decode && im.qsa_kv_q8 &&
                                mut_qs.k_code && mut_qs.v_code &&
                                hd <= 256 && (n_heads / n_kv) <= 8;
    const int n_top_cap_step = std::max(1, top_k / std::max(kpool, 1));
    if (use_sparse_dec && mut_qs.sel_groups_cap < static_cast<std::size_t>(n_top_cap_step) * 8u) {
        if (im.graph_recording) return false;
        mut_qs.sel_groups_dev = Buffer(static_cast<std::size_t>(n_top_cap_step) * 8u * sizeof(std::int32_t));
        mut_qs.sel_groups_cap = static_cast<std::size_t>(n_top_cap_step) * 8u;
    }
    if (do_idx) {
        double t0 = 0.0;
        if (do_prof) { get_sycl_queue().wait(); t0 = subprof_now_ms(); }
        if (im.qsa_idx_fp16) {
            kernel_qsa_prep_norm_pool_f16(
                pd + off_ik, static_cast<float*>(mut_qs.idx_raw->data()),
                pd + off_iq, static_cast<float*>(mut_qs.idx_q_norm_dev.data()),
                pd + off_q, static_cast<float*>(mut_qs.qnorm_dev.data()),
                static_cast<float*>(mut_qs.gate_q_dev.data()),
                pd + off_k, static_cast<float*>(mut_qs.knorm_dev.data()),
                static_cast<const float*>(mut_qs.idx_k_norm_dev->data()),
                static_cast<const float*>(mut_qs.idx_q_norm_dev_w->data()),
                static_cast<const float*>(mut_qs.attn_q_norm_dev->data()),
                static_cast<const float*>(mut_qs.attn_k_norm_dev->data()),
                static_cast<std::uint16_t*>(mut_qs.idx_pool->data()),
                pos_arg, n_heads, n_kv, hd,
                idx_h, idx_dim, kpool, rope_dim, rope_theta, eps, pdev,
                mut_qs.idx_raw_cap_tok);
        } else {
            kernel_qsa_prep_norm_f32(
                pd + off_ik, static_cast<float*>(mut_qs.idx_raw->data()),
                pd + off_iq, static_cast<float*>(mut_qs.idx_q_norm_dev.data()),
                pd + off_q, static_cast<float*>(mut_qs.qnorm_dev.data()),
                static_cast<float*>(mut_qs.gate_q_dev.data()),
                pd + off_k, static_cast<float*>(mut_qs.knorm_dev.data()),
                static_cast<const float*>(mut_qs.idx_k_norm_dev->data()),
                static_cast<const float*>(mut_qs.idx_q_norm_dev_w->data()),
                static_cast<const float*>(mut_qs.attn_q_norm_dev->data()),
                static_cast<const float*>(mut_qs.attn_k_norm_dev->data()),
                static_cast<float*>(mut_qs.idx_pool->data()),
                pos_arg, n_heads, n_kv, hd,
                idx_h, idx_dim, kpool, rope_dim, rope_theta, eps, pdev,
                mut_qs.idx_raw_cap_tok);
        }
        if (do_prof) { get_sycl_queue().wait(); im.subprof.qsa_prep_norm_ms += subprof_now_ms() - t0; t0 = subprof_now_ms(); }
        if (use_sparse_dec) {
            kernel_qsa_index_topk_list_ex(
                static_cast<const float*>(mut_qs.idx_q_norm_dev.data()),
                mut_qs.idx_pool->data(), im.qsa_idx_fp16,
                static_cast<std::int32_t*>(mut_qs.sel_groups_dev.data()),
                static_cast<float*>(mut_qs.idx_scores->data()),
                1, pos_arg, mut_qs.idx_pool_cap_blk,
                idx_h, idx_dim, kpool, top_k, n_top_cap_step, pdev);
        } else {
            kernel_qsa_index_topk_mask_f32(
                static_cast<const float*>(mut_qs.idx_q_norm_dev.data()),
                static_cast<const float*>(mut_qs.idx_pool->data()),
                static_cast<std::uint8_t*>(mut_qs.keep_mask_dev.data()),
                static_cast<float*>(mut_qs.idx_scores->data()),
                pos_arg,
                pdev ? mut_qs.mask_cap : total_tok,
                idx_h, idx_dim, kpool, top_k, pdev);
        }
        if (do_prof) { get_sycl_queue().wait(); im.subprof.qsa_indexer_topk_ms += subprof_now_ms() - t0; }
    } else {
        double t0 = 0.0;
        if (do_prof) { get_sycl_queue().wait(); t0 = subprof_now_ms(); }
        kernel_qsa_prep_norm_f32(
            nullptr, nullptr, nullptr, nullptr,
            pd + off_q, static_cast<float*>(mut_qs.qnorm_dev.data()),
            static_cast<float*>(mut_qs.gate_q_dev.data()),
            pd + off_k, static_cast<float*>(mut_qs.knorm_dev.data()),
            nullptr, nullptr,
            static_cast<const float*>(mut_qs.attn_q_norm_dev->data()),
            static_cast<const float*>(mut_qs.attn_k_norm_dev->data()),
            nullptr, pos_arg, n_heads, n_kv, hd,
            0, 0, 0, rope_dim, rope_theta, eps, pdev);
        if (do_prof) { get_sycl_queue().wait(); im.subprof.qsa_prep_norm_ms += subprof_now_ms() - t0; }
    }

    {
        double t0 = 0.0;
        if (do_prof) { get_sycl_queue().wait(); t0 = subprof_now_ms(); }
        if (use_sparse_dec) {
            kernel_qsa_attention_sparse_list_flash_q8(
                static_cast<std::int8_t*>(mut_qs.k_code->data()),
                static_cast<std::int8_t*>(mut_qs.v_code->data()),
                static_cast<std::uint16_t*>(mut_qs.k_scale->data()),
                static_cast<std::uint16_t*>(mut_qs.v_scale->data()),
                mut_qs.kv_cap_tok,
                static_cast<const float*>(mut_qs.qnorm_dev.data()),
                static_cast<const float*>(mut_qs.knorm_dev.data()),
                pd + off_v,
                static_cast<const float*>(mut_qs.gate_q_dev.data()),
                static_cast<const std::int32_t*>(mut_qs.sel_groups_dev.data()),
                static_cast<std::uint16_t*>(im.qsa_gated_f16.data()),
                1, pos_arg, n_heads, n_kv, hd, kpool, n_top_cap_step, pdev);
        } else if (im.qsa_kv_q8 && mut_qs.k_code && mut_qs.v_code) {
            kernel_qsa_attention_step_q8(
                static_cast<std::int8_t*>(mut_qs.k_code->data()),
                static_cast<std::int8_t*>(mut_qs.v_code->data()),
                static_cast<std::uint16_t*>(mut_qs.k_scale->data()),
                static_cast<std::uint16_t*>(mut_qs.v_scale->data()),
                mut_qs.kv_cap_tok,
                static_cast<const float*>(mut_qs.qnorm_dev.data()),
                static_cast<const float*>(mut_qs.knorm_dev.data()),
                pd + off_v,
                static_cast<const float*>(mut_qs.gate_q_dev.data()),
                do_idx ? static_cast<const std::uint8_t*>(mut_qs.keep_mask_dev.data()) : nullptr,
                nullptr,
                pos_arg,
                static_cast<std::size_t>(n_heads), static_cast<std::size_t>(n_kv), static_cast<std::size_t>(hd),
                static_cast<std::uint16_t*>(im.qsa_gated_f16.data()), pdev);
        } else {
            kernel_qsa_attention_step_f32(
                static_cast<float*>(mut_qs.k_cache->data()),
                static_cast<float*>(mut_qs.v_cache->data()),
                mut_qs.kv_cap_tok,
                static_cast<const float*>(mut_qs.qnorm_dev.data()),
                static_cast<const float*>(mut_qs.knorm_dev.data()),
                pd + off_v,
                static_cast<const float*>(mut_qs.gate_q_dev.data()),
                do_idx ? static_cast<const std::uint8_t*>(mut_qs.keep_mask_dev.data()) : nullptr,
                nullptr,
                pos_arg,
                static_cast<std::size_t>(n_heads), static_cast<std::size_t>(n_kv), static_cast<std::size_t>(hd),
                static_cast<std::uint16_t*>(im.qsa_gated_f16.data()), pdev);
        }
        if (do_prof) { get_sycl_queue().wait(); im.subprof.qsa_attn_ms += subprof_now_ms() - t0; t0 = subprof_now_ms(); }
        const ResidentW& wo = *qs->wo;
        kernel_linear_q4_f16_f32(
            static_cast<const std::uint16_t*>(im.qsa_gated_f16.data()),
            static_cast<const std::uint32_t*>(wo.packed.data()),
            static_cast<const std::uint16_t*>(wo.scales.data()),
            nullptr, static_cast<float*>(im.qsa_out_dev.data()), 1, wo.cols, wo.rows);
        kernel_hc_combine_f32(static_cast<float*>(im.hc_res_dev.data()),
                              static_cast<const float*>(im.qsa_out_dev.data()),
                              static_cast<const float*>(im.hc_inject.data()), hc, embd);
        if (do_prof) { get_sycl_queue().wait(); im.subprof.qsa_wo_combine_ms += subprof_now_ms() - t0; }
    }
    return true;
}

bool Qwen4GpuBackend::ple_full_dev_step(int il, const float* emb,
                                        const float* norm_key, const float* norm_query,
                                        const float* norm_conv, const float* conv_w,
                                        int hc, int embd, int n_heads, int head_dim,
                                        float eps, int ngram, int kern,
                                        bool first_token) {
    Impl& im = *impl_;
    if (il < 0 || il >= im.n_layers || hc <= 0 || embd <= 0 || n_heads <= 0 || head_dim <= 0) return false;
    if (!im.graph_recording && !emb) return false;
    if (im.dbg_disable_ple_gpu) return false;
    const Impl::PleLayerDev* p = im.resolve_ple_dev(il);
    if (!p) return false;
    Impl::PleLayerDev& mut = im.ple_dev[static_cast<std::size_t>(il)];
    const std::size_t hc_dim = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
    const std::size_t ple_in = static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(head_dim);
    const int hist_rows = std::max(0, kern - 1) * ngram;
    const std::size_t hist_floats = static_cast<std::size_t>(std::max(hist_rows, 1)) * hc_dim;

    if (!mut.norm_key_dev) {
        if (im.graph_recording) return false;
        mut.norm_key_dev = std::make_unique<Buffer>(hc_dim * sizeof(float));
        mut.norm_key_dev->host_to_device(norm_key, hc_dim * sizeof(float));
        mut.norm_query_dev = std::make_unique<Buffer>(hc_dim * sizeof(float));
        mut.norm_query_dev->host_to_device(norm_query, hc_dim * sizeof(float));
        mut.norm_conv_dev = std::make_unique<Buffer>(hc_dim * sizeof(float));
        mut.norm_conv_dev->host_to_device(norm_conv, hc_dim * sizeof(float));
        mut.conv_w_dev = std::make_unique<Buffer>(hc_dim * static_cast<std::size_t>(std::max(kern, 1)) * sizeof(float));
        mut.conv_w_dev->host_to_device(conv_w, hc_dim * static_cast<std::size_t>(std::max(kern, 1)) * sizeof(float));
    }
    if (!mut.hist_dev || mut.hist_cap < static_cast<int>(hist_floats)) {
        if (im.graph_recording) return false;
        mut.hist_dev = std::make_unique<Buffer>(hist_floats * sizeof(float));
        mut.hist_cap = static_cast<int>(hist_floats);
    }
    if (mut.gated_cap < hc_dim) {
        mut.gated_scratch = Buffer(hc_dim * sizeof(float));
        mut.normed_scratch = Buffer(hc_dim * sizeof(float));
        mut.gated_cap = hc_dim;
        mut.normed_cap = hc_dim;
    }
    if (mut.key_cap < hc_dim) {
        mut.key_dev = Buffer(hc_dim * sizeof(float));
        mut.key_cap = hc_dim;
    }
    if (mut.value_cap < static_cast<std::size_t>(embd)) {
        mut.value_dev = Buffer(static_cast<std::size_t>(embd) * sizeof(float));
        mut.value_cap = static_cast<std::size_t>(embd);
    }
    // Convert pinned host emb -> device fp16 (zero sync, graph-safe).
    if (im.x_dev_f16.size() < ple_in * sizeof(std::uint16_t)) {
        im.x_dev_f16 = Buffer(ple_in * sizeof(std::uint16_t));
    }
    im.x_host_f16.ensure(ple_in);
    auto& ple_host = im.ple_emb_host_by_layer[static_cast<std::size_t>(il)];
    ple_host.ensure(ple_in);
    const bool do_prof = im.prof_active();
    double tp0 = 0.0;
    if (do_prof) { get_sycl_queue().wait(); tp0 = subprof_now_ms(); }
    if (!im.graph_recording) {
        std::memcpy(ple_host.data(), emb, ple_in * sizeof(float));
    }
    kernel_f32_to_f16_from_host(ple_host.data(),
                                static_cast<std::uint16_t*>(im.x_dev_f16.data()), ple_in);
    if (do_prof) { get_sycl_queue().wait(); im.subprof.ple_h2d_f16_ms += subprof_now_ms() - tp0; tp0 = subprof_now_ms(); }
    const auto* x16 = static_cast<const std::uint16_t*>(im.x_dev_f16.data());
    kernel_linear_q4_f16_f32(x16, static_cast<const std::uint32_t*>(p->w_key->packed.data()),
                             static_cast<const std::uint16_t*>(p->w_key->scales.data()),
                             nullptr, static_cast<float*>(mut.key_dev.data()),
                             1, p->w_key->cols, p->w_key->rows);
    kernel_linear_q4_f16_f32(x16, static_cast<const std::uint32_t*>(p->w_value->packed.data()),
                             static_cast<const std::uint16_t*>(p->w_value->scales.data()),
                             nullptr, static_cast<float*>(mut.value_dev.data()),
                             1, p->w_value->cols, p->w_value->rows);
    if (do_prof) { get_sycl_queue().wait(); im.subprof.ple_key_val_ms += subprof_now_ms() - tp0; tp0 = subprof_now_ms(); }
    const bool fk_arg = im.graph_recording ? false : first_token;
    const std::int32_t* fdev = im.graph_recording ? im.reset_flag_pinned.data() : nullptr;
    const int src_b = (im.graph_recording && im.use_pingpong) ? im.recording_src_bank : im.state_bank;
    const int dst_b = (im.graph_recording && im.use_pingpong) ? (src_b ^ 1) : src_b;
    float* hist_in = im.ple_hist_ptr_bank(il, src_b);
    float* hist_out = (dst_b != src_b) ? im.ple_hist_ptr_bank(il, dst_b) : nullptr;
    if (!hist_in) return false;
    kernel_ple_post_f32(
        static_cast<const float*>(mut.key_dev.data()),
        static_cast<const float*>(mut.value_dev.data()),
        hist_in,
        static_cast<const float*>(mut.norm_key_dev->data()),
        static_cast<const float*>(mut.norm_query_dev->data()),
        static_cast<const float*>(mut.norm_conv_dev->data()),
        static_cast<const float*>(mut.conv_w_dev->data()),
        static_cast<float*>(im.hc_res_dev.data()),
        static_cast<float*>(mut.gated_scratch.data()),
        static_cast<float*>(mut.normed_scratch.data()),
        hc, embd, eps, ngram, kern, fk_arg ? 1 : 0, fdev, hist_out);
    if (do_prof) { get_sycl_queue().wait(); im.subprof.ple_post_ms += subprof_now_ms() - tp0; }
    return true;
}



bool Qwen4GpuBackend::is_expert_resident(int il, int ex) const {
    return impl_->is_expert_resident(il, ex);
}

bool Qwen4GpuBackend::begin_token_res_hc(const float* emb, int hc, int embd) {
    if (!emb || hc <= 0 || embd <= 0) return false;
    Impl& im = *impl_;
    if (!im.graph_recording) im.release_exl3_prefill_scratch();
    im.ensure_hc_buffers(hc, embd, 0, 0);
    if (im.graph_recording) {
        kernel_hc_broadcast_from_host(im.emb_host.data(),
                                      static_cast<float*>(im.hc_res_dev.data()), hc, embd);
    } else {
        std::memcpy(im.emb_host.data(), emb, static_cast<std::size_t>(embd) * sizeof(float));
        auto& q = get_sycl_queue();
        q.memcpy(im.hc_emb_dev.data(), im.emb_host.data(), static_cast<std::size_t>(embd) * sizeof(float));
        kernel_hc_broadcast_f32(static_cast<const float*>(im.hc_emb_dev.data()),
                                static_cast<float*>(im.hc_res_dev.data()), hc, embd);
    }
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
    const bool do_prof = im.prof_active();
    const bool df_tap = im.df_gpu.ready &&
                        il < static_cast<int>(im.df_gpu.target_slot_of_layer.size()) &&
                        im.df_gpu.target_slot_of_layer[static_cast<std::size_t>(il)] >= 0;
    if (!im.enqueue_hc_mix_dev(hc_prefix, hc_norm, true, hc, embd, hc_lr, eps,
                               df_tap && !im.df_gpu.tap_use_mean,
                               static_cast<std::uint16_t*>(im.hc_mixed_f16.data()),
                               do_prof ? &im.subprof.gdn_hc_mix_ms : nullptr)) {
        return false;
    }
    if (df_tap) {
        im.df_capture_tap_auto(il, static_cast<float*>(im.df_gpu.decode_fc_acc_dev.data()),
                               static_cast<const float*>(im.hc_res_dev.data()),
                               static_cast<const float*>(im.hc_mixed.data()), 1, 0, hc, embd);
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
    im.ensure_gdn_pools(n_v, S, conv_channels, hist_rows);
    const int src_b = (im.graph_recording && im.use_pingpong) ? im.recording_src_bank : im.state_bank;
    const int dst_b = (im.graph_recording && im.use_pingpong) ? (src_b ^ 1) : src_b;
    void* state_ptr = im.gdn_state_ptr_bank(il, src_b);
    void* state_out_ptr = (dst_b != src_b) ? im.gdn_state_ptr_bank(il, dst_b) : nullptr;
    float* hist_ptr = im.gdn_hist_ptr_bank(il, src_b);
    float* hist_out_ptr = (dst_b != src_b) ? im.gdn_hist_ptr_bank(il, dst_b) : nullptr;
    if (!state_ptr || !hist_ptr) return false;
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
    const bool do_rst = im.graph_recording ? false : (pos == 0);
    const std::int32_t* rflag = im.graph_recording ? im.reset_flag_pinned.data() : nullptr;

    double tp0 = 0.0;
    if (do_prof) { get_sycl_queue().wait(); tp0 = subprof_now_ms(); }
    kernel_linear_q4_f16_f32(x16, static_cast<const std::uint32_t*>(wqkv.packed.data()),
                             static_cast<const std::uint16_t*>(wqkv.scales.data()),
                             nullptr, static_cast<float*>(im.gdn_qkvz_dev.data()), 1, wqkv.cols, wqkv.rows);
    kernel_linear_q4_f16_f32(x16, static_cast<const std::uint32_t*>(wba.packed.data()),
                             static_cast<const std::uint16_t*>(wba.scales.data()),
                             nullptr, static_cast<float*>(im.gdn_ba_dev.data()), 1, wba.cols, wba.rows);
    if (do_prof) { get_sycl_queue().wait(); im.subprof.gdn_proj_ms += subprof_now_ms() - tp0; tp0 = subprof_now_ms(); }
    kernel_gdn_prep_f32(
        static_cast<const float*>(im.gdn_qkvz_dev.data()),
        static_cast<const float*>(im.gdn_ba_dev.data()),
        conv_w_d, hist_ptr, dt_d, a_d,
        static_cast<float*>(im.gdn_qn_dev.data()),
        static_cast<float*>(im.gdn_kn_dev.data()),
        static_cast<float*>(im.gdn_vc_dev.data()),
        static_cast<float*>(im.gdn_beta_dev.data()),
        static_cast<float*>(im.gdn_gate_dev.data()),
        qkv_dim, z_dim, conv_channels, n_k, n_v, S, d_conv, eps, do_rst, rflag, hist_out_ptr);
    if (do_prof) { get_sycl_queue().wait(); im.subprof.gdn_prep_ms += subprof_now_ms() - tp0; tp0 = subprof_now_ms(); }
    if (im.gdn_fp16_state) {
        kernel_gdn_state_update_f16_state(
            static_cast<std::uint16_t*>(state_ptr),
            static_cast<const float*>(im.gdn_qn_dev.data()),
            static_cast<const float*>(im.gdn_kn_dev.data()),
            static_cast<const float*>(im.gdn_vc_dev.data()),
            static_cast<const float*>(im.gdn_gate_dev.data()),
            static_cast<const float*>(im.gdn_beta_dev.data()),
            static_cast<float*>(im.gdn_out_dev.data()),
            static_cast<std::size_t>(n_v), static_cast<std::size_t>(n_k),
            static_cast<std::size_t>(S), do_rst, rflag,
            static_cast<std::uint16_t*>(state_out_ptr));
    } else {
        kernel_gdn_state_update_f32(
            static_cast<float*>(state_ptr),
            static_cast<const float*>(im.gdn_qn_dev.data()),
            static_cast<const float*>(im.gdn_kn_dev.data()),
            static_cast<const float*>(im.gdn_vc_dev.data()),
            static_cast<const float*>(im.gdn_gate_dev.data()),
            static_cast<const float*>(im.gdn_beta_dev.data()),
            static_cast<float*>(im.gdn_out_dev.data()),
            static_cast<std::size_t>(n_v), static_cast<std::size_t>(n_k),
            static_cast<std::size_t>(S), do_rst, rflag,
            static_cast<float*>(state_out_ptr));
    }
    if (do_prof) { get_sycl_queue().wait(); im.subprof.gdn_state_ms += subprof_now_ms() - tp0; tp0 = subprof_now_ms(); }
    const float* z_d = static_cast<const float*>(im.gdn_qkvz_dev.data()) + qkv_dim;
    kernel_gdn_norm_gate_f16(
        static_cast<const float*>(im.gdn_out_dev.data()), z_d, norm_d,
        static_cast<std::uint16_t*>(im.gdn_norm_f16.data()),
        static_cast<std::size_t>(n_v), static_cast<std::size_t>(S), eps);
    if (do_prof) { get_sycl_queue().wait(); im.subprof.gdn_norm_gate_ms += subprof_now_ms() - tp0; tp0 = subprof_now_ms(); }
    kernel_linear_q4_f16_f32(
        static_cast<const std::uint16_t*>(im.gdn_norm_f16.data()),
        static_cast<const std::uint32_t*>(wout.packed.data()),
        static_cast<const std::uint16_t*>(wout.scales.data()),
        nullptr, static_cast<float*>(im.gdn_final_out.data()), 1, wout.cols, wout.rows);
    kernel_hc_combine_f32(static_cast<float*>(im.hc_res_dev.data()),
                          static_cast<const float*>(im.gdn_final_out.data()),
                          static_cast<const float*>(im.hc_inject.data()), hc, embd);
    if (do_prof) { get_sycl_queue().wait(); im.subprof.gdn_out_combine_ms += subprof_now_ms() - tp0; }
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
    im.ensure_qsa_kv(L, static_cast<std::size_t>(pos), total_tok, kv_dim, n_kv, hd);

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
        if (im.qsa_kv_q8 && L.k_code && L.v_code) {
            kernel_qsa_attention_step_q8(
                static_cast<std::int8_t*>(L.k_code->data()),
                static_cast<std::int8_t*>(L.v_code->data()),
                static_cast<std::uint16_t*>(L.k_scale->data()),
                static_cast<std::uint16_t*>(L.v_scale->data()),
                L.cap_tok,
                ind + off_q, ind + off_k, ind + off_v, ind + off_gate, mask_dev, nullptr,
                static_cast<std::size_t>(pos), static_cast<std::size_t>(n_heads),
                static_cast<std::size_t>(n_kv), static_cast<std::size_t>(hd),
                static_cast<std::uint16_t*>(im.qsa_gated_f16.data()), nullptr);
        } else {
            kernel_qsa_attention_step_f32(
                static_cast<float*>(L.k->data()), static_cast<float*>(L.v->data()), L.cap_tok,
                ind + off_q, ind + off_k, ind + off_v, ind + off_gate, mask_dev, nullptr,
                static_cast<std::size_t>(pos), static_cast<std::size_t>(n_heads),
                static_cast<std::size_t>(n_kv), static_cast<std::size_t>(hd),
                static_cast<std::uint16_t*>(im.qsa_gated_f16.data()));
        }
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
    const std::size_t desc_stride = static_cast<std::size_t>(std::max(1, n_used + 1)) * 16;
    if (im.moe_desc_stride_u32 < desc_stride) {
        im.moe_desc_stride_u32 = desc_stride;
        im.desc_dev = Buffer(desc_stride * sizeof(std::uint32_t));
        im.moe_desc_host_ring.ensure(static_cast<std::size_t>(std::max(1, im.n_layers)) * desc_stride);
    }

    const std::string hc_prefix = "blk." + std::to_string(il) + ".hc_ffn_";
    const bool do_prof = im.prof_active();
    if (!im.enqueue_hc_mix_dev(hc_prefix, hc_norm, true, hc, embd, hc_lr, eps,
                               true, static_cast<std::uint16_t*>(im.moe_cur_f16.data()),
                               do_prof ? &im.subprof.ffn_hc_mix_ms : nullptr,
                               do_prof)) {
        return false;
    }

    auto& q = get_sycl_queue();
    const auto* cur16 = static_cast<const std::uint16_t*>(im.moe_cur_f16.data());
    const Impl::LayerSlots& L = im.layer_slots[static_cast<std::size_t>(il)];
    const bool arena_ok = ((L.n_slots > 0 || L.n_q3_slots > 0 || L.n_q2_slots > 0) && im.raw_arena != nullptr);

    // ---- v0.9.5 GPU Router + Fused MoE Fast Path ----
    // GPU router picks top-k experts with LocalMaxxer bias, writes absolute-address descriptors
    // for VRAM + pinned spillover + shared expert at index n_gpu, and records any misses into
    // pinned host buffers. `kernel_moe_bmg_q4_f16_dyn_hc` immediately executes routed + shared
    // experts fused with HC residual combine.
    if (im.exl3_active && (n_ff == n_ff_sh)) {
        im.ensure_moe_device_tables();
        ensure_sycl_scratch_capacity(16ull << 20);
        auto* router_dev = static_cast<float*>(im.moe_router_dev.data());
        kernel_linear_q4_f16_f32(cur16, static_cast<const std::uint32_t*>(wr.packed.data()),
                                 static_cast<const std::uint16_t*>(wr.scales.data()),
                                 nullptr, router_dev, 1, wr.cols, wr.rows);
        const std::uint64_t l_base = reinterpret_cast<std::uint64_t>(im.exl3_arena->data()) +
                                     static_cast<std::uint64_t>(il) * static_cast<std::uint64_t>(n_exp) * im.exl3_slot_bytes;
        const double e3_tp0 = do_prof ? (get_sycl_queue().wait(), subprof_now_ms()) : 0.0;
        if (im.exl3_wpack_active) {
            kernel_moe_router_topk_exl3_desc_par(
                router_dev,
                static_cast<std::uint32_t*>(im.desc_dev.data()),
                static_cast<std::uint32_t*>(im.exl3_m1_mask_dev.data()),
                static_cast<float*>(im.exl3_m1_w_dev.data()),
                static_cast<std::uint32_t*>(im.moe_meta_dev.data()),
                l_base, im.exl3_slot_bytes, im.exl3_gu_proj_bytes, im.exl3_gu_tr_bytes, im.exl3_d_tr_bytes,
                1, static_cast<std::uint32_t>(n_exp), static_cast<std::uint32_t>(n_used));
            kernel_moe_exl3_wpack_hc_f16(
                cur16,
                static_cast<const std::uint32_t*>(im.desc_dev.data()),
                static_cast<const std::uint32_t*>(im.exl3_m1_mask_dev.data()),
                static_cast<const float*>(im.exl3_m1_w_dev.data()),
                static_cast<const std::uint32_t*>(im.moe_meta_dev.data()),
                static_cast<float*>(im.hc_res_dev.data()),
                static_cast<const float*>(im.hc_inject.data()),
                1, static_cast<std::size_t>(n_used), embd_z, ffn_z, hc);
            if (do_prof) { get_sycl_queue().wait(); im.subprof.ffn_moe_p1_ms += subprof_now_ms() - e3_tp0; }
        } else if (im.exl3_stream) {
            kernel_moe_router_topk_exl3_desc_par(
                router_dev,
                static_cast<std::uint32_t*>(im.desc_dev.data()),
                static_cast<std::uint32_t*>(im.exl3_m1_mask_dev.data()),
                static_cast<float*>(im.exl3_m1_w_dev.data()),
                static_cast<std::uint32_t*>(im.moe_meta_dev.data()),
                l_base, im.exl3_slot_bytes, im.exl3_gu_proj_bytes, im.exl3_gu_tr_bytes, im.exl3_d_tr_bytes,
                1, static_cast<std::uint32_t>(n_exp), static_cast<std::uint32_t>(n_used));
            kernel_moe_exl3_stream_hc_f16(
                cur16,
                static_cast<const std::uint32_t*>(im.desc_dev.data()),
                static_cast<const std::uint32_t*>(im.exl3_m1_mask_dev.data()),
                static_cast<const float*>(im.exl3_m1_w_dev.data()),
                static_cast<const std::uint32_t*>(im.moe_meta_dev.data()),
                static_cast<float*>(im.hc_res_dev.data()),
                static_cast<const float*>(im.hc_inject.data()),
                1, static_cast<std::size_t>(n_used), embd_z, ffn_z, hc);
            if (do_prof) { get_sycl_queue().wait(); im.subprof.ffn_moe_p1_ms += subprof_now_ms() - e3_tp0; }
        } else {
            kernel_moe_router_topk_exl3_desc(
                router_dev,
                static_cast<std::uint32_t*>(im.desc_dev.data()),
                static_cast<std::uint32_t*>(im.exl3_m1_mask_dev.data()),
                static_cast<float*>(im.exl3_m1_w_dev.data()),
                static_cast<std::uint32_t*>(im.moe_meta_dev.data()),
                l_base, im.exl3_slot_bytes, im.exl3_gu_proj_bytes, im.exl3_gu_tr_bytes, im.exl3_d_tr_bytes,
                1, static_cast<std::uint32_t>(n_exp), static_cast<std::uint32_t>(n_used));
            kernel_moe_exl3_batch_hc_f16(
                cur16,
                static_cast<const std::uint32_t*>(im.desc_dev.data()),
                static_cast<const std::uint32_t*>(im.exl3_m1_mask_dev.data()),
                static_cast<const float*>(im.exl3_m1_w_dev.data()),
                static_cast<const std::uint32_t*>(im.moe_meta_dev.data()),
                static_cast<float*>(im.hc_res_dev.data()),
                static_cast<const float*>(im.hc_inject.data()),
                1, static_cast<std::size_t>(n_used), embd_z, ffn_z, hc);
            if (do_prof) { get_sycl_queue().wait(); im.subprof.ffn_moe_p1_ms += subprof_now_ms() - e3_tp0; }
        }
        kernel_moe_exl3_add_shared_q4_hc_f16(
            cur16,
            static_cast<const std::uint32_t*>(ms->sh_gate->packed.data()),
            static_cast<const std::uint16_t*>(ms->sh_gate->scales.data()),
            static_cast<const std::uint32_t*>(ms->sh_up->packed.data()),
            static_cast<const std::uint16_t*>(ms->sh_up->scales.data()),
            static_cast<const std::uint32_t*>(ms->sh_down->packed.data()),
            static_cast<const std::uint16_t*>(ms->sh_down->scales.data()),
            ms->gate_inp_shexp_dev ? static_cast<const float*>(ms->gate_inp_shexp_dev->data()) : nullptr,
            static_cast<float*>(im.hc_res_dev.data()),
            static_cast<const float*>(im.hc_inject.data()),
            1, embd_z, ffn_z, hc);
        if (!im.graph_recording) {
            im.vram_ex_hits += static_cast<std::size_t>(n_used);
            im.hits += static_cast<std::size_t>(n_used) * 3u;
        }
        return true;
    }

    if (im.dbg_disable_moe_gpu || im.force_safe_moe) {
        // Fall through to host-routing safe path below.
    } else if (arena_ok && (n_ff == n_ff_sh)) {
        im.ensure_moe_device_tables();
        std::uint32_t* meta_layer = im.moe_meta_ring.data() + static_cast<std::size_t>(il) * 8;
        auto& sel_buf = im.moe_sel_ids_pinned[static_cast<std::size_t>(il)];
        auto& miss_ids_buf = im.moe_miss_ids_pinned[static_cast<std::size_t>(il)];
        auto& miss_w_buf = im.moe_miss_w_pinned[static_cast<std::size_t>(il)];
        if (!im.graph_recording) {
            im.poll_promotions();
            im.flush_slot_table_if_dirty();
            sel_buf.ensure(16);
            miss_ids_buf.ensure(16);
            miss_w_buf.ensure(16);
            meta_layer[0] = 1;
            meta_layer[1] = 0;
            meta_layer[2] = 0;
            meta_layer[3] = static_cast<std::uint32_t>(n_used);
        }

        auto* router_dev = static_cast<float*>(im.moe_router_dev.data());
        const auto* x_mixed_f32 = static_cast<const float*>(im.hc_mixed.data());
        double tp0 = 0.0;
        if (do_prof) { get_sycl_queue().wait(); tp0 = subprof_now_ms(); }
        kernel_linear_q4_f16_f32(cur16, static_cast<const std::uint32_t*>(wr.packed.data()),
                                 static_cast<const std::uint16_t*>(wr.scales.data()),
                                 nullptr, router_dev, 1, wr.cols, wr.rows);
        if (do_prof) { get_sycl_queue().wait(); im.subprof.ffn_router_gemv_ms += subprof_now_ms() - tp0; tp0 = subprof_now_ms(); }
        const std::uint64_t vram_base = reinterpret_cast<std::uint64_t>(im.raw_arena->data());
        const std::uint64_t spill_base = im.spill_pool.data()
            ? reinterpret_cast<std::uint64_t>(im.spill_pool.data()) : 0ull;
        const std::uint64_t sh_gp = reinterpret_cast<std::uint64_t>(ms->sh_gate->packed.data());
        const std::uint64_t sh_gs = reinterpret_cast<std::uint64_t>(ms->sh_gate->scales.data());
        const std::uint64_t sh_up = reinterpret_cast<std::uint64_t>(ms->sh_up->packed.data());
        const std::uint64_t sh_us = reinterpret_cast<std::uint64_t>(ms->sh_up->scales.data());
        const std::uint64_t sh_dp = reinterpret_cast<std::uint64_t>(ms->sh_down->packed.data());
        const std::uint64_t sh_ds = reinterpret_cast<std::uint64_t>(ms->sh_down->scales.data());
        const std::uint32_t* vram_slot_tab =
            static_cast<const std::uint32_t*>(im.moe_slot_table_dev.data()) +
            static_cast<std::size_t>(il) * static_cast<std::size_t>(n_exp);

        kernel_moe_router_topk_desc(
            router_dev, vram_slot_tab, x_mixed_f32,
            ms->gate_inp_shexp_dev ? static_cast<const float*>(ms->gate_inp_shexp_dev->data()) : nullptr,
            static_cast<std::uint32_t*>(im.desc_dev.data()),
            static_cast<std::uint32_t*>(im.moe_meta_dev.data()),
            sel_buf.data(), miss_ids_buf.data(), miss_w_buf.data(),
            vram_base, spill_base, L.base_off, L.slot_size, static_cast<std::uint64_t>(im.spill_slot_size),
            L.g_off, L.g_packed_bytes, L.u_off, L.u_packed_bytes, L.d_off, L.d_packed_bytes,
            sh_gp, sh_gs, sh_up, sh_us, sh_dp, sh_ds,
            lam, prot, static_cast<std::uint32_t>(n_exp), static_cast<std::uint32_t>(n_used), embd,
            im.moe_miss_flag_pinned.data(), meta_layer,
            L.q3_base_off, static_cast<std::uint64_t>(L.q3_slot_size),
            static_cast<std::uint64_t>(L.q3_g_off), static_cast<std::uint64_t>(L.q3_g_packed_bytes),
            static_cast<std::uint64_t>(L.q3_u_off), static_cast<std::uint64_t>(L.q3_u_packed_bytes),
            static_cast<std::uint64_t>(L.q3_d_off), static_cast<std::uint64_t>(L.q3_d_packed_bytes),
            L.q2_base_off, static_cast<std::uint64_t>(L.q2_slot_size),
            static_cast<std::uint64_t>(L.q2_g_off), static_cast<std::uint64_t>(L.q2_g_packed_bytes),
            static_cast<std::uint64_t>(L.q2_u_off), static_cast<std::uint64_t>(L.q2_u_packed_bytes),
            static_cast<std::uint64_t>(L.q2_d_off), static_cast<std::uint64_t>(L.q2_d_packed_bytes));

        if (im.graph_recording) {
            kernel_moe_bmg_q4_f16_dyn_hc(
                cur16, nullptr, static_cast<const std::uint32_t*>(im.desc_dev.data()),
                static_cast<const std::uint32_t*>(im.moe_meta_dev.data()),
                static_cast<float*>(im.hc_res_dev.data()),
                static_cast<const float*>(im.hc_inject.data()),
                static_cast<std::size_t>(n_used + 1),
                embd_z, ffn_z, hc);
            return true;
        }

        q.wait();
        if (do_prof) { im.subprof.ffn_router_topk_ms += subprof_now_ms() - tp0; }
        const int n_miss = static_cast<int>(meta_layer[1]);
        const int n_gpu = static_cast<int>(meta_layer[2]);
        const int n_used_picked = static_cast<int>(meta_layer[3]);
        float* urow = im.usage.data() + static_cast<std::size_t>(il) * static_cast<std::size_t>(n_exp);
        int n_vram_used = 0;
        int n_spill_used = 0;
        for (int k = 0; k < n_used_picked; ++k) {
            const int ex = static_cast<int>(sel_buf.data()[k]);
            if (ex >= 0 && ex < n_exp) {
                urow[ex] += 1.0f;
                if (L.expert_slot[static_cast<std::size_t>(ex)] >= 0 ||
                    (static_cast<std::size_t>(ex) < L.expert_q3_slot.size() &&
                     L.expert_q3_slot[static_cast<std::size_t>(ex)] >= 0) ||
                    (static_cast<std::size_t>(ex) < L.expert_q2_slot.size() &&
                     L.expert_q2_slot[static_cast<std::size_t>(ex)] >= 0)) ++n_vram_used;
                else if (im.spill_map.find(Impl::spill_key(il, ex)) != im.spill_map.end()) ++n_spill_used;
            }
        }
        im.vram_ex_hits += static_cast<std::size_t>(n_vram_used);
        im.spill_ex_hits += static_cast<std::size_t>(n_spill_used);
        if (do_prof) set_moe_dyn_hc_subprofile_sinks(&im.subprof.ffn_moe_p1_ms, &im.subprof.ffn_moe_p2_ms);
        kernel_moe_bmg_q4_f16_dyn_hc(
            cur16, nullptr, static_cast<const std::uint32_t*>(im.desc_dev.data()),
            static_cast<const std::uint32_t*>(im.moe_meta_dev.data()),
            static_cast<float*>(im.hc_res_dev.data()),
            static_cast<const float*>(im.hc_inject.data()),
            static_cast<std::size_t>(n_used + 1),
            embd_z, ffn_z, hc);
        if (do_prof) set_moe_dyn_hc_subprofile_sinks(nullptr, nullptr);
        if (n_miss == 0) {
            im.hits += static_cast<std::size_t>(n_gpu) * 3;
            return true;
        }
        // Rare miss path: fetch hc_mixed for CPU microbatch; GPU dyn_hc runs concurrently.
        const double tm0 = do_prof ? subprof_now_ms() : 0.0;
        q.memcpy(im.hc_mixed_host.data(), im.hc_mixed.data(), embd_z * sizeof(float)).wait();
        std::vector<int> m_cpu(static_cast<std::size_t>(n_miss));
        std::vector<float> m_w(static_cast<std::size_t>(n_miss));
        for (int i = 0; i < n_miss; ++i) {
            const int ex = static_cast<int>(miss_ids_buf.data()[i]);
            m_cpu[static_cast<std::size_t>(i)] = ex;
            m_w[static_cast<std::size_t>(i)] = miss_w_buf.data()[i];
            if (ex >= 0 && ex < n_exp && urow[ex] >= 2.0f) {
                im.enqueue_promotion(il, ex, urow[ex]);
            }
        }
        std::fill_n(im.moe_cpu_host.data(), embd_z, 0.0f);
        if (!im.run_cpu_microbatch(il, m_cpu, m_w, im.hc_mixed_host.data(),
                                   im.moe_cpu_host.data(), embd, n_ff)) {
            return false;
        }
        q.memcpy(im.moe_cpu_dev.data(), im.moe_cpu_host.data(), embd_z * sizeof(float));
        kernel_moe_combine_share_hc_f32(static_cast<const float*>(im.moe_cpu_dev.data()),
                                        nullptr, nullptr, nullptr,
                                        static_cast<float*>(im.hc_res_dev.data()),
                                        static_cast<const float*>(im.hc_inject.data()),
                                        embd_z, hc);
        if (do_prof) { q.wait(); im.subprof.ffn_moe_miss_ms += subprof_now_ms() - tm0; }
        im.hits += static_cast<std::size_t>(n_gpu) * 3;
        im.misses += static_cast<std::size_t>(n_miss) * 3;
        im.cpu_ex_misses += static_cast<std::size_t>(n_miss);
        return true;
    }

    // Fallback host-routing path (used when arena not initialized or safe rollback active).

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
            const bool in_q4 = Lr.expert_slot[static_cast<std::size_t>(e)] >= 0;
            const bool in_q3 = static_cast<std::size_t>(e) < Lr.expert_q3_slot.size() &&
                               Lr.expert_q3_slot[static_cast<std::size_t>(e)] >= 0;
            const bool in_q2 = static_cast<std::size_t>(e) < Lr.expert_q2_slot.size() &&
                               Lr.expert_q2_slot[static_cast<std::size_t>(e)] >= 0;
            im.route_res[static_cast<std::size_t>(e)] = (in_q4 || in_q3 || in_q2) ? 1 : 0;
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
    im.poll_promotions();
    ++im.spill_seq_counter;

    struct ResolvedGpuExp { int ex; float w; std::uint64_t sbase; std::uint32_t fmt; };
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
            gpu_ex.push_back({e, w, sbase, 0u});
            ++im.vram_ex_hits;
            continue;
        }
        const int q3_slot = (arena_ok && static_cast<std::size_t>(e) < L.expert_q3_slot.size())
            ? L.expert_q3_slot[static_cast<std::size_t>(e)] : -1;
        if (q3_slot >= 0) {
            const std::uint64_t sbase = L.q3_base_off + static_cast<std::uint64_t>(q3_slot) * L.q3_slot_size;
            gpu_ex.push_back({e, w, sbase, 1u});
            ++im.vram_ex_hits;
            continue;
        }
        const int q2_slot = (arena_ok && static_cast<std::size_t>(e) < L.expert_q2_slot.size())
            ? L.expert_q2_slot[static_cast<std::size_t>(e)] : -1;
        if (q2_slot >= 0) {
            const std::uint64_t sbase = L.q2_base_off + static_cast<std::uint64_t>(q2_slot) * L.q2_slot_size;
            gpu_ex.push_back({e, w, sbase, 2u});
            ++im.vram_ex_hits;
            continue;
        }
        bool streamed = false;
        const std::size_t stg_sz = im.spill_is_q2 ? L.q2_slot_size : L.slot_size;
        if (arena_ok && im.scratch_n_slots > 0 && scratch_used < im.scratch_n_slots &&
            im.spill_n_slots > 0 && stg_sz <= im.scratch_slot_size &&
            stg_sz <= im.spill_slot_size) {
            // Tier 2: Pinned host spillover pool -> async PCIe DMA into VRAM scratch slot.
            if (std::uint8_t* sp = im.spill_find(il, e)) {
                const std::uint64_t sbase = im.scratch_base_off +
                    static_cast<std::uint64_t>(scratch_used++) * im.scratch_slot_size;
                q.memcpy(static_cast<std::uint8_t*>(im.raw_arena->data()) + sbase, sp, stg_sz);
                gpu_ex.push_back({e, w, sbase, im.spill_is_q2 ? 2u : 0u});
                ++im.spill_ex_hits;
                streamed = true;
                if (urow[e] >= 4.0f) im.enqueue_promotion(il, e, urow[e]);
            } else if (im.spill_is_q2 ? im.has_q2_expert_on_disk(il, e) : im.has_expert_on_disk(il, e)) {
                // Tier 3: NVMe disk cache -> pinned spillover slot -> async DMA to VRAM scratch.
                auto pr = im.spill_alloc(il, e);
                if (pr.first >= 0 && pr.second &&
                    (im.spill_is_q2 ? im.read_q2_expert_from_disk(il, e, pr.second, stg_sz)
                                    : im.read_expert_from_disk(il, e, pr.second, stg_sz))) {
                    const std::uint64_t sbase = im.scratch_base_off +
                        static_cast<std::uint64_t>(scratch_used++) * im.scratch_slot_size;
                    q.memcpy(static_cast<std::uint8_t*>(im.raw_arena->data()) + sbase, pr.second, stg_sz);
                    gpu_ex.push_back({e, w, sbase, im.spill_is_q2 ? 2u : 0u});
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
            const std::uint32_t gf = ge.fmt;
            const std::uint64_t gp = sbase + (gf == 1u ? L.q3_g_off : gf == 2u ? L.q2_g_off : L.g_off);
            const std::uint64_t gs = gp + (gf == 1u ? L.q3_g_packed_bytes : gf == 2u ? L.q2_g_packed_bytes : L.g_packed_bytes);
            const std::uint64_t up = sbase + (gf == 1u ? L.q3_u_off : gf == 2u ? L.q2_u_off : L.u_off);
            const std::uint64_t us = up + (gf == 1u ? L.q3_u_packed_bytes : gf == 2u ? L.q2_u_packed_bytes : L.u_packed_bytes);
            const std::uint64_t dp = sbase + (gf == 1u ? L.q3_d_off : gf == 2u ? L.q2_d_off : L.d_off);
            const std::uint64_t ds = dp + (gf == 1u ? L.q3_d_packed_bytes : gf == 2u ? L.q2_d_packed_bytes : L.d_packed_bytes);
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
            desc_slot[i * 16 + 14] = ge.fmt;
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
        kernel_moe_combine_share_hc_f32(static_cast<const float*>(im.moe_routed_dev.data()),
                                        static_cast<const float*>(im.moe_sh_down_dev.data()),
                                        static_cast<const float*>(im.hc_mixed.data()),
                                        gate_inp_dev,
                                        static_cast<float*>(im.hc_res_dev.data()),
                                        static_cast<const float*>(im.hc_inject.data()),
                                        embd_z, hc);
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
    if (!hc_norm || (!im.graph_recording && !logits_out) || vocab <= 0) return false;
    if (!im.lm_head_w) {
        auto it = im.resident.find("output.weight");
        if (it == im.resident.end()) return false;
        im.lm_head_w = &it->second;
    }
    const ResidentW& w = *im.lm_head_w;
    if (w.cols != static_cast<std::size_t>(embd) || w.rows != static_cast<std::size_t>(vocab))
        return false;
    im.ensure_hc_buffers(hc, embd, hc_lr, static_cast<std::size_t>(hc_lr));
    const bool do_prof = im.prof_active();
    if (!im.enqueue_hc_mix_dev("output_hc_", hc_norm, false, hc, embd, hc_lr, eps,
                               false, static_cast<std::uint16_t*>(im.hc_mixed_f16.data()),
                               do_prof ? &im.subprof.lm_hc_mix_ms : nullptr)) {
        return false;
    }
    if (im.lm_out_cap < static_cast<std::size_t>(vocab)) {
        if (im.graph_recording) return false;
        im.lm_out_dev = Buffer(static_cast<std::size_t>(vocab) * sizeof(float));
        im.lm_out_host.ensure(static_cast<std::size_t>(vocab));
        im.lm_argmax_dev = Buffer(sizeof(std::int32_t));
        im.lm_argmax_host.ensure(1);
        im.lm_top64_val_dev = Buffer(64u * sizeof(float));
        im.lm_top64_idx_dev = Buffer(64u * sizeof(std::int32_t));
        im.lm_top64_val_host.ensure(64u);
        im.lm_top64_idx_host.ensure(64u);
        im.lm_out_cap = static_cast<std::size_t>(vocab);
    }
    auto& q = get_sycl_queue();
    double tp0 = 0.0;
    if (do_prof) { q.wait(); tp0 = subprof_now_ms(); }
    static const bool lm_fused_top64 = []() {
        const char* e = bm_getenv_cstr("BATTLEMAGE_LM_FUSED_TOP64");
        return !e || e[0] != '0';
    }();
    if (im.zero_d2h && lm_fused_top64) {
        kernel_linear_q4_w4a8_top64_f16(
            static_cast<const std::uint16_t*>(im.hc_mixed_f16.data()),
            static_cast<const std::uint32_t*>(w.packed.data()),
            static_cast<const std::uint16_t*>(w.scales.data()),
            static_cast<float*>(im.lm_out_dev.data()),
            static_cast<float*>(im.lm_top64_val_dev.data()),
            static_cast<std::int32_t*>(im.lm_top64_idx_dev.data()),
            1, w.cols, w.rows);
        if (do_prof) { q.wait(); im.subprof.lm_head_ms += subprof_now_ms() - tp0; }
        q.memcpy(im.lm_top64_val_host.data(), im.lm_top64_val_dev.data(), 64u * sizeof(float));
        q.memcpy(im.lm_top64_idx_host.data(), im.lm_top64_idx_dev.data(), 64u * sizeof(std::int32_t));
    } else {
        kernel_linear_q4_f16_f32(static_cast<const std::uint16_t*>(im.hc_mixed_f16.data()),
                                 static_cast<const std::uint32_t*>(w.packed.data()),
                                 static_cast<const std::uint16_t*>(w.scales.data()),
                                 nullptr, static_cast<float*>(im.lm_out_dev.data()), 1, w.cols, w.rows);
        if (do_prof) { q.wait(); im.subprof.lm_head_ms += subprof_now_ms() - tp0; }
        if (im.zero_d2h) {
            kernel_sample_top64_f32(static_cast<const float*>(im.lm_out_dev.data()),
                                    nullptr, 0,
                                    static_cast<float*>(im.lm_top64_val_dev.data()),
                                    static_cast<std::int32_t*>(im.lm_top64_idx_dev.data()),
                                    static_cast<std::size_t>(vocab));
            q.memcpy(im.lm_top64_val_host.data(), im.lm_top64_val_dev.data(), 64u * sizeof(float));
            q.memcpy(im.lm_top64_idx_host.data(), im.lm_top64_idx_dev.data(), 64u * sizeof(std::int32_t));
        } else {
            q.memcpy(im.lm_out_host.data(), im.lm_out_dev.data(),
                     static_cast<std::size_t>(vocab) * sizeof(float));
        }
    }
    if (im.df_gpu.ready) {
        const std::size_t H = static_cast<std::size_t>(im.df_gpu.hidden);
        if (im.graph_recording) {
            im.df_ingest_fc_rows(static_cast<const float*>(im.df_gpu.decode_fc_acc_dev.data()),
                                 0, 1, im.pos_pinned.data());
            kernel_zero_f32(static_cast<float*>(im.df_gpu.decode_fc_acc_dev.data()), H);
        }
    }
    if (im.graph_recording) return true;
    q.wait();
    if (do_prof) {
        if (!im.all_experts_covered()) {
            im.ensure_snapshot_pools();
            const double ts0 = subprof_now_ms();
            im.enqueue_snapshot_recurrent_state_async();
            q.wait();
            im.subprof.graph_snap_ms += subprof_now_ms() - ts0;
        }
        ++im.subprof.tokens_profiled;
    }
    if (im.zero_d2h) {
        std::fill_n(im.lm_out_host.data(), static_cast<std::size_t>(vocab),
                    -std::numeric_limits<float>::infinity());
        for (int k = 0; k < 64; ++k) {
            const std::int32_t id = im.lm_top64_idx_host[static_cast<std::size_t>(k)];
            if (id >= 0 && static_cast<std::size_t>(id) < static_cast<std::size_t>(vocab)) {
                im.lm_out_host[static_cast<std::size_t>(id)] = im.lm_top64_val_host[static_cast<std::size_t>(k)];
            }
        }
    }
    std::memcpy(logits_out, im.lm_out_host.data(), static_cast<std::size_t>(vocab) * sizeof(float));
    if (im.df_gpu.ready && im.current_pos >= 0) {
        im.df_finish_decode_token(static_cast<int>(im.current_pos));
    }
    return true;
}

bool Qwen4GpuBackend::output_hc_lm_argmax_dev_step(const float* hc_norm, int hc, int embd,
                                                   int hc_lr, float eps, int vocab,
                                                   std::int32_t* out_token) {
    Impl& im = *impl_;
    if (!hc_norm || (!im.graph_recording && !out_token) || vocab <= 0) return false;
    if (!im.lm_head_w) {
        auto it = im.resident.find("output.weight");
        if (it == im.resident.end()) return false;
        im.lm_head_w = &it->second;
    }
    const ResidentW& w = *im.lm_head_w;
    if (w.cols != static_cast<std::size_t>(embd) || w.rows != static_cast<std::size_t>(vocab))
        return false;
    im.ensure_hc_buffers(hc, embd, hc_lr, static_cast<std::size_t>(hc_lr));
    const bool do_prof = im.prof_active();
    if (!im.enqueue_hc_mix_dev("output_hc_", hc_norm, false, hc, embd, hc_lr, eps,
                               false, static_cast<std::uint16_t*>(im.hc_mixed_f16.data()),
                               do_prof ? &im.subprof.lm_hc_mix_ms : nullptr)) {
        return false;
    }
    if (im.lm_out_cap < static_cast<std::size_t>(vocab)) {
        if (im.graph_recording) return false;
        im.lm_out_dev = Buffer(static_cast<std::size_t>(vocab) * sizeof(float));
        im.lm_out_host.ensure(static_cast<std::size_t>(vocab));
        im.lm_argmax_dev = Buffer(sizeof(std::int32_t));
        im.lm_argmax_host.ensure(1);
        im.lm_out_cap = static_cast<std::size_t>(vocab);
    }
    auto& q = get_sycl_queue();
    double tp0 = 0.0;
    if (do_prof) { q.wait(); tp0 = subprof_now_ms(); }
    kernel_linear_q4_f16_f32(static_cast<const std::uint16_t*>(im.hc_mixed_f16.data()),
                             static_cast<const std::uint32_t*>(w.packed.data()),
                             static_cast<const std::uint16_t*>(w.scales.data()),
                             nullptr, static_cast<float*>(im.lm_out_dev.data()), 1, w.cols, w.rows);
    if (do_prof) { q.wait(); im.subprof.lm_head_ms += subprof_now_ms() - tp0; tp0 = subprof_now_ms(); }
    kernel_argmax_f32_single(static_cast<const float*>(im.lm_out_dev.data()),
                             static_cast<std::int32_t*>(im.lm_argmax_dev.data()),
                             static_cast<std::size_t>(vocab));
    q.memcpy(im.lm_argmax_host.data(), im.lm_argmax_dev.data(), sizeof(std::int32_t));
    if (im.df_gpu.ready && im.graph_recording) {
        const std::size_t H = static_cast<std::size_t>(im.df_gpu.hidden);
        im.df_ingest_fc_rows(static_cast<const float*>(im.df_gpu.decode_fc_acc_dev.data()),
                             0, 1, im.pos_pinned.data());
        kernel_zero_f32(static_cast<float*>(im.df_gpu.decode_fc_acc_dev.data()), H);
    }
    if (im.graph_recording) return true;
    q.wait();
    if (do_prof) {
        im.subprof.lm_argmax_ms += subprof_now_ms() - tp0;
        if (!im.all_experts_covered()) {
            im.ensure_snapshot_pools();
            const double ts0 = subprof_now_ms();
            im.enqueue_snapshot_recurrent_state_async();
            q.wait();
            im.subprof.graph_snap_ms += subprof_now_ms() - ts0;
        }
        ++im.subprof.tokens_profiled;
    }
    *out_token = im.lm_argmax_host[0];
    if (im.df_gpu.ready && im.current_pos >= 0) {
        im.df_finish_decode_token(static_cast<int>(im.current_pos));
    }
    return true;
}

void Qwen4GpuBackend::set_token_pos(std::int64_t pos) {
    Impl& im = *impl_;
    im.current_pos = pos;
    im.pos_pinned.ensure(1);
    im.pos_pinned[0] = pos;
    im.reset_flag_pinned.ensure(1);
    im.reset_flag_pinned[0] = (pos == 0) ? 1 : 0;
    im.moe_miss_flag_pinned.ensure(1);
    im.moe_miss_flag_pinned[0] = 0;
    im.last_seen_pos = pos;
}

void Qwen4GpuBackend::reset_backend_state() {
    Impl& im = *impl_;
    im.current_pos = -1;
    im.state_bank = 0;
    im.recording_src_bank = 0;
    im.last_graph_was_pingpong = false;
    im.reset_flag_pinned.ensure(1);
    im.reset_flag_pinned[0] = 1;
    im.pos_pinned.ensure(1);
    im.pos_pinned[0] = 0;
    auto& q = get_sycl_queue();
    for (std::size_t i = 0; i < im.ple_dev.size(); ++i) {
        auto& pl = im.ple_dev[i];
        if (pl.hist_dev && pl.hist_cap > 0) {
            q.memset(pl.hist_dev->data(), 0, static_cast<std::size_t>(pl.hist_cap) * sizeof(float));
        }
        if (i < im.ple_hist_snap.size() && im.ple_hist_snap[i] && pl.hist_cap > 0) {
            q.memset(im.ple_hist_snap[i]->data(), 0, static_cast<std::size_t>(pl.hist_cap) * sizeof(float));
        }
    }
    im.clear_mtp_state();
    im.df_reset_state();
    im.verify_safe_cooldown_ = 0;
    if (im.mtp_pending_h_dev_.size() > 0) q.memset(im.mtp_pending_h_dev_.data(), 0, im.mtp_pending_h_dev_.size());
    if (im.mtp_last_h_dev_.size() > 0) q.memset(im.mtp_last_h_dev_.data(), 0, im.mtp_last_h_dev_.size());
    if (im.mtp_h_ring_dev_.size() > 0) q.memset(im.mtp_h_ring_dev_.data(), 0, im.mtp_h_ring_dev_.size());
    q.wait();
}

bool Qwen4GpuBackend::snapshot_recurrent_state() {
    Impl& im = *impl_;
    im.ensure_snapshot_pools();
    im.enqueue_snapshot_recurrent_state_async();
    get_sycl_queue().wait();
    return true;
}

bool Qwen4GpuBackend::restore_recurrent_state() {
    Impl& im = *impl_;
    auto& q = get_sycl_queue();
    if (im.last_graph_was_pingpong) {
        q.wait();
        im.last_graph_was_pingpong = false;
        return true; // zero-copy rollback: state_bank was not flipped on miss
    }
    if (!im.has_snapshot) return false;
    if (im.state_bank == 0) {
        if (im.gdn_state_pool.size() > 0 && im.gdn_state_snap_pool.size() >= im.gdn_state_pool.size()) {
            q.memcpy(im.gdn_state_pool.data(), im.gdn_state_snap_pool.data(), im.gdn_state_pool.size());
        }
        if (im.gdn_hist_pool.size() > 0 && im.gdn_hist_snap_pool.size() >= im.gdn_hist_pool.size()) {
            q.memcpy(im.gdn_hist_pool.data(), im.gdn_hist_snap_pool.data(), im.gdn_hist_pool.size());
        }
        for (std::size_t i = 0; i < im.ple_dev.size() && i < im.ple_hist_snap.size(); ++i) {
            if (!im.ple_dev[i].hist_dev || !im.ple_hist_snap[i] || im.ple_dev[i].hist_cap <= 0) continue;
            q.memcpy(im.ple_dev[i].hist_dev->data(), im.ple_hist_snap[i]->data(),
                     static_cast<std::size_t>(im.ple_dev[i].hist_cap) * sizeof(float));
        }
    } else {
        if (im.gdn_state_pool.size() > 0 && im.gdn_state_snap_pool.size() >= im.gdn_state_pool.size()) {
            q.memcpy(im.gdn_state_snap_pool.data(), im.gdn_state_pool.data(), im.gdn_state_pool.size());
        }
        if (im.gdn_hist_pool.size() > 0 && im.gdn_hist_snap_pool.size() >= im.gdn_hist_pool.size()) {
            q.memcpy(im.gdn_hist_snap_pool.data(), im.gdn_hist_pool.data(), im.gdn_hist_pool.size());
        }
        for (std::size_t i = 0; i < im.ple_dev.size() && i < im.ple_hist_snap.size(); ++i) {
            if (!im.ple_dev[i].hist_dev || !im.ple_hist_snap[i] || im.ple_dev[i].hist_cap <= 0) continue;
            q.memcpy(im.ple_hist_snap[i]->data(), im.ple_dev[i].hist_dev->data(),
                     static_cast<std::size_t>(im.ple_dev[i].hist_cap) * sizeof(float));
        }
    }
    q.wait();
    return true;
}

bool Qwen4GpuBackend::take_and_clear_moe_miss_flag() {
    Impl& im = *impl_;
    im.moe_miss_flag_pinned.ensure(1);
    const bool had = (im.moe_miss_flag_pinned[0] != 0);
    im.moe_miss_flag_pinned[0] = 0;
    return had;
}

void Qwen4GpuBackend::set_force_safe_moe(bool force) {
    impl_->force_safe_moe = force;
}

bool Qwen4GpuBackend::ple_gpu_enabled() const {
    return impl_ && !impl_->dbg_disable_ple_gpu;
}

bool Qwen4GpuBackend::graph_enabled() const {
    return impl_ && impl_->use_command_graph && !impl_->dbg_disable_moe_gpu && !impl_->dbg_disable_qsa_gpu;
}

bool Qwen4GpuBackend::graph_is_recording() const {
    return impl_ && impl_->graph_recording;
}

bool Qwen4GpuBackend::graph_can_capture(std::int64_t pos, int vocab) const {
    const Impl& im = *impl_;
    if (!graph_enabled() || !im.graph_buffers_warmed || (!im.raw_arena && !im.exl3_active) || !im.lm_head_w) return false;
    if (im.lm_out_cap < static_cast<std::size_t>(vocab) || !im.lm_argmax_dev.data()) return false;
    if (im.moe_slot_table_dev.size() < static_cast<std::size_t>(im.n_layers) * static_cast<std::size_t>(im.n_experts) * 4) {
        return false;
    }
    const std::size_t need_tok = static_cast<std::size_t>(pos) + 1;
    for (const auto& qs : im.qsa_full) {
        if (!qs.resolved) continue;
        if (im.qsa_kv_q8) {
            if (!qs.k_code || !qs.v_code || !qs.k_scale || !qs.v_scale ||
                qs.kv_cap_tok < need_tok || qs.mask_cap < need_tok) {
                return false;
            }
        } else if (!qs.k_cache || !qs.v_cache || qs.kv_cap_tok < need_tok || qs.mask_cap < need_tok) {
            return false;
        }
        if (qs.w_idx_k && qs.w_idx_q && (!qs.idx_raw || qs.idx_raw_cap_tok < 1024)) {
            return false;
        }
    }
    for (const auto& pl : im.ple_dev) {
        if (!pl.resolved) continue;
        if (!pl.norm_key_dev || !pl.hist_dev || pl.hist_cap <= 0) return false;
    }
    return true;
}

bool Qwen4GpuBackend::graph_can_replay(bool argmax_mode, std::int64_t pos, float lam, int prot,
                                       int hc, int embd, int hc_lr, int vocab) const {
    const Impl& im = *impl_;
    if (!graph_enabled()) return false;
    const int bank = im.use_pingpong ? im.state_bank : 0;
    const auto& slot = im.graph_slots[argmax_mode ? 1 : 0][bank];
    if (!slot.valid || !slot.exec.has_value()) return false;
    const std::size_t need_tok = static_cast<std::size_t>(pos) + 1;
    return slot.min_qsa_kv_cap >= need_tok &&
           slot.min_qsa_mask_cap >= need_tok &&
           slot.lam == lam &&
           slot.prot == prot &&
           slot.hc == hc &&
           slot.embd == embd &&
           slot.hc_lr == hc_lr &&
           slot.vocab == vocab;
}

bool Qwen4GpuBackend::graph_begin_capture(bool argmax_mode, float lam, int prot, int hc, int embd,
                                          int hc_lr, int vocab, std::int64_t pos) {
    Impl& im = *impl_;
    if (!graph_can_capture(pos, vocab)) return false;
    try {
        im.poll_promotions();
        im.flush_slot_table_if_dirty();
        // Pre-size SYCL scratch buffer so kernels inside the graph never reallocate or wait.
        std::size_t min_kv_cap = SIZE_MAX;
        std::size_t min_mask_cap = SIZE_MAX;
        std::size_t max_qsa_scores = 0;
        const std::size_t n_heads = static_cast<std::size_t>(im.model->qwen4_config().n_heads);
        for (const auto& qs : im.qsa_full) {
            if (!qs.resolved) continue;
            min_kv_cap = std::min(min_kv_cap, qs.kv_cap_tok);
            min_mask_cap = std::min(min_mask_cap, qs.mask_cap);
            max_qsa_scores = std::max(max_qsa_scores, n_heads * qs.kv_cap_tok * sizeof(float));
        }
        if (min_kv_cap == SIZE_MAX) min_kv_cap = 0;
        if (min_mask_cap == SIZE_MAX) min_mask_cap = 0;
        const std::size_t need_scratch = std::max<std::size_t>(
            std::max<std::size_t>(4ull << 20, max_qsa_scores + 65536ull),
            im.exl3_active ? (16ull << 20) : 0ull);
        if (sycl_scratch_capacity() < need_scratch) {
            im.clear_graphs();
            ensure_sycl_scratch_capacity(need_scratch);
        }

        const bool pp = im.use_pingpong;
        const bool need_snap = !pp && !im.all_experts_covered();
        if (pp || need_snap) im.ensure_snapshot_pools();
        // Ensure per-layer pinned host meta/sel/miss buffers exist before recording.
        im.ensure_moe_device_tables();
        for (int il = 0; il < im.n_layers; ++il) {
            im.moe_sel_ids_pinned[static_cast<std::size_t>(il)].ensure(16);
            im.moe_miss_ids_pinned[static_cast<std::size_t>(il)].ensure(16);
            im.moe_miss_w_pinned[static_cast<std::size_t>(il)].ensure(16);
        }
        im.moe_miss_flag_pinned.ensure(1);
        im.pos_pinned.ensure(1);
        im.reset_flag_pinned.ensure(1);
        im.ensure_hc_buffers(hc, embd, hc_lr, static_cast<std::size_t>(hc_lr) + static_cast<std::size_t>(hc));

        auto& q = get_sycl_queue();
        q.wait();
        namespace syclexp = sycl::ext::oneapi::experimental;
        im.active_mod_graph.emplace(
            q.get_context(), q.get_device(),
            sycl::property_list{syclexp::property::graph::assume_buffer_outlives_graph{}});
        im.active_mod_graph->begin_recording(q);
        if (need_snap) {
            im.enqueue_snapshot_recurrent_state_async();
        }
        im.recording_src_bank = pp ? im.state_bank : 0;
        im.pending_graph_slot = argmax_mode ? 1 : 0;
        im.pending_pre_ple_exec.reset();
        im.pending_graph_meta = {};
        im.pending_graph_meta.split_before_layer = -1;
        im.pending_graph_meta.argmax_mode = argmax_mode;
        im.pending_graph_meta.min_qsa_kv_cap = min_kv_cap;
        im.pending_graph_meta.min_qsa_mask_cap = min_mask_cap;
        im.pending_graph_meta.lam = lam;
        im.pending_graph_meta.prot = prot;
        im.pending_graph_meta.hc = hc;
        im.pending_graph_meta.embd = embd;
        im.pending_graph_meta.hc_lr = hc_lr;
        im.pending_graph_meta.vocab = vocab;
        im.pending_graph_meta.has_snap_in_graph = need_snap;
        im.pending_graph_meta.is_pingpong = pp;
        im.graph_recording = true;
        return true;
    } catch (const std::exception& e) {
        im.graph_recording = false;
        im.recording_src_bank = im.state_bank;
        im.active_mod_graph.reset();
        if (!im.graph_warned_disabled) {
            std::cerr << "Qwen4GpuBackend: command_graph capture failed (" << e.what()
                      << "); falling back to eager mode.\n";
            im.graph_warned_disabled = true;
        }
        im.use_command_graph = false;
        return false;
    }
}

bool Qwen4GpuBackend::graph_needs_second_bank_capture(bool argmax_mode) const {
    const Impl& im = *impl_;
    if (!im.use_pingpong || !graph_enabled()) return false;
    const int other_bank = im.state_bank ^ 1;
    return !im.graph_slots[argmax_mode ? 1 : 0][other_bank].valid;
}

bool Qwen4GpuBackend::graph_begin_second_bank_capture(bool argmax_mode, float lam, int prot, int hc,
                                                      int embd, int hc_lr, int vocab,
                                                      std::int64_t pos) {
    Impl& im = *impl_;
    if (!im.use_pingpong || !graph_can_capture(pos, vocab)) return false;
    try {
        std::size_t min_kv_cap = SIZE_MAX;
        std::size_t min_mask_cap = SIZE_MAX;
        for (const auto& qs : im.qsa_full) {
            if (!qs.resolved) continue;
            min_kv_cap = std::min(min_kv_cap, qs.kv_cap_tok);
            min_mask_cap = std::min(min_mask_cap, qs.mask_cap);
        }
        if (min_kv_cap == SIZE_MAX) min_kv_cap = 0;
        if (min_mask_cap == SIZE_MAX) min_mask_cap = 0;
        auto& q = get_sycl_queue();
        namespace syclexp = sycl::ext::oneapi::experimental;
        im.active_mod_graph.emplace(
            q.get_context(), q.get_device(),
            sycl::property_list{syclexp::property::graph::assume_buffer_outlives_graph{}});
        im.active_mod_graph->begin_recording(q);
        im.recording_src_bank = im.state_bank ^ 1;
        im.pending_graph_slot = argmax_mode ? 1 : 0;
        im.pending_pre_ple_exec.reset();
        im.pending_graph_meta = {};
        im.pending_graph_meta.split_before_layer = -1;
        im.pending_graph_meta.argmax_mode = argmax_mode;
        im.pending_graph_meta.min_qsa_kv_cap = min_kv_cap;
        im.pending_graph_meta.min_qsa_mask_cap = min_mask_cap;
        im.pending_graph_meta.lam = lam;
        im.pending_graph_meta.prot = prot;
        im.pending_graph_meta.hc = hc;
        im.pending_graph_meta.embd = embd;
        im.pending_graph_meta.hc_lr = hc_lr;
        im.pending_graph_meta.vocab = vocab;
        im.pending_graph_meta.has_snap_in_graph = false;
        im.pending_graph_meta.is_pingpong = true;
        im.graph_recording = true;
        return true;
    } catch (const std::exception& e) {
        im.graph_recording = false;
        im.recording_src_bank = im.state_bank;
        im.active_mod_graph.reset();
        if (!im.graph_warned_disabled) {
            std::cerr << "Qwen4GpuBackend: second-bank capture failed (" << e.what()
                      << "); falling back to eager mode.\n";
            im.graph_warned_disabled = true;
        }
        im.use_command_graph = false;
        return false;
    }
}

bool Qwen4GpuBackend::graph_end_capture() {
    Impl& im = *impl_;
    if (!im.graph_recording || !im.active_mod_graph.has_value()) return false;
    try {
        im.active_mod_graph->end_recording();
        im.graph_recording = false;
        auto exec = im.active_mod_graph->finalize();
        im.active_mod_graph.reset();
        const int bank = im.pending_graph_meta.is_pingpong ? im.recording_src_bank : 0;
        auto& slot = im.graph_slots[im.pending_graph_slot][bank];
        slot = {};
        slot.valid = true;
        slot.exec.emplace(std::move(exec));
        if (im.pending_pre_ple_exec.has_value()) {
            slot.pre_ple_exec.emplace(std::move(*im.pending_pre_ple_exec));
            im.pending_pre_ple_exec.reset();
        }
        slot.split_before_layer = im.pending_graph_meta.split_before_layer;
        slot.argmax_mode = im.pending_graph_meta.argmax_mode;
        slot.min_qsa_kv_cap = im.pending_graph_meta.min_qsa_kv_cap;
        slot.min_qsa_mask_cap = im.pending_graph_meta.min_qsa_mask_cap;
        slot.lam = im.pending_graph_meta.lam;
        slot.prot = im.pending_graph_meta.prot;
        slot.hc = im.pending_graph_meta.hc;
        slot.embd = im.pending_graph_meta.embd;
        slot.hc_lr = im.pending_graph_meta.hc_lr;
        slot.vocab = im.pending_graph_meta.vocab;
        slot.has_snap_in_graph = im.pending_graph_meta.has_snap_in_graph;
        slot.is_pingpong = im.pending_graph_meta.is_pingpong;
        im.recording_src_bank = im.state_bank;
        return true;
    } catch (const std::exception& e) {
        im.graph_recording = false;
        im.recording_src_bank = im.state_bank;
        im.active_mod_graph.reset();
        if (!im.graph_warned_disabled) {
            std::cerr << "Qwen4GpuBackend: command_graph finalize failed (" << e.what()
                      << "); falling back to eager mode.\n";
            im.graph_warned_disabled = true;
        }
        im.use_command_graph = false;
        return false;
    }
}

void Qwen4GpuBackend::graph_abort_capture() {
    Impl& im = *impl_;
    if (im.active_mod_graph.has_value()) {
        try { im.active_mod_graph->end_recording(); } catch (...) {}
        im.active_mod_graph.reset();
    }
    im.pending_pre_ple_exec.reset();
    im.graph_recording = false;
    im.recording_src_bank = im.state_bank;
}

bool Qwen4GpuBackend::graph_prepare_token(const float* emb, int hc, int embd, std::int64_t pos) {
    Impl& im = *impl_;
    if (!emb || hc <= 0 || embd <= 0) return false;
    im.ensure_hc_buffers(hc, embd, 0, 0);
    std::memcpy(im.emb_host.data(), emb, static_cast<std::size_t>(embd) * sizeof(float));
    im.pos_pinned.ensure(1);
    im.pos_pinned[0] = pos;
    im.reset_flag_pinned.ensure(1);
    im.reset_flag_pinned[0] = (pos == 0) ? 1 : 0;
    im.moe_miss_flag_pinned.ensure(1);
    im.moe_miss_flag_pinned[0] = 0;
    im.last_seen_pos = pos;
    return true;
}

bool Qwen4GpuBackend::graph_set_ple_input(int il, const float* emb, std::size_t n_floats) {
    Impl& im = *impl_;
    if (il < 0 || il >= im.n_layers || !emb || n_floats == 0) return false;
    if (static_cast<int>(im.ple_emb_host_by_layer.size()) < im.n_layers) {
        im.ple_emb_host_by_layer.resize(static_cast<std::size_t>(im.n_layers));
    }
    auto& buf = im.ple_emb_host_by_layer[static_cast<std::size_t>(il)];
    buf.ensure(n_floats);
    std::memcpy(buf.data(), emb, n_floats * sizeof(float));
    return true;
}

bool Qwen4GpuBackend::graph_launch_and_wait(bool argmax_mode, bool& had_miss) {
    Impl& im = *impl_;
    had_miss = false;
    const int bank = im.use_pingpong ? im.state_bank : 0;
    auto& slot = im.graph_slots[argmax_mode ? 1 : 0][bank];
    if (!slot.valid || !slot.exec.has_value()) return false;
    try {
        im.poll_promotions();
        im.flush_slot_table_if_dirty();
        im.moe_miss_flag_pinned[0] = 0;
        auto& q = get_sycl_queue();
        if (slot.pre_ple_exec.has_value()) {
            q.ext_oneapi_graph(*slot.pre_ple_exec);
        }
        q.ext_oneapi_graph(*slot.exec);
        q.wait();
        had_miss = (im.moe_miss_flag_pinned[0] != 0);
        im.last_graph_was_pingpong = slot.is_pingpong;
        if (!had_miss && slot.is_pingpong) im.state_bank ^= 1;
        if (slot.has_snap_in_graph) im.has_snapshot = true;
        return true;
    } catch (const std::exception& e) {
        if (!im.graph_warned_disabled) {
            std::cerr << "Qwen4GpuBackend: command_graph launch failed (" << e.what()
                      << "); falling back to eager mode.\n";
            im.graph_warned_disabled = true;
        }
        im.clear_graphs();
        im.use_command_graph = false;
        return false;
    }
}

bool Qwen4GpuBackend::ple_overlap_enabled() const {
    return impl_ && impl_->use_ple_overlap && impl_->use_command_graph && !impl_->dbg_disable_ple_gpu;
}

bool Qwen4GpuBackend::graph_split_before_ple(int il) {
    Impl& im = *impl_;
    if (!im.graph_recording || !im.active_mod_graph.has_value() || im.pending_pre_ple_exec.has_value() || il <= 0) {
        return false;
    }
    try {
        im.active_mod_graph->end_recording();
        auto pre_exec = im.active_mod_graph->finalize();
        im.active_mod_graph.reset();
        auto& q = get_sycl_queue();
        namespace syclexp = sycl::ext::oneapi::experimental;
        im.active_mod_graph.emplace(
            q.get_context(), q.get_device(),
            sycl::property_list{syclexp::property::graph::assume_buffer_outlives_graph{}});
        im.active_mod_graph->begin_recording(q);
        im.pending_pre_ple_exec.emplace(std::move(pre_exec));
        im.pending_graph_meta.split_before_layer = il;
        return true;
    } catch (const std::exception& e) {
        im.graph_recording = false;
        im.recording_src_bank = im.state_bank;
        im.active_mod_graph.reset();
        im.pending_pre_ple_exec.reset();
        if (!im.graph_warned_disabled) {
            std::cerr << "Qwen4GpuBackend: split-graph capture failed (" << e.what()
                      << "); falling back to unsplit mode.\n";
            im.graph_warned_disabled = true;
        }
        im.use_ple_overlap = false;
        return false;
    }
}

bool Qwen4GpuBackend::graph_has_ple_split(bool argmax_mode) const {
    const Impl& im = *impl_;
    const int bank = im.use_pingpong ? im.state_bank : 0;
    const auto& slot = im.graph_slots[argmax_mode ? 1 : 0][bank];
    return slot.valid && slot.pre_ple_exec.has_value() && slot.exec.has_value() && slot.split_before_layer > 0;
}

bool Qwen4GpuBackend::graph_launch_pre_ple(bool argmax_mode) {
    Impl& im = *impl_;
    const int bank = im.use_pingpong ? im.state_bank : 0;
    auto& slot = im.graph_slots[argmax_mode ? 1 : 0][bank];
    if (!slot.valid || !slot.pre_ple_exec.has_value()) return false;
    try {
        im.poll_promotions();
        im.flush_slot_table_if_dirty();
        im.moe_miss_flag_pinned[0] = 0;
        get_sycl_queue().ext_oneapi_graph(*slot.pre_ple_exec);
        return true;
    } catch (const std::exception& e) {
        if (!im.graph_warned_disabled) {
            std::cerr << "Qwen4GpuBackend: pre-PLE graph launch failed (" << e.what()
                      << "); falling back to eager mode.\n";
            im.graph_warned_disabled = true;
        }
        im.clear_graphs();
        im.use_command_graph = false;
        return false;
    }
}

bool Qwen4GpuBackend::graph_launch_post_ple_and_wait(bool argmax_mode, bool& had_miss) {
    Impl& im = *impl_;
    had_miss = false;
    const int bank = im.use_pingpong ? im.state_bank : 0;
    auto& slot = im.graph_slots[argmax_mode ? 1 : 0][bank];
    if (!slot.valid || !slot.exec.has_value()) return false;
    try {
        auto& q = get_sycl_queue();
        q.ext_oneapi_graph(*slot.exec);
        q.wait();
        had_miss = (im.moe_miss_flag_pinned[0] != 0);
        im.last_graph_was_pingpong = slot.is_pingpong;
        if (!had_miss && slot.is_pingpong) im.state_bank ^= 1;
        if (slot.has_snap_in_graph) im.has_snapshot = true;
        return true;
    } catch (const std::exception& e) {
        if (!im.graph_warned_disabled) {
            std::cerr << "Qwen4GpuBackend: post-PLE graph launch failed (" << e.what()
                      << "); falling back to eager mode.\n";
            im.graph_warned_disabled = true;
        }
        im.clear_graphs();
        im.use_command_graph = false;
        return false;
    }
}

bool Qwen4GpuBackend::ple_gather_emb_to_pinned(int il, const std::int64_t* rows,
                                               int n_heads, int head_dim) {
    Impl& im = *impl_;
    if (il < 0 || il >= im.n_layers || !rows || n_heads <= 0 || head_dim <= 0) return false;
    if (static_cast<int>(im.ple_emb_host_by_layer.size()) < im.n_layers) {
        im.ple_emb_host_by_layer.resize(static_cast<std::size_t>(im.n_layers));
    }
    const std::size_t n_floats = static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(head_dim);
    auto& buf = im.ple_emb_host_by_layer[static_cast<std::size_t>(il)];
    buf.ensure(n_floats);
    return ple_gather_emb(rows, n_heads, head_dim, buf.data());
}

void Qwen4GpuBackend::graph_commit_usage() {
    Impl& im = *impl_;
    if (im.n_layers <= 0 || im.n_experts <= 0) return;
    for (int il = 0; il < im.n_layers; ++il) {
        const std::uint32_t* meta = im.moe_meta_ring.data() + static_cast<std::size_t>(il) * 8;
        const int n_gpu = static_cast<int>(meta[2]);
        const int n_picked = static_cast<int>(meta[3]);
        const std::uint32_t* sel = im.moe_sel_ids_pinned[static_cast<std::size_t>(il)].data();
        const Impl::LayerSlots& L = im.layer_slots[static_cast<std::size_t>(il)];
        float* urow = im.usage.data() + static_cast<std::size_t>(il) * static_cast<std::size_t>(im.n_experts);
        int n_vram = 0;
        int n_spill = 0;
        for (int k = 0; k < n_picked && k < 16; ++k) {
            const int ex = static_cast<int>(sel[k]);
            if (ex >= 0 && ex < im.n_experts) {
                urow[ex] += 1.0f;
                if (L.expert_slot[static_cast<std::size_t>(ex)] >= 0 ||
                    (static_cast<std::size_t>(ex) < L.expert_q3_slot.size() &&
                     L.expert_q3_slot[static_cast<std::size_t>(ex)] >= 0) ||
                    (static_cast<std::size_t>(ex) < L.expert_q2_slot.size() &&
                     L.expert_q2_slot[static_cast<std::size_t>(ex)] >= 0)) ++n_vram;
                else if (im.spill_map.find(Impl::spill_key(il, ex)) != im.spill_map.end()) ++n_spill;
            }
        }
        im.vram_ex_hits += static_cast<std::size_t>(n_vram);
        im.spill_ex_hits += static_cast<std::size_t>(n_spill);
        im.hits += static_cast<std::size_t>(n_gpu) * 3;
    }
}

void Qwen4GpuBackend::graph_invalidate() {
    impl_->clear_graphs();
}

void Qwen4GpuBackend::mark_graph_buffers_warmed() {
    impl_->graph_buffers_warmed = true;
}

const float* Qwen4GpuBackend::graph_last_logits(std::size_t* n) const {
    Impl& im = *impl_;
    if (n) *n = im.lm_out_cap;
    if (im.zero_d2h && im.lm_out_host.data() && im.lm_out_host.capacity() >= im.lm_out_cap) {
        std::fill_n(im.lm_out_host.data(), im.lm_out_cap,
                    -std::numeric_limits<float>::infinity());
        for (int k = 0; k < 64; ++k) {
            const std::int32_t id = im.lm_top64_idx_host[static_cast<std::size_t>(k)];
            if (id >= 0 && static_cast<std::size_t>(id) < im.lm_out_cap) {
                im.lm_out_host[static_cast<std::size_t>(id)] = im.lm_top64_val_host[static_cast<std::size_t>(k)];
            }
        }
    }
    return im.lm_out_host.data();
}

std::int32_t Qwen4GpuBackend::graph_last_argmax() const {
    const Impl& im = *impl_;
    return im.lm_argmax_host.capacity() > 0 ? im.lm_argmax_host[0] : -1;
}

bool Qwen4GpuBackend::ple_gather_emb(const std::int64_t* rows, int n_heads, int head_dim,
                                     float* emb_out) {
    Impl& im = *impl_;
    if (!im.model || !rows || !emb_out || n_heads <= 0 || head_dim <= 0) return false;

    // Fast path: cached base pointer + OS PrefetchVirtualMemory + single-thread inline gather.
    // Avoids ExpertPool condvar wakeup (~0.55-0.60 ms) for ~1.1 KB of cached embedding rows.
    if (im.ple_table_base && im.ple_table_cols == static_cast<std::size_t>(head_dim) &&
        (im.ple_table_type == GGMLType::IQ4_NL || im.ple_table_type == GGMLType::F32)) {
        const std::uint8_t* base = im.ple_table_base;
        const std::size_t cols = im.ple_table_cols;
        const std::size_t row_bytes = im.ple_table_row_bytes;
        const std::size_t max_rows = im.ple_table_rows;
        const bool is_iq4 = (im.ple_table_type == GGMLType::IQ4_NL);
        const std::size_t n_blocks = cols / 32;
        const bool do_prof = im.prof_active();
        const double t_pf0 = do_prof ? subprof_now_ms() : 0.0;
#ifdef _WIN32
        struct BmMemRange {
            void* VirtualAddress;
            std::size_t NumberOfBytes;
        };
        using PrefetchFn = BOOL (WINAPI*)(HANDLE, ULONG_PTR, BmMemRange*, ULONG);
        static const PrefetchFn prefetch_vm = []() -> PrefetchFn {
            HMODULE k32 = GetModuleHandleA("kernel32.dll");
            if (!k32) return nullptr;
            return reinterpret_cast<PrefetchFn>(
                reinterpret_cast<void*>(GetProcAddress(k32, "PrefetchVirtualMemory")));
        }();
        if (prefetch_vm) {
            BmMemRange ranges[64];
            ULONG_PTR n_ranges = 0;
            for (int h = 0; h < n_heads; ++h) {
                const std::int64_t r = rows[h];
                if (r >= 0 && static_cast<std::size_t>(r) < max_rows) {
                    ranges[n_ranges++] = BmMemRange{
                        const_cast<std::uint8_t*>(base + static_cast<std::size_t>(r) * row_bytes),
                        row_bytes
                    };
                    if (n_ranges == 64) {
                        prefetch_vm(GetCurrentProcess(), n_ranges, ranges, 0);
                        n_ranges = 0;
                    }
                }
            }
            if (n_ranges > 0) {
                prefetch_vm(GetCurrentProcess(), n_ranges, ranges, 0);
            }
        }
#endif
        const double t_dq0 = do_prof ? subprof_now_ms() : 0.0;
        if (do_prof) im.subprof.ple_prefetch_ms += t_dq0 - t_pf0;
        for (int h = 0; h < n_heads; ++h) {
            float* dst = emb_out + static_cast<std::size_t>(h) * cols;
            const std::int64_t r = rows[h];
            if (r < 0) {
                std::memset(dst, 0, cols * sizeof(float));
                continue;
            }
            if (static_cast<std::size_t>(r) >= max_rows) {
                return false;
            }
            const std::uint8_t* p = base + static_cast<std::size_t>(r) * row_bytes;
            if (is_iq4) {
                for (std::size_t b = 0; b < n_blocks; ++b) {
                    dequantize_gguf_iq4_nl(p + b * 18, dst + b * 32);
                }
            } else {
                std::memcpy(dst, p, cols * sizeof(float));
            }
        }
        if (do_prof) im.subprof.ple_dequant_ms += subprof_now_ms() - t_dq0;
        return true;
    }

    if (!im.pool) im.pool = std::make_unique<ExpertPool>(std::max(1u, std::thread::hardware_concurrency()));

    const std::string tname = "per_layer_token_embd.weight";
    const TensorInfo* ti = im.model->get_tensor_info(tname);
    if (!ti || ti->dims.size() < 2) return false;
    const std::size_t cols = static_cast<std::size_t>(head_dim);
    if (cols != static_cast<std::size_t>(ti->dims[ti->dims.size() - 1])) return false;
    const std::size_t bs = GGUFReader::ggml_type_block_size(ti->type);
    const std::size_t bb = GGUFReader::ggml_type_block_bytes(ti->type);
    if (bs == 0 || (cols % bs) != 0) return false;
    const std::size_t row_bytes = (cols / bs) * bb;

    // Generic fallback for other quant types.
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(n_heads) * row_bytes);
    std::atomic<int> failed{0};
    im.pool->parallel_for(static_cast<std::size_t>(n_heads), [&](std::size_t h) {
        const std::int64_t r = rows[h];
        if (r < 0) { std::memset(raw.data() + h * row_bytes, 0, row_bytes); return; }
        const std::uint8_t* p = im.model->tensor_raw_ptr(
            tname, static_cast<std::uint64_t>(r) * row_bytes, row_bytes);
        if (p) std::memcpy(raw.data() + h * row_bytes, p, row_bytes);
        else failed.store(1, std::memory_order_relaxed);
    });
    if (failed.load(std::memory_order_relaxed) != 0) return false;
    TensorInfo one = *ti;
    one.dims = {1, static_cast<std::int64_t>(cols)};
    for (int h = 0; h < n_heads; ++h) {
        Tensor dt;
        if (!dequantize_tensor(one, raw.data() + static_cast<std::size_t>(h) * row_bytes, dt)) return false;
        std::memcpy(emb_out + static_cast<std::size_t>(h) * cols, dt.data(), cols * sizeof(float));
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

    // Pack per-layer constant GDN weights once into a persistent device buffer.
    const std::size_t n_convw = static_cast<std::size_t>(conv_channels) * static_cast<std::size_t>(d_conv);
    const std::size_t n_dt = static_cast<std::size_t>(n_v);
    const std::size_t n_norm = static_cast<std::size_t>(S);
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

    im.ensure_gdn_pools(n_v, S, conv_channels, hist_rows);
    const int src_b = (im.graph_recording && im.use_pingpong) ? im.recording_src_bank : im.state_bank;
    void* state_ptr = im.gdn_state_ptr_bank(il, src_b);
    float* hist_ptr = im.gdn_hist_ptr_bank(il, src_b);
    if (!state_ptr || !hist_ptr) return false;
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
        conv_w_d, hist_ptr,
        dt_d, a_d,
        static_cast<float*>(im.gdn_qn_dev.data()),
        static_cast<float*>(im.gdn_kn_dev.data()),
        static_cast<float*>(im.gdn_vc_dev.data()),
        static_cast<float*>(im.gdn_beta_dev.data()),
        static_cast<float*>(im.gdn_gate_dev.data()),
        qkv_dim, z_dim, conv_channels, n_k, n_v, S, d_conv, eps, pos == 0);
    // 3. State update (resets at pos==0).
    if (im.gdn_fp16_state) {
        kernel_gdn_state_update_f16_state(
            static_cast<std::uint16_t*>(state_ptr),
            static_cast<const float*>(im.gdn_qn_dev.data()),
            static_cast<const float*>(im.gdn_kn_dev.data()),
            static_cast<const float*>(im.gdn_vc_dev.data()),
            static_cast<const float*>(im.gdn_gate_dev.data()),
            static_cast<const float*>(im.gdn_beta_dev.data()),
            static_cast<float*>(im.gdn_out_dev.data()),
            static_cast<std::size_t>(n_v), static_cast<std::size_t>(n_k),
            static_cast<std::size_t>(S), pos == 0);
    } else {
        kernel_gdn_state_update_f32(
            static_cast<float*>(state_ptr),
            static_cast<const float*>(im.gdn_qn_dev.data()),
            static_cast<const float*>(im.gdn_kn_dev.data()),
            static_cast<const float*>(im.gdn_vc_dev.data()),
            static_cast<const float*>(im.gdn_gate_dev.data()),
            static_cast<const float*>(im.gdn_beta_dev.data()),
            static_cast<float*>(im.gdn_out_dev.data()),
            static_cast<std::size_t>(n_v), static_cast<std::size_t>(n_k),
            static_cast<std::size_t>(S), pos == 0);
    }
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
    im.ensure_qsa_kv(L, static_cast<std::size_t>(pos), total_tok, kv_dim, n_kv, hd);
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
    if (im.qsa_kv_q8 && L.k_code && L.v_code && L.k_scale && L.v_scale) {
        kernel_qsa_attention_step_q8(
            static_cast<std::int8_t*>(L.k_code->data()),
            static_cast<std::int8_t*>(L.v_code->data()),
            static_cast<std::uint16_t*>(L.k_scale->data()),
            static_cast<std::uint16_t*>(L.v_scale->data()),
            L.cap_tok,
            in + off_q, in + off_k, in + off_v, in + off_gate, mask_dev, out_dev,
            static_cast<std::size_t>(pos), static_cast<std::size_t>(n_heads),
            static_cast<std::size_t>(n_kv), static_cast<std::size_t>(hd), nullptr, nullptr);
    } else {
        kernel_qsa_attention_step_f32(
            static_cast<float*>(L.k->data()), static_cast<float*>(L.v->data()), L.cap_tok,
            in + off_q, in + off_k, in + off_v, in + off_gate, mask_dev, out_dev,
            static_cast<std::size_t>(pos), static_cast<std::size_t>(n_heads),
            static_cast<std::size_t>(n_kv), static_cast<std::size_t>(hd));
    }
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

    struct GpuExp { int ex; float w; std::uint64_t gp, gs, up, us, dp, ds; std::uint32_t fmt; };
    std::vector<GpuExp> gpu_list;
    std::vector<int> cpu_idx;
    std::vector<float> cpu_w;

    const bool trace = (bm_getenv_cstr("BATTLEMAGE_QWEN4_TIMING") &&
                        bm_getenv_cstr("BATTLEMAGE_QWEN4_TIMING")[0] == '1');

    const bool gpu_kernel_compatible = ((L.n_slots > 0 || L.n_q3_slots > 0 || L.n_q2_slots > 0) && im.raw_arena != nullptr);

    std::uint8_t* arena = im.raw_arena ? static_cast<std::uint8_t*>(im.raw_arena->data()) : nullptr;
    // Promote any background-transcoded experts that finished since the last layer.
    im.poll_promotions();

    for (std::size_t i = 0; i < n; ++i) {
        const int ex = experts[i];
        const float w = weights[i];
        const int slot = L.expert_slot[static_cast<std::size_t>(ex)];
        const int q3_slot = (static_cast<std::size_t>(ex) < L.expert_q3_slot.size())
            ? L.expert_q3_slot[static_cast<std::size_t>(ex)] : -1;
        const int q2_slot = (static_cast<std::size_t>(ex) < L.expert_q2_slot.size())
            ? L.expert_q2_slot[static_cast<std::size_t>(ex)] : -1;
        if (slot < 0 && q3_slot < 0 && q2_slot < 0 && gpu_kernel_compatible && im.raw_arena) {
            // Queue background transcode once seen twice (or if usage is already high).
            const float c = urow[ex];
            if (c >= 2.0f) {
                im.enqueue_promotion(il, ex, c);
            }
        }
        auto push_q4 = [&](std::uint64_t sbase, std::uint32_t fmt) {
            GpuExp ge;
            ge.ex = ex; ge.w = w;
            const bool q3 = (fmt == 1u), q2 = (fmt == 2u);
            ge.gp = sbase + (q3 ? L.q3_g_off : q2 ? L.q2_g_off : L.g_off);
            ge.gs = ge.gp + (q3 ? L.q3_g_packed_bytes : q2 ? L.q2_g_packed_bytes : L.g_packed_bytes);
            ge.up = sbase + (q3 ? L.q3_u_off : q2 ? L.q2_u_off : L.u_off);
            ge.us = ge.up + (q3 ? L.q3_u_packed_bytes : q2 ? L.q2_u_packed_bytes : L.u_packed_bytes);
            ge.dp = sbase + (q3 ? L.q3_d_off : q2 ? L.q2_d_off : L.d_off);
            ge.ds = ge.dp + (q3 ? L.q3_d_packed_bytes : q2 ? L.q2_d_packed_bytes : L.d_packed_bytes);
            ge.fmt = fmt;
            gpu_list.push_back(ge);
            im.hits += 3;
        };
        if (slot >= 0 && gpu_kernel_compatible && arena) {
            push_q4(L.base_off + static_cast<std::uint64_t>(slot) * L.slot_size, 0u);
        } else if (q3_slot >= 0 && gpu_kernel_compatible && arena) {
            push_q4(L.q3_base_off + static_cast<std::uint64_t>(q3_slot) * L.q3_slot_size, 1u);
        } else if (q2_slot >= 0 && gpu_kernel_compatible && arena) {
            push_q4(L.q2_base_off + static_cast<std::uint64_t>(q2_slot) * L.q2_slot_size, 2u);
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
            desc_vec[i * 16 + 14] = ge.fmt;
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
            const bool in_q4 = Lr.expert_slot[static_cast<std::size_t>(e)] >= 0;
            const bool in_q3 = static_cast<std::size_t>(e) < Lr.expert_q3_slot.size() &&
                               Lr.expert_q3_slot[static_cast<std::size_t>(e)] >= 0;
            const bool in_q2 = static_cast<std::size_t>(e) < Lr.expert_q2_slot.size() &&
                               Lr.expert_q2_slot[static_cast<std::size_t>(e)] >= 0;
            im.route_res[static_cast<std::size_t>(e)] = (in_q4 || in_q3 || in_q2) ? 1 : 0;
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
    const bool arena_ok = ((L.n_slots > 0 || L.n_q3_slots > 0 || L.n_q2_slots > 0) && im.raw_arena != nullptr);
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
        const bool in_q4 = arena_ok && L.expert_slot[static_cast<std::size_t>(e)] >= 0;
        const bool in_q3 = arena_ok && static_cast<std::size_t>(e) < L.expert_q3_slot.size() &&
                           L.expert_q3_slot[static_cast<std::size_t>(e)] >= 0;
        const bool in_q2 = arena_ok && static_cast<std::size_t>(e) < L.expert_q2_slot.size() &&
                           L.expert_q2_slot[static_cast<std::size_t>(e)] >= 0;
        if (!in_q4 && !in_q3 && !in_q2) all_resident = false;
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
        std::uint32_t fmt = 0u;
        int q3_slot = -1, q2_slot = -1;
        if (slot < 0) {
            q3_slot = (static_cast<std::size_t>(e) < L.expert_q3_slot.size())
                ? L.expert_q3_slot[static_cast<std::size_t>(e)] : -1;
            if (q3_slot >= 0) fmt = 1u;
            else { q2_slot = L.expert_q2_slot[static_cast<std::size_t>(e)]; fmt = 2u; }
        }
        const std::uint64_t sbase = fmt == 1u
            ? (L.q3_base_off + static_cast<std::uint64_t>(q3_slot) * L.q3_slot_size)
            : fmt == 2u
                ? (L.q2_base_off + static_cast<std::uint64_t>(q2_slot) * L.q2_slot_size)
                : (L.base_off + static_cast<std::uint64_t>(slot) * L.slot_size);
        const std::uint64_t gp = sbase + (fmt == 1u ? L.q3_g_off : fmt == 2u ? L.q2_g_off : L.g_off);
        const std::uint64_t gs = gp + (fmt == 1u ? L.q3_g_packed_bytes : fmt == 2u ? L.q2_g_packed_bytes : L.g_packed_bytes);
        const std::uint64_t up = sbase + (fmt == 1u ? L.q3_u_off : fmt == 2u ? L.q2_u_off : L.u_off);
        const std::uint64_t us = up + (fmt == 1u ? L.q3_u_packed_bytes : fmt == 2u ? L.q2_u_packed_bytes : L.u_packed_bytes);
        const std::uint64_t dp = sbase + (fmt == 1u ? L.q3_d_off : fmt == 2u ? L.q2_d_off : L.d_off);
        const std::uint64_t ds = dp + (fmt == 1u ? L.q3_d_packed_bytes : fmt == 2u ? L.q2_d_packed_bytes : L.d_packed_bytes);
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
        desc_slot[static_cast<std::size_t>(i) * 16 + 14] = fmt;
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

void Qwen4GpuBackend::get_stats(Qwen4BackendStats& out) const {
    const Impl& im = *impl_;
    out.vram_hits = im.vram_ex_hits;
    out.spill_hits = im.spill_ex_hits;
    out.disk_hits = im.disk_ex_hits;
    out.cpu_misses = im.cpu_ex_misses;
    out.promotes = im.promotes;
    out.swaps = im.swaps;
    out.unique_non_vram_experts = im.pre_prof_unique_nonvram;
    out.total_non_vram_loads = im.pre_prof_total_nonvram;
    out.disk_writeback_ms = im.pre_prof_disk_wb_ms;
    out.disk_writeback_count = im.pre_prof_disk_wb_n;
    out.prefill_tokens = im.pre_prof_tokens;
    out.prefill_wall_ms = im.pre_prof_wall_ms;
    out.prefill_emb_ms = im.pre_prof_emb_ms;
    out.prefill_ple_ms = im.pre_prof_ple_ms;
    out.prefill_ple_rows_ms = im.pre_prof_ple_rows_ms;
    out.prefill_ple_gather_ms = im.pre_prof_ple_gather_ms;
    out.prefill_ple_lin_ms = im.pre_prof_ple_lin_ms;
    out.prefill_ple_post_ms = im.pre_prof_ple_post_ms;
    out.prefill_gdn_ms = im.pre_prof_gdn_ms;
    out.prefill_gdn_hc_ms = im.pre_prof_gdn_hc_ms;
    out.prefill_gdn_proj_ms = im.pre_prof_gdn_proj_ms;
    out.prefill_gdn_prep_ms = im.pre_prof_gdn_prep_ms;
    out.prefill_gdn_wy_ms = im.pre_prof_gdn_wy_ms;
    out.prefill_gdn_state_ms = 0.0;
    out.prefill_gdn_out_ms = im.pre_prof_gdn_out_ms;
    out.prefill_qsa_ms = im.pre_prof_qsa_ms;
    out.prefill_qsa_hc_ms = im.pre_prof_qsa_hc_ms;
    out.prefill_qsa_proj_idx_ms = im.pre_prof_qsa_proj_idx_ms;
    out.prefill_qsa_proj_qkv_ms = im.pre_prof_qsa_proj_qkv_ms;
    out.prefill_qsa_norm_rope_ms = im.pre_prof_qsa_norm_rope_ms;
    out.prefill_qsa_topk_ms = im.pre_prof_qsa_topk_ms;
    out.prefill_qsa_attn_ms = im.pre_prof_qsa_attn_ms;
    out.prefill_qsa_wo_ms = im.pre_prof_qsa_wo_ms;
    out.prefill_moe_ms = im.pre_prof_moe_ms;
    out.prefill_moe_hc_ms = im.pre_prof_moe_hc_ms;
    out.prefill_moe_router_ms = im.pre_prof_moe_router_ms;
    out.prefill_moe_bucket_ms = im.pre_prof_moe_bucket_ms;
    out.prefill_moe_vram_ms = im.pre_prof_moe_vram_ms;
    out.prefill_moe_nonvram_ms = im.pre_prof_moe_nonvram_ms;
    out.prefill_moe_epilogue_ms = im.pre_prof_moe_epilogue_ms;
    out.prefill_moe_h2d_wait_ms = im.pre_prof_moe_h2d_wait_ms;
    out.prefill_nv_t2_ms = im.pre_prof_nv_t2_ms;
    out.prefill_nv_t3_ms = im.pre_prof_nv_t3_ms;
    out.prefill_nv_t4_ms = im.pre_prof_nv_t4_ms;
    out.prefill_nv_spill_ms = im.pre_prof_nv_spill_ms;
    out.prefill_nv_wait_ms = im.pre_prof_nv_wait_ms;
    out.prefill_nv_disp_ms = im.pre_prof_nv_disp_ms;
    out.prefill_nv_t2_n = im.pre_prof_nv_t2_n;
    out.prefill_nv_t3_n = im.pre_prof_nv_t3_n;
    out.prefill_nv_t4_n = im.pre_prof_nv_t4_n;
    out.prefill_nv_waves = im.pre_prof_nv_waves;
    out.prefill_end_ms = im.pre_prof_end_ms;
    out.prefill_lm_ms = im.pre_prof_lm_ms;
    query_dxgi_vram_mb(out.free_vram_mb, out.vram_usage_mb, out.vram_budget_mb);
}

bool Qwen4GpuBackend::subprofile_enabled() const {
    return impl_ && impl_->subprofile;
}

void Qwen4GpuBackend::get_subprofile(Qwen4Subprofile& out) const {
    out = impl_ ? impl_->subprof : Qwen4Subprofile{};
}

void Qwen4GpuBackend::reset_subprofile() {
    if (impl_) {
        impl_->subprof = Qwen4Subprofile{};
        impl_->pre_prof_wall_ms = 0.0;
        impl_->pre_prof_emb_ms = 0.0;
    impl_->pre_prof_emb_alloc_ms = 0.0;
    impl_->pre_prof_emb_gather_ms = 0.0;
    impl_->pre_prof_emb_bcast_ms = 0.0;
    impl_->pre_prof_emb_h2d_ms = 0.0;
    impl_->pre_prof_emb_kern_ms = 0.0;
        impl_->pre_prof_ple_ms = 0.0;
        impl_->pre_prof_ple_rows_ms = 0.0;
        impl_->pre_prof_ple_gather_ms = 0.0;
        impl_->pre_prof_ple_lin_ms = 0.0;
        impl_->pre_prof_ple_post_ms = 0.0;
        impl_->pre_prof_gdn_ms = 0.0;
        impl_->pre_prof_gdn_hc_ms = 0.0;
        impl_->pre_prof_gdn_proj_ms = 0.0;
        impl_->pre_prof_gdn_prep_ms = 0.0;
        impl_->pre_prof_gdn_wy_ms = 0.0;
        impl_->pre_prof_gdn_out_ms = 0.0;
        impl_->pre_prof_qsa_ms = 0.0;
        impl_->pre_prof_qsa_hc_ms = 0.0;
        impl_->pre_prof_qsa_proj_idx_ms = 0.0;
        impl_->pre_prof_qsa_proj_qkv_ms = 0.0;
        impl_->pre_prof_qsa_norm_rope_ms = 0.0;
        impl_->pre_prof_qsa_topk_ms = 0.0;
        impl_->pre_prof_qsa_attn_ms = 0.0;
        impl_->pre_prof_qsa_wo_ms = 0.0;
        impl_->pre_prof_moe_ms = 0.0;
        impl_->pre_prof_moe_hc_ms = 0.0;
        impl_->pre_prof_moe_router_ms = 0.0;
        impl_->pre_prof_moe_bucket_ms = 0.0;
        impl_->pre_prof_moe_vram_ms = 0.0;
        impl_->pre_prof_moe_nonvram_ms = 0.0;
        impl_->pre_prof_moe_epilogue_ms = 0.0;
        impl_->pre_prof_moe_h2d_wait_ms = 0.0;
        impl_->pre_prof_nv_t2_ms = 0.0;
        impl_->pre_prof_nv_t3_ms = 0.0;
        impl_->pre_prof_nv_t4_ms = 0.0;
        impl_->pre_prof_nv_spill_ms = 0.0;
        impl_->pre_prof_nv_wait_ms = 0.0;
        impl_->pre_prof_nv_disp_ms = 0.0;
        impl_->pre_prof_disk_wb_ms = 0.0;
        impl_->pre_prof_end_ms = 0.0;
        impl_->pre_prof_lm_ms = 0.0;
        impl_->pre_prof_nv_t2_n = 0;
        impl_->pre_prof_nv_t3_n = 0;
        impl_->pre_prof_nv_t4_n = 0;
        impl_->pre_prof_nv_waves = 0;
        impl_->pre_prof_unique_nonvram = 0;
        impl_->pre_prof_total_nonvram = 0;
        impl_->pre_prof_disk_wb_n = 0;
        impl_->pre_prof_tokens = 0;
        impl_->pre_prof_chunks = 0;
        impl_->pre_prof_w0_gather_ms = 0.0;
        impl_->pre_prof_w0_qx_ms = 0.0;
        impl_->pre_prof_w0_gateup_ms = 0.0;
        impl_->pre_prof_w0_qa_ms = 0.0;
        impl_->pre_prof_w0_down_ms = 0.0;
        impl_->pre_prof_w0_accum_ms = 0.0;
        impl_->pre_prof_w0_tail_ms = 0.0;
        impl_->pre_seen_nonvram.assign(
            static_cast<std::size_t>(std::max(0, impl_->n_layers)) *
            static_cast<std::size_t>(std::max(0, impl_->n_experts)), 0);
    }
}

void Qwen4GpuBackend::add_ple_rows_ms(double ms) {
    if (impl_ && impl_->prof_active()) impl_->subprof.ple_rows_ms += ms;
}

void Qwen4GpuBackend::add_prefill_lm_ms(double ms) {
    if (impl_ && impl_->pre_prof) impl_->pre_prof_lm_ms += ms;
}

void Qwen4GpuBackend::add_prefill_ple_rows_ms(double ms) {
    if (impl_ && impl_->pre_prof) impl_->pre_prof_ple_rows_ms += ms;
}

void Qwen4GpuBackend::add_prefill_wall_ms(double ms) {
    if (impl_ && impl_->pre_prof) impl_->pre_prof_wall_ms += ms;
}

void Qwen4GpuBackend::drain_promotions() {
    Impl& im = *impl_;
    for (;;) {
        bool busy = false;
        {
            std::lock_guard<std::mutex> lk(im.promo_mu);
            busy = !im.promo_queue.empty() || im.promo_pending.load() > 0;
        }
        if (!busy) break;
        std::this_thread::yield();
    }
    im.poll_promotions();
    im.flush_slot_table_if_dirty();
    ++im.spill_seq_counter;
}

// =========================================================================
// v0.9.7 Stage 2: Chunked W4A8 XMX Prefill Pipeline (M tokens simultaneously)
// =========================================================================

bool Qwen4GpuBackend::prefill_chunk_begin(const std::vector<std::int32_t>& tokens, std::int64_t pos0,
                                          int M, int hc, int embd) {
    Impl& im = *impl_;
    if (!im.prefill_enabled || M <= 0 || tokens.size() != static_cast<std::size_t>(M) ||
        hc <= 0 || embd <= 0) return false;
    const double t_prof0 = im.pre_prof ? subprof_now_ms() : 0.0;
    im.pre_M = M;
    im.pre_pos0 = pos0;
    im.pre_res_slice_base = nullptr;
    im.spill_layer_major = false;
    im.pre_tokens_host = tokens;
    im.ensure_hc_buffers(hc, embd, 0, 0);
    const std::size_t mc = static_cast<std::size_t>(M);
    const std::size_t ec = static_cast<std::size_t>(embd);
    const std::size_t hcc = static_cast<std::size_t>(hc);
    im.pre_emb_host.ensure(mc * ec);
    if (im.pre_emb_f32.size() < mc * ec * sizeof(float)) {
        im.clear_graphs();
        im.pre_emb_f32 = Buffer(mc * ec * sizeof(float));
    }
    if (im.pre_hc_res_dev.size() < mc * hcc * ec * sizeof(float)) {
        im.clear_graphs();
        im.pre_hc_res_dev = Buffer(mc * hcc * ec * sizeof(float));
    }

    std::atomic<int> failed{0};
    auto gather_one = [&](std::size_t t) {
        std::vector<float> row_f;
        if (!im.model->load_tensor_f32_rows("token_embd.weight", static_cast<std::uint64_t>(tokens[t]), 1, row_f) ||
            row_f.size() < ec) {
            failed.store(1);
            return;
        }
        std::memcpy(im.pre_emb_host.data() + t * ec, row_f.data(), ec * sizeof(float));
    };
    if (mc >= 32) {
        if (!im.pool) im.pool = std::make_unique<ExpertPool>(std::max(1u, std::thread::hardware_concurrency()));
        im.pool->parallel_for(mc, gather_one);
    } else {
        for (std::size_t t = 0; t < mc; ++t) gather_one(t);
    }
    if (failed.load() != 0) return false;

    auto& q = get_sycl_queue();
    q.memcpy(im.pre_emb_f32.data(), im.pre_emb_host.data(), mc * ec * sizeof(float)).wait();
    kernel_hc_broadcast_batch_f32(static_cast<const float*>(im.pre_emb_f32.data()),
                                  static_cast<float*>(im.pre_hc_res_dev.data()),
                                  M, hc, embd);
    if (im.pre_prof) {
        q.wait();
        im.pre_prof_emb_ms += subprof_now_ms() - t_prof0;
        im.pre_prof_tokens += mc;
        ++im.pre_prof_chunks;
    }
    if (im.df_gpu.ready) {
        if (im.df_gpu.df_fc_acc_dev.size() < mc * static_cast<std::size_t>(im.df_gpu.hidden) * sizeof(float)) {
            q.wait();
            im.df_gpu.df_fc_acc_dev = Buffer(mc * static_cast<std::size_t>(im.df_gpu.hidden) * sizeof(float));
        }
        kernel_zero_f32(static_cast<float*>(im.df_gpu.df_fc_acc_dev.data()),
                        mc * static_cast<std::size_t>(im.df_gpu.hidden));
    }
    return true;
}

bool Qwen4GpuBackend::prefill_chunk_ple(int il, int M,
                                        const std::int64_t* ple_rows_all,
                                        int n_heads, int head_dim,
                                        const float* norm_k, const float* norm_q,
                                        const float* norm_c, const float* conv_w,
                                        int hc, int embd, int ngram, int kern,
                                        float eps, bool first_token) {
    Impl& im = *impl_;
    const Impl::PleLayerDev* p = im.resolve_ple_dev(il);
    if (!p || !ple_rows_all || M != im.pre_M) return false;
    const double t_prof0 = im.pre_prof ? subprof_now_ms() : 0.0;
    Impl::PleLayerDev& mut = im.ple_dev[static_cast<std::size_t>(il)];
    const std::size_t mc = static_cast<std::size_t>(M);
    const std::size_t hc_dim = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
    const std::size_t ple_in = static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(head_dim);
    if (!mut.norm_key_dev) {
        mut.norm_key_dev = std::make_unique<Buffer>(hc_dim * sizeof(float));
        mut.norm_key_dev->host_to_device(norm_k, hc_dim * sizeof(float));
        mut.norm_query_dev = std::make_unique<Buffer>(hc_dim * sizeof(float));
        mut.norm_query_dev->host_to_device(norm_q, hc_dim * sizeof(float));
        mut.norm_conv_dev = std::make_unique<Buffer>(hc_dim * sizeof(float));
        mut.norm_conv_dev->host_to_device(norm_c, hc_dim * sizeof(float));
        mut.conv_w_dev = std::make_unique<Buffer>(hc_dim * static_cast<std::size_t>(std::max(kern, 1)) * sizeof(float));
        mut.conv_w_dev->host_to_device(conv_w, hc_dim * static_cast<std::size_t>(std::max(kern, 1)) * sizeof(float));
    }
    const int hist_rows = std::max(0, kern - 1) * ngram;
    const std::size_t hist_floats = static_cast<std::size_t>(std::max(hist_rows, 1)) * hc_dim;
    if (!mut.hist_dev || static_cast<std::size_t>(mut.hist_cap) < hist_floats) {
        mut.hist_dev = std::make_unique<Buffer>(hist_floats * sizeof(float));
        mut.hist_cap = static_cast<int>(hist_floats);
        get_sycl_queue().memset(mut.hist_dev->data(), 0, hist_floats * sizeof(float));
    }
    if (im.state_bank == 1) im.ensure_snapshot_pools();
    float* hist_ptr = im.ple_hist_ptr_bank(il, im.state_bank);
    if (!hist_ptr) return false;

    im.pre_ple_emb_host.ensure(mc * ple_in);
    if (im.ple_table_base && im.ple_table_cols == static_cast<std::size_t>(head_dim) &&
        (im.ple_table_type == GGMLType::IQ4_NL || im.ple_table_type == GGMLType::F32)) {
        const bool is_iq4 = (im.ple_table_type == GGMLType::IQ4_NL);
        const std::size_t nb = static_cast<std::size_t>(head_dim) / 32;
        const std::size_t rb = im.ple_table_row_bytes;
        const std::size_t mr = im.ple_table_rows;
        const std::uint8_t* base = im.ple_table_base;
        if (!im.pool) im.pool = std::make_unique<ExpertPool>(std::max(1u, std::thread::hardware_concurrency()));
        // Deduplicate unique (row_index) lookups across the chunk: repeated n-grams
        // (common words/bigrams in 4K prompts) are dequantized only once.
        const std::size_t total_head_slots = mc * static_cast<std::size_t>(n_heads);
        std::unordered_map<std::int64_t, int> row_uid;
        row_uid.reserve(std::min<std::size_t>(total_head_slots, std::size_t(4096)));
        std::vector<std::int64_t> uniq_rows;
        uniq_rows.reserve(std::min<std::size_t>(total_head_slots, std::size_t(4096)));
        std::vector<std::int32_t> slot_uid(total_head_slots, -1);
        for (std::size_t i = 0; i < total_head_slots; ++i) {
            const std::int64_t r = ple_rows_all[i];
            if (r < 0 || static_cast<std::size_t>(r) >= mr) continue;
            auto it = row_uid.find(r);
            if (it == row_uid.end()) {
                const int u = static_cast<int>(uniq_rows.size());
                uniq_rows.push_back(r);
                row_uid.emplace(r, u);
                slot_uid[i] = u;
            } else {
                slot_uid[i] = it->second;
            }
        }
        const std::size_t nu = uniq_rows.size();
        // Dequantize each unique PLE table row once into FP16 scratch (head_dim elements).
        // Use a small scratch inside pre_ple_emb_host? No — scratch separate vector.
        // For small unique counts this is tiny (few KB); for large unique counts, same
        // total work as before.
        std::vector<std::uint16_t> uniq_f16(nu * static_cast<std::size_t>(head_dim), 0);
        if (nu > 0) {
#ifdef _WIN32
            struct BmMemRange {
                void* VirtualAddress;
                std::size_t NumberOfBytes;
            };
            using PrefetchFn = BOOL (WINAPI*)(HANDLE, ULONG_PTR, BmMemRange*, ULONG);
            static const PrefetchFn prefetch_vm = []() -> PrefetchFn {
                HMODULE k32 = GetModuleHandleA("kernel32.dll");
                if (!k32) return nullptr;
                return reinterpret_cast<PrefetchFn>(
                    reinterpret_cast<void*>(GetProcAddress(k32, "PrefetchVirtualMemory")));
            }();
            if (prefetch_vm) {
                BmMemRange ranges[256];
                ULONG_PTR nr = 0;
                for (std::size_t u = 0; u < nu; ++u) {
                    ranges[nr++] = BmMemRange{
                        const_cast<std::uint8_t*>(base + static_cast<std::size_t>(uniq_rows[u]) * rb), rb};
                    if (nr == 256) {
                        prefetch_vm(GetCurrentProcess(), nr, ranges, 0);
                        nr = 0;
                    }
                }
                if (nr > 0) prefetch_vm(GetCurrentProcess(), nr, ranges, 0);
            }
#endif
            auto deq_uid = [&](std::size_t u) {
                std::vector<float> tmp_f(static_cast<std::size_t>(head_dim));
                const std::uint8_t* ptr = base + static_cast<std::size_t>(uniq_rows[u]) * rb;
                if (is_iq4) {
                    for (std::size_t b = 0; b < nb; ++b) dequantize_gguf_iq4_nl(ptr + b * 18, tmp_f.data() + b * 32);
                } else {
                    std::memcpy(tmp_f.data(), ptr, static_cast<std::size_t>(head_dim) * sizeof(float));
                }
                std::uint16_t* dst_u = uniq_f16.data() + u * static_cast<std::size_t>(head_dim);
                for (int d = 0; d < head_dim; ++d) dst_u[d] = f32_to_fp16_bits(tmp_f[static_cast<std::size_t>(d)]);
            };
            if (nu >= 16) im.pool->parallel_for(nu, deq_uid);
            else for (std::size_t u = 0; u < nu; ++u) deq_uid(u);
        }
        // Scatter unique FP16 rows into pre_ple_emb_host per token (fast host copy).
        std::uint16_t* dst_all = im.pre_ple_emb_host.data();
        const std::size_t hd16 = static_cast<std::size_t>(head_dim) * sizeof(std::uint16_t);
        for (std::size_t i = 0; i < total_head_slots; ++i) {
            const std::int32_t u = slot_uid[i];
            std::uint16_t* dst = dst_all + i * static_cast<std::size_t>(head_dim);
            if (u < 0) {
                std::memset(dst, 0, hd16);
            } else {
                std::memcpy(dst, uniq_f16.data() + static_cast<std::size_t>(u) * static_cast<std::size_t>(head_dim), hd16);
            }
        }
    } else {
        std::vector<float> emb_f(ple_in, 0.0f);
        for (int t = 0; t < M; ++t) {
            const std::int64_t* rows = ple_rows_all + static_cast<std::size_t>(t) * static_cast<std::size_t>(n_heads);
            if (!ple_gather_emb(rows, n_heads, head_dim, emb_f.data())) return false;
            std::uint16_t* dst_t = im.pre_ple_emb_host.data() + static_cast<std::size_t>(t) * ple_in;
            for (std::size_t i = 0; i < ple_in; ++i) dst_t[i] = f32_to_fp16_bits(emb_f[i]);
        }
    }

    auto& q = get_sycl_queue();
    double tp_lin0 = 0.0;
    if (im.pre_prof) { q.wait(); tp_lin0 = subprof_now_ms(); im.pre_prof_ple_gather_ms += tp_lin0 - t_prof0; }
    if (im.pre_ple_emb_f32.size() < mc * ple_in * sizeof(std::uint16_t)) im.pre_ple_emb_f32 = Buffer(mc * ple_in * sizeof(std::uint16_t));
    // Wait for H2D of pre_ple_emb_host before reusing pinned host buffer on next slice.
    q.memcpy(im.pre_ple_emb_f32.data(), im.pre_ple_emb_host.data(), mc * ple_in * sizeof(std::uint16_t)).wait();
    if (im.pre_ple_key.size() < mc * hc_dim * sizeof(float)) im.pre_ple_key = Buffer(mc * hc_dim * sizeof(float));
    if (im.pre_ple_val.size() < mc * static_cast<std::size_t>(embd) * sizeof(float)) im.pre_ple_val = Buffer(mc * static_cast<std::size_t>(embd) * sizeof(float));
    if (im.pre_ple_gated.size() < mc * hc_dim * sizeof(float)) im.pre_ple_gated = Buffer(mc * hc_dim * sizeof(float));
    if (im.pre_ple_normed.size() < mc * hc_dim * sizeof(float)) im.pre_ple_normed = Buffer(mc * hc_dim * sizeof(float));
    if (im.pre_hist_tmp.size() < hist_floats * sizeof(float)) im.pre_hist_tmp = Buffer(hist_floats * sizeof(float));
    kernel_linear_q4_w4a8_f16_f32(static_cast<const std::uint16_t*>(im.pre_ple_emb_f32.data()),
                                  static_cast<const std::uint32_t*>(p->w_key->packed.data()),
                                  static_cast<const std::uint16_t*>(p->w_key->scales.data()),
                                  static_cast<float*>(im.pre_ple_key.data()),
                                  mc, p->w_key->cols, p->w_key->rows);
    kernel_linear_q4_w4a8_f16_f32(static_cast<const std::uint16_t*>(im.pre_ple_emb_f32.data()),
                                  static_cast<const std::uint32_t*>(p->w_value->packed.data()),
                                  static_cast<const std::uint16_t*>(p->w_value->scales.data()),
                                  static_cast<float*>(im.pre_ple_val.data()),
                                  mc, p->w_value->cols, p->w_value->rows);
    double tp_post0 = 0.0;
    if (im.pre_prof) { q.wait(); tp_post0 = subprof_now_ms(); im.pre_prof_ple_lin_ms += tp_post0 - tp_lin0; }
    kernel_ple_post_batch_f32(static_cast<const float*>(im.pre_ple_key.data()),
                              static_cast<const float*>(im.pre_ple_val.data()),
                              hist_ptr,
                              static_cast<float*>(im.pre_hist_tmp.data()),
                              static_cast<const float*>(mut.norm_key_dev->data()),
                              static_cast<const float*>(mut.norm_query_dev->data()),
                              static_cast<const float*>(mut.norm_conv_dev->data()),
                              static_cast<const float*>(mut.conv_w_dev->data()),
                              im.pre_res_slice_base ? im.pre_res_slice_base
                                                    : static_cast<float*>(im.pre_hc_res_dev.data()),
                              static_cast<float*>(im.pre_ple_gated.data()),
                              static_cast<float*>(im.pre_ple_normed.data()),
                              M, hc, embd, eps, ngram, kern, first_token);
    if (hist_floats > 0) {
        q.memcpy(hist_ptr, im.pre_hist_tmp.data(), hist_floats * sizeof(float));
    }
    if (im.pre_prof) {
        q.wait();
        const double tp_end = subprof_now_ms();
        im.pre_prof_ple_post_ms += tp_end - tp_post0;
        im.pre_prof_ple_ms += tp_end - t_prof0;
    }
    return true;
}

bool Qwen4GpuBackend::prefill_chunk_gdn(int il, std::int64_t pos0, int M,
                                        const float* hc_norm, const float* conv_w,
                                        const float* dt, const float* a,
                                        const float* ssm_norm, int hc, int embd,
                                        int hc_lr, int n_k, int n_v, int S,
                                        int d_conv, float eps) {
    Impl& im = *impl_;
    const double t_prof0 = im.pre_prof ? subprof_now_ms() : 0.0;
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
    im.prefill_hc_mix_chunk("blk." + std::to_string(il) + ".hc_attn_", hc_norm,
                            M, hc, embd, hc_lr, true, eps,
                            im.pre_prof ? &im.pre_prof_gdn_hc_ms : nullptr);
    if (im.df_gpu.ready) {
        const int toff = im.pre_res_slice_base ? static_cast<int>(im.pre_pos0 - im.pre_full_pos0) : 0;
        const float* res_src = im.pre_res_slice_base ? im.pre_res_slice_base
                                                     : static_cast<const float*>(im.pre_hc_res_dev.data());
        im.df_capture_tap_auto(il, static_cast<float*>(im.df_gpu.df_fc_acc_dev.data()),
                               res_src, static_cast<const float*>(im.pre_hc_mixed_f32.data()),
                               M, toff, hc, embd);
    }
    const double t_after_hc = im.pre_prof ? subprof_now_ms() : 0.0;
    im.ensure_gdn_pools(n_v, S, conv_channels, hist_rows);
    if (im.state_bank == 1) im.ensure_snapshot_pools();

    const std::size_t mc = static_cast<std::size_t>(M);
    const std::size_t st_elems = static_cast<std::size_t>(n_v) * static_cast<std::size_t>(S) * static_cast<std::size_t>(S);
    if (im.pre_gdn_state_f32.size() < st_elems * sizeof(float)) {
        im.pre_gdn_state_f32 = Buffer(st_elems * sizeof(float));
    }
    auto& q = get_sycl_queue();
    const bool do_rst = (pos0 == 0);
    if (!do_rst) {
        if (im.gdn_fp16_state) {
            void* sp = im.gdn_state_ptr(il);
            if (!sp) return false;
            kernel_cast_f16_to_f32(static_cast<const std::uint16_t*>(sp),
                                   static_cast<float*>(im.pre_gdn_state_f32.data()), st_elems);
        } else {
            float* sp = static_cast<float*>(im.gdn_state_ptr(il));
            if (!sp) return false;
            q.memcpy(im.pre_gdn_state_f32.data(), sp, st_elems * sizeof(float));
        }
    }

    if (im.pre_qkvz.size() < mc * static_cast<std::size_t>(qkvz_rows) * sizeof(float)) {
        im.pre_qkvz = Buffer(mc * static_cast<std::size_t>(qkvz_rows) * sizeof(float));
    }
    if (im.pre_ba.size() < mc * static_cast<std::size_t>(2 * n_v) * sizeof(float)) {
        im.pre_ba = Buffer(mc * static_cast<std::size_t>(2 * n_v) * sizeof(float));
    }
    kernel_linear_q4_w4a8_f16_f32(static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                                  static_cast<const std::uint32_t*>(gs->wqkv->packed.data()),
                                  static_cast<const std::uint16_t*>(gs->wqkv->scales.data()),
                                  static_cast<float*>(im.pre_qkvz.data()),
                                  mc, gs->wqkv->cols, gs->wqkv->rows);
    kernel_linear_q4_w4a8_f16_f32(static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                                  static_cast<const std::uint32_t*>(gs->wba->packed.data()),
                                  static_cast<const std::uint16_t*>(gs->wba->scales.data()),
                                  static_cast<float*>(im.pre_ba.data()),
                                  mc, gs->wba->cols, gs->wba->rows);
    double tp_g = 0.0;
    if (im.pre_prof) { q.wait(); tp_g = subprof_now_ms(); im.pre_prof_gdn_proj_ms += tp_g - t_after_hc; }
    const float* wptr = static_cast<const float*>(gs->buf->data());
    const std::size_t n_convw = static_cast<std::size_t>(conv_channels) * static_cast<std::size_t>(d_conv);
    const std::size_t n_dt = static_cast<std::size_t>(n_v);
    const float* conv_w_d = wptr;
    const float* dt_d = wptr + n_convw;
    const float* a_d = wptr + n_convw + n_dt;
    const float* norm_d = wptr + n_convw + 2 * n_dt;

    const std::size_t key_f = mc * static_cast<std::size_t>(key_dim);
    const std::size_t val_f = mc * static_cast<std::size_t>(val_dim);
    if (im.pre_qn.size() < key_f * sizeof(float)) { im.pre_qn = Buffer(key_f * sizeof(float)); im.pre_kn = Buffer(key_f * sizeof(float)); }
    if (im.pre_vconv.size() < val_f * sizeof(float)) im.pre_vconv = Buffer(val_f * sizeof(float));
    if (im.pre_beta.size() < mc * static_cast<std::size_t>(n_v) * sizeof(float)) {
        im.pre_beta = Buffer(mc * static_cast<std::size_t>(n_v) * sizeof(float));
        im.pre_gate = Buffer(mc * static_cast<std::size_t>(n_v) * sizeof(float));
    }
    if (im.pre_gdn_out.size() < val_f * sizeof(float)) im.pre_gdn_out = Buffer(val_f * sizeof(float));
    if (im.pre_gdn_norm_f16.size() < val_f * sizeof(std::uint16_t)) im.pre_gdn_norm_f16 = Buffer(val_f * sizeof(std::uint16_t));
    if (im.pre_block_out.size() < mc * static_cast<std::size_t>(embd) * sizeof(float)) im.pre_block_out = Buffer(mc * static_cast<std::size_t>(embd) * sizeof(float));
    if (im.pre_hist_tmp.size() < static_cast<std::size_t>(std::max(hist_rows, 1)) * static_cast<std::size_t>(conv_channels) * sizeof(float)) {
        im.pre_hist_tmp = Buffer(static_cast<std::size_t>(std::max(hist_rows, 1)) * static_cast<std::size_t>(conv_channels) * sizeof(float));
    }
    float* hist_ptr = im.gdn_hist_ptr(il);
    if (!hist_ptr) return false;

    kernel_gdn_prep_batch_f32(static_cast<const float*>(im.pre_qkvz.data()),
                              static_cast<const float*>(im.pre_ba.data()),
                              conv_w_d,
                              hist_ptr,
                              static_cast<float*>(im.pre_hist_tmp.data()),
                              dt_d, a_d,
                              static_cast<float*>(im.pre_qn.data()),
                              static_cast<float*>(im.pre_kn.data()),
                              static_cast<float*>(im.pre_vconv.data()),
                              static_cast<float*>(im.pre_beta.data()),
                              static_cast<float*>(im.pre_gate.data()),
                              M, qkvz_rows, qkv_dim, z_dim, conv_channels,
                              n_k, n_v, S, d_conv, eps, do_rst);
    const std::size_t hist_bytes = static_cast<std::size_t>(hist_rows) * static_cast<std::size_t>(conv_channels) * sizeof(float);
    if (hist_bytes > 0) {
        q.memcpy(hist_ptr, im.pre_hist_tmp.data(), hist_bytes);
    }
    if (im.pre_prof) { q.wait(); const double tn = subprof_now_ms(); im.pre_prof_gdn_prep_ms += tn - tp_g; tp_g = tn; }
    kernel_gdn_wy_state_update_f32(static_cast<float*>(im.pre_gdn_state_f32.data()),
                                   static_cast<const float*>(im.pre_qn.data()),
                                   static_cast<const float*>(im.pre_kn.data()),
                                   static_cast<const float*>(im.pre_vconv.data()),
                                   static_cast<const float*>(im.pre_gate.data()),
                                   static_cast<const float*>(im.pre_beta.data()),
                                   static_cast<float*>(im.pre_gdn_out.data()),
                                   M, n_v, n_k, S, do_rst);
    if (im.pre_prof) { q.wait(); const double tn = subprof_now_ms(); im.pre_prof_gdn_wy_ms += tn - tp_g; tp_g = tn; }
    if (im.gdn_fp16_state) {
        void* sp = im.gdn_state_ptr(il);
        if (!sp) return false;
        auto& buf = im.pre_gdn_state_cast16;
        if (buf.size() < st_elems * sizeof(std::uint16_t)) buf = Buffer(st_elems * sizeof(std::uint16_t));
        kernel_cast_f32_to_f16(static_cast<const float*>(im.pre_gdn_state_f32.data()),
                               static_cast<std::uint16_t*>(buf.data()), st_elems);
        q.memcpy(sp, buf.data(), st_elems * sizeof(std::uint16_t));
    } else {
        float* sp = static_cast<float*>(im.gdn_state_ptr(il));
        if (!sp) return false;
        q.memcpy(sp, im.pre_gdn_state_f32.data(), st_elems * sizeof(float));
    }
    const float* z_base = static_cast<const float*>(im.pre_qkvz.data()) + qkv_dim;
    kernel_gdn_norm_gate_batch_f16(static_cast<const float*>(im.pre_gdn_out.data()),
                                   z_base, qkvz_rows,
                                   norm_d,
                                   static_cast<std::uint16_t*>(im.pre_gdn_norm_f16.data()),
                                   M, n_v, S, eps);
    kernel_linear_q4_w4a8_f16_f32(static_cast<const std::uint16_t*>(im.pre_gdn_norm_f16.data()),
                                  static_cast<const std::uint32_t*>(gs->wout->packed.data()),
                                  static_cast<const std::uint16_t*>(gs->wout->scales.data()),
                                  static_cast<float*>(im.pre_block_out.data()),
                                  mc, gs->wout->cols, gs->wout->rows);
    kernel_hc_combine_batch_f32(im.pre_res_slice_base ? im.pre_res_slice_base
                                                      : static_cast<float*>(im.pre_hc_res_dev.data()),
                                static_cast<const float*>(im.pre_block_out.data()),
                                static_cast<const float*>(im.pre_inject.data()),
                                M, hc, embd);
    if (im.pre_prof) {
        q.wait();
        const double t_end_g = subprof_now_ms();
        im.pre_prof_gdn_out_ms += t_end_g - tp_g;
        im.pre_prof_gdn_ms += t_end_g - t_prof0;
    }
    return true;
}

bool Qwen4GpuBackend::prefill_chunk_qsa(int il, std::int64_t pos0, int M,
                                        const float* hc_norm, const float* idx_k_norm,
                                        const float* idx_q_norm, const float* attn_q_norm,
                                        const float* attn_k_norm, int hc, int embd,
                                        int hc_lr, int n_heads, int n_kv, int hd,
                                        int idx_h, int idx_dim, int kpool, int top_k,
                                        int rope_dim, float rope_theta, float eps) {
    Impl& im = *impl_;
    const Impl::QsaFullState* qs = im.resolve_qsa_full(il);
    if (!qs) return false;
    Impl::QsaFullState& mut_qs = im.qsa_full[static_cast<std::size_t>(il)];
    const std::size_t mc = static_cast<std::size_t>(M);
    const std::size_t kv_dim = static_cast<std::size_t>(n_kv) * static_cast<std::size_t>(hd);
    const std::size_t hd_f = static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(hd);
    const bool do_idx = (idx_h > 0 && idx_dim > 0 && qs->w_idx_k && qs->w_idx_q);
    im.prefill_hc_mix_chunk("blk." + std::to_string(il) + ".hc_attn_", hc_norm,
                            M, hc, embd, hc_lr, true, eps,
                            im.pre_prof ? &im.pre_prof_qsa_hc_ms : nullptr);
    if (im.df_gpu.ready) {
        const int toff = im.pre_res_slice_base ? static_cast<int>(im.pre_pos0 - im.pre_full_pos0) : 0;
        const float* res_src = im.pre_res_slice_base ? im.pre_res_slice_base
                                                     : static_cast<const float*>(im.pre_hc_res_dev.data());
        im.df_capture_tap_auto(il, static_cast<float*>(im.df_gpu.df_fc_acc_dev.data()),
                               res_src, static_cast<const float*>(im.pre_hc_mixed_f32.data()),
                               M, toff, hc, embd);
    }
    const double t_after_hc = im.pre_prof ? subprof_now_ms() : 0.0;

    const std::size_t total_tok = static_cast<std::size_t>(pos0) + mc;
    const std::size_t kp_sz = static_cast<std::size_t>(std::max(kpool, 1));
    auto& q = get_sycl_queue();
    if (mut_qs.kv_cap_tok < total_tok) {
        std::size_t cap = std::max<std::size_t>(512, mut_qs.kv_cap_tok);
        if (mut_qs.kv_cap_tok == 0 && im.target_ctx_hint >= 16384u &&
            im.target_ctx_hint >= total_tok && im.target_ctx_hint <= 131072u) {
            cap = im.target_ctx_hint;
        }
        while (cap < total_tok) {
            const std::size_t growth = (cap >= 32768u)
                ? std::max<std::size_t>(4096u, cap / 4u)
                : std::max<std::size_t>(512u, cap / 2u);
            cap += growth;
        }
        cap = (cap + 511u) & ~std::size_t(511u);
        const std::size_t need_blk = (cap / kp_sz) + 32;
        const std::size_t ring_tok = ((std::max<std::size_t>(1024u, 512u + kp_sz) + kp_sz - 1u) / kp_sz) * kp_sz;
        if (!mut_qs.idx_raw || mut_qs.idx_raw_cap_tok < ring_tok) {
            mut_qs.idx_raw = std::make_unique<Buffer>(ring_tok * static_cast<std::size_t>(std::max(idx_dim, 1)) * sizeof(float));
            mut_qs.idx_raw_cap_tok = ring_tok;
        }
        const std::size_t ip_eb = im.qsa_idx_fp16 ? sizeof(std::uint16_t) : sizeof(float);
        auto new_pool = std::make_unique<Buffer>(need_blk * static_cast<std::size_t>(std::max(idx_dim, 1)) * ip_eb);
        const std::size_t ng = (static_cast<std::size_t>(hd) + 63u) / 64u;
        const std::size_t scale_per_tok = static_cast<std::size_t>(std::max(n_kv, 1)) * std::max<std::size_t>(ng, 1);
        std::unique_ptr<Buffer> new_k, new_v, new_kc, new_vc, new_ks, new_vs;
        if (mut_qs.idx_pool && mut_qs.idx_pool_cap_blk > 0 && pos0 > 0) {
            const std::size_t cp_blk = std::min<std::size_t>(static_cast<std::size_t>(pos0) / kp_sz, mut_qs.idx_pool_cap_blk);
            if (cp_blk > 0) q.memcpy(new_pool->data(), mut_qs.idx_pool->data(), cp_blk * static_cast<std::size_t>(idx_dim) * ip_eb);
        }
        if (im.qsa_kv_q8) {
            new_kc = std::make_unique<Buffer>(cap * kv_dim * sizeof(std::int8_t));
            new_vc = std::make_unique<Buffer>(cap * kv_dim * sizeof(std::int8_t));
            new_ks = std::make_unique<Buffer>(cap * scale_per_tok * sizeof(std::uint16_t));
            new_vs = std::make_unique<Buffer>(cap * scale_per_tok * sizeof(std::uint16_t));
            if (mut_qs.k_code && mut_qs.v_code && mut_qs.kv_cap_tok > 0 && pos0 > 0) {
                const std::size_t copy_tok = std::min<std::size_t>(static_cast<std::size_t>(pos0), mut_qs.kv_cap_tok);
                q.memcpy(new_kc->data(), mut_qs.k_code->data(), copy_tok * kv_dim * sizeof(std::int8_t));
                q.memcpy(new_vc->data(), mut_qs.v_code->data(), copy_tok * kv_dim * sizeof(std::int8_t));
                if (mut_qs.k_scale && mut_qs.v_scale) {
                    q.memcpy(new_ks->data(), mut_qs.k_scale->data(), copy_tok * scale_per_tok * sizeof(std::uint16_t));
                    q.memcpy(new_vs->data(), mut_qs.v_scale->data(), copy_tok * scale_per_tok * sizeof(std::uint16_t));
                }
            }
        } else {
            new_k = std::make_unique<Buffer>(cap * kv_dim * sizeof(float));
            new_v = std::make_unique<Buffer>(cap * kv_dim * sizeof(float));
            if (mut_qs.k_cache && mut_qs.v_cache && mut_qs.kv_cap_tok > 0 && pos0 > 0) {
                const std::size_t cp = std::min<std::size_t>(static_cast<std::size_t>(pos0), mut_qs.kv_cap_tok) * kv_dim * sizeof(float);
                q.memcpy(new_k->data(), mut_qs.k_cache->data(), cp);
                q.memcpy(new_v->data(), mut_qs.v_cache->data(), cp);
            }
        }
        q.wait();
        mut_qs.idx_pool = std::move(new_pool);
        mut_qs.idx_pool_cap_blk = need_blk;
        mut_qs.k_cache = std::move(new_k);
        mut_qs.v_cache = std::move(new_v);
        mut_qs.k_code = std::move(new_kc);
        mut_qs.v_code = std::move(new_vc);
        mut_qs.k_scale = std::move(new_ks);
        mut_qs.v_scale = std::move(new_vs);
        mut_qs.kv_cap_tok = cap;
        mut_qs.keep_mask_dev = Buffer(cap);
        mut_qs.mask_cap = cap;
        if (do_idx && (!mut_qs.idx_scores || mut_qs.idx_scores_cap < need_blk)) {
            mut_qs.idx_scores = std::make_unique<Buffer>(need_blk * sizeof(float));
            mut_qs.idx_scores_cap = need_blk;
        }
        im.clear_graphs();
    }
    if (do_idx) {
        if (!mut_qs.idx_k_norm_dev) {
            mut_qs.idx_k_norm_dev = std::make_unique<Buffer>(static_cast<std::size_t>(idx_dim) * sizeof(float));
            mut_qs.idx_k_norm_dev->host_to_device(idx_k_norm, static_cast<std::size_t>(idx_dim) * sizeof(float));
        }
        if (!mut_qs.idx_q_norm_dev_w) {
            mut_qs.idx_q_norm_dev_w = std::make_unique<Buffer>(static_cast<std::size_t>(idx_dim) * sizeof(float));
            mut_qs.idx_q_norm_dev_w->host_to_device(idx_q_norm, static_cast<std::size_t>(idx_dim) * sizeof(float));
        }
    }
    if (!mut_qs.attn_q_norm_dev) {
        mut_qs.attn_q_norm_dev = std::make_unique<Buffer>(static_cast<std::size_t>(hd) * sizeof(float));
        mut_qs.attn_q_norm_dev->host_to_device(attn_q_norm, static_cast<std::size_t>(hd) * sizeof(float));
    }
    if (!mut_qs.attn_k_norm_dev) {
        mut_qs.attn_k_norm_dev = std::make_unique<Buffer>(static_cast<std::size_t>(hd) * sizeof(float));
        mut_qs.attn_k_norm_dev->host_to_device(attn_k_norm, static_cast<std::size_t>(hd) * sizeof(float));
    }
    auto launch_gemm = [&](const ResidentW* w, Buffer& dst) {
        if (dst.size() < mc * w->rows * sizeof(float)) dst = Buffer(mc * w->rows * sizeof(float));
        kernel_linear_q4_w4a8_f16_f32(static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                                      static_cast<const std::uint32_t*>(w->packed.data()),
                                      static_cast<const std::uint16_t*>(w->scales.data()),
                                      static_cast<float*>(dst.data()), mc, w->cols, w->rows);
    };
    if (do_idx) {
        double tq0 = 0.0;
        if (im.pre_prof) { q.wait(); tq0 = subprof_now_ms(); }
        launch_gemm(qs->w_idx_k, im.pre_qsa_idx_raw);
        launch_gemm(qs->w_idx_q, im.pre_qsa_idx_q_norm);
        kernel_qsa_copy_idx_raw(static_cast<const float*>(im.pre_qsa_idx_raw.data()),
                                static_cast<float*>(mut_qs.idx_raw->data()),
                                M, static_cast<std::size_t>(pos0), idx_dim,
                                mut_qs.idx_raw_cap_tok);
        if (im.qsa_idx_fp16) {
            kernel_qsa_pool_batch_pool_f16(static_cast<const float*>(mut_qs.idx_raw->data()),
                                           static_cast<std::uint16_t*>(mut_qs.idx_pool->data()),
                                           static_cast<const float*>(mut_qs.idx_k_norm_dev->data()),
                                           static_cast<std::size_t>(pos0), M, idx_dim, kpool,
                                           rope_dim, rope_theta, eps,
                                           mut_qs.idx_raw_cap_tok);
        } else {
            kernel_qsa_pool_batch_f32(static_cast<const float*>(mut_qs.idx_raw->data()),
                                      static_cast<float*>(mut_qs.idx_pool->data()),
                                      static_cast<const float*>(mut_qs.idx_k_norm_dev->data()),
                                      static_cast<std::size_t>(pos0), M, idx_dim, kpool,
                                      rope_dim, rope_theta, eps,
                                      mut_qs.idx_raw_cap_tok);
        }
        if (im.pre_prof) { q.wait(); const double tn = subprof_now_ms(); im.pre_prof_qsa_proj_idx_ms += tn - tq0; tq0 = tn; }
    }
    {
        double tq0 = 0.0;
        if (im.pre_prof) { q.wait(); tq0 = subprof_now_ms(); }
        launch_gemm(qs->wq, im.pre_qsa_qgate);
        launch_gemm(qs->wk, im.pre_qsa_kcur);
        launch_gemm(qs->wv, im.pre_qsa_vcur);
        if (im.pre_prof) { q.wait(); im.pre_prof_qsa_proj_qkv_ms += subprof_now_ms() - tq0; }
    }
    if (im.pre_qsa_qnorm.size() < mc * hd_f * sizeof(float)) im.pre_qsa_qnorm = Buffer(mc * hd_f * sizeof(float));
    if (im.pre_qsa_gate_q.size() < mc * hd_f * sizeof(float)) im.pre_qsa_gate_q = Buffer(mc * hd_f * sizeof(float));
    if (im.pre_qsa_knorm.size() < mc * kv_dim * sizeof(float)) im.pre_qsa_knorm = Buffer(mc * kv_dim * sizeof(float));
    if (im.pre_qsa_gated_f16.size() < mc * hd_f * sizeof(std::uint16_t)) im.pre_qsa_gated_f16 = Buffer(mc * hd_f * sizeof(std::uint16_t));
    if (im.pre_block_out.size() < mc * static_cast<std::size_t>(embd) * sizeof(float)) im.pre_block_out = Buffer(mc * static_cast<std::size_t>(embd) * sizeof(float));
    double tq0 = 0.0;
    if (im.pre_prof) { q.wait(); tq0 = subprof_now_ms(); }
    kernel_qsa_norm_rope_batch_f32(
        do_idx ? static_cast<const float*>(im.pre_qsa_idx_q_norm.data()) : nullptr,
        static_cast<float*>(im.pre_qsa_idx_q_norm.data()),
        static_cast<const float*>(im.pre_qsa_qgate.data()),
        static_cast<float*>(im.pre_qsa_qnorm.data()),
        static_cast<float*>(im.pre_qsa_gate_q.data()),
        static_cast<const float*>(im.pre_qsa_kcur.data()),
        static_cast<float*>(im.pre_qsa_knorm.data()),
        do_idx ? static_cast<const float*>(mut_qs.idx_q_norm_dev_w->data()) : nullptr,
        static_cast<const float*>(mut_qs.attn_q_norm_dev->data()),
        static_cast<const float*>(mut_qs.attn_k_norm_dev->data()),
        M, static_cast<std::size_t>(pos0), n_heads, n_kv, hd,
        do_idx ? idx_h : 0, idx_dim, rope_dim, rope_theta, eps);
    if (im.pre_prof) { q.wait(); tq0 = subprof_now_ms() - tq0; im.pre_prof_qsa_norm_rope_ms += tq0; tq0 = subprof_now_ms(); }

    const bool need_topk = do_idx && (static_cast<int>(total_tok) > top_k);
    static const bool qsa_sparse_prefill = []() {
        const char* e = bm_getenv_cstr("BATTLEMAGE_QSA_SPARSE_PREFILL");
        return !(e && e[0] == '0');
    }();
    static const std::size_t qsa_sparse_min_ctx = []() -> std::size_t {
        const char* e = bm_getenv_cstr("BATTLEMAGE_QSA_SPARSE_MIN_CTX");
        if (e && *e) {
            const long v = std::strtol(e, nullptr, 10);
            if (v >= 0) return static_cast<std::size_t>(v);
        }
        return 8192u;
    }();
    const bool sparse_list_capable = qsa_sparse_prefill && need_topk &&
                                     im.qsa_kv_q8 && mut_qs.k_code && mut_qs.v_code &&
                                     mut_qs.k_scale && mut_qs.v_scale &&
                                     hd <= 256 && (n_heads / n_kv) <= 8;
    const int n_top_cap = std::max(1, top_k / std::max(kpool, 1));
    // Sub-tile topk + attention for >16K ctx so scratch stays <= 25 MiB at 96K.
    const int attn_sub = (total_tok > 16384u && M > 128) ? 128 : M;
    const std::size_t idx_q_stride = static_cast<std::size_t>(idx_h) * static_cast<std::size_t>(idx_dim);
    for (int s0 = 0; s0 < M; s0 += attn_sub) {
        const int sm = std::min(attn_sub, M - s0);
        const std::size_t smc = static_cast<std::size_t>(sm);
        const std::size_t spos = static_cast<std::size_t>(pos0) + static_cast<std::size_t>(s0);
        const bool use_sparse_list = sparse_list_capable && ((spos + smc) > qsa_sparse_min_ctx);
        if (use_sparse_list) {
            const std::size_t max_pool = mut_qs.idx_pool_cap_blk;
            if (im.pre_qsa_scores.size() < smc * (max_pool + 64) * sizeof(float)) {
                im.pre_qsa_scores = Buffer(smc * (max_pool + 64) * sizeof(float));
            }
            if (im.pre_qsa_sel_groups.size() < smc * static_cast<std::size_t>(n_top_cap) * sizeof(std::int32_t)) {
                im.pre_qsa_sel_groups = Buffer(smc * static_cast<std::size_t>(n_top_cap) * sizeof(std::int32_t));
            }
            kernel_qsa_index_topk_list_ex(
                static_cast<const float*>(im.pre_qsa_idx_q_norm.data()) + static_cast<std::size_t>(s0) * idx_q_stride,
                mut_qs.idx_pool->data(), im.qsa_idx_fp16,
                static_cast<std::int32_t*>(im.pre_qsa_sel_groups.data()),
                static_cast<float*>(im.pre_qsa_scores.data()),
                sm, spos, max_pool, idx_h, idx_dim, kpool, top_k, n_top_cap, nullptr);
            if (im.pre_prof) { q.wait(); const double tn = subprof_now_ms(); im.pre_prof_qsa_topk_ms += tn - tq0; tq0 = tn; }
            if (im.qsa_tile8_union && max_pool <= 32768u && kpool <= 8) {
                kernel_qsa_attention_sparse_list_tile8_q8(
                    static_cast<std::int8_t*>(mut_qs.k_code->data()),
                    static_cast<std::int8_t*>(mut_qs.v_code->data()),
                    static_cast<std::uint16_t*>(mut_qs.k_scale->data()),
                    static_cast<std::uint16_t*>(mut_qs.v_scale->data()),
                    mut_qs.kv_cap_tok,
                    static_cast<const float*>(im.pre_qsa_qnorm.data()) + static_cast<std::size_t>(s0) * hd_f,
                    static_cast<const float*>(im.pre_qsa_knorm.data()) + static_cast<std::size_t>(s0) * kv_dim,
                    static_cast<const float*>(im.pre_qsa_vcur.data()) + static_cast<std::size_t>(s0) * kv_dim,
                    static_cast<const float*>(im.pre_qsa_gate_q.data()) + static_cast<std::size_t>(s0) * hd_f,
                    static_cast<const std::int32_t*>(im.pre_qsa_sel_groups.data()),
                    static_cast<std::uint16_t*>(im.pre_qsa_gated_f16.data()) + static_cast<std::size_t>(s0) * hd_f,
                    sm, spos, n_heads, n_kv, hd, kpool, n_top_cap, max_pool);
            } else {
                kernel_qsa_attention_sparse_list_q8(
                    static_cast<std::int8_t*>(mut_qs.k_code->data()),
                    static_cast<std::int8_t*>(mut_qs.v_code->data()),
                    static_cast<std::uint16_t*>(mut_qs.k_scale->data()),
                    static_cast<std::uint16_t*>(mut_qs.v_scale->data()),
                    mut_qs.kv_cap_tok,
                    static_cast<const float*>(im.pre_qsa_qnorm.data()) + static_cast<std::size_t>(s0) * hd_f,
                    static_cast<const float*>(im.pre_qsa_knorm.data()) + static_cast<std::size_t>(s0) * kv_dim,
                    static_cast<const float*>(im.pre_qsa_vcur.data()) + static_cast<std::size_t>(s0) * kv_dim,
                    static_cast<const float*>(im.pre_qsa_gate_q.data()) + static_cast<std::size_t>(s0) * hd_f,
                    static_cast<const std::int32_t*>(im.pre_qsa_sel_groups.data()),
                    static_cast<std::uint16_t*>(im.pre_qsa_gated_f16.data()) + static_cast<std::size_t>(s0) * hd_f,
                    sm, spos, n_heads, n_kv, hd, kpool, n_top_cap);
            }
            if (im.pre_prof) { q.wait(); const double tn = subprof_now_ms(); im.pre_prof_qsa_attn_ms += tn - tq0; tq0 = tn; }
            continue;
        }
        if (need_topk) {
            const std::size_t max_tok = mut_qs.kv_cap_tok;
            const std::size_t max_pool = mut_qs.idx_pool_cap_blk;
            if (im.pre_qsa_scores.size() < smc * (max_pool + 64) * sizeof(float)) {
                im.pre_qsa_scores = Buffer(smc * (max_pool + 64) * sizeof(float));
            }
            if (im.pre_qsa_mask.size() < smc * max_tok) {
                im.pre_qsa_mask = Buffer(smc * max_tok);
            }
            if (im.qsa_idx_fp16) {
                if (im.pre_qsa_sel_groups.size() < smc * static_cast<std::size_t>(n_top_cap) * sizeof(std::int32_t)) {
                    im.pre_qsa_sel_groups = Buffer(smc * static_cast<std::size_t>(n_top_cap) * sizeof(std::int32_t));
                }
                kernel_qsa_index_topk_list_ex(
                    static_cast<const float*>(im.pre_qsa_idx_q_norm.data()) + static_cast<std::size_t>(s0) * idx_q_stride,
                    mut_qs.idx_pool->data(), true,
                    static_cast<std::int32_t*>(im.pre_qsa_sel_groups.data()),
                    static_cast<float*>(im.pre_qsa_scores.data()),
                    sm, spos, max_pool, idx_h, idx_dim, kpool, top_k, n_top_cap, nullptr);
                kernel_qsa_list_to_mask(
                    static_cast<const std::int32_t*>(im.pre_qsa_sel_groups.data()),
                    static_cast<std::uint8_t*>(im.pre_qsa_mask.data()),
                    sm, spos, max_tok, kpool, n_top_cap);
            } else {
                kernel_qsa_index_topk_mask_batch_f32(
                    static_cast<const float*>(im.pre_qsa_idx_q_norm.data()) + static_cast<std::size_t>(s0) * idx_q_stride,
                    static_cast<const float*>(mut_qs.idx_pool->data()),
                    static_cast<std::uint8_t*>(im.pre_qsa_mask.data()),
                    static_cast<float*>(im.pre_qsa_scores.data()),
                    sm, spos, max_tok, max_pool, idx_h, idx_dim, kpool, top_k);
            }
            if (im.pre_prof) { q.wait(); const double tn = subprof_now_ms(); im.pre_prof_qsa_topk_ms += tn - tq0; tq0 = tn; }
        }
        if (im.qsa_kv_q8 && mut_qs.k_code && mut_qs.v_code && mut_qs.k_scale && mut_qs.v_scale) {
            kernel_qsa_attention_batch_q8(
                static_cast<std::int8_t*>(mut_qs.k_code->data()),
                static_cast<std::int8_t*>(mut_qs.v_code->data()),
                static_cast<std::uint16_t*>(mut_qs.k_scale->data()),
                static_cast<std::uint16_t*>(mut_qs.v_scale->data()),
                mut_qs.kv_cap_tok,
                static_cast<const float*>(im.pre_qsa_qnorm.data()) + static_cast<std::size_t>(s0) * hd_f,
                static_cast<const float*>(im.pre_qsa_knorm.data()) + static_cast<std::size_t>(s0) * kv_dim,
                static_cast<const float*>(im.pre_qsa_vcur.data()) + static_cast<std::size_t>(s0) * kv_dim,
                static_cast<const float*>(im.pre_qsa_gate_q.data()) + static_cast<std::size_t>(s0) * hd_f,
                need_topk ? static_cast<const std::uint8_t*>(im.pre_qsa_mask.data()) : nullptr,
                static_cast<std::uint16_t*>(im.pre_qsa_gated_f16.data()) + static_cast<std::size_t>(s0) * hd_f,
                sm, spos, n_heads, n_kv, hd);
        } else {
            kernel_qsa_attention_batch_f32(
                static_cast<float*>(mut_qs.k_cache->data()),
                static_cast<float*>(mut_qs.v_cache->data()),
                mut_qs.kv_cap_tok,
                static_cast<const float*>(im.pre_qsa_qnorm.data()) + static_cast<std::size_t>(s0) * hd_f,
                static_cast<const float*>(im.pre_qsa_knorm.data()) + static_cast<std::size_t>(s0) * kv_dim,
                static_cast<const float*>(im.pre_qsa_vcur.data()) + static_cast<std::size_t>(s0) * kv_dim,
                static_cast<const float*>(im.pre_qsa_gate_q.data()) + static_cast<std::size_t>(s0) * hd_f,
                need_topk ? static_cast<const std::uint8_t*>(im.pre_qsa_mask.data()) : nullptr,
                static_cast<std::uint16_t*>(im.pre_qsa_gated_f16.data()) + static_cast<std::size_t>(s0) * hd_f,
                sm, spos, n_heads, n_kv, hd);
        }
        if (im.pre_prof) { q.wait(); const double tn = subprof_now_ms(); im.pre_prof_qsa_attn_ms += tn - tq0; tq0 = tn; }
    }
    kernel_linear_q4_w4a8_f16_f32(
        static_cast<const std::uint16_t*>(im.pre_qsa_gated_f16.data()),
        static_cast<const std::uint32_t*>(qs->wo->packed.data()),
        static_cast<const std::uint16_t*>(qs->wo->scales.data()),
        static_cast<float*>(im.pre_block_out.data()),
        mc, qs->wo->cols, qs->wo->rows);
    kernel_hc_combine_batch_f32(im.pre_res_slice_base ? im.pre_res_slice_base
                                                      : static_cast<float*>(im.pre_hc_res_dev.data()),
                                static_cast<const float*>(im.pre_block_out.data()),
                                static_cast<const float*>(im.pre_inject.data()),
                                M, hc, embd);
    if (im.pre_prof) { q.wait(); const double tn = subprof_now_ms(); im.pre_prof_qsa_wo_ms += tn - tq0; im.pre_prof_qsa_ms += tn - t_after_hc; }
    return true;
}

bool Qwen4GpuBackend::prefill_chunk_moe(int il, int M, const float* hc_ffn_norm,
                                        float /*lam*/, int /*prot*/) {
    Impl& im = *impl_;
    const double t_prof0 = im.pre_prof ? subprof_now_ms() : 0.0;
    const auto& cfg = im.model->qwen4_config();
    const int hc = static_cast<int>(cfg.hc_count);
    const int embd = static_cast<int>(cfg.embd_dim);
    const int hc_lr = static_cast<int>(cfg.hc_low_rank);
    const std::size_t mc = static_cast<std::size_t>(M);
    const std::size_t embd_z = static_cast<std::size_t>(embd);
    const std::size_t fsh_z = static_cast<std::size_t>(cfg.ffn_shexp_dim);
    const std::size_t ffn_z = static_cast<std::size_t>(cfg.ffn_exp_dim);
    const int ffn = static_cast<int>(ffn_z);
    const int n_exp = static_cast<int>(cfg.n_expert);
    const int n_used = static_cast<int>(cfg.n_expert_used);
    const Impl::MoeStatic* ms = im.resolve_moe_static(il, embd_z);
    if (!ms) return false;
    const Impl::LayerSlots& L = im.layer_slots[static_cast<std::size_t>(il)];
    const bool arena_ok = ((L.n_slots > 0 || L.n_q3_slots > 0 || L.n_q2_slots > 0) && im.raw_arena != nullptr);

    im.prefill_hc_mix_chunk("blk." + std::to_string(il) + ".hc_ffn_", hc_ffn_norm,
                            M, hc, embd, hc_lr, true, cfg.rms_eps,
                            im.pre_prof ? &im.pre_prof_moe_hc_ms : nullptr);
    if (im.pre_moe_router.size() < mc * static_cast<std::size_t>(n_exp) * sizeof(float)) {
        im.pre_moe_router = Buffer(mc * static_cast<std::size_t>(n_exp) * sizeof(float));
    }
    const std::size_t sel_n = mc * static_cast<std::size_t>(n_used);
    if (im.pre_moe_sel_ids.size() < sel_n * sizeof(std::uint32_t)) {
        im.pre_moe_sel_ids = Buffer(sel_n * sizeof(std::uint32_t));
    }
    if (im.pre_moe_sel_w.size() < sel_n * sizeof(float)) {
        im.pre_moe_sel_w = Buffer(sel_n * sizeof(float));
    }
    im.pre_moe_sel_ids_h.ensure(sel_n);
    im.pre_moe_sel_w_h.ensure(sel_n);
    if (im.pre_moe_out.size() < mc * embd_z * sizeof(float)) im.pre_moe_out = Buffer(mc * embd_z * sizeof(float));
    if (im.pre_moe_share.size() < mc * sizeof(float)) im.pre_moe_share = Buffer(mc * sizeof(float));
    if (im.pre_moe_tok_slot_rows.size() < sel_n * sizeof(std::int32_t)) {
        im.pre_moe_tok_slot_rows = Buffer(sel_n * sizeof(std::int32_t));
    }

    auto& q = get_sycl_queue();
    double t_router0 = 0.0;
    if (im.pre_prof) { q.wait(); t_router0 = subprof_now_ms(); }
    // 1) Router GEMM [M, n_exp] + shared expert + batch top-k.
    kernel_linear_q4_w4a8_f16_f32(static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                                  static_cast<const std::uint32_t*>(ms->router->packed.data()),
                                  static_cast<const std::uint16_t*>(ms->router->scales.data()),
                                  static_cast<float*>(im.pre_moe_router.data()),
                                  mc, ms->router->cols, ms->router->rows);
    kernel_moe_router_batch_f32(static_cast<const float*>(im.pre_moe_router.data()),
                                nullptr, 0.0f, n_used,
                                static_cast<std::uint32_t*>(im.pre_moe_sel_ids.data()),
                                static_cast<float*>(im.pre_moe_sel_w.data()),
                                M, n_exp, n_used);
    q.memcpy(im.pre_moe_sel_ids_h.data(), im.pre_moe_sel_ids.data(), sel_n * sizeof(std::uint32_t));
    q.memcpy(im.pre_moe_sel_w_h.data(), im.pre_moe_sel_w.data(), sel_n * sizeof(float));

    if (im.pre_moe_sh_gate.size() < mc * fsh_z * sizeof(float)) im.pre_moe_sh_gate = Buffer(mc * fsh_z * sizeof(float));
    if (im.pre_moe_sh_up.size() < mc * fsh_z * sizeof(float)) im.pre_moe_sh_up = Buffer(mc * fsh_z * sizeof(float));
    if (im.pre_moe_sh_act_f16.size() < mc * fsh_z * sizeof(std::uint16_t)) im.pre_moe_sh_act_f16 = Buffer(mc * fsh_z * sizeof(std::uint16_t));
    if (im.pre_moe_sh_down.size() < mc * embd_z * sizeof(float)) im.pre_moe_sh_down = Buffer(mc * embd_z * sizeof(float));
    kernel_linear_q4_w4a8_f16_f32(static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                                  static_cast<const std::uint32_t*>(ms->sh_gate->packed.data()),
                                  static_cast<const std::uint16_t*>(ms->sh_gate->scales.data()),
                                  static_cast<float*>(im.pre_moe_sh_gate.data()),
                                  mc, ms->sh_gate->cols, ms->sh_gate->rows);
    kernel_linear_q4_w4a8_f16_f32(static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                                  static_cast<const std::uint32_t*>(ms->sh_up->packed.data()),
                                  static_cast<const std::uint16_t*>(ms->sh_up->scales.data()),
                                  static_cast<float*>(im.pre_moe_sh_up.data()),
                                  mc, ms->sh_up->cols, ms->sh_up->rows);
    kernel_swiglu_f32_to_f16(static_cast<const float*>(im.pre_moe_sh_gate.data()),
                             static_cast<const float*>(im.pre_moe_sh_up.data()),
                             static_cast<std::uint16_t*>(im.pre_moe_sh_act_f16.data()), mc * fsh_z);
    kernel_linear_q4_w4a8_f16_f32(static_cast<const std::uint16_t*>(im.pre_moe_sh_act_f16.data()),
                                  static_cast<const std::uint32_t*>(ms->sh_down->packed.data()),
                                  static_cast<const std::uint16_t*>(ms->sh_down->scales.data()),
                                  static_cast<float*>(im.pre_moe_sh_down.data()),
                                  mc, ms->sh_down->cols, ms->sh_down->rows);
    if (ms->gate_inp_shexp_dev) {
        kernel_moe_shexp_share_batch_f32(static_cast<const float*>(im.pre_hc_mixed_f32.data()),
                                         static_cast<const float*>(ms->gate_inp_shexp_dev->data()),
                                         static_cast<float*>(im.pre_moe_share.data()), M, embd);
    }
    q.wait();
    double t_bucket0 = 0.0;
    if (im.pre_prof) { t_bucket0 = subprof_now_ms(); im.pre_prof_moe_router_ms += t_bucket0 - t_router0; }

    im.poll_promotions();
    im.flush_slot_table_if_dirty();
    ++im.spill_seq_counter;
    im.spill_evict_before_layer = il;

    // 2) EXL3 100%-VRAM-resident chunked prefill path (reconstruct tile -> XMX GEMM).
    if (im.exl3_active) {
        if (im.exl3_stream) {
            std::vector<std::vector<std::pair<int, int>>> refs(static_cast<std::size_t>(n_exp));
            const std::uint32_t* sel_ids = im.pre_moe_sel_ids_h.data();
            for (int t = 0; t < M; ++t) {
                for (int k = 0; k < n_used; ++k) {
                    const int e = static_cast<int>(sel_ids[static_cast<std::size_t>(t) * static_cast<std::size_t>(n_used) + static_cast<std::size_t>(k)]);
                    if (e >= 0 && e < n_exp) refs[static_cast<std::size_t>(e)].emplace_back(t, k);
                }
            }
            std::vector<std::int32_t> tok_slot_rows_h(sel_n, 0);
            std::vector<std::int32_t> gather_rows_h(sel_n, 0);
            std::vector<std::int32_t> row_ex_h(sel_n, 0);
            struct PBlock { std::uint32_t ex, row0, cnt, pad; };
            std::vector<PBlock> blocks_h;
            blocks_h.reserve(sel_n);
            std::size_t cursor = 0;
            for (int e = 0; e < n_exp; ++e) {
                const auto& r = refs[static_cast<std::size_t>(e)];
                if (r.empty()) continue;
                const std::size_t off0 = cursor;
                for (const auto& tk : r) {
                    tok_slot_rows_h[static_cast<std::size_t>(tk.first) * static_cast<std::size_t>(n_used) + static_cast<std::size_t>(tk.second)] = static_cast<std::int32_t>(cursor);
                    gather_rows_h[cursor] = tk.first;
                    row_ex_h[cursor] = e;
                    ++cursor;
                }
                for (std::size_t off = 0; off < r.size(); off += 8u) {
                    PBlock b;
                    b.ex = static_cast<std::uint32_t>(e);
                    b.row0 = static_cast<std::uint32_t>(off0 + off);
                    b.cnt = static_cast<std::uint32_t>(std::min<std::size_t>(8u, r.size() - off));
                    b.pad = 0u;
                    blocks_h.push_back(b);
                }
            }
            const std::size_t n_rows = cursor;
            const std::size_t n_blocks = blocks_h.size();
            if (n_rows > 0 && n_blocks > 0) {
                const std::size_t e_bytes_n = n_rows * embd_z * sizeof(std::uint16_t);
                const std::size_t f_bytes_n = n_rows * ffn_z * sizeof(std::uint16_t);
                const std::size_t y_bytes_n = n_rows * ffn_z * sizeof(float);
                const std::size_t d_bytes_n = n_rows * embd_z * sizeof(float);
                if (im.exl3_pref_row_tok_.size() < n_rows * sizeof(std::int32_t)) im.exl3_pref_row_tok_ = Buffer(n_rows * sizeof(std::int32_t));
                if (im.exl3_pref_row_ex_.size() < n_rows * sizeof(std::int32_t)) im.exl3_pref_row_ex_ = Buffer(n_rows * sizeof(std::int32_t));
                if (im.exl3_pref_blocks_.size() < n_blocks * sizeof(PBlock)) im.exl3_pref_blocks_ = Buffer(n_blocks * sizeof(PBlock));
                if (im.exl3_pref_xrot_g_.size() < e_bytes_n) im.exl3_pref_xrot_g_ = Buffer(e_bytes_n);
                if (im.exl3_pref_xrot_u_.size() < e_bytes_n) im.exl3_pref_xrot_u_ = Buffer(e_bytes_n);
                if (im.exl3_pref_yg_.size() < y_bytes_n) im.exl3_pref_yg_ = Buffer(y_bytes_n);
                if (im.exl3_pref_yu_.size() < y_bytes_n) im.exl3_pref_yu_ = Buffer(y_bytes_n);
                if (im.exl3_pref_ard_.size() < f_bytes_n) im.exl3_pref_ard_ = Buffer(f_bytes_n);
                if (im.exl3_pref_drows_.size() < d_bytes_n) im.exl3_pref_drows_ = Buffer(d_bytes_n);
                q.memcpy(im.exl3_pref_row_tok_.data(), gather_rows_h.data(), n_rows * sizeof(std::int32_t));
                q.memcpy(im.exl3_pref_row_ex_.data(), row_ex_h.data(), n_rows * sizeof(std::int32_t));
                q.memcpy(im.exl3_pref_blocks_.data(), blocks_h.data(), n_blocks * sizeof(PBlock));
                q.memcpy(im.pre_moe_tok_slot_rows.data(), tok_slot_rows_h.data(), sel_n * sizeof(std::int32_t));
                const std::uint64_t layer_base = reinterpret_cast<std::uint64_t>(im.exl3_arena->data()) +
                                                 static_cast<std::uint64_t>(il) * static_cast<std::uint64_t>(n_exp) * im.exl3_slot_bytes;
                const auto* row_tok_dev = static_cast<const std::int32_t*>(im.exl3_pref_row_tok_.data());
                const auto* row_ex_dev = static_cast<const std::int32_t*>(im.exl3_pref_row_ex_.data());
                const auto* blocks_dev = static_cast<const std::uint32_t*>(im.exl3_pref_blocks_.data());
                auto* xrot_g = static_cast<std::uint16_t*>(im.exl3_pref_xrot_g_.data());
                auto* xrot_u = static_cast<std::uint16_t*>(im.exl3_pref_xrot_u_.data());
                auto* yg_f32 = static_cast<float*>(im.exl3_pref_yg_.data());
                auto* yu_f32 = static_cast<float*>(im.exl3_pref_yu_.data());
                auto* ard_f16 = static_cast<std::uint16_t*>(im.exl3_pref_ard_.data());
                auto* d_rows_f32 = static_cast<float*>(im.exl3_pref_drows_.data());
                kernel_exl3_pref_xrot_f16(static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                                          row_tok_dev, row_ex_dev, layer_base, im.exl3_slot_bytes,
                                          im.exl3_gu_proj_bytes, im.exl3_gu_tr_bytes, xrot_g, xrot_u,
                                          n_rows, embd_z);
                if (im.exl3_wpack_active) {
                    kernel_exl3_pref_gateup_wpack_f32(blocks_dev, xrot_g, xrot_u, layer_base, im.exl3_slot_bytes,
                                                      im.exl3_gu_proj_bytes, yg_f32, yu_f32, n_blocks, embd_z, ffn_z);
                } else {
                    kernel_exl3_pref_gateup_stream_f32(blocks_dev, xrot_g, xrot_u, layer_base, im.exl3_slot_bytes,
                                                       im.exl3_gu_proj_bytes, yg_f32, yu_f32, n_blocks, embd_z, ffn_z);
                }
                kernel_exl3_pref_swiglu_dprep_f16(yg_f32, yu_f32, row_ex_dev, layer_base, im.exl3_slot_bytes,
                                                  im.exl3_gu_proj_bytes, im.exl3_gu_tr_bytes, im.exl3_d_tr_bytes,
                                                  ard_f16, n_rows, embd_z, ffn_z);
                if (im.exl3_wpack_active) {
                    kernel_exl3_pref_down_wpack_f32(blocks_dev, ard_f16, layer_base, im.exl3_slot_bytes,
                                                    im.exl3_gu_proj_bytes, d_rows_f32, n_blocks, ffn_z, embd_z);
                } else {
                    kernel_exl3_pref_down_stream_f32(blocks_dev, ard_f16, layer_base, im.exl3_slot_bytes,
                                                     im.exl3_gu_proj_bytes, d_rows_f32, n_blocks, ffn_z, embd_z);
                }
                kernel_exl3_pref_final_hc_f32(d_rows_f32,
                                              static_cast<const std::uint32_t*>(im.pre_moe_sel_ids.data()),
                                              static_cast<const float*>(im.pre_moe_sel_w.data()),
                                              static_cast<const std::int32_t*>(im.pre_moe_tok_slot_rows.data()),
                                              layer_base, im.exl3_slot_bytes, im.exl3_gu_proj_bytes, im.exl3_d_tr_bytes,
                                              static_cast<const float*>(im.pre_moe_sh_down.data()),
                                              static_cast<const float*>(im.pre_moe_share.data()),
                                              static_cast<const float*>(im.pre_inject.data()),
                                              static_cast<float*>(im.pre_hc_res_dev.data()),
                                              M, n_used, embd_z, ffn_z, hc);
            }
            im.vram_ex_hits += sel_n;
            im.hits += sel_n;
            if (im.pre_prof) {
                q.wait();
                const double t_end = subprof_now_ms();
                im.pre_prof_moe_vram_ms += t_end - t_bucket0;
                im.pre_prof_moe_ms += t_end - t_prof0;
            }
            return true;
        }
        std::vector<std::vector<std::pair<int, int>>> refs(static_cast<std::size_t>(n_exp));
        const std::uint32_t* sel_ids = im.pre_moe_sel_ids_h.data();
        for (int t = 0; t < M; ++t) {
            for (int k = 0; k < n_used; ++k) {
                const int e = static_cast<int>(sel_ids[static_cast<std::size_t>(t) * static_cast<std::size_t>(n_used) + static_cast<std::size_t>(k)]);
                if (e >= 0 && e < n_exp) refs[static_cast<std::size_t>(e)].emplace_back(t, k);
            }
        }
        std::vector<std::int32_t> tok_slot_rows_h(sel_n, 0);
        std::vector<std::int32_t> gather_rows_h(sel_n, 0);
        struct ERange { int ex; std::size_t off; std::size_t cnt; };
        std::vector<ERange> eranges;
        eranges.reserve(static_cast<std::size_t>(n_exp));
        std::size_t cursor = 0;
        for (int e = 0; e < n_exp; ++e) {
            const auto& r = refs[static_cast<std::size_t>(e)];
            if (r.empty()) continue;
            eranges.push_back(ERange{e, cursor, r.size()});
            for (const auto& tk : r) {
                tok_slot_rows_h[static_cast<std::size_t>(tk.first) * static_cast<std::size_t>(n_used) + static_cast<std::size_t>(tk.second)] =
                    static_cast<std::int32_t>(cursor);
                gather_rows_h[cursor] = tk.first;
                ++cursor;
            }
        }
        if (im.pre_moe_down_rows.size() < sel_n * embd_z * sizeof(float)) im.pre_moe_down_rows = Buffer(sel_n * embd_z * sizeof(float));
        if (im.exl3_tmp_w_.size() < embd_z * ffn_z * sizeof(std::uint16_t)) im.exl3_tmp_w_ = Buffer(embd_z * ffn_z * sizeof(std::uint16_t));
        const std::size_t max_cnt = static_cast<std::size_t>(M);
        if (im.exl3_tmp_x_.size() < max_cnt * embd_z * sizeof(std::uint16_t)) im.exl3_tmp_x_ = Buffer(max_cnt * embd_z * sizeof(std::uint16_t));
        if (im.exl3_tmp_xr_.size() < max_cnt * embd_z * sizeof(std::uint16_t)) im.exl3_tmp_xr_ = Buffer(max_cnt * embd_z * sizeof(std::uint16_t));
        if (im.exl3_tmp_yg_.size() < max_cnt * ffn_z * sizeof(float)) im.exl3_tmp_yg_ = Buffer(max_cnt * ffn_z * sizeof(float));
        if (im.exl3_tmp_yu_.size() < max_cnt * ffn_z * sizeof(float)) im.exl3_tmp_yu_ = Buffer(max_cnt * ffn_z * sizeof(float));
        if (im.exl3_tmp_y16_.size() < max_cnt * ffn_z * sizeof(std::uint16_t)) im.exl3_tmp_y16_ = Buffer(max_cnt * ffn_z * sizeof(std::uint16_t));
        if (im.exl3_tmp_af16_.size() < max_cnt * ffn_z * sizeof(std::uint16_t)) im.exl3_tmp_af16_ = Buffer(max_cnt * ffn_z * sizeof(std::uint16_t));
        if (im.exl3_tmp_df32_.size() < max_cnt * embd_z * sizeof(float)) im.exl3_tmp_df32_ = Buffer(max_cnt * embd_z * sizeof(float));
        if (im.exl3_tmp_df16_.size() < max_cnt * embd_z * sizeof(std::uint16_t)) im.exl3_tmp_df16_ = Buffer(max_cnt * embd_z * sizeof(std::uint16_t));
        if (im.exl3_tmp_out16_.size() < max_cnt * embd_z * sizeof(std::uint16_t)) im.exl3_tmp_out16_ = Buffer(max_cnt * embd_z * sizeof(std::uint16_t));
        if (im.exl3_gather_idx_.size() < sel_n * sizeof(std::int32_t)) im.exl3_gather_idx_ = Buffer(sel_n * sizeof(std::int32_t));
        q.memcpy(im.exl3_gather_idx_.data(), gather_rows_h.data(), cursor * sizeof(std::int32_t));

        const std::uint8_t* exl3_base = static_cast<const std::uint8_t*>(im.exl3_arena->data());
        const auto* x_src16 = static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data());
        const auto* g_idx_dev = static_cast<const std::int32_t*>(im.exl3_gather_idx_.data());
        auto* x_tmp16 = static_cast<std::uint16_t*>(im.exl3_tmp_x_.data());
        auto* xr_tmp16 = static_cast<std::uint16_t*>(im.exl3_tmp_xr_.data());
        auto* w_tmp16 = static_cast<std::uint16_t*>(im.exl3_tmp_w_.data());
        auto* yg_f32 = static_cast<float*>(im.exl3_tmp_yg_.data());
        auto* yu_f32 = static_cast<float*>(im.exl3_tmp_yu_.data());
        auto* y_f16 = static_cast<std::uint16_t*>(im.exl3_tmp_y16_.data());
        auto* a_f16 = static_cast<std::uint16_t*>(im.exl3_tmp_af16_.data());
        auto* d_f32 = static_cast<float*>(im.exl3_tmp_df32_.data());
        auto* d_f16 = static_cast<std::uint16_t*>(im.exl3_tmp_df16_.data());
        auto* do_f16 = static_cast<std::uint16_t*>(im.exl3_tmp_out16_.data());

        for (const auto& er : eranges) {
            const std::size_t cnt = er.cnt;
            const std::size_t off0 = er.off;
            // Gather X rows [cnt, embd] FP16.
            q.parallel_for(sycl::range<1>(cnt * embd_z), [=](sycl::id<1> idx) {
                const std::size_t r = idx[0] / embd_z;
                const std::size_t c = idx[0] % embd_z;
                const std::size_t src_r = static_cast<std::size_t>(g_idx_dev[off0 + r]);
                x_tmp16[idx[0]] = x_src16[src_r * embd_z + c];
            });
            const std::uint8_t* slot = exl3_base + (static_cast<std::uint64_t>(il) * static_cast<std::uint64_t>(n_exp) +
                                                    static_cast<std::uint64_t>(er.ex)) * im.exl3_slot_bytes;
            const auto* g_tr = reinterpret_cast<const std::uint32_t*>(slot);
            const auto* g_su = reinterpret_cast<const std::uint16_t*>(slot + im.exl3_gu_tr_bytes);
            const auto* g_sv = g_su + embd_z;
            const auto* u_tr = reinterpret_cast<const std::uint32_t*>(slot + im.exl3_gu_proj_bytes);
            const auto* u_su = reinterpret_cast<const std::uint16_t*>(slot + im.exl3_gu_proj_bytes + im.exl3_gu_tr_bytes);
            const auto* u_sv = u_su + embd_z;
            const auto* d_tr = reinterpret_cast<const std::uint32_t*>(slot + 2ull * im.exl3_gu_proj_bytes);
            const auto* d_su = reinterpret_cast<const std::uint16_t*>(slot + 2ull * im.exl3_gu_proj_bytes + im.exl3_d_tr_bytes);
            const auto* d_sv = d_su + ffn_z;

            // gate
            kernel_had_r_128_f16(x_tmp16, g_su, nullptr, xr_tmp16, cnt, embd_z);
            kernel_exl3_reconstruct_f16(g_tr, w_tmp16, embd_z, ffn_z);
            kernel_matmul_xmx_f16_f32(xr_tmp16, w_tmp16, yg_f32, cnt, ffn_z, embd_z);
            kernel_f32_to_f16(yg_f32, y_f16, cnt * ffn_z);
            kernel_had_r_128_f16(y_f16, nullptr, g_sv, y_f16, cnt, ffn_z);
            kernel_f16_to_f32(y_f16, yg_f32, cnt * ffn_z);

            // up
            kernel_had_r_128_f16(x_tmp16, u_su, nullptr, xr_tmp16, cnt, embd_z);
            kernel_exl3_reconstruct_f16(u_tr, w_tmp16, embd_z, ffn_z);
            kernel_matmul_xmx_f16_f32(xr_tmp16, w_tmp16, yu_f32, cnt, ffn_z, embd_z);
            kernel_f32_to_f16(yu_f32, y_f16, cnt * ffn_z);
            kernel_had_r_128_f16(y_f16, nullptr, u_sv, y_f16, cnt, ffn_z);
            kernel_f16_to_f32(y_f16, yu_f32, cnt * ffn_z);

            // SwiGLU -> down
            kernel_swiglu_f32_to_f16(yg_f32, yu_f32, a_f16, cnt * ffn_z);
            kernel_had_r_128_f16(a_f16, d_su, nullptr, a_f16, cnt, ffn_z);
            kernel_exl3_reconstruct_f16(d_tr, w_tmp16, ffn_z, embd_z);
            kernel_matmul_xmx_f16_f32(a_f16, w_tmp16, d_f32, cnt, embd_z, ffn_z);
            kernel_f32_to_f16(d_f32, d_f16, cnt * embd_z);
            kernel_had_r_128_f16(d_f16, nullptr, d_sv, do_f16, cnt, embd_z);
            kernel_f16_to_f32(do_f16, static_cast<float*>(im.pre_moe_down_rows.data()) + off0 * embd_z, cnt * embd_z);
        }
        im.vram_ex_hits += sel_n;
        im.hits += sel_n;
        q.memcpy(im.pre_moe_tok_slot_rows.data(), tok_slot_rows_h.data(), sel_n * sizeof(std::int32_t));
        kernel_moe_down_reduce_f32(static_cast<const float*>(im.pre_moe_down_rows.data()),
                                   static_cast<const std::int32_t*>(im.pre_moe_tok_slot_rows.data()),
                                   static_cast<const float*>(im.pre_moe_sel_w.data()),
                                   static_cast<float*>(im.pre_moe_out.data()),
                                   M, n_used, embd);
        kernel_moe_chunk_combine_hc_f32(static_cast<const float*>(im.pre_moe_out.data()),
                                        static_cast<const float*>(im.pre_moe_sh_down.data()),
                                        static_cast<const float*>(im.pre_moe_share.data()),
                                        static_cast<const float*>(im.pre_inject.data()),
                                        static_cast<float*>(im.pre_hc_res_dev.data()),
                                        M, hc, embd);
        if (im.pre_prof) {
            q.wait();
            const double t_end = subprof_now_ms();
            im.pre_prof_moe_vram_ms += t_end - t_bucket0;
            im.pre_prof_moe_ms += t_end - t_prof0;
        }
        return true;
    }

    // 2) Bucket (t, k) pairs by expert id on host.
    struct ExpBucket {
        int ex;
        std::uint8_t tier; // 1=vram_q4, 2=spill, 3=disk, 4=cold, 5=vram_q3
        std::uint64_t disk_off;
        std::vector<std::pair<int, int>> refs; // (tok, k)
    };
    std::vector<ExpBucket> buckets;
    buckets.reserve(static_cast<std::size_t>(n_exp));
    std::vector<int> exp_idx(static_cast<std::size_t>(n_exp), -1);
    float* urow = im.usage.data() + static_cast<std::size_t>(il) * static_cast<std::size_t>(n_exp);
    const std::uint32_t* sel_ids = im.pre_moe_sel_ids_h.data();

    std::size_t n_vram_used = 0, n_spill_used = 0, n_disk_used = 0, n_miss_used = 0;
    for (int t = 0; t < M; ++t) {
        for (int k = 0; k < n_used; ++k) {
            const int e = static_cast<int>(sel_ids[static_cast<std::size_t>(t) * static_cast<std::size_t>(n_used) + static_cast<std::size_t>(k)]);
            if (e < 0 || e >= n_exp) continue;
            urow[e] += 1.0f;
            if (exp_idx[static_cast<std::size_t>(e)] < 0) {
                std::uint8_t tier = 4;
                std::uint64_t doff = 0;
                if (arena_ok && L.expert_slot[static_cast<std::size_t>(e)] >= 0) {
                    tier = 1;
                } else if (arena_ok && static_cast<std::size_t>(e) < L.expert_q3_slot.size() &&
                           L.expert_q3_slot[static_cast<std::size_t>(e)] >= 0) {
                    tier = 5;
                } else if (arena_ok && static_cast<std::size_t>(e) < L.expert_q2_slot.size() &&
                           L.expert_q2_slot[static_cast<std::size_t>(e)] >= 0) {
                    tier = 6;
                } else if (im.spill_map.find(Impl::spill_key(il, e)) != im.spill_map.end()) {
                    tier = 2;
                } else if (im.spill_is_q2 ? (im.exp_q2_disk_open && im.has_q2_expert_on_disk(il, e))
                                          : (im.exp_disk_open && im.has_expert_on_disk(il, e))) {
                    tier = 3;
                    doff = im.spill_is_q2 ? im.q2_expert_disk_offset(il, e)
                                          : im.expert_disk_offset(il, e);
                }
                exp_idx[static_cast<std::size_t>(e)] = static_cast<int>(buckets.size());
                buckets.push_back(ExpBucket{e, tier, doff, {}});
            }
            auto& b = buckets[static_cast<std::size_t>(exp_idx[static_cast<std::size_t>(e)])];
            b.refs.emplace_back(t, k);
            if (b.tier == 1 || b.tier == 5 || b.tier == 6) ++n_vram_used;
            else if (b.tier == 2) ++n_spill_used;
            else if (b.tier == 3) ++n_disk_used;
            else ++n_miss_used;
        }
    }
    im.vram_ex_hits += n_vram_used;
    im.spill_ex_hits += n_spill_used;
    im.disk_ex_hits += n_disk_used;
    im.cpu_ex_misses += n_miss_used;
    im.hits += (n_vram_used + n_spill_used + n_disk_used) * 3;
    im.misses += n_miss_used * 3;

    // Partition into Wave 0 (VRAM Q4), Wave 0 Q3 (VRAM Q3 unpacked on-GPU), Wave 0 Q2 (VRAM Q2 unpacked on-GPU), and non-VRAM (tiers 2/3/4).
    std::vector<int> wave0_vram;
    std::vector<int> wave0_vram_q3;
    std::vector<int> wave0_vram_q2;
    std::vector<int> non_vram;
    wave0_vram.reserve(buckets.size());
    wave0_vram_q3.reserve(buckets.size());
    wave0_vram_q2.reserve(buckets.size());
    non_vram.reserve(buckets.size());
    const std::size_t seen_cap = static_cast<std::size_t>(im.n_layers) * static_cast<std::size_t>(im.n_experts);
    if (im.pre_seen_nonvram.size() < seen_cap) im.pre_seen_nonvram.assign(seen_cap, 0);
    for (int i = 0; i < static_cast<int>(buckets.size()); ++i) {
        const std::uint8_t tr = buckets[static_cast<std::size_t>(i)].tier;
        if (tr == 1) {
            wave0_vram.push_back(i);
        } else if (tr == 5) {
            wave0_vram_q3.push_back(i);
        } else if (tr == 6) {
            wave0_vram_q2.push_back(i);
        } else {
            non_vram.push_back(i);
            const std::size_t sidx = static_cast<std::size_t>(il) * static_cast<std::size_t>(im.n_experts) +
                                     static_cast<std::size_t>(buckets[static_cast<std::size_t>(i)].ex);
            ++im.pre_prof_total_nonvram;
            if (sidx < im.pre_seen_nonvram.size() && im.pre_seen_nonvram[sidx] == 0) {
                im.pre_seen_nonvram[sidx] = 1;
                ++im.pre_prof_unique_nonvram;
            }
        }
    }
    std::sort(non_vram.begin(), non_vram.end(), [&](int a, int b) {
        const auto& ba = buckets[static_cast<std::size_t>(a)];
        const auto& bb = buckets[static_cast<std::size_t>(b)];
        if (ba.tier != bb.tier) return ba.tier < bb.tier;
        if (ba.tier == 3) return ba.disk_off < bb.disk_off;
        return ba.ex < bb.ex;
    });
    if (im.pre_prof) im.pre_prof_moe_bucket_ms += subprof_now_ms() - t_bucket0;

    // Ensure grow-only MoE workspace buffers cover upper bound across ALL waves.
    const std::size_t max_down_rows = sel_n + static_cast<std::size_t>(buckets.size()) * 8;
    const std::size_t max_tiles = (max_down_rows + 7) / 8;
    const std::size_t ng_e = embd_z / 32;
    const std::size_t ng_f = ffn_z / 32;
    if (im.pre_moe_down_rows.size() < max_down_rows * embd_z * sizeof(float)) {
        im.pre_moe_down_rows = Buffer(max_down_rows * embd_z * sizeof(float));
    }
    if (im.pre_moe_x_grp_f16.size() < max_down_rows * embd_z * sizeof(std::uint16_t)) {
        im.pre_moe_x_grp_f16 = Buffer(max_down_rows * embd_z * sizeof(std::uint16_t));
    }
    if (im.pre_moe_act_f16.size() < max_down_rows * ffn_z * sizeof(std::uint16_t)) {
        im.pre_moe_act_f16 = Buffer(max_down_rows * ffn_z * sizeof(std::uint16_t));
    }
    if (im.pre_moe_x_q8_tile.size() < max_tiles * ng_e * 64 * sizeof(std::int32_t)) {
        im.pre_moe_x_q8_tile = Buffer(max_tiles * ng_e * 64 * sizeof(std::int32_t));
    }
    if (im.pre_moe_x_q8_scales.size() < max_tiles * ng_e * 8 * sizeof(float)) {
        im.pre_moe_x_q8_scales = Buffer(max_tiles * ng_e * 8 * sizeof(float));
    }
    if (im.pre_moe_act_q8_tile.size() < max_tiles * ng_f * 64 * sizeof(std::int32_t)) {
        im.pre_moe_act_q8_tile = Buffer(max_tiles * ng_f * 64 * sizeof(std::int32_t));
    }
    if (im.pre_moe_act_q8_scales.size() < max_tiles * ng_f * 8 * sizeof(float)) {
        im.pre_moe_act_q8_scales = Buffer(max_tiles * ng_f * 8 * sizeof(float));
    }
    const std::size_t max_grp = std::max<std::size_t>(buckets.size(), 1);
    if (im.pre_moe_grp_desc.size() < max_grp * 16 * sizeof(std::uint32_t)) {
        im.pre_moe_grp_desc = Buffer(max_grp * 16 * sizeof(std::uint32_t));
    }
    if (im.pre_moe_grp_tok_ids.size() < max_down_rows * sizeof(std::int32_t)) {
        im.pre_moe_grp_tok_ids = Buffer(max_down_rows * sizeof(std::int32_t));
    }
    if (im.pre_moe_tile_grp.size() < std::max<std::size_t>(max_tiles, 1) * sizeof(std::uint32_t)) {
        im.pre_moe_tile_grp = Buffer(std::max<std::size_t>(max_tiles, 1) * sizeof(std::uint32_t));
    }
    if (im.pre_moe_tail_meta.size() < std::max<std::size_t>(sel_n, 1) * 4 * sizeof(std::uint32_t)) {
        im.pre_moe_tail_meta = Buffer(std::max<std::size_t>(sel_n, 1) * 4 * sizeof(std::uint32_t));
    }

    std::vector<std::int32_t> tok_slot_rows_h(sel_n, -1);
    std::vector<std::uint32_t> desc_h;
    std::vector<std::int32_t> tok_ids_h;
    std::vector<std::uint32_t> tile_grp_h;
    std::vector<std::uint32_t> tail_meta_h;
    int global_row_cursor = 0;

    const bool can_xmx = (embd >= 128 && ffn >= 128 && (embd % 32) == 0 && (ffn % 32) == 0);
    auto append_desc = [&](std::uint64_t base_addr) -> std::uint32_t {
        const std::uint32_t di = static_cast<std::uint32_t>(desc_h.size() / 16);
        desc_h.resize(desc_h.size() + 16, 0);
        std::uint32_t* d = desc_h.data() + static_cast<std::size_t>(di) * 16;
        auto put64 = [&](int at, std::uint64_t v) {
            d[at] = static_cast<std::uint32_t>(v & 0xFFFFFFFFu);
            d[at + 1] = static_cast<std::uint32_t>(v >> 32);
        };
        const std::uint64_t gp = base_addr + L.g_off;
        const std::uint64_t up = base_addr + L.u_off;
        const std::uint64_t dp = base_addr + L.d_off;
        put64(0, gp); put64(2, gp + L.g_packed_bytes);
        put64(4, up); put64(6, up + L.u_packed_bytes);
        put64(8, dp); put64(10, dp + L.d_packed_bytes);
        return di;
    };

    auto dispatch_wave = [&](const std::vector<int>& idxs,
                             const std::vector<std::uint64_t>& base_addrs) {
        if (idxs.empty()) return;
        desc_h.clear();
        tok_ids_h.clear();
        tile_grp_h.clear();
        tail_meta_h.clear();
        const int wave_row_base = global_row_cursor;
        std::uint32_t tail_count = 0;

        // Pass 1: XMX buckets (m_b >= 3 && dims >= 128).
        for (std::size_t wi = 0; wi < idxs.size(); ++wi) {
            const auto& b = buckets[static_cast<std::size_t>(idxs[wi])];
            const std::uint32_t di = append_desc(base_addrs[wi]);
            const std::size_t mb = b.refs.size();
            if (can_xmx && mb >= 3) {
                // Pad to 16 rows (2 tiles) so paired-tile XMX kernels always pair
                // tiles belonging to the same expert.
                const int n_tl = static_cast<int>((mb + 15) / 16) * 2;
                for (int tl = 0; tl < n_tl; ++tl) tile_grp_h.push_back(di);
                for (int r = 0; r < n_tl * 8; ++r) {
                    const int g_row = wave_row_base + static_cast<int>(tok_ids_h.size());
                    if (r < static_cast<int>(mb)) {
                        const auto& pr = b.refs[static_cast<std::size_t>(r)];
                        tok_ids_h.push_back(pr.first);
                        tok_slot_rows_h[static_cast<std::size_t>(pr.first) * static_cast<std::size_t>(n_used) +
                                        static_cast<std::size_t>(pr.second)] = g_row;
                    } else {
                        tok_ids_h.push_back(-1);
                    }
                }
            }
        }
        const int xmx_rows = static_cast<int>(tok_ids_h.size());
        const int total_tiles = static_cast<int>(tile_grp_h.size());

        // Pass 2: Tail GEMV buckets (m_b <= 2 or dims < 128).
        for (std::size_t wi = 0; wi < idxs.size(); ++wi) {
            const auto& b = buckets[static_cast<std::size_t>(idxs[wi])];
            const std::uint32_t di = static_cast<std::uint32_t>(wi);
            const std::size_t mb = b.refs.size();
            if (!(can_xmx && mb >= 3)) {
                for (const auto& pr : b.refs) {
                    const std::uint32_t out_row = tail_count++;
                    tail_meta_h.push_back(static_cast<std::uint32_t>(pr.first));
                    tail_meta_h.push_back(out_row);
                    tail_meta_h.push_back(di);
                    tail_meta_h.push_back(0u);
                    tok_slot_rows_h[static_cast<std::size_t>(pr.first) * static_cast<std::size_t>(n_used) +
                                    static_cast<std::size_t>(pr.second)] = wave_row_base + xmx_rows + static_cast<int>(out_row);
                }
            }
        }
        global_row_cursor += xmx_rows + static_cast<int>(tail_count);

        q.memcpy(im.pre_moe_grp_desc.data(), desc_h.data(), desc_h.size() * sizeof(std::uint32_t));
        if (total_tiles > 0) {
            q.memcpy(im.pre_moe_grp_tok_ids.data(), tok_ids_h.data(), tok_ids_h.size() * sizeof(std::int32_t));
            q.memcpy(im.pre_moe_tile_grp.data(), tile_grp_h.data(), tile_grp_h.size() * sizeof(std::uint32_t));
            kernel_moe_gather_pad_f16(static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                                      static_cast<const std::int32_t*>(im.pre_moe_grp_tok_ids.data()),
                                      static_cast<std::uint16_t*>(im.pre_moe_x_grp_f16.data()),
                                      xmx_rows, embd);
            kernel_quantize_rows_q8_tile_f16(static_cast<const std::uint16_t*>(im.pre_moe_x_grp_f16.data()),
                                             static_cast<std::int32_t*>(im.pre_moe_x_q8_tile.data()),
                                             static_cast<float*>(im.pre_moe_x_q8_scales.data()),
                                             static_cast<std::size_t>(xmx_rows), embd_z);
            kernel_moe_grouped_gate_up_swiglu_f16(
                static_cast<const std::int32_t*>(im.pre_moe_x_q8_tile.data()),
                static_cast<const float*>(im.pre_moe_x_q8_scales.data()),
                static_cast<const std::uint32_t*>(im.pre_moe_grp_desc.data()),
                static_cast<const std::int32_t*>(im.pre_moe_grp_tok_ids.data()),
                static_cast<const std::uint32_t*>(im.pre_moe_tile_grp.data()),
                static_cast<std::uint16_t*>(im.pre_moe_act_f16.data()),
                total_tiles, embd, ffn);
            kernel_quantize_rows_q8_tile_f16(static_cast<const std::uint16_t*>(im.pre_moe_act_f16.data()),
                                             static_cast<std::int32_t*>(im.pre_moe_act_q8_tile.data()),
                                             static_cast<float*>(im.pre_moe_act_q8_scales.data()),
                                             static_cast<std::size_t>(xmx_rows), ffn_z);
            float* down_base = static_cast<float*>(im.pre_moe_down_rows.data()) +
                               static_cast<std::size_t>(wave_row_base) * embd_z;
            kernel_moe_grouped_down_f32(
                static_cast<const std::int32_t*>(im.pre_moe_act_q8_tile.data()),
                static_cast<const float*>(im.pre_moe_act_q8_scales.data()),
                static_cast<const std::uint32_t*>(im.pre_moe_grp_desc.data()),
                static_cast<const std::int32_t*>(im.pre_moe_grp_tok_ids.data()),
                static_cast<const std::uint32_t*>(im.pre_moe_tile_grp.data()),
                down_base, total_tiles, embd, ffn);
        }
        if (tail_count > 0) {
            q.memcpy(im.pre_moe_tail_meta.data(), tail_meta_h.data(), tail_meta_h.size() * sizeof(std::uint32_t));
            std::uint16_t* act_tail = static_cast<std::uint16_t*>(im.pre_moe_act_f16.data()) +
                                      static_cast<std::size_t>(xmx_rows) * ffn_z;
            float* down_tail = static_cast<float*>(im.pre_moe_down_rows.data()) +
                               static_cast<std::size_t>(wave_row_base + xmx_rows) * embd_z;
            kernel_moe_grouped_tail_gemv_f16(
                static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                static_cast<const std::uint32_t*>(im.pre_moe_grp_desc.data()),
                static_cast<const std::uint32_t*>(im.pre_moe_tail_meta.data()),
                act_tail, down_tail, static_cast<int>(tail_count), embd, ffn);
        }
    };

    // 3) Submit Wave 0 (all Tier 1 VRAM Q4 experts) immediately.
    const double tv0 = im.pre_prof ? subprof_now_ms() : 0.0;
    if (!wave0_vram.empty()) {
        const std::uint64_t arena_base = reinterpret_cast<std::uint64_t>(im.raw_arena->data());
        std::vector<std::uint64_t> w0_addrs(wave0_vram.size());
        for (std::size_t i = 0; i < wave0_vram.size(); ++i) {
            const int ex = buckets[static_cast<std::size_t>(wave0_vram[i])].ex;
            const int slot = L.expert_slot[static_cast<std::size_t>(ex)];
            w0_addrs[i] = arena_base + L.base_off + static_cast<std::uint64_t>(slot) * L.slot_size;
        }
        dispatch_wave(wave0_vram, w0_addrs);
    }

    // 3b) Submit Wave 0 Q3 (VRAM BMG-Q3 experts unpacked on-GPU into pre_moe_stage_dev; zero PCIe DMA).
    if (!wave0_vram_q3.empty()) {
        if (!wave0_vram.empty()) q.wait();
        const int Q3_STAGE_SLOTS = [&]() {
            int v = 32;
            if (const char* e = bm_getenv_cstr("BATTLEMAGE_PREFILL_STAGE_SLOTS")) {
                int p = std::atoi(e);
                if (p >= 4 && p <= 128) v = p;
            }
            return std::min<int>(v, n_exp);
        }();
        const std::size_t stage_bytes = static_cast<std::size_t>(Q3_STAGE_SLOTS) * L.slot_size;
        if (im.pre_moe_stage_dev.size() < stage_bytes) {
            im.pre_moe_stage_dev = Buffer(stage_bytes);
        }
        if (im.pre_moe_q3_offs_dev.size() < static_cast<std::size_t>(Q3_STAGE_SLOTS) * sizeof(std::uint64_t)) {
            im.pre_moe_q3_offs_dev = Buffer(static_cast<std::size_t>(Q3_STAGE_SLOTS) * sizeof(std::uint64_t));
        }
        const std::uint64_t stage_dev_base = reinterpret_cast<std::uint64_t>(im.pre_moe_stage_dev.data());
        for (std::size_t w0 = 0; w0 < wave0_vram_q3.size(); w0 += static_cast<std::size_t>(Q3_STAGE_SLOTS)) {
            const std::size_t wn = std::min<std::size_t>(static_cast<std::size_t>(Q3_STAGE_SLOTS), wave0_vram_q3.size() - w0);
            std::vector<int> w_idxs(wn);
            std::vector<std::uint64_t> w_addrs(wn);
            std::vector<std::uint64_t> q3_offs(wn);
            for (std::size_t si = 0; si < wn; ++si) {
                const int bi = wave0_vram_q3[w0 + si];
                const int ex = buckets[static_cast<std::size_t>(bi)].ex;
                const int q3_sl = L.expert_q3_slot[static_cast<std::size_t>(ex)];
                w_idxs[si] = bi;
                w_addrs[si] = stage_dev_base + si * L.slot_size;
                q3_offs[si] = L.q3_base_off + static_cast<std::uint64_t>(q3_sl) * L.q3_slot_size;
            }
            if (w0 > 0) q.wait();
            q.memcpy(im.pre_moe_q3_offs_dev.data(), q3_offs.data(), wn * sizeof(std::uint64_t)).wait();
            kernel_unpack_bmg_q3_slots_to_q4(
                static_cast<const std::uint8_t*>(im.raw_arena->data()),
                static_cast<const std::uint64_t*>(im.pre_moe_q3_offs_dev.data()),
                static_cast<std::uint8_t*>(im.pre_moe_stage_dev.data()),
                wn,
                L.q3_g_off, L.q3_g_packed_bytes, L.q3_g_scales_bytes,
                L.q3_u_off, L.q3_u_packed_bytes, L.q3_u_scales_bytes,
                L.q3_d_off, L.q3_d_packed_bytes, L.q3_d_scales_bytes,
                L.slot_size,
                L.g_off, L.g_packed_bytes,
                L.u_off, L.u_packed_bytes,
                L.d_off, L.d_packed_bytes);
            dispatch_wave(w_idxs, w_addrs);
        }
        q.wait();
    }

    // 3c) Submit Wave 0 Q2 (VRAM BMG-Q2 experts unpacked on-GPU to Q4 staging).
    if (!wave0_vram_q2.empty()) {
        if (!wave0_vram.empty() || !wave0_vram_q3.empty()) q.wait();
        const int Q2_STAGE_SLOTS = 32;
        const std::size_t stage_bytes = static_cast<std::size_t>(Q2_STAGE_SLOTS) * L.slot_size;
        if (im.pre_moe_stage_dev.size() < stage_bytes) {
            im.pre_moe_stage_dev = Buffer(stage_bytes);
        }
        if (im.pre_moe_q3_offs_dev.size() < static_cast<std::size_t>(Q2_STAGE_SLOTS) * sizeof(std::uint64_t)) {
            im.pre_moe_q3_offs_dev = Buffer(static_cast<std::size_t>(Q2_STAGE_SLOTS) * sizeof(std::uint64_t));
        }
        const std::uint64_t stage_dev_base = reinterpret_cast<std::uint64_t>(im.pre_moe_stage_dev.data());
        for (std::size_t w0 = 0; w0 < wave0_vram_q2.size(); w0 += static_cast<std::size_t>(Q2_STAGE_SLOTS)) {
            const std::size_t wn = std::min<std::size_t>(static_cast<std::size_t>(Q2_STAGE_SLOTS), wave0_vram_q2.size() - w0);
            std::vector<int> w_idxs(wn);
            std::vector<std::uint64_t> w_addrs(wn);
            std::vector<std::uint64_t> q2_offs(wn);
            for (std::size_t si = 0; si < wn; ++si) {
                const int bi = wave0_vram_q2[w0 + si];
                const int ex = buckets[static_cast<std::size_t>(bi)].ex;
                const int q2_sl = L.expert_q2_slot[static_cast<std::size_t>(ex)];
                w_idxs[si] = bi;
                w_addrs[si] = stage_dev_base + si * L.slot_size;
                q2_offs[si] = L.q2_base_off + static_cast<std::uint64_t>(q2_sl) * L.q2_slot_size;
            }
            if (w0 > 0) q.wait();
            q.memcpy(im.pre_moe_q3_offs_dev.data(), q2_offs.data(), wn * sizeof(std::uint64_t)).wait();
            kernel_unpack_bmg_q2_slots_to_q4(
                static_cast<const std::uint8_t*>(im.raw_arena->data()),
                static_cast<const std::uint64_t*>(im.pre_moe_q3_offs_dev.data()),
                static_cast<std::uint8_t*>(im.pre_moe_stage_dev.data()),
                wn,
                L.q2_g_off, L.q2_g_packed_bytes, L.q2_g_scales_bytes,
                L.q2_u_off, L.q2_u_packed_bytes, L.q2_u_scales_bytes,
                L.q2_d_off, L.q2_d_packed_bytes, L.q2_d_scales_bytes,
                L.slot_size,
                L.g_off, L.g_packed_bytes,
                L.u_off, L.u_packed_bytes,
                L.d_off, L.d_packed_bytes);
            dispatch_wave(w_idxs, w_addrs);
        }
        q.wait();
    }

    // 4) Process non-VRAM experts (Tiers 2/3/4) in staged waves of up to STAGE_SLOTS.
    const double tnv0 = im.pre_prof ? subprof_now_ms() : 0.0;
    if (!non_vram.empty()) {
        const int STAGE_SLOTS = [&]() {
            int v = 32;
            if (const char* e = bm_getenv_cstr("BATTLEMAGE_PREFILL_STAGE_SLOTS")) {
                int p = std::atoi(e);
                if (p >= 4 && p <= 128) v = p;
            }
            return std::min<int>(v, n_exp);
        }();
        const bool q2_mode = im.spill_is_q2;
        const std::size_t stg_sz = q2_mode ? L.q2_slot_size : L.slot_size;
        const std::size_t stage_bytes = static_cast<std::size_t>(STAGE_SLOTS) * stg_sz;
        im.pre_moe_stage_host[0].ensure(stage_bytes);
        im.pre_moe_stage_host[1].ensure(stage_bytes);
        Buffer& q2_upload_dev = im.pre_moe_stage_dev_b;
        if (q2_upload_dev.size() < stage_bytes) {
            q2_upload_dev = Buffer(stage_bytes);
        }
        const std::size_t q4_stage_bytes = static_cast<std::size_t>(STAGE_SLOTS) * L.slot_size;
        if (im.pre_moe_stage_dev.size() < q4_stage_bytes) {
            im.pre_moe_stage_dev = Buffer(q4_stage_bytes);
        }
        if (im.pre_moe_q3_offs_dev.size() < static_cast<std::size_t>(STAGE_SLOTS) * sizeof(std::uint64_t)) {
            im.pre_moe_q3_offs_dev = Buffer(static_cast<std::size_t>(STAGE_SLOTS) * sizeof(std::uint64_t));
        }
        const std::uint64_t q4_stage_base = reinterpret_cast<std::uint64_t>(im.pre_moe_stage_dev.data());
        const std::uint64_t q2_upload_base = reinterpret_cast<std::uint64_t>(q2_upload_dev.data());
        if (!im.pool) im.pool = std::make_unique<ExpertPool>(std::max(1u, std::thread::hardware_concurrency()));

        std::atomic<int> wave_failed{0};
        sycl::event h2d_ev;
        bool has_h2d_ev = false;
        int cur_parity = 0;
        int pending_parity = 0;
        // Deferred spillover inserts + promotions from previous wave (executed after q.wait()
        // so direct Tier-2 DMA reads from previous pinned spillover slots have finished).
        struct DeferredSpill { int il; int ex; std::size_t si; };
        std::vector<std::size_t> pending_spill_slots;
        std::vector<std::size_t> pending_ws;
        std::vector<int> pending_il;
        for (std::size_t w0 = 0; w0 < non_vram.size(); w0 += static_cast<std::size_t>(STAGE_SLOTS)) {
            const int parity = cur_parity;
            cur_parity ^= 1;
            std::uint8_t* stage_host = im.pre_moe_stage_host[parity].data();
            const std::size_t wn = std::min<std::size_t>(static_cast<std::size_t>(STAGE_SLOTS), non_vram.size() - w0);
            std::vector<int> w_idxs(wn);
            std::vector<std::uint64_t> w_addrs(wn);
            std::vector<std::uint64_t> q2_offs(wn);
            std::vector<std::size_t> t4_slots;
            std::vector<std::size_t> host_slots; // slots filled in pre_moe_stage_host[parity] (T3/T4)
            std::vector<std::pair<std::size_t, const std::uint8_t*>> t2_direct; // direct pinned spillover DMA
            t4_slots.reserve(wn);
            host_slots.reserve(wn);
            t2_direct.reserve(wn);

            // Ensure previous wave's H2D DMA from stage_host has completed before reusing stage_host.
            if (has_h2d_ev) {
                const double tw_h0 = im.pre_prof ? subprof_now_ms() : 0.0;
                h2d_ev.wait();
                if (im.pre_prof) im.pre_prof_moe_h2d_wait_ms += subprof_now_ms() - tw_h0;
                has_h2d_ev = false;
            }

            // Fill staging host buffer (overlapped with previous wave on GPU!).
            for (std::size_t si = 0; si < wn; ++si) {
                const int bi = non_vram[w0 + si];
                const auto& b = buckets[static_cast<std::size_t>(bi)];
                std::uint8_t* dst = stage_host + si * stg_sz;
                w_idxs[si] = bi;
                w_addrs[si] = q2_mode ? (q4_stage_base + si * L.slot_size)
                                      : (q2_upload_base + si * L.slot_size);
                q2_offs[si] = q2_mode ? (q2_upload_base + si * L.q2_slot_size)
                                      : (q2_upload_base + si * L.slot_size);
                const double ts0 = im.pre_prof ? subprof_now_ms() : 0.0;
                if (b.tier == 2) {
                    std::uint8_t* sp = im.spill_find(il, b.ex);
                    if (sp) {
                        // Copy-free Tier 2: DMA directly from pinned spillover pool into staging.
                        t2_direct.emplace_back(si, sp);
                        if (im.pre_prof) { im.pre_prof_nv_t2_ms += subprof_now_ms() - ts0; ++im.pre_prof_nv_t2_n; }
                    } else if (q2_mode ? (im.exp_q2_disk_open && im.has_q2_expert_on_disk(il, b.ex) &&
                                          im.read_q2_expert_from_disk(il, b.ex, dst, L.q2_slot_size))
                                       : (im.exp_disk_open && im.has_expert_on_disk(il, b.ex) &&
                                          im.read_expert_from_disk(il, b.ex, dst, L.slot_size))) {
                        host_slots.push_back(si);
                        if (im.pre_prof) { im.pre_prof_nv_t3_ms += subprof_now_ms() - ts0; ++im.pre_prof_nv_t3_n; }
                    } else {
                        t4_slots.push_back(si);
                    }
                } else if (b.tier == 3) {
                    const bool ok = q2_mode
                        ? im.read_q2_expert_from_disk(il, b.ex, dst, L.q2_slot_size)
                        : im.read_expert_from_disk(il, b.ex, dst, L.slot_size);
                    if (!ok) {
                        t4_slots.push_back(si);
                    } else {
                        host_slots.push_back(si);
                        if (im.pre_prof) {
                            im.pre_prof_nv_t3_ms += subprof_now_ms() - ts0; ++im.pre_prof_nv_t3_n;
                        }
                    }
                } else {
                    t4_slots.push_back(si);
                }
            }
            if (!t4_slots.empty()) {
                const double tt4 = im.pre_prof ? subprof_now_ms() : 0.0;
                wave_failed.store(0);
                im.pool->parallel_for(t4_slots.size(), [&](std::size_t ti) {
                    const std::size_t si = t4_slots[ti];
                    const int ex = buckets[static_cast<std::size_t>(w_idxs[si])].ex;
                    std::uint8_t* dst = stage_host + si * stg_sz;
                    if (!im.transcode_expert_host(il, ex, dst, false)) {
                        wave_failed.store(1);
                    }
                });
                if (im.pre_prof) { im.pre_prof_nv_t4_ms += subprof_now_ms() - tt4; im.pre_prof_nv_t4_n += t4_slots.size(); }
                if (wave_failed.load() != 0) return false;
                for (std::size_t si : t4_slots) host_slots.push_back(si);
            }
            // Wait for previous wave (Wave 0 or previous staged wave) before overwriting descriptors/stage_dev.
            const double tw0 = im.pre_prof ? subprof_now_ms() : 0.0;
            q.wait();
            const double td0 = im.pre_prof ? subprof_now_ms() : 0.0;
            if (im.pre_prof) im.pre_prof_nv_wait_ms += td0 - tw0;

            // Flush deferred spillover inserts + promotions from previous wave (from pending_parity buffer).
            for (std::size_t k = 0; k < pending_spill_slots.size(); ++k) {
                const std::size_t ssi = pending_spill_slots[k];
                const int sil = pending_il[k];
                const auto& pb = buckets[static_cast<std::size_t>(pending_ws[k])];
                const std::uint8_t* src = im.pre_moe_stage_host[pending_parity].data() + ssi * stg_sz;
                if (pb.tier == 4 && (q2_mode ? im.exp_q2_disk_open : im.exp_disk_open)) {
                    const double wb0 = im.pre_prof ? subprof_now_ms() : 0.0;
                    im.append_expert_to_disk_async(sil, pb.ex, src, stg_sz);
                    if (im.pre_prof) { im.pre_prof_disk_wb_ms += subprof_now_ms() - wb0; ++im.pre_prof_disk_wb_n; }
                }
                if (im.spill_n_slots > 0) {
                    im.spill_insert(sil, pb.ex, src, stg_sz);
                }
                if (arena_ok && im.promo_pending.load() < 64) {
                    im.enqueue_promotion(sil, pb.ex, urow[pb.ex]);
                }
            }
            pending_spill_slots.clear();
            pending_ws.clear();
            pending_il.clear();
            if (im.pre_prof) im.pre_prof_nv_spill_ms += subprof_now_ms() - td0;

            // Issue H2D DMAs into staging: direct pinned->dev for Tier 2, host->dev for T3/T4.
            const double tdma0 = im.pre_prof ? subprof_now_ms() : 0.0;
            auto* stage_dev_bytes = static_cast<std::uint8_t*>(q2_upload_dev.data());
            for (const auto& pr : t2_direct) {
                q.memcpy(stage_dev_bytes + pr.first * stg_sz, pr.second, stg_sz);
            }
            for (std::size_t si : host_slots) {
                h2d_ev = q.memcpy(stage_dev_bytes + si * stg_sz,
                                  stage_host + si * stg_sz, stg_sz);
                has_h2d_ev = true;
            }
            if (q2_mode && wn > 0) {
                q.wait();
                // Zero unused Q2 slots and unpack all wn slots -> Q4 staging at pre_moe_stage_dev.
                for (std::size_t si = 0; si < wn; ++si) {
                    const bool filled = (std::find_if(t2_direct.begin(), t2_direct.end(),
                        [&](const auto& pr) { return pr.first == si; }) != t2_direct.end()) ||
                        (std::find(host_slots.begin(), host_slots.end(), si) != host_slots.end());
                    if (!filled) {
                        q.memset(stage_dev_bytes + si * L.q2_slot_size, 0, L.q2_slot_size);
                    }
                }
                std::vector<std::uint64_t> local_offs(wn);
                for (std::size_t si = 0; si < wn; ++si) local_offs[si] = si * L.q2_slot_size;
                q.memcpy(im.pre_moe_q3_offs_dev.data(), local_offs.data(), wn * sizeof(std::uint64_t)).wait();
                kernel_unpack_bmg_q2_slots_to_q4(
                    static_cast<const std::uint8_t*>(q2_upload_dev.data()),
                    static_cast<const std::uint64_t*>(im.pre_moe_q3_offs_dev.data()),
                    static_cast<std::uint8_t*>(im.pre_moe_stage_dev.data()),
                    wn,
                    L.q2_g_off, L.q2_g_packed_bytes, L.q2_g_scales_bytes,
                    L.q2_u_off, L.q2_u_packed_bytes, L.q2_u_scales_bytes,
                    L.q2_d_off, L.q2_d_packed_bytes, L.q2_d_scales_bytes,
                    L.slot_size,
                    L.g_off, L.g_packed_bytes,
                    L.u_off, L.u_packed_bytes,
                    L.d_off, L.d_packed_bytes);
            }
            dispatch_wave(w_idxs, w_addrs);
            if (im.pre_prof) { im.pre_prof_nv_disp_ms += subprof_now_ms() - tdma0; ++im.pre_prof_nv_waves; }

            // Queue spill inserts/promotions for this wave to run after next q.wait().
            pending_parity = parity;
            for (std::size_t si = 0; si < wn; ++si) {
                const auto& b = buckets[static_cast<std::size_t>(w_idxs[si])];
                if (b.tier >= 3) {
                    pending_spill_slots.push_back(si);
                    pending_ws.push_back(w0 + si);
                    pending_il.push_back(il);
                }
            }
        }
        if (has_h2d_ev) {
            const double tw_h0 = im.pre_prof ? subprof_now_ms() : 0.0;
            h2d_ev.wait();
            if (im.pre_prof) im.pre_prof_moe_h2d_wait_ms += subprof_now_ms() - tw_h0;
        }
        // Flush pending spill inserts/promotions for the final wave.
        if (!pending_spill_slots.empty()) {
            q.wait();
            const double tsp0 = im.pre_prof ? subprof_now_ms() : 0.0;
            for (std::size_t k = 0; k < pending_spill_slots.size(); ++k) {
                const std::size_t ssi = pending_spill_slots[k];
                const int sil = pending_il[k];
                const auto& pb = buckets[static_cast<std::size_t>(pending_ws[k])];
                const std::uint8_t* src = im.pre_moe_stage_host[pending_parity].data() + ssi * stg_sz;
                if (pb.tier == 4 && (q2_mode ? im.exp_q2_disk_open : im.exp_disk_open)) {
                    im.append_expert_to_disk_async(sil, pb.ex, src, stg_sz);
                }
                if (im.spill_n_slots > 0) {
                    im.spill_insert(sil, pb.ex, src, stg_sz);
                }
                if (arena_ok && im.promo_pending.load() < 64) {
                    im.enqueue_promotion(sil, pb.ex, urow[pb.ex]);
                }
            }
            if (im.pre_prof) im.pre_prof_nv_spill_ms += subprof_now_ms() - tsp0;
        }
    }

    if (im.pre_prof) {
        q.wait();
        const double t_end = subprof_now_ms();
        if (non_vram.empty()) im.pre_prof_moe_vram_ms += t_end - tv0;
        else { im.pre_prof_moe_vram_ms += tnv0 - tv0; im.pre_prof_moe_nonvram_ms += t_end - tnv0; }
    }

    const double t_epi0 = im.pre_prof ? subprof_now_ms() : 0.0;
    q.memcpy(im.pre_moe_tok_slot_rows.data(), tok_slot_rows_h.data(), sel_n * sizeof(std::int32_t));
    kernel_moe_down_reduce_f32(static_cast<const float*>(im.pre_moe_down_rows.data()),
                               static_cast<const std::int32_t*>(im.pre_moe_tok_slot_rows.data()),
                               static_cast<const float*>(im.pre_moe_sel_w.data()),
                               static_cast<float*>(im.pre_moe_out.data()),
                               M, n_used, embd);
    kernel_moe_chunk_combine_hc_f32(static_cast<const float*>(im.pre_moe_out.data()),
                                    static_cast<const float*>(im.pre_moe_sh_down.data()),
                                    static_cast<const float*>(im.pre_moe_share.data()),
                                    static_cast<const float*>(im.pre_inject.data()),
                                    static_cast<float*>(im.pre_hc_res_dev.data()),
                                    M, hc, embd);
    if (im.pre_prof) {
        q.wait();
        const double t_epi_end = subprof_now_ms();
        im.pre_prof_moe_epilogue_ms += t_epi_end - t_epi0;
        im.pre_prof_moe_ms += t_epi_end - t_prof0;
    }
    if (im.df_gpu.ready && !im.pre_res_slice_base && il == im.n_layers - 1) {
        // Chunk-major prefill: all n_layers have accumulated tap sums into df_fc_acc_dev for this chunk.
        // Ingest M rows at im.pre_pos0 now, so either prefill_only or full prefill gets context KV.
        const std::size_t need = static_cast<std::size_t>(M) * static_cast<std::size_t>(im.df_gpu.hidden);
        im.df_ingest_fc_rows(static_cast<const float*>(im.df_gpu.df_fc_acc_dev.data()),
                             static_cast<int>(im.pre_pos0), M, nullptr);
        kernel_zero_f32(static_cast<float*>(im.df_gpu.df_fc_acc_dev.data()), need);
    }
    return true;
}

bool Qwen4GpuBackend::prefill_chunk_end(int M, int hc, int embd, int hc_lr,
                                        float eps, int vocab, std::vector<float>& last_logits) {
    Impl& im = *impl_;
    if (M <= 0 || M != im.pre_M) return false;
    if (!im.pre_hc_res_dev.data() || !im.hc_res_dev.data()) return false;
    const double t_prof0 = im.pre_prof ? subprof_now_ms() : 0.0;
    const std::size_t sz_f32 = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd) * sizeof(float);
    const char* src = static_cast<const char*>(im.pre_hc_res_dev.data()) +
                      static_cast<std::size_t>(M - 1) * sz_f32;
    auto& q = get_sycl_queue();
    q.memcpy(im.hc_res_dev.data(), src, sz_f32);
    if (im.pre_prof) { q.wait(); im.pre_prof_end_ms += subprof_now_ms() - t_prof0; }
    (void)hc_lr; (void)eps; (void)vocab;
    last_logits.clear();
    return true;
}



bool Qwen4GpuBackend::prefill_full_begin(const std::vector<std::int32_t>& tokens, std::int64_t pos0,
                                         int N, int hc, int embd) {
    Impl& im = *impl_;
    if (!im.prefill_enabled || N <= 0 || tokens.size() != static_cast<std::size_t>(N) ||
        hc <= 0 || embd <= 0) return false;
    const double t_prof0 = im.pre_prof ? subprof_now_ms() : 0.0;
    im.pre_full_N = N;
    im.pre_full_pos0 = pos0;
    im.pre_M = N;
    im.pre_pos0 = pos0;
    im.pre_res_slice_base = nullptr;
    im.spill_layer_major = false;
    im.ensure_hc_buffers(hc, embd, 0, 0);
    const std::size_t Nz = static_cast<std::size_t>(N);
    const std::size_t ec = static_cast<std::size_t>(embd);
    const std::size_t hcc = static_cast<std::size_t>(hc);
    if (im.pre_hc_res_dev.size() < Nz * hcc * ec * sizeof(float)) {
        get_sycl_queue().wait();
        im.pre_hc_res_dev = Buffer(); // release old before allocating full-prompt residual
        im.pre_hc_res_dev = Buffer(Nz * hcc * ec * sizeof(float));
    }
    if (im.df_gpu.ready) {
        const std::size_t need = static_cast<std::size_t>(im.pre_full_N) * static_cast<std::size_t>(im.df_gpu.hidden);
        if (im.df_gpu.df_fc_acc_dev.size() < need * sizeof(float)) {
            get_sycl_queue().wait();
            im.df_gpu.df_fc_acc_dev = Buffer(need * sizeof(float));
        }
        kernel_zero_f32(static_cast<float*>(im.df_gpu.df_fc_acc_dev.data()), need);
    }
    if (im.pre_prof) im.pre_prof_emb_alloc_ms += subprof_now_ms() - t_prof0;
    im.spill_evict_before_layer = -1; // reset before new prompt; per-layer set in prefill_full_layer_moe
    im.spill_layer_major = true;
    const auto& cfg = im.model->qwen4_config();
    if (im.pre_full_sel_ids_h.capacity() < Nz * static_cast<std::size_t>(std::max<int>(1, static_cast<int>(cfg.n_expert_used)))) {
        im.pre_full_sel_ids_h.ensure(Nz * static_cast<std::size_t>(std::max<int>(1, static_cast<int>(cfg.n_expert_used))));
    }
    if (!im.pool) im.pool = std::make_unique<ExpertPool>(std::max(1u, std::thread::hardware_concurrency()));
    auto& q = get_sycl_queue();
    // Parallel per-token embedding gather (same path as v0.9.7 chunk-major prefill).
    // Avoids hash-map/dedup overhead on repeated-vocab prompts; 512-token staging keeps VRAM flat.
    const int SUB = 512;
    for (int t0 = 0; t0 < N; t0 += SUB) {
        const int m = std::min(SUB, N - t0);
        const std::size_t mc = static_cast<std::size_t>(m);
        im.pre_emb_host.ensure(mc * ec);
        if (im.pre_emb_f32.size() < mc * ec * sizeof(float)) im.pre_emb_f32 = Buffer(mc * ec * sizeof(float));
        const double tg0 = im.pre_prof ? subprof_now_ms() : 0.0;
        std::atomic<int> failed{0};
        auto gather_one = [&](std::size_t t) {
            std::vector<float> row_f;
            const std::size_t ti = static_cast<std::size_t>(t0) + t;
            if (!im.model->load_tensor_f32_rows("token_embd.weight",
                    static_cast<std::uint64_t>(tokens[ti]), 1, row_f) || row_f.size() < ec) {
                failed.store(1);
                return;
            }
            std::memcpy(im.pre_emb_host.data() + t * ec, row_f.data(), ec * sizeof(float));
        };
        if (mc >= 16) im.pool->parallel_for(mc, gather_one);
        else for (std::size_t t = 0; t < mc; ++t) gather_one(t);
        if (failed.load() != 0) return false;
        const double tg1 = im.pre_prof ? subprof_now_ms() : 0.0;
        if (im.pre_prof) im.pre_prof_emb_gather_ms += tg1 - tg0;
        q.memcpy(im.pre_emb_f32.data(), im.pre_emb_host.data(), mc * ec * sizeof(float)).wait();
        const double tg2 = im.pre_prof ? subprof_now_ms() : 0.0;
        if (im.pre_prof) im.pre_prof_emb_h2d_ms += tg2 - tg1;
        kernel_hc_broadcast_batch_f32(static_cast<const float*>(im.pre_emb_f32.data()),
                                      static_cast<float*>(im.pre_hc_res_dev.data()) +
                                          static_cast<std::size_t>(t0) * hcc * ec,
                                      m, hc, embd);
        if (im.pre_prof) { q.wait(); im.pre_prof_emb_kern_ms += subprof_now_ms() - tg2; im.pre_prof_emb_bcast_ms += subprof_now_ms() - tg1; }
    }
    if (im.pre_prof) {
        q.wait();
        im.pre_prof_emb_ms += subprof_now_ms() - t_prof0;
        im.pre_prof_tokens += Nz;
        ++im.pre_prof_chunks;
    }
    return true;
}

bool Qwen4GpuBackend::prefill_full_set_slice(int t0, int M, int hc, int embd) {
    Impl& im = *impl_;
    if (!im.pre_hc_res_dev.data() || t0 < 0 || M <= 0 || t0 + M > im.pre_full_N) return false;
    im.pre_M = M;
    im.pre_pos0 = im.pre_full_pos0 + t0;
    im.pre_res_slice_base = static_cast<float*>(im.pre_hc_res_dev.data()) +
        static_cast<std::size_t>(t0) * static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd);
    return true;
}

bool Qwen4GpuBackend::prefill_full_layer_moe(int il, int N, const float* hc_ffn_norm,
                                             float /*lam*/, int /*prot*/) {
    Impl& im = *impl_;
    const double t_prof0 = im.pre_prof ? subprof_now_ms() : 0.0;
    const auto& cfg = im.model->qwen4_config();
    const int hc = static_cast<int>(cfg.hc_count);
    const int embd = static_cast<int>(cfg.embd_dim);
    const int hc_lr = static_cast<int>(cfg.hc_low_rank);
    const std::size_t Nz = static_cast<std::size_t>(N);
    const std::size_t embd_z = static_cast<std::size_t>(embd);
    const std::size_t fsh_z = static_cast<std::size_t>(cfg.ffn_shexp_dim);
    const std::size_t ffn_z = static_cast<std::size_t>(cfg.ffn_exp_dim);
    const int ffn = static_cast<int>(ffn_z);
    const int n_exp = static_cast<int>(cfg.n_expert);
    const int n_used = static_cast<int>(cfg.n_expert_used);
    if (N <= 0 || N != im.pre_full_N) return false;
    const Impl::MoeStatic* ms = im.resolve_moe_static(il, embd_z);
    if (!ms) return false;
    const Impl::LayerSlots& L = im.layer_slots[static_cast<std::size_t>(il)];
    const bool arena_ok = ((L.n_slots > 0 || L.n_q3_slots > 0 || L.n_q2_slots > 0) && im.raw_arena != nullptr);
    float* const res_full = static_cast<float*>(im.pre_hc_res_dev.data());
    const std::size_t sel_all = Nz * static_cast<std::size_t>(n_used);
    if (im.pre_full_mixed_f16.size() < Nz * embd_z * sizeof(std::uint16_t)) {
        im.pre_full_mixed_f16 = Buffer(Nz * embd_z * sizeof(std::uint16_t));
    }
    if (im.pre_full_out.size() < Nz * embd_z * sizeof(float)) {
        im.pre_full_out = Buffer(Nz * embd_z * sizeof(float));
    }
    if (im.pre_full_inject.size() < Nz * static_cast<std::size_t>(hc) * sizeof(float)) {
        im.pre_full_inject = Buffer(Nz * static_cast<std::size_t>(hc) * sizeof(float));
    }
    if (im.pre_full_sel_w.size() < sel_all * sizeof(float)) {
        im.pre_full_sel_w = Buffer(sel_all * sizeof(float));
    }
    im.pre_full_sel_ids_h.ensure(sel_all);
    im.pre_full_sel_w_h.ensure(sel_all);

    auto& q = get_sycl_queue();
    // ---- Pass 1: per-slice HC mix, router, shared expert -> full buffers ----
    const double thc0 = im.pre_prof ? subprof_now_ms() : 0.0;
    for (int t0 = 0; t0 < N; t0 += 512) {
        const int m = std::min(512, N - t0);
        const std::size_t mc = static_cast<std::size_t>(m);
        const double ts_hc0 = im.pre_prof ? subprof_now_ms() : 0.0;
        im.pre_M = m;
        im.pre_res_slice_base = res_full +
            static_cast<std::size_t>(t0) * static_cast<std::size_t>(hc) * embd_z;
        im.prefill_hc_mix_chunk("blk." + std::to_string(il) + ".hc_ffn_", hc_ffn_norm,
                                m, hc, embd, hc_lr, true, cfg.rms_eps, nullptr);
        if (im.pre_prof) {
            q.wait();
            im.pre_prof_moe_hc_ms += subprof_now_ms() - ts_hc0;
        }
        const double ts_rt0 = im.pre_prof ? subprof_now_ms() : 0.0;
        const std::size_t m_sel = mc * static_cast<std::size_t>(n_used);
        if (im.pre_moe_router.size() < mc * static_cast<std::size_t>(n_exp) * sizeof(float)) {
            im.pre_moe_router = Buffer(mc * static_cast<std::size_t>(n_exp) * sizeof(float));
        }
        if (im.pre_moe_sel_ids.size() < m_sel * sizeof(std::uint32_t)) {
            im.pre_moe_sel_ids = Buffer(m_sel * sizeof(std::uint32_t));
        }
        if (im.pre_moe_sel_w.size() < m_sel * sizeof(float)) {
            im.pre_moe_sel_w = Buffer(m_sel * sizeof(float));
        }
        q.memcpy(static_cast<float*>(im.pre_full_inject.data()) +
                     static_cast<std::size_t>(t0) * static_cast<std::size_t>(hc),
                 im.pre_inject.data(), mc * static_cast<std::size_t>(hc) * sizeof(float));
        q.memcpy(static_cast<std::uint16_t*>(im.pre_full_mixed_f16.data()) +
                     static_cast<std::size_t>(t0) * embd_z,
                 im.pre_hc_mixed_f16.data(), mc * embd_z * sizeof(std::uint16_t));
        kernel_linear_q4_w4a8_f16_f32(static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                                      static_cast<const std::uint32_t*>(ms->router->packed.data()),
                                      static_cast<const std::uint16_t*>(ms->router->scales.data()),
                                      static_cast<float*>(im.pre_moe_router.data()),
                                      mc, ms->router->cols, ms->router->rows);
        kernel_moe_router_batch_f32(static_cast<const float*>(im.pre_moe_router.data()),
                                    nullptr, 0.0f, n_used,
                                    static_cast<std::uint32_t*>(im.pre_moe_sel_ids.data()),
                                    static_cast<float*>(im.pre_moe_sel_w.data()),
                                    m, n_exp, n_used);
        q.memcpy(im.pre_full_sel_ids_h.data() +
                     static_cast<std::size_t>(t0) * static_cast<std::size_t>(n_used),
                 im.pre_moe_sel_ids.data(), m_sel * sizeof(std::uint32_t));
        q.memcpy(im.pre_full_sel_w_h.data() +
                     static_cast<std::size_t>(t0) * static_cast<std::size_t>(n_used),
                 im.pre_moe_sel_w.data(), m_sel * sizeof(float));
        q.memcpy(static_cast<float*>(im.pre_full_sel_w.data()) +
                     static_cast<std::size_t>(t0) * static_cast<std::size_t>(n_used),
                 im.pre_moe_sel_w.data(), m_sel * sizeof(float));
        if (im.pre_moe_sh_gate.size() < mc * fsh_z * sizeof(float)) im.pre_moe_sh_gate = Buffer(mc * fsh_z * sizeof(float));
        if (im.pre_moe_sh_up.size() < mc * fsh_z * sizeof(float)) im.pre_moe_sh_up = Buffer(mc * fsh_z * sizeof(float));
        if (im.pre_moe_sh_act_f16.size() < mc * fsh_z * sizeof(std::uint16_t)) im.pre_moe_sh_act_f16 = Buffer(mc * fsh_z * sizeof(std::uint16_t));
        if (im.pre_moe_sh_down.size() < mc * embd_z * sizeof(float)) im.pre_moe_sh_down = Buffer(mc * embd_z * sizeof(float));
        if (im.pre_moe_share.size() < mc * sizeof(float)) im.pre_moe_share = Buffer(mc * sizeof(float));
        kernel_linear_q4_w4a8_f16_f32(static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                                      static_cast<const std::uint32_t*>(ms->sh_gate->packed.data()),
                                      static_cast<const std::uint16_t*>(ms->sh_gate->scales.data()),
                                      static_cast<float*>(im.pre_moe_sh_gate.data()),
                                      mc, ms->sh_gate->cols, ms->sh_gate->rows);
        kernel_linear_q4_w4a8_f16_f32(static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                                      static_cast<const std::uint32_t*>(ms->sh_up->packed.data()),
                                      static_cast<const std::uint16_t*>(ms->sh_up->scales.data()),
                                      static_cast<float*>(im.pre_moe_sh_up.data()),
                                      mc, ms->sh_up->cols, ms->sh_up->rows);
        kernel_swiglu_f32_to_f16(static_cast<const float*>(im.pre_moe_sh_gate.data()),
                                 static_cast<const float*>(im.pre_moe_sh_up.data()),
                                 static_cast<std::uint16_t*>(im.pre_moe_sh_act_f16.data()), mc * fsh_z);
        kernel_linear_q4_w4a8_f16_f32(static_cast<const std::uint16_t*>(im.pre_moe_sh_act_f16.data()),
                                      static_cast<const std::uint32_t*>(ms->sh_down->packed.data()),
                                      static_cast<const std::uint16_t*>(ms->sh_down->scales.data()),
                                      static_cast<float*>(im.pre_moe_sh_down.data()),
                                      mc, ms->sh_down->cols, ms->sh_down->rows);
        const float* share_ptr = nullptr;
        if (ms->gate_inp_shexp_dev) {
            kernel_moe_shexp_share_batch_f32(static_cast<const float*>(im.pre_hc_mixed_f32.data()),
                                             static_cast<const float*>(ms->gate_inp_shexp_dev->data()),
                                             static_cast<float*>(im.pre_moe_share.data()), m, embd);
            share_ptr = static_cast<const float*>(im.pre_moe_share.data());
        }
        kernel_moe_shexp_init_out_f32(share_ptr,
                                      static_cast<const float*>(im.pre_moe_sh_down.data()),
                                      static_cast<float*>(im.pre_full_out.data()) +
                                          static_cast<std::size_t>(t0) * embd_z,
                                      m, embd);
        if (im.pre_prof) {
            q.wait();
            im.pre_prof_moe_router_ms += subprof_now_ms() - ts_rt0;
        }
    }
    if (!im.pre_prof) q.wait();
    (void)thc0;

    im.poll_promotions();
    im.flush_slot_table_if_dirty();
    ++im.spill_seq_counter;
    im.spill_evict_before_layer = il;

    // ---- v1.1 Phase 1 v3: Fused BM=32 x BN=32 on-the-fly EXL3->XMX prefill (zero w_f16 buffer) ----
    static const bool exl3_fused32_on = []() {
        const char* e = bm_getenv_cstr("BATTLEMAGE_EXL3_PREF_FUSED32");
        return !e || e[0] != '0';
    }();
    if (im.exl3_active && im.exl3_wpack_active && exl3_fused32_on) {
        const double t_b0 = im.pre_prof ? subprof_now_ms() : 0.0;
        static const int forced_batch_rows = []() {
            const char* e = bm_getenv_cstr("BATTLEMAGE_EXL3_PREF_BATCH_ROWS");
            if (e && *e) {
                const int v = std::atoi(e);
                if (v >= 256) return v;
            }
            return 0;
        }();
        const std::size_t max_batch_rows = (forced_batch_rows > 0)
            ? static_cast<std::size_t>(forced_batch_rows)
            : ((N <= 2048) ? 2048u : 8192u);
        static const bool strip_prof = []() {
            const char* e = bm_getenv_cstr("BATTLEMAGE_EXL3_STRIP_PROF");
            return e && e[0] == '1';
        }();
        const double t_h2d0 = strip_prof ? subprof_now_ms() : 0.0;
        std::vector<std::vector<std::pair<int, int>>> refs(static_cast<std::size_t>(n_exp));
        const std::uint32_t* sel_ids_e = im.pre_full_sel_ids_h.data();
        for (int t = 0; t < N; ++t) {
            for (int k = 0; k < n_used; ++k) {
                const int e = static_cast<int>(
                    sel_ids_e[static_cast<std::size_t>(t) * static_cast<std::size_t>(n_used) + static_cast<std::size_t>(k)]);
                if (e >= 0 && e < n_exp) refs[static_cast<std::size_t>(e)].emplace_back(t, k);
            }
        }
        struct PBlock { std::uint32_t ex, row0, cnt, pad; };
        struct MacroBatch { std::size_t row_off, row_n, blk_off, blk_n; };
        std::vector<MacroBatch> batches;
        std::vector<PBlock> all_blocks;
        std::vector<std::int32_t> all_rtok, all_rex, tok_slot_rows_h(sel_all, -1);
        all_blocks.reserve(sel_all / 16u + static_cast<std::size_t>(n_exp));
        all_rtok.reserve(sel_all);
        all_rex.reserve(sel_all);

        std::size_t global_row_cur = 0;
        std::size_t max_work_rows = 0;
        MacroBatch cur{0u, 0u, 0u, 0u};
        auto flush_batch = [&]() {
            if (cur.row_n > 0u) {
                if (cur.row_n > max_work_rows) max_work_rows = cur.row_n;
                batches.push_back(cur);
            }
            cur = MacroBatch{global_row_cur, 0u, all_blocks.size(), 0u};
        };

        for (int e = 0; e < n_exp; ++e) {
            const auto& r = refs[static_cast<std::size_t>(e)];
            if (r.empty()) continue;
            // Keep all tiles of an expert together in the same batch unless the expert alone exceeds max_batch_rows.
            if (cur.row_n > 0u && cur.row_n + r.size() > max_batch_rows) {
                flush_batch();
            }
            std::size_t pos = 0;
            while (pos < r.size()) {
                const std::size_t avail = (cur.row_n < max_batch_rows) ? (max_batch_rows - cur.row_n) : max_batch_rows;
                const std::size_t take = std::min(r.size() - pos, avail);
                const std::size_t local_start = cur.row_n;
                for (std::size_t i = 0; i < take; ++i) {
                    const auto& tk = r[pos + i];
                    tok_slot_rows_h[static_cast<std::size_t>(tk.first) * static_cast<std::size_t>(n_used) +
                                    static_cast<std::size_t>(tk.second)] = static_cast<std::int32_t>(global_row_cur);
                    all_rtok.push_back(tk.first);
                    all_rex.push_back(e);
                    ++global_row_cur;
                }
                for (std::size_t off = 0; off < take; off += 32u) {
                    all_blocks.push_back(PBlock{static_cast<std::uint32_t>(e),
                                                static_cast<std::uint32_t>(local_start + off),
                                                static_cast<std::uint32_t>(std::min<std::size_t>(32u, take - off)),
                                                0u});
                    ++cur.blk_n;
                }
                cur.row_n += take;
                pos += take;
                if (pos < r.size()) flush_batch();
            }
        }
        flush_batch();

        const std::size_t total_rows = global_row_cur;
        auto grow_buf = [](Buffer& b, std::size_t need) {
            if (b.size() < need) b = Buffer(need);
        };
        if (total_rows > 0) {
            grow_buf(im.exl3_strip_d_all_f16_, total_rows * embd_z * sizeof(std::uint16_t));
            grow_buf(im.exl3_strip_tok_slot_rows_, sel_all * sizeof(std::int32_t));
            grow_buf(im.exl3_pref_row_tok_, total_rows * sizeof(std::int32_t));
            grow_buf(im.exl3_pref_row_ex_, total_rows * sizeof(std::int32_t));
            grow_buf(im.exl3_pref_blocks_, all_blocks.size() * sizeof(PBlock));
            grow_buf(im.exl3_pref_xrot_g_, max_work_rows * embd_z * sizeof(std::uint16_t));
            grow_buf(im.exl3_pref_xrot_u_, max_work_rows * embd_z * sizeof(std::uint16_t));
            grow_buf(im.exl3_pref_yg_, max_work_rows * ffn_z * sizeof(float));
            grow_buf(im.exl3_pref_yu_, max_work_rows * ffn_z * sizeof(float));
            grow_buf(im.exl3_pref_ard_, max_work_rows * ffn_z * sizeof(std::uint16_t));
            grow_buf(im.exl3_pref_drows_, max_work_rows * embd_z * sizeof(float));
            grow_buf(im.exl3_pref_asum_g_, max_work_rows * sizeof(float));
            grow_buf(im.exl3_pref_asum_u_, max_work_rows * sizeof(float));
            grow_buf(im.exl3_pref_asum_d_, max_work_rows * sizeof(float));

            q.memcpy(im.exl3_pref_row_tok_.data(), all_rtok.data(), total_rows * sizeof(std::int32_t));
            q.memcpy(im.exl3_pref_row_ex_.data(), all_rex.data(), total_rows * sizeof(std::int32_t));
            q.memcpy(im.exl3_pref_blocks_.data(), all_blocks.data(), all_blocks.size() * sizeof(PBlock));
            q.memcpy(im.exl3_strip_tok_slot_rows_.data(), tok_slot_rows_h.data(), sel_all * sizeof(std::int32_t));
            if (strip_prof) {
                q.wait();
                im.exl3_sp_h2d_ms_ += subprof_now_ms() - t_h2d0;
            }
        }

        const std::uint64_t layer_base = reinterpret_cast<std::uint64_t>(im.exl3_arena->data()) +
                                         static_cast<std::uint64_t>(il) * static_cast<std::uint64_t>(n_exp) * im.exl3_slot_bytes;
        const auto* full_x16 = static_cast<const std::uint16_t*>(im.pre_full_mixed_f16.data());
        auto* xrot_g = static_cast<std::uint16_t*>(im.exl3_pref_xrot_g_.data());
        auto* xrot_u = static_cast<std::uint16_t*>(im.exl3_pref_xrot_u_.data());
        auto* asum_g = static_cast<float*>(im.exl3_pref_asum_g_.data());
        auto* asum_u = static_cast<float*>(im.exl3_pref_asum_u_.data());
        auto* asum_d = static_cast<float*>(im.exl3_pref_asum_d_.data());
        auto* yg_f32 = static_cast<float*>(im.exl3_pref_yg_.data());
        auto* yu_f32 = static_cast<float*>(im.exl3_pref_yu_.data());
        auto* ard_f16 = static_cast<std::uint16_t*>(im.exl3_pref_ard_.data());
        auto* d_rows_f32 = static_cast<float*>(im.exl3_pref_drows_.data());
        auto* d_all_f16 = static_cast<std::uint16_t*>(im.exl3_strip_d_all_f16_.data());
        const auto* rtok_base = static_cast<const std::int32_t*>(im.exl3_pref_row_tok_.data());
        const auto* rex_base = static_cast<const std::int32_t*>(im.exl3_pref_row_ex_.data());
        const auto* blk_base = static_cast<const std::uint32_t*>(im.exl3_pref_blocks_.data());

        for (const MacroBatch& b : batches) {
            const auto* rtok_d = rtok_base + b.row_off;
            const auto* rex_d = rex_base + b.row_off;
            const auto* blk_d = blk_base + b.blk_off * 4u;
            auto* out_f16_slice = d_all_f16 + b.row_off * embd_z;

            double pt0 = strip_prof ? subprof_now_ms() : 0.0;
            kernel_exl3_pref_xrot_asum_f16(full_x16, rtok_d, rex_d, layer_base, im.exl3_slot_bytes,
                                           im.exl3_gu_proj_bytes, im.exl3_gu_tr_bytes,
                                           xrot_g, xrot_u, asum_g, asum_u, b.row_n, embd_z);
            if (strip_prof) { q.wait(); im.exl3_sp_xrot_ms_ += subprof_now_ms() - pt0; pt0 = subprof_now_ms(); }
            kernel_exl3_pref_gu_fused32_wpack_f32(blk_d, xrot_g, xrot_u, asum_g, asum_u,
                                                  layer_base, im.exl3_slot_bytes, im.exl3_gu_proj_bytes,
                                                  yg_f32, yu_f32, b.blk_n, embd_z, ffn_z);
            if (strip_prof) { q.wait(); im.exl3_sp_deq_ms_ += subprof_now_ms() - pt0; pt0 = subprof_now_ms(); }
            kernel_exl3_pref_swiglu_dprep_asum_f16(yg_f32, yu_f32, rex_d, layer_base, im.exl3_slot_bytes,
                                                   im.exl3_gu_proj_bytes, im.exl3_gu_tr_bytes, im.exl3_d_tr_bytes,
                                                   ard_f16, asum_d, b.row_n, embd_z, ffn_z);
            if (strip_prof) { q.wait(); im.exl3_sp_swi_ms_ += subprof_now_ms() - pt0; pt0 = subprof_now_ms(); }
            kernel_exl3_pref_down_fused32_wpack_f32(blk_d, ard_f16, asum_d,
                                                    layer_base, im.exl3_slot_bytes, im.exl3_gu_proj_bytes,
                                                    d_rows_f32, b.blk_n, ffn_z, embd_z);
            if (strip_prof) { q.wait(); im.exl3_sp_xmx_ms_ += subprof_now_ms() - pt0; pt0 = subprof_now_ms(); }
            kernel_exl3_strip_post_f16(d_rows_f32, rex_d, layer_base, im.exl3_slot_bytes,
                                       im.exl3_gu_proj_bytes, im.exl3_d_tr_bytes,
                                       out_f16_slice, b.row_n, embd_z, ffn_z);
            if (strip_prof) { q.wait(); im.exl3_sp_post_ms_ += subprof_now_ms() - pt0; }
            ++im.exl3_sp_strips_;
        }

        const double t_epi0 = (im.pre_prof || strip_prof) ? (q.wait(), subprof_now_ms()) : 0.0;
        if (im.pre_prof) {
            im.pre_prof_moe_vram_ms += t_epi0 - t_b0;
        }
        kernel_exl3_full_reduce_hc_f32(d_all_f16,
                                       static_cast<const std::int32_t*>(im.exl3_strip_tok_slot_rows_.data()),
                                       static_cast<const float*>(im.pre_full_sel_w.data()),
                                       static_cast<const float*>(im.pre_full_out.data()),
                                       static_cast<const float*>(im.pre_full_inject.data()),
                                       res_full, N, n_used, embd_z, hc);
        q.wait();
        im.vram_ex_hits += sel_all;
        im.hits += sel_all;
        if (strip_prof) {
            im.exl3_sp_red_ms_ += subprof_now_ms() - t_epi0;
            ++im.exl3_sp_layers_;
            if (il == im.n_layers - 1) {
                std::fprintf(stderr,
                    "[Fused32Prof L=%zu batches=%zu brows=%zu] h2d=%.2f xrot=%.2f gu=%.2f swi=%.2f dn=%.2f post=%.2f red=%.2f ms\n",
                    im.exl3_sp_layers_, im.exl3_sp_strips_, max_batch_rows,
                    im.exl3_sp_h2d_ms_, im.exl3_sp_xrot_ms_, im.exl3_sp_deq_ms_,
                    im.exl3_sp_swi_ms_, im.exl3_sp_xmx_ms_, im.exl3_sp_post_ms_,
                    im.exl3_sp_red_ms_);
                im.exl3_sp_h2d_ms_ = im.exl3_sp_xrot_ms_ = im.exl3_sp_deq_ms_ = 0.0;
                im.exl3_sp_xmx_ms_ = im.exl3_sp_swi_ms_ = im.exl3_sp_post_ms_ = 0.0;
                im.exl3_sp_tail_ms_ = im.exl3_sp_red_ms_ = 0.0;
                im.exl3_sp_layers_ = im.exl3_sp_strips_ = 0;
            }
        }
        if (im.pre_prof) {
            const double t_end = subprof_now_ms();
            im.pre_prof_moe_epilogue_ms += t_end - t_epi0;
            im.pre_prof_moe_ms += t_end - t_prof0;
        }
        return true;
    }

    // ---- v1.1 Phase 1 v2: Zero-sync, zero-atomic, 64B-store L2-strip EXL3 prefill ----
    if (im.exl3_active && im.exl3_wpack_active) {
        const double t_b0 = im.pre_prof ? subprof_now_ms() : 0.0;
        static const int strip_bex = []() {
            const char* e = bm_getenv_cstr("BATTLEMAGE_EXL3_STRIP_BEX");
            if (e && *e) return std::clamp(std::atoi(e), 1, 8);
            return 4;
        }();
        static const std::size_t strip_min_rows = []() -> std::size_t {
            const char* e = bm_getenv_cstr("BATTLEMAGE_EXL3_STRIP_MIN_ROWS");
            if (e && *e) {
                const int v = std::atoi(e);
                if (v >= 1) return static_cast<std::size_t>(v);
            }
            return 16u;
        }();
        static const bool strip_prof = []() {
            const char* e = bm_getenv_cstr("BATTLEMAGE_EXL3_STRIP_PROF");
            return e && e[0] == '1';
        }();
        const double t_h2d0 = strip_prof ? subprof_now_ms() : 0.0;
        std::vector<std::vector<std::pair<int, int>>> refs(static_cast<std::size_t>(n_exp));
        const std::uint32_t* sel_ids_e = im.pre_full_sel_ids_h.data();
        for (int t = 0; t < N; ++t) {
            for (int k = 0; k < n_used; ++k) {
                const int e = static_cast<int>(
                    sel_ids_e[static_cast<std::size_t>(t) * static_cast<std::size_t>(n_used) + static_cast<std::size_t>(k)]);
                if (e >= 0 && e < n_exp) refs[static_cast<std::size_t>(e)].emplace_back(t, k);
            }
        }
        std::vector<int> hot_ex, tail_ex;
        hot_ex.reserve(static_cast<std::size_t>(n_exp));
        tail_ex.reserve(static_cast<std::size_t>(n_exp));
        std::size_t tail_rows_tot = 0, tail_blocks_tot = 0;
        for (int e = 0; e < n_exp; ++e) {
            const std::size_t cnt = refs[static_cast<std::size_t>(e)].size();
            if (cnt == 0) continue;
            if (cnt >= strip_min_rows) hot_ex.push_back(e);
            else {
                tail_ex.push_back(e);
                tail_rows_tot += cnt;
                tail_blocks_tot += (cnt + 7u) / 8u;
            }
        }

        // Pack all hot strips + tail metadata into flat host arrays for ONE H2D upload per layer.
        struct StripSpan {
            std::size_t ex_off, ex_n, desc_off, tmap_off, mt_n, row_off, row_n;
        };
        std::vector<StripSpan> spans;
        spans.reserve((hot_ex.size() + static_cast<std::size_t>(strip_bex) - 1u) / static_cast<std::size_t>(strip_bex));
        std::vector<std::uint32_t> all_ex_ids, all_desc, all_tmap;
        std::vector<std::int32_t> all_rtok, all_rex, tok_slot_rows_h(sel_all, -1);
        all_ex_ids.reserve(hot_ex.size());
        all_desc.reserve(hot_ex.size() * 4u);
        all_tmap.reserve((sel_all / 32u + hot_ex.size()) * 2u);
        all_rtok.reserve(sel_all);
        all_rex.reserve(sel_all);

        std::size_t max_strip_rows = 0;
        std::size_t global_row_cur = 0;
        for (std::size_t s0 = 0; s0 < hot_ex.size(); s0 += static_cast<std::size_t>(strip_bex)) {
            const std::size_t sn = std::min<std::size_t>(static_cast<std::size_t>(strip_bex), hot_ex.size() - s0);
            StripSpan sp{};
            sp.ex_off = all_ex_ids.size();
            sp.ex_n = sn;
            sp.desc_off = all_desc.size();
            sp.tmap_off = all_tmap.size();
            sp.row_off = global_row_cur;
            std::uint32_t local_row = 0;
            std::uint32_t mt_cur = 0;
            for (std::size_t bi = 0; bi < sn; ++bi) {
                const int e = hot_ex[s0 + bi];
                const auto& r = refs[static_cast<std::size_t>(e)];
                const std::uint32_t cnt = static_cast<std::uint32_t>(r.size());
                const std::uint32_t mt = (cnt + 31u) / 32u;
                all_ex_ids.push_back(static_cast<std::uint32_t>(e));
                all_desc.push_back(local_row); // strip-local row0 -> small L2-hot working buffers
                all_desc.push_back(cnt);
                all_desc.push_back(mt_cur);
                all_desc.push_back(mt);
                for (std::uint32_t m = 0; m < mt; ++m) {
                    all_tmap.push_back(static_cast<std::uint32_t>(bi));
                    all_tmap.push_back(m * 32u);
                }
                for (const auto& tk : r) {
                    tok_slot_rows_h[static_cast<std::size_t>(tk.first) * static_cast<std::size_t>(n_used) +
                                    static_cast<std::size_t>(tk.second)] = static_cast<std::int32_t>(global_row_cur);
                    all_rtok.push_back(tk.first);
                    all_rex.push_back(e);
                    ++global_row_cur;
                    ++local_row;
                }
                mt_cur += mt;
            }
            sp.mt_n = static_cast<std::size_t>(mt_cur);
            sp.row_n = static_cast<std::size_t>(local_row);
            if (sp.row_n > max_strip_rows) max_strip_rows = sp.row_n;
            spans.push_back(sp);
        }

        struct PBlock { std::uint32_t ex, row0, cnt, pad; };
        std::vector<PBlock> tail_blocks_h;
        const std::size_t tail_row_off = global_row_cur;
        if (!tail_ex.empty()) {
            tail_blocks_h.reserve(tail_blocks_tot);
            std::size_t tcur = 0;
            for (int e : tail_ex) {
                const auto& r = refs[static_cast<std::size_t>(e)];
                const std::size_t off0 = tcur;
                for (const auto& tk : r) {
                    tok_slot_rows_h[static_cast<std::size_t>(tk.first) * static_cast<std::size_t>(n_used) +
                                    static_cast<std::size_t>(tk.second)] = static_cast<std::int32_t>(global_row_cur);
                    all_rtok.push_back(tk.first);
                    all_rex.push_back(e);
                    ++global_row_cur;
                    ++tcur;
                }
                for (std::size_t off = 0; off < r.size(); off += 8u) {
                    tail_blocks_h.push_back(PBlock{static_cast<std::uint32_t>(e),
                                                   static_cast<std::uint32_t>(off0 + off),
                                                   static_cast<std::uint32_t>(std::min<std::size_t>(8u, r.size() - off)),
                                                   0u});
                }
            }
        }
        const std::size_t total_rows = global_row_cur;
        const std::size_t work_rows = std::max(max_strip_rows, tail_rows_tot);
        const std::size_t proj_max_f16 = embd_z * ffn_z;
        const std::size_t need_w_bytes = static_cast<std::size_t>(strip_bex) * proj_max_f16 * sizeof(std::uint16_t);
        auto grow_buf = [](Buffer& b, std::size_t need) {
            if (b.size() < need) b = Buffer(need);
        };
        if (total_rows > 0) {
            grow_buf(im.exl3_strip_w_f16_, need_w_bytes);
            if (!all_ex_ids.empty()) grow_buf(im.exl3_strip_ex_ids_, all_ex_ids.size() * sizeof(std::uint32_t));
            if (!all_desc.empty()) grow_buf(im.exl3_strip_desc_, all_desc.size() * sizeof(std::uint32_t));
            if (!all_tmap.empty()) grow_buf(im.exl3_strip_tile_map_, all_tmap.size() * sizeof(std::uint32_t));
            grow_buf(im.exl3_strip_d_all_f16_, total_rows * embd_z * sizeof(std::uint16_t));
            grow_buf(im.exl3_strip_tok_slot_rows_, sel_all * sizeof(std::int32_t));
            grow_buf(im.exl3_pref_row_tok_, total_rows * sizeof(std::int32_t));
            grow_buf(im.exl3_pref_row_ex_, total_rows * sizeof(std::int32_t));
            grow_buf(im.exl3_pref_xrot_g_, work_rows * embd_z * sizeof(std::uint16_t));
            grow_buf(im.exl3_pref_xrot_u_, work_rows * embd_z * sizeof(std::uint16_t));
            grow_buf(im.exl3_pref_yg_, work_rows * ffn_z * sizeof(float));
            grow_buf(im.exl3_pref_yu_, work_rows * ffn_z * sizeof(float));
            grow_buf(im.exl3_pref_ard_, work_rows * ffn_z * sizeof(std::uint16_t));
            grow_buf(im.exl3_pref_drows_, work_rows * embd_z * sizeof(float));
        }
        if (!tail_blocks_h.empty()) {
            grow_buf(im.exl3_pref_blocks_, tail_blocks_h.size() * sizeof(PBlock));
        }

        // Single batched H2D upload per layer.
        if (total_rows > 0) {
            if (!all_ex_ids.empty()) q.memcpy(im.exl3_strip_ex_ids_.data(), all_ex_ids.data(), all_ex_ids.size() * sizeof(std::uint32_t));
            if (!all_desc.empty()) q.memcpy(im.exl3_strip_desc_.data(), all_desc.data(), all_desc.size() * sizeof(std::uint32_t));
            if (!all_tmap.empty()) q.memcpy(im.exl3_strip_tile_map_.data(), all_tmap.data(), all_tmap.size() * sizeof(std::uint32_t));
            q.memcpy(im.exl3_pref_row_tok_.data(), all_rtok.data(), total_rows * sizeof(std::int32_t));
            q.memcpy(im.exl3_pref_row_ex_.data(), all_rex.data(), total_rows * sizeof(std::int32_t));
            q.memcpy(im.exl3_strip_tok_slot_rows_.data(), tok_slot_rows_h.data(), sel_all * sizeof(std::int32_t));
            if (!tail_blocks_h.empty()) {
                q.memcpy(im.exl3_pref_blocks_.data(), tail_blocks_h.data(), tail_blocks_h.size() * sizeof(PBlock));
            }
            if (strip_prof) {
                q.wait();
                im.exl3_sp_h2d_ms_ += subprof_now_ms() - t_h2d0;
            }
        }

        const std::uint64_t layer_base = reinterpret_cast<std::uint64_t>(im.exl3_arena->data()) +
                                         static_cast<std::uint64_t>(il) * static_cast<std::uint64_t>(n_exp) * im.exl3_slot_bytes;
        const auto* full_x16 = static_cast<const std::uint16_t*>(im.pre_full_mixed_f16.data());
        auto* w_f16 = static_cast<std::uint16_t*>(im.exl3_strip_w_f16_.data());
        auto* xrot_g = static_cast<std::uint16_t*>(im.exl3_pref_xrot_g_.data());
        auto* xrot_u = static_cast<std::uint16_t*>(im.exl3_pref_xrot_u_.data());
        auto* yg_f32 = static_cast<float*>(im.exl3_pref_yg_.data());
        auto* yu_f32 = static_cast<float*>(im.exl3_pref_yu_.data());
        auto* ard_f16 = static_cast<std::uint16_t*>(im.exl3_pref_ard_.data());
        auto* d_rows_f32 = static_cast<float*>(im.exl3_pref_drows_.data());
        auto* d_all_f16 = static_cast<std::uint16_t*>(im.exl3_strip_d_all_f16_.data());
        const auto* ex_ids_base = static_cast<const std::uint32_t*>(im.exl3_strip_ex_ids_.data());
        const auto* desc_base = static_cast<const std::uint32_t*>(im.exl3_strip_desc_.data());
        const auto* tmap_base = static_cast<const std::uint32_t*>(im.exl3_strip_tile_map_.data());
        const auto* rtok_base = static_cast<const std::int32_t*>(im.exl3_pref_row_tok_.data());
        const auto* rex_base = static_cast<const std::int32_t*>(im.exl3_pref_row_ex_.data());

        // Fully async strip submission (ZERO q.wait() inside loop when !strip_prof!).
        for (const StripSpan& sp : spans) {
            const auto* ex_ids_d = ex_ids_base + sp.ex_off;
            const auto* desc_d = desc_base + sp.desc_off;
            const auto* tmap_d = tmap_base + sp.tmap_off;
            const auto* rtok_d = rtok_base + sp.row_off;
            const auto* rex_d = rex_base + sp.row_off;
            auto* out_f16_slice = d_all_f16 + sp.row_off * embd_z;

            double pt0 = strip_prof ? subprof_now_ms() : 0.0;
            kernel_exl3_pref_xrot_f16(full_x16, rtok_d, rex_d, layer_base, im.exl3_slot_bytes,
                                      im.exl3_gu_proj_bytes, im.exl3_gu_tr_bytes,
                                      xrot_g, xrot_u, sp.row_n, embd_z);
            if (strip_prof) { q.wait(); im.exl3_sp_xrot_ms_ += subprof_now_ms() - pt0; pt0 = subprof_now_ms(); }
            kernel_exl3_wpack_dequant_batch_f16(ex_ids_d, layer_base, im.exl3_slot_bytes,
                                                0ull, w_f16, sp.ex_n, embd_z, ffn_z);
            if (strip_prof) { q.wait(); im.exl3_sp_deq_ms_ += subprof_now_ms() - pt0; pt0 = subprof_now_ms(); }
            kernel_grouped_xmx_f16_f32(xrot_g, w_f16, desc_d, tmap_d, yg_f32, sp.mt_n, embd_z, ffn_z);
            if (strip_prof) { q.wait(); im.exl3_sp_xmx_ms_ += subprof_now_ms() - pt0; pt0 = subprof_now_ms(); }
            kernel_exl3_wpack_dequant_batch_f16(ex_ids_d, layer_base, im.exl3_slot_bytes,
                                                im.exl3_gu_proj_bytes, w_f16, sp.ex_n, embd_z, ffn_z);
            if (strip_prof) { q.wait(); im.exl3_sp_deq_ms_ += subprof_now_ms() - pt0; pt0 = subprof_now_ms(); }
            kernel_grouped_xmx_f16_f32(xrot_u, w_f16, desc_d, tmap_d, yu_f32, sp.mt_n, embd_z, ffn_z);
            if (strip_prof) { q.wait(); im.exl3_sp_xmx_ms_ += subprof_now_ms() - pt0; pt0 = subprof_now_ms(); }
            kernel_exl3_pref_swiglu_dprep_f16(yg_f32, yu_f32, rex_d, layer_base, im.exl3_slot_bytes,
                                              im.exl3_gu_proj_bytes, im.exl3_gu_tr_bytes, im.exl3_d_tr_bytes,
                                              ard_f16, sp.row_n, embd_z, ffn_z);
            if (strip_prof) { q.wait(); im.exl3_sp_swi_ms_ += subprof_now_ms() - pt0; pt0 = subprof_now_ms(); }
            kernel_exl3_wpack_dequant_batch_f16(ex_ids_d, layer_base, im.exl3_slot_bytes,
                                                2ull * im.exl3_gu_proj_bytes, w_f16, sp.ex_n, ffn_z, embd_z);
            if (strip_prof) { q.wait(); im.exl3_sp_deq_ms_ += subprof_now_ms() - pt0; pt0 = subprof_now_ms(); }
            kernel_grouped_xmx_f16_f32(ard_f16, w_f16, desc_d, tmap_d, d_rows_f32, sp.mt_n, ffn_z, embd_z);
            if (strip_prof) { q.wait(); im.exl3_sp_xmx_ms_ += subprof_now_ms() - pt0; pt0 = subprof_now_ms(); }
            kernel_exl3_strip_post_f16(d_rows_f32, rex_d, layer_base, im.exl3_slot_bytes,
                                       im.exl3_gu_proj_bytes, im.exl3_d_tr_bytes,
                                       out_f16_slice, sp.row_n, embd_z, ffn_z);
            if (strip_prof) { q.wait(); im.exl3_sp_post_ms_ += subprof_now_ms() - pt0; }
            ++im.exl3_sp_strips_;
        }

        // Tail experts (< strip_min_rows): async into their non-overlapping slice of d_all_f16.
        if (!tail_blocks_h.empty()) {
            const double pt0 = strip_prof ? subprof_now_ms() : 0.0;
            const auto* rtok_d = rtok_base + tail_row_off;
            const auto* rex_d = rex_base + tail_row_off;
            const auto* blocks_d = static_cast<const std::uint32_t*>(im.exl3_pref_blocks_.data());
            kernel_exl3_pref_xrot_f16(full_x16, rtok_d, rex_d, layer_base, im.exl3_slot_bytes,
                                      im.exl3_gu_proj_bytes, im.exl3_gu_tr_bytes,
                                      xrot_g, xrot_u, tail_rows_tot, embd_z);
            kernel_exl3_pref_gateup_wpack_f32(blocks_d, xrot_g, xrot_u, layer_base, im.exl3_slot_bytes,
                                              im.exl3_gu_proj_bytes, yg_f32, yu_f32, tail_blocks_h.size(), embd_z, ffn_z);
            kernel_exl3_pref_swiglu_dprep_f16(yg_f32, yu_f32, rex_d, layer_base, im.exl3_slot_bytes,
                                              im.exl3_gu_proj_bytes, im.exl3_gu_tr_bytes, im.exl3_d_tr_bytes,
                                              ard_f16, tail_rows_tot, embd_z, ffn_z);
            kernel_exl3_pref_down_wpack_f32(blocks_d, ard_f16, layer_base, im.exl3_slot_bytes,
                                            im.exl3_gu_proj_bytes, d_rows_f32, tail_blocks_h.size(), ffn_z, embd_z);
            kernel_exl3_strip_post_f16(d_rows_f32, rex_d, layer_base, im.exl3_slot_bytes,
                                       im.exl3_gu_proj_bytes, im.exl3_d_tr_bytes,
                                       d_all_f16 + tail_row_off * embd_z, tail_rows_tot, embd_z, ffn_z);
            if (strip_prof) { q.wait(); im.exl3_sp_tail_ms_ += subprof_now_ms() - pt0; }
        }

        // Wait once after all host-pinned/stack uploads are consumed (in-order queue already ensures GPU order).
        const double t_epi0 = (im.pre_prof || strip_prof) ? (q.wait(), subprof_now_ms()) : 0.0;
        if (im.pre_prof) {
            im.pre_prof_moe_vram_ms += t_epi0 - t_b0;
        }
        kernel_exl3_full_reduce_hc_f32(d_all_f16,
                                       static_cast<const std::int32_t*>(im.exl3_strip_tok_slot_rows_.data()),
                                       static_cast<const float*>(im.pre_full_sel_w.data()),
                                       static_cast<const float*>(im.pre_full_out.data()),
                                       static_cast<const float*>(im.pre_full_inject.data()),
                                       res_full, N, n_used, embd_z, hc);
        // Safe to free/reuse local std::vectors after single sync at end of layer.
        q.wait();
        im.vram_ex_hits += sel_all;
        im.hits += sel_all;
        if (strip_prof) {
            im.exl3_sp_red_ms_ += subprof_now_ms() - t_epi0;
            ++im.exl3_sp_layers_;
            if (il == im.n_layers - 1) {
                std::fprintf(stderr,
                    "[StripProf L=%zu strips=%zu bex=%d] h2d=%.2f xrot=%.2f deq=%.2f xmx=%.2f swi=%.2f post=%.2f tail=%.2f red=%.2f ms\n",
                    im.exl3_sp_layers_, im.exl3_sp_strips_, strip_bex,
                    im.exl3_sp_h2d_ms_, im.exl3_sp_xrot_ms_, im.exl3_sp_deq_ms_,
                    im.exl3_sp_xmx_ms_, im.exl3_sp_swi_ms_, im.exl3_sp_post_ms_,
                    im.exl3_sp_tail_ms_, im.exl3_sp_red_ms_);
                im.exl3_sp_h2d_ms_ = im.exl3_sp_xrot_ms_ = im.exl3_sp_deq_ms_ = 0.0;
                im.exl3_sp_xmx_ms_ = im.exl3_sp_swi_ms_ = im.exl3_sp_post_ms_ = 0.0;
                im.exl3_sp_tail_ms_ = im.exl3_sp_red_ms_ = 0.0;
                im.exl3_sp_layers_ = im.exl3_sp_strips_ = 0;
            }
        }
        if (im.pre_prof) {
            const double t_end = subprof_now_ms();
            im.pre_prof_moe_epilogue_ms += t_end - t_epi0;
            im.pre_prof_moe_ms += t_end - t_prof0;
        }
        return true;
    }

    const double t_bucket0 = im.pre_prof ? subprof_now_ms() : 0.0;
    struct ExpBucket {
        int ex;
        std::uint8_t tier;
        std::uint64_t disk_off;
        std::vector<std::pair<int, int>> refs;
    };
    std::vector<ExpBucket> buckets;
    buckets.reserve(static_cast<std::size_t>(n_exp));
    std::vector<int> exp_idx(static_cast<std::size_t>(n_exp), -1);
    float* urow = im.usage.data() + static_cast<std::size_t>(il) * static_cast<std::size_t>(n_exp);
    const std::uint32_t* sel_ids = im.pre_full_sel_ids_h.data();
    std::size_t n_vram_used = 0, n_spill_used = 0, n_disk_used = 0, n_miss_used = 0;
    for (int t = 0; t < N; ++t) {
        for (int k = 0; k < n_used; ++k) {
            const int e = static_cast<int>(
                sel_ids[static_cast<std::size_t>(t) * static_cast<std::size_t>(n_used) + static_cast<std::size_t>(k)]);
            if (e < 0 || e >= n_exp) continue;
            urow[e] += 1.0f;
            if (exp_idx[static_cast<std::size_t>(e)] < 0) {
                std::uint8_t tier = 4;
                std::uint64_t doff = 0;
                if (arena_ok && L.expert_slot[static_cast<std::size_t>(e)] >= 0) {
                    tier = 1;
                } else if (arena_ok && static_cast<std::size_t>(e) < L.expert_q3_slot.size() &&
                           L.expert_q3_slot[static_cast<std::size_t>(e)] >= 0) {
                    tier = 5;
                } else if (arena_ok && static_cast<std::size_t>(e) < L.expert_q2_slot.size() &&
                           L.expert_q2_slot[static_cast<std::size_t>(e)] >= 0) {
                    tier = 6;
                } else if (im.spill_map.find(Impl::spill_key(il, e)) != im.spill_map.end()) {
                    tier = 2;
                } else if (im.spill_is_q2 ? (im.exp_q2_disk_open && im.has_q2_expert_on_disk(il, e))
                                          : (im.exp_disk_open && im.has_expert_on_disk(il, e))) {
                    tier = 3;
                    doff = im.spill_is_q2 ? im.q2_expert_disk_offset(il, e)
                                          : im.expert_disk_offset(il, e);
                }
                exp_idx[static_cast<std::size_t>(e)] = static_cast<int>(buckets.size());
                buckets.push_back(ExpBucket{e, tier, doff, {}});
            }
            auto& b = buckets[static_cast<std::size_t>(exp_idx[static_cast<std::size_t>(e)])];
            b.refs.emplace_back(t, k);
            if (b.tier == 1 || b.tier == 5 || b.tier == 6) ++n_vram_used;
            else if (b.tier == 2) ++n_spill_used;
            else if (b.tier == 3) ++n_disk_used;
            else ++n_miss_used;
        }
    }
    im.vram_ex_hits += n_vram_used;
    im.spill_ex_hits += n_spill_used;
    im.disk_ex_hits += n_disk_used;
    im.cpu_ex_misses += n_miss_used;
    im.hits += (n_vram_used + n_spill_used + n_disk_used) * 3;
    im.misses += n_miss_used * 3;

    std::vector<int> wave0_vram;
    std::vector<int> wave0_vram_q3;
    std::vector<int> wave0_vram_q2;
    std::vector<int> non_vram;
    wave0_vram.reserve(buckets.size());
    wave0_vram_q3.reserve(buckets.size());
    wave0_vram_q2.reserve(buckets.size());
    non_vram.reserve(buckets.size());
    const std::size_t seen_cap = static_cast<std::size_t>(im.n_layers) * static_cast<std::size_t>(im.n_experts);
    if (im.pre_seen_nonvram.size() < seen_cap) im.pre_seen_nonvram.assign(seen_cap, 0);
    for (int i = 0; i < static_cast<int>(buckets.size()); ++i) {
        const std::uint8_t tr = buckets[static_cast<std::size_t>(i)].tier;
        if (tr == 1) {
            wave0_vram.push_back(i);
        } else if (tr == 5) {
            wave0_vram_q3.push_back(i);
        } else if (tr == 6) {
            wave0_vram_q2.push_back(i);
        } else {
            non_vram.push_back(i);
            const std::size_t sidx = static_cast<std::size_t>(il) * static_cast<std::size_t>(im.n_experts) +
                                     static_cast<std::size_t>(buckets[static_cast<std::size_t>(i)].ex);
            ++im.pre_prof_total_nonvram;
            if (sidx < im.pre_seen_nonvram.size() && im.pre_seen_nonvram[sidx] == 0) {
                im.pre_seen_nonvram[sidx] = 1;
                ++im.pre_prof_unique_nonvram;
            }
        }
    }
    const int wave_order_mode = [&]() {
        if (const char* e = bm_getenv_cstr("BATTLEMAGE_PREFILL_WAVE_ORDER")) {
            return std::atoi(e);
        }
        return 0;
    }();
    const bool async_h2d = (bm_getenv_cstr("BATTLEMAGE_PREFILL_ASYNC_H2D") &&
                            bm_getenv_cstr("BATTLEMAGE_PREFILL_ASYNC_H2D")[0] == '1') && !im.spill_is_q2;
    const bool cpu_tail_on = (bm_getenv_cstr("BATTLEMAGE_PREFILL_CPU_TAIL") &&
                              bm_getenv_cstr("BATTLEMAGE_PREFILL_CPU_TAIL")[0] == '1');

    std::vector<int> cpu_tail_buckets;
    if (cpu_tail_on && !non_vram.empty()) {
        std::vector<int> keep_gpu;
        keep_gpu.reserve(non_vram.size());
        for (int bi : non_vram) {
            const auto& b = buckets[static_cast<std::size_t>(bi)];
            if (b.refs.size() <= 2 && b.tier >= 3) {
                cpu_tail_buckets.push_back(bi);
            } else {
                keep_gpu.push_back(bi);
            }
        }
        non_vram.swap(keep_gpu);
    }

    std::sort(non_vram.begin(), non_vram.end(), [&](int a, int b) {
        const auto& ba = buckets[static_cast<std::size_t>(a)];
        const auto& bb = buckets[static_cast<std::size_t>(b)];
        if (ba.tier != bb.tier) return ba.tier < bb.tier;
        if (wave_order_mode == 1) {
            if (ba.tier == 2 && ba.refs.size() != bb.refs.size()) return ba.refs.size() > bb.refs.size();
            if (ba.tier == 3) return ba.disk_off < bb.disk_off;
        } else if (wave_order_mode == 2) {
            if (ba.tier == 3) return ba.disk_off > bb.disk_off;
        } else {
            if (ba.tier == 3) return ba.disk_off < bb.disk_off;
        }
        return ba.ex < bb.ex;
    });
    if (im.pre_prof) im.pre_prof_moe_bucket_ms += subprof_now_ms() - t_bucket0;

    const bool can_xmx = (embd >= 128 && ffn >= 128 && (embd % 32) == 0 && (ffn % 32) == 0);
    const std::size_t ng_e = embd_z / 32;
    const std::size_t ng_f = ffn_z / 32;
    constexpr int BATCH_MAX_ROWS = 4096;
    const std::size_t batch_rows_z = static_cast<std::size_t>(BATCH_MAX_ROWS);
    const std::size_t batch_tiles_z = batch_rows_z / 8;
    // Pre-allocate all Layer-Major batch buffers once (prevents mid-prefill realloc while GPU busy).
    if (im.pre_moe_down_rows.size() < batch_rows_z * embd_z * sizeof(float)) {
        im.pre_moe_down_rows = Buffer(batch_rows_z * embd_z * sizeof(float));
    }
    if (can_xmx) {
        if (im.pre_moe_x_grp_f16.size() < batch_rows_z * embd_z * sizeof(std::uint16_t)) {
            im.pre_moe_x_grp_f16 = Buffer(batch_rows_z * embd_z * sizeof(std::uint16_t));
        }
        if (im.pre_moe_x_q8_tile.size() < batch_tiles_z * ng_e * 64 * sizeof(std::int32_t)) {
            im.pre_moe_x_q8_tile = Buffer(batch_tiles_z * ng_e * 64 * sizeof(std::int32_t));
        }
        if (im.pre_moe_x_q8_scales.size() < batch_tiles_z * ng_e * 8 * sizeof(float)) {
            im.pre_moe_x_q8_scales = Buffer(batch_tiles_z * ng_e * 8 * sizeof(float));
        }
        if (im.pre_moe_act_q8_tile.size() < batch_tiles_z * ng_f * 64 * sizeof(std::int32_t)) {
            im.pre_moe_act_q8_tile = Buffer(batch_tiles_z * ng_f * 64 * sizeof(std::int32_t));
        }
        if (im.pre_moe_act_q8_scales.size() < batch_tiles_z * ng_f * 8 * sizeof(float)) {
            im.pre_moe_act_q8_scales = Buffer(batch_tiles_z * ng_f * 8 * sizeof(float));
        }
    }
    if (im.pre_moe_act_f16.size() < batch_rows_z * ffn_z * sizeof(std::uint16_t)) {
        im.pre_moe_act_f16 = Buffer(batch_rows_z * ffn_z * sizeof(std::uint16_t));
    }
    if (im.pre_moe_grp_desc.size() < static_cast<std::size_t>(n_exp) * 16 * sizeof(std::uint32_t)) {
        im.pre_moe_grp_desc = Buffer(static_cast<std::size_t>(n_exp) * 16 * sizeof(std::uint32_t));
    }
    if (im.pre_moe_grp_tok_ids.size() < batch_rows_z * sizeof(std::int32_t)) {
        im.pre_moe_grp_tok_ids = Buffer(batch_rows_z * sizeof(std::int32_t));
    }
    if (im.pre_moe_tile_grp.size() < batch_tiles_z * sizeof(std::uint32_t)) {
        im.pre_moe_tile_grp = Buffer(batch_tiles_z * sizeof(std::uint32_t));
    }
    if (im.pre_moe_tail_meta.size() < batch_rows_z * 4 * sizeof(std::uint32_t)) {
        im.pre_moe_tail_meta = Buffer(batch_rows_z * 4 * sizeof(std::uint32_t));
    }
    if (im.pre_full_tok_map.size() < batch_rows_z * static_cast<std::size_t>(n_used) * sizeof(std::int32_t)) {
        im.pre_full_tok_map = Buffer(batch_rows_z * static_cast<std::size_t>(n_used) * sizeof(std::int32_t));
    }
    if (im.pre_full_touched.size() < batch_rows_z * sizeof(std::int32_t)) {
        im.pre_full_touched = Buffer(batch_rows_z * sizeof(std::int32_t));
    }
    const int STAGE_SLOTS = [&]() {
        int v = 64;
        if (const char* e = bm_getenv_cstr("BATTLEMAGE_PREFILL_STAGE_SLOTS")) {
            int p = std::atoi(e);
            if (p >= 4 && p <= 128) v = p;
        }
        return std::min<int>(v, n_exp);
    }();
    if (!im.pool) im.pool = std::make_unique<ExpertPool>(std::max(1u, std::thread::hardware_concurrency()));

    // Per-layer token->batch index map for batch accumulation.
    std::vector<int> tok_to_ti(Nz, -1);

    auto dispatch_wave_batched = [&](const std::vector<int>& idxs,
                                     const std::vector<std::uint64_t>& base_addrs,
                                     bool is_vram) {
        if (idxs.empty()) return;
        const double tw_d0 = im.pre_prof ? subprof_now_ms() : 0.0;
        const std::size_t wn = idxs.size();
        // Upload wave expert descriptors once (all batches in this wave reference these indices).
        im.pre_full_desc_h[0].ensure(wn * 16);
        std::uint32_t* desc_h = im.pre_full_desc_h[0].data();
        auto put64 = [&](std::uint32_t* d, int at, std::uint64_t v) {
            d[at] = static_cast<std::uint32_t>(v & 0xFFFFFFFFu);
            d[at + 1] = static_cast<std::uint32_t>(v >> 32);
        };
        for (std::size_t wi = 0; wi < wn; ++wi) {
            const std::uint64_t ba = base_addrs[wi];
            std::uint32_t* d = desc_h + wi * 16;
            const std::uint64_t gp = ba + L.g_off;
            const std::uint64_t up = ba + L.u_off;
            const std::uint64_t dp = ba + L.d_off;
            put64(d, 0, gp); put64(d, 2, gp + L.g_packed_bytes);
            put64(d, 4, up); put64(d, 6, up + L.u_packed_bytes);
            put64(d, 8, dp); put64(d, 10, dp + L.d_packed_bytes);
            d[12] = d[13] = d[14] = d[15] = 0;
        }
        q.memcpy(im.pre_moe_grp_desc.data(), desc_h, wn * 16 * sizeof(std::uint32_t)).wait();

        // Batch accumulators.
        std::vector<std::int32_t> batch_tok_ids;
        std::vector<std::uint32_t> batch_tile_grp;
        std::vector<std::uint32_t> batch_tail_meta;
        std::vector<int> batch_touched;
        std::vector<std::int32_t> batch_tok_map;
        int batch_xmx_rows = 0;
        int batch_tail_count = 0;

        auto add_ref = [&](int t, int k, int local_row) {
            int& ti = tok_to_ti[static_cast<std::size_t>(t)];
            if (ti < 0) {
                ti = static_cast<int>(batch_touched.size());
                batch_touched.push_back(t);
                batch_tok_map.resize(batch_touched.size() * static_cast<std::size_t>(n_used), -1);
            }
            batch_tok_map[static_cast<std::size_t>(ti) * static_cast<std::size_t>(n_used) +
                          static_cast<std::size_t>(k)] = local_row;
        };

        auto flush_batch = [&]() {
            if (batch_xmx_rows == 0 && batch_tail_count == 0) return;
            const int slot = im.pre_full_meta_slot;
            im.pre_full_meta_slot ^= 1;
            if (im.pre_full_meta_busy[slot]) {
                im.pre_full_meta_ev[slot].wait();
                im.pre_full_meta_busy[slot] = false;
            }
            sycl::event last_ev;
            if (batch_xmx_rows > 0) {
                im.pre_full_tok_ids_h[slot].ensure(batch_tok_ids.size());
                std::memcpy(im.pre_full_tok_ids_h[slot].data(), batch_tok_ids.data(),
                            batch_tok_ids.size() * sizeof(std::int32_t));
                last_ev = q.memcpy(im.pre_moe_grp_tok_ids.data(), im.pre_full_tok_ids_h[slot].data(),
                                   batch_tok_ids.size() * sizeof(std::int32_t));
                im.pre_full_tile_grp_h[slot].ensure(batch_tile_grp.size());
                std::memcpy(im.pre_full_tile_grp_h[slot].data(), batch_tile_grp.data(),
                            batch_tile_grp.size() * sizeof(std::uint32_t));
                last_ev = q.memcpy(im.pre_moe_tile_grp.data(), im.pre_full_tile_grp_h[slot].data(),
                                   batch_tile_grp.size() * sizeof(std::uint32_t));
            }
            if (batch_tail_count > 0) {
                im.pre_full_tail_meta_h[slot].ensure(batch_tail_meta.size());
                std::memcpy(im.pre_full_tail_meta_h[slot].data(), batch_tail_meta.data(),
                            batch_tail_meta.size() * sizeof(std::uint32_t));
                last_ev = q.memcpy(im.pre_moe_tail_meta.data(), im.pre_full_tail_meta_h[slot].data(),
                                   batch_tail_meta.size() * sizeof(std::uint32_t));
            }
            im.pre_full_tok_map_h[slot].ensure(batch_tok_map.size());
            std::memcpy(im.pre_full_tok_map_h[slot].data(), batch_tok_map.data(),
                        batch_tok_map.size() * sizeof(std::int32_t));
            q.memcpy(im.pre_full_tok_map.data(), im.pre_full_tok_map_h[slot].data(),
                     batch_tok_map.size() * sizeof(std::int32_t));
            im.pre_full_touched_h[slot].ensure(batch_touched.size());
            std::memcpy(im.pre_full_touched_h[slot].data(), batch_touched.data(),
                        batch_touched.size() * sizeof(std::int32_t));
            last_ev = q.memcpy(im.pre_full_touched.data(), im.pre_full_touched_h[slot].data(),
                               batch_touched.size() * sizeof(std::int32_t));
            im.pre_full_meta_ev[slot] = last_ev;
            im.pre_full_meta_busy[slot] = true;

            const int total_tiles = static_cast<int>(batch_tile_grp.size());
            if (im.pre_prof && is_vram) {
                q.wait();
                auto wt0 = subprof_now_ms();
                if (batch_xmx_rows > 0 && total_tiles > 0) {
                    kernel_moe_gather_pad_f16(static_cast<const std::uint16_t*>(im.pre_full_mixed_f16.data()),
                                              static_cast<const std::int32_t*>(im.pre_moe_grp_tok_ids.data()),
                                              static_cast<std::uint16_t*>(im.pre_moe_x_grp_f16.data()),
                                              batch_xmx_rows, embd);
                    q.wait(); im.pre_prof_w0_gather_ms += subprof_now_ms() - wt0; wt0 = subprof_now_ms();
                    kernel_quantize_rows_q8_tile_f16(
                        static_cast<const std::uint16_t*>(im.pre_moe_x_grp_f16.data()),
                        static_cast<std::int32_t*>(im.pre_moe_x_q8_tile.data()),
                        static_cast<float*>(im.pre_moe_x_q8_scales.data()),
                        static_cast<std::size_t>(batch_xmx_rows), embd_z);
                    q.wait(); im.pre_prof_w0_qx_ms += subprof_now_ms() - wt0; wt0 = subprof_now_ms();
                    kernel_moe_grouped_gate_up_swiglu_f16(
                        static_cast<const std::int32_t*>(im.pre_moe_x_q8_tile.data()),
                        static_cast<const float*>(im.pre_moe_x_q8_scales.data()),
                        static_cast<const std::uint32_t*>(im.pre_moe_grp_desc.data()),
                        static_cast<const std::int32_t*>(im.pre_moe_grp_tok_ids.data()),
                        static_cast<const std::uint32_t*>(im.pre_moe_tile_grp.data()),
                        static_cast<std::uint16_t*>(im.pre_moe_act_f16.data()),
                        total_tiles, embd, ffn);
                    q.wait(); im.pre_prof_w0_gateup_ms += subprof_now_ms() - wt0; wt0 = subprof_now_ms();
                    kernel_quantize_rows_q8_tile_f16(
                        static_cast<const std::uint16_t*>(im.pre_moe_act_f16.data()),
                        static_cast<std::int32_t*>(im.pre_moe_act_q8_tile.data()),
                        static_cast<float*>(im.pre_moe_act_q8_scales.data()),
                        static_cast<std::size_t>(batch_xmx_rows), ffn_z);
                    q.wait(); im.pre_prof_w0_qa_ms += subprof_now_ms() - wt0; wt0 = subprof_now_ms();
                    kernel_moe_grouped_down_f32(
                        static_cast<const std::int32_t*>(im.pre_moe_act_q8_tile.data()),
                        static_cast<const float*>(im.pre_moe_act_q8_scales.data()),
                        static_cast<const std::uint32_t*>(im.pre_moe_grp_desc.data()),
                        static_cast<const std::int32_t*>(im.pre_moe_grp_tok_ids.data()),
                        static_cast<const std::uint32_t*>(im.pre_moe_tile_grp.data()),
                        static_cast<float*>(im.pre_moe_down_rows.data()),
                        total_tiles, embd, ffn);
                    q.wait(); im.pre_prof_w0_down_ms += subprof_now_ms() - wt0; wt0 = subprof_now_ms();
                }
                if (batch_tail_count > 0) {
                    std::uint16_t* act_tail = static_cast<std::uint16_t*>(im.pre_moe_act_f16.data()) +
                                              static_cast<std::size_t>(batch_xmx_rows) * ffn_z;
                    float* down_tail = static_cast<float*>(im.pre_moe_down_rows.data()) +
                                       static_cast<std::size_t>(batch_xmx_rows) * embd_z;
                    kernel_moe_grouped_tail_gemv_f16(
                        static_cast<const std::uint16_t*>(im.pre_full_mixed_f16.data()),
                        static_cast<const std::uint32_t*>(im.pre_moe_grp_desc.data()),
                        static_cast<const std::uint32_t*>(im.pre_moe_tail_meta.data()),
                        act_tail, down_tail, batch_tail_count, embd, ffn);
                    q.wait(); im.pre_prof_w0_tail_ms += subprof_now_ms() - wt0; wt0 = subprof_now_ms();
                }
                kernel_moe_accum_batch_f32(
                    static_cast<const float*>(im.pre_moe_down_rows.data()),
                    static_cast<const std::int32_t*>(im.pre_full_tok_map.data()),
                    static_cast<const float*>(im.pre_full_sel_w.data()),
                    static_cast<const std::int32_t*>(im.pre_full_touched.data()),
                    static_cast<float*>(im.pre_full_out.data()),
                    static_cast<int>(batch_touched.size()), n_used, embd);
                q.wait(); im.pre_prof_w0_accum_ms += subprof_now_ms() - wt0;
            } else {
            if (batch_xmx_rows > 0 && total_tiles > 0) {
                kernel_moe_gather_pad_f16(static_cast<const std::uint16_t*>(im.pre_full_mixed_f16.data()),
                                          static_cast<const std::int32_t*>(im.pre_moe_grp_tok_ids.data()),
                                          static_cast<std::uint16_t*>(im.pre_moe_x_grp_f16.data()),
                                          batch_xmx_rows, embd);
                kernel_quantize_rows_q8_tile_f16(
                    static_cast<const std::uint16_t*>(im.pre_moe_x_grp_f16.data()),
                    static_cast<std::int32_t*>(im.pre_moe_x_q8_tile.data()),
                    static_cast<float*>(im.pre_moe_x_q8_scales.data()),
                    static_cast<std::size_t>(batch_xmx_rows), embd_z);
                kernel_moe_grouped_gate_up_swiglu_f16(
                    static_cast<const std::int32_t*>(im.pre_moe_x_q8_tile.data()),
                    static_cast<const float*>(im.pre_moe_x_q8_scales.data()),
                    static_cast<const std::uint32_t*>(im.pre_moe_grp_desc.data()),
                    static_cast<const std::int32_t*>(im.pre_moe_grp_tok_ids.data()),
                    static_cast<const std::uint32_t*>(im.pre_moe_tile_grp.data()),
                    static_cast<std::uint16_t*>(im.pre_moe_act_f16.data()),
                    total_tiles, embd, ffn);
                kernel_quantize_rows_q8_tile_f16(
                    static_cast<const std::uint16_t*>(im.pre_moe_act_f16.data()),
                    static_cast<std::int32_t*>(im.pre_moe_act_q8_tile.data()),
                    static_cast<float*>(im.pre_moe_act_q8_scales.data()),
                    static_cast<std::size_t>(batch_xmx_rows), ffn_z);
                kernel_moe_grouped_down_f32(
                    static_cast<const std::int32_t*>(im.pre_moe_act_q8_tile.data()),
                    static_cast<const float*>(im.pre_moe_act_q8_scales.data()),
                    static_cast<const std::uint32_t*>(im.pre_moe_grp_desc.data()),
                    static_cast<const std::int32_t*>(im.pre_moe_grp_tok_ids.data()),
                    static_cast<const std::uint32_t*>(im.pre_moe_tile_grp.data()),
                    static_cast<float*>(im.pre_moe_down_rows.data()),
                    total_tiles, embd, ffn);
            }
            if (batch_tail_count > 0) {
                std::uint16_t* act_tail = static_cast<std::uint16_t*>(im.pre_moe_act_f16.data()) +
                                          static_cast<std::size_t>(batch_xmx_rows) * ffn_z;
                float* down_tail = static_cast<float*>(im.pre_moe_down_rows.data()) +
                                   static_cast<std::size_t>(batch_xmx_rows) * embd_z;
                kernel_moe_grouped_tail_gemv_f16(
                    static_cast<const std::uint16_t*>(im.pre_full_mixed_f16.data()),
                    static_cast<const std::uint32_t*>(im.pre_moe_grp_desc.data()),
                    static_cast<const std::uint32_t*>(im.pre_moe_tail_meta.data()),
                    act_tail, down_tail, batch_tail_count, embd, ffn);
            }
            kernel_moe_accum_batch_f32(
                static_cast<const float*>(im.pre_moe_down_rows.data()),
                static_cast<const std::int32_t*>(im.pre_full_tok_map.data()),
                static_cast<const float*>(im.pre_full_sel_w.data()),
                static_cast<const std::int32_t*>(im.pre_full_touched.data()),
                static_cast<float*>(im.pre_full_out.data()),
                static_cast<int>(batch_touched.size()), n_used, embd);
            } // end if (pre_prof && is_vram) else

            for (int t : batch_touched) tok_to_ti[static_cast<std::size_t>(t)] = -1;
            batch_tok_ids.clear();
            batch_tile_grp.clear();
            batch_tail_meta.clear();
            batch_touched.clear();
            batch_tok_map.clear();
            batch_xmx_rows = 0;
            batch_tail_count = 0;
        };

        // Pass 1: XMX buckets (m_b >= 3 && dims >= 128).
        if (can_xmx) {
            constexpr std::size_t MAX_XMX_PIECE = BATCH_MAX_ROWS;
            for (std::size_t wi = 0; wi < wn; ++wi) {
                const auto& b = buckets[static_cast<std::size_t>(idxs[wi])];
                const std::size_t mb = b.refs.size();
                if (mb < 3) continue;
                for (std::size_t r0 = 0; r0 < mb; r0 += MAX_XMX_PIECE) {
                    const std::size_t pc = std::min(MAX_XMX_PIECE, mb - r0);
                    // Pad each bucket to 16 rows (2 tiles) so paired-tile XMX kernels
                    // always pair tiles from the same expert (2x weight reuse).
                    const std::size_t pad_rows = ((pc + 15) / 16) * 16;
                    if (batch_xmx_rows + static_cast<int>(pad_rows) > BATCH_MAX_ROWS) {
                        flush_batch();
                    }
                    const std::size_t n_tl = pad_rows / 8;
                    for (std::size_t tl = 0; tl < n_tl; ++tl) {
                        batch_tile_grp.push_back(static_cast<std::uint32_t>(wi));
                    }
                    const int row_base = batch_xmx_rows;
                    for (std::size_t r = 0; r < pad_rows; ++r) {
                        if (r < pc) {
                            const auto& pr = b.refs[r0 + r];
                            batch_tok_ids.push_back(pr.first);
                            add_ref(pr.first, pr.second, row_base + static_cast<int>(r));
                        } else {
                            batch_tok_ids.push_back(-1);
                        }
                    }
                    batch_xmx_rows += static_cast<int>(pad_rows);
                }
            }
        }
        // Pass 2: Tail GEMV buckets (m_b <= 2 or dims < 128).
        for (std::size_t wi = 0; wi < wn; ++wi) {
            const auto& b = buckets[static_cast<std::size_t>(idxs[wi])];
            const std::size_t mb = b.refs.size();
            if (can_xmx && mb >= 3) continue;
            for (const auto& pr : b.refs) {
                if (batch_xmx_rows + batch_tail_count >= BATCH_MAX_ROWS) flush_batch();
                const std::uint32_t out_row = static_cast<std::uint32_t>(batch_tail_count++);
                batch_tail_meta.push_back(static_cast<std::uint32_t>(pr.first));
                batch_tail_meta.push_back(out_row);
                batch_tail_meta.push_back(static_cast<std::uint32_t>(wi));
                batch_tail_meta.push_back(0u);
                add_ref(pr.first, pr.second, batch_xmx_rows + static_cast<int>(out_row));
            }
        }
        flush_batch();
        if (im.pre_prof) {
            if (is_vram) im.pre_prof_moe_vram_ms += subprof_now_ms() - tw_d0;
            else im.pre_prof_nv_disp_ms += subprof_now_ms() - tw_d0;
        }
    };

    // ---- Optional CPU-side tiny-bucket tail execution (launched BEFORE Wave 0 to overlap GPU!) ----
    std::vector<int> cpu_tail_tok_list;
    std::vector<float> cpu_tail_acc; // [cpu_tail_tok_list.size() * embd_z]
    std::future<bool> cpu_tail_fut;
    if (!cpu_tail_buckets.empty()) {
        std::vector<int> tok_pos(Nz, -1);
        for (int bi : cpu_tail_buckets) {
            for (const auto& pr : buckets[static_cast<std::size_t>(bi)].refs) {
                if (tok_pos[static_cast<std::size_t>(pr.first)] < 0) {
                    tok_pos[static_cast<std::size_t>(pr.first)] = static_cast<int>(cpu_tail_tok_list.size());
                    cpu_tail_tok_list.push_back(pr.first);
                }
            }
        }
        const std::size_t nt = cpu_tail_tok_list.size();
        std::vector<std::uint16_t> mixed_h(nt * embd_z);
        std::vector<float> sel_w_rows(nt * static_cast<std::size_t>(n_used));
        for (std::size_t i = 0; i < nt; ++i) {
            const int t = cpu_tail_tok_list[i];
            q.memcpy(mixed_h.data() + i * embd_z,
                     static_cast<const std::uint16_t*>(im.pre_full_mixed_f16.data()) +
                         static_cast<std::size_t>(t) * embd_z,
                     embd_z * sizeof(std::uint16_t));
            q.memcpy(sel_w_rows.data() + i * static_cast<std::size_t>(n_used),
                     static_cast<const float*>(im.pre_full_sel_w.data()) +
                         static_cast<std::size_t>(t) * static_cast<std::size_t>(n_used),
                     static_cast<std::size_t>(n_used) * sizeof(float));
        }
        q.wait();
        cpu_tail_acc.assign(nt * embd_z, 0.0f);
        cpu_tail_fut = std::async(std::launch::async, [&, mixed_h = std::move(mixed_h),
                                                       sel_w_rows = std::move(sel_w_rows),
                                                       tok_pos = std::move(tok_pos)]() {
            std::vector<float> xf(embd_z);
            std::vector<float> tmp(embd_z);
            for (int bi : cpu_tail_buckets) {
                const auto& b = buckets[static_cast<std::size_t>(bi)];
                for (const auto& pr : b.refs) {
                    const int ti = tok_pos[static_cast<std::size_t>(pr.first)];
                    const float w = sel_w_rows[static_cast<std::size_t>(ti) * static_cast<std::size_t>(n_used) +
                                               static_cast<std::size_t>(pr.second)];
                    const std::uint16_t* src16 = mixed_h.data() + static_cast<std::size_t>(ti) * embd_z;
                    for (std::size_t c = 0; c < embd_z; ++c) xf[c] = fp16_bits_to_f32(src16[c]);
                    std::fill(tmp.begin(), tmp.end(), 0.0f);
                    if (!im.run_cpu_microbatch(il, {b.ex}, {w}, xf.data(), tmp.data(), embd, ffn)) return false;
                    float* dst = cpu_tail_acc.data() + static_cast<std::size_t>(ti) * embd_z;
                    for (std::size_t c = 0; c < embd_z; ++c) dst[c] += tmp[c];
                }
            }
            return true;
        });
    }

    // ---- Wave 0: all Tier 1 VRAM-resident Q4 experts ----
    const double tv0 = im.pre_prof ? subprof_now_ms() : 0.0;
    if (!wave0_vram.empty()) {
        const std::uint64_t arena_base = reinterpret_cast<std::uint64_t>(im.raw_arena->data());
        std::vector<std::uint64_t> w0_addrs(wave0_vram.size());
        for (std::size_t i = 0; i < wave0_vram.size(); ++i) {
            const int ex = buckets[static_cast<std::size_t>(wave0_vram[i])].ex;
            const int slot = L.expert_slot[static_cast<std::size_t>(ex)];
            w0_addrs[i] = arena_base + L.base_off + static_cast<std::uint64_t>(slot) * L.slot_size;
        }
        dispatch_wave_batched(wave0_vram, w0_addrs, true);
    }

    // ---- Wave 0 Q3: VRAM BMG-Q3 experts unpacked on-GPU into pre_moe_stage_dev (zero PCIe DMA) ----
    if (!wave0_vram_q3.empty()) {
        if (!wave0_vram.empty()) q.wait();
        const std::size_t stage_bytes = static_cast<std::size_t>(STAGE_SLOTS) * L.slot_size;
        if (im.pre_moe_stage_dev.size() < stage_bytes) {
            im.pre_moe_stage_dev = Buffer(stage_bytes);
        }
        if (im.pre_moe_q3_offs_dev.size() < static_cast<std::size_t>(STAGE_SLOTS) * sizeof(std::uint64_t)) {
            im.pre_moe_q3_offs_dev = Buffer(static_cast<std::size_t>(STAGE_SLOTS) * sizeof(std::uint64_t));
        }
        const std::uint64_t stage_dev_base = reinterpret_cast<std::uint64_t>(im.pre_moe_stage_dev.data());
        for (std::size_t w0 = 0; w0 < wave0_vram_q3.size(); w0 += static_cast<std::size_t>(STAGE_SLOTS)) {
            const std::size_t wn = std::min<std::size_t>(static_cast<std::size_t>(STAGE_SLOTS), wave0_vram_q3.size() - w0);
            std::vector<int> w_idxs(wn);
            std::vector<std::uint64_t> w_addrs(wn);
            std::vector<std::uint64_t> q3_offs(wn);
            for (std::size_t si = 0; si < wn; ++si) {
                const int bi = wave0_vram_q3[w0 + si];
                const int ex = buckets[static_cast<std::size_t>(bi)].ex;
                const int q3_sl = L.expert_q3_slot[static_cast<std::size_t>(ex)];
                w_idxs[si] = bi;
                w_addrs[si] = stage_dev_base + si * L.slot_size;
                q3_offs[si] = L.q3_base_off + static_cast<std::uint64_t>(q3_sl) * L.q3_slot_size;
            }
            if (w0 > 0) q.wait();
            q.memcpy(im.pre_moe_q3_offs_dev.data(), q3_offs.data(), wn * sizeof(std::uint64_t)).wait();
            kernel_unpack_bmg_q3_slots_to_q4(
                static_cast<const std::uint8_t*>(im.raw_arena->data()),
                static_cast<const std::uint64_t*>(im.pre_moe_q3_offs_dev.data()),
                static_cast<std::uint8_t*>(im.pre_moe_stage_dev.data()),
                wn,
                L.q3_g_off, L.q3_g_packed_bytes, L.q3_g_scales_bytes,
                L.q3_u_off, L.q3_u_packed_bytes, L.q3_u_scales_bytes,
                L.q3_d_off, L.q3_d_packed_bytes, L.q3_d_scales_bytes,
                L.slot_size,
                L.g_off, L.g_packed_bytes,
                L.u_off, L.u_packed_bytes,
                L.d_off, L.d_packed_bytes);
            dispatch_wave_batched(w_idxs, w_addrs, true);
        }
        q.wait();
    }
    // ---- Wave 0 Q2: VRAM BMG-Q2 experts unpacked on-GPU (x2 scale trick) into Q4 staging ----
    if (!wave0_vram_q2.empty()) {
        if (!wave0_vram.empty() || !wave0_vram_q3.empty()) q.wait();
        const std::size_t stage_bytes = static_cast<std::size_t>(STAGE_SLOTS) * L.slot_size;
        if (im.pre_moe_stage_dev.size() < stage_bytes) im.pre_moe_stage_dev = Buffer(stage_bytes);
        if (im.pre_moe_q3_offs_dev.size() < static_cast<std::size_t>(STAGE_SLOTS) * sizeof(std::uint64_t)) {
            im.pre_moe_q3_offs_dev = Buffer(static_cast<std::size_t>(STAGE_SLOTS) * sizeof(std::uint64_t));
        }
        const std::uint64_t stage_dev_base = reinterpret_cast<std::uint64_t>(im.pre_moe_stage_dev.data());
        for (std::size_t w0 = 0; w0 < wave0_vram_q2.size(); w0 += static_cast<std::size_t>(STAGE_SLOTS)) {
            const std::size_t wn = std::min<std::size_t>(static_cast<std::size_t>(STAGE_SLOTS), wave0_vram_q2.size() - w0);
            std::vector<int> w_idxs(wn);
            std::vector<std::uint64_t> w_addrs(wn);
            std::vector<std::uint64_t> q2_offs(wn);
            for (std::size_t si = 0; si < wn; ++si) {
                const int bi = wave0_vram_q2[w0 + si];
                const int ex = buckets[static_cast<std::size_t>(bi)].ex;
                const int q2_sl = L.expert_q2_slot[static_cast<std::size_t>(ex)];
                w_idxs[si] = bi;
                w_addrs[si] = stage_dev_base + si * L.slot_size;
                q2_offs[si] = L.q2_base_off + static_cast<std::uint64_t>(q2_sl) * L.q2_slot_size;
            }
            if (w0 > 0) q.wait();
            q.memcpy(im.pre_moe_q3_offs_dev.data(), q2_offs.data(), wn * sizeof(std::uint64_t)).wait();
            kernel_unpack_bmg_q2_slots_to_q4(
                static_cast<const std::uint8_t*>(im.raw_arena->data()),
                static_cast<const std::uint64_t*>(im.pre_moe_q3_offs_dev.data()),
                static_cast<std::uint8_t*>(im.pre_moe_stage_dev.data()),
                wn,
                L.q2_g_off, L.q2_g_packed_bytes, L.q2_g_scales_bytes,
                L.q2_u_off, L.q2_u_packed_bytes, L.q2_u_scales_bytes,
                L.q2_d_off, L.q2_d_packed_bytes, L.q2_d_scales_bytes,
                L.slot_size,
                L.g_off, L.g_packed_bytes,
                L.u_off, L.u_packed_bytes,
                L.d_off, L.d_packed_bytes);
            dispatch_wave_batched(w_idxs, w_addrs, true);
        }
        q.wait();
    } else if (!im.pre_prof && !non_vram.empty() && !async_h2d) {
        q.wait();
    }
    const double tnv0 = im.pre_prof ? subprof_now_ms() : 0.0;
    if (im.pre_prof && wave0_vram.empty() && wave0_vram_q3.empty() && wave0_vram_q2.empty())
        im.pre_prof_moe_vram_ms += tnv0 - tv0;

    // ---- Non-VRAM waves (Tier 2/3/4) ----
    if (!non_vram.empty()) {
        const std::size_t stage_slot_sz = im.spill_is_q2 ? L.q2_slot_size : L.slot_size;
        const std::size_t stage_bytes = static_cast<std::size_t>(STAGE_SLOTS) * stage_slot_sz;
        im.pre_moe_stage_host[0].ensure(stage_bytes);
        im.pre_moe_stage_host[1].ensure(stage_bytes);
        if (im.pre_moe_stage_dev.size() < stage_bytes) {
            im.pre_moe_stage_dev = Buffer(stage_bytes);
        }
        if (im.spill_is_q2) {
            const std::size_t q4_stage_bytes = static_cast<std::size_t>(STAGE_SLOTS) * L.slot_size;
            if (im.pre_moe_stage_dev_b.size() < q4_stage_bytes) {
                im.pre_moe_stage_dev_b = Buffer(q4_stage_bytes);
            }
        }
        if (async_h2d) {
            if (im.pre_moe_stage_dev_b.size() < stage_bytes) {
                im.pre_moe_stage_dev_b = Buffer(stage_bytes);
            }
            if (!im.pre_h2d_queue) {
                im.pre_h2d_queue = std::make_unique<sycl::queue>(
                    q.get_context(), q.get_device(), sycl::property::queue::in_order{});
            }
        }

        std::atomic<int> wave_failed{0};
        sycl::event h2d_ev;
        bool has_h2d_ev = false;
        sycl::event dev_busy_ev[2];
        bool has_dev_busy[2] = {false, false};
        int cur_dev = 0;
        struct PendingSlot {
            std::size_t si;
            int bucket_idx;
            bool do_wb;
        };
        std::vector<PendingSlot> pending_slots;
        int pending_parity = 0;
        int cur_parity = 0;
        auto find_disk_meta = [&](int ex, std::uint64_t& off, std::uint32_t& sz) -> bool {
            if (im.spill_is_q2) {
                std::lock_guard<std::mutex> lk(im.exp_q2_disk_mu);
                if (!im.exp_q2_disk_open || il < 0 || il >= im.n_layers || ex < 0 || ex >= im.n_experts) return false;
                const auto& ent = im.exp_q2_disk_index[static_cast<std::size_t>(il) * static_cast<std::size_t>(im.n_experts) +
                                                      static_cast<std::size_t>(ex)];
                if (ent.file_offset == 0 || ent.byte_size != L.q2_slot_size) return false;
                off = ent.file_offset;
                sz = ent.byte_size;
                return true;
            }
#ifdef _WIN32
            std::lock_guard<std::mutex> lk(im.exp_disk_mu);
            if (!im.exp_disk_open || il < 0 || il >= im.n_layers || ex < 0 || ex >= im.n_experts) return false;
            const auto& ent = im.exp_disk_index[static_cast<std::size_t>(il) * static_cast<std::size_t>(im.n_experts) +
                                                 static_cast<std::size_t>(ex)];
            if (ent.file_offset == 0 || ent.byte_size != L.slot_size) return false;
            off = ent.file_offset;
            sz = ent.byte_size;
            return true;
#else
            (void)ex; (void)off; (void)sz;
            return false;
#endif
        };
        // Spill pool protects current-layer slots (spill_evict_before_layer = il), so
        // Tier-2 hits from this layer survive across all waves until the layer completes.
        auto process_one_wave = [&](std::vector<int> w_idxs) {
            const std::size_t wn = w_idxs.size();
            const int parity = cur_parity;
            cur_parity ^= 1;
            const int dev_idx = async_h2d ? cur_dev : 0;
            if (async_h2d) cur_dev ^= 1;
            Buffer& active_dev = (dev_idx == 0) ? im.pre_moe_stage_dev : im.pre_moe_stage_dev_b;
            const std::uint64_t active_dev_base = reinterpret_cast<std::uint64_t>(active_dev.data());
            std::uint8_t* stage_host = im.pre_moe_stage_host[parity].data();
            const std::size_t stg_sz = im.spill_is_q2 ? L.q2_slot_size : L.slot_size;
            const bool q2_mode = im.spill_is_q2;
            std::vector<std::uint64_t> w_addrs(wn);
            std::vector<std::size_t> t4_slots;
            std::vector<std::size_t> host_slots;
            std::vector<std::size_t> disk_slots;
            std::vector<std::uint64_t> disk_offs;
            std::vector<std::size_t> disk_sizes;
            std::vector<std::pair<std::size_t, const std::uint8_t*>> t2_direct;
            t4_slots.reserve(wn);
            host_slots.reserve(wn);
            disk_slots.reserve(wn);
            disk_offs.reserve(wn);
            disk_sizes.reserve(wn);
            t2_direct.reserve(wn);

            if (has_h2d_ev) {
                const double tw_h0 = im.pre_prof ? subprof_now_ms() : 0.0;
                h2d_ev.wait();
                if (im.pre_prof) im.pre_prof_moe_h2d_wait_ms += subprof_now_ms() - tw_h0;
                has_h2d_ev = false;
            }
            for (std::size_t si = 0; si < wn; ++si) {
                const int bi = w_idxs[si];
                const auto& b = buckets[static_cast<std::size_t>(bi)];
                w_addrs[si] = active_dev_base + si * L.slot_size;
                if (b.tier == 2) {
                    std::uint8_t* sp = im.spill_find(il, b.ex);
                    if (sp) {
                        t2_direct.emplace_back(si, sp);
                        if (im.pre_prof) ++im.pre_prof_nv_t2_n;
                        continue;
                    }
                    std::uint64_t off = 0;
                    std::uint32_t sz = 0;
                    if (find_disk_meta(b.ex, off, sz)) {
                        disk_slots.push_back(si);
                        disk_offs.push_back(off);
                        disk_sizes.push_back(sz);
                    } else {
                        t4_slots.push_back(si);
                    }
                } else if (b.tier == 3) {
                    std::uint64_t off = 0;
                    std::uint32_t sz = 0;
                    if (find_disk_meta(b.ex, off, sz)) {
                        disk_slots.push_back(si);
                        disk_offs.push_back(off);
                        disk_sizes.push_back(sz);
                    } else {
                        t4_slots.push_back(si);
                    }
                } else {
                    t4_slots.push_back(si);
                }
            }
            // Parallel positional disk reads (T3 + evicted T2) via overlapped handle.
            if (!disk_slots.empty()) {
                const double ts0 = im.pre_prof ? subprof_now_ms() : 0.0;
#ifdef _WIN32
                if (!im.spill_is_q2 && im.exp_disk_file.overlapped_open() && disk_slots.size() >= 2) {
                    std::atomic<int> dfail{0};
                    im.pool->parallel_for(disk_slots.size(), [&](std::size_t di) {
                        const std::size_t si = disk_slots[di];
                        std::uint8_t* dst = stage_host + si * stg_sz;
                        if (!im.exp_disk_file.read_at_overlapped(disk_offs[di], dst, disk_sizes[di])) {
                            dfail.store(1);
                        }
                    });
                    if (dfail.load() == 0) {
                        if (im.pre_prof) {
                            im.pre_prof_nv_t3_ms += subprof_now_ms() - ts0;
                            im.pre_prof_nv_t3_n += disk_slots.size();
                        }
                        for (std::size_t si : disk_slots) host_slots.push_back(si);
                        disk_slots.clear(); // done — do NOT fall through to sequential path
                    }
                    // else: keep disk_slots populated for the sequential fallback below.
                }
#endif
                if (!disk_slots.empty()) {
                    std::vector<std::size_t> failed_disk;
                    for (std::size_t di = 0; di < disk_slots.size(); ++di) {
                        const std::size_t si = disk_slots[di];
                        const int ex = buckets[static_cast<std::size_t>(w_idxs[si])].ex;
                        std::uint8_t* dst = stage_host + si * stg_sz;
                        const bool ok = im.spill_is_q2
                            ? im.read_q2_expert_from_disk(il, ex, dst, L.q2_slot_size)
                            : im.read_expert_from_disk(il, ex, dst, L.slot_size);
                        if (ok) {
                            host_slots.push_back(si);
                            if (im.pre_prof) ++im.pre_prof_nv_t3_n;
                        } else {
                            failed_disk.push_back(si);
                            t4_slots.push_back(si);
                        }
                    }
                    if (im.pre_prof) im.pre_prof_nv_t3_ms += subprof_now_ms() - ts0;
                    (void)failed_disk;
                }
            }
            // Parallel T4 transcodes (each expert's 3 parts fanned out across the thread pool).
            if (!t4_slots.empty()) {
                const double tt4 = im.pre_prof ? subprof_now_ms() : 0.0;
                wave_failed.store(0);
                im.pool->parallel_for(t4_slots.size() * 3, [&](std::size_t ti) {
                    const std::size_t idx = ti / 3;
                    const int part = static_cast<int>(ti % 3);
                    const std::size_t si = t4_slots[idx];
                    const int ex = buckets[static_cast<std::size_t>(w_idxs[si])].ex;
                    std::uint8_t* dst = stage_host + si * stg_sz;
                    if (!im.transcode_expert_host_part(il, ex, dst, part, false)) {
                        wave_failed.store(1);
                    }
                });
                if (im.pre_prof) {
                    im.pre_prof_nv_t4_ms += subprof_now_ms() - tt4;
                    im.pre_prof_nv_t4_n += t4_slots.size();
                }
                if (wave_failed.load() != 0) return false;
                for (std::size_t si : t4_slots) host_slots.push_back(si);
            }
            // Helper: issue H2D DMA (+ on-GPU Q2->Q4 unpack in Q2 mode).
            if (!async_h2d) {
                const double tw0 = im.pre_prof ? subprof_now_ms() : 0.0;
                q.wait();
                const double td0 = im.pre_prof ? subprof_now_ms() : 0.0;
                if (im.pre_prof) im.pre_prof_nv_wait_ms += td0 - tw0;

                // Flush previous wave's pending writebacks/spill inserts from the OTHER parity buffer.
                for (const auto& p : pending_slots) {
                    const auto& pb = buckets[static_cast<std::size_t>(p.bucket_idx)];
                    const std::uint8_t* src = im.pre_moe_stage_host[pending_parity].data() + p.si * stg_sz;
                    if (p.do_wb && (q2_mode ? im.exp_q2_disk_open : im.exp_disk_open)) {
                        const double wb0 = im.pre_prof ? subprof_now_ms() : 0.0;
                        im.append_expert_to_disk_async(il, pb.ex, src, stg_sz);
                        if (im.pre_prof) {
                            im.pre_prof_disk_wb_ms += subprof_now_ms() - wb0;
                            ++im.pre_prof_disk_wb_n;
                        }
                    }
                    if (im.spill_n_slots > 0) im.spill_insert(il, pb.ex, src, stg_sz);
                    if (arena_ok && im.promo_pending.load() < 64) im.enqueue_promotion(il, pb.ex, urow[pb.ex]);
                }
                pending_slots.clear();
                if (im.pre_prof) im.pre_prof_nv_spill_ms += subprof_now_ms() - td0;

                auto* stage_dev_bytes = static_cast<std::uint8_t*>(active_dev.data());
                if (!q2_mode) {
                    for (const auto& pr : t2_direct) {
                        q.memcpy(stage_dev_bytes + pr.first * L.slot_size, pr.second, L.slot_size);
                    }
                    for (std::size_t si : host_slots) {
                        h2d_ev = q.memcpy(stage_dev_bytes + si * L.slot_size,
                                          stage_host + si * L.slot_size, L.slot_size);
                        has_h2d_ev = true;
                    }
                    dispatch_wave_batched(w_idxs, w_addrs, false);
                } else {
                    // --- Q2 path: upload Q2 into active_dev (q2_slot_size stride), then GPU-unpack -> pre_moe_stage_dev_b (Q4 stride). ---
                    if (im.pre_moe_stage_dev_b.size() < static_cast<std::size_t>(STAGE_SLOTS) * L.slot_size) {
                        im.pre_moe_stage_dev_b = Buffer(static_cast<std::size_t>(STAGE_SLOTS) * L.slot_size);
                    }
                    if (im.pre_moe_q3_offs_dev.size() < static_cast<std::size_t>(STAGE_SLOTS) * sizeof(std::uint64_t)) {
                        im.pre_moe_q3_offs_dev = Buffer(static_cast<std::size_t>(STAGE_SLOTS) * sizeof(std::uint64_t));
                    }
                    std::uint8_t* q2_dev = static_cast<std::uint8_t*>(active_dev.data());
                    std::uint8_t* q4_dev = static_cast<std::uint8_t*>(im.pre_moe_stage_dev_b.data());
                    const std::uint64_t q4_base = reinterpret_cast<std::uint64_t>(q4_dev);
                    for (const auto& pr : t2_direct) {
                        q.memcpy(q2_dev + pr.first * L.q2_slot_size, pr.second, L.q2_slot_size);
                    }
                    std::vector<std::size_t> q2_slot_src(wn, 0);
                    for (const auto& pr : t2_direct) q2_slot_src[pr.first] = 1;
                    for (std::size_t si : host_slots) {
                        q.memcpy(q2_dev + si * L.q2_slot_size,
                                 stage_host + si * L.q2_slot_size, L.q2_slot_size);
                        q2_slot_src[si] = 1;
                    }
                    // Zero unused slots so unpack produces finite zeros (skipped by tok ids anyway).
                    for (std::size_t si = 0; si < wn; ++si) {
                        if (!q2_slot_src[si]) {
                            q.memset(q2_dev + si * L.q2_slot_size, 0, L.q2_slot_size);
                        }
                    }
                    std::vector<std::uint64_t> src_offs(wn);
                    for (std::size_t u = 0; u < wn; ++u) src_offs[u] = u * L.q2_slot_size;
                    q.memcpy(im.pre_moe_q3_offs_dev.data(), src_offs.data(), wn * sizeof(std::uint64_t)).wait();
                    kernel_unpack_bmg_q2_slots_to_q4(
                        q2_dev,
                        static_cast<const std::uint64_t*>(im.pre_moe_q3_offs_dev.data()),
                        q4_dev,
                        wn,
                        L.q2_g_off, L.q2_g_packed_bytes, L.q2_g_scales_bytes,
                        L.q2_u_off, L.q2_u_packed_bytes, L.q2_u_scales_bytes,
                        L.q2_d_off, L.q2_d_packed_bytes, L.q2_d_scales_bytes,
                        L.slot_size,
                        L.g_off, L.g_packed_bytes,
                        L.u_off, L.u_packed_bytes,
                        L.d_off, L.d_packed_bytes);
                    // w_addrs for dispatch: q4_dev + si * L.slot_size
                    std::vector<std::uint64_t> w_q4(wn);
                    for (std::size_t si = 0; si < wn; ++si) w_q4[si] = q4_base + si * L.slot_size;
                    dispatch_wave_batched(w_idxs, w_q4, false);
                }
            } else {
                // Async double-buffered H2D: overlap DMA into active_dev with previous wave on q.
                if (has_dev_busy[dev_idx]) {
                    const double tw0 = im.pre_prof ? subprof_now_ms() : 0.0;
                    dev_busy_ev[dev_idx].wait();
                    if (im.pre_prof) im.pre_prof_nv_wait_ms += subprof_now_ms() - tw0;
                    has_dev_busy[dev_idx] = false;
                }
                sycl::queue& qh = *im.pre_h2d_queue;
                auto* stage_dev_bytes = static_cast<std::uint8_t*>(active_dev.data());
                for (const auto& pr : t2_direct) {
                    h2d_ev = qh.memcpy(stage_dev_bytes + pr.first * stg_sz, pr.second, stg_sz);
                    has_h2d_ev = true;
                }
                for (std::size_t si : host_slots) {
                    h2d_ev = qh.memcpy(stage_dev_bytes + si * stg_sz,
                                       stage_host + si * stg_sz, stg_sz);
                    has_h2d_ev = true;
                }
                // Wait for previous wave on q before flushing its pending spill/disk writebacks
                // and before dispatch_wave_batched overwrites pre_moe_grp_desc.
                const double tw0 = im.pre_prof ? subprof_now_ms() : 0.0;
                q.wait();
                const double td0 = im.pre_prof ? subprof_now_ms() : 0.0;
                if (im.pre_prof) im.pre_prof_nv_wait_ms += td0 - tw0;
                for (const auto& p : pending_slots) {
                    const auto& pb = buckets[static_cast<std::size_t>(p.bucket_idx)];
                    const std::uint8_t* src = im.pre_moe_stage_host[pending_parity].data() + p.si * stg_sz;
                    if (p.do_wb && (q2_mode ? im.exp_q2_disk_open : im.exp_disk_open)) {
                        const double wb0 = im.pre_prof ? subprof_now_ms() : 0.0;
                        im.append_expert_to_disk_async(il, pb.ex, src, stg_sz);
                        if (im.pre_prof) {
                            im.pre_prof_disk_wb_ms += subprof_now_ms() - wb0;
                            ++im.pre_prof_disk_wb_n;
                        }
                    }
                    if (im.spill_n_slots > 0) im.spill_insert(il, pb.ex, src, stg_sz);
                    if (arena_ok && im.promo_pending.load() < 64) im.enqueue_promotion(il, pb.ex, urow[pb.ex]);
                }
                pending_slots.clear();
                if (im.pre_prof) im.pre_prof_nv_spill_ms += subprof_now_ms() - td0;
                if (has_h2d_ev) {
                    const double tw_h0 = im.pre_prof ? subprof_now_ms() : 0.0;
                    h2d_ev.wait();
                    if (im.pre_prof) im.pre_prof_moe_h2d_wait_ms += subprof_now_ms() - tw_h0;
                    has_h2d_ev = false;
                }
                if (q2_mode) {
                    // Async Q2: unpack Q2 staged in active_dev into Q4 at pre_moe_stage_dev_b.
                    if (im.pre_moe_stage_dev_b.size() < static_cast<std::size_t>(STAGE_SLOTS) * L.slot_size) {
                        im.pre_moe_stage_dev_b = Buffer(static_cast<std::size_t>(STAGE_SLOTS) * L.slot_size);
                    }
                    if (im.pre_moe_q3_offs_dev.size() < static_cast<std::size_t>(STAGE_SLOTS) * sizeof(std::uint64_t)) {
                        im.pre_moe_q3_offs_dev = Buffer(static_cast<std::size_t>(STAGE_SLOTS) * sizeof(std::uint64_t));
                    }
                    std::uint8_t* q4_dev = static_cast<std::uint8_t*>(im.pre_moe_stage_dev_b.data());
                    std::vector<std::uint64_t> src_offs(wn);
                    for (std::size_t u = 0; u < wn; ++u) {
                        src_offs[u] = active_dev_base + u * L.q2_slot_size;
                    }
                    q.memcpy(im.pre_moe_q3_offs_dev.data(), src_offs.data(), wn * sizeof(std::uint64_t)).wait();
                    kernel_unpack_bmg_q2_slots_to_q4(
                        static_cast<const std::uint8_t*>(im.raw_arena->data()),
                        nullptr,
                        q4_dev,
                        wn,
                        0, 0, 0, 0, 0, 0, 0, 0, 0,
                        0, 0, 0, 0, 0, 0, 0);
                }
                dispatch_wave_batched(w_idxs, w_addrs, false);
                dev_busy_ev[dev_idx] = q.ext_oneapi_submit_barrier();
                has_dev_busy[dev_idx] = true;
            }
            if (im.pre_prof) ++im.pre_prof_nv_waves;

            // Queue writeback for experts not already on disk before this wave (T4 / T2-miss).
            pending_parity = parity;
            for (std::size_t si = 0; si < wn; ++si) {
                const int bi = w_idxs[si];
                const auto& b = buckets[static_cast<std::size_t>(bi)];
                const bool was_t4 = std::find(t4_slots.begin(), t4_slots.end(), si) != t4_slots.end();
                if (was_t4 || b.tier == 4) {
                    pending_slots.push_back(PendingSlot{si, bi, true});
                }
            }
            return true;
        };
        if (cpu_tail_fut.valid()) {
            // Avoid concurrent access to im.pool between cpu_tail_fut and non_vram T3/T4 pool work.
            if (!cpu_tail_fut.get()) return false;
        }
        for (std::size_t w0 = 0; w0 < non_vram.size(); w0 += static_cast<std::size_t>(STAGE_SLOTS)) {
            const std::size_t wn = std::min<std::size_t>(static_cast<std::size_t>(STAGE_SLOTS), non_vram.size() - w0);
            std::vector<int> w_idxs(non_vram.begin() + static_cast<std::ptrdiff_t>(w0),
                                    non_vram.begin() + static_cast<std::ptrdiff_t>(w0 + wn));
            if (!process_one_wave(std::move(w_idxs))) return false;
        }
        if (has_h2d_ev) {
            const double tw_h0 = im.pre_prof ? subprof_now_ms() : 0.0;
            h2d_ev.wait();
            if (im.pre_prof) im.pre_prof_moe_h2d_wait_ms += subprof_now_ms() - tw_h0;
        }
        q.wait();
        if (!pending_slots.empty()) {
            const double tsp0 = im.pre_prof ? subprof_now_ms() : 0.0;
            const std::size_t stg_sz_final = im.spill_is_q2 ? L.q2_slot_size : L.slot_size;
            for (const auto& p : pending_slots) {
                const auto& pb = buckets[static_cast<std::size_t>(p.bucket_idx)];
                const std::uint8_t* src = im.pre_moe_stage_host[pending_parity].data() + p.si * stg_sz_final;
                if (p.do_wb && (im.spill_is_q2 ? im.exp_q2_disk_open : im.exp_disk_open)) {
                    const double wb0 = im.pre_prof ? subprof_now_ms() : 0.0;
                    im.append_expert_to_disk_async(il, pb.ex, src, stg_sz_final);
                    if (im.pre_prof) {
                        im.pre_prof_disk_wb_ms += subprof_now_ms() - wb0;
                        ++im.pre_prof_disk_wb_n;
                    }
                }
                if (im.spill_n_slots > 0) im.spill_insert(il, pb.ex, src, stg_sz_final);
                if (arena_ok && im.promo_pending.load() < 64) im.enqueue_promotion(il, pb.ex, urow[pb.ex]);
            }
        if (im.pre_prof) im.pre_prof_nv_spill_ms += subprof_now_ms() - tsp0;
        }
    }

    q.wait();
    if (!cpu_tail_tok_list.empty()) {
        if (cpu_tail_fut.valid()) {
            if (!cpu_tail_fut.get()) return false;
        }
        const std::size_t nt = cpu_tail_tok_list.size();
        std::vector<float> row_tmp(embd_z);
        for (std::size_t i = 0; i < nt; ++i) {
            float* dev_row = static_cast<float*>(im.pre_full_out.data()) +
                             static_cast<std::size_t>(cpu_tail_tok_list[i]) * embd_z;
            q.memcpy(row_tmp.data(), dev_row, embd_z * sizeof(float)).wait();
            const float* src = cpu_tail_acc.data() + i * embd_z;
            for (std::size_t c = 0; c < embd_z; ++c) row_tmp[c] += src[c];
            q.memcpy(dev_row, row_tmp.data(), embd_z * sizeof(float)).wait();
        }
    }
    const double t_wave_end = im.pre_prof ? subprof_now_ms() : 0.0;
    if (im.pre_prof) {
        if (!wave0_vram.empty()) im.pre_prof_moe_vram_ms += 0.0; // already accumulated in dispatch
        im.pre_prof_moe_nonvram_ms += t_wave_end - tnv0;
    }

    // ---- Epilogue: combine MoE output (incl. shared expert) into full HC residual stream ----
    const double t_epi0 = im.pre_prof ? subprof_now_ms() : 0.0;
    for (int t0 = 0; t0 < N; t0 += 512) {
        const int m = std::min(512, N - t0);
        kernel_moe_chunk_combine_hc_f32(
            static_cast<const float*>(im.pre_full_out.data()) +
                static_cast<std::size_t>(t0) * embd_z,
            nullptr,
            nullptr,
            static_cast<const float*>(im.pre_full_inject.data()) +
                static_cast<std::size_t>(t0) * static_cast<std::size_t>(hc),
            res_full + static_cast<std::size_t>(t0) * static_cast<std::size_t>(hc) * embd_z,
            m, hc, embd);
    }
    if (im.pre_prof) {
        q.wait();
        const double t_end = subprof_now_ms();
        im.pre_prof_moe_epilogue_ms += t_end - t_epi0;
        im.pre_prof_moe_ms += t_end - t_prof0;
    }
    if (im.df_gpu.ready && il == im.n_layers - 1) {
        // Ingest macro-window taps at the end of the last layer.
        const float* fc_acc = static_cast<const float*>(im.df_gpu.df_fc_acc_dev.data());
        im.df_ingest_fc_rows(fc_acc, im.pre_full_pos0, N, nullptr);
        kernel_zero_f32(static_cast<float*>(im.df_gpu.df_fc_acc_dev.data()),
                        static_cast<std::size_t>(N) * static_cast<std::size_t>(im.df_gpu.hidden));
        q.wait();
    }
    return true;
}

bool Qwen4GpuBackend::prefill_full_end(int N, int hc, int embd, std::vector<float>& last_logits) {
    Impl& im = *impl_;
    if (N <= 0 || N != im.pre_full_N || !im.pre_hc_res_dev.data() || !im.hc_res_dev.data()) return false;
    const double t_prof0 = im.pre_prof ? subprof_now_ms() : 0.0;
    const std::size_t sz_f32 = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd) * sizeof(float);
    const char* src = static_cast<const char*>(im.pre_hc_res_dev.data()) +
                      static_cast<std::size_t>(N - 1) * sz_f32;
    auto& q = get_sycl_queue();
    q.memcpy(im.hc_res_dev.data(), src, sz_f32);
    if (im.pre_prof) { q.wait(); im.pre_prof_end_ms += subprof_now_ms() - t_prof0; }
    last_logits.clear();
    return true;
}

// ----- Phase D (v1.0.5): Native blk.40 MTP & low-M speculative verify -----

bool Qwen4GpuBackend::has_mtp() const {
    return impl_ && impl_->mtp_ready_;
}

int Qwen4GpuBackend::spec_mode() const {
    return impl_ ? impl_->spec_mode_ : 0;
}

int Qwen4GpuBackend::spec_draft_k() const {
    return impl_ ? impl_->spec_draft_k_ : 2;
}

std::int64_t Qwen4GpuBackend::mtp_kv_len() const {
    return impl_ ? impl_->mtp_kv_len_ : 0;
}

void Qwen4GpuBackend::mtp_reset_state() {
    if (!impl_) return;
    Impl& im = *impl_;
    im.clear_mtp_state();
    im.df_reset_state();
    im.verify_safe_cooldown_ = 0;
    auto& q = get_sycl_queue();
    if (im.mtp_pending_h_dev_.size() > 0) q.memset(im.mtp_pending_h_dev_.data(), 0, im.mtp_pending_h_dev_.size());
    if (im.mtp_last_h_dev_.size() > 0) q.memset(im.mtp_last_h_dev_.data(), 0, im.mtp_last_h_dev_.size());
    if (im.mtp_h_ring_dev_.size() > 0) q.memset(im.mtp_h_ring_dev_.data(), 0, im.mtp_h_ring_dev_.size());
    q.wait();
}

void Qwen4GpuBackend::init_dflash(const Model* model, const std::string& gguf_path) {
    if (!impl_ || impl_->df_gpu.ready) return;
    if (impl_->spec_mode_ == 4 && !gguf_path.empty()) {
        if (Impl::glimpse_is_dir_checkpoint(gguf_path)) {
            impl_->load_glimpse_gpu(model, gguf_path);
        } else {
            impl_->load_dflash_gpu(model, gguf_path);
        }
    }
}

void Qwen4GpuBackend::dflash_observe_tokens(const std::int32_t* tokens, std::size_t count) {
    if (!impl_ || !impl_->df_gpu.ready || !impl_->df_gpu.is_glimpse || !tokens || count == 0) return;
    impl_->df_gpu.xe_hash_hist.append(tokens, static_cast<int>(count));
}

void Qwen4GpuBackend::dflash_reset_state() {
    if (impl_) impl_->df_reset_state();
}

bool Qwen4GpuBackend::exl3_active() const {
    return impl_ && impl_->exl3_active;
}

bool Qwen4GpuBackend::has_dflash() const {
    return impl_ && impl_->df_gpu.ready;
}

bool Qwen4GpuBackend::dflash_ingest_taps(int pos0, int N) {
    if (!impl_ || !impl_->df_gpu.ready || N <= 0) return false;
    Impl& im = *impl_;
    const std::size_t H = static_cast<std::size_t>(im.df_gpu.hidden);
    const bool ok = im.df_ingest_fc_rows(
        static_cast<const float*>(im.df_gpu.df_fc_acc_dev.data()), pos0, N, nullptr);
    if (ok) {
        kernel_zero_f32(static_cast<float*>(im.df_gpu.df_fc_acc_dev.data()),
                        static_cast<std::size_t>(N) * H);
    }
    return ok;
}

bool Qwen4GpuBackend::dflash_draft_tokens(std::int64_t anchor_pos, std::int32_t anchor_tok,
                                          int k, std::vector<std::int32_t>& out_drafts,
                                          float temperature, float top_p,
                                          int top_k, std::uint64_t seed,
                                          std::vector<std::vector<std::pair<std::int32_t, float>>>* out_q_sparse) {
    if (!impl_ || !impl_->df_gpu.ready) return false;
    return impl_->df_draft_block(static_cast<int>(anchor_pos), anchor_tok, k, out_drafts,
                                 temperature, top_p, top_k, seed, out_q_sparse);
}

void Qwen4GpuBackend::mtp_sync_last_trunk_h(std::int64_t pos) {
    Impl& im = *impl_;
    if (!im.mtp_ready_ || !im.model || pos < 0 || !im.hc_res_dev.data()) return;
    const auto& cfg = im.model->qwen4_config();
    const int hc = static_cast<int>(cfg.hc_count);
    const int embd = static_cast<int>(cfg.embd_dim);
    const std::size_t hc_bytes = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd) * sizeof(float);
    if (im.hc_res_dev.size() < hc_bytes) return;
    im.ensure_mtp_h_buffers(hc, embd);
    auto& q = get_sycl_queue();
    q.memcpy(im.mtp_pending_h_dev_.data(), im.hc_res_dev.data(), hc_bytes);
    q.memcpy(static_cast<std::uint8_t*>(im.mtp_h_ring_dev_.data()) +
                 static_cast<std::size_t>(pos & 63) * hc_bytes,
             im.hc_res_dev.data(), hc_bytes);
}

bool Qwen4GpuBackend::mtp_prefill_catchup(const std::vector<std::int32_t>& tokens,
                                          std::int64_t pos0, int N) {
    Impl& im = *impl_;
    if (!im.mtp_ready_ || N <= 0) return true;
    if (!im.model || tokens.size() != static_cast<std::size_t>(N) || !im.pre_hc_res_dev.data()) return false;
    const auto& cfg = im.model->qwen4_config();
    const int hc = static_cast<int>(cfg.hc_count);
    const int embd = static_cast<int>(cfg.embd_dim);
    const int hc_lr = static_cast<int>(cfg.hc_low_rank);
    const int n_heads = static_cast<int>(cfg.n_heads);
    const int n_kv = static_cast<int>(cfg.n_kv_heads);
    const int hd = static_cast<int>(cfg.head_dim);
    const int idx_h = static_cast<int>(cfg.indexer_n_head);
    const int idx_dim = static_cast<int>(cfg.indexer_head_dim);
    const int kpool = static_cast<int>(cfg.indexer_kpool);
    const int rope_dim = static_cast<int>(cfg.rope_dim);
    const float rope_theta = cfg.rope_theta;
    const float eps = cfg.rms_eps;
    const std::size_t ec = static_cast<std::size_t>(embd);
    const std::size_t hc_dim = static_cast<std::size_t>(hc) * ec;
    const std::size_t kv_dim = static_cast<std::size_t>(n_kv) * static_cast<std::size_t>(hd);
    const std::size_t hd_f = static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(hd);

    const ResidentW* w_eh = im.mtp_w("nextn.eh_proj.weight");
    const ResidentW* w_q = im.mtp_w("attn_q.weight");
    const ResidentW* w_k = im.mtp_w("attn_k.weight");
    const ResidentW* w_v = im.mtp_w("attn_v.weight");
    const ResidentW* w_ik = im.mtp_w("indexer.k_proj.weight");
    const ResidentW* w_iq = im.mtp_w("indexer.q_proj.weight");
    if (!w_eh || !w_q || !w_k || !w_v) return false;
    const bool do_idx = (idx_h > 0 && idx_dim > 0 && w_ik && w_iq);

    const float* d_enorm = im.mtp_norm_ptr("nextn.enorm.weight", ec);
    const float* d_hnorm = im.mtp_norm_ptr("nextn.hnorm.weight", hc_dim);
    const float* d_hc_anorm = im.mtp_norm_ptr("hc_attn_norm.weight", hc_dim);
    const float* d_qn = im.mtp_norm_ptr("attn_q_norm.weight", static_cast<std::size_t>(hd));
    const float* d_kn = im.mtp_norm_ptr("attn_k_norm.weight", static_cast<std::size_t>(hd));
    const float* d_ikn = do_idx ? im.mtp_norm_ptr("indexer.k_norm.weight", static_cast<std::size_t>(idx_dim)) : nullptr;
    const float* d_iqn = do_idx ? im.mtp_norm_ptr("indexer.q_norm.weight", static_cast<std::size_t>(idx_dim)) : nullptr;
    if (!d_enorm || !d_hnorm || !d_hc_anorm || !d_qn || !d_kn || (do_idx && (!d_ikn || !d_iqn))) return false;

    im.ensure_mtp_h_buffers(hc, embd);
    im.ensure_mtp_kv(static_cast<std::size_t>(pos0 + N), n_kv, hd, idx_dim, kpool, do_idx);
    if (!im.pool) im.pool = std::make_unique<ExpertPool>(std::max(1u, std::thread::hardware_concurrency()));
    auto& q = get_sycl_queue();
    const int SUB = 512;
    const float* trunk_h_all = static_cast<const float*>(im.pre_hc_res_dev.data());

    for (int s0 = 0; s0 < N; s0 += SUB) {
        const int m = std::min(SUB, N - s0);
        const std::size_t mc = static_cast<std::size_t>(m);
        if (im.mtp_emb_f32_.size() < mc * ec * sizeof(float)) im.mtp_emb_f32_ = Buffer(mc * ec * sizeof(float));
        if (im.mtp_h_in_f32_.size() < mc * hc_dim * sizeof(float)) im.mtp_h_in_f32_ = Buffer(mc * hc_dim * sizeof(float));
        if (im.mtp_eh_in_f16_.size() < mc * hc_dim * 2u * sizeof(std::uint16_t)) im.mtp_eh_in_f16_ = Buffer(mc * hc_dim * 2u * sizeof(std::uint16_t));
        if (im.mtp_res_dev_.size() < mc * hc_dim * sizeof(float)) im.mtp_res_dev_ = Buffer(mc * hc_dim * sizeof(float));

        im.pre_emb_host.ensure(mc * ec);
        std::atomic<int> failed{0};
        auto gather_one = [&](std::size_t t) {
            std::vector<float> row_f;
            if (!im.model->load_tensor_f32_rows("token_embd.weight",
                    static_cast<std::uint64_t>(tokens[static_cast<std::size_t>(s0) + t]), 1, row_f) ||
                row_f.size() < ec) {
                failed.store(1);
                return;
            }
            std::memcpy(im.pre_emb_host.data() + t * ec, row_f.data(), ec * sizeof(float));
        };
        if (mc >= 16) im.pool->parallel_for(mc, gather_one);
        else for (std::size_t t = 0; t < mc; ++t) gather_one(t);
        if (failed.load() != 0) return false;
        q.memcpy(im.mtp_emb_f32_.data(), im.pre_emb_host.data(), mc * ec * sizeof(float));

        float* h_in = static_cast<float*>(im.mtp_h_in_f32_.data());
        if (pos0 + s0 == 0) {
            q.memset(h_in, 0, hc_dim * sizeof(float));
        } else if (s0 == 0) {
            q.memcpy(h_in, im.mtp_pending_h_dev_.data(), hc_dim * sizeof(float));
        } else {
            q.memcpy(h_in, trunk_h_all + static_cast<std::size_t>(s0 - 1) * hc_dim, hc_dim * sizeof(float));
        }
        if (m > 1) {
            q.memcpy(h_in + hc_dim, trunk_h_all + static_cast<std::size_t>(s0) * hc_dim,
                     static_cast<std::size_t>(m - 1) * hc_dim * sizeof(float));
        }

        kernel_mtp_eh_input_f32_f16(
            static_cast<const float*>(im.mtp_emb_f32_.data()), h_in, d_enorm, d_hnorm,
            static_cast<std::uint16_t*>(im.mtp_eh_in_f16_.data()), m, hc, embd, eps);
        kernel_linear_q4_w4a8_f16_f32(
            static_cast<const std::uint16_t*>(im.mtp_eh_in_f16_.data()),
            static_cast<const std::uint32_t*>(w_eh->packed.data()),
            static_cast<const std::uint16_t*>(w_eh->scales.data()),
            static_cast<float*>(im.mtp_res_dev_.data()),
            mc * static_cast<std::size_t>(hc), w_eh->cols, w_eh->rows);

        im.prefill_hc_mix_mtp("hc_attn_", d_hc_anorm, static_cast<float*>(im.mtp_res_dev_.data()),
                              m, hc, embd, hc_lr, true, eps, true);

        auto launch_mtp_gemm = [&](const ResidentW* w, Buffer& dst) {
            if (dst.size() < mc * w->rows * sizeof(float)) dst = Buffer(mc * w->rows * sizeof(float));
            kernel_linear_q4_w4a8_f16_f32(static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                                          static_cast<const std::uint32_t*>(w->packed.data()),
                                          static_cast<const std::uint16_t*>(w->scales.data()),
                                          static_cast<float*>(dst.data()), mc, w->cols, w->rows);
        };
        if (do_idx) {
            launch_mtp_gemm(w_ik, im.pre_qsa_idx_raw);
            launch_mtp_gemm(w_iq, im.pre_qsa_idx_q_norm);
            kernel_qsa_copy_idx_raw(static_cast<const float*>(im.pre_qsa_idx_raw.data()),
                                    static_cast<float*>(im.mtp_qsa_.idx_raw->data()),
                                    m, static_cast<std::size_t>(pos0 + s0), idx_dim,
                                    im.mtp_qsa_.idx_raw_cap_tok);
            kernel_qsa_pool_batch_f32(static_cast<const float*>(im.mtp_qsa_.idx_raw->data()),
                                      static_cast<float*>(im.mtp_qsa_.idx_pool->data()),
                                      d_ikn, static_cast<std::size_t>(pos0 + s0), m, idx_dim, kpool,
                                      rope_dim, rope_theta, eps, im.mtp_qsa_.idx_raw_cap_tok);
        }
        launch_mtp_gemm(w_q, im.pre_qsa_qgate);
        launch_mtp_gemm(w_k, im.pre_qsa_kcur);
        launch_mtp_gemm(w_v, im.pre_qsa_vcur);
        if (im.pre_qsa_qnorm.size() < mc * hd_f * sizeof(float)) im.pre_qsa_qnorm = Buffer(mc * hd_f * sizeof(float));
        if (im.pre_qsa_gate_q.size() < mc * hd_f * sizeof(float)) im.pre_qsa_gate_q = Buffer(mc * hd_f * sizeof(float));
        if (im.pre_qsa_knorm.size() < mc * kv_dim * sizeof(float)) im.pre_qsa_knorm = Buffer(mc * kv_dim * sizeof(float));
        if (im.pre_qsa_gated_f16.size() < mc * hd_f * sizeof(std::uint16_t)) im.pre_qsa_gated_f16 = Buffer(mc * hd_f * sizeof(std::uint16_t));
        kernel_qsa_norm_rope_batch_f32(
            do_idx ? static_cast<const float*>(im.pre_qsa_idx_q_norm.data()) : nullptr,
            static_cast<float*>(im.pre_qsa_idx_q_norm.data()),
            static_cast<const float*>(im.pre_qsa_qgate.data()),
            static_cast<float*>(im.pre_qsa_qnorm.data()),
            static_cast<float*>(im.pre_qsa_gate_q.data()),
            static_cast<const float*>(im.pre_qsa_kcur.data()),
            static_cast<float*>(im.pre_qsa_knorm.data()),
            d_iqn, d_qn, d_kn, m, static_cast<std::size_t>(pos0 + s0),
            n_heads, n_kv, hd, do_idx ? idx_h : 0, idx_dim, rope_dim, rope_theta, eps);
        // Write KV cache for catch-up tokens; attn output / FFN are exact no-ops since trunk supplies h.
        if (im.qsa_kv_q8 && im.mtp_qsa_.k_code && im.mtp_qsa_.v_code && im.mtp_qsa_.k_scale && im.mtp_qsa_.v_scale) {
            kernel_qsa_attention_batch_q8(
                static_cast<std::int8_t*>(im.mtp_qsa_.k_code->data()),
                static_cast<std::int8_t*>(im.mtp_qsa_.v_code->data()),
                static_cast<std::uint16_t*>(im.mtp_qsa_.k_scale->data()),
                static_cast<std::uint16_t*>(im.mtp_qsa_.v_scale->data()),
                im.mtp_qsa_.kv_cap_tok,
                static_cast<const float*>(im.pre_qsa_qnorm.data()),
                static_cast<const float*>(im.pre_qsa_knorm.data()),
                static_cast<const float*>(im.pre_qsa_vcur.data()),
                static_cast<const float*>(im.pre_qsa_gate_q.data()),
                nullptr,
                static_cast<std::uint16_t*>(im.pre_qsa_gated_f16.data()),
                m, static_cast<std::size_t>(pos0 + s0), n_heads, n_kv, hd);
        } else {
            kernel_qsa_attention_batch_f32(
                static_cast<float*>(im.mtp_qsa_.k_cache->data()),
                static_cast<float*>(im.mtp_qsa_.v_cache->data()),
                im.mtp_qsa_.kv_cap_tok,
                static_cast<const float*>(im.pre_qsa_qnorm.data()),
                static_cast<const float*>(im.pre_qsa_knorm.data()),
                static_cast<const float*>(im.pre_qsa_vcur.data()),
                static_cast<const float*>(im.pre_qsa_gate_q.data()),
                nullptr,
                static_cast<std::uint16_t*>(im.pre_qsa_gated_f16.data()),
                m, static_cast<std::size_t>(pos0 + s0), n_heads, n_kv, hd);
        }
    }

    const int start_ring = std::max(0, N - 64);
    float* ring_base = static_cast<float*>(im.mtp_h_ring_dev_.data());
    for (int t = start_ring; t < N; ++t) {
        q.memcpy(ring_base + static_cast<std::size_t>((pos0 + t) & 63) * hc_dim,
                 trunk_h_all + static_cast<std::size_t>(t) * hc_dim,
                 hc_dim * sizeof(float));
    }
    q.memcpy(im.mtp_pending_h_dev_.data(),
             trunk_h_all + static_cast<std::size_t>(N - 1) * hc_dim,
             hc_dim * sizeof(float));
    q.wait();
    im.mtp_kv_len_ = pos0 + N;
    return true;
}

bool Qwen4GpuBackend::mtp_draft_step(const std::vector<std::int32_t>& catchup_tokens,
                                     int /*n_catchup_from_verify*/,
                                     std::int32_t draft_in_tok,
                                     std::int64_t pos0,
                                     bool use_last_mtp_h,
                                     bool want_logits,
                                     std::int32_t& out_tok,
                                     std::vector<float>* out_logits) {
    Impl& im = *impl_;
    if (!im.mtp_ready_ || !im.model || !im.mtp_arena_) return false;
    if (!im.lm_head_w) {
        auto it = im.resident.find("output.weight");
        if (it == im.resident.end()) return false;
        im.lm_head_w = &it->second;
    }
    const auto& cfg = im.model->qwen4_config();
    const int hc = static_cast<int>(cfg.hc_count);
    const int embd = static_cast<int>(cfg.embd_dim);
    const int hc_lr = static_cast<int>(cfg.hc_low_rank);
    const int n_heads = static_cast<int>(cfg.n_heads);
    const int n_kv = static_cast<int>(cfg.n_kv_heads);
    const int hd = static_cast<int>(cfg.head_dim);
    const int idx_h = static_cast<int>(cfg.indexer_n_head);
    const int idx_dim = static_cast<int>(cfg.indexer_head_dim);
    const int kpool = static_cast<int>(cfg.indexer_kpool);
    const int top_k = static_cast<int>(cfg.indexer_top_k);
    const int rope_dim = static_cast<int>(cfg.rope_dim);
    const int vocab = static_cast<int>(cfg.vocab_size);
    const int ffn = static_cast<int>(cfg.ffn_exp_dim);
    const int n_exp = static_cast<int>(cfg.n_expert);
    const int n_used = static_cast<int>(cfg.n_expert_used);
    const float rope_theta = cfg.rope_theta;
    const float eps = cfg.rms_eps;
    const std::size_t ec = static_cast<std::size_t>(embd);
    const std::size_t hc_dim = static_cast<std::size_t>(hc) * ec;
    const std::size_t kv_dim = static_cast<std::size_t>(n_kv) * static_cast<std::size_t>(hd);
    const std::size_t hd_f = static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(hd);

    const int M_mtp = use_last_mtp_h ? 1 : (static_cast<int>(catchup_tokens.size()) + 1);
    const std::size_t mc = static_cast<std::size_t>(M_mtp);
    const int last = M_mtp - 1;
    const std::size_t total_tok = static_cast<std::size_t>(pos0) + mc;

    const ResidentW* w_eh = im.mtp_w("nextn.eh_proj.weight");
    const ResidentW* w_q = im.mtp_w("attn_q.weight");
    const ResidentW* w_k = im.mtp_w("attn_k.weight");
    const ResidentW* w_v = im.mtp_w("attn_v.weight");
    const ResidentW* w_o = im.mtp_w("attn_output.weight");
    const ResidentW* w_ik = im.mtp_w("indexer.k_proj.weight");
    const ResidentW* w_iq = im.mtp_w("indexer.q_proj.weight");
    const ResidentW* w_router = im.mtp_w("ffn_gate_inp.weight");
    const ResidentW* w_shg = im.mtp_w("ffn_gate_shexp.weight");
    const ResidentW* w_shu = im.mtp_w("ffn_up_shexp.weight");
    const ResidentW* w_shd = im.mtp_w("ffn_down_shexp.weight");
    if (!w_eh || !w_q || !w_k || !w_v || !w_o || !w_router || !w_shg || !w_shu || !w_shd) return false;
    const bool do_idx = (idx_h > 0 && idx_dim > 0 && w_ik && w_iq);

    const float* d_enorm = im.mtp_norm_ptr("nextn.enorm.weight", ec);
    const float* d_hnorm = im.mtp_norm_ptr("nextn.hnorm.weight", hc_dim);
    const float* d_hc_anorm = im.mtp_norm_ptr("hc_attn_norm.weight", hc_dim);
    const float* d_hc_fnorm = im.mtp_norm_ptr("hc_ffn_norm.weight", hc_dim);
    const float* d_hc_hnorm = im.mtp_norm_ptr("nextn.hc_head_norm.weight", hc_dim);
    const float* d_qn = im.mtp_norm_ptr("attn_q_norm.weight", static_cast<std::size_t>(hd));
    const float* d_kn = im.mtp_norm_ptr("attn_k_norm.weight", static_cast<std::size_t>(hd));
    const float* d_ikn = do_idx ? im.mtp_norm_ptr("indexer.k_norm.weight", static_cast<std::size_t>(idx_dim)) : nullptr;
    const float* d_iqn = do_idx ? im.mtp_norm_ptr("indexer.q_norm.weight", static_cast<std::size_t>(idx_dim)) : nullptr;
    if (!d_enorm || !d_hnorm || !d_hc_anorm || !d_hc_fnorm || !d_hc_hnorm || !d_qn || !d_kn ||
        (do_idx && (!d_ikn || !d_iqn))) return false;

    im.ensure_mtp_h_buffers(hc, embd);
    im.ensure_mtp_kv(total_tok, n_kv, hd, idx_dim, kpool, do_idx);
    im.ensure_verify_buffers(1, hc, embd, n_used, vocab);
    if (im.lm_out_cap < static_cast<std::size_t>(vocab)) {
        im.lm_out_dev = Buffer(static_cast<std::size_t>(vocab) * sizeof(float));
        im.lm_out_host.ensure(static_cast<std::size_t>(vocab));
        im.lm_argmax_dev = Buffer(sizeof(std::int32_t));
        im.lm_argmax_host.ensure(1);
        im.lm_out_cap = static_cast<std::size_t>(vocab);
    }
    if (im.mtp_emb_f32_.size() < mc * ec * sizeof(float)) im.mtp_emb_f32_ = Buffer(mc * ec * sizeof(float));
    if (im.mtp_h_in_f32_.size() < mc * hc_dim * sizeof(float)) im.mtp_h_in_f32_ = Buffer(mc * hc_dim * sizeof(float));
    if (im.mtp_eh_in_f16_.size() < mc * hc_dim * 2u * sizeof(std::uint16_t)) im.mtp_eh_in_f16_ = Buffer(mc * hc_dim * 2u * sizeof(std::uint16_t));
    if (im.mtp_res_dev_.size() < mc * hc_dim * sizeof(float)) im.mtp_res_dev_ = Buffer(mc * hc_dim * sizeof(float));

    im.pre_emb_host.ensure(mc * ec);
    for (int j = 0; j < M_mtp; ++j) {
        const std::int32_t tok = (j == last) ? draft_in_tok : catchup_tokens[static_cast<std::size_t>(j)];
        std::vector<float> row_f;
        if (!im.model->load_tensor_f32_rows("token_embd.weight", static_cast<std::uint64_t>(tok), 1, row_f) ||
            row_f.size() < ec) return false;
        std::memcpy(im.pre_emb_host.data() + static_cast<std::size_t>(j) * ec, row_f.data(), ec * sizeof(float));
    }
    auto& q = get_sycl_queue();
    q.memcpy(im.mtp_emb_f32_.data(), im.pre_emb_host.data(), mc * ec * sizeof(float));

    float* h_in = static_cast<float*>(im.mtp_h_in_f32_.data());
    if (use_last_mtp_h) {
        q.memcpy(h_in, im.mtp_last_h_dev_.data(), hc_dim * sizeof(float));
    } else {
        const float* ring_base = static_cast<const float*>(im.mtp_h_ring_dev_.data());
        for (int j = 0; j < M_mtp; ++j) {
            const std::int64_t p = pos0 + j;
            if (p <= 0) {
                q.memset(h_in + static_cast<std::size_t>(j) * hc_dim, 0, hc_dim * sizeof(float));
            } else {
                q.memcpy(h_in + static_cast<std::size_t>(j) * hc_dim,
                         ring_base + static_cast<std::size_t>((p - 1) & 63) * hc_dim,
                         hc_dim * sizeof(float));
            }
        }
    }

    kernel_mtp_eh_input_f32_f16(
        static_cast<const float*>(im.mtp_emb_f32_.data()), h_in, d_enorm, d_hnorm,
        static_cast<std::uint16_t*>(im.mtp_eh_in_f16_.data()), M_mtp, hc, embd, eps);
    im.linear_low_m(static_cast<const std::uint16_t*>(im.mtp_eh_in_f16_.data()), w_eh,
                    static_cast<float*>(im.mtp_res_dev_.data()),
                    mc * static_cast<std::size_t>(hc), false);

    im.prefill_hc_mix_mtp("hc_attn_", d_hc_anorm, static_cast<float*>(im.mtp_res_dev_.data()),
                          M_mtp, hc, embd, hc_lr, true, eps, false);

    auto launch_mtp_lin = [&](const ResidentW* w, Buffer& dst) {
        if (dst.size() < mc * w->rows * sizeof(float)) dst = Buffer(mc * w->rows * sizeof(float));
        im.linear_low_m(static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()), w,
                        static_cast<float*>(dst.data()), mc, false);
    };
    if (do_idx) {
        launch_mtp_lin(w_ik, im.pre_qsa_idx_raw);
        launch_mtp_lin(w_iq, im.pre_qsa_idx_q_norm);
        kernel_qsa_copy_idx_raw(static_cast<const float*>(im.pre_qsa_idx_raw.data()),
                                static_cast<float*>(im.mtp_qsa_.idx_raw->data()),
                                M_mtp, static_cast<std::size_t>(pos0), idx_dim,
                                im.mtp_qsa_.idx_raw_cap_tok);
        kernel_qsa_pool_batch_f32(static_cast<const float*>(im.mtp_qsa_.idx_raw->data()),
                                  static_cast<float*>(im.mtp_qsa_.idx_pool->data()),
                                  d_ikn, static_cast<std::size_t>(pos0), M_mtp, idx_dim, kpool,
                                  rope_dim, rope_theta, eps, im.mtp_qsa_.idx_raw_cap_tok);
    }
    launch_mtp_lin(w_q, im.pre_qsa_qgate);
    launch_mtp_lin(w_k, im.pre_qsa_kcur);
    launch_mtp_lin(w_v, im.pre_qsa_vcur);
    if (im.pre_qsa_qnorm.size() < mc * hd_f * sizeof(float)) im.pre_qsa_qnorm = Buffer(mc * hd_f * sizeof(float));
    if (im.pre_qsa_gate_q.size() < mc * hd_f * sizeof(float)) im.pre_qsa_gate_q = Buffer(mc * hd_f * sizeof(float));
    if (im.pre_qsa_knorm.size() < mc * kv_dim * sizeof(float)) im.pre_qsa_knorm = Buffer(mc * kv_dim * sizeof(float));
    if (im.pre_qsa_gated_f16.size() < mc * hd_f * sizeof(std::uint16_t)) im.pre_qsa_gated_f16 = Buffer(mc * hd_f * sizeof(std::uint16_t));
    if (im.pre_block_out.size() < ec * sizeof(float)) im.pre_block_out = Buffer(ec * sizeof(float));

    kernel_qsa_norm_rope_batch_f32(
        do_idx ? static_cast<const float*>(im.pre_qsa_idx_q_norm.data()) : nullptr,
        static_cast<float*>(im.pre_qsa_idx_q_norm.data()),
        static_cast<const float*>(im.pre_qsa_qgate.data()),
        static_cast<float*>(im.pre_qsa_qnorm.data()),
        static_cast<float*>(im.pre_qsa_gate_q.data()),
        static_cast<const float*>(im.pre_qsa_kcur.data()),
        static_cast<float*>(im.pre_qsa_knorm.data()),
        d_iqn, d_qn, d_kn, M_mtp, static_cast<std::size_t>(pos0),
        n_heads, n_kv, hd, do_idx ? idx_h : 0, idx_dim, rope_dim, rope_theta, eps);

    const bool need_topk = do_idx && (static_cast<int>(total_tok) > top_k);
    if (need_topk) {
        const std::size_t max_tok = im.mtp_qsa_.kv_cap_tok;
        const std::size_t max_pool = im.mtp_qsa_.idx_pool_cap_blk;
        if (im.pre_qsa_scores.size() < mc * (max_pool + 64) * sizeof(float)) im.pre_qsa_scores = Buffer(mc * (max_pool + 64) * sizeof(float));
        if (im.pre_qsa_mask.size() < mc * max_tok) im.pre_qsa_mask = Buffer(mc * max_tok);
        kernel_qsa_index_topk_mask_batch_f32(
            static_cast<const float*>(im.pre_qsa_idx_q_norm.data()),
            static_cast<const float*>(im.mtp_qsa_.idx_pool->data()),
            static_cast<std::uint8_t*>(im.pre_qsa_mask.data()),
            static_cast<float*>(im.pre_qsa_scores.data()),
            M_mtp, static_cast<std::size_t>(pos0), max_tok, max_pool, idx_h, idx_dim, kpool, top_k);
    }
    if (im.qsa_kv_q8 && im.mtp_qsa_.k_code && im.mtp_qsa_.v_code && im.mtp_qsa_.k_scale && im.mtp_qsa_.v_scale) {
        kernel_qsa_attention_batch_q8(
            static_cast<std::int8_t*>(im.mtp_qsa_.k_code->data()),
            static_cast<std::int8_t*>(im.mtp_qsa_.v_code->data()),
            static_cast<std::uint16_t*>(im.mtp_qsa_.k_scale->data()),
            static_cast<std::uint16_t*>(im.mtp_qsa_.v_scale->data()),
            im.mtp_qsa_.kv_cap_tok,
            static_cast<const float*>(im.pre_qsa_qnorm.data()),
            static_cast<const float*>(im.pre_qsa_knorm.data()),
            static_cast<const float*>(im.pre_qsa_vcur.data()),
            static_cast<const float*>(im.pre_qsa_gate_q.data()),
            need_topk ? static_cast<const std::uint8_t*>(im.pre_qsa_mask.data()) : nullptr,
            static_cast<std::uint16_t*>(im.pre_qsa_gated_f16.data()),
            M_mtp, static_cast<std::size_t>(pos0), n_heads, n_kv, hd);
    } else {
        kernel_qsa_attention_batch_f32(
            static_cast<float*>(im.mtp_qsa_.k_cache->data()),
            static_cast<float*>(im.mtp_qsa_.v_cache->data()),
            im.mtp_qsa_.kv_cap_tok,
            static_cast<const float*>(im.pre_qsa_qnorm.data()),
            static_cast<const float*>(im.pre_qsa_knorm.data()),
            static_cast<const float*>(im.pre_qsa_vcur.data()),
            static_cast<const float*>(im.pre_qsa_gate_q.data()),
            need_topk ? static_cast<const std::uint8_t*>(im.pre_qsa_mask.data()) : nullptr,
            static_cast<std::uint16_t*>(im.pre_qsa_gated_f16.data()),
            M_mtp, static_cast<std::size_t>(pos0), n_heads, n_kv, hd);
    }
    if (!use_last_mtp_h) {
        im.mtp_kv_len_ = pos0 + M_mtp;
    }

    // Isolate the final row for attn_output, FFN/MoE, and head.
    float* res_last = static_cast<float*>(im.mtp_res_dev_.data()) + static_cast<std::size_t>(last) * hc_dim;
    const float* inj_last = static_cast<const float*>(im.pre_inject.data()) + static_cast<std::size_t>(last) * static_cast<std::size_t>(hc);
    kernel_linear_q4_f16_f32(
        static_cast<const std::uint16_t*>(im.pre_qsa_gated_f16.data()) + static_cast<std::size_t>(last) * hd_f,
        static_cast<const std::uint32_t*>(w_o->packed.data()),
        static_cast<const std::uint16_t*>(w_o->scales.data()),
        nullptr, static_cast<float*>(im.pre_block_out.data()), 1, w_o->cols, w_o->rows);
    kernel_hc_combine_f32(res_last, static_cast<const float*>(im.pre_block_out.data()), inj_last, hc, embd);

    im.prefill_hc_mix_mtp("hc_ffn_", d_hc_fnorm, res_last, 1, hc, embd, hc_lr, true, eps, false);

    // blk.40 MoE (LRU VRAM arena; promotes missed experts synchronously).
    im.flush_mtp_slot_table_if_dirty();
    if (im.desc_dev.size() < static_cast<std::size_t>(n_used + 2) * 16u * sizeof(std::uint32_t)) {
        im.desc_dev = Buffer(static_cast<std::size_t>(n_used + 2) * 16u * sizeof(std::uint32_t));
    }
    if (im.moe_meta_dev.size() < 16) im.moe_meta_dev = Buffer(16);
    if (im.verify_router_dev_.size() < static_cast<std::size_t>(n_exp) * sizeof(float)) {
        im.verify_router_dev_ = Buffer(static_cast<std::size_t>(n_exp) * sizeof(float));
    }
    kernel_linear_q4_f16_f32(
        static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
        static_cast<const std::uint32_t*>(w_router->packed.data()),
        static_cast<const std::uint16_t*>(w_router->scales.data()),
        nullptr, static_cast<float*>(im.verify_router_dev_.data()), 1, w_router->cols, w_router->rows);

    const std::uint64_t arena_base = reinterpret_cast<std::uint64_t>(im.mtp_arena_->data());
    const std::uint64_t sh_gp = reinterpret_cast<std::uint64_t>(w_shg->packed.data());
    const std::uint64_t sh_gs = reinterpret_cast<std::uint64_t>(w_shg->scales.data());
    const std::uint64_t sh_up = reinterpret_cast<std::uint64_t>(w_shu->packed.data());
    const std::uint64_t sh_us = reinterpret_cast<std::uint64_t>(w_shu->scales.data());
    const std::uint64_t sh_dp = reinterpret_cast<std::uint64_t>(w_shd->packed.data());
    const std::uint64_t sh_ds = reinterpret_cast<std::uint64_t>(w_shd->scales.data());
    auto run_mtp_router = [&](bool need_host_meta) {
        if (need_host_meta) {
            im.verify_meta_h_[0] = 0; im.verify_meta_h_[1] = 0;
            im.verify_meta_h_[2] = 0; im.verify_meta_h_[3] = 0;
        }
        kernel_moe_router_topk_desc(
            static_cast<const float*>(im.verify_router_dev_.data()),
            static_cast<const std::uint32_t*>(im.mtp_slot_table_dev_.data()),
            static_cast<const float*>(im.pre_hc_mixed_f32.data()),
            im.mtp_gate_inp_shexp_dev_ ? static_cast<const float*>(im.mtp_gate_inp_shexp_dev_->data()) : nullptr,
            static_cast<std::uint32_t*>(im.desc_dev.data()),
            static_cast<std::uint32_t*>(im.moe_meta_dev.data()),
            need_host_meta ? im.verify_sel_h_.data() : nullptr,
            need_host_meta ? im.verify_miss_ids_h_.data() : nullptr,
            need_host_meta ? im.verify_miss_w_h_.data() : nullptr,
            arena_base, 0, 0, im.mtp_slots_.slot_size, 0,
            im.mtp_slots_.g_off, im.mtp_slots_.g_packed_bytes,
            im.mtp_slots_.u_off, im.mtp_slots_.u_packed_bytes,
            im.mtp_slots_.d_off, im.mtp_slots_.d_packed_bytes,
            sh_gp, sh_gs, sh_up, sh_us, sh_dp, sh_ds,
            0.0f, n_used, static_cast<std::uint32_t>(n_exp), static_cast<std::uint32_t>(n_used), embd,
            nullptr, need_host_meta ? im.verify_meta_h_.data() : nullptr,
            0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0);
        if (need_host_meta) q.wait();
    };
    if (im.mtp_slots_.n_slots >= n_exp) {
        // 100% of blk.40 experts resident in VRAM: zero-sync launch.
        run_mtp_router(false);
    } else {
        run_mtp_router(true);
        const int n_miss = static_cast<int>(im.verify_meta_h_[1]);
        if (n_miss > 0) {
            bool promoted_any = false;
            for (int i = 0; i < n_miss; ++i) {
                if (im.promote_mtp_expert_sync(static_cast<int>(im.verify_miss_ids_h_[i]))) {
                    promoted_any = true;
                }
            }
            if (promoted_any) {
                im.flush_mtp_slot_table_if_dirty();
                run_mtp_router(false);
            }
        }
    }
    kernel_moe_bmg_q4_f16_dyn_hc(
        static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
        nullptr, static_cast<const std::uint32_t*>(im.desc_dev.data()),
        static_cast<const std::uint32_t*>(im.moe_meta_dev.data()),
        res_last, static_cast<const float*>(im.pre_inject.data()),
        static_cast<std::size_t>(n_used + 1), ec, static_cast<std::size_t>(ffn), hc);

    q.memcpy(im.mtp_last_h_dev_.data(), res_last, hc_dim * sizeof(float));

    im.prefill_hc_mix_mtp("nextn.hc_head_", d_hc_hnorm, res_last, 1, hc, embd, hc_lr, false, eps, false);
    kernel_linear_q4_f16_f32(
        static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
        static_cast<const std::uint32_t*>(im.lm_head_w->packed.data()),
        static_cast<const std::uint16_t*>(im.lm_head_w->scales.data()),
        nullptr, static_cast<float*>(im.lm_out_dev.data()), 1, im.lm_head_w->cols, im.lm_head_w->rows);

    if (im.mtp_perturb_test_ || want_logits) {
        q.memcpy(im.lm_out_host.data(), im.lm_out_dev.data(),
                 static_cast<std::size_t>(vocab) * sizeof(float)).wait();
        if (im.mtp_perturb_test_) {
            int best = 0;
            float bv = im.lm_out_host[0];
            for (int v = 1; v < vocab; ++v) {
                if (im.lm_out_host[v] > bv) { bv = im.lm_out_host[v]; best = v; }
            }
            im.lm_out_host[best] -= 10000.0f;
        }
        int best = 0;
        float bv = im.lm_out_host[0];
        for (int v = 1; v < vocab; ++v) {
            if (im.lm_out_host[v] > bv) { bv = im.lm_out_host[v]; best = v; }
        }
        out_tok = best;
        if (out_logits) {
            out_logits->assign(im.lm_out_host.data(), im.lm_out_host.data() + vocab);
        }
    } else {
        kernel_argmax_f32_single(static_cast<const float*>(im.lm_out_dev.data()),
                                 static_cast<std::int32_t*>(im.lm_argmax_dev.data()),
                                 static_cast<std::size_t>(vocab));
        q.memcpy(im.lm_argmax_host.data(), im.lm_argmax_dev.data(), sizeof(std::int32_t)).wait();
        out_tok = im.lm_argmax_host[0];
    }
    return true;
}

bool Qwen4GpuBackend::verify_trunk_batch(const std::vector<std::int32_t>& tokens,
                                         std::int64_t pos0,
                                         const std::vector<std::int64_t>& ple_rows_all,
                                         bool want_argmax,
                                         std::vector<std::int32_t>& out_argmax,
                                         std::vector<float>* out_logits) {
    Impl& im = *impl_;
    const int M = static_cast<int>(tokens.size());
    if (!im.model || M <= 0 || M > 32 || pos0 < 0) return false;
    const bool is_wide = (M > 8);
    if (!is_wide && !im.graph_recording && im.exl3_pref_yg_.size() > (2ull << 20)) {
        im.release_exl3_prefill_scratch();
    }
    const auto& cfg = im.model->qwen4_config();
    if (cfg.ffn_shexp_dim != cfg.ffn_exp_dim) return false;
    if (!im.lm_head_w) {
        auto it = im.resident.find("output.weight");
        if (it == im.resident.end()) return false;
        im.lm_head_w = &it->second;
    }
    const int hc = static_cast<int>(cfg.hc_count);
    const int embd = static_cast<int>(cfg.embd_dim);
    const int hc_lr = static_cast<int>(cfg.hc_low_rank);
    const int n_heads = static_cast<int>(cfg.n_heads);
    const int n_kv = static_cast<int>(cfg.n_kv_heads);
    const int hd = static_cast<int>(cfg.head_dim);
    const int idx_h = static_cast<int>(cfg.indexer_n_head);
    const int idx_dim = static_cast<int>(cfg.indexer_head_dim);
    const int kpool = static_cast<int>(cfg.indexer_kpool);
    const int top_k = static_cast<int>(cfg.indexer_top_k);
    const int rope_dim = static_cast<int>(cfg.rope_dim);
    const int vocab = static_cast<int>(cfg.vocab_size);
    const int ffn = static_cast<int>(cfg.ffn_exp_dim);
    const int n_exp = static_cast<int>(cfg.n_expert);
    const int n_used = static_cast<int>(cfg.n_expert_used);
    const int n_k = static_cast<int>(cfg.ssm_group_count);
    const int n_v = static_cast<int>(cfg.ssm_dt_rank);
    const int S = static_cast<int>(cfg.ssm_state_size);
    const int d_conv = static_cast<int>(cfg.ssm_conv_kernel);
    const int ngram = static_cast<int>(cfg.ple_ngram_size);
    const int kern = static_cast<int>(cfg.ple_conv_kernel);
    const int n_heads_ple = static_cast<int>(cfg.ple_n_heads);
    const int hd_ple = static_cast<int>(cfg.ple_head_dim);
    const float rope_theta = cfg.rope_theta;
    const float eps = cfg.rms_eps;
    const std::size_t mc = static_cast<std::size_t>(M);
    const std::size_t ec = static_cast<std::size_t>(embd);
    const std::size_t hc_dim = static_cast<std::size_t>(hc) * ec;
    const std::size_t kv_dim = static_cast<std::size_t>(n_kv) * static_cast<std::size_t>(hd);
    const std::size_t hd_f = static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(hd);
    const int key_dim = n_k * S;
    const int val_dim = n_v * S;
    const int qkv_dim = 2 * key_dim + val_dim;
    const int z_dim = val_dim;
    const int qkvz_rows = qkv_dim + z_dim;
    const int conv_channels = qkv_dim;
    const int hist_rows = std::max(0, d_conv - 1);

    im.ensure_gdn_pools(n_v, S, conv_channels, hist_rows);
    // Ensure PLE dev state exists before verify_ple_hist_ sizing.
    for (std::int64_t pl_idx : cfg.ple_layers) {
        const int il = static_cast<int>(pl_idx);
        if (il < 0 || il >= im.n_layers) continue;
        if (!im.resolve_ple_dev(il)) return false;
        auto& mut = im.ple_dev[static_cast<std::size_t>(il)];
        const std::size_t ph_floats = static_cast<std::size_t>(std::max(0, kern - 1) * std::max(ngram, 1) > 0
                                                               ? (kern - 1) * ngram : 1) * hc_dim;
        if (!mut.norm_key_dev) {
            std::vector<float> vk, vq, vc, vw;
            const std::string p = "blk." + std::to_string(il) + ".";
            if (!im.load_model_f32_vec(p + "ple_norm_key.weight", vk) ||
                !im.load_model_f32_vec(p + "ple_norm_query.weight", vq) ||
                !im.load_model_f32_vec(p + "ple_norm_conv.weight", vc) ||
                !im.load_model_f32_vec(p + "ple_conv1d.weight", vw)) return false;
            mut.norm_key_dev = std::make_unique<Buffer>(hc_dim * sizeof(float));
            mut.norm_key_dev->host_to_device(vk.data(), hc_dim * sizeof(float));
            mut.norm_query_dev = std::make_unique<Buffer>(hc_dim * sizeof(float));
            mut.norm_query_dev->host_to_device(vq.data(), hc_dim * sizeof(float));
            mut.norm_conv_dev = std::make_unique<Buffer>(hc_dim * sizeof(float));
            mut.norm_conv_dev->host_to_device(vc.data(), hc_dim * sizeof(float));
            mut.conv_w_dev = std::make_unique<Buffer>(hc_dim * static_cast<std::size_t>(std::max(kern, 1)) * sizeof(float));
            mut.conv_w_dev->host_to_device(vw.data(), hc_dim * static_cast<std::size_t>(std::max(kern, 1)) * sizeof(float));
        }
        if (!mut.hist_dev || mut.hist_cap < static_cast<int>(ph_floats)) {
            mut.hist_dev = std::make_unique<Buffer>(ph_floats * sizeof(float));
            mut.hist_cap = static_cast<int>(ph_floats);
            get_sycl_queue().memset(mut.hist_dev->data(), 0, ph_floats * sizeof(float)).wait();
        }
        if (mut.gated_cap < hc_dim) {
            mut.gated_scratch = Buffer(hc_dim * sizeof(float));
            mut.normed_scratch = Buffer(hc_dim * sizeof(float));
            mut.gated_cap = hc_dim;
            mut.normed_cap = hc_dim;
        }
    }
    im.ensure_verify_buffers(M, hc, embd, n_used, vocab);
    im.wide_verify_active_ = is_wide;
    if (is_wide) {
        im.wide_verify_M_ = M;
        im.wide_verify_pos0_ = pos0;
        Impl::compute_wide_cp_m(M, im.wide_verify_cp_m_);
        im.wide_verify_tokens_ = tokens;
        im.wide_verify_ple_rows_ = ple_rows_all;
    }
    if (im.df_gpu.ready) {
        const std::size_t H = static_cast<std::size_t>(im.df_gpu.hidden);
        if (im.df_gpu.norm_f16_dev.size() < 8u * H * sizeof(std::uint16_t)) {
            im.df_gpu.norm_f16_dev = Buffer(1024u * H * sizeof(std::uint16_t));
        }
        if (im.df_gpu.df_tap_work_dev.size() < 8u * H * sizeof(float)) {
            im.df_gpu.df_tap_work_dev = Buffer(512u * H * sizeof(float));
        }
        if (im.df_gpu.df_tap_out_dev.size() < 8u * H * sizeof(float)) {
            im.df_gpu.df_tap_out_dev = Buffer(512u * H * sizeof(float));
        }
        const std::size_t need_va = std::max<std::size_t>(mc, 8u) * H * sizeof(float);
        if (im.df_gpu.verify_acc_dev.size() < need_va) {
            im.clear_graphs();
            im.df_gpu.verify_acc_dev = Buffer(need_va);
        }
    }
    im.flush_slot_table_if_dirty();
    auto& q = get_sycl_queue();

    // Gather token embeddings [M, embd]; always reserve for MAX_VERIFY_M=8 so adaptive M never reallocates graph buffers.
    const std::size_t max_mc = std::max<std::size_t>(mc, 8u);
    im.verify_emb_host_.ensure(max_mc * ec);
    for (int m = 0; m < M; ++m) {
        std::vector<float> row_f;
        if (!im.model->load_tensor_f32_rows("token_embd.weight", static_cast<std::uint64_t>(tokens[static_cast<std::size_t>(m)]), 1, row_f) ||
            row_f.size() < ec) return false;
        std::memcpy(im.verify_emb_host_.data() + static_cast<std::size_t>(m) * ec, row_f.data(), ec * sizeof(float));
    }

    // Pre-gather PLE embeddings if model has PLE layers (reserve MAX_VERIFY_M=8).
    const bool has_ple = !cfg.ple_layers.empty();
    const std::size_t ple_in = static_cast<std::size_t>(n_heads_ple) * static_cast<std::size_t>(hd_ple);
    bool verify_buf_grown = false;
    auto grow_buf = [&](Buffer& b, std::size_t need) {
        if (b.size() < need) {
            im.clear_graphs();
            b = Buffer(need);
            verify_buf_grown = true;
        }
    };
    if (has_ple) {
        if (ple_rows_all.size() < mc * static_cast<std::size_t>(n_heads_ple)) return false;
        im.verify_ple_emb_h_.ensure(max_mc * ple_in);
        grow_buf(im.verify_ple_emb_dev_, max_mc * ple_in * sizeof(float));
        grow_buf(im.verify_ple_key_dev_, max_mc * hc_dim * sizeof(float));
        grow_buf(im.verify_ple_val_dev_, max_mc * ec * sizeof(float));
        grow_buf(im.pre_ple_emb_f32, max_mc * ple_in * sizeof(std::uint16_t));
        for (int m = 0; m < M; ++m) {
            if (!ple_gather_emb(ple_rows_all.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(n_heads_ple),
                                n_heads_ple, hd_ple, im.verify_ple_emb_h_.data() + static_cast<std::size_t>(m) * ple_in)) {
                return false;
            }
        }
    }
    if (out_logits) {
        im.verify_logits_host_.ensure(max_mc * static_cast<std::size_t>(vocab));
    }

    // Ensure GDN/QSA scratch buffers sized for MAX_VERIFY_M=8 (never reallocate across adaptive M).
    grow_buf(im.verify_gdn_qkvz_, max_mc * static_cast<std::size_t>(qkvz_rows) * sizeof(float));
    grow_buf(im.verify_gdn_ba_, max_mc * static_cast<std::size_t>(2 * n_v) * sizeof(float));
    grow_buf(im.verify_gdn_qn_, max_mc * static_cast<std::size_t>(key_dim) * sizeof(float));
    grow_buf(im.verify_gdn_kn_, max_mc * static_cast<std::size_t>(key_dim) * sizeof(float));
    grow_buf(im.verify_gdn_vc_, max_mc * static_cast<std::size_t>(val_dim) * sizeof(float));
    grow_buf(im.verify_gdn_beta_, max_mc * static_cast<std::size_t>(n_v) * sizeof(float));
    grow_buf(im.verify_gdn_gate_, max_mc * static_cast<std::size_t>(n_v) * sizeof(float));
    grow_buf(im.verify_gdn_oh_, max_mc * static_cast<std::size_t>(val_dim) * sizeof(float));
    grow_buf(im.verify_gdn_out_f16_, max_mc * static_cast<std::size_t>(val_dim) * sizeof(std::uint16_t));
    grow_buf(im.pre_block_out, max_mc * ec * sizeof(float));
    grow_buf(im.pre_qsa_qnorm, max_mc * hd_f * sizeof(float));
    grow_buf(im.pre_qsa_gate_q, max_mc * hd_f * sizeof(float));
    grow_buf(im.pre_qsa_knorm, max_mc * kv_dim * sizeof(float));
    grow_buf(im.pre_qsa_gated_f16, max_mc * hd_f * sizeof(std::uint16_t));
    if (verify_buf_grown) im.clear_graphs();

    const std::size_t total_tok = static_cast<std::size_t>(pos0) + mc;
    const std::size_t kp_sz = static_cast<std::size_t>(std::max(kpool, 1));
    const std::uint64_t vram_base = im.raw_arena ? reinterpret_cast<std::uint64_t>(im.raw_arena->data()) : 0ull;
    const std::uint64_t spill_base = im.spill_pool.data() ? reinterpret_cast<std::uint64_t>(im.spill_pool.data()) : 0ull;
    const std::size_t max_u = mc * static_cast<std::size_t>(n_used) + 1u;

    // Pre-allocate all layer static weights, norms, KV caches, and scratch BEFORE any graph capture.
    std::size_t min_qsa_kv_cap = SIZE_MAX;
    std::size_t min_qsa_mask_cap = SIZE_MAX;
    for (int il = 0; il < im.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        im.ensure_trunk_hc_norm(p + "hc_attn_", hc_dim);
        im.ensure_trunk_hc_norm(p + "hc_ffn_", hc_dim);
        im.resolve_moe_static(il, ec);
        const bool is_rec = (il < static_cast<int>(cfg.is_recurrent.size())) && cfg.is_recurrent[static_cast<std::size_t>(il)] != 0;
        if (is_rec) {
            if (im.gdn_static.size() <= static_cast<std::size_t>(il) || !im.gdn_static[static_cast<std::size_t>(il)].buf) {
                std::vector<float> vcw, vdt, va, vn;
                if (!im.load_model_f32_vec(p + "ssm_conv1d.weight", vcw) ||
                    !im.load_model_f32_vec(p + "ssm_dt.bias", vdt) ||
                    !im.load_model_f32_vec(p + "ssm_a", va) ||
                    !im.load_model_f32_vec(p + "ssm_norm.weight", vn)) return false;
                if (!im.resolve_gdn_static(il, vcw.data(), vdt.data(), va.data(), vn.data(),
                                           conv_channels, d_conv, n_v, S)) return false;
            }
        } else {
            const Impl::QsaFullState* qs = im.resolve_qsa_full(il);
            if (!qs) return false;
            Impl::QsaFullState& mut_qs = im.qsa_full[static_cast<std::size_t>(il)];
            const bool do_idx = (idx_h > 0 && idx_dim > 0 && qs->w_idx_k && qs->w_idx_q);
            if (mut_qs.kv_cap_tok < total_tok) {
                std::size_t cap = std::max<std::size_t>(512, mut_qs.kv_cap_tok);
                while (cap < total_tok) cap += std::max<std::size_t>(512, cap / 2u);
                cap = (cap + 511u) & ~std::size_t(511u);
                const std::size_t need_blk = (cap / kp_sz) + 32;
                const std::size_t ring_tok = ((std::max<std::size_t>(1024u, 512u + kp_sz) + kp_sz - 1u) / kp_sz) * kp_sz;
                if (!mut_qs.idx_raw || mut_qs.idx_raw_cap_tok < ring_tok) {
                    mut_qs.idx_raw = std::make_unique<Buffer>(ring_tok * static_cast<std::size_t>(std::max(idx_dim, 1)) * sizeof(float));
                    mut_qs.idx_raw_cap_tok = ring_tok;
                }
                const std::size_t ip_eb = im.qsa_idx_fp16 ? sizeof(std::uint16_t) : sizeof(float);
                auto new_pool = std::make_unique<Buffer>(need_blk * static_cast<std::size_t>(std::max(idx_dim, 1)) * ip_eb);
                if (mut_qs.idx_pool && mut_qs.idx_pool_cap_blk > 0 && pos0 > 0) {
                    const std::size_t cp_blk = std::min<std::size_t>(static_cast<std::size_t>(pos0) / kp_sz, mut_qs.idx_pool_cap_blk);
                    if (cp_blk > 0) q.memcpy(new_pool->data(), mut_qs.idx_pool->data(), cp_blk * static_cast<std::size_t>(idx_dim) * ip_eb);
                }
                const std::size_t ng = (static_cast<std::size_t>(hd) + 63u) / 64u;
                const std::size_t sc_pt = static_cast<std::size_t>(std::max(n_kv, 1)) * std::max<std::size_t>(ng, 1);
                std::unique_ptr<Buffer> nk, nv, nkc, nvc, nks, nvs;
                if (im.qsa_kv_q8) {
                    nkc = std::make_unique<Buffer>(cap * kv_dim);
                    nvc = std::make_unique<Buffer>(cap * kv_dim);
                    nks = std::make_unique<Buffer>(cap * sc_pt * 2);
                    nvs = std::make_unique<Buffer>(cap * sc_pt * 2);
                    if (mut_qs.k_code && mut_qs.v_code && mut_qs.kv_cap_tok > 0 && pos0 > 0) {
                        const std::size_t ct = std::min<std::size_t>(static_cast<std::size_t>(pos0), mut_qs.kv_cap_tok);
                        q.memcpy(nkc->data(), mut_qs.k_code->data(), ct * kv_dim);
                        q.memcpy(nvc->data(), mut_qs.v_code->data(), ct * kv_dim);
                        if (mut_qs.k_scale && mut_qs.v_scale) {
                            q.memcpy(nks->data(), mut_qs.k_scale->data(), ct * sc_pt * 2);
                            q.memcpy(nvs->data(), mut_qs.v_scale->data(), ct * sc_pt * 2);
                        }
                    }
                } else {
                    nk = std::make_unique<Buffer>(cap * kv_dim * sizeof(float));
                    nv = std::make_unique<Buffer>(cap * kv_dim * sizeof(float));
                    if (mut_qs.k_cache && mut_qs.v_cache && mut_qs.kv_cap_tok > 0 && pos0 > 0) {
                        const std::size_t cp = std::min<std::size_t>(static_cast<std::size_t>(pos0), mut_qs.kv_cap_tok) * kv_dim * sizeof(float);
                        q.memcpy(nk->data(), mut_qs.k_cache->data(), cp);
                        q.memcpy(nv->data(), mut_qs.v_cache->data(), cp);
                    }
                }
                q.wait();
                mut_qs.idx_pool = std::move(new_pool);
                mut_qs.idx_pool_cap_blk = need_blk;
                mut_qs.k_cache = std::move(nk); mut_qs.v_cache = std::move(nv);
                mut_qs.k_code = std::move(nkc); mut_qs.v_code = std::move(nvc);
                mut_qs.k_scale = std::move(nks); mut_qs.v_scale = std::move(nvs);
                mut_qs.kv_cap_tok = cap;
                mut_qs.keep_mask_dev = Buffer(cap);
                mut_qs.mask_cap = cap;
                if (do_idx && (!mut_qs.idx_scores || mut_qs.idx_scores_cap < need_blk)) {
                    mut_qs.idx_scores = std::make_unique<Buffer>(need_blk * sizeof(float));
                    mut_qs.idx_scores_cap = need_blk;
                }
                const std::size_t need_sg = 8u * static_cast<std::size_t>(std::max(1, top_k / std::max(kpool, 1)));
                if (do_idx && mut_qs.sel_groups_cap < need_sg) {
                    mut_qs.sel_groups_dev = Buffer(need_sg * sizeof(std::int32_t));
                    mut_qs.sel_groups_cap = need_sg;
                }
                im.clear_graphs();
            }
            if (do_idx && !mut_qs.idx_k_norm_dev) {
                std::vector<float> v;
                if (!im.load_model_f32_vec(p + "indexer.k_norm.weight", v)) return false;
                mut_qs.idx_k_norm_dev = std::make_unique<Buffer>(static_cast<std::size_t>(idx_dim) * sizeof(float));
                mut_qs.idx_k_norm_dev->host_to_device(v.data(), static_cast<std::size_t>(idx_dim) * sizeof(float));
            }
            if (do_idx && !mut_qs.idx_q_norm_dev_w) {
                std::vector<float> v;
                if (!im.load_model_f32_vec(p + "indexer.q_norm.weight", v)) return false;
                mut_qs.idx_q_norm_dev_w = std::make_unique<Buffer>(static_cast<std::size_t>(idx_dim) * sizeof(float));
                mut_qs.idx_q_norm_dev_w->host_to_device(v.data(), static_cast<std::size_t>(idx_dim) * sizeof(float));
            }
            if (!mut_qs.attn_q_norm_dev) {
                std::vector<float> v;
                if (!im.load_model_f32_vec(p + "attn_q_norm.weight", v)) return false;
                mut_qs.attn_q_norm_dev = std::make_unique<Buffer>(static_cast<std::size_t>(hd) * sizeof(float));
                mut_qs.attn_q_norm_dev->host_to_device(v.data(), static_cast<std::size_t>(hd) * sizeof(float));
            }
            if (!mut_qs.attn_k_norm_dev) {
                std::vector<float> v;
                if (!im.load_model_f32_vec(p + "attn_k_norm.weight", v)) return false;
                mut_qs.attn_k_norm_dev = std::make_unique<Buffer>(static_cast<std::size_t>(hd) * sizeof(float));
                mut_qs.attn_k_norm_dev->host_to_device(v.data(), static_cast<std::size_t>(hd) * sizeof(float));
            }
            if (do_idx) {
                const std::size_t need_sc = max_mc * (mut_qs.idx_pool_cap_blk + 64) * sizeof(float);
                if (im.pre_qsa_scores.size() < need_sc) {
                    im.clear_graphs();
                    im.pre_qsa_scores = Buffer(need_sc);
                    verify_buf_grown = true;
                }
                const std::size_t need_mk = max_mc * mut_qs.kv_cap_tok;
                if (im.pre_qsa_mask.size() < need_mk) {
                    im.clear_graphs();
                    im.pre_qsa_mask = Buffer(need_mk);
                    verify_buf_grown = true;
                }
                grow_buf(im.pre_qsa_idx_raw, max_mc * static_cast<std::size_t>(idx_dim) * sizeof(float));
                grow_buf(im.pre_qsa_idx_q_norm, max_mc * static_cast<std::size_t>(idx_h * idx_dim) * sizeof(float));
            }
            grow_buf(im.pre_qsa_qgate, max_mc * static_cast<std::size_t>(qs->wq->rows) * sizeof(float));
            grow_buf(im.pre_qsa_kcur, max_mc * static_cast<std::size_t>(qs->wk->rows) * sizeof(float));
            grow_buf(im.pre_qsa_vcur, max_mc * static_cast<std::size_t>(qs->wv->rows) * sizeof(float));
            min_qsa_kv_cap = std::min(min_qsa_kv_cap, mut_qs.kv_cap_tok);
            min_qsa_mask_cap = std::min(min_qsa_mask_cap, mut_qs.mask_cap);
        }
    }
    if (verify_buf_grown) im.clear_graphs();
    if (min_qsa_kv_cap == SIZE_MAX) min_qsa_kv_cap = 0;
    if (min_qsa_mask_cap == SIZE_MAX) min_qsa_mask_cap = 0;
    im.ensure_trunk_hc_norm("output_hc_", hc_dim);
    static const bool lm_fused_top64_v = []() {
        const char* e = bm_getenv_cstr("BATTLEMAGE_LM_FUSED_TOP64");
        return !e || e[0] != '0';
    }();
    const bool use_lm_top64_v = lm_fused_top64_v && im.zero_d2h && out_logits && !want_argmax &&
                                M >= 1 && M <= 32 && im.lm_head_w != nullptr;
    if (use_lm_top64_v) {
        const std::size_t need_t64 = max_mc * 64u;
        if (im.lm_top64_val_dev.size() < need_t64 * sizeof(float)) {
            im.clear_graphs();
            im.lm_top64_val_dev = Buffer(need_t64 * sizeof(float));
            im.lm_top64_idx_dev = Buffer(need_t64 * sizeof(std::int32_t));
        }
        im.lm_top64_val_host.ensure(need_t64);
        im.lm_top64_idx_host.ensure(need_t64);
    }
    auto scatter_top64_v = [&]() {
        if (!out_logits) return;
        out_logits->assign(mc * static_cast<std::size_t>(vocab), -std::numeric_limits<float>::infinity());
        for (int r = 0; r < M; ++r) {
            float* dst = out_logits->data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(vocab);
            const std::size_t base = static_cast<std::size_t>(r) * 64u;
            for (int k = 0; k < 64; ++k) {
                const std::int32_t id = im.lm_top64_idx_host[base + static_cast<std::size_t>(k)];
                if (id >= 0 && static_cast<std::size_t>(id) < static_cast<std::size_t>(vocab)) {
                    dst[static_cast<std::size_t>(id)] = im.lm_top64_val_host[base + static_cast<std::size_t>(k)];
                }
            }
        }
    };
    const std::size_t sc_mc = std::min<std::size_t>(mc, 8u);
    const std::size_t sc_max_u = sc_mc * static_cast<std::size_t>(n_used) + 1u;
    const std::size_t need_verify_scratch = std::max<std::size_t>(16ull << 20,
        ((sc_max_u * sc_mc * static_cast<std::size_t>(ffn) * sizeof(std::uint16_t) + 63u) & ~std::size_t{63}) +
        ((sc_max_u * sc_mc * static_cast<std::size_t>(embd) * sizeof(float) + 63u) & ~std::size_t{63}) + 65536ull);
    if (sycl_scratch_capacity() < need_verify_scratch) {
        im.clear_graphs();
        ensure_sycl_scratch_capacity(need_verify_scratch);
    }
    im.pos_pinned.ensure(1);
    im.pos_pinned[0] = pos0;
    im.moe_miss_flag_pinned.ensure(1);
    im.moe_miss_flag_pinned[0] = 0;

    auto run_pass = [&](bool safe_mode, bool graph_mode) -> bool {
        if (graph_mode) {
            q.memcpy(im.verify_emb_f32_.data(), im.verify_emb_host_.data(), mc * ec * sizeof(float));
            if (has_ple) {
                kernel_f32_to_f16_from_host(im.verify_ple_emb_h_.data(),
                                            static_cast<std::uint16_t*>(im.pre_ple_emb_f32.data()), mc * ple_in);
            }
        } else {
            q.memcpy(im.verify_emb_f32_.data(), im.verify_emb_host_.data(), mc * ec * sizeof(float));
            if (has_ple) {
                q.memcpy(im.verify_ple_emb_dev_.data(), im.verify_ple_emb_h_.data(), mc * ple_in * sizeof(float));
                kernel_cast_f32_to_f16(static_cast<const float*>(im.verify_ple_emb_dev_.data()),
                                       static_cast<std::uint16_t*>(im.pre_ple_emb_f32.data()), mc * ple_in);
            }
            im.moe_miss_flag_pinned[0] = 0;
        }
        kernel_hc_broadcast_batch_f32(static_cast<const float*>(im.verify_emb_f32_.data()),
                                      static_cast<float*>(im.verify_res_dev_.data()), M, hc, embd);
        float* res_ptr = static_cast<float*>(im.verify_res_dev_.data());
        if (im.df_gpu.ready) {
            kernel_zero_f32(static_cast<float*>(im.df_gpu.verify_acc_dev.data()),
                            static_cast<std::size_t>(M) * static_cast<std::size_t>(im.df_gpu.hidden));
        }
        if (is_wide) {
            // Save pre-verify state into slot 0 (GDN) and verify_ple_pre_hist_ (PLE)
            // before any chunk writes into ping-pong slots 6/7 or checkpoints 1..5.
            const Buffer& src_st = (im.state_bank == 1) ? im.gdn_state_snap_pool : im.gdn_state_pool;
            const Buffer& src_hi = (im.state_bank == 1) ? im.gdn_hist_snap_pool : im.gdn_hist_pool;
            if (src_st.size() > 0 && im.verify_gdn_state_[0]) {
                q.memcpy(im.verify_gdn_state_[0]->data(), src_st.data(), src_st.size());
            }
            if (src_hi.size() > 0 && im.verify_gdn_hist_[0]) {
                q.memcpy(im.verify_gdn_hist_[0]->data(), src_hi.data(), src_hi.size());
            }
            for (int il_p = 0; il_p < im.n_layers; ++il_p) {
                if (static_cast<std::size_t>(il_p) >= im.ple_dev.size()) break;
                const auto& pl = im.ple_dev[static_cast<std::size_t>(il_p)];
                if (!pl.hist_dev || pl.hist_cap <= 0) continue;
                float* sp = im.ple_hist_ptr_bank(il_p, im.state_bank);
                if (sp && im.verify_ple_pre_hist_[static_cast<std::size_t>(il_p)]) {
                    q.memcpy(im.verify_ple_pre_hist_[static_cast<std::size_t>(il_p)]->data(),
                             sp, static_cast<std::size_t>(pl.hist_cap) * sizeof(float));
                }
            }
        }
        const std::int64_t* pos_dev_arg = graph_mode ? im.pos_pinned.data() : nullptr;
        int total_safe_misses = 0;
#ifdef BATTLEMAGE_DEBUG_TRACE
        static const bool vprof = []() {
            const char* e = bm_getenv_cstr("BATTLEMAGE_VERIFY_PROFILE");
            return e && e[0] == '1';
        }();
        const bool do_vprof = vprof && !graph_mode;
        double vp_ple = 0, vp_gdn_hc = 0, vp_gdn_proj = 0, vp_gdn_rec = 0;
        double vp_qsa_hc = 0, vp_qsa_attn = 0;
        double vp_moe_hc = 0, vp_moe_rt = 0, vp_moe_k = 0, vp_df = 0, vp_lm = 0;
        auto vpt = [&]() -> double { q.wait(); return subprof_now_ms(); };
#else
        constexpr bool do_vprof = false;
        double vp_ple = 0, vp_gdn_hc = 0, vp_gdn_proj = 0, vp_gdn_rec = 0;
        double vp_qsa_hc = 0, vp_qsa_attn = 0;
        double vp_moe_hc = 0, vp_moe_rt = 0, vp_moe_k = 0, vp_df = 0, vp_lm = 0;
        (void)vp_ple; (void)vp_gdn_hc; (void)vp_gdn_proj; (void)vp_gdn_rec;
        (void)vp_qsa_hc; (void)vp_qsa_attn; (void)vp_moe_hc; (void)vp_moe_rt;
        (void)vp_moe_k; (void)vp_df; (void)vp_lm;
        auto vpt = [&]() -> double { return 0.0; };
#endif

        for (int il = 0; il < im.n_layers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            bool is_ple = false;
            for (std::int64_t pl_idx : cfg.ple_layers) { if (pl_idx == il) { is_ple = true; break; } }
            if (is_ple) {
                const double t0 = do_vprof ? vpt() : 0.0;
                auto& mut = im.ple_dev[static_cast<std::size_t>(il)];
                im.linear_low_m(static_cast<const std::uint16_t*>(im.pre_ple_emb_f32.data()), mut.w_key,
                                static_cast<float*>(im.verify_ple_key_dev_.data()), mc, true);
                im.linear_low_m(static_cast<const std::uint16_t*>(im.pre_ple_emb_f32.data()), mut.w_value,
                                static_cast<float*>(im.verify_ple_val_dev_.data()), mc, true);
                for (int m = 0; m < M; ++m) {
                    float* h_in = (m == 0)
                        ? im.ple_hist_ptr_bank(il, im.state_bank)
                        : static_cast<float*>(im.verify_ple_hist_[static_cast<std::size_t>(il)][static_cast<std::size_t>(m - 1)]->data());
                    float* h_out = static_cast<float*>(im.verify_ple_hist_[static_cast<std::size_t>(il)][static_cast<std::size_t>(m)]->data());
                    if (!h_in || !h_out) return false;
                    kernel_ple_post_f32(
                        static_cast<const float*>(im.verify_ple_key_dev_.data()) + static_cast<std::size_t>(m) * hc_dim,
                        static_cast<const float*>(im.verify_ple_val_dev_.data()) + static_cast<std::size_t>(m) * ec,
                        h_in,
                        static_cast<const float*>(mut.norm_key_dev->data()),
                        static_cast<const float*>(mut.norm_query_dev->data()),
                        static_cast<const float*>(mut.norm_conv_dev->data()),
                        static_cast<const float*>(mut.conv_w_dev->data()),
                        res_ptr + static_cast<std::size_t>(m) * hc_dim,
                        static_cast<float*>(mut.gated_scratch.data()),
                        static_cast<float*>(mut.normed_scratch.data()),
                        hc, embd, eps, ngram, kern, (!graph_mode && (pos0 + m == 0)) ? 1 : 0, nullptr, h_out);
                }
                if (do_vprof) vp_ple += vpt() - t0;
            }

            const bool is_rec = (il < static_cast<int>(cfg.is_recurrent.size())) && cfg.is_recurrent[static_cast<std::size_t>(il)] != 0;
            const int df_tslot = (im.df_gpu.ready &&
                                  il < static_cast<int>(im.df_gpu.target_slot_of_layer.size()))
                                     ? im.df_gpu.target_slot_of_layer[static_cast<std::size_t>(il)]
                                     : -1;
            if (is_rec) {
                const Impl::GdnStatic* gs = &im.gdn_static[static_cast<std::size_t>(il)];
                if (!gs->buf) return false;
                const double tv0 = do_vprof ? vpt() : 0.0;
                if (!im.prefill_hc_mix_verify(p + "hc_attn_", res_ptr, M, hc, embd, hc_lr, true, eps)) return false;
                const double tv1 = do_vprof ? vpt() : 0.0;
                if (do_vprof) vp_gdn_hc += tv1 - tv0;
                if (df_tslot >= 0) {
                    im.df_capture_tap_auto(il, static_cast<float*>(im.df_gpu.verify_acc_dev.data()),
                                           res_ptr, static_cast<const float*>(im.pre_hc_mixed_f32.data()),
                                           M, 0, hc, embd);
                }
                const double tv2 = do_vprof ? vpt() : 0.0;
                if (do_vprof && df_tslot >= 0) vp_df += tv2 - tv1;
                im.linear_low_m(static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()), gs->wqkv,
                                static_cast<float*>(im.verify_gdn_qkvz_.data()), mc, true);
                im.linear_low_m(static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()), gs->wba,
                                static_cast<float*>(im.verify_gdn_ba_.data()), mc, true);
                const double tv3 = do_vprof ? vpt() : 0.0;
                if (do_vprof) vp_gdn_proj += tv3 - tv2;
                const std::size_t n_convw = static_cast<std::size_t>(conv_channels) * static_cast<std::size_t>(d_conv);
                const float* wptr = static_cast<const float*>(gs->buf->data());
                const float* conv_w_d = wptr;
                const float* dt_d = wptr + n_convw;
                const float* a_d = wptr + n_convw + static_cast<std::size_t>(n_v);
                const float* norm_d = wptr + n_convw + 2u * static_cast<std::size_t>(n_v);
                const int slot = im.gdn_layer_slot[static_cast<std::size_t>(il)];
                if (slot < 0) return false;
                static const bool gdn_fused_verify = []() {
                    const char* e = bm_getenv_cstr("BATTLEMAGE_GDN_FUSED_VERIFY");
                    return !e || e[0] != '0';
                }();
                if (is_wide && d_conv <= 8) {
                    // 8-slot ping-pong + 4 evenly spaced checkpoints + exact final (slot 5):
                    // slot 0 = pre-verify (untouched), slots 1..4 = cp_m[1..4], slot 5 = M-1,
                    // slots 6/7 = parity ping-pong scratch ((m&1)?7:6), guaranteed dst(m) != dst(m-1).
                    int prev_slot = -1;
                    for (int c0 = 0; c0 < M; c0 += 8) {
                        const int cm = std::min(8, M - c0);
                        GdnVerifySnapPtrs h_snaps{}, s_snaps{};
                        const float* h_in_c = (c0 == 0)
                            ? im.gdn_hist_ptr(il)
                            : reinterpret_cast<const float*>(
                                static_cast<const std::uint8_t*>(im.verify_gdn_hist_[static_cast<std::size_t>(prev_slot)]->data()) +
                                static_cast<std::size_t>(slot) * im.gdn_hist_layer_bytes);
                        const void* st_in_c = (c0 == 0)
                            ? im.gdn_state_ptr(il)
                            : static_cast<const std::uint8_t*>(im.verify_gdn_state_[static_cast<std::size_t>(prev_slot)]->data()) +
                              static_cast<std::size_t>(slot) * im.gdn_state_layer_bytes;
                        for (int j = 0; j < cm; ++j) {
                            const int m = c0 + j;
                            int ds = (m & 1) ? 7 : 6;
                            for (int cp = 1; cp <= 5; ++cp) {
                                if (m == im.wide_verify_cp_m_[cp]) { ds = cp; break; }
                            }
                            h_snaps.p[j] = reinterpret_cast<std::uint64_t>(
                                static_cast<std::uint8_t*>(im.verify_gdn_hist_[static_cast<std::size_t>(ds)]->data()) +
                                static_cast<std::size_t>(slot) * im.gdn_hist_layer_bytes);
                            s_snaps.p[j] = reinterpret_cast<std::uint64_t>(
                                static_cast<std::uint8_t*>(im.verify_gdn_state_[static_cast<std::size_t>(ds)]->data()) +
                                static_cast<std::size_t>(slot) * im.gdn_state_layer_bytes);
                            prev_slot = ds;
                        }
                        int reset_m = -1;
                        if (!graph_mode && pos0 + c0 <= 0 && pos0 + c0 + cm > 0) reset_m = static_cast<int>(-(pos0 + c0));
                        kernel_gdn_prep_batch_f32(
                            static_cast<const float*>(im.verify_gdn_qkvz_.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(qkvz_rows),
                            static_cast<const float*>(im.verify_gdn_ba_.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(2 * n_v),
                            conv_w_d, h_in_c, h_snaps, dt_d, a_d,
                            static_cast<float*>(im.verify_gdn_qn_.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(key_dim),
                            static_cast<float*>(im.verify_gdn_kn_.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(key_dim),
                            static_cast<float*>(im.verify_gdn_vc_.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(val_dim),
                            static_cast<float*>(im.verify_gdn_beta_.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(n_v),
                            static_cast<float*>(im.verify_gdn_gate_.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(n_v),
                            cm, qkv_dim, z_dim, conv_channels, n_k, n_v, S, d_conv, eps, reset_m);
                        if (im.gdn_fp16_state) {
                            kernel_gdn_state_update_batch_f16_state(
                                static_cast<const std::uint16_t*>(st_in_c), s_snaps,
                                static_cast<const float*>(im.verify_gdn_qn_.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(key_dim),
                                static_cast<const float*>(im.verify_gdn_kn_.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(key_dim),
                                static_cast<const float*>(im.verify_gdn_vc_.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(val_dim),
                                static_cast<const float*>(im.verify_gdn_gate_.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(n_v),
                                static_cast<const float*>(im.verify_gdn_beta_.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(n_v),
                                static_cast<float*>(im.verify_gdn_oh_.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(val_dim),
                                cm, static_cast<std::size_t>(n_v), static_cast<std::size_t>(n_k),
                                static_cast<std::size_t>(S), reset_m);
                        } else {
                            kernel_gdn_state_update_batch_f32(
                                static_cast<const float*>(st_in_c), s_snaps,
                                static_cast<const float*>(im.verify_gdn_qn_.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(key_dim),
                                static_cast<const float*>(im.verify_gdn_kn_.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(key_dim),
                                static_cast<const float*>(im.verify_gdn_vc_.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(val_dim),
                                static_cast<const float*>(im.verify_gdn_gate_.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(n_v),
                                static_cast<const float*>(im.verify_gdn_beta_.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(n_v),
                                static_cast<float*>(im.verify_gdn_oh_.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(val_dim),
                                cm, static_cast<std::size_t>(n_v), static_cast<std::size_t>(n_k),
                                static_cast<std::size_t>(S), reset_m);
                        }
                    }
                } else if (gdn_fused_verify && M <= 8 && d_conv <= 8) {
                    GdnVerifySnapPtrs h_snaps{}, s_snaps{};
                    for (int m = 0; m < M; ++m) {
                        h_snaps.p[m] = reinterpret_cast<std::uint64_t>(
                            static_cast<std::uint8_t*>(im.verify_gdn_hist_[static_cast<std::size_t>(m)]->data()) +
                            static_cast<std::size_t>(slot) * im.gdn_hist_layer_bytes);
                        s_snaps.p[m] = reinterpret_cast<std::uint64_t>(
                            static_cast<std::uint8_t*>(im.verify_gdn_state_[static_cast<std::size_t>(m)]->data()) +
                            static_cast<std::size_t>(slot) * im.gdn_state_layer_bytes);
                    }
                    int reset_m = -1;
                    if (!graph_mode && pos0 <= 0 && pos0 + M > 0) reset_m = static_cast<int>(-pos0);
                    kernel_gdn_prep_batch_f32(
                        static_cast<const float*>(im.verify_gdn_qkvz_.data()),
                        static_cast<const float*>(im.verify_gdn_ba_.data()),
                        conv_w_d, im.gdn_hist_ptr(il), h_snaps, dt_d, a_d,
                        static_cast<float*>(im.verify_gdn_qn_.data()),
                        static_cast<float*>(im.verify_gdn_kn_.data()),
                        static_cast<float*>(im.verify_gdn_vc_.data()),
                        static_cast<float*>(im.verify_gdn_beta_.data()),
                        static_cast<float*>(im.verify_gdn_gate_.data()),
                        M, qkv_dim, z_dim, conv_channels, n_k, n_v, S, d_conv, eps, reset_m);
                    if (im.gdn_fp16_state) {
                        kernel_gdn_state_update_batch_f16_state(
                            static_cast<const std::uint16_t*>(im.gdn_state_ptr(il)), s_snaps,
                            static_cast<const float*>(im.verify_gdn_qn_.data()),
                            static_cast<const float*>(im.verify_gdn_kn_.data()),
                            static_cast<const float*>(im.verify_gdn_vc_.data()),
                            static_cast<const float*>(im.verify_gdn_gate_.data()),
                            static_cast<const float*>(im.verify_gdn_beta_.data()),
                            static_cast<float*>(im.verify_gdn_oh_.data()),
                            M, static_cast<std::size_t>(n_v), static_cast<std::size_t>(n_k),
                            static_cast<std::size_t>(S), reset_m);
                    } else {
                        kernel_gdn_state_update_batch_f32(
                            static_cast<const float*>(im.gdn_state_ptr(il)), s_snaps,
                            static_cast<const float*>(im.verify_gdn_qn_.data()),
                            static_cast<const float*>(im.verify_gdn_kn_.data()),
                            static_cast<const float*>(im.verify_gdn_vc_.data()),
                            static_cast<const float*>(im.verify_gdn_gate_.data()),
                            static_cast<const float*>(im.verify_gdn_beta_.data()),
                            static_cast<float*>(im.verify_gdn_oh_.data()),
                            M, static_cast<std::size_t>(n_v), static_cast<std::size_t>(n_k),
                            static_cast<std::size_t>(S), reset_m);
                    }
                } else {
                for (int m = 0; m < M; ++m) {
                    const bool do_rst = !graph_mode && (pos0 + m == 0);
                    float* h_in = (m == 0)
                        ? im.gdn_hist_ptr(il)
                        : reinterpret_cast<float*>(static_cast<std::uint8_t*>(im.verify_gdn_hist_[static_cast<std::size_t>(m - 1)]->data()) +
                                                   static_cast<std::size_t>(slot) * im.gdn_hist_layer_bytes);
                    float* h_out = reinterpret_cast<float*>(static_cast<std::uint8_t*>(im.verify_gdn_hist_[static_cast<std::size_t>(m)]->data()) +
                                                            static_cast<std::size_t>(slot) * im.gdn_hist_layer_bytes);
                    void* st_in = (m == 0)
                        ? im.gdn_state_ptr(il)
                        : static_cast<std::uint8_t*>(im.verify_gdn_state_[static_cast<std::size_t>(m - 1)]->data()) +
                          static_cast<std::size_t>(slot) * im.gdn_state_layer_bytes;
                    void* st_out = static_cast<std::uint8_t*>(im.verify_gdn_state_[static_cast<std::size_t>(m)]->data()) +
                                   static_cast<std::size_t>(slot) * im.gdn_state_layer_bytes;
                    kernel_gdn_prep_f32(
                        static_cast<const float*>(im.verify_gdn_qkvz_.data()) + static_cast<std::size_t>(m) * static_cast<std::size_t>(qkvz_rows),
                        static_cast<const float*>(im.verify_gdn_ba_.data()) + static_cast<std::size_t>(m) * static_cast<std::size_t>(2 * n_v),
                        conv_w_d, h_in, dt_d, a_d,
                        static_cast<float*>(im.verify_gdn_qn_.data()),
                        static_cast<float*>(im.verify_gdn_kn_.data()),
                        static_cast<float*>(im.verify_gdn_vc_.data()),
                        static_cast<float*>(im.verify_gdn_beta_.data()),
                        static_cast<float*>(im.verify_gdn_gate_.data()),
                        qkv_dim, z_dim, conv_channels, n_k, n_v, S, d_conv, eps, do_rst, nullptr, h_out);
                    if (im.gdn_fp16_state) {
                        kernel_gdn_state_update_f16_state(
                            static_cast<std::uint16_t*>(st_in),
                            static_cast<const float*>(im.verify_gdn_qn_.data()),
                            static_cast<const float*>(im.verify_gdn_kn_.data()),
                            static_cast<const float*>(im.verify_gdn_vc_.data()),
                            static_cast<const float*>(im.verify_gdn_gate_.data()),
                            static_cast<const float*>(im.verify_gdn_beta_.data()),
                            static_cast<float*>(im.verify_gdn_oh_.data()) + static_cast<std::size_t>(m) * static_cast<std::size_t>(val_dim),
                            static_cast<std::size_t>(n_v), static_cast<std::size_t>(n_k),
                            static_cast<std::size_t>(S), do_rst, nullptr,
                            static_cast<std::uint16_t*>(st_out));
                    } else {
                        kernel_gdn_state_update_f32(
                            static_cast<float*>(st_in),
                            static_cast<const float*>(im.verify_gdn_qn_.data()),
                            static_cast<const float*>(im.verify_gdn_kn_.data()),
                            static_cast<const float*>(im.verify_gdn_vc_.data()),
                            static_cast<const float*>(im.verify_gdn_gate_.data()),
                            static_cast<const float*>(im.verify_gdn_beta_.data()),
                            static_cast<float*>(im.verify_gdn_oh_.data()) + static_cast<std::size_t>(m) * static_cast<std::size_t>(val_dim),
                            static_cast<std::size_t>(n_v), static_cast<std::size_t>(n_k),
                            static_cast<std::size_t>(S), do_rst, nullptr,
                            static_cast<float*>(st_out));
                    }
                }
                }
                kernel_gdn_norm_gate_batch_f16(
                    static_cast<const float*>(im.verify_gdn_oh_.data()),
                    static_cast<const float*>(im.verify_gdn_qkvz_.data()) + qkv_dim, qkvz_rows,
                    norm_d, static_cast<std::uint16_t*>(im.verify_gdn_out_f16_.data()),
                    M, n_v, S, eps);
                im.linear_low_m(static_cast<const std::uint16_t*>(im.verify_gdn_out_f16_.data()), gs->wout,
                                static_cast<float*>(im.pre_block_out.data()), mc, true);
                kernel_hc_combine_batch_f32(res_ptr, static_cast<const float*>(im.pre_block_out.data()),
                                            static_cast<const float*>(im.pre_inject.data()), M, hc, embd);
                if (do_vprof) vp_gdn_rec += vpt() - tv3;
            } else {
                Impl::QsaFullState& mut_qs = im.qsa_full[static_cast<std::size_t>(il)];
                const bool do_idx = (idx_h > 0 && idx_dim > 0 && mut_qs.w_idx_k && mut_qs.w_idx_q);
                const double tq0 = do_vprof ? vpt() : 0.0;
                if (!im.prefill_hc_mix_verify(p + "hc_attn_", res_ptr, M, hc, embd, hc_lr, true, eps)) return false;
                const double tq1 = do_vprof ? vpt() : 0.0;
                if (do_vprof) vp_qsa_hc += tq1 - tq0;
                if (df_tslot >= 0) {
                    im.df_capture_tap_auto(il, static_cast<float*>(im.df_gpu.verify_acc_dev.data()),
                                           res_ptr, static_cast<const float*>(im.pre_hc_mixed_f32.data()),
                                           M, 0, hc, embd);
                }
                const double tq2 = do_vprof ? vpt() : 0.0;
                if (do_vprof && df_tslot >= 0) vp_df += tq2 - tq1;
                auto qsa_lin = [&](const ResidentW* w, Buffer& dst) {
                    im.linear_low_m(static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()), w,
                                    static_cast<float*>(dst.data()), mc, true);
                };
                if (do_idx) {
                    qsa_lin(mut_qs.w_idx_k, im.pre_qsa_idx_raw);
                    qsa_lin(mut_qs.w_idx_q, im.pre_qsa_idx_q_norm);
                    kernel_qsa_copy_idx_raw(static_cast<const float*>(im.pre_qsa_idx_raw.data()),
                                            static_cast<float*>(mut_qs.idx_raw->data()),
                                            M, static_cast<std::size_t>(pos0), idx_dim,
                                            mut_qs.idx_raw_cap_tok, pos_dev_arg);
                    if (im.qsa_idx_fp16) {
                        kernel_qsa_pool_batch_pool_f16(static_cast<const float*>(mut_qs.idx_raw->data()),
                                                       static_cast<std::uint16_t*>(mut_qs.idx_pool->data()),
                                                       static_cast<const float*>(mut_qs.idx_k_norm_dev->data()),
                                                       static_cast<std::size_t>(pos0), M, idx_dim, kpool,
                                                       rope_dim, rope_theta, eps,
                                                       mut_qs.idx_raw_cap_tok, pos_dev_arg);
                    } else {
                        kernel_qsa_pool_batch_f32(static_cast<const float*>(mut_qs.idx_raw->data()),
                                                  static_cast<float*>(mut_qs.idx_pool->data()),
                                                  static_cast<const float*>(mut_qs.idx_k_norm_dev->data()),
                                                  static_cast<std::size_t>(pos0), M, idx_dim, kpool,
                                                  rope_dim, rope_theta, eps,
                                                  mut_qs.idx_raw_cap_tok, pos_dev_arg);
                    }
                }
                qsa_lin(mut_qs.wq, im.pre_qsa_qgate);
                qsa_lin(mut_qs.wk, im.pre_qsa_kcur);
                qsa_lin(mut_qs.wv, im.pre_qsa_vcur);
                kernel_qsa_norm_rope_batch_f32(
                    do_idx ? static_cast<const float*>(im.pre_qsa_idx_q_norm.data()) : nullptr,
                    static_cast<float*>(im.pre_qsa_idx_q_norm.data()),
                    static_cast<const float*>(im.pre_qsa_qgate.data()),
                    static_cast<float*>(im.pre_qsa_qnorm.data()),
                    static_cast<float*>(im.pre_qsa_gate_q.data()),
                    static_cast<const float*>(im.pre_qsa_kcur.data()),
                    static_cast<float*>(im.pre_qsa_knorm.data()),
                    do_idx ? static_cast<const float*>(mut_qs.idx_q_norm_dev_w->data()) : nullptr,
                    static_cast<const float*>(mut_qs.attn_q_norm_dev->data()),
                    static_cast<const float*>(mut_qs.attn_k_norm_dev->data()),
                    M, static_cast<std::size_t>(pos0), n_heads, n_kv, hd,
                    do_idx ? idx_h : 0, idx_dim, rope_dim, rope_theta, eps, pos_dev_arg);
                const bool need_topk = do_idx && (static_cast<int>(total_tok) > top_k ||
                                                  (graph_mode && static_cast<int>(mut_qs.kv_cap_tok) > top_k));
                const bool use_sparse_ver = need_topk && im.qsa_sparse_decode && im.qsa_kv_q8 &&
                                            mut_qs.k_code && mut_qs.v_code &&
                                            hd <= 256 && (n_heads / n_kv) <= 8 && M <= 8;
                const bool use_sparse_wide = is_wide && need_topk && im.qsa_sparse_decode && im.qsa_kv_q8 &&
                                             mut_qs.k_code && mut_qs.v_code &&
                                             hd <= 256 && (n_heads / n_kv) <= 8 && pos0 >= 8192;
                if (is_wide && need_topk && im.qsa_idx_fp16) {
                    const int n_top_cap_w = std::max(1, top_k / std::max(kpool, 1));
                    const std::size_t max_pool = mut_qs.idx_pool_cap_blk;
                    const std::size_t need_sg = mc * static_cast<std::size_t>(n_top_cap_w) * sizeof(std::int32_t);
                    if (im.pre_qsa_sel_groups.size() < need_sg) {
                        im.pre_qsa_sel_groups = Buffer(need_sg);
                    }
                    kernel_qsa_index_topk_list_ex(
                        static_cast<const float*>(im.pre_qsa_idx_q_norm.data()),
                        mut_qs.idx_pool->data(), true,
                        static_cast<std::int32_t*>(im.pre_qsa_sel_groups.data()),
                        static_cast<float*>(im.pre_qsa_scores.data()),
                        M, static_cast<std::size_t>(pos0), max_pool,
                        idx_h, idx_dim, kpool, top_k, n_top_cap_w, nullptr);
                    if (use_sparse_wide) {
                        kernel_qsa_attention_sparse_list_q8(
                            static_cast<std::int8_t*>(mut_qs.k_code->data()),
                            static_cast<std::int8_t*>(mut_qs.v_code->data()),
                            static_cast<std::uint16_t*>(mut_qs.k_scale->data()),
                            static_cast<std::uint16_t*>(mut_qs.v_scale->data()),
                            mut_qs.kv_cap_tok,
                            static_cast<const float*>(im.pre_qsa_qnorm.data()),
                            static_cast<const float*>(im.pre_qsa_knorm.data()),
                            static_cast<const float*>(im.pre_qsa_vcur.data()),
                            static_cast<const float*>(im.pre_qsa_gate_q.data()),
                            static_cast<const std::int32_t*>(im.pre_qsa_sel_groups.data()),
                            static_cast<std::uint16_t*>(im.pre_qsa_gated_f16.data()),
                            M, static_cast<std::size_t>(pos0), n_heads, n_kv, hd,
                            kpool, n_top_cap_w);
                    } else {
                        kernel_qsa_list_to_mask(
                            static_cast<const std::int32_t*>(im.pre_qsa_sel_groups.data()),
                            static_cast<std::uint8_t*>(im.pre_qsa_mask.data()),
                            M, static_cast<std::size_t>(pos0), mut_qs.kv_cap_tok, kpool, n_top_cap_w);
                        if (im.qsa_kv_q8 && mut_qs.k_code && mut_qs.v_code && mut_qs.k_scale && mut_qs.v_scale) {
                            kernel_qsa_attention_batch_q8(
                                static_cast<std::int8_t*>(mut_qs.k_code->data()),
                                static_cast<std::int8_t*>(mut_qs.v_code->data()),
                                static_cast<std::uint16_t*>(mut_qs.k_scale->data()),
                                static_cast<std::uint16_t*>(mut_qs.v_scale->data()),
                                mut_qs.kv_cap_tok,
                                static_cast<const float*>(im.pre_qsa_qnorm.data()),
                                static_cast<const float*>(im.pre_qsa_knorm.data()),
                                static_cast<const float*>(im.pre_qsa_vcur.data()),
                                static_cast<const float*>(im.pre_qsa_gate_q.data()),
                                static_cast<const std::uint8_t*>(im.pre_qsa_mask.data()),
                                static_cast<std::uint16_t*>(im.pre_qsa_gated_f16.data()),
                                M, static_cast<std::size_t>(pos0), n_heads, n_kv, hd, nullptr);
                        } else {
                            kernel_qsa_attention_batch_f32(
                                static_cast<float*>(mut_qs.k_cache->data()),
                                static_cast<float*>(mut_qs.v_cache->data()),
                                mut_qs.kv_cap_tok,
                                static_cast<const float*>(im.pre_qsa_qnorm.data()),
                                static_cast<const float*>(im.pre_qsa_knorm.data()),
                                static_cast<const float*>(im.pre_qsa_vcur.data()),
                                static_cast<const float*>(im.pre_qsa_gate_q.data()),
                                static_cast<const std::uint8_t*>(im.pre_qsa_mask.data()),
                                static_cast<std::uint16_t*>(im.pre_qsa_gated_f16.data()),
                                M, static_cast<std::size_t>(pos0), n_heads, n_kv, hd, nullptr);
                        }
                    }
                } else if (use_sparse_ver) {
                    const int n_top_cap_v = std::max(1, top_k / std::max(kpool, 1));
                    const std::size_t max_pool = mut_qs.idx_pool_cap_blk;
                    kernel_qsa_index_topk_list_ex(
                        static_cast<const float*>(im.pre_qsa_idx_q_norm.data()),
                        mut_qs.idx_pool->data(), im.qsa_idx_fp16,
                        static_cast<std::int32_t*>(mut_qs.sel_groups_dev.data()),
                        static_cast<float*>(im.pre_qsa_scores.data()),
                        M, static_cast<std::size_t>(pos0), max_pool,
                        idx_h, idx_dim, kpool, top_k, n_top_cap_v, pos_dev_arg);
                    kernel_qsa_attention_sparse_list_flash_q8(
                        static_cast<std::int8_t*>(mut_qs.k_code->data()),
                        static_cast<std::int8_t*>(mut_qs.v_code->data()),
                        static_cast<std::uint16_t*>(mut_qs.k_scale->data()),
                        static_cast<std::uint16_t*>(mut_qs.v_scale->data()),
                        mut_qs.kv_cap_tok,
                        static_cast<const float*>(im.pre_qsa_qnorm.data()),
                        static_cast<const float*>(im.pre_qsa_knorm.data()),
                        static_cast<const float*>(im.pre_qsa_vcur.data()),
                        static_cast<const float*>(im.pre_qsa_gate_q.data()),
                        static_cast<const std::int32_t*>(mut_qs.sel_groups_dev.data()),
                        static_cast<std::uint16_t*>(im.pre_qsa_gated_f16.data()),
                        M, static_cast<std::size_t>(pos0), n_heads, n_kv, hd,
                        kpool, n_top_cap_v, pos_dev_arg);
                } else {
                    if (need_topk) {
                        const std::size_t max_tok = mut_qs.kv_cap_tok;
                        const std::size_t max_pool = mut_qs.idx_pool_cap_blk;
                        kernel_qsa_index_topk_mask_batch_f32(
                            static_cast<const float*>(im.pre_qsa_idx_q_norm.data()),
                            static_cast<const float*>(mut_qs.idx_pool->data()),
                            static_cast<std::uint8_t*>(im.pre_qsa_mask.data()),
                            static_cast<float*>(im.pre_qsa_scores.data()),
                            M, static_cast<std::size_t>(pos0), max_tok, max_pool,
                            idx_h, idx_dim, kpool, top_k, pos_dev_arg);
                    }
                    if (im.qsa_kv_q8 && mut_qs.k_code && mut_qs.v_code && mut_qs.k_scale && mut_qs.v_scale) {
                        kernel_qsa_attention_batch_q8(
                            static_cast<std::int8_t*>(mut_qs.k_code->data()),
                            static_cast<std::int8_t*>(mut_qs.v_code->data()),
                            static_cast<std::uint16_t*>(mut_qs.k_scale->data()),
                            static_cast<std::uint16_t*>(mut_qs.v_scale->data()),
                            mut_qs.kv_cap_tok,
                            static_cast<const float*>(im.pre_qsa_qnorm.data()),
                            static_cast<const float*>(im.pre_qsa_knorm.data()),
                            static_cast<const float*>(im.pre_qsa_vcur.data()),
                            static_cast<const float*>(im.pre_qsa_gate_q.data()),
                            need_topk ? static_cast<const std::uint8_t*>(im.pre_qsa_mask.data()) : nullptr,
                            static_cast<std::uint16_t*>(im.pre_qsa_gated_f16.data()),
                            M, static_cast<std::size_t>(pos0), n_heads, n_kv, hd, pos_dev_arg);
                    } else {
                        kernel_qsa_attention_batch_f32(
                            static_cast<float*>(mut_qs.k_cache->data()),
                            static_cast<float*>(mut_qs.v_cache->data()),
                            mut_qs.kv_cap_tok,
                            static_cast<const float*>(im.pre_qsa_qnorm.data()),
                            static_cast<const float*>(im.pre_qsa_knorm.data()),
                            static_cast<const float*>(im.pre_qsa_vcur.data()),
                            static_cast<const float*>(im.pre_qsa_gate_q.data()),
                            need_topk ? static_cast<const std::uint8_t*>(im.pre_qsa_mask.data()) : nullptr,
                            static_cast<std::uint16_t*>(im.pre_qsa_gated_f16.data()),
                            M, static_cast<std::size_t>(pos0), n_heads, n_kv, hd, pos_dev_arg);
                    }
                }
                im.linear_low_m(static_cast<const std::uint16_t*>(im.pre_qsa_gated_f16.data()), mut_qs.wo,
                                static_cast<float*>(im.pre_block_out.data()), mc, true);
                kernel_hc_combine_batch_f32(res_ptr, static_cast<const float*>(im.pre_block_out.data()),
                                            static_cast<const float*>(im.pre_inject.data()), M, hc, embd);
                if (do_vprof) vp_qsa_attn += vpt() - tq2;
            }

            // MoE verify (deduplicated across M tokens).
            const Impl::MoeStatic* ms = &im.moe_static[static_cast<std::size_t>(il)];
            if (!ms->resolved) return false;
            const double tm0 = do_vprof ? vpt() : 0.0;
            if (!im.prefill_hc_mix_verify(p + "hc_ffn_", res_ptr, M, hc, embd, hc_lr, true, eps)) return false;
            const double tm1 = do_vprof ? vpt() : 0.0;
            if (do_vprof) vp_moe_hc += tm1 - tm0;
            im.linear_low_m(static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()), ms->router,
                            static_cast<float*>(im.verify_router_dev_.data()), mc, true);
            const double tm2 = do_vprof ? vpt() : 0.0;
            if (do_vprof) vp_moe_rt += tm2 - tm1;
            static const bool wide_fused32_on = []() {
                const char* e = bm_getenv_cstr("BATTLEMAGE_WIDE_VERIFY_FUSED32");
                return !e || e[0] != '0';
            }();
            if (is_wide && im.exl3_active && im.exl3_wpack_active && wide_fused32_on) {
                const std::size_t ffn_z = static_cast<std::size_t>(ffn);
                const std::size_t sel_all = mc * static_cast<std::size_t>(n_used);
                auto grow_wbuf = [](Buffer& b, std::size_t need) {
                    if (b.size() < need) b = Buffer(need);
                };
                grow_wbuf(im.pre_moe_sel_ids, sel_all * sizeof(std::uint32_t));
                grow_wbuf(im.pre_moe_sel_w, sel_all * sizeof(float));
                grow_wbuf(im.pre_full_out, mc * ec * sizeof(float));
                grow_wbuf(im.pre_moe_sh_gate, mc * ffn_z * sizeof(float));
                grow_wbuf(im.pre_moe_sh_up, mc * ffn_z * sizeof(float));
                grow_wbuf(im.pre_moe_sh_act_f16, mc * ffn_z * sizeof(std::uint16_t));
                grow_wbuf(im.pre_moe_sh_down, mc * ec * sizeof(float));
                grow_wbuf(im.pre_moe_share, mc * sizeof(float));
                im.pre_full_sel_ids_h.ensure(sel_all);

                kernel_moe_router_batch_f32(
                    static_cast<const float*>(im.verify_router_dev_.data()),
                    nullptr, 0.0f, n_used,
                    static_cast<std::uint32_t*>(im.pre_moe_sel_ids.data()),
                    static_cast<float*>(im.pre_moe_sel_w.data()),
                    M, n_exp, n_used);
                q.memcpy(im.pre_full_sel_ids_h.data(), im.pre_moe_sel_ids.data(),
                         sel_all * sizeof(std::uint32_t));

                kernel_linear_q4_w4a8_f16_f32(static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                                              static_cast<const std::uint32_t*>(ms->sh_gate->packed.data()),
                                              static_cast<const std::uint16_t*>(ms->sh_gate->scales.data()),
                                              static_cast<float*>(im.pre_moe_sh_gate.data()),
                                              mc, ms->sh_gate->cols, ms->sh_gate->rows);
                kernel_linear_q4_w4a8_f16_f32(static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                                              static_cast<const std::uint32_t*>(ms->sh_up->packed.data()),
                                              static_cast<const std::uint16_t*>(ms->sh_up->scales.data()),
                                              static_cast<float*>(im.pre_moe_sh_up.data()),
                                              mc, ms->sh_up->cols, ms->sh_up->rows);
                kernel_swiglu_f32_to_f16(static_cast<const float*>(im.pre_moe_sh_gate.data()),
                                         static_cast<const float*>(im.pre_moe_sh_up.data()),
                                         static_cast<std::uint16_t*>(im.pre_moe_sh_act_f16.data()),
                                         mc * ffn_z);
                kernel_linear_q4_w4a8_f16_f32(static_cast<const std::uint16_t*>(im.pre_moe_sh_act_f16.data()),
                                              static_cast<const std::uint32_t*>(ms->sh_down->packed.data()),
                                              static_cast<const std::uint16_t*>(ms->sh_down->scales.data()),
                                              static_cast<float*>(im.pre_moe_sh_down.data()),
                                              mc, ms->sh_down->cols, ms->sh_down->rows);
                const float* share_ptr = nullptr;
                if (ms->gate_inp_shexp_dev) {
                    kernel_moe_shexp_share_batch_f32(static_cast<const float*>(im.pre_hc_mixed_f32.data()),
                                                     static_cast<const float*>(ms->gate_inp_shexp_dev->data()),
                                                     static_cast<float*>(im.pre_moe_share.data()), M, embd);
                    share_ptr = static_cast<const float*>(im.pre_moe_share.data());
                }
                kernel_moe_shexp_init_out_f32(share_ptr,
                                              static_cast<const float*>(im.pre_moe_sh_down.data()),
                                              static_cast<float*>(im.pre_full_out.data()),
                                              M, embd);
                q.wait();

                struct PBlock { std::uint32_t ex, row0, cnt, pad; };
                std::vector<std::vector<std::pair<int, int>>> refs(static_cast<std::size_t>(n_exp));
                const std::uint32_t* sel_ids_e = im.pre_full_sel_ids_h.data();
                for (int t = 0; t < M; ++t) {
                    for (int k = 0; k < n_used; ++k) {
                        const int e = static_cast<int>(
                            sel_ids_e[static_cast<std::size_t>(t) * static_cast<std::size_t>(n_used) + static_cast<std::size_t>(k)]);
                        if (e >= 0 && e < n_exp) refs[static_cast<std::size_t>(e)].emplace_back(t, k);
                    }
                }
                std::vector<PBlock> all_blocks;
                std::vector<std::int32_t> all_rtok, all_rex, tok_slot_rows_h(sel_all, -1);
                all_blocks.reserve(sel_all);
                all_rtok.reserve(sel_all);
                all_rex.reserve(sel_all);
                std::size_t row_cur = 0;
                for (int e = 0; e < n_exp; ++e) {
                    const auto& r = refs[static_cast<std::size_t>(e)];
                    if (r.empty()) continue;
                    const std::size_t row0 = row_cur;
                    for (const auto& tk : r) {
                        tok_slot_rows_h[static_cast<std::size_t>(tk.first) * static_cast<std::size_t>(n_used) +
                                        static_cast<std::size_t>(tk.second)] = static_cast<std::int32_t>(row_cur);
                        all_rtok.push_back(tk.first);
                        all_rex.push_back(e);
                        ++row_cur;
                    }
                    // M <= 32 guarantees each expert appears at most 32 times (one PBlock per expert).
                    for (std::size_t off = 0; off < r.size(); off += 32u) {
                        all_blocks.push_back(PBlock{static_cast<std::uint32_t>(e),
                                                    static_cast<std::uint32_t>(row0 + off),
                                                    static_cast<std::uint32_t>(std::min<std::size_t>(32u, r.size() - off)),
                                                    0u});
                    }
                }
                if (row_cur > 0) {
                    grow_wbuf(im.exl3_strip_d_all_f16_, row_cur * ec * sizeof(std::uint16_t));
                    grow_wbuf(im.exl3_strip_tok_slot_rows_, sel_all * sizeof(std::int32_t));
                    grow_wbuf(im.exl3_pref_row_tok_, row_cur * sizeof(std::int32_t));
                    grow_wbuf(im.exl3_pref_row_ex_, row_cur * sizeof(std::int32_t));
                    grow_wbuf(im.exl3_pref_blocks_, all_blocks.size() * sizeof(PBlock));
                    grow_wbuf(im.exl3_pref_xrot_g_, row_cur * ec * sizeof(std::uint16_t));
                    grow_wbuf(im.exl3_pref_xrot_u_, row_cur * ec * sizeof(std::uint16_t));
                    grow_wbuf(im.exl3_pref_yg_, row_cur * ffn_z * sizeof(float));
                    grow_wbuf(im.exl3_pref_yu_, row_cur * ffn_z * sizeof(float));
                    grow_wbuf(im.exl3_pref_ard_, row_cur * ffn_z * sizeof(std::uint16_t));
                    grow_wbuf(im.exl3_pref_drows_, row_cur * ec * sizeof(float));
                    grow_wbuf(im.exl3_pref_asum_g_, row_cur * sizeof(float));
                    grow_wbuf(im.exl3_pref_asum_u_, row_cur * sizeof(float));
                    grow_wbuf(im.exl3_pref_asum_d_, row_cur * sizeof(float));

                    q.memcpy(im.exl3_pref_row_tok_.data(), all_rtok.data(), row_cur * sizeof(std::int32_t));
                    q.memcpy(im.exl3_pref_row_ex_.data(), all_rex.data(), row_cur * sizeof(std::int32_t));
                    q.memcpy(im.exl3_pref_blocks_.data(), all_blocks.data(), all_blocks.size() * sizeof(PBlock));
                    q.memcpy(im.exl3_strip_tok_slot_rows_.data(), tok_slot_rows_h.data(), sel_all * sizeof(std::int32_t));

                    const std::uint64_t l_base = reinterpret_cast<std::uint64_t>(im.exl3_arena->data()) +
                                                 static_cast<std::uint64_t>(il) * static_cast<std::uint64_t>(n_exp) * im.exl3_slot_bytes;
                    const auto* rtok_d = static_cast<const std::int32_t*>(im.exl3_pref_row_tok_.data());
                    const auto* rex_d = static_cast<const std::int32_t*>(im.exl3_pref_row_ex_.data());
                    const auto* blk_d = static_cast<const std::uint32_t*>(im.exl3_pref_blocks_.data());
                    auto* xrot_g = static_cast<std::uint16_t*>(im.exl3_pref_xrot_g_.data());
                    auto* xrot_u = static_cast<std::uint16_t*>(im.exl3_pref_xrot_u_.data());
                    auto* asum_g = static_cast<float*>(im.exl3_pref_asum_g_.data());
                    auto* asum_u = static_cast<float*>(im.exl3_pref_asum_u_.data());
                    auto* asum_d = static_cast<float*>(im.exl3_pref_asum_d_.data());
                    auto* yg_f32 = static_cast<float*>(im.exl3_pref_yg_.data());
                    auto* yu_f32 = static_cast<float*>(im.exl3_pref_yu_.data());
                    auto* ard_f16 = static_cast<std::uint16_t*>(im.exl3_pref_ard_.data());
                    auto* d_rows_f32 = static_cast<float*>(im.exl3_pref_drows_.data());
                    auto* d_all_f16 = static_cast<std::uint16_t*>(im.exl3_strip_d_all_f16_.data());

                    kernel_exl3_pref_xrot_asum_f16(
                        static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                        rtok_d, rex_d, l_base, im.exl3_slot_bytes,
                        im.exl3_gu_proj_bytes, im.exl3_gu_tr_bytes,
                        xrot_g, xrot_u, asum_g, asum_u, row_cur, ec);
                    kernel_exl3_pref_gu_fused32_wpack_f32(
                        blk_d, xrot_g, xrot_u, asum_g, asum_u,
                        l_base, im.exl3_slot_bytes, im.exl3_gu_proj_bytes,
                        yg_f32, yu_f32, all_blocks.size(), ec, ffn_z);
                    kernel_exl3_pref_swiglu_dprep_asum_f16(
                        yg_f32, yu_f32, rex_d, l_base, im.exl3_slot_bytes,
                        im.exl3_gu_proj_bytes, im.exl3_gu_tr_bytes, im.exl3_d_tr_bytes,
                        ard_f16, asum_d, row_cur, ec, ffn_z);
                    kernel_exl3_pref_down_fused32_wpack_f32(
                        blk_d, ard_f16, asum_d,
                        l_base, im.exl3_slot_bytes, im.exl3_gu_proj_bytes,
                        d_rows_f32, all_blocks.size(), ffn_z, ec);
                    kernel_exl3_strip_post_f16(
                        d_rows_f32, rex_d, l_base, im.exl3_slot_bytes,
                        im.exl3_gu_proj_bytes, im.exl3_d_tr_bytes,
                        d_all_f16, row_cur, ec, ffn_z);
                    kernel_exl3_full_reduce_hc_f32(
                        d_all_f16,
                        static_cast<const std::int32_t*>(im.exl3_strip_tok_slot_rows_.data()),
                        static_cast<const float*>(im.pre_moe_sel_w.data()),
                        static_cast<const float*>(im.pre_full_out.data()),
                        static_cast<const float*>(im.pre_inject.data()),
                        res_ptr, M, n_used, ec, hc);
                }
                if (do_vprof) vp_moe_k += vpt() - tm2;
                if (safe_mode) {
                    im.vram_ex_hits += sel_all;
                    im.hits += sel_all;
                }
                continue;
            }
            if (is_wide && im.exl3_active) {
                const std::uint64_t l_base = reinterpret_cast<std::uint64_t>(im.exl3_arena->data()) +
                                             static_cast<std::uint64_t>(il) * static_cast<std::uint64_t>(n_exp) * im.exl3_slot_bytes;
                for (int c0 = 0; c0 < M; c0 += 8) {
                    const int cm = std::min(8, M - c0);
                    const std::size_t c_max_u = static_cast<std::size_t>(cm) * static_cast<std::size_t>(n_used) + 1u;
                    const float* r_c = static_cast<const float*>(im.verify_router_dev_.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(n_exp);
                    const std::uint16_t* x_c = static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()) + static_cast<std::size_t>(c0) * ec;
                    float* res_c = res_ptr + static_cast<std::size_t>(c0) * hc_dim;
                    const float* inj_c = static_cast<const float*>(im.pre_inject.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(hc);
                    if (im.exl3_wpack_active) {
                        kernel_moe_router_topk_exl3_desc_par(
                            r_c, static_cast<std::uint32_t*>(im.verify_desc_dev_.data()),
                            static_cast<std::uint32_t*>(im.verify_tok_mask_dev_.data()),
                            static_cast<float*>(im.verify_tok_w_dev_.data()),
                            static_cast<std::uint32_t*>(im.verify_meta_dev_.data()),
                            l_base, im.exl3_slot_bytes, im.exl3_gu_proj_bytes, im.exl3_gu_tr_bytes, im.exl3_d_tr_bytes,
                            cm, static_cast<std::uint32_t>(n_exp), static_cast<std::uint32_t>(n_used));
                        kernel_moe_exl3_wpack_hc_f16(
                            x_c, static_cast<const std::uint32_t*>(im.verify_desc_dev_.data()),
                            static_cast<const std::uint32_t*>(im.verify_tok_mask_dev_.data()),
                            static_cast<const float*>(im.verify_tok_w_dev_.data()),
                            static_cast<const std::uint32_t*>(im.verify_meta_dev_.data()),
                            res_c, inj_c, cm, c_max_u, ec, static_cast<std::size_t>(ffn), hc);
                    } else if (im.exl3_stream) {
                        kernel_moe_router_topk_exl3_desc_par(
                            r_c, static_cast<std::uint32_t*>(im.verify_desc_dev_.data()),
                            static_cast<std::uint32_t*>(im.verify_tok_mask_dev_.data()),
                            static_cast<float*>(im.verify_tok_w_dev_.data()),
                            static_cast<std::uint32_t*>(im.verify_meta_dev_.data()),
                            l_base, im.exl3_slot_bytes, im.exl3_gu_proj_bytes, im.exl3_gu_tr_bytes, im.exl3_d_tr_bytes,
                            cm, static_cast<std::uint32_t>(n_exp), static_cast<std::uint32_t>(n_used));
                        kernel_moe_exl3_stream_hc_f16(
                            x_c, static_cast<const std::uint32_t*>(im.verify_desc_dev_.data()),
                            static_cast<const std::uint32_t*>(im.verify_tok_mask_dev_.data()),
                            static_cast<const float*>(im.verify_tok_w_dev_.data()),
                            static_cast<const std::uint32_t*>(im.verify_meta_dev_.data()),
                            res_c, inj_c, cm, c_max_u, ec, static_cast<std::size_t>(ffn), hc);
                    } else {
                        kernel_moe_router_topk_exl3_desc(
                            r_c, static_cast<std::uint32_t*>(im.verify_desc_dev_.data()),
                            static_cast<std::uint32_t*>(im.verify_tok_mask_dev_.data()),
                            static_cast<float*>(im.verify_tok_w_dev_.data()),
                            static_cast<std::uint32_t*>(im.verify_meta_dev_.data()),
                            l_base, im.exl3_slot_bytes, im.exl3_gu_proj_bytes, im.exl3_gu_tr_bytes, im.exl3_d_tr_bytes,
                            cm, static_cast<std::uint32_t>(n_exp), static_cast<std::uint32_t>(n_used));
                        kernel_moe_exl3_batch_hc_f16(
                            x_c, static_cast<const std::uint32_t*>(im.verify_desc_dev_.data()),
                            static_cast<const std::uint32_t*>(im.verify_tok_mask_dev_.data()),
                            static_cast<const float*>(im.verify_tok_w_dev_.data()),
                            static_cast<const std::uint32_t*>(im.verify_meta_dev_.data()),
                            res_c, inj_c, cm, c_max_u, ec, static_cast<std::size_t>(ffn), hc);
                    }
                    kernel_moe_exl3_add_shared_q4_hc_f16(
                        x_c,
                        static_cast<const std::uint32_t*>(ms->sh_gate->packed.data()),
                        static_cast<const std::uint16_t*>(ms->sh_gate->scales.data()),
                        static_cast<const std::uint32_t*>(ms->sh_up->packed.data()),
                        static_cast<const std::uint16_t*>(ms->sh_up->scales.data()),
                        static_cast<const std::uint32_t*>(ms->sh_down->packed.data()),
                        static_cast<const std::uint16_t*>(ms->sh_down->scales.data()),
                        ms->gate_inp_shexp_dev ? static_cast<const float*>(ms->gate_inp_shexp_dev->data()) : nullptr,
                        res_c, inj_c, cm, ec, static_cast<std::size_t>(ffn), hc);
                }
                if (do_vprof) vp_moe_k += vpt() - tm2;
                if (safe_mode) {
                    im.vram_ex_hits += static_cast<std::size_t>(M * n_used);
                    im.hits += static_cast<std::size_t>(M * n_used);
                }
                continue;
            }
            if (is_wide && !im.exl3_active) {
                const Impl::LayerSlots& L = im.layer_slots[static_cast<std::size_t>(il)];
                const std::uint32_t* vram_slot_tab =
                    static_cast<const std::uint32_t*>(im.moe_slot_table_dev.data()) +
                    static_cast<std::size_t>(il) * static_cast<std::size_t>(n_exp);
                const std::uint64_t sh_gp = reinterpret_cast<std::uint64_t>(ms->sh_gate->packed.data());
                const std::uint64_t sh_gs = reinterpret_cast<std::uint64_t>(ms->sh_gate->scales.data());
                const std::uint64_t sh_up = reinterpret_cast<std::uint64_t>(ms->sh_up->packed.data());
                const std::uint64_t sh_us = reinterpret_cast<std::uint64_t>(ms->sh_up->scales.data());
                const std::uint64_t sh_dp = reinterpret_cast<std::uint64_t>(ms->sh_down->packed.data());
                const std::uint64_t sh_ds = reinterpret_cast<std::uint64_t>(ms->sh_down->scales.data());
                const bool layer_can_miss = safe_mode && (im.layer_miss_count(il) > 0);
                for (int c0 = 0; c0 < M; c0 += 8) {
                    const int cm = std::min(8, M - c0);
                    const std::size_t c_mc = static_cast<std::size_t>(cm);
                    const std::size_t c_max_u = c_mc * static_cast<std::size_t>(n_used) + 1u;
                    const float* r_c = static_cast<const float*>(im.verify_router_dev_.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(n_exp);
                    const float* xf32_c = static_cast<const float*>(im.pre_hc_mixed_f32.data()) + static_cast<std::size_t>(c0) * ec;
                    const std::uint16_t* x_c = static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()) + static_cast<std::size_t>(c0) * ec;
                    float* res_c = res_ptr + static_cast<std::size_t>(c0) * hc_dim;
                    const float* inj_c = static_cast<const float*>(im.pre_inject.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(hc);
                    kernel_moe_router_topk_verify_desc(
                        r_c, vram_slot_tab, xf32_c,
                        ms->gate_inp_shexp_dev ? static_cast<const float*>(ms->gate_inp_shexp_dev->data()) : nullptr,
                        static_cast<std::uint32_t*>(im.verify_desc_dev_.data()),
                        static_cast<std::uint32_t*>(im.verify_tok_mask_dev_.data()),
                        static_cast<float*>(im.verify_tok_w_dev_.data()),
                        static_cast<std::uint32_t*>(im.verify_meta_dev_.data()),
                        layer_can_miss ? im.verify_sel_h_.data() : nullptr,
                        layer_can_miss ? im.verify_miss_tok_h_.data() : nullptr,
                        layer_can_miss ? im.verify_miss_ids_h_.data() : nullptr,
                        layer_can_miss ? im.verify_miss_w_h_.data() : nullptr,
                        vram_base, spill_base, L.base_off, L.slot_size, static_cast<std::uint64_t>(im.spill_slot_size),
                        L.g_off, L.g_packed_bytes, L.u_off, L.u_packed_bytes, L.d_off, L.d_packed_bytes,
                        sh_gp, sh_gs, sh_up, sh_us, sh_dp, sh_ds,
                        im.moe_lam_, im.moe_prot_, cm,
                        static_cast<std::uint32_t>(n_exp), static_cast<std::uint32_t>(n_used), embd,
                        safe_mode ? nullptr : im.moe_miss_flag_pinned.data(),
                        layer_can_miss ? im.verify_meta_h_.data() : nullptr,
                        L.q3_base_off, static_cast<std::uint64_t>(L.q3_slot_size),
                        static_cast<std::uint64_t>(L.q3_g_off), static_cast<std::uint64_t>(L.q3_g_packed_bytes),
                        static_cast<std::uint64_t>(L.q3_u_off), static_cast<std::uint64_t>(L.q3_u_packed_bytes),
                        static_cast<std::uint64_t>(L.q3_d_off), static_cast<std::uint64_t>(L.q3_d_packed_bytes),
                        L.q2_base_off, static_cast<std::uint64_t>(L.q2_slot_size),
                        static_cast<std::uint64_t>(L.q2_g_off), static_cast<std::uint64_t>(L.q2_g_packed_bytes),
                        static_cast<std::uint64_t>(L.q2_u_off), static_cast<std::uint64_t>(L.q2_u_packed_bytes),
                        static_cast<std::uint64_t>(L.q2_d_off), static_cast<std::uint64_t>(L.q2_d_packed_bytes));
                    kernel_moe_verify_batch_hc_f16(
                        x_c, static_cast<const std::uint32_t*>(im.verify_desc_dev_.data()),
                        static_cast<const std::uint32_t*>(im.verify_tok_mask_dev_.data()),
                        static_cast<const float*>(im.verify_tok_w_dev_.data()),
                        static_cast<const std::uint32_t*>(im.verify_meta_dev_.data()),
                        res_c, inj_c, cm, c_max_u, ec, static_cast<std::size_t>(ffn), hc);
                    if (layer_can_miss) {
                        q.wait();
                        const int n_miss = static_cast<int>(im.verify_meta_h_[1]);
                        total_safe_misses += n_miss;
                        float* urow = im.usage.data() + static_cast<std::size_t>(il) * static_cast<std::size_t>(n_exp);
                        int n_vram_u = 0, n_spill_u = 0;
                        for (int t = 0; t < cm; ++t) {
                            for (int k = 0; k < n_used; ++k) {
                                const int ex = static_cast<int>(im.verify_sel_h_[static_cast<std::size_t>(t) * static_cast<std::size_t>(n_used) + static_cast<std::size_t>(k)]);
                                if (ex >= 0 && ex < n_exp) {
                                    urow[ex] += 1.0f;
                                    if (L.expert_slot[static_cast<std::size_t>(ex)] >= 0 ||
                                        (static_cast<std::size_t>(ex) < L.expert_q3_slot.size() && L.expert_q3_slot[static_cast<std::size_t>(ex)] >= 0) ||
                                        (static_cast<std::size_t>(ex) < L.expert_q2_slot.size() && L.expert_q2_slot[static_cast<std::size_t>(ex)] >= 0)) ++n_vram_u;
                                    else if (im.spill_map.find(Impl::spill_key(il, ex)) != im.spill_map.end()) ++n_spill_u;
                                }
                            }
                        }
                        im.vram_ex_hits += static_cast<std::size_t>(n_vram_u);
                        im.spill_ex_hits += static_cast<std::size_t>(n_spill_u);
                        im.cpu_ex_misses += static_cast<std::size_t>(n_miss);
                        if (n_miss > 0) {
                            im.misses += static_cast<std::size_t>(n_miss);
                            im.hits += static_cast<std::size_t>(cm * n_used - n_miss);
                            q.memcpy(im.verify_hc_mixed_h_.data(), xf32_c, c_mc * ec * sizeof(float)).wait();
                            std::memset(im.verify_moe_corr_h_.data(), 0, c_mc * ec * sizeof(float));
                            for (int t = 0; t < cm; ++t) {
                                std::vector<int> ex_t;
                                std::vector<float> w_t;
                                for (int i = 0; i < n_miss; ++i) {
                                    if (static_cast<int>(im.verify_miss_tok_h_[i]) == t) {
                                        const int ex = static_cast<int>(im.verify_miss_ids_h_[i]);
                                        ex_t.push_back(ex);
                                        w_t.push_back(im.verify_miss_w_h_[i]);
                                        if (L.n_slots > 0 && im.raw_arena && im.promo_pending.load() < 64) {
                                            im.enqueue_promotion(il, ex, urow[ex]);
                                        }
                                    }
                                }
                                if (!ex_t.empty()) {
                                    if (!im.run_cpu_microbatch(il, ex_t, w_t,
                                                               im.verify_hc_mixed_h_.data() + static_cast<std::size_t>(t) * ec,
                                                               im.verify_moe_corr_h_.data() + static_cast<std::size_t>(t) * ec,
                                                               embd, ffn)) {
                                        return false;
                                    }
                                }
                            }
                            q.memcpy(im.verify_moe_corr_dev_.data(), im.verify_moe_corr_h_.data(), c_mc * ec * sizeof(float));
                            kernel_hc_combine_batch_f32(res_c, static_cast<const float*>(im.verify_moe_corr_dev_.data()),
                                                        inj_c, cm, hc, embd);
                        } else {
                            im.hits += static_cast<std::size_t>(cm * n_used);
                        }
                    } else if (safe_mode) {
                        im.vram_ex_hits += static_cast<std::size_t>(cm * n_used);
                        im.hits += static_cast<std::size_t>(cm * n_used);
                    }
                }
                if (do_vprof) vp_moe_k += vpt() - tm2;
                continue;
            }
            if (im.exl3_active) {
                const std::uint64_t l_base = reinterpret_cast<std::uint64_t>(im.exl3_arena->data()) +
                                             static_cast<std::uint64_t>(il) * static_cast<std::uint64_t>(n_exp) * im.exl3_slot_bytes;
                if (im.exl3_wpack_active) {
                    kernel_moe_router_topk_exl3_desc_par(
                        static_cast<const float*>(im.verify_router_dev_.data()),
                        static_cast<std::uint32_t*>(im.verify_desc_dev_.data()),
                        static_cast<std::uint32_t*>(im.verify_tok_mask_dev_.data()),
                        static_cast<float*>(im.verify_tok_w_dev_.data()),
                        static_cast<std::uint32_t*>(im.verify_meta_dev_.data()),
                        l_base, im.exl3_slot_bytes, im.exl3_gu_proj_bytes, im.exl3_gu_tr_bytes, im.exl3_d_tr_bytes,
                        M, static_cast<std::uint32_t>(n_exp), static_cast<std::uint32_t>(n_used));
                    kernel_moe_exl3_wpack_hc_f16(
                        static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                        static_cast<const std::uint32_t*>(im.verify_desc_dev_.data()),
                        static_cast<const std::uint32_t*>(im.verify_tok_mask_dev_.data()),
                        static_cast<const float*>(im.verify_tok_w_dev_.data()),
                        static_cast<const std::uint32_t*>(im.verify_meta_dev_.data()),
                        res_ptr,
                        static_cast<const float*>(im.pre_inject.data()),
                        M, max_u, ec, static_cast<std::size_t>(ffn), hc);
                } else if (im.exl3_stream) {
                    kernel_moe_router_topk_exl3_desc_par(
                        static_cast<const float*>(im.verify_router_dev_.data()),
                        static_cast<std::uint32_t*>(im.verify_desc_dev_.data()),
                        static_cast<std::uint32_t*>(im.verify_tok_mask_dev_.data()),
                        static_cast<float*>(im.verify_tok_w_dev_.data()),
                        static_cast<std::uint32_t*>(im.verify_meta_dev_.data()),
                        l_base, im.exl3_slot_bytes, im.exl3_gu_proj_bytes, im.exl3_gu_tr_bytes, im.exl3_d_tr_bytes,
                        M, static_cast<std::uint32_t>(n_exp), static_cast<std::uint32_t>(n_used));
                    kernel_moe_exl3_stream_hc_f16(
                        static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                        static_cast<const std::uint32_t*>(im.verify_desc_dev_.data()),
                        static_cast<const std::uint32_t*>(im.verify_tok_mask_dev_.data()),
                        static_cast<const float*>(im.verify_tok_w_dev_.data()),
                        static_cast<const std::uint32_t*>(im.verify_meta_dev_.data()),
                        res_ptr,
                        static_cast<const float*>(im.pre_inject.data()),
                        M, max_u, ec, static_cast<std::size_t>(ffn), hc);
                } else {
                    kernel_moe_router_topk_exl3_desc(
                        static_cast<const float*>(im.verify_router_dev_.data()),
                        static_cast<std::uint32_t*>(im.verify_desc_dev_.data()),
                        static_cast<std::uint32_t*>(im.verify_tok_mask_dev_.data()),
                        static_cast<float*>(im.verify_tok_w_dev_.data()),
                        static_cast<std::uint32_t*>(im.verify_meta_dev_.data()),
                        l_base, im.exl3_slot_bytes, im.exl3_gu_proj_bytes, im.exl3_gu_tr_bytes, im.exl3_d_tr_bytes,
                        M, static_cast<std::uint32_t>(n_exp), static_cast<std::uint32_t>(n_used));
                    kernel_moe_exl3_batch_hc_f16(
                        static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                        static_cast<const std::uint32_t*>(im.verify_desc_dev_.data()),
                        static_cast<const std::uint32_t*>(im.verify_tok_mask_dev_.data()),
                        static_cast<const float*>(im.verify_tok_w_dev_.data()),
                        static_cast<const std::uint32_t*>(im.verify_meta_dev_.data()),
                        res_ptr,
                        static_cast<const float*>(im.pre_inject.data()),
                        M, max_u, ec, static_cast<std::size_t>(ffn), hc);
                }
                kernel_moe_exl3_add_shared_q4_hc_f16(
                    static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                    static_cast<const std::uint32_t*>(ms->sh_gate->packed.data()),
                    static_cast<const std::uint16_t*>(ms->sh_gate->scales.data()),
                    static_cast<const std::uint32_t*>(ms->sh_up->packed.data()),
                    static_cast<const std::uint16_t*>(ms->sh_up->scales.data()),
                    static_cast<const std::uint32_t*>(ms->sh_down->packed.data()),
                    static_cast<const std::uint16_t*>(ms->sh_down->scales.data()),
                    ms->gate_inp_shexp_dev ? static_cast<const float*>(ms->gate_inp_shexp_dev->data()) : nullptr,
                    res_ptr,
                    static_cast<const float*>(im.pre_inject.data()),
                    M, ec, static_cast<std::size_t>(ffn), hc);
                if (do_vprof) vp_moe_k += vpt() - tm2;
                if (safe_mode) {
                    im.vram_ex_hits += static_cast<std::size_t>(M * n_used);
                    im.hits += static_cast<std::size_t>(M * n_used);
                }
                continue;
            }
            const Impl::LayerSlots& L = im.layer_slots[static_cast<std::size_t>(il)];
            const std::uint32_t* vram_slot_tab =
                static_cast<const std::uint32_t*>(im.moe_slot_table_dev.data()) +
                static_cast<std::size_t>(il) * static_cast<std::size_t>(n_exp);
            const std::uint64_t sh_gp = reinterpret_cast<std::uint64_t>(ms->sh_gate->packed.data());
            const std::uint64_t sh_gs = reinterpret_cast<std::uint64_t>(ms->sh_gate->scales.data());
            const std::uint64_t sh_up = reinterpret_cast<std::uint64_t>(ms->sh_up->packed.data());
            const std::uint64_t sh_us = reinterpret_cast<std::uint64_t>(ms->sh_up->scales.data());
            const std::uint64_t sh_dp = reinterpret_cast<std::uint64_t>(ms->sh_down->packed.data());
            const std::uint64_t sh_ds = reinterpret_cast<std::uint64_t>(ms->sh_down->scales.data());
            const bool layer_can_miss = safe_mode && (im.layer_miss_count(il) > 0);
            kernel_moe_router_topk_verify_desc(
                static_cast<const float*>(im.verify_router_dev_.data()),
                vram_slot_tab,
                static_cast<const float*>(im.pre_hc_mixed_f32.data()),
                ms->gate_inp_shexp_dev ? static_cast<const float*>(ms->gate_inp_shexp_dev->data()) : nullptr,
                static_cast<std::uint32_t*>(im.verify_desc_dev_.data()),
                static_cast<std::uint32_t*>(im.verify_tok_mask_dev_.data()),
                static_cast<float*>(im.verify_tok_w_dev_.data()),
                static_cast<std::uint32_t*>(im.verify_meta_dev_.data()),
                layer_can_miss ? im.verify_sel_h_.data() : nullptr,
                layer_can_miss ? im.verify_miss_tok_h_.data() : nullptr,
                layer_can_miss ? im.verify_miss_ids_h_.data() : nullptr,
                layer_can_miss ? im.verify_miss_w_h_.data() : nullptr,
                vram_base, spill_base, L.base_off, L.slot_size, static_cast<std::uint64_t>(im.spill_slot_size),
                L.g_off, L.g_packed_bytes, L.u_off, L.u_packed_bytes, L.d_off, L.d_packed_bytes,
                sh_gp, sh_gs, sh_up, sh_us, sh_dp, sh_ds,
                im.moe_lam_, im.moe_prot_, M,
                static_cast<std::uint32_t>(n_exp), static_cast<std::uint32_t>(n_used), embd,
                safe_mode ? nullptr : im.moe_miss_flag_pinned.data(),
                layer_can_miss ? im.verify_meta_h_.data() : nullptr,
                L.q3_base_off, static_cast<std::uint64_t>(L.q3_slot_size),
                static_cast<std::uint64_t>(L.q3_g_off), static_cast<std::uint64_t>(L.q3_g_packed_bytes),
                static_cast<std::uint64_t>(L.q3_u_off), static_cast<std::uint64_t>(L.q3_u_packed_bytes),
                static_cast<std::uint64_t>(L.q3_d_off), static_cast<std::uint64_t>(L.q3_d_packed_bytes),
                L.q2_base_off, static_cast<std::uint64_t>(L.q2_slot_size),
                static_cast<std::uint64_t>(L.q2_g_off), static_cast<std::uint64_t>(L.q2_g_packed_bytes),
                static_cast<std::uint64_t>(L.q2_u_off), static_cast<std::uint64_t>(L.q2_u_packed_bytes),
                static_cast<std::uint64_t>(L.q2_d_off), static_cast<std::uint64_t>(L.q2_d_packed_bytes));
            kernel_moe_verify_batch_hc_f16(
                static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                static_cast<const std::uint32_t*>(im.verify_desc_dev_.data()),
                static_cast<const std::uint32_t*>(im.verify_tok_mask_dev_.data()),
                static_cast<const float*>(im.verify_tok_w_dev_.data()),
                static_cast<const std::uint32_t*>(im.verify_meta_dev_.data()),
                res_ptr,
                static_cast<const float*>(im.pre_inject.data()),
                M, max_u, ec, static_cast<std::size_t>(ffn), hc);
            if (do_vprof) vp_moe_k += vpt() - tm2;
            if (layer_can_miss) {
                q.wait();
                const int n_miss = static_cast<int>(im.verify_meta_h_[1]);
                total_safe_misses += n_miss;
                float* urow = im.usage.data() + static_cast<std::size_t>(il) * static_cast<std::size_t>(n_exp);
                int n_vram_u = 0, n_spill_u = 0;
                for (int t = 0; t < M; ++t) {
                    for (int k = 0; k < n_used; ++k) {
                        const int ex = static_cast<int>(im.verify_sel_h_[static_cast<std::size_t>(t) * static_cast<std::size_t>(n_used) + static_cast<std::size_t>(k)]);
                        if (ex >= 0 && ex < n_exp) {
                            urow[ex] += 1.0f;
                            if (L.expert_slot[static_cast<std::size_t>(ex)] >= 0 ||
                                (static_cast<std::size_t>(ex) < L.expert_q3_slot.size() &&
                                 L.expert_q3_slot[static_cast<std::size_t>(ex)] >= 0) ||
                                (static_cast<std::size_t>(ex) < L.expert_q2_slot.size() &&
                                 L.expert_q2_slot[static_cast<std::size_t>(ex)] >= 0)) ++n_vram_u;
                            else if (im.spill_map.find(Impl::spill_key(il, ex)) != im.spill_map.end()) ++n_spill_u;
                        }
                    }
                }
                im.vram_ex_hits += static_cast<std::size_t>(n_vram_u);
                im.spill_ex_hits += static_cast<std::size_t>(n_spill_u);
                im.cpu_ex_misses += static_cast<std::size_t>(n_miss);
                if (n_miss > 0) {
                    im.misses += static_cast<std::size_t>(n_miss);
                    im.hits += static_cast<std::size_t>(M * n_used - n_miss);
                    q.memcpy(im.verify_hc_mixed_h_.data(), im.pre_hc_mixed_f32.data(), mc * ec * sizeof(float)).wait();
                    std::memset(im.verify_moe_corr_h_.data(), 0, mc * ec * sizeof(float));
                    for (int t = 0; t < M; ++t) {
                        std::vector<int> ex_t;
                        std::vector<float> w_t;
                        for (int i = 0; i < n_miss; ++i) {
                            if (static_cast<int>(im.verify_miss_tok_h_[i]) == t) {
                                const int ex = static_cast<int>(im.verify_miss_ids_h_[i]);
                                ex_t.push_back(ex);
                                w_t.push_back(im.verify_miss_w_h_[i]);
                                if (L.n_slots > 0 && im.raw_arena && im.promo_pending.load() < 64) {
                                    im.enqueue_promotion(il, ex, urow[ex]);
                                }
                            }
                        }
                        if (!ex_t.empty()) {
                            if (!im.run_cpu_microbatch(il, ex_t, w_t,
                                                       im.verify_hc_mixed_h_.data() + static_cast<std::size_t>(t) * ec,
                                                       im.verify_moe_corr_h_.data() + static_cast<std::size_t>(t) * ec,
                                                       embd, ffn)) {
                                return false;
                            }
                        }
                    }
                    q.memcpy(im.verify_moe_corr_dev_.data(), im.verify_moe_corr_h_.data(), mc * ec * sizeof(float));
                    kernel_hc_combine_batch_f32(res_ptr, static_cast<const float*>(im.verify_moe_corr_dev_.data()),
                                                static_cast<const float*>(im.pre_inject.data()), M, hc, embd);
                } else {
                    im.hits += static_cast<std::size_t>(M * n_used);
                }
            } else if (safe_mode) {
                im.vram_ex_hits += static_cast<std::size_t>(M * n_used);
                im.hits += static_cast<std::size_t>(M * n_used);
            }
        }

        // Save post-layer-39 trunk hidden states for MTP catch-up on accept.
        const double tlm0 = do_vprof ? vpt() : 0.0;
        q.memcpy(im.verify_trunk_h_dev_.data(), res_ptr, mc * hc_dim * sizeof(float));
        if (!im.prefill_hc_mix_verify("output_hc_", res_ptr, M, hc, embd, hc_lr, false, eps)) return false;
        static const bool lm_fused_argmax = []() {
            const char* e = bm_getenv_cstr("BATTLEMAGE_LM_FUSED_ARGMAX");
            return !(e && e[0] == '0');
        }();
        if (is_wide) {
            if (lm_fused_argmax && want_argmax && !out_logits &&
                im.lm_head_w && (im.lm_head_w->cols % 32u) == 0u && im.lm_head_w->cols >= 128u) {
                for (int c0 = 0; c0 < M; c0 += 8) {
                    const int cm = std::min(8, M - c0);
                    kernel_linear_q4_w4a8_argmax_f16(
                        static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()) + static_cast<std::size_t>(c0) * ec,
                        static_cast<const std::uint32_t*>(im.lm_head_w->packed.data()),
                        static_cast<const std::uint16_t*>(im.lm_head_w->scales.data()),
                        static_cast<std::int32_t*>(im.verify_argmax_dev_.data()) + static_cast<std::size_t>(c0),
                        static_cast<std::size_t>(cm), im.lm_head_w->cols, im.lm_head_w->rows);
                    q.memcpy(im.verify_argmax_h_.data() + static_cast<std::size_t>(c0),
                             static_cast<const std::int32_t*>(im.verify_argmax_dev_.data()) + static_cast<std::size_t>(c0),
                             static_cast<std::size_t>(cm) * sizeof(std::int32_t));
                }
            } else if (use_lm_top64_v) {
                for (int c0 = 0; c0 < M; c0 += 8) {
                    const int cm = std::min(8, M - c0);
                    kernel_linear_q4_w4a8_top64_f16(
                        static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()) + static_cast<std::size_t>(c0) * ec,
                        static_cast<const std::uint32_t*>(im.lm_head_w->packed.data()),
                        static_cast<const std::uint16_t*>(im.lm_head_w->scales.data()),
                        static_cast<float*>(im.verify_logits_dev_.data()) + static_cast<std::size_t>(c0) * static_cast<std::size_t>(vocab),
                        static_cast<float*>(im.lm_top64_val_dev.data()) + static_cast<std::size_t>(c0) * 64u,
                        static_cast<std::int32_t*>(im.lm_top64_idx_dev.data()) + static_cast<std::size_t>(c0) * 64u,
                        static_cast<std::size_t>(cm), im.lm_head_w->cols, im.lm_head_w->rows);
                    q.memcpy(im.lm_top64_val_host.data() + static_cast<std::size_t>(c0) * 64u,
                             static_cast<const float*>(im.lm_top64_val_dev.data()) + static_cast<std::size_t>(c0) * 64u,
                             static_cast<std::size_t>(cm) * 64u * sizeof(float));
                    q.memcpy(im.lm_top64_idx_host.data() + static_cast<std::size_t>(c0) * 64u,
                             static_cast<const std::int32_t*>(im.lm_top64_idx_dev.data()) + static_cast<std::size_t>(c0) * 64u,
                             static_cast<std::size_t>(cm) * 64u * sizeof(std::int32_t));
                }
            } else {
                im.linear_low_m(static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()), im.lm_head_w,
                                static_cast<float*>(im.verify_logits_dev_.data()), mc, true);
                if (want_argmax) {
                    kernel_argmax_f32_batch(static_cast<const float*>(im.verify_logits_dev_.data()),
                                            static_cast<std::int32_t*>(im.verify_argmax_dev_.data()),
                                            M, static_cast<std::size_t>(vocab));
                    q.memcpy(im.verify_argmax_h_.data(), im.verify_argmax_dev_.data(), mc * sizeof(std::int32_t));
                }
                if (out_logits) {
                    q.memcpy(im.verify_logits_host_.data(), im.verify_logits_dev_.data(),
                             mc * static_cast<std::size_t>(vocab) * sizeof(float));
                }
            }
        } else if (lm_fused_argmax && want_argmax && !out_logits && M >= 1 && M <= 8 &&
            im.lm_head_w && (im.lm_head_w->cols % 32u) == 0u && im.lm_head_w->cols >= 128u) {
            kernel_linear_q4_w4a8_argmax_f16(
                static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                static_cast<const std::uint32_t*>(im.lm_head_w->packed.data()),
                static_cast<const std::uint16_t*>(im.lm_head_w->scales.data()),
                static_cast<std::int32_t*>(im.verify_argmax_dev_.data()),
                mc, im.lm_head_w->cols, im.lm_head_w->rows);
            q.memcpy(im.verify_argmax_h_.data(), im.verify_argmax_dev_.data(), mc * sizeof(std::int32_t));
        } else if (use_lm_top64_v) {
            kernel_linear_q4_w4a8_top64_f16(
                static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()),
                static_cast<const std::uint32_t*>(im.lm_head_w->packed.data()),
                static_cast<const std::uint16_t*>(im.lm_head_w->scales.data()),
                static_cast<float*>(im.verify_logits_dev_.data()),
                static_cast<float*>(im.lm_top64_val_dev.data()),
                static_cast<std::int32_t*>(im.lm_top64_idx_dev.data()),
                mc, im.lm_head_w->cols, im.lm_head_w->rows);
            q.memcpy(im.lm_top64_val_host.data(), im.lm_top64_val_dev.data(), mc * 64u * sizeof(float));
            q.memcpy(im.lm_top64_idx_host.data(), im.lm_top64_idx_dev.data(), mc * 64u * sizeof(std::int32_t));
        } else {
            im.linear_low_m(static_cast<const std::uint16_t*>(im.pre_hc_mixed_f16.data()), im.lm_head_w,
                            static_cast<float*>(im.verify_logits_dev_.data()), mc, true);
            if (want_argmax) {
                kernel_argmax_f32_batch(static_cast<const float*>(im.verify_logits_dev_.data()),
                                        static_cast<std::int32_t*>(im.verify_argmax_dev_.data()),
                                        M, static_cast<std::size_t>(vocab));
                q.memcpy(im.verify_argmax_h_.data(), im.verify_argmax_dev_.data(), mc * sizeof(std::int32_t));
            }
            if (out_logits) {
                q.memcpy(im.verify_logits_host_.data(), im.verify_logits_dev_.data(),
                         mc * static_cast<std::size_t>(vocab) * sizeof(float));
            }
        }
        if (!graph_mode) {
            q.wait();
            if (do_vprof) {
                vp_lm = subprof_now_ms() - tlm0;
                const double tot = vp_ple + vp_gdn_hc + vp_gdn_proj + vp_gdn_rec + vp_qsa_hc + vp_qsa_attn +
                                   vp_moe_hc + vp_moe_rt + vp_moe_k + vp_df + vp_lm;
                std::fprintf(stderr,
                    "[vprof M=%d] tot=%.2f | ple=%.2f gdn_hc=%.2f gdn_p=%.2f gdn_r=%.2f qsa_hc=%.2f qsa_pa=%.2f moe_hc=%.2f moe_rt=%.2f moe_k=%.2f df=%.2f lm=%.2f\n",
                    M, tot, vp_ple, vp_gdn_hc, vp_gdn_proj, vp_gdn_rec, vp_qsa_hc, vp_qsa_attn,
                    vp_moe_hc, vp_moe_rt, vp_moe_k, vp_df, vp_lm);
            }
            if (safe_mode && total_safe_misses == 0 && im.verify_safe_cooldown_ > 0) {
                --im.verify_safe_cooldown_;
            }
        }
        return true;
    };

    const bool can_graph = im.use_verify_graph_ && im.use_command_graph &&
                           M >= 2 && M <= 8 && pos0 > 0 && im.verify_safe_cooldown_ == 0;
    if (can_graph) {
        const int bank = im.use_pingpong ? im.state_bank : 0;
        const int aidx = want_argmax ? 1 : 0;
        void* cur_scratch = get_sycl_scratch(1);
        auto& slot = im.verify_graphs_[M][bank][aidx];
        const bool slot_ok = slot.valid && slot.vocab == vocab &&
                             slot.lam == im.moe_lam_ && slot.prot == im.moe_prot_ &&
                             slot.min_qsa_kv_cap <= min_qsa_kv_cap &&
                             slot.min_qsa_mask_cap <= min_qsa_mask_cap &&
                             slot.df_ready == im.df_gpu.ready &&
                             slot.df_tap_mean == im.df_gpu.tap_use_mean &&
                             slot.scratch_ptr == cur_scratch;
        if (!slot_ok) {
            try {
                q.wait();
                namespace syclexp = sycl::ext::oneapi::experimental;
                syclexp::command_graph<syclexp::graph_state::modifiable> g(
                    q.get_context(), q.get_device(),
                    sycl::property_list{syclexp::property::graph::assume_buffer_outlives_graph{}});
                g.begin_recording(q);
                const bool cap_ok = run_pass(false, true);
                g.end_recording();
                if (!cap_ok) return false;
                slot.exec.emplace(g.finalize());
                slot.vocab = vocab;
                slot.lam = im.moe_lam_;
                slot.prot = im.moe_prot_;
                slot.min_qsa_kv_cap = min_qsa_kv_cap;
                slot.min_qsa_mask_cap = min_qsa_mask_cap;
                slot.df_ready = im.df_gpu.ready;
                slot.df_tap_mean = im.df_gpu.tap_use_mean;
                slot.scratch_ptr = cur_scratch;
                slot.valid = true;
            } catch (const std::exception& e) {
                std::cerr << "Qwen4GpuBackend: verify graph capture failed (" << e.what()
                          << "); falling back to eager verify.\n";
                im.use_verify_graph_ = false;
                slot.valid = false;
                slot.exec.reset();
            }
        }
        if (slot.valid && slot.exec.has_value()) {
            im.moe_miss_flag_pinned[0] = 0;
            q.ext_oneapi_graph(*slot.exec).wait();
            if (im.moe_miss_flag_pinned[0] == 0) {
                im.vram_ex_hits += static_cast<std::size_t>(M * im.n_layers * n_used);
                im.hits += static_cast<std::size_t>(M * im.n_layers * n_used);
                if (want_argmax) out_argmax.assign(im.verify_argmax_h_.data(), im.verify_argmax_h_.data() + M);
                if (out_logits) {
                    if (use_lm_top64_v) scatter_top64_v();
                    else out_logits->assign(im.verify_logits_host_.data(), im.verify_logits_host_.data() + mc * static_cast<std::size_t>(vocab));
                }
                return true;
            }
            im.moe_miss_flag_pinned[0] = 0;
            im.verify_safe_cooldown_ = 4;
            if (!run_pass(true, false)) return false;
            if (want_argmax) out_argmax.assign(im.verify_argmax_h_.data(), im.verify_argmax_h_.data() + M);
            if (out_logits) {
                if (use_lm_top64_v) scatter_top64_v();
                else out_logits->assign(im.verify_logits_host_.data(), im.verify_logits_host_.data() + mc * static_cast<std::size_t>(vocab));
            }
            return true;
        }
    }

    if (im.verify_safe_cooldown_ > 0) {
        if (!run_pass(true, false)) return false;
    } else {
        if (!run_pass(false, false)) return false;
        if (im.moe_miss_flag_pinned[0] != 0) {
            im.moe_miss_flag_pinned[0] = 0;
            im.verify_safe_cooldown_ = 4;
            if (!run_pass(true, false)) return false;
        } else {
            im.vram_ex_hits += static_cast<std::size_t>(M * im.n_layers * n_used);
            im.hits += static_cast<std::size_t>(M * im.n_layers * n_used);
        }
    }
    if (want_argmax) {
        out_argmax.assign(im.verify_argmax_h_.data(), im.verify_argmax_h_.data() + M);
    }
    if (out_logits) {
        if (use_lm_top64_v) scatter_top64_v();
        else out_logits->assign(im.verify_logits_host_.data(), im.verify_logits_host_.data() + mc * static_cast<std::size_t>(vocab));
    }
    return true;
}

bool Qwen4GpuBackend::verify_commit_accept(int accepted_idx, int M, std::int64_t pos0) {
    Impl& im = *impl_;
    if (accepted_idx < 0 || accepted_idx >= M) return false;
    const bool is_wide_commit = im.wide_verify_active_ && M > 8 &&
                                M == im.wide_verify_M_ && pos0 == im.wide_verify_pos0_;
    if (!is_wide_commit && accepted_idx >= im.verify_snap_cap_) return false;
    auto& q = get_sycl_queue();
    Buffer& dst_st = (im.state_bank == 1) ? im.gdn_state_snap_pool : im.gdn_state_pool;
    Buffer& dst_hi = (im.state_bank == 1) ? im.gdn_hist_snap_pool : im.gdn_hist_pool;
    if (is_wide_commit) {
        im.wide_verify_active_ = false;
        int exact_slot = -1;
        for (int cp = 1; cp <= 5; ++cp) {
            if (accepted_idx == im.wide_verify_cp_m_[cp]) { exact_slot = cp; break; }
        }
        if (exact_slot >= 1) {
            if (dst_st.size() > 0 && im.verify_gdn_state_[static_cast<std::size_t>(exact_slot)]) {
                q.memcpy(dst_st.data(), im.verify_gdn_state_[static_cast<std::size_t>(exact_slot)]->data(), dst_st.size());
            }
            if (dst_hi.size() > 0 && im.verify_gdn_hist_[static_cast<std::size_t>(exact_slot)]) {
                q.memcpy(dst_hi.data(), im.verify_gdn_hist_[static_cast<std::size_t>(exact_slot)]->data(), dst_hi.size());
            }
            for (int il = 0; il < im.n_layers; ++il) {
                if (static_cast<std::size_t>(il) >= im.ple_dev.size()) break;
                const auto& pl = im.ple_dev[static_cast<std::size_t>(il)];
                if (!pl.hist_dev || pl.hist_cap <= 0) continue;
                float* dst_p = im.ple_hist_ptr_bank(il, im.state_bank);
                auto& src_p = im.verify_ple_hist_[static_cast<std::size_t>(il)][static_cast<std::size_t>(accepted_idx)];
                if (dst_p && src_p) {
                    q.memcpy(dst_p, src_p->data(), static_cast<std::size_t>(pl.hist_cap) * sizeof(float));
                }
            }
            im.current_pos = pos0 + accepted_idx;
            im.last_seen_pos = pos0 + accepted_idx;
            if (im.df_gpu.ready) {
                im.df_ingest_fc_rows(static_cast<const float*>(im.df_gpu.verify_acc_dev.data()),
                                     static_cast<int>(pos0), accepted_idx + 1, nullptr);
            }
            if (im.mtp_ready_ && im.model) {
                const auto& cfg = im.model->qwen4_config();
                const int hc = static_cast<int>(cfg.hc_count);
                const int embd = static_cast<int>(cfg.embd_dim);
                const std::size_t hc_bytes = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd) * sizeof(float);
                im.ensure_mtp_h_buffers(hc, embd);
                const std::uint8_t* src_base = static_cast<const std::uint8_t*>(im.verify_trunk_h_dev_.data());
                std::uint8_t* ring_base = static_cast<std::uint8_t*>(im.mtp_h_ring_dev_.data());
                for (int j = 0; j <= accepted_idx; ++j) {
                    q.memcpy(ring_base + static_cast<std::size_t>((pos0 + j) & 63) * hc_bytes,
                             src_base + static_cast<std::size_t>(j) * hc_bytes, hc_bytes);
                }
                q.memcpy(im.mtp_pending_h_dev_.data(),
                         src_base + static_cast<std::size_t>(accepted_idx) * hc_bytes, hc_bytes);
            }
            q.wait();
            return true;
        }
        // Mid-checkpoint reject: restore nearest earlier checkpoint (0..4) and replay 1..6 tokens
        // through the standard graphed M<=8 verify path for exact ndiff=0 parity.
        int best = 0;
        for (int cp = 1; cp <= 4; ++cp) {
            if (im.wide_verify_cp_m_[cp] < accepted_idx) best = cp;
        }
        const int replay_start = im.wide_verify_cp_m_[best] + 1;
        const int replay_len = accepted_idx - replay_start + 1;
        if (replay_len < 1 || replay_len > 8) return false;
        if (dst_st.size() > 0 && im.verify_gdn_state_[static_cast<std::size_t>(best)]) {
            q.memcpy(dst_st.data(), im.verify_gdn_state_[static_cast<std::size_t>(best)]->data(), dst_st.size());
        }
        if (dst_hi.size() > 0 && im.verify_gdn_hist_[static_cast<std::size_t>(best)]) {
            q.memcpy(dst_hi.data(), im.verify_gdn_hist_[static_cast<std::size_t>(best)]->data(), dst_hi.size());
        }
        for (int il = 0; il < im.n_layers; ++il) {
            if (static_cast<std::size_t>(il) >= im.ple_dev.size()) break;
            const auto& pl = im.ple_dev[static_cast<std::size_t>(il)];
            if (!pl.hist_dev || pl.hist_cap <= 0) continue;
            float* dst_p = im.ple_hist_ptr_bank(il, im.state_bank);
            auto& src_p = (best == 0)
                ? im.verify_ple_pre_hist_[static_cast<std::size_t>(il)]
                : im.verify_ple_hist_[static_cast<std::size_t>(il)][static_cast<std::size_t>(im.wide_verify_cp_m_[best])];
            if (dst_p && src_p) {
                q.memcpy(dst_p, src_p->data(), static_cast<std::size_t>(pl.hist_cap) * sizeof(float));
            }
        }
        if (replay_start > 0) {
            if (im.df_gpu.ready) {
                im.df_ingest_fc_rows(static_cast<const float*>(im.df_gpu.verify_acc_dev.data()),
                                     static_cast<int>(pos0), replay_start, nullptr);
            }
            if (im.mtp_ready_ && im.model) {
                const auto& cfg = im.model->qwen4_config();
                const int hc = static_cast<int>(cfg.hc_count);
                const int embd = static_cast<int>(cfg.embd_dim);
                const std::size_t hc_bytes = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd) * sizeof(float);
                im.ensure_mtp_h_buffers(hc, embd);
                const std::uint8_t* src_base = static_cast<const std::uint8_t*>(im.verify_trunk_h_dev_.data());
                std::uint8_t* ring_base = static_cast<std::uint8_t*>(im.mtp_h_ring_dev_.data());
                for (int j = 0; j < replay_start; ++j) {
                    q.memcpy(ring_base + static_cast<std::size_t>((pos0 + j) & 63) * hc_bytes,
                             src_base + static_cast<std::size_t>(j) * hc_bytes, hc_bytes);
                }
            }
        }
        q.wait();
        std::vector<std::int32_t> sub_tokens(
            im.wide_verify_tokens_.begin() + static_cast<std::ptrdiff_t>(replay_start),
            im.wide_verify_tokens_.begin() + static_cast<std::ptrdiff_t>(accepted_idx + 1));
        std::vector<std::int64_t> sub_ple;
        if (!im.wide_verify_ple_rows_.empty() && im.model) {
            const std::size_t nh_ple = static_cast<std::size_t>(im.model->qwen4_config().ple_n_heads);
            if (nh_ple > 0 && im.wide_verify_ple_rows_.size() >= static_cast<std::size_t>(M) * nh_ple) {
                sub_ple.assign(
                    im.wide_verify_ple_rows_.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(replay_start) * nh_ple),
                    im.wide_verify_ple_rows_.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(accepted_idx + 1) * nh_ple));
            }
        }
        std::vector<std::int32_t> dummy_am;
        if (!verify_trunk_batch(sub_tokens, pos0 + replay_start, sub_ple, true, dummy_am, nullptr)) return false;
        return verify_commit_accept(replay_len - 1, replay_len, pos0 + replay_start);
    }
    im.wide_verify_active_ = false;
    if (dst_st.size() > 0 && im.verify_gdn_state_[static_cast<std::size_t>(accepted_idx)]) {
        q.memcpy(dst_st.data(), im.verify_gdn_state_[static_cast<std::size_t>(accepted_idx)]->data(), dst_st.size());
    }
    if (dst_hi.size() > 0 && im.verify_gdn_hist_[static_cast<std::size_t>(accepted_idx)]) {
        q.memcpy(dst_hi.data(), im.verify_gdn_hist_[static_cast<std::size_t>(accepted_idx)]->data(), dst_hi.size());
    }
    for (int il = 0; il < im.n_layers; ++il) {
        if (static_cast<std::size_t>(il) >= im.ple_dev.size()) break;
        const auto& pl = im.ple_dev[static_cast<std::size_t>(il)];
        if (!pl.hist_dev || pl.hist_cap <= 0) continue;
        float* dst_p = im.ple_hist_ptr_bank(il, im.state_bank);
        auto& src_p = im.verify_ple_hist_[static_cast<std::size_t>(il)][static_cast<std::size_t>(accepted_idx)];
        if (dst_p && src_p) {
            q.memcpy(dst_p, src_p->data(), static_cast<std::size_t>(pl.hist_cap) * sizeof(float));
        }
    }
    im.current_pos = pos0 + accepted_idx;
    im.last_seen_pos = pos0 + accepted_idx;
    if (im.df_gpu.ready) {
        // Keep the DFlash context ring in sync with every committed verify state:
        // if verify fell back to a second safe pass, both passes accumulated into
        // verify_acc_dev, so recount the target taps from the stored post-pass residual
        // using pre_hc_mixed_f32? No: capture the clean tap sums during exact target pass.
        // Since non-graph verify executes once for all M tokens and accumulates per target layer
        // in the first pass (safe_cooldown==0), ensure verify_acc_dev is not double-counted.
        // (If a safe retry ran, run_pass cleared verify_acc_dev at its start, so the final pass is authoritative.)
        im.df_ingest_fc_rows(static_cast<const float*>(im.df_gpu.verify_acc_dev.data()),
                             static_cast<int>(pos0), accepted_idx + 1, nullptr);
    }
    if (im.mtp_ready_ && im.model) {
        const auto& cfg = im.model->qwen4_config();
        const int hc = static_cast<int>(cfg.hc_count);
        const int embd = static_cast<int>(cfg.embd_dim);
        const std::size_t hc_bytes = static_cast<std::size_t>(hc) * static_cast<std::size_t>(embd) * sizeof(float);
        im.ensure_mtp_h_buffers(hc, embd);
        const std::uint8_t* src_base = static_cast<const std::uint8_t*>(im.verify_trunk_h_dev_.data());
        std::uint8_t* ring_base = static_cast<std::uint8_t*>(im.mtp_h_ring_dev_.data());
        for (int j = 0; j <= accepted_idx; ++j) {
            q.memcpy(ring_base + static_cast<std::size_t>((pos0 + j) & 63) * hc_bytes,
                     src_base + static_cast<std::size_t>(j) * hc_bytes, hc_bytes);
        }
        q.memcpy(im.mtp_pending_h_dev_.data(),
                 src_base + static_cast<std::size_t>(accepted_idx) * hc_bytes, hc_bytes);
    }
    q.wait();
    return true;
}

std::size_t Qwen4GpuBackend::resident_bytes() const { return impl_->resident_total; }
std::size_t Qwen4GpuBackend::expert_cache_bytes() const { return impl_->raw_arena_size; }
std::size_t Qwen4GpuBackend::expert_misses() const { return impl_->misses; }
std::size_t Qwen4GpuBackend::expert_hits() const { return impl_->hits; }

} // namespace battlemage
#endif // BATTLEMAGE_USE_SYCL
