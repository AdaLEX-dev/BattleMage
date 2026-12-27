#include <battlemage/device.h>
#include "gguf_reader.h"
#include "runtime.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace battlemage;

#define BM_CHECK(cond)                                                                             \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "CHECK FAILED: " #cond " (" << __FILE__ << ":" << __LINE__ << ")\n";      \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

struct KVEntry {
    std::string key;
    GGUFValueType type;
    std::uint32_t u32 = 0;
    float f32 = 0.0f;
};

struct TensorEntry {
    std::string name;
    std::vector<std::int64_t> dims;
    std::vector<float> data;
    std::uint64_t offset = 0;
};

std::uint64_t align32(std::uint64_t v) {
    return (v + 31u) & ~31u;
}

void write_pad32(std::ofstream& os) {
    auto pos = static_cast<std::uint64_t>(os.tellp());
    auto aligned = align32(pos);
    for (std::uint64_t i = pos; i < aligned; ++i) {
        char z = 0;
        os.write(&z, 1);
    }
}

void write_tiny_gguf(const std::filesystem::path& path,
                     int vocab_size, int embd_dim, int n_layers,
                     int n_heads, int n_kv_heads, int ffn_dim, int ctx_len) {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> wdist(-0.08f, 0.08f);
    std::uniform_real_distribution<float> ndist(0.8f, 1.2f);

    auto make_rand = [&](std::size_t n, bool is_norm = false) {
        std::vector<float> v(n);
        for (auto& x : v) x = is_norm ? ndist(rng) : wdist(rng);
        return v;
    };

    std::vector<KVEntry> kvs = {
        {"llama.context_length", GGUFValueType::UINT32, static_cast<std::uint32_t>(ctx_len), 0.0f},
        {"llama.embedding_length", GGUFValueType::UINT32, static_cast<std::uint32_t>(embd_dim), 0.0f},
        {"llama.block_count", GGUFValueType::UINT32, static_cast<std::uint32_t>(n_layers), 0.0f},
        {"llama.attention.head_count", GGUFValueType::UINT32, static_cast<std::uint32_t>(n_heads), 0.0f},
        {"llama.attention.head_count_kv", GGUFValueType::UINT32, static_cast<std::uint32_t>(n_kv_heads), 0.0f},
        {"llama.feed_forward_length", GGUFValueType::UINT32, static_cast<std::uint32_t>(ffn_dim), 0.0f},
        {"llama.rope.freq_base", GGUFValueType::FLOAT32, 0u, 10000.0f},
    };

    const int head_dim = embd_dim / n_heads;
    const int kv_dim = n_kv_heads * head_dim;

    std::vector<TensorEntry> tensors;
    tensors.push_back({"token_embd.weight", {vocab_size, embd_dim}, make_rand(vocab_size * embd_dim), 0});
    for (int l = 0; l < n_layers; ++l) {
        std::string p = "blk." + std::to_string(l) + ".";
        tensors.push_back({p + "attn_norm.weight", {embd_dim}, make_rand(embd_dim, true), 0});
        tensors.push_back({p + "attn_q.weight", {embd_dim, embd_dim}, make_rand(embd_dim * embd_dim), 0});
        tensors.push_back({p + "attn_k.weight", {kv_dim, embd_dim}, make_rand(kv_dim * embd_dim), 0});
        tensors.push_back({p + "attn_v.weight", {kv_dim, embd_dim}, make_rand(kv_dim * embd_dim), 0});
        tensors.push_back({p + "attn_output.weight", {embd_dim, embd_dim}, make_rand(embd_dim * embd_dim), 0});
        tensors.push_back({p + "ffn_norm.weight", {embd_dim}, make_rand(embd_dim, true), 0});
        tensors.push_back({p + "ffn_gate.weight", {ffn_dim, embd_dim}, make_rand(ffn_dim * embd_dim), 0});
        tensors.push_back({p + "ffn_up.weight", {ffn_dim, embd_dim}, make_rand(ffn_dim * embd_dim), 0});
        tensors.push_back({p + "ffn_down.weight", {embd_dim, ffn_dim}, make_rand(embd_dim * ffn_dim), 0});
    }
    tensors.push_back({"output_norm.weight", {embd_dim}, make_rand(embd_dim, true), 0});
    tensors.push_back({"output.weight", {vocab_size, embd_dim}, make_rand(vocab_size * embd_dim), 0});

    std::uint64_t offset = 0;
    for (auto& t : tensors) {
        t.offset = offset;
        offset += t.data.size() * sizeof(float);
        offset = align32(offset);
    }

    std::ofstream os(path, std::ios::binary);
    BM_CHECK(os.is_open());

    GGUFHeader hdr;
    hdr.magic = 0x46554747;
    hdr.version = 3;
    hdr.tensor_count = tensors.size();
    hdr.kv_count = kvs.size();
    os.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

    for (const auto& kv : kvs) {
        std::uint64_t klen = kv.key.size();
        os.write(reinterpret_cast<const char*>(&klen), sizeof(klen));
        os.write(kv.key.data(), static_cast<std::streamsize>(klen));
        auto raw_type = static_cast<std::uint32_t>(kv.type);
        os.write(reinterpret_cast<const char*>(&raw_type), sizeof(raw_type));
        if (kv.type == GGUFValueType::UINT32) {
            os.write(reinterpret_cast<const char*>(&kv.u32), 4);
        } else if (kv.type == GGUFValueType::FLOAT32) {
            os.write(reinterpret_cast<const char*>(&kv.f32), 4);
        }
    }

    for (const auto& t : tensors) {
        std::uint64_t nlen = t.name.size();
        os.write(reinterpret_cast<const char*>(&nlen), sizeof(nlen));
        os.write(t.name.data(), static_cast<std::streamsize>(nlen));
        auto ndims = static_cast<std::uint32_t>(t.dims.size());
        os.write(reinterpret_cast<const char*>(&ndims), 4);
        // Official GGUF v3 stores dims innermost-first [ne0, ne1, ...]
        for (auto it = t.dims.rbegin(); it != t.dims.rend(); ++it) {
            std::uint64_t d = static_cast<std::uint64_t>(*it);
            os.write(reinterpret_cast<const char*>(&d), sizeof(d));
        }
        auto raw_type = static_cast<std::uint32_t>(GGMLType::F32);
        os.write(reinterpret_cast<const char*>(&raw_type), 4);
        os.write(reinterpret_cast<const char*>(&t.offset), 8);
    }
    write_pad32(os);

    for (const auto& t : tensors) {
        os.write(reinterpret_cast<const char*>(t.data.data()),
                 static_cast<std::streamsize>(t.data.size() * sizeof(float)));
        write_pad32(os);
    }
}

int argmax_last(const std::vector<float>& logits, std::size_t vocab_size) {
    const std::size_t base = logits.size() - vocab_size;
    int best_i = 0;
    float best_v = logits[base];
    for (std::size_t i = 1; i < vocab_size; ++i) {
        if (logits[base + i] > best_v) {
            best_v = logits[base + i];
            best_i = static_cast<int>(i);
        }
    }
    return best_i;
}

} // namespace

int main() {
    std::cout << std::unitbuf;
    try {
    constexpr int vocab_size = 64;
    constexpr int embd_dim = 64;
    constexpr int n_layers = 2;
    constexpr int n_heads = 4;
    constexpr int n_kv_heads = 2;
    constexpr int ffn_dim = 128;
    constexpr int ctx_len = 128;

    auto tmp_path = std::filesystem::temp_directory_path() / "battlemage_tiny_test.gguf";
    write_tiny_gguf(tmp_path, vocab_size, embd_dim, n_layers, n_heads, n_kv_heads, ffn_dim, ctx_len);

    Runtime rt;
    BM_CHECK(rt.load_model(tmp_path.string()));

    const std::vector<std::int32_t> prefill_tokens = {1, 5, 12, 7};
    const std::vector<std::int32_t> decode_tokens = {1};

    // CPU reference
    rt.set_use_gpu(false);
    std::vector<float> cpu_prefill, cpu_decode;
    BM_CHECK(rt.forward_tokens(prefill_tokens, cpu_prefill));
    BM_CHECK(cpu_prefill.size() == prefill_tokens.size() * vocab_size);
    for (float v : cpu_prefill) BM_CHECK(std::isfinite(v));

    BM_CHECK(rt.forward_tokens(decode_tokens, cpu_decode));
    BM_CHECK(cpu_decode.size() == vocab_size);
    for (float v : cpu_decode) BM_CHECK(std::isfinite(v));

    std::cout << "CPU prefill argmax=" << argmax_last(cpu_prefill, vocab_size)
              << ", decode argmax=" << argmax_last(cpu_decode, vocab_size) << "\n";

#ifdef BATTLEMAGE_USE_SYCL
    struct ModeCase {
        QuantMode mode;
        float max_tol;
    };
    const ModeCase cases[] = {
        {QuantMode::FP16, 2e-2f},
        {QuantMode::FP8,  1.5e-1f},
        {QuantMode::Q4,   3.5e-1f},
        {QuantMode::Q3,   7.5e-1f},
    };

    std::size_t prev_bytes = static_cast<std::size_t>(-1);
    int cpu_pa = argmax_last(cpu_prefill, vocab_size);
    int cpu_da = argmax_last(cpu_decode, vocab_size);

    for (const auto& mc : cases) {
        rt.set_use_gpu(true);
        rt.set_quant_mode(mc.mode);
        BM_CHECK(rt.using_gpu());

        std::vector<float> gpu_prefill, gpu_decode;
        BM_CHECK(rt.forward_tokens(prefill_tokens, gpu_prefill));
        BM_CHECK(rt.forward_tokens(decode_tokens, gpu_decode));

        float prefill_err = 0.0f;
        for (std::size_t i = 0; i < cpu_prefill.size(); ++i) {
            BM_CHECK(std::isfinite(gpu_prefill[i]));
            prefill_err = std::max(prefill_err, std::fabs(cpu_prefill[i] - gpu_prefill[i]));
        }
        float decode_err = 0.0f;
        for (std::size_t i = 0; i < cpu_decode.size(); ++i) {
            BM_CHECK(std::isfinite(gpu_decode[i]));
            decode_err = std::max(decode_err, std::fabs(cpu_decode[i] - gpu_decode[i]));
        }

        int gpu_pa = argmax_last(gpu_prefill, vocab_size);
        int gpu_da = argmax_last(gpu_decode, vocab_size);
        std::size_t vram_bytes = rt.gpu_weight_bytes();

        std::cout << "GPU [" << quant_mode_name(mc.mode) << "] "
                  << "vram=" << vram_bytes << " B | "
                  << "prefill max_err=" << prefill_err << " (argmax " << gpu_pa << "/" << cpu_pa << ") | "
                  << "decode max_err=" << decode_err << " (argmax " << gpu_da << "/" << cpu_da << ")\n";

        BM_CHECK(prefill_err < mc.max_tol);
        BM_CHECK(decode_err < mc.max_tol);
        BM_CHECK(vram_bytes > 0 && vram_bytes < prev_bytes);
        prev_bytes = vram_bytes;

        if (mc.mode == QuantMode::FP16) {
            BM_CHECK(cpu_pa == gpu_pa);
            BM_CHECK(cpu_da == gpu_da);
        }
    }
#endif

    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
    std::cout << "Inference parity test PASSED!\n";
    return 0;
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        return 1;
    }
}
