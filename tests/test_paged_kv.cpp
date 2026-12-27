#include <battlemage/device.h>
#include <battlemage/memory.h>
#include "batch_scheduler.h"
#include "gguf_reader.h"
#include "runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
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

std::uint64_t align32(std::uint64_t v) { return (v + 31u) & ~31u; }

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
    std::mt19937 rng(777);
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
    GGUFHeader hdr{0x46554747, 3, tensors.size(), kvs.size()};
    os.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    for (const auto& kv : kvs) {
        std::uint64_t klen = kv.key.size();
        os.write(reinterpret_cast<const char*>(&klen), sizeof(klen));
        os.write(kv.key.data(), static_cast<std::streamsize>(klen));
        auto rt = static_cast<std::uint32_t>(kv.type);
        os.write(reinterpret_cast<const char*>(&rt), sizeof(rt));
        if (kv.type == GGUFValueType::UINT32) os.write(reinterpret_cast<const char*>(&kv.u32), 4);
        else os.write(reinterpret_cast<const char*>(&kv.f32), 4);
    }
    for (const auto& t : tensors) {
        std::uint64_t nlen = t.name.size();
        os.write(reinterpret_cast<const char*>(&nlen), sizeof(nlen));
        os.write(t.name.data(), static_cast<std::streamsize>(nlen));
        auto ndims = static_cast<std::uint32_t>(t.dims.size());
        os.write(reinterpret_cast<const char*>(&ndims), 4);
        for (auto it = t.dims.rbegin(); it != t.dims.rend(); ++it) {
            std::uint64_t d = static_cast<std::uint64_t>(*it);
            os.write(reinterpret_cast<const char*>(&d), sizeof(d));
        }
        auto rt = static_cast<std::uint32_t>(GGMLType::F32);
        os.write(reinterpret_cast<const char*>(&rt), 4);
        os.write(reinterpret_cast<const char*>(&t.offset), 8);
    }
    write_pad32(os);
    for (const auto& t : tensors) {
        os.write(reinterpret_cast<const char*>(t.data.data()),
                 static_cast<std::streamsize>(t.data.size() * sizeof(float)));
        write_pad32(os);
    }
}

int argmax(const std::vector<float>& v) {
    auto it = std::max_element(v.begin(), v.end());
    return static_cast<int>(std::distance(v.begin(), it));
}

float max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
    BM_CHECK(a.size() == b.size());
    float e = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        BM_CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        e = std::max(e, std::fabs(a[i] - b[i]));
    }
    return e;
}

void test_incremental_paged_exactness(Runtime& rt, int vocab_size) {
    std::cout << "=== Test 1: Incremental Paged KV Decode Exactness (page_tokens=2) ===\n";
    BM_CHECK(rt.init_kv_cache(16, 2));

    const std::vector<std::int32_t> full_tokens = {1, 5, 12, 7, 3, 9};
    std::vector<float> full_logits;
    BM_CHECK(rt.forward_tokens(full_tokens, full_logits));
    std::vector<float> full_last(
        full_logits.end() - vocab_size, full_logits.end());

    int seq = rt.create_sequence();
    BM_CHECK(seq >= 0);
    std::vector<std::vector<float>> out;
    BM_CHECK(rt.forward_batch_paged({{seq}, {{1, 5, 12, 7}}}, out));
    BM_CHECK(rt.sequence_length(seq) == 4);
    BM_CHECK(rt.forward_batch_paged({{seq}, {{3}}}, out));
    BM_CHECK(rt.sequence_length(seq) == 5);
    BM_CHECK(rt.forward_batch_paged({{seq}, {{9}}}, out));
    BM_CHECK(rt.sequence_length(seq) == 6);

    float err = max_abs_err(full_last, out[0]);
    int ref_tok = argmax(full_last);
    int paged_tok = argmax(out[0]);
    std::cout << "Incremental paged vs full-prefix: max_err=" << err
              << " argmax=" << paged_tok << "/" << ref_tok << "\n";
    BM_CHECK(err < 2e-2f);
    BM_CHECK(paged_tok == ref_tok);

    rt.free_sequence(seq);
    BM_CHECK(rt.kv_free_pages() == rt.kv_total_pages());
}

void test_solo_vs_batch_conformance(Runtime& rt) {
    std::cout << "=== Test 2: Basalt-Style Solo vs Batch Conformance ===\n";
    BM_CHECK(rt.init_kv_cache(32, 2));

    const std::vector<std::vector<std::int32_t>> prompts = {
        {1, 5, 12},
        {2, 8},
        {7, 3, 9, 4, 11},
        {6},
    };
    const int decode_steps = 3;
    const std::size_t B = prompts.size();

    // Solo runs
    std::vector<std::vector<std::vector<float>>> solo_logits(B);
    std::vector<std::vector<std::int32_t>> solo_tokens(B);
    for (std::size_t s = 0; s < B; ++s) {
        int id = rt.create_sequence();
        std::vector<std::int32_t> chunk = prompts[s];
        for (int step = 0; step <= decode_steps; ++step) {
            std::vector<std::vector<float>> out;
            BM_CHECK(rt.forward_batch_paged({{id}, {chunk}}, out));
            solo_logits[s].push_back(out[0]);
            std::int32_t tok = argmax(out[0]);
            solo_tokens[s].push_back(tok);
            chunk = {tok};
        }
        rt.free_sequence(id);
    }
    BM_CHECK(rt.kv_free_pages() == rt.kv_total_pages());

    // Simultaneous batched run
    std::vector<int> ids(B);
    std::vector<std::vector<std::int32_t>> chunks = prompts;
    float worst_err = 0.0f;

    for (std::size_t s = 0; s < B; ++s) ids[s] = rt.create_sequence();
    for (int step = 0; step <= decode_steps; ++step) {
        std::vector<std::vector<float>> out;
        BM_CHECK(rt.forward_batch_paged({ids, chunks}, out));
        for (std::size_t s = 0; s < B; ++s) {
            float e = max_abs_err(solo_logits[s][step], out[s]);
            if (e > worst_err) worst_err = e;
            std::int32_t tok = argmax(out[s]);
            BM_CHECK(tok == solo_tokens[s][step]);
            chunks[s] = {tok};
        }
    }
    for (int id : ids) rt.free_sequence(id);
    BM_CHECK(rt.kv_free_pages() == rt.kv_total_pages());

    std::cout << "Solo vs Batch conformance OK: worst_err=" << worst_err
              << " (all 4 sequences x 4 steps identical tokens!)\n";
    BM_CHECK(worst_err < 1e-3f);
}

void test_continuous_batch_scheduler(Runtime& rt) {
    std::cout << "=== Test 3: ContinuousBatchScheduler Admission & Zero-Leak ===\n";
    BM_CHECK(rt.init_kv_cache(16, 2)); // tight pool
    ContinuousBatchScheduler sched(rt, 3, 999);

    struct Spec { std::vector<std::int32_t> prompt; int max_new; };
    const Spec specs[] = {
        {{1, 5, 12}, 2},
        {{2, 8}, 4},
        {{7, 3, 9}, 3},
        {{6, 4}, 5},
        {{10, 11}, 2},
        {{13, 14, 15}, 3},
    };

    std::vector<int> req_ids;
    for (const auto& sp : specs) {
        InferenceRequest r;
        r.input_tokens = sp.prompt;
        r.max_tokens = sp.max_new;
        r.temperature = 0.0f; // deterministic greedy
        req_ids.push_back(sched.submit(r));
    }
    BM_CHECK(sched.pending_requests() == 6);

    int ticks = 0;
    while (sched.completed_requests() < 6 && ticks < 50) {
        sched.tick();
        BM_CHECK(sched.active_requests() <= 3);
        ++ticks;
    }

    BM_CHECK(sched.completed_requests() == 6);
    BM_CHECK(sched.pending_requests() == 0);
    BM_CHECK(sched.active_requests() == 0);
    BM_CHECK(rt.kv_free_pages() == rt.kv_total_pages());

    for (std::size_t i = 0; i < req_ids.size(); ++i) {
        BM_CHECK(sched.is_complete(req_ids[i]));
        auto resp = sched.take_response(req_ids[i]);
        BM_CHECK(static_cast<int>(resp.output_tokens.size()) == specs[i].max_new);
    }

    std::cout << "ContinuousBatchScheduler OK: 6/6 completed in " << ticks
              << " ticks, KV pages reclaimed " << rt.kv_free_pages() << "/" << rt.kv_total_pages() << "\n";
}

#ifdef BATTLEMAGE_USE_SYCL
void bench_batch_decode(Runtime& rt) {
    std::cout << "=== Test 4: Continuous Batching Decode Throughput (Arc B580) ===\n";
    constexpr int STEPS = 32;

    for (QuantMode mode : {QuantMode::FP16, QuantMode::Q4}) {
        rt.set_quant_mode(mode);
        BM_CHECK(rt.init_kv_cache(128, 16));

        auto run_bs = [&](std::size_t bs) {
            std::vector<int> ids(bs);
            std::vector<std::vector<std::int32_t>> chunks(bs, {1, 5, 12, 7});
            std::vector<std::vector<float>> out;
            for (std::size_t s = 0; s < bs; ++s) ids[s] = rt.create_sequence();
            // Prefill + warmup
            BM_CHECK(rt.forward_batch_paged({ids, chunks}, out));
            for (std::size_t s = 0; s < bs; ++s) chunks[s] = {argmax(out[s])};

            auto t0 = std::chrono::high_resolution_clock::now();
            for (int step = 0; step < STEPS; ++step) {
                BM_CHECK(rt.forward_batch_paged({ids, chunks}, out));
                for (std::size_t s = 0; s < bs; ++s) chunks[s] = {3};
            }
            auto t1 = std::chrono::high_resolution_clock::now();
            for (int id : ids) rt.free_sequence(id);
            double sec = std::chrono::duration<double>(t1 - t0).count();
            return static_cast<double>(bs * STEPS) / sec;
        };

        double tps1 = run_bs(1);
        double tps8 = run_bs(8);
        std::cout << std::left << std::setw(24) << quant_mode_name(mode)
                  << "BS=1: " << std::fixed << std::setprecision(1) << tps1 << " tok/s | "
                  << "BS=8: " << tps8 << " tok/s | "
                  << "speedup: " << std::setprecision(2) << (tps8 / tps1) << "x\n";
    }
}
#endif

void test_flash_decode_d64_parity() {
    std::cout << "=== Test 5: D=64 FlashDecoding Split-K + Argmax Graph Parity ===\n";
    // head_dim = 64 (embd=256, n_heads=4, n_kv_heads=2 -> exercises Tier 1 & Tier 2!)
    constexpr int vocab_size = 64;
    constexpr int embd_dim = 256;
    constexpr int n_layers = 2;
    constexpr int n_heads = 4;
    constexpr int n_kv_heads = 2;
    constexpr int ffn_dim = 256;
    constexpr int ctx_len = 256;

    auto tmp_path = std::filesystem::temp_directory_path() / "battlemage_v02_d64_test.gguf";
    write_tiny_gguf(tmp_path, vocab_size, embd_dim, n_layers, n_heads, n_kv_heads, ffn_dim, ctx_len);

    // Build prompt of length 80 (>= 4 pages of 16 tokens -> exercises page-outer Split-K path!)
    std::vector<std::int32_t> prompt(80);
    for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<std::int32_t>(i % vocab_size);

    Runtime cpu_rt;
    BM_CHECK(cpu_rt.load_model(tmp_path.string()));
    cpu_rt.set_use_gpu(false);
    std::vector<float> cpu_all_logits;
    BM_CHECK(cpu_rt.forward_tokens(prompt, cpu_all_logits));
    std::vector<float> cpu_prefill_last(
        cpu_all_logits.end() - vocab_size, cpu_all_logits.end());
    std::vector<int> cpu_toks;
    std::vector<std::int32_t> full_seq = prompt;
    cpu_toks.push_back(argmax(cpu_prefill_last));
    std::vector<float> cpu_last = cpu_prefill_last;
    for (int step = 0; step < 5; ++step) {
        full_seq.push_back(cpu_toks.back());
        BM_CHECK(cpu_rt.forward_tokens(full_seq, cpu_all_logits));
        cpu_last.assign(cpu_all_logits.end() - vocab_size, cpu_all_logits.end());
        cpu_toks.push_back(argmax(cpu_last));
    }

#ifdef BATTLEMAGE_USE_SYCL
    Runtime gpu_rt;
    BM_CHECK(gpu_rt.load_model(tmp_path.string()));
    gpu_rt.set_use_gpu(true);
    gpu_rt.set_quant_mode(QuantMode::FP16);
    BM_CHECK(gpu_rt.init_kv_cache(16, 16));

    // Check logits parity (Tier 1 FlashDecoding + RoPE+KV)
    int gseq = gpu_rt.create_sequence();
    std::vector<std::vector<float>> gpu_out;
    BM_CHECK(gpu_rt.forward_batch_paged({{gseq}, {prompt}}, gpu_out));
    float prefill_err = max_abs_err(cpu_prefill_last, gpu_out[0]);
    std::vector<int> gpu_toks;
    gpu_toks.push_back(argmax(gpu_out[0]));
    for (int step = 0; step < 5; ++step) {
        BM_CHECK(gpu_rt.forward_batch_paged({{gseq}, {{gpu_toks.back()}}}, gpu_out));
        gpu_toks.push_back(argmax(gpu_out[0]));
    }
    float decode_err = max_abs_err(cpu_last, gpu_out[0]);
    gpu_rt.free_sequence(gseq);

    // Check argmax + SYCL command_graph replay matches exact same tokens
    int gseq2 = gpu_rt.create_sequence();
    std::vector<std::int32_t> am_tok;
    BM_CHECK(gpu_rt.forward_batch_paged_argmax({{gseq2}, {prompt}}, am_tok));
    std::vector<int> graph_toks;
    graph_toks.push_back(am_tok[0]);
    for (int step = 0; step < 5; ++step) {
        BM_CHECK(gpu_rt.forward_batch_paged_argmax({{gseq2}, {{graph_toks.back()}}}, am_tok));
        graph_toks.push_back(am_tok[0]);
    }
    gpu_rt.free_sequence(gseq2);

    std::cout << "D=64 FlashDecode+Graph parity: prefill_err=" << prefill_err
              << " decode_err=" << decode_err
              << " graph_match=" << (graph_toks == gpu_toks ? "yes" : "NO")
              << " cpu_match=" << (gpu_toks == cpu_toks ? "yes" : "NO") << "\n";
    BM_CHECK(prefill_err < 2e-2f);
    BM_CHECK(decode_err < 2e-2f);
    BM_CHECK(graph_toks == gpu_toks);
    BM_CHECK(gpu_toks == cpu_toks);
#endif

    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
}

void test_flash_decode_d128_parity() {
    std::cout << "=== Test 6: D=128 FlashAttn-2 XMX + FlashDecode + Graph Parity (3B/8B Head Size) ===\n";
    constexpr int vocab_size = 64;
    constexpr int embd_dim = 512;
    constexpr int n_layers = 2;
    constexpr int n_heads = 4;
    constexpr int n_kv_heads = 2;
    constexpr int ffn_dim = 512;
    constexpr int ctx_len = 256;

    auto tmp_path = std::filesystem::temp_directory_path() / "battlemage_v04_d128_test.gguf";
    write_tiny_gguf(tmp_path, vocab_size, embd_dim, n_layers, n_heads, n_kv_heads, ffn_dim, ctx_len);

    std::vector<std::int32_t> prompt(80);
    for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<std::int32_t>(i % vocab_size);

    Runtime cpu_rt;
    BM_CHECK(cpu_rt.load_model(tmp_path.string()));
    cpu_rt.set_use_gpu(false);
    std::vector<float> cpu_all_logits;
    BM_CHECK(cpu_rt.forward_tokens(prompt, cpu_all_logits));
    std::vector<float> cpu_prefill_last(
        cpu_all_logits.end() - vocab_size, cpu_all_logits.end());
    std::vector<int> cpu_toks;
    std::vector<std::int32_t> full_seq = prompt;
    cpu_toks.push_back(argmax(cpu_prefill_last));
    std::vector<float> cpu_last = cpu_prefill_last;
    for (int step = 0; step < 5; ++step) {
        full_seq.push_back(cpu_toks.back());
        BM_CHECK(cpu_rt.forward_tokens(full_seq, cpu_all_logits));
        cpu_last.assign(cpu_all_logits.end() - vocab_size, cpu_all_logits.end());
        cpu_toks.push_back(argmax(cpu_last));
    }

#ifdef BATTLEMAGE_USE_SYCL
    Runtime gpu_rt;
    BM_CHECK(gpu_rt.load_model(tmp_path.string()));
    gpu_rt.set_use_gpu(true);
    gpu_rt.set_quant_mode(QuantMode::FP16);
    BM_CHECK(gpu_rt.init_kv_cache(16, 16));

    int gseq = gpu_rt.create_sequence();
    std::vector<std::vector<float>> gpu_out;
    BM_CHECK(gpu_rt.forward_batch_paged({{gseq}, {prompt}}, gpu_out));
    float prefill_err = max_abs_err(cpu_prefill_last, gpu_out[0]);
    std::vector<int> gpu_toks;
    gpu_toks.push_back(argmax(gpu_out[0]));
    for (int step = 0; step < 5; ++step) {
        BM_CHECK(gpu_rt.forward_batch_paged({{gseq}, {{gpu_toks.back()}}}, gpu_out));
        gpu_toks.push_back(argmax(gpu_out[0]));
    }
    float decode_err = max_abs_err(cpu_last, gpu_out[0]);
    gpu_rt.free_sequence(gseq);

    int gseq2 = gpu_rt.create_sequence();
    std::vector<std::int32_t> am_tok;
    BM_CHECK(gpu_rt.forward_batch_paged_argmax({{gseq2}, {prompt}}, am_tok));
    std::vector<int> graph_toks;
    graph_toks.push_back(am_tok[0]);
    for (int step = 0; step < 5; ++step) {
        BM_CHECK(gpu_rt.forward_batch_paged_argmax({{gseq2}, {{graph_toks.back()}}}, am_tok));
        graph_toks.push_back(am_tok[0]);
    }
    gpu_rt.free_sequence(gseq2);

    std::cout << "D=128 FlashAttn2+FlashDecode+Graph parity: prefill_err=" << prefill_err
              << " decode_err=" << decode_err
              << " graph_match=" << (graph_toks == gpu_toks ? "yes" : "NO")
              << " cpu_match=" << (gpu_toks == cpu_toks ? "yes" : "NO") << "\n";
    BM_CHECK(prefill_err < 2e-2f);
    BM_CHECK(decode_err < 2e-2f);
    BM_CHECK(graph_toks == gpu_toks);
    BM_CHECK(gpu_toks == cpu_toks);
#endif

    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
}

void test_prefix_cache_reuse(Runtime& rt) {
    std::cout << "=== Test 7: Prefix KV Cache Reuse & Copy-on-Write Safety ===\n";
    BM_CHECK(rt.init_kv_cache(64, 2));
    const std::vector<std::int32_t> prompt_a = {1, 5, 12, 7};
    const std::vector<std::int32_t> prompt_b = {1, 5, 12, 7, 3, 9, 4, 11};

    // Reference sequence C runs full prompt_b without prefix cache
    int seq_c = rt.create_sequence();
    BM_CHECK(seq_c >= 0);
    std::vector<std::vector<float>> out_c;
    BM_CHECK(rt.forward_batch_paged({{seq_c}, {prompt_b}}, out_c));
    BM_CHECK(out_c.size() == 1);
    std::vector<float> ref_logits = out_c[0];

    // Sequence A prefills prompt_a and commits its full pages into prefix cache
    int seq_a = rt.create_sequence();
    BM_CHECK(seq_a >= 0);
    std::vector<std::vector<float>> out_a;
    BM_CHECK(rt.forward_batch_paged({{seq_a}, {prompt_a}}, out_a));
    BM_CHECK(rt.sequence_length(seq_a) == prompt_a.size());
    rt.commit_prefix_cache(seq_a, prompt_a);
    // Free sequence A: shared pages must remain alive via prefix cache refcounts
    rt.free_sequence(seq_a);
    BM_CHECK(rt.kv_free_pages() < rt.kv_total_pages());

    // Sequence B must reuse the 4 cached prefix tokens from prompt_a
    int seq_b = rt.create_sequence();
    BM_CHECK(seq_b >= 0);
    const std::size_t shared = rt.reuse_prefix_cache(seq_b, prompt_b);
    std::cout << "Prefix cache shared tokens=" << shared << "\n";
    BM_CHECK(shared == prompt_a.size());
    BM_CHECK(rt.sequence_length(seq_b) == shared);

    // Append the suffix of prompt_b on sequence B
    std::vector<std::int32_t> suffix(prompt_b.begin() + static_cast<std::ptrdiff_t>(shared),
                                     prompt_b.end());
    std::vector<std::vector<float>> out_b;
    BM_CHECK(rt.forward_batch_paged({{seq_b}, {suffix}}, out_b));
    BM_CHECK(out_b.size() == 1);
    BM_CHECK(out_b[0].size() == ref_logits.size());

    float max_err = 0.0f;
    for (std::size_t i = 0; i < ref_logits.size(); ++i) {
        BM_CHECK(std::isfinite(out_b[0][i]));
        max_err = std::max(max_err, std::fabs(ref_logits[i] - out_b[0][i]));
    }
    BM_CHECK(argmax(out_b[0]) == argmax(ref_logits));
    std::cout << "Prefix cache reuse exactness: max_err=" << max_err
              << " argmax=" << argmax(out_b[0]) << "/" << argmax(ref_logits) << "\n";
    BM_CHECK(max_err < 2e-2f);

    rt.free_sequence(seq_b);
    rt.free_sequence(seq_c);
    rt.clear_prefix_cache();
    BM_CHECK(rt.kv_free_pages() == rt.kv_total_pages());
}

void test_kv_q8_exactness(Runtime& rt) {
    std::cout << "=== Test 8: KV-Q8 Quantized Paged KV Cache Exactness ===\n";
    rt.set_kv_quant(KVQuantMode::FP16);
    BM_CHECK(rt.init_kv_cache(16, 4));
    int seq_fp16 = rt.create_sequence();
    BM_CHECK(seq_fp16 >= 0);
    std::vector<std::vector<float>> out_fp16;
    const std::vector<std::int32_t> prompt = {1, 5, 12, 7, 3, 9, 4, 11, 2, 6, 10, 13, 8, 14, 15, 5};
    BM_CHECK(rt.forward_batch_paged({{seq_fp16}, {prompt}}, out_fp16));
    std::vector<float> fp16_logits = out_fp16[0];
    rt.free_sequence(seq_fp16);

    rt.set_kv_quant(KVQuantMode::Q8);
    BM_CHECK(rt.init_kv_cache(16, 4));
    int seq_q8 = rt.create_sequence();
    BM_CHECK(seq_q8 >= 0);
    std::vector<std::vector<float>> out_q8;
    BM_CHECK(rt.forward_batch_paged({{seq_q8}, {prompt}}, out_q8));
    std::vector<float> q8_logits = out_q8[0];
    rt.free_sequence(seq_q8);

    float err = 0.0f, max_ref = 0.0f;
    for (std::size_t i = 0; i < fp16_logits.size(); ++i) {
        err = std::max(err, std::fabs(fp16_logits[i] - q8_logits[i]));
        max_ref = std::max(max_ref, std::fabs(fp16_logits[i]));
    }
    int top1 = argmax(fp16_logits);
    int top2 = -1;
    for (int i = 0; i < static_cast<int>(fp16_logits.size()); ++i) {
        if (i == top1) continue;
        if (top2 < 0 || fp16_logits[i] > fp16_logits[top2]) top2 = i;
    }
    float margin = top2 >= 0 ? (fp16_logits[top1] - fp16_logits[top2]) : 1e9f;
    std::cout << "KV-Q8 vs KV-FP16 paged parity: prefill max_err=" << err
              << " (max_ref=" << max_ref << ", argmax=" << argmax(q8_logits) << "/" << top1
              << ", margin=" << margin << ")\n";
    BM_CHECK(err < 0.5f + 0.15f * max_ref);
    if (margin > 2.0f * err + 0.05f) BM_CHECK(argmax(q8_logits) == top1);
}

#ifdef BATTLEMAGE_USE_SYCL
void test_kv_q8_model_parity(const std::filesystem::path& path, const char* label) {
    Runtime rt;
    BM_CHECK(rt.load_model(path.string()));
    rt.set_use_gpu(true);
    BM_CHECK(rt.using_gpu());

    // Exercises: short prompt (<=8 rows -> split-K decode kernel), decode steps (1 row),
    // long appended chunk (>8 rows -> prefill kernel), and batched decode (2 rows).
    const std::vector<std::vector<std::int32_t>> segments = {
        {1, 5, 12, 7, 3, 9},
        {4},
        {11},
        {2, 8, 13, 6, 10, 14, 15, 5, 9, 3, 12, 1},
        {7},
    };
    auto run_plan = [&](KVQuantMode mode) {
        rt.set_kv_quant(mode);
        BM_CHECK(rt.init_kv_cache(64, 16));
        int seq = rt.create_sequence();
        BM_CHECK(seq >= 0);
        std::vector<std::vector<float>> logits;
        for (const auto& seg : segments) {
            std::vector<std::vector<float>> out;
            BM_CHECK(rt.forward_batch_paged({{seq}, {seg}}, out));
            logits.push_back(out[0]);
        }
        rt.free_sequence(seq);

        int s1 = rt.create_sequence();
        int s2 = rt.create_sequence();
        std::vector<std::vector<float>> out_b;
        BM_CHECK(rt.forward_batch_paged({{s1, s2}, {{1, 5, 12}, {7, 3, 9, 4}}}, out_b));
        logits.push_back(out_b[0]);
        logits.push_back(out_b[1]);
        for (int st = 0; st < 2; ++st) {
            BM_CHECK(rt.forward_batch_paged({{s1, s2}, {{6}, {10}}}, out_b));
            logits.push_back(out_b[0]);
            logits.push_back(out_b[1]);
        }
        rt.free_sequence(s1);
        rt.free_sequence(s2);
        BM_CHECK(rt.kv_free_pages() == rt.kv_total_pages());
        return logits;
    };

    auto fp16 = run_plan(KVQuantMode::FP16);
    auto q8 = run_plan(KVQuantMode::Q8);
    BM_CHECK(fp16.size() == q8.size());

    float worst_err = 0.0f;
    for (std::size_t i = 0; i < fp16.size(); ++i) {
        float max_ref = 0.0f, err = 0.0f;
        int t1 = argmax(fp16[i]);
        int t2 = -1;
        for (std::size_t j = 0; j < fp16[i].size(); ++j) {
            BM_CHECK(std::isfinite(q8[i][j]));
            err = std::max(err, std::fabs(fp16[i][j] - q8[i][j]));
            max_ref = std::max(max_ref, std::fabs(fp16[i][j]));
            if (static_cast<int>(j) != t1 && (t2 < 0 || fp16[i][j] > fp16[i][t2])) t2 = static_cast<int>(j);
        }
        float margin = t2 >= 0 ? (fp16[i][t1] - fp16[i][t2]) : 1e9f;
        worst_err = std::max(worst_err, err);
        const bool am_ok = (argmax(q8[i]) == t1) || (margin <= 2.0f * err + 0.05f);
        std::cout << "  " << label << " step " << i << ": max_err=" << err
                  << " max_ref=" << max_ref << " argmax=" << argmax(q8[i]) << "/" << t1
                  << (am_ok ? " OK" : " MISMATCH") << "\n";
        BM_CHECK(err < 0.5f + 0.15f * max_ref);
        BM_CHECK(am_ok);
    }
    std::cout << label << " KV-Q8 parity OK (prefill + decode + batch), worst_err=" << worst_err << "\n";
}

void test_kv_q8_prefix_cache() {
    auto path = std::filesystem::temp_directory_path() / "battlemage_v07_kvq8_pfx.gguf";
    write_tiny_gguf(path, 64, 256, 2, 4, 2, 256, 256);
    Runtime rt;
    BM_CHECK(rt.load_model(path.string()));
    rt.set_use_gpu(true);
    rt.set_kv_quant(KVQuantMode::Q8);
    BM_CHECK(rt.init_kv_cache(32, 4));

    const std::vector<std::int32_t> pa = {1, 5, 12, 7};
    const std::vector<std::int32_t> pb = {1, 5, 12, 7, 3, 9, 4, 11};
    int seq_c = rt.create_sequence();
    std::vector<std::vector<float>> out_c;
    BM_CHECK(rt.forward_batch_paged({{seq_c}, {pb}}, out_c));
    int seq_a = rt.create_sequence();
    std::vector<std::vector<float>> out_a;
    BM_CHECK(rt.forward_batch_paged({{seq_a}, {pa}}, out_a));
    rt.commit_prefix_cache(seq_a, pa);
    rt.free_sequence(seq_a);

    int seq_b = rt.create_sequence();
    const std::size_t shared = rt.reuse_prefix_cache(seq_b, pb);
    BM_CHECK(shared == pa.size());
    std::vector<std::int32_t> suffix(pb.begin() + static_cast<std::ptrdiff_t>(shared), pb.end());
    std::vector<std::vector<float>> out_b;
    BM_CHECK(rt.forward_batch_paged({{seq_b}, {suffix}}, out_b));
    float err = max_abs_err(out_c[0], out_b[0]);
    std::cout << "KV-Q8 prefix cache reuse: shared=" << shared << " max_err=" << err
              << " argmax=" << argmax(out_b[0]) << "/" << argmax(out_c[0]) << "\n";
    BM_CHECK(err < 2e-2f);
    BM_CHECK(argmax(out_b[0]) == argmax(out_c[0]));
    rt.free_sequence(seq_b);
    rt.free_sequence(seq_c);
    rt.clear_prefix_cache();
    BM_CHECK(rt.kv_free_pages() == rt.kv_total_pages());
    std::error_code ec;
    std::filesystem::remove(path, ec);
}
#endif

} // namespace

int main() {
    std::cout << std::unitbuf;
    try {
        constexpr int vocab_size = 64;
        auto tmp_path = std::filesystem::temp_directory_path() / "battlemage_m5_paged_test.gguf";
        write_tiny_gguf(tmp_path, vocab_size, 64, 2, 4, 2, 128, 128);

        Runtime rt;
        BM_CHECK(rt.load_model(tmp_path.string()));
#ifdef BATTLEMAGE_USE_SYCL
        rt.set_use_gpu(true);
        BM_CHECK(rt.using_gpu());
#else
        rt.set_use_gpu(false);
#endif
        test_incremental_paged_exactness(rt, vocab_size);
        test_solo_vs_batch_conformance(rt);
        test_continuous_batch_scheduler(rt);
#ifdef BATTLEMAGE_USE_SYCL
        bench_batch_decode(rt);
#endif
        test_flash_decode_d64_parity();
        test_flash_decode_d128_parity();
        test_kv_q8_exactness(rt);
        test_prefix_cache_reuse(rt);
#ifdef BATTLEMAGE_USE_SYCL
        {
            auto p64 = std::filesystem::temp_directory_path() / "battlemage_v07_kvq8_d64.gguf";
            write_tiny_gguf(p64, 64, 256, 2, 4, 2, 256, 256);
            test_kv_q8_model_parity(p64, "D=64");
            std::error_code ec;
            std::filesystem::remove(p64, ec);
        }
        {
            auto p128 = std::filesystem::temp_directory_path() / "battlemage_v07_kvq8_d128.gguf";
            write_tiny_gguf(p128, 64, 512, 2, 4, 2, 512, 256);
            test_kv_q8_model_parity(p128, "D=128");
            std::error_code ec;
            std::filesystem::remove(p128, ec);
        }
        test_kv_q8_prefix_cache();
#endif

        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        std::cout << "\nAll M5 paged KV & continuous batching tests passed!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        return 1;
    }
}
