#pragma once

#include "qwen4_cpu.h"

#include <cstddef>
#include <memory>
#include <string>

namespace battlemage {

class Model;

// GPU (Intel Arc Battlemage SYCL) acceleration backend for Qwen4 linear projections.
// Non-expert weight matrices stay resident in VRAM (BMG-Q4 group-32); routed MoE expert
// slices are cached in an LRU VRAM pool and converted on demand.
class Qwen4GpuBackend final : public Qwen4LinearBackend {
public:
    Qwen4GpuBackend();
    ~Qwen4GpuBackend() override;

    // Build resident weights from `model` and reserve `expert_cache_mb` of VRAM for experts.
    bool init(const Model* model, std::size_t expert_cache_mb = 4096, bool verbose = true);

    bool has_weight(const std::string& name) const override;
    bool has_experts() const override { return true; }
    void prefetch_experts(const std::vector<std::tuple<int,int,int>>& items) override;
    bool run_batch(const std::vector<Qwen4LinearJob>& jobs) override;
    bool expert_ffn_layer(int il, const std::vector<int>& experts,
                          const std::vector<float>& weights, const float* x,
                          float* acc_out, int embd, int n_ff) override;

    std::size_t resident_bytes() const;
    std::size_t expert_cache_bytes() const;
    std::size_t expert_misses() const;
    std::size_t expert_hits() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace battlemage
