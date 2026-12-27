#pragma once

#include <battlemage/device.h>
#include <vector>
#include <cstdint>

namespace battlemage {

// Compute kernel declarations (implemented per-backend: SYCL, OpenCL, or CPU reference)

void kernel_matmul_f16(const void* a, const void* b, void* c,
                       std::size_t m, std::size_t n, std::size_t k);

void kernel_attention_f16(const void* q, const void* k, const void* v, void* out,
                          std::size_t seq_len, std::size_t head_dim);

void kernel_rms_norm_f16(const void* input, void* output, const void* weight,
                         std::size_t n, float eps);

} // namespace battlemage
