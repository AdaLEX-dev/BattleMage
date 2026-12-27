#include "kernels.h"

#include <cstring>
#include <iostream>

namespace battlemage {

void kernel_matmul_f16(const void* a, const void* b, void* c,
                       std::size_t m, std::size_t n, std::size_t k) {
    (void)a; (void)b; (void)c; (void)m; (void)n; (void)k;
    std::cerr << "kernel_matmul_f16: not implemented (no GPU backend yet)\n";
}

void kernel_attention_f16(const void* q, const void* k, const void* v, void* out,
                          std::size_t seq_len, std::size_t head_dim) {
    (void)q; (void)k; (void)v; (void)out; (void)seq_len; (void)head_dim;
    std::cerr << "kernel_attention_f16: not implemented (no GPU backend yet)\n";
}

void kernel_rms_norm_f16(const void* input, void* output, const void* weight,
                         std::size_t n, float eps) {
    (void)input; (void)output; (void)weight; (void)n; (void)eps;
    std::cerr << "kernel_rms_norm_f16: not implemented (no GPU backend yet)\n";
}

} // namespace battlemage
