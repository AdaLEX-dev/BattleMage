# Battlemage — Intel Battlemage GPU-Only LLM Inference Engine

## Mission
A dedicated, hyperfast, hyperefficient, bleeding-edge LLM inference engine built **exclusively for Intel Battlemage (Arc) discrete GPUs**. C++ main. No NVIDIA CUDA, no Apple MLX, no generic CPU fallback as the primary path — Battlemage/Xe HPG XMX is the target.

## Strategy
1. **Study first**: clone the 10 most popular open inference engines under `references/` and read them for ideas and structure. Do not fork; do not copy verbatim. Extract architecture, quantization, kernel layout, memory/KV-cache handling, and build patterns.
2. **Build our own**: a clean C++ engine targeting Intel Battlemage via oneAPI Level Zero / SYCL (primary) with OpenCL fallback.
3. **Bleeding edge**: INT4/INT3/INT2 + FP8/BF16 on XMX matrix engines, continuous batching, paged KV cache, custom model format alongside GGUF read support.

## Reference engines (under /references — read-only study)
| # | Engine | Language | What to study |
|---|--------|----------|---------------|
| 1 | llama.cpp | C/C++ | GGUF format, CPU+GPU mixed inference, overall structure |
| 2 | ggml | C | Tensor backend, primitive ops, memory layout |
| 3 | Strata | C++ | Single-user MoE on consumer hardware, expert offload |
| 4 | Basalt | C++ | (researching) |
| 5 | ExLlamaV2 | Python/CUDA | CUDA kernels, quantization formats |
| 6 | ExLlamaV3 | Python/CUDA | EXL3 format, expert offload, kernels |
| 7 | KTransformers | C++/CUDA | MoE offloading, mixing CPU/GPU |
| 8 | MLC LLM | C++/Python | Cross-platform, runtime kernel compilation |
| 9 | TensorRT-LLM | C++/CUDA | Production serving patterns (NVIDIA reference) |
| 10 | ik_llama.cpp | C++ | Additional kernels, quantization choices |

## Tech stack
- **Language**: C++17/20
- **Build**: CMake
- **GPU backend**: Intel oneAPI Level Zero / SYCL (primary); OpenCL fallback
- **Model format**: GGUF (read) + custom Battlemage-optimized format (write)
- **Quantization**: INT4/INT3/INT2 + FP8/BF16 on Xe HPG XMX

## Directory layout
```
/battlemage-core        # engine core: scheduler, memory manager, device abstraction
/battlemage-kernels     # Xe HPG XMX compute kernels (SYCL/Level Zero)
/battlemage-quant       # quantization / dequantization kernels
/battlemage-gguf        # GGUF reader / loader
/battlemage-runtime     # inference loop, paged KV cache, sampling
/tools                  # benchmarks, model converters, validators
/references             # cloned third-party engines (read-only study)
/tests                  # unit + perf tests
/build                  # CMake output (gitignored)
```

## Milestones
- **M1**: Repo scaffolding, CMake, clean build, `.gitignore`
- **M2**: GGUF loader + CPU reference inference (baseline correctness)
- **M3**: Battlemage kernel port (XMX) + GPU inference
- **M4**: Quantization (INT4/INT3/FP8) on Battlemage
- **M5**: Paged KV cache + continuous batching
- **M6**: Benchmark vs llama.cpp on same Battlemage hardware
