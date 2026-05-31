# Benchmark Results — AMD Ryzen AI MAX+ 395 (Strix Halo)

**System:** 96GB DDR5 unified memory, AMD Radeon 8060S iGPU (gfx1151, RDNA 3.5)
**ROCm:** 7.2.3 with VMM pool
**Branch:** feature/ggml-aie-npu-backend
**Date:** 2026-05-31

## Model Benchmarks (128-token generation, temperature=0.7)

| Model | Size | Active | Config | Load | pp tok/s | tg tok/s | MTP Accept |
|-------|------|--------|--------|------|----------|----------|------------|
| **Qwen3.6-35B-A3B** | 26GB Q5_K | 3B | MTP=2, t=8 | 12s | 101 | **59.0** | 71% |
| Qwen3.6-35B-A3B | 26GB Q5_K | 3B | base, t=8 | 12s | 147 | 49.4 | — |
| **Qwen3.5-9B** | 5.5GB Q4_K | 9B | MTP=2, t=16 | 4s | 123 | **51.0** | 76% |
| Qwen3.5-9B | 5.5GB Q4_K | 9B | base, t=16 | 2s | 167 | 36.2 | — |
| Qwen3-Coder-Next | 46GB Q4_K | MoE SSM | t=8 | 34s | 112 | 50.0 | — |
| Qwen3.6-27B | 16GB Q4_K | 27B dense | t=8 | 6s | 61 | 11.7 | — |

## Key Findings

1. **MTP (Multi-Token Prediction) is the best optimization**: +19-41% speedup
2. **MoE models punch above their weight**: 3B active params → 59 tok/s
3. **Thread count 8 is optimal** for all models (32-core Zen 5 CPU)
4. **GGML_CUDA_REGISTER_HOST=1** reduces load time by 21% (24s→19s)
5. **Quantized KV cache is slower** on iGPU: f16 > q8/q4 for generation
6. **Ngram speculative decoding is net-negative** at 33% acceptance
7. **mmap hangs** with qwen3next architecture — needs buffer_from_host_ptr

## Optimal Server Configs

### Qwen3.6-35B-A3B (best quality/speed ratio)
```bash
GGML_CUDA_REGISTER_HOST=1 ./build/bin/llama-server \
  -m Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf \
  -ngl 99 -t 8 -tb 8 -c 4096 \
  --flash-attn on --no-mmap -fit off \
  --cache-type-k f16 --cache-type-v f16 \
  --spec-type draft-mtp --spec-draft-n-max 2
```

### Qwen3.5-9B (fast, good quality)
```bash
GGML_CUDA_REGISTER_HOST=1 ./build/bin/llama-server \
  -m Qwen3.5-9B-Q4_K_M.gguf \
  -ngl 99 -t 16 -tb 16 -c 4096 \
  --flash-attn on --no-mmap -fit off \
  --cache-type-k f16 --cache-type-v f16 \
  --spec-type draft-mtp --spec-draft-n-max 2
```

### Qwen3-Coder-Next (best code quality)
```bash
GGML_CUDA_REGISTER_HOST=1 ./build/bin/llama-server \
  -m Qwen3-Coder-Next-UD-Q4_K_XL.gguf \
  -ngl 99 -t 8 -tb 8 -c 2048 \
  --flash-attn on --no-mmap -fit off \
  --cache-type-k f16 --cache-type-v f16
```
