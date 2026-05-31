# Benchmark Results — AMD Ryzen AI MAX+ 395 (Strix Halo)

**System:** 96GB DDR5 unified memory, AMD Radeon 8060S iGPU (gfx1151, RDNA 3.5)
**ROCm:** 7.2.3 with VMM pool
**Branch:** feature/ggml-aie-npu-backend
**Date:** 2026-05-31

## Best Results (no-mmap, MTP where available)

| Model | Size | Active | Config | Load | pp tok/s | tg tok/s | MTP |
|-------|------|--------|--------|------|----------|----------|-----|
| **Qwen3.6-35B-A3B** | 26GB Q5_K | 3B MoE | MTP=2, t=8 | 3.2s | 98.6 | **65.6** | 84% |
| Qwen3-Coder-Next | 46GB Q4_K | MoE SSM | t=8, no-mmap | 46s | 106.4 | 49.7 | — |
| Qwen3.5-9B | 5.5GB Q4_K | 9B | MTP=2, t=16 | 1.1s | 116.4 | 48.4 | 72% |
| Qwen3.6-27B | 16GB Q4_K | 27B dense | MTP=2, t=8 | 5s | 46.2 | **20.1** | 84% |

## Key Findings

1. **MTP (Multi-Token Prediction) is the best optimization**: +19-67% speedup
2. **MoE models punch above their weight**: 3B active params → 66 tok/s
3. **Thread count 8 is optimal** for most models (32-core Zen 5 CPU)
4. **Quantized KV cache is slower** on iGPU: f16 > q8/q4 for generation
5. **Ngram speculative decoding is net-negative** at 33% acceptance
6. **mmap zero-copy implemented but slower on this APU** — cudaHostRegister works but GPU access to registered memory is slower than native VRAM
7. **`--no-mmap` is the optimal flag** for this hardware
8. **27B dense is memory-bandwidth limited** at ~12 tok/s base, MTP=2 boosts to 20 tok/s (+67%)

## Optimal Server Configs

### Qwen3.6-35B-A3B (best quality/speed ratio)
```bash
./build/bin/llama-server \
  -m Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf \
  -ngl 99 -t 8 -tb 8 -c 4096 \
  --flash-attn on --no-mmap -fit off \
  --cache-type-k f16 --cache-type-v f16 \
  --spec-type draft-mtp --spec-draft-n-max 2
```

### Qwen3.5-9B (fast, good quality)
```bash
./build/bin/llama-server \
  -m Qwen3.5-9B-Q4_K_M.gguf \
  -ngl 99 -t 16 -tb 16 -c 4096 \
  --flash-attn on --no-mmap -fit off \
  --cache-type-k f16 --cache-type-v f16 \
  --spec-type draft-mtp --spec-draft-n-max 2
```

### Qwen3-Coder-Next (best code quality)
```bash
./build/bin/llama-server \
  -m Qwen3-Coder-Next-UD-Q4_K_XL.gguf \
  -ngl 99 -t 8 -tb 8 -c 2048 \
  --flash-attn on --no-mmap -fit off \
  --cache-type-k f16 --cache-type-v f16
```

### Qwen3.6-27B (good quality, dense model)
```bash
./build/bin/llama-server \
  -m Qwen3.6-27B-Q4_K_M.gguf \
  -ngl 99 -t 8 -tb 8 -c 4096 \
  --flash-attn on --no-mmap -fit off \
  --cache-type-k f16 --cache-type-v f16 \
  --spec-type draft-mtp --spec-draft-n-max 2
```
