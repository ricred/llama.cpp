# NPU Expert Routing Implementation Plan

> **Goal**: Offload MoE expert gate routing to the AMD XDNA 2 NPU
> to free GPU cycles and increase Qwen3-Coder-Next generation speed
> from ~47 tok/s → 60+ tok/s (target: 100 tok/s)
> **Date**: 2025-05-29

---

## 1. Current MoE Routing Pipeline

Each of the 48 layers in Qwen3-Coder-Next performs:

```
Input [n_tokens, 2048]
   │
   ├── gate_inp matmul: [2048, 512] × [2048, n_tokens] → logits [512, n_tokens]
   ├── softmax over 512 experts → probs [512, n_tokens]
   ├── argsort_top_k(10) → selected_experts [10, n_tokens]
   ├── get_rows → weights [1, 10, n_tokens]
   ├── normalize weights
   │
   ├── FOR each of 10 selected experts:
   │   ├── MUL_MAT_ID: expert_up [n_ff, 2048] × input
   │   ├── MUL_MAT_ID: expert_gate [n_ff, 2048] × input
   │   ├── SiLU(gate) * up = activated
   │   └── MUL_MAT_ID: expert_down [2048, n_ff] × activated → output
   │
   └── weighted sum of 10 expert outputs + shared expert
```

### Time Budget Analysis (at 47 tok/s, ~21ms per token)
- **48 layers × 21ms = 1008ms total per token**
- Per layer: ~21ms
- Gate routing (matmul + softmax + topk): **~0.5-1ms per layer** = ~24-48ms total
- Expert FFN (MUL_MAT_ID × 10): **~15-18ms per layer** = ~720-864ms total
- Attention: **~2-3ms per layer** = ~96-144ms total

### What the NPU Can Offload

| Operation | GPU Time | NPU Feasible | Expected NPU Time | Savings |
|-----------|----------|--------------|-------------------|---------|
| Gate matmul [2048×512] | ~0.3ms | ✅ BF16 MACs | ~0.1ms | 0.2ms/layer |
| Softmax [512] | ~0.05ms | ✅ AIE kernel | ~0.05ms | 0ms (parallel) |
| Top-10 selection | ~0.1ms | ✅ AIE sort | ~0.1ms | 0ms (parallel) |
| RMSNorm (pre-attention) | ~0.05ms | ✅ AVX-512 | ~0.03ms | 0.02ms/layer |
| SiLU activation | ~0.02ms | ✅ AVX-512 | ~0.01ms | 0.01ms/layer |
| **Total per layer** | **~0.52ms** | | **~0.29ms** | **~0.23ms** |
| **Total 48 layers** | **~25ms** | | **~14ms** | **~11ms** |

**Realistic speedup from NPU offload alone: ~11ms saved = +5 tok/s**

This is modest. The real win comes from **parallelizing NPU routing WHILE GPU computes the previous layer's expert FFN**.

---

## 2. The Real Prize: Pipelined GPU+NPU

```
Timeline without pipelining (current):
GPU: [Layer N FFN] → [Layer N+1 gate+FFN] → [Layer N+2 gate+FFN]
NPU: idle

Timeline WITH pipelining (target):
GPU: [Layer N FFN] ────→ [Layer N+1 FFN] ──→ [Layer N+2 FFN]
NPU:            [Layer N+1 routing] ──→ [Layer N+2 routing] ──→
     ↑ Gate routing for layer N+1 happens WHILE GPU computes layer N's FFN
```

With perfect pipelining:
- Gate routing (~0.5ms) overlaps with FFN (~15ms)
- **No additional latency from routing**
- GPU can start FFN immediately with pre-computed expert indices

---

## 3. Implementation Steps

### Step 1: Make ggml-aie support GGML_OP_SOFT_MAX for MoE sizes
**File**: `ggml/src/ggml-aie/ggml-aie.cpp`
- Current softmax supports any size but runs on CPU (AVX-512)
- Need to ensure it handles [512, n_tokens] efficiently
- **Already implemented** in `aie_kernels.h` — just needs to be wired up

### Step 2: Make ggml-aie support GGML_OP_ARGSORT_TOP_K
**File**: `ggml/src/ggml-aie/aie_kernels.h` (new kernel)
- Need to implement `ggml_argsort_top_k` equivalent on NPU
- Input: probs [512, n_tokens], K=10
- Output: indices [10, n_tokens]
- **Implementation**: Partial sort using AVX-512 for now, AIE tile kernel later

### Step 3: Make ggml-aie support GGML_OP_GET_ROWS
**File**: `ggml/src/ggml-aie/ggml-aie.cpp`
- Used to gather expert weights from selected indices
- Simple gather operation — fast on any hardware

### Step 4: Make ggml-aie support GGML_OP_MUL_MAT (gate routing matmul)
**File**: `ggml/src/ggml-aie/ggml-aie.cpp`
- The gate_inp matmul [2048, 512] × [2048, n_tokens]
- For single token generation: [2048, 512] × [2048, 1] = very small
- **Implementation**: AVX-512 BF16 matmul (already in `aie_kernels.h`)

### Step 5: Wire into the scheduler via offload_op
**File**: `ggml/src/ggml-aie/ggml-aie.cpp`
- Update `supports_op` to handle `GGML_OP_ARGSORT_TOP_K`, `GGML_OP_GET_ROWS`
- Update `offload_op` to claim these ops for the AIE backend
- The scheduler will then route these ops to the NPU

### Step 6: Fix GPU utilization gap (85% → 99%)
**Files**: `ggml/src/ggml-backend-reg.cpp`, CMakeLists
- Our build hits 85% GPU vs lemonade's 99%
- Likely cause: AIE backend registration adds scheduling overhead
- Fix: profile with `GGML_PROF=1` to find the bottleneck
- May need to adjust `GGML_SCHED_MAX_COPIES` or disable AIE for GPU-bound ops

### Step 7: Pipeline NPU and GPU via async execution
**File**: `ggml/src/ggml-aie/ggml-aie.cpp`
- Implement `set_tensor_async` and `get_tensor_async`
- Implement `synchronize` to wait for NPU completion
- The ggml scheduler already supports async backend operations
- Key: ensure NPU ops for layer N+1 are queued before GPU ops for layer N finish

---

## 4. Estimated Performance Impact

| Optimization | Gen tok/s | Cumulative |
|-------------|-----------|------------|
| Current (ROCm 7.2.3, GPU only) | 42 tok/s | 42 |
| Fix GPU utilization (85% → 99%) | +5 tok/s | **47** |
| NPU gate routing (serial) | +2 tok/s | **49** |
| NPU gate routing (pipelined) | +5 tok/s | **54** |
| Smaller quant (Q2_K vs Q4_K_XL) | -8 tok/s | N/A (worse) |
| Speculative decoding (draft model) | +15 tok/s | **69** |
| MTP multi-token prediction | +10 tok/s | **79** |
| Flash Attention v2 (if supported) | +5 tok/s | **84** |
| All combined | | **~80-90 tok/s** |

Reaching 100 tok/s likely requires:
1. All of the above optimizations
2. OR a smaller/faster model variant
3. OR native AIE tile kernels (requires MLIR-AIE compiler)

---

## 5. Priority Order

1. **Fix GPU utilization** (Step 6) — biggest immediate win
2. **Benchmark with lemonade's settings** (f16 KV cache) — match their config
3. **Add MUL_MAT support to AIE** (Step 4) — gate routing matmul
4. **Add ARGSORT_TOP_K to AIE** (Step 2) — expert selection
5. **Pipeline NPU+GPU** (Step 7) — async execution

---

## 6. Quick Win: Match Lemonade's Configuration

Lemonade uses:
- `--cache-type-k f16` (we used q8_0)
- `--no-context-shift`
- `ROCBLAS_USE_HIPBLASLT_BATCHED=0`
- `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`

We should test with these exact settings to isolate the GPU utilization gap.
