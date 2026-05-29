# 🚀 ROADMAP TO 100 tok/s — Qwen3-Coder-Next on AMD Ryzen AI MAX+ 395

## Current State: 47.1 tok/s (baseline)

### What's Done ✅
- ROCm 7.0.1 → 7.2.3 upgrade (+18% generation speed)
- ggml-aie NPU backend registered (device visible, 32 AIE-ML tiles)
- AVX-512 BF16 kernels for RMSNorm, SiLU, Softmax, MUL
- Backend test suite: 13/13 ops passing

### What's NOT Done ❌
- NPU is registered but routes **zero** operations
- No speculative decoding enabled
- No MTP (Multi-Token Prediction) enabled
- No async NPU+GPU pipelining

---

## IMMEDIATE NEXT STEPS (ordered by impact)

### 🔥 Step 1: Enable Speculative Decoding with MTP (+21%)
**Expected: 47.1 → 57 tok/s**

This is the BIGGEST single win available right now. llama.cpp already supports it.

**How it works:**
- The model generates 2 tokens per forward pass instead of 1
- If the 2nd token matches what the model would have generated anyway, you get 2x
- In practice, ~60-80% acceptance rate = +21% average speedup

**Implementation:**
```bash
# Our new build already supports --spec-type draft-mtp
llama-server \
  --spec-type draft-mtp \
  --spec-draft-n-max 2 \
  -m Qwen3-Coder-Next-UD-Q4_K_XL.gguf \
  ... (same flags)
```

**No code changes needed** — just a config flag!

### 🔥 Step 2: Make NPU Actually Route Ops (+5%)
**Expected: 57 → 60 tok/s**

Three code changes in `ggml-aie.cpp`:

1. **Fix scheduler priority** — GPU claims everything first. Need to make NPU claim specific ops:
   ```cpp
   // In offload_op(), claim MoE routing ops:
   if (op->op == GGML_OP_SOFT_MAX) return true;   // MoE gate softmax
   if (op->op == GGML_OP_ARGSORT) return true;     // top-K selection
   if (op->op == GGML_OP_RMS_NORM) return true;    // pre-attention norm
   ```

2. **Add ARGSORT/top-K support** — implement `ggml_argsort_top_k` in `aie_kernels.h`

3. **Handle quantized→F32 transitions** — the model weights are Q4_K, but after GPU dequant the activations are F32. NPU should accept F32 inputs regardless of original weight type.

### 🔥 Step 3: NPU+GPU Async Pipelining (+10%)
**Expected: 60 → 66 tok/s**

**Key insight:** While the GPU computes expert FFN for layer N, the NPU can compute expert routing for layer N+1.

```
Timeline without pipelining:
GPU: [Layer N FFN] → [Layer N+1 routing + FFN] → [Layer N+2 routing + FFN]
NPU: idle

Timeline WITH pipelining:
GPU: [Layer N FFN] ───→ [Layer N+1 FFN] ──→ [Layer N+2 FFN]
NPU:            [Layer N+1 routing] → [Layer N+2 routing] →
```

This requires:
- `set_tensor_async` / `get_tensor_async` in ggml-aie backend
- `synchronize()` to wait for NPU completion
- The ggml scheduler already supports this pattern

### Step 4: Config Tuning (+5%)
**Expected: 66 → 69 tok/s**

- KV cache: switch from q8_0 to q4_0 (less memory bandwidth)
- Thread count: experiment with 4, 8, 16 threads
- Batch size: optimize ubatch for single-token generation

---

## Can We Hit 100 tok/s?

**With Qwen3-Coder-Next Q4_K_XL (45GB): Realistically ~70 tok/s**

The model is memory-bandwidth bound on our unified LPDDR5X. At 47 tok/s, each token reads ~45GB of weights. To reach 100 tok/s would need 2.1x the bandwidth.

**With a smaller model: YES, easily:**

| Model | Size | Current | +All Optimizations | Hits 100? |
|-------|------|---------|-------------------|-----------|
| Qwen3-Coder-Next Q4_K_XL | 45GB | 47 | ~70 | ❌ |
| Qwen3-Coder-Next IQ2_XXS | 22GB | ~40 | ~65 | ❌ |
| Qwen3.6-35B-A3B Q5_K_XL | 25GB | ~50 | ~80 | ❌ |
| Qwen3-Coder-30B-A3B Q4_K_M | 18GB | ~37 | ~60 | ❌ |
| Qwen3.5-9B Q4_K_M | 5.5GB | ~120+ | ~150+ | ✅✅ |
| Qwen3.5-4B Q4_K_M | 2.5GB | ~200+ | ~250+ | ✅✅✅ |

**The honest answer:** 100 tok/s on this hardware requires either:
1. A smaller model (<15GB), OR
2. A discrete GPU with GDDR6X (not shared memory iGPU), OR
3. 2x-3x more LPDDR5X bandwidth (future hardware)

---

## What to Do RIGHT NOW

```bash
# Step 1: Test speculative decoding (biggest immediate win)
llama-server \
  --port 5804 \
  -m /home/rickard/models/qwen3-coder-next/Qwen3-Coder-Next-UD-Q4_K_XL.gguf \
  -ngl 99 -c 4096 -b 2048 -ub 512 -t 8 -tb 8 \
  --flash-attn on --no-warmup -fit off \
  --cache-type-k q8_0 --cache-type-v q4_0 \
  -np 1 \
  --spec-type draft-mtp --spec-draft-n-max 2
```

This one flag should push us from 47 → ~57 tok/s immediately.
