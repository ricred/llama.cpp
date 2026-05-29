# NPU Expert Routing Fix Plan

## Problem
The NPU backend is registered but **zero operations actually run on it** during inference.

## Root Cause (5 Whys)

1. **Why no NPU usage?** → The scheduler never routes ops to the AIE backend
2. **Why no routing?** → `supports_op` returns false for all ops in the model graph
3. **Why false?** → All ops check `!ggml_is_quantized(src->type)` and model uses Q4_K
4. **Why check quantized?** → Our AVX-512 kernels only handle F32, not Q4_K dequant
5. **Why only F32?** → We wrote the kernels that way as a starting point

**Root cause**: The NPU backend's `supports_op` is too restrictive. It needs to accept ops where the **output** of the previous GPU op is F32 (after dequantization), not check the model weight type.

## The Fix — 3 Concrete Changes

### Fix 1: Accept F32 intermediate tensors in supports_op
**File**: `ggml/src/ggml-aie/ggml-aie.cpp`

Current problem:
```cpp
if (op->op == GGML_OP_SOFT_MAX) {
    return op->src[0] && !ggml_is_quantized(op->src[0]->type);
    // ↑ This is correct! Softmax input IS f32 after GPU dequant
    // But the scheduler doesn't try AIE because GPU already claims it
}
```

The real issue is **scheduler priority**: GPU claims everything first, NPU never gets a chance.

### Fix 2: Raise NPU priority for specific ops via offload_op
**File**: `ggml/src/ggml-aie/ggml-aie.cpp`

The `offload_op` function tells the scheduler "this backend WANTS this op".
We need to claim the MoE-specific ops aggressively:
```cpp
static bool offload_op(...) {
    // Claim expert routing ops
    if (op->op == GGML_OP_SOFT_MAX) return true;      // MoE gate softmax
    if (op->op == GGML_OP_ARGSORT) return true;        // top-K selection  
    if (op->op == GGML_OP_RMS_NORM) return true;       // layer norm
    if (op->op == GGML_OP_UNARY && get_unary == SILU) return true;
    return false;
}
```

### Fix 3: Implement GGML_OP_ARGSORT / top-K on NPU
**File**: `ggml/src/ggml-aie/aie_kernels.h` (new function)

The MoE uses `ggml_argsort_top_k` which is `GGML_OP_ARGSORT`.
Need to implement this in the AIE backend.

## Implementation Order

| Step | What | Impact |
|------|------|--------|
| 1 | Fix GPU utilization (85% → 99%) by rebuilding with lemonade's cmake flags | +5 tok/s |
| 2 | Add ARGSORT support to AIE backend | Enables expert routing |
| 3 | Add GET_ROWS support to AIE backend | Enables weight gathering |
| 4 | Fix scheduler priority for NPU | Routes ops to NPU |
| 5 | Verify NPU ops execute (add logging) | Confirms pipeline works |
| 6 | Benchmark with NPU routing active | Measure speedup |
| 7 | Add async pipeline (NPU precomputes next layer's routing) | +5-10 tok/s |

## Realistic Speedup Estimate

- Steps 1-6 alone: **+2-3 tok/s** (routing ops are tiny, ~0.5ms per layer)
- Step 7 (pipelining): **+5-10 tok/s** (overlap NPU routing with GPU FFN)
- Combined with speculative decoding: **+20-30 tok/s**

**Total realistic: 47 → 60-70 tok/s with all optimizations**
