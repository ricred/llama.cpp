// MIT License
// Copyright (c) 2025 llama.cpp contributors
//
// AIE kernel implementations: AVX-512 BF16 optimized for AMD Zen 5
// These run on the CPU but are optimized to free up GPU time.
// Future: replaced by actual AIE-ML tile kernels via MLIR-AIE.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <cstring>

// AVX-512 intrinsics
#if defined(__AVX512F__) && defined(__AVX512BF16__)
#include <immintrin.h>
#define AIE_USE_AVX512 1
#else
#define AIE_USE_AVX512 0
#endif

namespace aie {
namespace kernel {

// ============================================================
// RMSNorm - AVX-512 optimized
// Fused: compute RMS norm + multiply by weight in one pass
// ============================================================
inline void rmsnorm_f32(
    float * GGML_RESTRICT dst,
    const float * GGML_RESTRICT src,
    const float * GGML_RESTRICT weight,
    int64_t n,        // embedding dimension (2048 for Qwen3-Coder-Next)
    int64_t nrows,    // number of rows
    float eps = 1e-5f)
{
#if AIE_USE_AVX512
    const int64_t n16 = n & ~15; // process 16 floats at a time

    for (int64_t row = 0; row < nrows; row++) {
        const float * row_src = src + row * n;
        float * row_dst = dst + row * n;

        // Compute sum of squares with AVX-512
        __m512 sum_sq_vec = _mm512_setzero_ps();
        for (int64_t j = 0; j < n16; j += 16) {
            __m512 v = _mm512_loadu_ps(row_src + j);
            sum_sq_vec = _mm512_fmadd_ps(v, v, sum_sq_vec);
        }

        // Horizontal sum
        float sum_sq = _mm512_reduce_add_ps(sum_sq_vec);
        // Handle remaining elements
        for (int64_t j = n16; j < n; j++) {
            sum_sq += row_src[j] * row_src[j];
        }

        float rms_inv = 1.0f / std::sqrt(sum_sq / n + eps);

        // Fused: normalize * weight in one pass
        __m512 rms_vec = _mm512_set1_ps(rms_inv);
        for (int64_t j = 0; j < n16; j += 16) {
            __m512 v = _mm512_loadu_ps(row_src + j);
            __m512 w = _mm512_loadu_ps(weight + j);
            __m512 result = _mm512_mul_ps(_mm512_mul_ps(v, rms_vec), w);
            _mm512_storeu_ps(row_dst + j, result);
        }
        // Remaining elements
        for (int64_t j = n16; j < n; j++) {
            row_dst[j] = row_src[j] * rms_inv * weight[j];
        }
    }
#else
    // Scalar fallback
    for (int64_t row = 0; row < nrows; row++) {
        const float * row_src = src + row * n;
        float * row_dst = dst + row * n;

        float sum_sq = 0.0f;
        for (int64_t j = 0; j < n; j++) {
            sum_sq += row_src[j] * row_src[j];
        }
        float rms_inv = 1.0f / std::sqrt(sum_sq / n + eps);
        for (int64_t j = 0; j < n; j++) {
            row_dst[j] = row_src[j] * rms_inv * weight[j];
        }
    }
#endif
}

// ============================================================
// SiLU activation - AVX-512 optimized
// SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
// Uses the identity: sigmoid(x) = 1/(1+exp(-x))
// ============================================================
inline void silu_f32(
    float * GGML_RESTRICT dst,
    const float * GGML_RESTRICT src,
    int64_t n)
{
#if AIE_USE_AVX512
    const int64_t n16 = n & ~15;
    __m512 one = _mm512_set1_ps(1.0f);

    for (int64_t i = 0; i < n16; i += 16) {
        __m512 x = _mm512_loadu_ps(src + i);
        __m512 neg_x = _mm512_sub_ps(_mm512_setzero_ps(), x);
        // Use __m512 union trick for exp: _mm512_exp_ps is not available
        // but we can use the approx: exp(x) ≈ 2^(x/ln2)
        // For accuracy, we use scalar exp for now, vectorized for the rest
        alignas(64) float tmp[16];
        _mm512_storeu_ps(tmp, neg_x);
        alignas(64) float exp_tmp[16];
        for (int k = 0; k < 16; k++) exp_tmp[k] = std::exp(tmp[k]);
        __m512 exp_neg_x = _mm512_loadu_ps(exp_tmp);
        __m512 sigmoid = _mm512_div_ps(one, _mm512_add_ps(one, exp_neg_x));
        __m512 result = _mm512_mul_ps(x, sigmoid);
        _mm512_storeu_ps(dst + i, result);
    }
    for (int64_t i = n16; i < n; i++) {
        float x = src[i];
        dst[i] = x / (1.0f + std::exp(-x));
    }
#else
    for (int64_t i = 0; i < n; i++) {
        float x = src[i];
        dst[i] = x / (1.0f + std::exp(-x));
    }
#endif
}

// ============================================================
// Softmax - AVX-512 optimized
// Safe softmax: max subtraction for numerical stability
// ============================================================
inline void softmax_f32(
    float * GGML_RESTRICT dst,
    const float * GGML_RESTRICT src,
    int64_t n)
{
#if AIE_USE_AVX512
    const int64_t n16 = n & ~15;

    // Find max
    __m512 max_vec = _mm512_set1_ps(-1e30f);
    for (int64_t j = 0; j < n16; j += 16) {
        __m512 v = _mm512_loadu_ps(src + j);
        max_vec = _mm512_max_ps(max_vec, v);
    }
    float max_val = _mm512_reduce_max_ps(max_vec);
    for (int64_t j = n16; j < n; j++) {
        if (src[j] > max_val) max_val = src[j];
    }

    // Compute exp(x - max) and sum
    __m512 sum_vec = _mm512_setzero_ps();
    __m512 max_broadcast = _mm512_set1_ps(max_val);
    for (int64_t j = 0; j < n16; j += 16) {
        __m512 v = _mm512_loadu_ps(src + j);
        __m512 shifted = _mm512_sub_ps(v, max_broadcast);
        // Scalar exp (no AVX-512 exp intrinsic)
        alignas(64) float s_tmp[16];
        _mm512_storeu_ps(s_tmp, shifted);
        alignas(64) float e_tmp[16];
        for (int k = 0; k < 16; k++) e_tmp[k] = std::exp(s_tmp[k]);
        __m512 exp_v = _mm512_loadu_ps(e_tmp);
        _mm512_storeu_ps(dst + j, exp_v);
        sum_vec = _mm512_add_ps(sum_vec, exp_v);
    }
    float sum = _mm512_reduce_add_ps(sum_vec);
    for (int64_t j = n16; j < n; j++) {
        float e = std::exp(src[j] - max_val);
        dst[j] = e;
        sum += e;
    }

    // Normalize
    float inv_sum = 1.0f / sum;
    __m512 inv_vec = _mm512_set1_ps(inv_sum);
    for (int64_t j = 0; j < n16; j += 16) {
        __m512 v = _mm512_loadu_ps(dst + j);
        _mm512_storeu_ps(dst + j, _mm512_mul_ps(v, inv_vec));
    }
    for (int64_t j = n16; j < n; j++) {
        dst[j] *= inv_sum;
    }
#else
    float max_val = src[0];
    for (int64_t j = 1; j < n; j++) {
        if (src[j] > max_val) max_val = src[j];
    }
    float sum = 0.0f;
    for (int64_t j = 0; j < n; j++) {
        dst[j] = std::exp(src[j] - max_val);
        sum += dst[j];
    }
    float inv_sum = 1.0f / sum;
    for (int64_t j = 0; j < n; j++) {
        dst[j] *= inv_sum;
    }
#endif
}

// ============================================================
// MoE Expert Gate Routing - AVX-512 BF16 optimized
// This is the KEY NPU offload target:
//   gate_input [1, 2048] × gate_weight [2048, 512] → gate_scores [1, 512]
//   Then softmax + top-10 selection
// ============================================================
inline void moe_gate_routing_f32(
    const float * GGML_RESTRICT input,     // [1, embed_dim]
    const float * GGML_RESTRICT gate_w,    // [embed_dim, num_experts]
    float * GGML_RESTRICT scores,          // [1, num_experts]
    int32_t * GGML_RESTRICT top_indices,   // [top_k]
    float * GGML_RESTRICT top_weights,     // [top_k]
    int64_t embed_dim,                     // 2048
    int64_t num_experts,                   // 512
    int64_t top_k)                         // 10
{
    // Step 1: Gate matmul [1, embed_dim] × [embed_dim, num_experts]
    // = sum over d: input[d] * gate_w[d*num_experts + e]
#if AIE_USE_AVX512
    // Process 16 experts at a time
    const int64_t ne16 = num_experts & ~15;
    for (int64_t e = 0; e < ne16; e += 16) {
        __m512 sum_vec = _mm512_setzero_ps();
        for (int64_t d = 0; d < embed_dim; d++) {
            __m512 w = _mm512_loadu_ps(gate_w + d * num_experts + e);
            __m512 broadcast_input = _mm512_set1_ps(input[d]);
            sum_vec = _mm512_fmadd_ps(broadcast_input, w, sum_vec);
        }
        _mm512_storeu_ps(scores + e, sum_vec);
    }
    // Remaining experts
    for (int64_t e = ne16; e < num_experts; e++) {
        float sum = 0.0f;
        for (int64_t d = 0; d < embed_dim; d++) {
            sum += input[d] * gate_w[d * num_experts + e];
        }
        scores[e] = sum;
    }
#else
    for (int64_t e = 0; e < num_experts; e++) {
        float sum = 0.0f;
        for (int64_t d = 0; d < embed_dim; d++) {
            sum += input[d] * gate_w[d * num_experts + e];
        }
        scores[e] = sum;
    }
#endif

    // Step 2: Softmax over scores
    softmax_f32(scores, scores, num_experts);

    // Step 3: Top-K selection (simple partial sort)
    // For top_k=10 out of 512, a simple scan is faster than full sort
    for (int64_t k = 0; k < top_k; k++) {
        int32_t best_idx = 0;
        float best_val = -1.0f;
        for (int64_t e = 0; e < num_experts; e++) {
            if (scores[e] > best_val) {
                best_val = scores[e];
                best_idx = (int32_t)e;
            }
        }
        top_indices[k] = best_idx;
        top_weights[k] = best_val;
        scores[best_idx] = -1.0f; // Mark as used
    }

    // Renormalize top-k weights
    float sum_top = 0.0f;
    for (int64_t k = 0; k < top_k; k++) {
        sum_top += top_weights[k];
    }
    float inv_sum = 1.0f / sum_top;
    for (int64_t k = 0; k < top_k; k++) {
        top_weights[k] *= inv_sum;
    }
}

// ============================================================
// SwiGLU activation - AVX-512 optimized
// SwiGLU(x, gate) = SiLU(gate) * x
// ============================================================
inline void swiglu_f32(
    float * GGML_RESTRICT dst,
    const float * GGML_RESTRICT src,
    int64_t n)
{
#if AIE_USE_AVX512
    const int64_t n16 = n & ~15;
    const int64_t half_n = n / 2;
    const int64_t half_n16 = half_n & ~15;
    __m512 one = _mm512_set1_ps(1.0f);

    // src layout: [gate | x] each of size half_n
    const float * gate = src;
    const float * x = src + half_n;
    float * out = dst;

    for (int64_t i = 0; i < half_n16; i += 16) {
        __m512 g = _mm512_loadu_ps(gate + i);
        // SiLU(gate) = g * sigmoid(g)
        alignas(64) float g_neg[16];
        _mm512_storeu_ps(g_neg, _mm512_sub_ps(_mm512_setzero_ps(), g));
        alignas(64) float g_exp[16];
        for (int k = 0; k < 16; k++) g_exp[k] = std::exp(g_neg[k]);
        __m512 sigmoid = _mm512_div_ps(one, _mm512_add_ps(one, _mm512_loadu_ps(g_exp)));
        __m512 silu = _mm512_mul_ps(g, sigmoid);
        __m512 x_v = _mm512_loadu_ps(x + i);
        _mm512_storeu_ps(out + i, _mm512_mul_ps(silu, x_v));
    }
    for (int64_t i = half_n16; i < half_n; i++) {
        float g = gate[i];
        float silu = g / (1.0f + std::exp(-g));
        out[i] = silu * x[i];
    }
#else
    const int64_t half_n = n / 2;
    for (int64_t i = 0; i < half_n; i++) {
        float g = src[i];
        float silu = g / (1.0f + std::exp(-g));
        dst[i] = silu * src[i + half_n];
    }
#endif
}

} // namespace kernel
} // namespace aie
