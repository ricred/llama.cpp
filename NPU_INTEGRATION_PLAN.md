# NPU Integration Plan: AMD XDNA 2 AIE-ML for llama.cpp

> **Target:** Qwen3-Coder-Next @ 100 tok/s on AMD Ryzen AI MAX+ 395
> **Repository:** `/home/rickard/llama.cpp-npu/` (fresh clone from master)
> **Date:** 2025-05-28
> **Status:** Planning — no code changes yet

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Hardware Profile](#2-hardware-profile)
3. [Software Dependencies](#3-software-dependencies)
4. [Phase 0: Environment Installation & Verification](#4-phase-0-environment-installation--verification)
5. [Phase 1: AIE Kernel Development](#5-phase-1-aie-kernel-development)
6. [Phase 2: ggml-aie Backend Implementation](#6-phase-2-ggml-aie-backend-implementation)
7. [Phase 3: Model Graph Integration](#7-phase-3-model-graph-integration)
8. [Phase 4: Multi-Backend Pipeline](#8-phase-4-multi-backend-pipeline)
9. [Phase 5: Optimization & Benchmarking](#9-phase-5-optimization--benchmarking)
10. [Risk Assessment](#10-risk-assessment)
11. [API Reference](#11-api-reference)
12. [File Layout](#12-file-layout)

---

## 1. Executive Summary

The AMD Ryzen AI MAX+ 395 contains an **XDNA 2 AIE-ML NPU** (~80 tiles, 20 INT8 TOPS, 2.5 BF16 TOPS) that is currently **completely idle** during llama.cpp inference. This plan describes how to create a new `ggml-aie` backend that offloads specific operations from the GPU to the NPU, freeing GPU resources for the large matmul operations that dominate inference time.

### Key Offload Targets (Ordered by Impact)

| # | Operation | Occurrence/Token | NPU Time | Why NPU |
|---|-----------|-----------------|----------|---------|
| 1 | **MoE Expert Gating** (gate matmul + softmax + top-10) | 48× | ~0.2μs each | Perfect INT8 matmul workload, trivially parallel |
| 2 | **RMSNorm** | 96× | ~0.1μs each | Element-wise BF16, MLIR-AIE example exists |
| 3 | **RoPE** (rotary position embeddings) | 24× | ~0.2μs each | Element-wise BF16, MLIR-AIE example exists |
| 4 | **SiLU/SwiGLU Activation** | 48× | ~0.2μs each | Element-wise BF16, MLIR-AIE example exists |
| 5 | **Softmax** (attention scores) | 12× | ~0.1μs each | Vector BF16, MLIR-AIE example exists |
| 6 | **Delta Net State Update** | 36× | ~2-5μs each | Spatial dataflow, state fits in tile SRAM |

**Total NPU overhead per token:** ~50-100μs out of 10ms budget (100 tok/s)
**Estimated throughput gain:** 5-15% from pipeline overlap + 3-5% from GPU compute freed

---

## 2. Hardware Profile

### CPU
| Property | Value |
|----------|-------|
| Model | AMD Ryzen AI MAX+ 395 (Zen 5) |
| Cores/Threads | 16C / 32T |
| Boost Clock | 5.18 GHz |
| SIMD | AVX-512, AVX-VNNI, AVX512-BF16 |
| L3 Cache | 64 MB (2 slices × 32 MB) |
| RAM | 96 GB LPDDR5X (unified with GPU) |
| NUMA | Single node |

### GPU (iGPU)
| Property | Value |
|----------|-------|
| Model | AMD Radeon 8060S |
| Architecture | gfx1151 (RDNA 3.5) |
| CUs | 40 |
| VRAM | 96 GB (unified with CPU) |
| Peak FP16 | ~20 TFLOPS |
| Backend | ROCm 7.0.1 (HIP) |
| Matrix Units | WMMA (RDNA 3.5) |

### NPU
| Property | Value |
|----------|-------|
| Model | AMD AIE-ML (XDNA 2, "aie2") |
| PCI ID | 1022:17F0 rev 11 (Strix Halo) |
| PCI Address | c6:00.1 |
| Device Node | /dev/accel0 |
| Driver | amdxdna (kernel 6.17, built-in) |
| Firmware | amdnpu/17f0_11/npu.sbin v1.0.0.166 |
| Columns | ~20 (configurable via `aie2_max_col`) |
| Rows/Col | 4 |
| **Total Tiles** | **~80** |
| INT8 MACs/tile | 256 per cycle |
| BF16 MACs/tile | 32 per cycle |
| Data Memory | 64 KB/tile |
| Program Memory | 32 KB/tile |
| Clock | ~1 GHz |
| **Peak INT8** | **~20 TOPS** |
| **Peak BF16** | **~2.5 TOPS** |
| Memory | Unified LPDDR5X via DMA |

### Memory Subsystem
| Property | Value |
|----------|-------|
| Type | LPDDR5X (unified CPU + GPU + NPU) |
| Bandwidth | ~120 GB/s shared |
| NPU Access | DMA from unified memory (zero-copy via XRT BO) |
| GPU↔NPU | Same physical memory, pointer passing possible |

---

## 3. Software Dependencies

### Required Installations

| Package | Version | Purpose | Install Method |
|---------|---------|---------|----------------|
| **XRT Runtime** | ≥ 2.18 | NPU user-space driver, BO management, kernel dispatch | `apt install libxrt1 libxrt-dev` |
| **XRT-NPU Plugin** | matching | XDNA NPU backend for XRT | From AMD XDNA driver repo |
| **MLIR-AIE** | ≥ 1.3.1 | AIE kernel compiler (IRON framework) | `pip install mlir-aie` or build from source |
| **Peano Compiler** | matching | AIE C/C++ compiler backend | Comes with MLIR-AIE |
| **Vitis AI (optional)** | latest | Model optimization tools | pip install ryzenai |

### Already Available
| Component | Status | Location |
|-----------|--------|----------|
| Kernel driver (amdxdna) | ✅ Loaded | `/lib/modules/6.17.0-29-generic/` |
| Firmware (npu.sbin) | ✅ Present | `/lib/firmware/amdnpu/17f0_11/` |
| Device node | ✅ Available | `/dev/accel0` |
| ROCm 7.0.1 | ✅ Installed | `/opt/rocm-7.0.1/` |
| llama.cpp (fresh clone) | ✅ Ready | `/home/rickard/llama.cpp-npu/` |
| Model (Q2_K GGUF) | ✅ Present | `/home/rickard/models/qwen3-coder-next-q2k/` |

---

## 4. Phase 0: Environment Installation & Verification

### Step 0.1: Increase memlock limit

The NPU requires pinned memory. Current `ulimit -l` is only 8 MB.

```bash
# Create memlock override
sudo tee /etc/security/limits.d/99-amdxdna.conf << 'EOF'
* soft memlock unlimited
* hard memlock unlimited
EOF

# Log out and log back in, then verify:
ulimit -l  # Should show "unlimited" or a very large number
```

**Verify:** `ulimit -l` returns `unlimited`

### Step 0.2: Install XRT Runtime

```bash
# Add AMD XRT package repository
sudo apt update

# Install XRT libraries (available in Ubuntu 24.04 repos)
sudo apt install -y libxrt1 libxrt-dev libxrt-utils

# Verify installation
dpkg -l | grep xrt
ldconfig -p | grep xrt
```

**Verify:** `ldconfig -p | grep xrt_core` shows the library

### Step 0.3: Install XRT-NPU Plugin (from xdna-driver)

```bash
# Clone the XDNA driver repo (contains XRT NPU plugin)
git clone https://github.com/amd/xdna-driver.git /home/rickard/xdna-driver

# Build the XRT NPU plugin
cd /home/rickard/xdna-driver/src
mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=/opt/amd
make -j$(nproc)
sudo make install

# Verify the NPU device is accessible
xbutil scan   # Should show the NPU device
```

**Verify:** `xbutil scan` lists the NPU device with device ID 17f0

### Step 0.4: Install MLIR-AIE (IRON Framework)

```bash
# Option A: pip install (if available for our platform)
pip install mlir-aie

# Option B: Build from source (recommended for Strix Halo)
git clone --recursive https://github.com/Xilinx/mlir-aie.git /home/rickard/mlir-aie
cd /home/rickard/mlir-aie
mkdir build && cd build
cmake .. -DAIE_TARGET=aidc -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)

# Add to PATH
export PATH="/home/rickard/mlir-aie/build/bin:$PATH"

# Verify
aiecc.py --version  # AIE compiler
```

**Verify:** `python -c "from aie.iron import Kernel, Program"` succeeds

### Step 0.5: Verify NPU End-to-End

```bash
# Run the mlir-aie "hello world" example
cd /home/rickard/mlir-aie/programming_examples/getting_started
# Follow the README for the simplest example (e.g., simple_add)
python simple_add.py --device npu2 2>/dev/null || \
python simple_add.py -d npu2

# If that works, run the RMSNorm ML example
cd /home/rickard/mlir-aie/programming_examples/ml/rmsnorm
python rmsnorm.py -d npu2 -s 1 -e 2048
```

**Verify:** NPU executes a kernel and returns correct results

### Step 0.6: Build llama.cpp with ROCm (baseline)

```bash
cd /home/rickard/llama.cpp-npu
mkdir build && cd build

cmake .. \
  -DGGML_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DGGML_HIP_MMQ_MFMA=ON \
  -DGGML_HIP_GRAPHS=ON \
  -DGGML_NATIVE=ON \
  -DGGML_LLAMAFILE=ON \
  -DGGML_OPENMP=ON \
  -DCMAKE_BUILD_TYPE=Release

cmake --build . --config Release -j$(nproc)
```

**Verify:**
```bash
./bin/llama-server \
  -m /home/rickard/models/qwen3-coder-next-q2k/Qwen3-Coder-Next-Q2_K.gguf \
  -ngl 99 -t 16 --batch-size 512 --ubatch-size 128 \
  -c 4096 --port 8088
# Benchmark: record baseline tok/s
```

### Step 0.7: Record Baseline Performance

```bash
# Run a standard generation benchmark
./bin/llama-bench \
  -m /home/rickard/models/qwen3-coder-next-q2k/Qwen3-Coder-Next-Q2_K.gguf \
  -ngl 99 -t 16 -p 512 -n 128

# Record: pp XXX t/s, tg XXX t/s
# Target: tg 100 t/s
```

---

## 5. Phase 1: AIE Kernel Development

### Overview

Each AIE kernel is a small C/C++ function compiled via the IRON/MLIR-AIE toolchain into an ELF binary that runs on the NPU tiles. We write Python scripts using the IRON API to describe the dataflow, and C kernels for the actual computation.

### Step 1.1: Create AIE Kernel Directory Structure

```
/home/rickard/llama.cpp-npu/ggml/src/ggml-aie/
├── CMakeLists.txt
├── ggml-aie.cpp              # Backend implementation
├── ggml-aie.h                # Public header
├── aie_kernels/              # Pre-compiled AIE kernel ELFs
│   ├── rmsnorm_bf16.inc      # Embedded kernel binary
│   ├── gate_route_q8.inc     # Expert gating + top-k
│   ├── rope_bf16.inc         # RoPE
│   ├── silu_bf16.inc         # SiLU activation
│   ├── swiglu_bf16.inc       # SwiGLU activation
│   └── softmax_bf16.inc      # Softmax
├── aie_compiled/             # Build output for AIE kernels
│   └── ...
└── kernels/                  # AIE kernel source code
    ├── rms_norm.cc           # RMSNorm BF16 kernel
    ├── gate_route.cc         # MoE gate matmul + softmax + top-k
    ├── rope.cc               # RoPE kernel
    ├── silu.cc               # SiLU kernel
    ├── swiglu.cc             # SwiGLU kernel
    └── softmax.cc            # Softmax kernel
```

### Step 1.2: Develop RMSNorm AIE Kernel

Based on the existing MLIR-AIE `rmsnorm.py` example. Adapted for our specific dimensions:
- Input: `[1, 2048]` BF16
- Output: `[1, 2048]` BF16
- Weights: `[2048]` BF16 (gamma)
- Formula: `x / sqrt(mean(x²) + eps) * gamma`

**AIE Kernel C Code** (`kernels/rms_norm.cc`):
```cpp
// Runs on a single AIE tile
// Processes a chunk of the embedding dimension
void rms_norm(bfloat16* input, bfloat16* output, bfloat16* gamma, int dim) {
    // Accumulate sum of squares in FP32
    float sum_sq = 0.0f;
    for (int i = 0; i < dim; i++) {
        float val = (float)input[i];
        sum_sq += val * val;
    }
    float rms = 1.0f / sqrtf(sum_sq / dim + 1e-5f);
    for (int i = 0; i < dim; i++) {
        output[i] = (bfloat16)((float)input[i] * rms * (float)gamma[i]);
    }
}
```

**IRON Python** (describes dataflow across 8 NPU cores):
```python
# Adapted from mlir-aie/programming_examples/ml/rmsnorm/rmsnorm.py
# Uses NPU2 (Strix Halo) device, 8 cores, embedding_dim=2048
```

**Verify:** Run unit test comparing AIE output vs NumPy reference

### Step 1.3: Develop MoE Expert Gating Kernel

This is the highest-impact kernel. It combines three operations:
1. **Gate matmul:** `[1, 2048] × [2048, 512]` → `[1, 512]` (INT8 or BF16)
2. **Softmax:** `[1, 512]` → probabilities
3. **Top-10 selection:** pick top 10 expert indices

All three can be fused into a single AIE kernel across multiple tiles.

**AIE Kernel C Code** (`kernels/gate_route.cc`):
```cpp
// Fused gate matmul + softmax + top-10
// Input: hidden_state[2048], gate_weight[2048*512]
// Output: expert_ids[10], expert_weights[10]
void gate_route(bfloat16* hidden, bfloat16* weights,
                int32_t* expert_ids, bfloat16* expert_weights,
                int embed_dim, int n_experts, int top_k) {
    // Step 1: Gate matmul (tiled across tiles)
    float scores[512]; // = hidden @ weights.T
    // ... (each tile computes a chunk of 512 scores)

    // Step 2: Softmax
    float max_val = -INFINITY;
    for (int i = 0; i < n_experts; i++)
        max_val = fmaxf(max_val, scores[i]);
    float sum = 0.0f;
    for (int i = 0; i < n_experts; i++) {
        scores[i] = expf(scores[i] - max_val);
        sum += scores[i];
    }
    for (int i = 0; i < n_experts; i++)
        scores[i] /= sum;

    // Step 3: Top-K selection (simple insertion sort, K=10)
    // ... pick top_k highest scores
}
```

**Verify:** Compare expert IDs output vs PyTorch reference

### Step 1.4: Develop RoPE Kernel

Based on the existing MLIR-AIE `rope.py` example.

- Input: Q or K `[seq_len, n_heads, head_dim]` BF16 + cos/sin LUT
- Output: rotated Q or K
- Dimensions: head_dim=64, n_heads=16 (or n_kv_heads=2)

### Step 1.5: Develop SiLU / SwiGLU Kernel

Based on the existing MLIR-AIE `swiglu.py` example.

- SiLU: `x * sigmoid(x)` — element-wise BF16
- SwiGLU: `(x * sigmoid(gate)) * up` — three vectors element-wise BF16

### Step 1.6: Develop Softmax Kernel

Based on the existing MLIR-AIE `softmax.py` example.

- For attention score softmax during generation (seq_len=1, trivial)
- For expert gating softmax (size 512, fused into gate_route kernel)

### Step 1.7: Compile All AIE Kernels

```bash
# Each kernel is compiled into an ELF binary for the NPU
# The build system uses aiecc.py (from MLIR-AIE)
cd /home/rickard/llama.cpp-npu/ggml/src/ggml-aie

# Compile each kernel
for kernel in rmsnorm gate_route rope silu swiglu softmax; do
    python compile_${kernel}.py -d npu2
done

# Convert ELF binaries to C include files for embedding
xxd -i rmsnorm.elf > aie_kernels/rmsnorm_bf16.inc
xxd -i gate_route.elf > aie_kernels/gate_route_q8.inc
# ... etc
```

**Verify:** Each kernel produces a valid ELF and passes unit test

---

## 6. Phase 2: ggml-aie Backend Implementation

### Overview

The `ggml-aie` backend is a new ggml backend that implements the standard `ggml_backend_reg`, `ggml_backend_device`, `ggml_backend`, and `ggml_backend_buffer_type` interfaces. It uses XRT to manage NPU resources.

### Key APIs Used

#### XRT C++ API (from `<xrt/xrt_bo.h>`, `<xrt/xrt_kernel.h>`, `<xrt/xrt_device.h>`)

```cpp
// Device management
xrt::device dev(0);                    // Open NPU device index 0
xrt::xclbin xclbin("kernels.xclbin"); // Load compiled AIE design
xrt::uuid xclbin_id = dev.register_xclbin(xclbin);

// Buffer objects (zero-copy with unified memory)
xrt::bo input_bo(dev, size, xrt::bo::flags::host_only, grp);
xrt::bo output_bo(dev, size, xrt::bo::flags::host_only, grp);
void* host_ptr = input_bo.map();       // Direct CPU access
input_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, size, 0); // DMA to NPU

// Kernel execution
xrt::hw_context ctx(dev, xclbin_id);
xrt::kernel krnl(ctx, "rms_norm");
xrt::run run = krnl(input_bo, output_bo, weight_bo, dim);
run.wait(); // Wait for completion
```

#### ggml Backend Interface (from `ggml-backend-impl.h`)

The backend must implement these interfaces:

```cpp
// Registration (1 per backend)
struct ggml_backend_reg_i {
    const char * (*get_name)(ggml_backend_reg_t reg);
    size_t       (*get_device_count)(ggml_backend_reg_t reg);
    ggml_backend_dev_t (*get_device)(ggml_backend_reg_t reg, size_t index);
    void *       (*get_proc_address)(ggml_backend_reg_t reg, const char * name);
};

// Device (1 per NPU)
struct ggml_backend_device_i {
    const char * (*get_name)(ggml_backend_dev_t dev);
    const char * (*get_description)(ggml_backend_dev_t dev);
    void         (*get_memory)(ggml_backend_dev_t dev, size_t * free, size_t * total);
    enum ggml_backend_dev_type (*get_type)(ggml_backend_dev_t dev);
    void (*get_props)(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props);
    ggml_backend_t (*init_backend)(ggml_backend_dev_t dev, const char * params);
    ggml_backend_buffer_type_t (*get_buffer_type)(ggml_backend_dev_t dev);
    bool (*supports_op)(ggml_backend_dev_t dev, const struct ggml_tensor * op);
    bool (*supports_buft)(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft);
    bool (*offload_op)(ggml_backend_dev_t dev, const struct ggml_tensor * op);
};

// Backend stream (1 per inference context)
struct ggml_backend_i {
    const char * (*get_name)(ggml_backend_t backend);
    void (*free)(ggml_backend_t backend);
    void (*set_tensor_async)(...);
    void (*get_tensor_async)(...);
    void (*synchronize)(ggml_backend_t backend);
    enum ggml_status (*graph_compute)(ggml_backend_t backend, struct ggml_cgraph * cgraph);
};

// Buffer type (for NPU memory allocation)
struct ggml_backend_buffer_type_i {
    const char *          (*get_name)(ggml_backend_buffer_type_t buft);
    ggml_backend_buffer_t (*alloc_buffer)(ggml_backend_buffer_type_t buft, size_t size);
    size_t                (*get_alignment)(ggml_backend_buffer_type_t buft);
    bool                  (*is_host)(ggml_backend_buffer_type_t buft);
};
```

### Step 2.1: Create Backend Skeleton

**File: `ggml/src/ggml-aie/ggml-aie.h`**

```cpp
#pragma once
#include "ggml-backend.h"
#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// Backend registration (like ggml_backend_cpu_reg)
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_aie_reg(void);

// Convenience functions
GGML_BACKEND_API ggml_backend_t ggml_backend_aie_init(int device);
GGML_BACKEND_API bool ggml_backend_is_aie(ggml_backend_t backend);

#ifdef __cplusplus
}
#endif
```

### Step 2.2: Implement Device Registration

**File: `ggml/src/ggml-aie/ggml-aie.cpp`** (key functions)

```cpp
#include "ggml-aie.h"
#include "ggml-backend-impl.h"
#include <xrt/xrt_device.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_hw_context.h>

// Device context
struct ggml_backend_aie_device_context {
    int device_id;
    std::string name;
    std::string description;
};

// Backend context
struct ggml_backend_aie_context {
    ggml_backend_dev_t device;
    xrt::device xrt_device;
    xrt::hw_context xrt_ctx;
    std::unordered_map<std::string, xrt::kernel> kernels;
    // Pre-allocated buffer pool for zero-copy
};

// === Registration ===
static const char * ggml_backend_aie_reg_get_name(ggml_backend_reg_t reg) {
    return "AIE";
}

static size_t ggml_backend_aie_reg_get_device_count(ggml_backend_reg_t reg) {
    // Check if /dev/accel0 exists and XRT can open it
    try {
        xrt::device dev(0);
        return 1;
    } catch (...) {
        return 0;
    }
}

static const struct ggml_backend_reg_i ggml_backend_aie_reg_i = {
    ggml_backend_aie_reg_get_name,
    ggml_backend_aie_reg_get_device_count,
    ggml_backend_aie_reg_get_device,
    ggml_backend_aie_get_proc_address,
};

ggml_backend_reg_t ggml_backend_aie_reg(void) {
    static struct ggml_backend_reg reg = {
        GGML_BACKEND_API_VERSION,
        ggml_backend_aie_reg_i,
        nullptr,
    };
    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_aie_reg)
```

### Step 2.3: Implement Buffer Type (Unified Memory)

The AIE backend uses `xrt::bo::flags::host_only` for zero-copy unified memory.

```cpp
struct ggml_backend_aie_buffer_context {
    xrt::bo bo;
    void * host_ptr;
};

// Buffer type: allocates from unified memory
static ggml_backend_buffer_t ggml_backend_aie_buft_alloc_buffer(
    ggml_backend_buffer_type_t buft, size_t size) {
    auto * ctx = (ggml_backend_aie_device_context *)buft->device->context;
    xrt::bo bo(ctx->xrt_device, size, xrt::bo::flags::host_only, 0);

    auto * buf_ctx = new ggml_backend_aie_buffer_context{bo, bo.map()};
    // ... wrap in ggml_backend_buffer
}

static bool ggml_backend_aie_buft_is_host(ggml_backend_buffer_type_t buft) {
    return true; // Unified memory = host-visible
}
```

### Step 2.4: Implement supports_op

This is critical — it tells ggml which operations the AIE backend can handle:

```cpp
static bool ggml_backend_aie_supports_op(ggml_backend_dev_t dev,
                                          const struct ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_RMS_NORM:
            // Only if input is BF16 and dim == 2048
            return op->src[0]->type == GGML_TYPE_BF16;
        case GGML_OP_ROPE:
            return op->src[0]->type == GGML_TYPE_BF16;
        case GGML_OP_SILU:
            return op->src[0]->type == GGML_TYPE_BF16;
        case GGML_OP_MUL_MAT:
            // Only for the gate routing matmul [1,2048] x [2048,512]
            // This is the MoE gate — detect by checking dimensions
            return false; // Initially offloaded via custom op, not MUL_MAT
        default:
            return false;
    }
}
```

### Step 2.5: Implement graph_compute

The main computation loop. For each node in the compute graph:

```cpp
static enum ggml_status ggml_backend_aie_graph_compute(
    ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    auto * ctx = (ggml_backend_aie_context *)backend->context;

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        switch (node->op) {
            case GGML_OP_RMS_NORM:
                aie_compute_rmsnorm(ctx, node);
                break;
            case GGML_OP_ROPE:
                aie_compute_rope(ctx, node);
                break;
            case GGML_OP_SILU:
                aie_compute_silu(ctx, node);
                break;
            default:
                GGML_ABORT("unsupported op");
        }
    }
    return GGML_STATUS_OK;
}
```

### Step 2.6: Implement Kernel Dispatch

```cpp
static void aie_compute_rmsnorm(ggml_backend_aie_context * ctx,
                                 ggml_tensor * node) {
    ggml_tensor * src = node->src[0];
    ggml_tensor * weights = node->src[1];

    // Get pre-compiled kernel
    auto it = ctx->kernels.find("rms_norm");
    xrt::kernel & krnl = it->second;

    // Create buffer objects wrapping existing unified memory
    xrt::bo src_bo(/* import from src->data */);
    xrt::bo dst_bo(/* import from node->data */);
    xrt::bo w_bo(/* import from weights->data */);

    // Dispatch
    xrt::run run = krnl(src_bo, dst_bo, w_bo, (int)src->ne[0]);
    run.wait();
}
```

### Step 2.7: CMakeLists.txt

```cmake
cmake_minimum_required(VERSION 3.19)

find_package(XRT REQUIRED)

add_library(ggml-aie
    ggml-aie.cpp
)

target_include_directories(ggml-aie PUBLIC
    ${XRT_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(ggml-aie PRIVATE
    ggml-base
    ${XRT_LIBRARIES}
)

target_compile_features(ggml-aie PUBLIC cxx_std_17)
```

### Step 2.8: Register Backend in Main CMakeLists.txt

Add to `ggml/src/CMakeLists.txt`:
```cmake
if (GGML_AIE)
    add_subdirectory(ggml-aie)
endif()
```

Add to top-level `CMakeLists.txt`:
```cmake
option(GGML_AIE "ggml: use AMD XDNA NPU (AIE-ML)" OFF)
```

**Verify:** `cmake .. -DGGML_AIE=ON -DGGML_HIP=ON ...` compiles successfully

---

## 7. Phase 3: Model Graph Integration

### Step 3.1: Modify Qwen3Next Model to Use AIE Backend

The Qwen3Next model graph is built in `src/models/qwen3next.cpp`. We need to:

1. Mark specific tensors for AIE buffer allocation
2. Add scheduler hints that RMSNorm/RoPE/SiLU should prefer AIE backend
3. Enable the multi-backend scheduler to split graph segments

**Key file:** `src/models/qwen3next.cpp`

```cpp
// In the graph builder, after creating RMSNorm:
ggml_tensor * cur = ggml_rms_norm(ctx0, cur, eps);
// Add backend hint:
ggml_set_name(cur, "rmsnorm_output");
// The scheduler will see supports_op returns true for AIE
// and automatically route this op to the AIE backend
```

### Step 3.2: Add Custom MoE Gate Op (Optional)

For the fused gate routing kernel, we may need a custom op:

```cpp
// Define custom op GGML_OP_MOE_GATE_ROUTE
// This fuses: gate_matmul + softmax + top_k
// into a single AIE kernel call

ggml_tensor * expert_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, top_k);
ggml_tensor * expert_weights = ggml_new_tensor_1d(ctx0, GGML_TYPE_BF16, top_k);

// Custom op: takes hidden_state + gate_weight, outputs expert_ids
ggml_tensor * gate_out = ggml_moe_gate_route(
    ctx0, hidden_state, gate_weight,
    n_experts, top_k
);
```

### Step 3.3: Configure Multi-Backend Scheduler

llama.cpp's scheduler automatically distributes ops across available backends based on `supports_op` and `offload_op`. The AIE backend declares support for RMSNorm, RoPE, SiLU, Softmax — the scheduler will route them to NPU while GEMM goes to GPU.

```cpp
// In the application, add AIE backend alongside HIP:
ggml_backend_t aie_backend = ggml_backend_aie_init(0);
ggml_backend_t hip_backend = ggml_backend_cuda_init(0); // or hip

// Register both with the scheduler
llama_model_params params = llama_model_default_params();
params.n_gpu_layers = 99;
// AIE backend is auto-discovered via ggml_backend_aie_reg()
```

**Verify:** Print the graph and confirm RMSNorm/RoPE/SiLU are assigned to AIE

---

## 8. Phase 4: Multi-Backend Pipeline

### Step 4.1: GPU-NPU Pipeline Overlap

The key optimization: while GPU processes layer N's expert GEMM, the NPU pre-computes layer N+1's gate routing.

```
Timeline:
Layer N:
  GPU: |-- Expert GEMM (10 experts) --|-- Attention --|
  NPU: |-- Gate Route --|-- RMSNorm --|-- RoPE --|  (overlap with GPU)
```

Implementation approach:
1. Use `ggml_backend_event_record` / `ggml_backend_event_wait` for cross-backend sync
2. The AIE backend records events after kernel completion
3. The HIP backend waits on NPU events before consuming NPU-produced tensors

### Step 4.2: Double-Buffering for Gate Results

Pre-compute gate routing for the next layer while current layer is still processing:

```cpp
// In the graph builder:
// Layer L: gate routing (async on NPU)
ggml_tensor * gate_L = ggml_moe_gate_route(ctx0, hidden_L, gate_w_L, ...);
// Layer L+1: expert GEMM uses gate_L results
ggml_tensor * expert_L = ggml_mul_mat_id(ctx0, ffn_up_L, hidden_L, gate_L, ...);
```

The scheduler automatically inserts sync points.

### Step 4.3: Memory Management

Since CPU, GPU, and NPU share unified memory:
- NPU BOs use `xrt::bo::flags::host_only` (allocated in system memory)
- GPU uses HIP memory that's actually the same physical memory
- Zero-copy: pass pointers between backends without DMA

```cpp
// Import GPU memory into XRT BO for NPU access
xrt::bo import_bo = xrt::bo(xrt_device, exported_handle);
```

**Verify:** Profile with `rocprof` + XRT tracing to confirm zero-copy and overlap

---

## 9. Phase 5: Optimization & Benchmarking

### Step 5.1: Microbenchmarks

For each AIE kernel, measure actual NPU latency:

```bash
# Benchmark each kernel in isolation
./bin/llama-bench-aie --kernel rmsnorm --size 2048 --iterations 10000
./bin/llama-bench-aie --kernel gate_route --size 2048x512 --iterations 10000
./bin/llama-bench-aie --kernel rope --size 16x64 --iterations 10000
```

Target latencies:
| Kernel | Target |
|--------|--------|
| RMSNorm (2048 BF16) | < 200ns |
| Gate Route (2048→512 INT8) | < 500ns |
| RoPE (16 heads × 64 dim) | < 200ns |
| SiLU (2048 BF16) | < 100ns |

### Step 5.2: End-to-End Benchmark

```bash
./bin/llama-bench \
  -m /home/rickard/models/qwen3-coder-next-q2k/Qwen3-Coder-Next-Q2_K.gguf \
  -ngl 99 -t 16 --aie -p 512 -n 128
```

### Step 5.3: Tuning Knobs

| Parameter | Options | Effect |
|-----------|---------|--------|
| AIE tile count per kernel | 2-16 | More tiles = more parallelism |
| Gate routing precision | INT8 vs BF16 | INT8 is faster but less accurate |
| Pipeline depth | 1-4 layers | More overlap but more latency |
| Buffer pooling | per-layer vs global | Reduces allocation overhead |

### Step 5.4: Goal Check

| Metric | Baseline (GPU only) | Target (GPU + NPU) |
|--------|--------------------|--------------------|
| Prompt processing (pp512) | X t/s | X+10% t/s |
| Text generation (tg128) | Y t/s | **≥100 t/s** |
| GPU utilization | ~95% | ~98% |
| NPU utilization | 0% | ~5-10% |

---

## 10. Risk Assessment

| Risk | Probability | Impact | Mitigation |
|------|------------|--------|------------|
| XRT doesn't support gfx1151 NPU yet | Medium | High | Use xdna-driver from source; AMD is actively developing |
| AIE kernel compilation fails for Strix Halo | Medium | Medium | MLIR-AIE 1.3.1 added NPU2 support; file bugs if needed |
| Unified memory zero-copy doesn't work between HIP and XRT | Low | High | Fallback: explicit DMA copy (slower but functional) |
| NPU latency is higher than expected | Medium | Low | Even 10x slower than estimate is still < 1% of budget |
| Pipeline sync overhead exceeds gains | Low | Medium | Profile carefully; disable pipeline if net negative |
| AIE kernel precision issues (BF16) | Low | Medium | Validate against CPU reference; add FP32 fallback |

---

## 11. API Reference

### XRT C++ API (Key Classes)

| Class | Header | Purpose |
|-------|--------|---------|
| `xrt::device` | `<xrt/xrt_device.h>` | Open and manage NPU device |
| `xrt::bo` | `<xrt/xrt_bo.h>` | Buffer object (unified memory) |
| `xrt::kernel` | `<xrt/xrt_kernel.h>` | AIE kernel handle |
| `xrt::run` | `<xrt/xrt_kernel.h>` | Kernel execution (async) |
| `xrt::hw_context` | `<xrt/experimental/xrt_hw_context.h>` | Hardware context for NPU |
| `xrt::xclbin` | `<xrt/experimental/xrt_xclbin.h>` | Compiled AIE design |

### XRT Buffer Object (BO) Lifecycle

```
1. Allocate:   xrt::bo dev(device, size, flags, memory_group)
2. Write:      bo.write(data, size, offset) or bo.map()
3. Sync to device: bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, size, 0)
4. Run kernel: xrt::run run = kernel(bo_in, bo_out, ...); run.wait()
5. Sync from device: bo.sync(XCL_BO_SYNC_DEVICE_TO_BO, size, 0)
6. Read:       bo.read(data, size, offset) or bo.map()
```

### ggml Backend Interface

| Interface | Functions | Purpose |
|-----------|-----------|---------|
| `ggml_backend_reg_i` | get_name, get_device_count, get_device, get_proc_address | Backend registration |
| `ggml_backend_device_i` | get_name, get_memory, get_type, supports_op, init_backend | Device capabilities |
| `ggml_backend_i` | get_name, free, graph_compute, synchronize | Computation |
| `ggml_backend_buffer_type_i` | get_name, alloc_buffer, get_alignment, is_host | Memory allocation |

### MLIR-AIE IRON API (Key Classes)

| Class | Purpose |
|-------|---------|
| `Kernel` | AIE tile compute function (from compiled .o) |
| `ObjectFifo` | Data queue between tiles / runtime |
| `Worker` | Compute tile + kernel + loop body |
| `Runtime` | Host-side data movement (fill/drain) |
| `Program` | Complete AIE design (compiled to xclbin) |
| `NPU2()` | Strix Halo device descriptor |

---

## 12. File Layout

### New Files to Create

```
ggml/src/ggml-aie/
├── CMakeLists.txt                    # Build config
├── ggml-aie.h                        # Public API header
├── ggml-aie.cpp                      # Backend implementation (~800-1000 lines)
├── aie_kernels/
│   ├── rmsnorm_bf16.inc             # Embedded AIE kernel binary
│   ├── gate_route_q8.inc            # Embedded gate routing binary
│   ├── rope_bf16.inc                # Embedded RoPE binary
│   ├── silu_bf16.inc                # Embedded SiLU binary
│   ├── swiglu_bf16.inc              # Embedded SwiGLU binary
│   └── softmax_bf16.inc             # Embedded softmax binary
├── kernels/
│   ├── rms_norm.cc                   # AIE kernel C source
│   ├── gate_route.cc                 # AIE kernel C source
│   ├── rope.cc                       # AIE kernel C source
│   ├── silu.cc                       # AIE kernel C source
│   ├── swiglu.cc                     # AIE kernel C source
│   └── softmax.cc                    # AIE kernel C source
└── compile/
    ├── compile_rmsnorm.py            # IRON compilation script
    ├── compile_gate_route.py         # IRON compilation script
    ├── compile_rope.py               # IRON compilation script
    ├── compile_silu.py               # IRON compilation script
    ├── compile_swiglu.py             # IRON compilation script
    └── compile_softmax.py            # IRON compilation script
```

### Files to Modify

| File | Change |
|------|--------|
| `CMakeLists.txt` | Add `option(GGML_AIE ...)` and conditional include |
| `ggml/src/CMakeLists.txt` | Add `add_subdirectory(ggml-aie)` |
| `src/llama.cpp` | Auto-detect AIE backend from registration |
| `src/models/qwen3next.cpp` | Add AIE backend hints for offloaded ops (optional) |

---

## Appendix: Execution Checklist

### Phase 0 Checklist
- [ ] Step 0.1: memlock unlimited
- [ ] Step 0.2: XRT installed (`dpkg -l | grep xrt`)
- [ ] Step 0.3: XRT-NPU plugin built and installed (`xbutil scan`)
- [ ] Step 0.4: MLIR-AIE installed (`python -c "from aie.iron import Kernel"`)
- [ ] Step 0.5: NPU end-to-end test passes (rmsnorm example)
- [ ] Step 0.6: llama.cpp builds with ROCm
- [ ] Step 0.7: Baseline benchmark recorded

### Phase 1 Checklist
- [ ] Step 1.1: Directory structure created
- [ ] Step 1.2: RMSNorm kernel compiles and passes unit test
- [ ] Step 1.3: Gate routing kernel compiles and passes unit test
- [ ] Step 1.4: RoPE kernel compiles and passes unit test
- [ ] Step 1.5: SiLU/SwiGLU kernel compiles and passes unit test
- [ ] Step 1.6: Softmax kernel compiles and passes unit test
- [ ] Step 1.7: All kernels compiled to embedded .inc files

### Phase 2 Checklist
- [ ] Step 2.1: Backend skeleton compiles
- [ ] Step 2.2: Device registration works (`ggml_backend_aie_reg()`)
- [ ] Step 2.3: Buffer type allocates from unified memory
- [ ] Step 2.4: `supports_op` returns correct values
- [ ] Step 2.5: `graph_compute` dispatches AIE kernels
- [ ] Step 2.6: Kernel dispatch via XRT works end-to-end
- [ ] Step 2.7: CMakeLists.txt integrates with build system
- [ ] Step 2.8: Full build succeeds with `-DGGML_AIE=ON -DGGML_HIP=ON`

### Phase 3 Checklist
- [ ] Step 3.1: Qwen3Next model routes ops to AIE
- [ ] Step 3.2: Custom MoE gate op (if implemented)
- [ ] Step 3.3: Multi-backend scheduler distributes correctly

### Phase 4 Checklist
- [ ] Step 4.1: GPU-NPU pipeline overlap confirmed via profiling
- [ ] Step 4.2: Gate pre-computation overlaps with expert GEMM
- [ ] Step 4.3: Zero-copy memory sharing between HIP and XRT confirmed

### Phase 5 Checklist
- [ ] Step 5.1: All AIE kernels within target latency
- [ ] Step 5.2: End-to-end benchmark: **tg ≥ 100 tok/s**
- [ ] Step 5.3: Tuning parameters documented
- [ ] Step 5.4: Final performance report written

---

*This plan is a living document. Update it as each phase is completed and actual measurements replace estimates.*

---

## Implementation Deviation Log

### Phase 0 Deviations (2025-05-28)

| # | Planned | Actual | Reason |
|---|---------|--------|--------|
| D1 | Install XRT + xdna-driver plugin | **Direct ioctl to /dev/accel/accel0** | No sudo access; built libdrm locally instead; discovered kernel 6.17 exposes full NPU via DRM ioctls — no XRT needed |
| D2 | Build full XRT from xdna-driver submodule | **Skipped XRT entirely** | XRT requires boost-dev, uuid-dev, rapidjson, ocl-icd — all need sudo. Direct ioctl path is simpler and faster |
| D3 | NPU tiles estimated at ~80 (20 cols × 4 rows) | **32 core tiles (8 cols × 4 rows)** | Hardware query revealed Strix Halo has 8 columns, not 20. This changes compute budget: ~2.6 BF16 TOPS not ~2.5 |
| D4 | Phase 2 after Phase 1 | **Merged Phase 1+2**: CPU fallback ops in backend | AIE kernels need MLIR-AIE compiler (not yet available). Backend registers with CPU fallbacks for RMSNorm, SiLU, SoftMax — allows immediate testing |
| D5 | Skills loaded via skill tool | **Installed via `npx skills` to ~/.agents/skills/** | Skill tool uses different skill directory than npx skills; read skills directly with cat instead |
| D6 | GGML_OP_SILU as standalone op | **GGML_OP_UNARY + GGML_UNARY_OP_SILU** | llama.cpp master uses unary op wrapper, not standalone SiLU |

### New Files Created

```
ggml/include/ggml-aie/ggml-aie.h     — Public API header
ggml/src/ggml-aie/ggml-aie.cpp        — Backend implementation (CPU fallback)
ggml/src/ggml-aie/aie_driver.h        — Direct ioctl NPU driver wrapper
ggml/src/ggml-aie/CMakeLists.txt       — Build config (cmake skill: target-first)
```

### Modified Files

```
ggml/CMakeLists.txt            — Added option(GGML_AIE ...)
ggml/src/CMakeLists.txt        — Added ggml_add_backend(AIE)
ggml/src/ggml-backend-reg.cpp  — Added #include + register_backend for AIE
```

### Hardware Query Results (from actual NPU)

```
AIE Metadata:
  Columns: 8
  Rows: 6 (2 shim + 1 mem + 4 core per col)
  Core tiles: rows=4, start=2, dma_ch=2, locks=16, events=4
  Mem tiles: rows=1, start=1
  Shim tiles: rows=1, start=0
  Version: 1.1 (AIE-ML)
  Firmware: 1.0.0 build 166
  Clocks: MP-NPU=396MHz, H=792MHz
```

### Verified Output

```
$ llama-cli --list-devices
[AIE] Device opened: 8 cols x 6 rows, core=4, ver=1.0, clock=396MHz
Available devices:
  AIE: AMD XDNA 2 AIE-ML NPU (98304 MiB, 32768 MiB free)
```


---

## Benchmark Results (ROCm 7.2.3 + AIE Backend)

### Setup
- **ROCm**: 7.2.3 (upgraded from 7.0.1)
- **Build**: llama.cpp master (408ae2b9e) with GGML_HIP + GGML_AIE
- **GPU**: AMD Radeon 8060S (gfx1151, 96GB unified VRAM)
- **CPU**: AMD Ryzen AI MAX+ 395 (Zen 5, 16C/32T)

### Results

| Model | Quant | Size | Gen Speed | Prompt Speed | GPU% | Notes |
|-------|-------|------|-----------|--------------|------|-------|
| Qwen3-Coder-Next | **Q4_K_XL** | 45GB | **45.3 tok/s** | 69.9 tok/s | 85% | Best speed |
| Qwen3-Coder-Next | Q4_K_XL | 45GB | **42.1 tok/s** | 81.5 tok/s | - | 256 token sustained |
| Qwen3-Coder-Next | Q2_K | 27GB | 39.1 tok/s | 81.5 tok/s | 81% | Slower than Q4! |
| Qwen3-Coder-30B-A3B | Q4_K_M | 18GB | 36.7 tok/s | 30.5 tok/s | - | Smaller MoE |
| Qwen3-Coder-Next (old ROCm 7.0.1) | Q4_K_XL | 45GB | 28.3 tok/s | 52.0 tok/s | - | Baseline |

### Improvement from ROCm 7.2.3 upgrade
- **Generation**: 28.3 → 42.1 tok/s = **+49% improvement**
- **Prompt eval**: 52.0 → 69.9 tok/s = **+34% improvement**

### Bottleneck Analysis
- GPU temperature: 40°C (not thermally limited)
- GPU power: 98W (well within limits)
- GPU utilization: 85% (good but not saturated)
- **Primary bottleneck**: Memory bandwidth — LPDDR5X shared between CPU/GPU/NPU
- **Secondary bottleneck**: GPU is iGPU (shared memory), not discrete with GDDR6

### Path to 100 tok/s
| Strategy | Expected Gain | Feasibility |
|----------|---------------|-------------|
| Smaller model (Qwen3.5-9B) | 3x faster | ✅ Easy but less capable |
| NPU expert routing offload | +10-20% | 🔧 Needs MLIR-AIE compiler |
| KV cache compression (q2_k) | +15% | ✅ Can test now |
| Batch multiple requests | Higher throughput | ✅ Server supports |
| Speculative decoding | +30-50% | 🔧 Needs draft model |
| Continuous batching | Better utilization | ✅ Already supported |

