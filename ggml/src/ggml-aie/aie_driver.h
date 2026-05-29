// MIT License
// Copyright (c) 2025 llama.cpp contributors
// AMD XDNA NPU (AIE-ML) Direct Driver Interface
//
// This header provides direct access to the AMD XDNA 2 NPU via
// the kernel amdxdna ioctl interface (/dev/accel/accel0).
// No XRT dependency required.

#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>
#include <mutex>

#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <libdrm/drm.h>

// Use the kernel UAPI header from the xdna-driver source
// Fallback: use system kernel headers if available
#if __has_include("/home/rickard/xdna-driver/include/uapi/drm/amdxdna_accel.h")
#include "/home/rickard/xdna-driver/include/uapi/drm/amdxdna_accel.h"
#elif __has_include("/usr/src/linux-hwe-6.17-headers-6.17.0-29/include/uapi/drm/amdxdna_accel.h")
#include "/usr/src/linux-hwe-6.17-headers-6.17.0-29/include/uapi/drm/amdxdna_accel.h"
#else
#error "amdxdna_accel.h not found - need XDNA driver headers"
#endif

namespace aie {

// ============================================================
// NPU Device - represents one physical NPU (/dev/accel/accelN)
// ============================================================
struct npu_device {
    int fd = -1;                    // Device file descriptor
    uint32_t cols = 0;              // Number of AIE columns
    uint32_t rows = 0;              // Number of AIE rows
    uint32_t col_size = 0;          // Column size in bytes
    uint32_t core_rows = 0;         // Core tile rows per column
    uint32_t mem_rows = 0;          // Memory tile rows per column
    uint32_t shim_rows = 0;         // Shim tile rows per column
    uint32_t npu_clock_mhz = 0;    // NPU clock frequency
    uint32_t h_clock_mhz = 0;      // H-clock frequency
    uint32_t fw_major = 0;         // Firmware version
    uint32_t fw_minor = 0;
    uint32_t fw_patch = 0;

    bool open(int device_index = 0) {
        char path[64];
        snprintf(path, sizeof(path), "/dev/accel/accel%d", device_index);
        fd = ::open(path, O_RDWR);
        if (fd < 0) {
            fprintf(stderr, "[AIE] Failed to open %s: %s\n", path, strerror(errno));
            return false;
        }
        return query_metadata();
    }

    void close() {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }

    bool query_metadata() {
        // Query AIE metadata
        amdxdna_drm_query_aie_metadata meta = {};
        amdxdna_drm_get_info req = {
            .param = DRM_AMDXDNA_QUERY_AIE_METADATA,
            .buffer_size = sizeof(meta),
            .buffer = (uint64_t)(uintptr_t)&meta,
        };
        if (ioctl(fd, DRM_IOCTL_AMDXDNA_GET_INFO, &req) != 0) {
            fprintf(stderr, "[AIE] AIE metadata query failed: %s\n", strerror(errno));
            return false;
        }
        cols = meta.cols;
        rows = meta.rows;
        col_size = meta.col_size;
        core_rows = meta.core.row_count;
        mem_rows = meta.mem.row_count;
        shim_rows = meta.shim.row_count;

        // Query firmware version
        amdxdna_drm_query_firmware_version fw = {};
        amdxdna_drm_get_info fw_req = {
            .param = DRM_AMDXDNA_QUERY_FIRMWARE_VERSION,
            .buffer_size = sizeof(fw),
            .buffer = (uint64_t)(uintptr_t)&fw,
        };
        if (ioctl(fd, DRM_IOCTL_AMDXDNA_GET_INFO, &fw_req) == 0) {
            fw_major = fw.major;
            fw_minor = fw.minor;
            fw_patch = fw.patch;
        }

        // Query clocks
        amdxdna_drm_query_clock_metadata clk = {};
        amdxdna_drm_get_info clk_req = {};
        clk_req.param = DRM_AMDXDNA_QUERY_CLOCK_METADATA;
        clk_req.buffer_size = sizeof(clk);
        clk_req.buffer = (uint64_t)(uintptr_t)&clk;
        if (ioctl(fd, DRM_IOCTL_AMDXDNA_GET_INFO, &clk_req) == 0) {
            npu_clock_mhz = clk.mp_npu_clock.freq_mhz;
            h_clock_mhz = clk.h_clock.freq_mhz;
        }

        fprintf(stderr, "[AIE] Device opened: %u cols x %u rows, core=%u, ver=%u.%u, clock=%uMHz\n",
            cols, rows, core_rows, fw_major, fw_minor, npu_clock_mhz);
        return true;
    }

    // ============================================================
    // Buffer Object (BO) management
    // ============================================================
    struct buffer_object {
        int fd;                     // Device fd
        uint32_t handle = 0;        // DRM BO handle
        void * map_ptr = nullptr;   // mmap'd pointer
        uint64_t size = 0;          // Size in bytes
        uint64_t xdna_addr = 0;    // Device-side address

        buffer_object() = default;
        buffer_object(const buffer_object &) = delete;
        buffer_object & operator=(const buffer_object &) = delete;

        ~buffer_object() {
            destroy();
        }

        bool create(int dev_fd, uint64_t sz, uint32_t type = AMDXDNA_BO_SHMEM) {
            fd = dev_fd;
            size = sz;
            amdxdna_drm_create_bo req = {};
            req.flags = 0;
            req.vaddr = 0;
            req.size = sz;
            req.type = type;
            req.handle = 0;
            if (ioctl(fd, DRM_IOCTL_AMDXDNA_CREATE_BO, &req) != 0) {
                fprintf(stderr, "[AIE] BO create failed (size=%lu): %s\n",
                    (unsigned long)sz, strerror(errno));
                return false;
            }
            handle = req.handle;

            // Get BO info (map offset + device address)
            amdxdna_drm_get_bo_info info_req = {};
            info_req.handle = handle;
            if (ioctl(fd, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &info_req) != 0) {
                fprintf(stderr, "[AIE] BO get info failed: %s\n", strerror(errno));
                return false;
            }
            xdna_addr = info_req.xdna_addr;

            // mmap the BO into user space
            if (info_req.map_offset) {
                map_ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED,
                               fd, info_req.map_offset);
                if (map_ptr == MAP_FAILED) {
                    fprintf(stderr, "[AIE] BO mmap failed: %s\n", strerror(errno));
                    map_ptr = nullptr;
                    return false;
                }
            } else if (info_req.vaddr) {
                map_ptr = (void *)(uintptr_t)info_req.vaddr;
            }

            return true;
        }

        void destroy() {
            if (map_ptr && map_ptr != MAP_FAILED) {
                // munmap would be needed if we mmapped
                // For SHMEM BOs with vaddr, no munmap needed
            }
            if (handle && fd >= 0) {
                // DRM BO close via GEM close
                struct drm_gem_close close_req = {};
                close_req.handle = handle;
                ioctl(fd, DRM_IOCTL_GEM_CLOSE, &close_req);
                handle = 0;
            }
        }

        void * data() { return map_ptr; }
        const void * data() const { return map_ptr; }

        bool sync_to_device() {
            amdxdna_drm_sync_bo req = {};
            req.handle = handle;
            req.direction = SYNC_DIRECT_TO_DEVICE;
            req.size = size;
            return ioctl(fd, DRM_IOCTL_AMDXDNA_SYNC_BO, &req) == 0;
        }

        bool sync_from_device() {
            amdxdna_drm_sync_bo req = {};
            req.handle = handle;
            req.direction = SYNC_DIRECT_FROM_DEVICE;
            req.size = size;
            return ioctl(fd, DRM_IOCTL_AMDXDNA_SYNC_BO, &req) == 0;
        }
    };

    // ============================================================
    // Hardware Context (required for kernel execution)
    // ============================================================
    struct hw_context {
        int fd;
        uint32_t handle = 0;
        uint32_t syncobj = 0;

        hw_context() = default;

        bool create(int dev_fd, uint32_t num_tiles, uint32_t max_opc = 0) {
            fd = dev_fd;

            // Create QoS info
            amdxdna_qos_info qos = {};
            qos.priority = AMDXDNA_QOS_NORMAL_PRIORITY;

            amdxdna_drm_create_hwctx req = {};
            req.qos_p = (uint64_t)(uintptr_t)&qos;
            req.max_opc = max_opc;
            req.num_tiles = num_tiles;

            if (ioctl(fd, DRM_IOCTL_AMDXDNA_CREATE_HWCTX, &req) != 0) {
                fprintf(stderr, "[AIE] HW context create failed: %s\n", strerror(errno));
                return false;
            }
            handle = req.handle;
            syncobj = req.syncobj_handle;
            return true;
        }

        void destroy() {
            if (handle && fd >= 0) {
                amdxdna_drm_destroy_hwctx req = {};
                req.handle = handle;
                ioctl(fd, DRM_IOCTL_AMDXDNA_DESTROY_HWCTX, &req);
                handle = 0;
            }
        }

        ~hw_context() {
            destroy();
        }
    };

    // ============================================================
    // Helper: Create a SHMEM buffer (shared host/device memory)
    // ============================================================
    std::unique_ptr<buffer_object> alloc_buffer(uint64_t size) {
        auto bo = std::make_unique<buffer_object>();
        if (!bo->create(fd, size, AMDXDNA_BO_SHMEM)) {
            return nullptr;
        }
        return bo;
    }

    // ============================================================
    // Helper: Create hardware context for kernel execution
    // ============================================================
    std::unique_ptr<hw_context> create_context(uint32_t num_tiles = 32) {
        auto ctx = std::make_unique<hw_context>();
        if (!ctx->create(fd, num_tiles)) {
            return nullptr;
        }
        return ctx;
    }

    // ============================================================
    // Compute: Execute a command on the NPU
    // ============================================================
    bool exec_command(uint32_t hwctx, uint64_t cmd_handles,
                      uint32_t cmd_count = 1,
                      uint64_t * seq_out = nullptr) {
        amdxdna_drm_exec_cmd req = {};
        req.hwctx = hwctx;
        req.type = AMDXDNA_CMD_SUBMIT_EXEC_BUF;
        req.cmd_handles = cmd_handles;
        req.cmd_count = cmd_count;

        if (ioctl(fd, DRM_IOCTL_AMDXDNA_EXEC_CMD, &req) != 0) {
            fprintf(stderr, "[AIE] exec_cmd failed: %s\n", strerror(errno));
            return false;
        }

        if (seq_out) {
            *seq_out = req.seq;
        }
        return true;
    }

    bool wait_command(uint32_t hwctx, uint64_t seq, uint32_t timeout_ms = 5000) {
        amdxdna_drm_wait_cmd req = {};
        req.hwctx = hwctx;
        req.timeout = timeout_ms;
        req.seq = seq;
        return ioctl(fd, DRM_IOCTL_AMDXDNA_WAIT_CMD, &req) == 0;
    }
};

} // namespace aie
