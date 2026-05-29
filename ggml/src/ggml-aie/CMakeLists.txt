# ggml-aie: AMD XDNA 2 AIE-ML NPU backend for ggml
# Direct ioctl interface to /dev/accel/accel0 — no XRT dependency
# Uses HIP for GPU↔CPU data transfer on unified memory

cmake_minimum_required(VERSION 3.14)

find_package(PkgConfig REQUIRED)
pkg_check_modules(DRM REQUIRED IMPORTED_TARGET libdrm)

# Find HIP for GPU memory access
if(NOT HIP_FOUND)
    find_package(HIP QUIET)
endif()

# The ggml_add_backend_library() function from the parent CMakeLists
# handles: add_library, link to ggml-base, GGML_BACKEND_DL, install.
# We just call it with our source files.
ggml_add_backend_library(ggml-aie
    ggml-aie.cpp
)

# Apply cmake skill: target-first, PRIVATE propagation
target_compile_features(ggml-aie PRIVATE cxx_std_17)
target_compile_definitions(ggml-aie PRIVATE __HIP_PLATFORM_AMD__)

target_include_directories(ggml-aie PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${DRM_INCLUDE_DIRS}
)

target_link_libraries(ggml-aie PRIVATE
    PkgConfig::DRM
)

# Link HIP for hipMemcpy on unified memory
if(HIP_FOUND)
    target_include_directories(ggml-aie PRIVATE ${HIP_INCLUDE_DIRS})
    target_link_libraries(ggml-aie PRIVATE hip::host)
else()
    # Fallback: find ROCm manually
    if(DEFINED ENV{ROCM_PATH})
        set(ROCM_PATH "$ENV{ROCM_PATH}")
    elseif(EXISTS "/opt/rocm")
        set(ROCM_PATH "/opt/rocm")
    endif()
    if(ROCM_PATH)
        target_include_directories(ggml-aie PRIVATE ${ROCM_PATH}/include)
        target_link_libraries(ggml-aie PRIVATE ${ROCM_PATH}/lib/libamdhip64.so)
    endif()
endif()
