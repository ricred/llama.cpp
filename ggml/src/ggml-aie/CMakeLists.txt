# ggml-aie: AMD XDNA 2 AIE-ML NPU backend for ggml
# Direct ioctl interface to /dev/accel/accel0 — no XRT dependency

cmake_minimum_required(VERSION 3.14)

find_package(PkgConfig REQUIRED)
pkg_check_modules(DRM REQUIRED IMPORTED_TARGET libdrm)

# The ggml_add_backend_library() function from the parent CMakeLists
# handles: add_library, link to ggml-base, GGML_BACKEND_DL, install.
# We just call it with our source files.
ggml_add_backend_library(ggml-aie
    ggml-aie.cpp
)

# Apply cmake skill: target-first, PRIVATE propagation
target_compile_features(ggml-aie PRIVATE cxx_std_17)

target_include_directories(ggml-aie PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${DRM_INCLUDE_DIRS}
)

target_link_libraries(ggml-aie PRIVATE
    PkgConfig::DRM
)
