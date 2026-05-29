#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef GGML_BACKEND_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#        ifdef GGML_BACKEND_BUILD
#            define GGML_BACKEND_API __declspec(dllexport) extern
#        else
#            define GGML_BACKEND_API __declspec(dllimport) extern
#        endif
#    else
#        define GGML_BACKEND_API __attribute__ ((visibility ("default"))) extern
#    endif
#else
#    define GGML_BACKEND_API extern
#endif

#ifdef  __cplusplus
extern "C" {
#endif

// Backend registration (required by ggml backend loader)
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_aie_reg(void);

// Convenience: initialize AIE backend for a given device index
GGML_BACKEND_API ggml_backend_t ggml_backend_aie_init(int device);

// Check if a backend is the AIE backend
GGML_BACKEND_API bool ggml_backend_is_aie(ggml_backend_t backend);

// Get the number of AIE devices available
GGML_BACKEND_API int ggml_backend_aie_get_device_count(void);

// Query AIE hardware metadata (returns 0 on success)
GGML_BACKEND_API int ggml_backend_aie_get_metadata(
    int device,
    uint32_t * cols,
    uint32_t * rows,
    uint32_t * col_size,
    uint32_t * core_rows,
    uint32_t * clock_mhz);

#ifdef __cplusplus
}
#endif
