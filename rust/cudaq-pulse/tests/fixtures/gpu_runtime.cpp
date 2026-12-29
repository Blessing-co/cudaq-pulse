// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cudm_runtime.h"

#ifdef MOCK_GPU_DEPENDENCY
extern "C" int cqp_mock_gpu_library_value() { return -73; }
extern "C" int cqp_mock_gpu_dependency_value() { return 19; }
#else
extern "C" int cqp_mock_gpu_library_value() { return 73; }

// These entry points let the loader inspect the ABI and reported device count.
int64_t cudm_runtime_version() { return 307; }
CudmStatus cudm_set_initial_state(const void *, int64_t, int64_t) {
  return CUDM_SUCCESS;
}
int64_t cudm_last_result_size() { return 0; }
CudmStatus cudm_last_result_copy(void *, int64_t) { return CUDM_SUCCESS; }
const char *cudm_last_error_message() { return nullptr; }

extern "C" int cudaGetDeviceCount(int *count) {
  *count = MOCK_GPU_COUNT;
  return MOCK_GPU_STATUS;
}

extern "C" const char *cudaGetErrorString(int) { return "mock CUDA failure"; }
#endif
