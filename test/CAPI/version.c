// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: %cqp_capi_test | FileCheck %s

#include "cudaq-pulse-c/cudaq_pulse.h"

#include <assert.h>
#include <inttypes.h>
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

/* The installed archive smoke test compiles these against the public headers.
 * These record layouts and their enclosing offsets are fixed for the major. */
#define CHECK_LAYOUT(record, bytes)                                            \
  _Static_assert(sizeof(record) == bytes, #record " size");                    \
  _Static_assert(_Alignof(record) == 8, #record " alignment")
#define CHECK_OFFSET(record, field, bytes)                                     \
  _Static_assert(offsetof(record, field) == bytes, #record "." #field)

CHECK_LAYOUT(cqp_site_table, 144);
CHECK_OFFSET(cqp_site_table, size, 0);
CHECK_OFFSET(cqp_site_table, storage, 8);
CHECK_OFFSET(cqp_site_table, strings, 24);
CHECK_OFFSET(cqp_site_table, lines, 56);
CHECK_OFFSET(cqp_site_table, line_count, 64);
CHECK_OFFSET(cqp_site_table, rows, 72);
CHECK_OFFSET(cqp_site_table, row_count, 80);
CHECK_OFFSET(cqp_site_table, shifts, 88);
CHECK_OFFSET(cqp_site_table, shift_present, 112);
CHECK_OFFSET(cqp_site_table, operands, 120);
CHECK_OFFSET(cqp_site_tone_table, sites, 8);
CHECK_OFFSET(cqp_site_tone_table, tone_amounts, 152);

CHECK_LAYOUT(cqp_classical_call_stop, 112);
CHECK_OFFSET(cqp_classical_call_stop, size, 0);
CHECK_OFFSET(cqp_classical_call_stop, storage, 8);
CHECK_OFFSET(cqp_classical_call_stop, found, 24);
CHECK_OFFSET(cqp_classical_call_stop, index, 32);
CHECK_OFFSET(cqp_classical_call_stop, start_ns, 40);
CHECK_OFFSET(cqp_classical_call_stop, function, 48);
CHECK_OFFSET(cqp_classical_call_stop, input_types, 56);
CHECK_OFFSET(cqp_classical_call_stop, input_count, 64);
CHECK_OFFSET(cqp_classical_call_stop, result_types, 72);
CHECK_OFFSET(cqp_classical_call_stop, result_count, 80);
CHECK_OFFSET(cqp_classical_call_stop, input_values, 88);

CHECK_LAYOUT(cqp_classical_call_timing, 48);
CHECK_OFFSET(cqp_classical_call_timing, minimum_ns, 0);
CHECK_OFFSET(cqp_classical_call_timing, nominal_ns, 8);
CHECK_OFFSET(cqp_classical_call_timing, maximum_ns, 16);
CHECK_OFFSET(cqp_classical_call_timing, timeout_ns, 24);
CHECK_OFFSET(cqp_classical_call_timing, due_ns, 32);
CHECK_OFFSET(cqp_classical_call_timing, taken_ns, 40);
CHECK_OFFSET(cqp_classical_call_iq_stop, call, 8);
CHECK_OFFSET(cqp_classical_call_iq_stop, iq_inputs, 120);
CHECK_OFFSET(cqp_classical_call_iq_stop, iq_count, 128);
CHECK_OFFSET(cqp_classical_call_iq_stop, timing, 136);

CHECK_LAYOUT(cqp_gpu_runtime_info, 40);
CHECK_OFFSET(cqp_gpu_runtime_info, size, 0);
CHECK_OFFSET(cqp_gpu_runtime_info, problem, 8);
CHECK_OFFSET(cqp_gpu_runtime_info, device_count, 12);
CHECK_OFFSET(cqp_gpu_runtime_info, cudensitymat_version, 16);
CHECK_OFFSET(cqp_gpu_runtime_info, path, 24);
CHECK_OFFSET(cqp_gpu_runtime_info, cuda_major, 32);

#undef CHECK_OFFSET
#undef CHECK_LAYOUT

static void *check_thread(void *context) {
  const cqp_error *const *main_error = (const cqp_error *const *)context;
  const cqp_error *thread_error = cqp_last_error();
  assert(thread_error != *main_error);
  assert(thread_error->status == CQP_OK);
  return NULL;
}

int main(void) {
  uint32_t version = cqp_abi_version();
  assert(version >> 16 == CQP_ABI_MAJOR);
  assert((version & UINT32_C(0xffff)) == CQP_ABI_MINOR);
  printf("ABI: %" PRIu32 ".%" PRIu32 "\n", version >> 16,
         version & UINT32_C(0xffff));
  // CHECK: ABI: {{[0-9]+\.[0-9]+}}

  const char *stamp = cqp_build_stamp();
  assert(stamp != NULL);
  assert(strlen(stamp) == 16);
  printf("Build stamp: %s\n", stamp);
  // CHECK: Build stamp: {{[0-9a-f]{16}$}}

  const cqp_error *error = cqp_last_error();
  assert(error == cqp_last_error());
  assert(error->size == sizeof(*error));
  assert(error->status == CQP_OK);
  assert(error->code == CQP_CODE_NONE);
  assert(error->packed_word == -1);
  assert(error->message == NULL);
  assert(strcmp(cqp_error_code_name(CQP_CODE_WRONG_ARGUMENT),
                "wrong_argument") == 0);
  assert(cqp_error_code_name(UINT32_MAX) == NULL);

  pthread_t thread;
  assert(pthread_create(&thread, NULL, check_thread, &error) == 0);
  assert(pthread_join(thread, NULL) == 0);
  return 0;
}
