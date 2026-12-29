// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <stddef.h>
#include <stdint.h>
#include <string.h>

struct request_header {
  uint32_t magic, function_id, length, request_id;
  uint64_t timestamp;
};

struct response_header {
  uint32_t magic;
  int32_t status;
  uint32_t length, request_id;
  uint64_t timestamp;
};

_Static_assert(sizeof(struct request_header) == 24, "invalid request layout");
_Static_assert(sizeof(struct response_header) == 24, "invalid response layout");

static int valid(const void *request, void *out, size_t slot,
                 struct request_header *header) {
  if (slot <= sizeof(*header) ||
      (uintptr_t)request % _Alignof(struct request_header) ||
      (uintptr_t)out % _Alignof(struct response_header))
    return 0;
  memcpy(header, request, sizeof(*header));
  return header->magic == UINT32_C(0x43555152) && header->length == 1;
}

static void answer(void *out, const struct request_header *request,
                   int32_t status, uint32_t length, uint32_t id, uint8_t bit) {
  struct response_header response = {UINT32_C(0x43555153), status, length, id,
                                     request->timestamp};
  memcpy(out, &response, sizeof(response));
  if (length == 1)
    ((uint8_t *)out)[sizeof(response)] = bit;
}

/* The parity of four packed syndrome bits, as one bit. */
void parity(const void *request, void *out, size_t slot) {
  struct request_header header;
  if (!valid(request, out, slot, &header))
    return;
  const uint8_t bits = ((const uint8_t *)request)[sizeof(header)];
  const uint8_t value = (bits ^ (bits >> 1) ^ (bits >> 2) ^ (bits >> 3)) & 1;
  answer(out, &header, 0, 1, header.request_id, value);
}

/* Exercise status, correlation, missing responses and out-of-bounds lengths. */
void wire_sequence(const void *request, void *out, size_t slot) {
  struct request_header header;
  if (slot != sizeof(header) + 1 || !valid(request, out, slot, &header))
    return;
  const uint8_t bits = ((const uint8_t *)request)[sizeof(header)];
  switch (bits) {
  case 0:
    answer(out, &header, -3, 0, header.request_id, 0);
    return;
  case 1:
    answer(out, &header, 0, 1, header.request_id + 1, 0);
    return;
  case 2:
    return;
  case 3:
    answer(out, &header, 0, UINT32_MAX, header.request_id, 0);
    return;
  default:
    answer(out, &header, 0, 1, header.request_id, header.request_id & 1);
  }
}
