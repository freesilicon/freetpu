/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Multi-expert MoE loop: control header and host-side validation (C11 / C++17).
 *
 * The host writes one moe_loop_header at a fixed 64-byte aligned tail offset in
 * the input buffer before each launch. moe_loop_plan() defines which passes a
 * header runs. No device program reads the header yet; see
 * docs/isa-gemm/moe_loop.md.
 */
#ifndef FREETILE_MOE_LOOP_H_
#define FREETILE_MOE_LOOP_H_

#include <stdint.h>

#define MOE_LOOP_VERSION 1u
#define MOE_MAX_PASSES   64u
#define MOE_LOOP_ALIGN   64u

/* All fields little-endian. */
struct moe_loop_header {
  uint32_t version;                       /* MOE_LOOP_VERSION */
  uint32_t pass_count;                    /* 0..MOE_MAX_PASSES */
  uint32_t input_stride;                  /* bytes per pass; 0 = same input every pass */
  uint32_t output_stride;                 /* bytes per pass */
  uint64_t weight_offset[MOE_MAX_PASSES]; /* bytes from start of weight buffer, 64B-aligned */
};

/* Fixed when the program is built. Pass sizes are the DMA sizes of the GEMM. */
struct moe_loop_layout {
  uint64_t header_offset; /* in the input buffer; pass inputs must end before it */
  uint64_t input_bytes;   /* read per pass */
  uint64_t weight_bytes;  /* read per pass */
  uint64_t output_bytes;  /* written per pass */
  uint64_t weight_buffer_bytes;
  uint64_t output_buffer_bytes;
};

struct moe_loop_pass {
  uint64_t input_offset;
  uint64_t weight_offset;
  uint64_t output_offset;
};

/* True if `count` ranges of `bytes`, `stride` apart, fit in `capacity`. */
static inline int moe_loop_fits(uint32_t count, uint32_t stride, uint64_t bytes, uint64_t capacity) {
  return bytes != 0u && bytes <= capacity &&
         (uint64_t)(count - 1u) * stride <= capacity - bytes;
}

/*
 * Writes the passes `h` runs to `passes` and returns their number. Any invalid
 * field rejects the whole header: the result is 0 and `passes` is untouched.
 */
static inline uint32_t moe_loop_plan(const struct moe_loop_header* h,
                                     const struct moe_loop_layout* l,
                                     struct moe_loop_pass passes[MOE_MAX_PASSES]) {
  uint32_t i;
  if (h->version != MOE_LOOP_VERSION || h->pass_count == 0u || h->pass_count > MOE_MAX_PASSES ||
      l->header_offset % MOE_LOOP_ALIGN != 0u ||
      !moe_loop_fits(h->pass_count, h->input_stride, l->input_bytes, l->header_offset) ||
      !moe_loop_fits(h->pass_count, h->output_stride, l->output_bytes, l->output_buffer_bytes)) {
    return 0u;
  }
  for (i = 0u; i < h->pass_count; ++i) {
    if (h->weight_offset[i] % MOE_LOOP_ALIGN != 0u || l->weight_bytes == 0u ||
        l->weight_bytes > l->weight_buffer_bytes ||
        h->weight_offset[i] > l->weight_buffer_bytes - l->weight_bytes) {
      return 0u;
    }
  }
  for (i = 0u; i < h->pass_count; ++i) {
    passes[i].input_offset = (uint64_t)i * h->input_stride;
    passes[i].weight_offset = h->weight_offset[i];
    passes[i].output_offset = (uint64_t)i * h->output_stride;
  }
  return h->pass_count;
}

#endif /* FREETILE_MOE_LOOP_H_ */
