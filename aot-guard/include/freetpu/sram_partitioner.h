/*
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef FREETPU_SRAM_PARTITIONER_H
#define FREETPU_SRAM_PARTITIONER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Default EdgeTPU on-chip SRAM working-set budget (4 MiB strict ceiling). */
#define FTPU_DEFAULT_SRAM_BUDGET_BYTES (4ULL * 1024ULL * 1024ULL)

/** Maximum supported tensor rank. */
#define FTPU_MAX_TENSOR_DIMS 8U

/**
 * Status codes returned by sram_partitioner functions.
 */
typedef enum ftpu_sram_status {
    FTPU_SRAM_OK = 0,
    FTPU_SRAM_ERR_INVALID_ARG = -1,
    FTPU_SRAM_ERR_OVERFLOW = -2,
    FTPU_SRAM_ERR_BUFFER_TOO_SMALL = -3
} ftpu_sram_status_t;

/**
 * Supported tensor element data types.
 */
typedef enum ftpu_dtype {
    FTPU_DTYPE_UINT8 = 0,
    FTPU_DTYPE_INT8 = 1,
    FTPU_DTYPE_BOOL = 2,
    FTPU_DTYPE_INT16 = 3,
    FTPU_DTYPE_FP16 = 4,
    FTPU_DTYPE_BF16 = 5,
    FTPU_DTYPE_INT32 = 6,
    FTPU_DTYPE_FP32 = 7,
    FTPU_DTYPE_INT64 = 8,
    FTPU_DTYPE_FP64 = 9
} ftpu_dtype_t;

/**
 * High-level operator classes used for tail cascade detection and routing.
 */
typedef enum ftpu_op_kind {
    FTPU_OP_GENERIC = 0,
    FTPU_OP_QUANTIZE = 1,
    FTPU_OP_DEQUANTIZE = 2,
    FTPU_OP_CONCATENATION = 3,
    FTPU_OP_LOGISTIC = 4,
    FTPU_OP_RESHAPE = 5,
    FTPU_OP_DETECTION_POSTPROCESS = 6
} ftpu_op_kind_t;

/**
 * Target execution backend selected by the partitioner.
 */
typedef enum ftpu_target_backend {
    FTPU_TARGET_EDGETPU = 0,
    FTPU_TARGET_CPU_SME2 = 1,
    FTPU_TARGET_CPU_NEON = 2
} ftpu_target_backend_t;

/**
 * Reason why EdgeTPU delegation was cut at a partition boundary.
 */
typedef enum ftpu_cut_reason {
    FTPU_CUT_NONE = 0,
    FTPU_CUT_SRAM_EXCEEDED = 1,
    FTPU_CUT_TAIL_CASCADE_BEFORE_SRAM = 2,
    FTPU_CUT_UNSUPPORTED_OP = 3
} ftpu_cut_reason_t;

/**
 * Tensor shape and element type descriptor.
 */
typedef struct ftpu_tensor_desc {
    uint32_t rank;
    uint64_t dims[FTPU_MAX_TENSOR_DIMS];
    ftpu_dtype_t dtype;
} ftpu_tensor_desc_t;

/**
 * Operator descriptor in topological execution order.
 */
typedef struct ftpu_op_desc {
    uint32_t op_index;
    ftpu_op_kind_t kind;
    bool hal_supported;
    const ftpu_tensor_desc_t *inputs;
    size_t num_inputs;
    const ftpu_tensor_desc_t *outputs;
    size_t num_outputs;
} ftpu_op_desc_t;

/**
 * Partitioner configuration.
 */
typedef struct ftpu_partition_config {
    /** Strict upper bound (< sram_budget_bytes). 0 selects 4 MiB default. */
    uint64_t sram_budget_bytes;
    /** True on ARM64 targets with SME2; otherwise routes CPU ops to NEON. */
    bool has_sme2;
    /** Peel wide CONCATENATION/LOGISTIC cascades immediately preceding an
     *  SRAM-exceeding tail op so the entire tail executes on CPU. */
    bool peel_tail_cascades;
} ftpu_partition_config_t;

/**
 * Partition plan summarizing the EdgeTPU prefix and CPU tail split.
 */
typedef struct ftpu_partition_plan {
    uint32_t total_ops;
    uint32_t edgetpu_start_op;
    uint32_t edgetpu_end_op_exclusive;
    uint32_t delegated_op_count;
    uint32_t tail_start_op;
    ftpu_target_backend_t tail_backend;
    uint32_t trigger_op_index;
    uint64_t trigger_op_bytes;
    uint64_t peak_delegated_working_set_bytes;
    uint64_t effective_budget_bytes;
    ftpu_cut_reason_t reason;
} ftpu_partition_plan_t;

/**
 * Returns byte width for dtype, or 0 for unknown dtype.
 */
size_t ftpu_dtype_byte_width(ftpu_dtype_t dtype);

/**
 * Returns a human-readable backend string ("EdgeTPU", "CPU/SME2", "CPU/NEON").
 */
const char *ftpu_target_backend_name(ftpu_target_backend_t backend);

/**
 * Returns a human-readable status string.
 */
const char *ftpu_sram_status_str(ftpu_sram_status_t status);

/**
 * Builds the default partitioner config (4 MiB SRAM budget, peel_tail_cascades=true).
 */
ftpu_partition_config_t ftpu_partition_config_default(bool has_sme2);

/**
 * Computes tensor byte footprint with strict uint64_t overflow checks.
 * A rank-0 scalar has 1 element (dtype_byte_width bytes).
 */
ftpu_sram_status_t ftpu_tensor_byte_size(const ftpu_tensor_desc_t *tensor,
                                         uint64_t *out_bytes);

/**
 * Computes combined input+output working-set bytes and max single output tensor
 * bytes for an operator, failing closed on uint64_t overflow.
 */
ftpu_sram_status_t ftpu_op_working_set_bytes(const ftpu_op_desc_t *op,
                                             uint64_t *out_working_set_bytes,
                                             uint64_t *out_max_output_bytes);

/**
 * Partitions an operator sequence into a safe EdgeTPU prefix (each delegated
 * op strictly < sram_budget_bytes) and a CPU tail routed to CPU/SME2 or
 * CPU/NEON.
 *
 * If out_op_targets is non-NULL, out_op_targets_len must be >= num_ops and
 * receives per-op backend assignments.
 */
ftpu_sram_status_t ftpu_partition_graph(const ftpu_op_desc_t *ops,
                                        size_t num_ops,
                                        const ftpu_partition_config_t *config,
                                        ftpu_partition_plan_t *out_plan,
                                        ftpu_target_backend_t *out_op_targets,
                                        size_t out_op_targets_len);

#ifdef __cplusplus
}
#endif

#endif /* FREETPU_SRAM_PARTITIONER_H */
