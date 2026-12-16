/*
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#include "freetpu/sram_partitioner.h"

#include <string.h>

size_t ftpu_dtype_byte_width(ftpu_dtype_t dtype)
{
    switch (dtype) {
    case FTPU_DTYPE_UINT8:
    case FTPU_DTYPE_INT8:
    case FTPU_DTYPE_BOOL:
        return 1U;
    case FTPU_DTYPE_INT16:
    case FTPU_DTYPE_FP16:
    case FTPU_DTYPE_BF16:
        return 2U;
    case FTPU_DTYPE_INT32:
    case FTPU_DTYPE_FP32:
        return 4U;
    case FTPU_DTYPE_INT64:
    case FTPU_DTYPE_FP64:
        return 8U;
    default:
        return 0U;
    }
}

const char *ftpu_target_backend_name(ftpu_target_backend_t backend)
{
    switch (backend) {
    case FTPU_TARGET_EDGETPU:
        return "EdgeTPU";
    case FTPU_TARGET_CPU_SME2:
        return "CPU/SME2";
    case FTPU_TARGET_CPU_NEON:
        return "CPU/NEON";
    default:
        return "UNKNOWN";
    }
}

const char *ftpu_sram_status_str(ftpu_sram_status_t status)
{
    switch (status) {
    case FTPU_SRAM_OK:
        return "OK";
    case FTPU_SRAM_ERR_INVALID_ARG:
        return "INVALID_ARG";
    case FTPU_SRAM_ERR_OVERFLOW:
        return "OVERFLOW";
    case FTPU_SRAM_ERR_BUFFER_TOO_SMALL:
        return "BUFFER_TOO_SMALL";
    default:
        return "UNKNOWN";
    }
}

ftpu_partition_config_t ftpu_partition_config_default(bool has_sme2)
{
    ftpu_partition_config_t cfg;
    cfg.sram_budget_bytes = FTPU_DEFAULT_SRAM_BUDGET_BYTES;
    cfg.has_sme2 = has_sme2;
    cfg.peel_tail_cascades = true;
    return cfg;
}

ftpu_sram_status_t ftpu_tensor_byte_size(const ftpu_tensor_desc_t *tensor,
                                         uint64_t *out_bytes)
{
    size_t width;
    uint64_t elements = 1U;
    uint32_t i;

    if (tensor == NULL || out_bytes == NULL) {
        return FTPU_SRAM_ERR_INVALID_ARG;
    }
    if (tensor->rank > FTPU_MAX_TENSOR_DIMS) {
        return FTPU_SRAM_ERR_INVALID_ARG;
    }

    width = ftpu_dtype_byte_width(tensor->dtype);
    if (width == 0U) {
        return FTPU_SRAM_ERR_INVALID_ARG;
    }

    for (i = 0U; i < tensor->rank; ++i) {
        uint64_t d = tensor->dims[i];
        if (d == 0U) {
            *out_bytes = 0U;
            return FTPU_SRAM_OK;
        }
        if (elements > UINT64_MAX / d) {
            return FTPU_SRAM_ERR_OVERFLOW;
        }
        elements *= d;
    }

    if (elements > UINT64_MAX / (uint64_t)width) {
        return FTPU_SRAM_ERR_OVERFLOW;
    }

    *out_bytes = elements * (uint64_t)width;
    return FTPU_SRAM_OK;
}

static ftpu_sram_status_t add_u64_checked(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a > UINT64_MAX - b) {
        return FTPU_SRAM_ERR_OVERFLOW;
    }
    *out = a + b;
    return FTPU_SRAM_OK;
}

ftpu_sram_status_t ftpu_op_working_set_bytes(const ftpu_op_desc_t *op,
                                             uint64_t *out_working_set_bytes,
                                             uint64_t *out_max_output_bytes)
{
    uint64_t total = 0U;
    uint64_t max_out = 0U;
    size_t i;
    ftpu_sram_status_t rc;

    if (op == NULL || out_working_set_bytes == NULL) {
        return FTPU_SRAM_ERR_INVALID_ARG;
    }
    if ((op->inputs == NULL && op->num_inputs > 0U) ||
        (op->outputs == NULL && op->num_outputs > 0U)) {
        return FTPU_SRAM_ERR_INVALID_ARG;
    }

    for (i = 0U; i < op->num_inputs; ++i) {
        uint64_t sz = 0U;
        rc = ftpu_tensor_byte_size(&op->inputs[i], &sz);
        if (rc != FTPU_SRAM_OK) {
            return rc;
        }
        rc = add_u64_checked(total, sz, &total);
        if (rc != FTPU_SRAM_OK) {
            return rc;
        }
    }

    for (i = 0U; i < op->num_outputs; ++i) {
        uint64_t sz = 0U;
        rc = ftpu_tensor_byte_size(&op->outputs[i], &sz);
        if (rc != FTPU_SRAM_OK) {
            return rc;
        }
        if (sz > max_out) {
            max_out = sz;
        }
        rc = add_u64_checked(total, sz, &total);
        if (rc != FTPU_SRAM_OK) {
            return rc;
        }
    }

    *out_working_set_bytes = total;
    if (out_max_output_bytes != NULL) {
        *out_max_output_bytes = max_out;
    }
    return FTPU_SRAM_OK;
}

static bool is_tail_cascade_op(ftpu_op_kind_t kind)
{
    return kind == FTPU_OP_CONCATENATION || kind == FTPU_OP_LOGISTIC;
}

ftpu_sram_status_t ftpu_partition_graph(const ftpu_op_desc_t *ops,
                                        size_t num_ops,
                                        const ftpu_partition_config_t *config,
                                        ftpu_partition_plan_t *out_plan,
                                        ftpu_target_backend_t *out_op_targets,
                                        size_t out_op_targets_len)
{
    ftpu_partition_config_t eff_cfg;
    ftpu_target_backend_t cpu_backend;
    ftpu_partition_plan_t plan;
    size_t i;
    size_t start_op = 0U;
    size_t cut_op = 0U;
    size_t trigger_op = SIZE_MAX;
    uint64_t trigger_bytes = 0U;
    uint64_t peak_delegated = 0U;
    uint64_t first_ws = 0U;
    bool in_leading_cpu = true;
    bool cut_found = false;
    ftpu_cut_reason_t cut_reason = FTPU_CUT_NONE;

    if (out_plan == NULL) {
        return FTPU_SRAM_ERR_INVALID_ARG;
    }
    if (ops == NULL && num_ops > 0U) {
        return FTPU_SRAM_ERR_INVALID_ARG;
    }
    if (num_ops > (size_t)UINT32_MAX) {
        return FTPU_SRAM_ERR_INVALID_ARG;
    }
    if (out_op_targets != NULL && out_op_targets_len < num_ops) {
        return FTPU_SRAM_ERR_BUFFER_TOO_SMALL;
    }

    if (config != NULL) {
        eff_cfg = *config;
        if (eff_cfg.sram_budget_bytes == 0U) {
            eff_cfg.sram_budget_bytes = FTPU_DEFAULT_SRAM_BUDGET_BYTES;
        }
    } else {
        eff_cfg = ftpu_partition_config_default(false);
    }

    cpu_backend =
        eff_cfg.has_sme2 ? FTPU_TARGET_CPU_SME2 : FTPU_TARGET_CPU_NEON;

    memset(&plan, 0, sizeof(plan));
    plan.total_ops = (uint32_t)num_ops;
    plan.tail_backend = cpu_backend;
    plan.trigger_op_index = UINT32_MAX;
    plan.effective_budget_bytes = eff_cfg.sram_budget_bytes;

    if (num_ops == 0U) {
        *out_plan = plan;
        return FTPU_SRAM_OK;
    }

    /*
     * Single-pass footprint validation + prefix partitioning: every op is
     * checked for uint64_t overflow (fail-closed) while computing start_op,
     * cut_op, trigger_op, and peak delegated working set in one scan.
     */
    for (i = 0U; i < num_ops; ++i) {
        uint64_t ws = 0U;
        ftpu_sram_status_t rc = ftpu_op_working_set_bytes(&ops[i], &ws, NULL);
        bool cpu_only;
        if (rc != FTPU_SRAM_OK) {
            return rc;
        }
        if (i == 0U) {
            first_ws = ws;
        }
        cpu_only = (!ops[i].hal_supported ||
                    ops[i].kind == FTPU_OP_DETECTION_POSTPROCESS);

        if (in_leading_cpu) {
            if (cpu_only) {
                start_op = i + 1U;
                cut_op = start_op;
                continue;
            }
            in_leading_cpu = false;
        }

        if (!cut_found) {
            if (cpu_only) {
                cut_reason = FTPU_CUT_UNSUPPORTED_OP;
                trigger_op = i;
                trigger_bytes = ws;
                cut_op = i;
                cut_found = true;
            } else if (ws >= eff_cfg.sram_budget_bytes) {
                /* Enforce strict < sram_budget_bytes working-set invariant. */
                cut_reason = FTPU_CUT_SRAM_EXCEEDED;
                trigger_op = i;
                trigger_bytes = ws;
                cut_op = i;
                cut_found = true;
            } else {
                cut_op = i + 1U;
                if (ws > peak_delegated) {
                    peak_delegated = ws;
                }
            }
        }
    }

    if (start_op == num_ops) {
        /* Every op in the graph is CPU-only: report an empty [0..0) prefix
         * and a full [0..num_ops) CPU tail rather than tail_start_op == num_ops. */
        start_op = 0U;
        cut_op = 0U;
        trigger_op = 0U;
        trigger_bytes = first_ws;
        peak_delegated = 0U;
        cut_reason = FTPU_CUT_UNSUPPORTED_OP;
    } else if (cut_reason == FTPU_CUT_SRAM_EXCEEDED &&
               eff_cfg.peel_tail_cascades) {
        /*
         * When an oversize FP32 tail op (e.g. [1, 19206, 90] DEQUANTIZE) exceeds
         * the SRAM budget, peel back any immediately preceding wide tail
         * CONCATENATION / LOGISTIC cascade into the CPU tail subgraph so the
         * EdgeTPU prefix terminates cleanly before the tail cascade.
         */
        size_t peeled = cut_op;
        while (peeled > start_op && is_tail_cascade_op(ops[peeled - 1U].kind)) {
            --peeled;
        }
        if (peeled < cut_op) {
            cut_op = peeled;
            cut_reason = FTPU_CUT_TAIL_CASCADE_BEFORE_SRAM;
            peak_delegated = 0U;
            for (i = start_op; i < cut_op; ++i) {
                uint64_t ws = 0U;
                (void)ftpu_op_working_set_bytes(&ops[i], &ws, NULL);
                if (ws > peak_delegated) {
                    peak_delegated = ws;
                }
            }
        }
    }

    if (out_op_targets != NULL) {
        for (i = 0U; i < num_ops; ++i) {
            if (i >= start_op && i < cut_op) {
                out_op_targets[i] = FTPU_TARGET_EDGETPU;
            } else {
                out_op_targets[i] = cpu_backend;
            }
        }
    }

    plan.edgetpu_start_op = (uint32_t)start_op;
    plan.edgetpu_end_op_exclusive = (uint32_t)cut_op;
    plan.delegated_op_count = (uint32_t)(cut_op - start_op);
    plan.tail_start_op = (uint32_t)cut_op;
    plan.tail_backend = cpu_backend;
    plan.trigger_op_index =
        (trigger_op == SIZE_MAX) ? UINT32_MAX : (uint32_t)trigger_op;
    plan.trigger_op_bytes = trigger_bytes;
    plan.peak_delegated_working_set_bytes = peak_delegated;
    plan.reason = cut_reason;

    *out_plan = plan;
    return FTPU_SRAM_OK;
}
