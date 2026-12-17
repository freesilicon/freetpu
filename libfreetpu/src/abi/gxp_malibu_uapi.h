/* SPDX-License-Identifier: GPL-2.0 WITH Linux-syscall-note */
/*
 * Clean-room UAPI Header for Tensor G6 (malibu) Aurora GXP DSP Driver (`gxp.ko`)
 * Device node: /dev/gxp (DT alias google,gxp-mbu, 2 DSP cores)
 *
 * Extends the shared GCIP / GXP wire contract (`gxp_laguna_uapi.h`) with
 * Malibu-specific topology bounds and compile-time struct-size invariants:
 *   - Physical DSP core count drops from 3 (laguna) to 2 (malibu: core0, core1).
 *   - GXP GCIP DMA window tightens from 0x02000000+0xEE000000 to
 *     0x02000000+0xC0000000 (3.0 GiB aperture ceiling 0xC2000000).
 *   - Peak GXP clock rises to 1190.4 MHz across 16 OPPs.
 *   - Direct-mode ioctls 4 (MAILBOX_RESPONSE) and 23 (MAILBOX_COMMAND) remain
 *     blocked (-EOPNOTSUPP) in MCU mode; Path B runs via GXP_MAILBOX_UCI_COMMAND
 *     and GXP_CREATE_IIF_FENCE / /dev/iif.
 */

#ifndef __GXP_MALIBU_UAPI_H__
#define __GXP_MALIBU_UAPI_H__

#include "gxp_laguna_uapi.h"
#include "malibu_hw_defs.h"

#if defined(__cplusplus)
#define GXP_MBU_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#define GXP_MBU_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

#define GXP_MALIBU_MAX_VD_CORES FREETPU_MALIBU_GXP_CORE_COUNT

/* Ioctl payload size invariants matching gxp.ko ABI */
GXP_MBU_STATIC_ASSERT(sizeof(struct gxp_map_ioctl) == 32u, "gxp_map_ioctl size");
GXP_MBU_STATIC_ASSERT(sizeof(struct gxp_sync_ioctl) == 24u, "gxp_sync_ioctl size");
GXP_MBU_STATIC_ASSERT(sizeof(struct gxp_mailbox_response_ioctl) == 24u, "gxp_mailbox_response_ioctl size");
GXP_MBU_STATIC_ASSERT(sizeof(struct gxp_specs_ioctl) == 16u, "gxp_specs_ioctl size");
GXP_MBU_STATIC_ASSERT(sizeof(struct gxp_virtual_device_ioctl) == 12u, "gxp_virtual_device_ioctl size");
GXP_MBU_STATIC_ASSERT(sizeof(struct gxp_tpu_mbx_queue_ioctl) == 16u, "gxp_tpu_mbx_queue_ioctl size");
GXP_MBU_STATIC_ASSERT(sizeof(struct gxp_map_dmabuf_ioctl) == 24u, "gxp_map_dmabuf_ioctl size");
GXP_MBU_STATIC_ASSERT(sizeof(struct gxp_mailbox_command_ioctl) == 48u, "gxp_mailbox_command_ioctl size");
GXP_MBU_STATIC_ASSERT(sizeof(struct gxp_acquire_wakelock_ioctl) == 20u, "gxp_acquire_wakelock_ioctl size");
GXP_MBU_STATIC_ASSERT(sizeof(struct gxp_interface_version_ioctl) == 68u, "gxp_interface_version_ioctl size");
GXP_MBU_STATIC_ASSERT(sizeof(struct gxp_mailbox_uci_command_ioctl) == 128u, "gxp_mailbox_uci_command_ioctl size");
GXP_MBU_STATIC_ASSERT(sizeof(struct gxp_create_iif_fence_ioctl) == 8u, "gxp_create_iif_fence_ioctl size");
GXP_MBU_STATIC_ASSERT(sizeof(struct gxp_fence_remaining_signalers_ioctl) == 36u, "gxp_fence_remaining_signalers_ioctl size");
GXP_MBU_STATIC_ASSERT(sizeof(struct gxp_uci_command) == 64u, "gxp_uci_command size");
GXP_MBU_STATIC_ASSERT(sizeof(struct gxp_uci_response) == 32u, "gxp_uci_response size");
GXP_MBU_STATIC_ASSERT(sizeof(struct gxp_uci_additional_info_root) == 64u, "gxp_uci_additional_info_root size");

#endif /* __GXP_MALIBU_UAPI_H__ */
