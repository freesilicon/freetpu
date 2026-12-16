/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Clean-room hardware topology & register aperture constants for
 * Google Tensor G6 (malibu / santafe EdgeTPU + Aurora GXP DSP)
 * alongside Tensor G5 (buenos_a0 / laguna) baseline constants.
 *
 * Portable C11 / C++17 header (<stdint.h> only; no Linux UAPI dependency).
 */
#ifndef FREETPU_MALIBU_HW_DEFS_H_
#define FREETPU_MALIBU_HW_DEFS_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Tensor G5 (buenos_a0 / laguna) Baseline Constants
 * ========================================================================= */
#define FREETPU_BUENOS_SRAM_NARROW_BYTES    (768ULL * 1024ULL)
#define FREETPU_BUENOS_MAX_FREQ_MHZ         1286u
#define FREETPU_BUENOS_SWEETSPOT_MHZ        1114u
#define FREETPU_BUENOS_CREDIT_SIZE          16u
#define FREETPU_LAGUNA_GXP_CORE_COUNT       3u
#define FREETPU_LAGUNA_GXP_DMA_WINDOW_BASE  0x02000000ULL
#define FREETPU_LAGUNA_GXP_DMA_WINDOW_SIZE  0xEE000000ULL
#define FREETPU_LAGUNA_GXP_MAX_FREQ_MHZ     1066u

/* =========================================================================
 * Tensor G6 (malibu / santafe) EdgeTPU Topology
 * ========================================================================= */
#define FREETPU_MALIBU_TPU_TOP_BASE         0x36558000ULL
#define FREETPU_MALIBU_TPU_TOP_SIZE         0x003E9000ULL
#define FREETPU_MALIBU_TPU_LPCM_BASE        0x36009000ULL
#define FREETPU_MALIBU_TPU_LPCM_SIZE        0x0000D034ULL

/* Split mailbox MMIO regions (2 x 4 KiB each) */
#define FREETPU_MALIBU_TPU_KCI_MBOX_BASE    0x3650C000ULL
#define FREETPU_MALIBU_TPU_VII_MBOX_BASE    0x3650E000ULL
#define FREETPU_MALIBU_TPU_IIF_MBOX_BASE    0x36510000ULL
#define FREETPU_MALIBU_TPU_MBOX_SIZE        0x00002000ULL

/* Host & VFIO guest IOMMU stream-ID split */
#define FREETPU_MALIBU_TPU_HOST_SID_COUNT   5u
#define FREETPU_MALIBU_TPU_VFIO_MBOX_COUNT  3u

/* Shared 36-bit GCIP IOVA window (preserved across G5 -> G6) */
#define FREETPU_MALIBU_GCIP_DMA_BASE        0x84000000ULL
#define FREETPU_MALIBU_GCIP_DMA_SIZE        0xF7BF00000ULL

/* Empirical DVFS & on-chip SRAM residency parameters */
#define FREETPU_MALIBU_TPU_OPP_COUNT        16u
#define FREETPU_MALIBU_TPU_MAX_FREQ_MHZ     1286u
#define FREETPU_MALIBU_TPU_SWEETSPOT_MHZ    1114u
#define FREETPU_MALIBU_TPU_SRAM_KNEE_BYTES  (4ULL * 1024ULL * 1024ULL)
#define FREETPU_MALIBU_TPU_CREDIT_SIZE      16u

/* =========================================================================
 * Tensor G6 (malibu / google,gxp-mbu) Aurora GXP DSP Topology
 * ========================================================================= */
#define FREETPU_MALIBU_GXP_CORE_COUNT       2u
#define FREETPU_MALIBU_GXP_AUR_BASE         0x388A0000ULL
#define FREETPU_MALIBU_GXP_AUR_SIZE         0x00240000ULL
#define FREETPU_MALIBU_GXP_LPM_BASE         0x38000000ULL
#define FREETPU_MALIBU_GXP_LPM_SIZE         0x00040000ULL
#define FREETPU_MALIBU_GXP_SMMU_BASE        0x385BE000ULL
#define FREETPU_MALIBU_GXP_DMA_WINDOW_BASE  0x02000000ULL
#define FREETPU_MALIBU_GXP_DMA_WINDOW_SIZE  0xC0000000ULL /* 3.0 GiB */
#define FREETPU_MALIBU_GXP_DMA_WINDOW_END   \
  (FREETPU_MALIBU_GXP_DMA_WINDOW_BASE + FREETPU_MALIBU_GXP_DMA_WINDOW_SIZE)
#define FREETPU_MALIBU_GXP_MAX_FREQ_MHZ     1190u
#define FREETPU_MALIBU_GXP_OPP_COUNT        16u

/* Shared HW-IIF & GXP-TPU inter-IP mailbox tables */
#define FREETPU_MALIBU_IIF_WAIT_TABLE_BASE  0xA1360000ULL
#define FREETPU_MALIBU_IIF_SIG_TABLE_BASE   0xA1380000ULL
#define FREETPU_MALIBU_IIF_TABLE_SIZE       0x00020000ULL
#define FREETPU_MALIBU_GXP_TPU_MBX_OFFSET   0x0005C000ULL

/* =========================================================================
 * Tensor G6 Host CPU Cluster Constants (1x Prime + 4x Mid + 2x Eff)
 * ========================================================================= */
#define FREETPU_MALIBU_CPU_COUNT            7u
#define FREETPU_MALIBU_PERF_CPU_MASK        0x7Cu /* CPUs 2..6 */
#define FREETPU_MALIBU_SME2_THREAD_CAP      5u

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FREETPU_MALIBU_HW_DEFS_H_ */
