/*
 * libfreetpu - Clean-Room Bare-Metal Google Tensor EdgeTPU Runtime
 *
 * Public C11 / C++17 ABI header.
 * Designed for direct consumption by llama.cpp (ggml-freetpu) and standalone C/C++ tools.
 *
 * Transport:
 *   - Device node : /dev/edgetpu-soc (buenos.ko ioctl ABI 1.4, Litebuf VII)
 *   - Buffer heap : /dev/dma_heap/system + EDGETPU_MAP_DMABUF (36-bit IOVA)
 *   - Concurrency : Up to 16 in-flight VII credits (credit_size=16) over eventfd
 *   - Host testing: Set freetpu_config_t::mock_mode = 1 to run offline without /dev/edgetpu-soc
 */
#ifndef FREETPU_H_
#define FREETPU_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Version & Compile-Time Constants
 * ========================================================================= */

#define FREETPU_API_VERSION_MAJOR 0u
#define FREETPU_API_VERSION_MINOR 2u
#define FREETPU_API_VERSION_PATCH 2u

#define FREETPU_MAX_CREDITS       16u
#define FREETPU_MAX_GRAPH_IO      8u
#define FREETPU_QK8_0             32u
#define FREETPU_QK_K              256u
#define FREETPU_K_SCALE_SIZE      12u
#define FREETPU_QK4_NL            32u

/* =========================================================================
 * Status Codes
 * ========================================================================= */

typedef enum freetpu_status {
  FREETPU_OK              = 0,
  FREETPU_ERR_INVALID_ARG = -1,
  FREETPU_ERR_NO_MEMORY   = -2,
  FREETPU_ERR_DEVICE      = -3,
  FREETPU_ERR_IOCTL       = -4,
  FREETPU_ERR_TIMEOUT     = -5,
  FREETPU_ERR_BAD_DGC0    = -6,
  FREETPU_ERR_BUSY        = -7,
  FREETPU_ERR_NOT_FOUND   = -8,
  FREETPU_ERR_UNSUPPORTED = -9,
  FREETPU_ERR_FW_ERROR    = -10,
  FREETPU_ERR_OVERFLOW    = -11,
  FREETPU_ERR_IO          = -12
} freetpu_status_t;

/* Buffer allocation flags (bitmask) */
enum freetpu_buffer_flags {
  FREETPU_BUF_BIDIRECTIONAL = 0u,        /* Default read/write DMA buffer */
  FREETPU_BUF_TO_DEVICE     = (1u << 0), /* Hint: host -> TPU */
  FREETPU_BUF_FROM_DEVICE   = (1u << 1), /* Hint: TPU -> host */
  FREETPU_BUF_NO_POOL       = (1u << 2), /* Bypass slab/pool cache on alloc/free */
  FREETPU_BUF_ZERO_INIT     = (1u << 3)  /* Zero-fill buffer on allocation */
};

/* Fused GEMM activation enum (matches DarwiNN / TFLite FC activation codes + Mode-A 0x640 splines) */
enum freetpu_activation {
  FREETPU_ACT_NONE  = 0u,
  FREETPU_ACT_RELU  = 1u,
  FREETPU_ACT_RELU6 = 3u,
  FREETPU_ACT_SILU  = 4u, /* Mode-A zero-overhead (+0 B) 0x640 degree-4 Horner SiLU fusion */
  FREETPU_ACT_GELU  = 5u  /* Mode-A zero-overhead (+0 B) 0x640 degree-4 Horner GELU-tanh fusion */
};

/* Execution stats flags */
enum freetpu_stat_flags {
  FREETPU_STAT_FLAG_MOCK         = (1u << 0),
  FREETPU_STAT_FLAG_CACHE_HIT    = (1u << 1),
  FREETPU_STAT_FLAG_CPU_FALLBACK = (1u << 2),
  FREETPU_STAT_FLAG_EMITTER_USED = (1u << 3),
  FREETPU_STAT_FLAG_FREETILE     = (1u << 4)
};

/*
 * Supported GGUF quantized weight block formats.
 * Values 0 (Q8_0) and 1 (Q4_0) match legacy boolean `is_q4_0` fields for 100% ABI compatibility.
 */
typedef enum freetpu_quant_type {
  FREETPU_QUANT_Q8_0   = 0, /* 34 B /  32 weights (freetpu_block_q8_0_t) */
  FREETPU_QUANT_Q4_0   = 1, /* 18 B /  32 weights (freetpu_block_q4_0_t) */
  FREETPU_QUANT_Q4_K   = 2, /* 144 B / 256 weights (freetpu_block_q4_k_t) */
  FREETPU_QUANT_Q6_K   = 3, /* 210 B / 256 weights (freetpu_block_q6_k_t) */
  FREETPU_QUANT_IQ4_NL = 4, /* 18 B /  32 weights (freetpu_block_iq4_nl_t) */
  FREETPU_QUANT_IQ4_XS = 5  /* 136 B / 256 weights (freetpu_block_iq4_xs_t) */
} freetpu_quant_type_t;

/* Supported Google Tensor EdgeTPU / SoC targets */
typedef enum freetpu_target {
  FREETPU_TARGET_UNKNOWN   = 0,
  FREETPU_TARGET_BUENOS_A0 = 1, /* Google Tensor G5 (buenos_a0 / laguna) */
  FREETPU_TARGET_MALIBU    = 2  /* Google Tensor G6 (malibu / santafe) */
} freetpu_target_t;

/* Hardware & runtime capability flags populated by freetpu_query_device_info() */
enum freetpu_device_caps {
  FREETPU_CAP_MOCK            = (1u << 0),
  FREETPU_CAP_EDGETPU_SOC     = (1u << 1), /* /dev/edgetpu-soc reachable */
  FREETPU_CAP_GXP_DSP         = (1u << 2), /* /dev/gxp reachable */
  FREETPU_CAP_IIF             = (1u << 3), /* /dev/iif reachable */
  FREETPU_CAP_DMABUF_36BIT    = (1u << 4), /* /dev/dma_heap/system + 36-bit IOVA */
  FREETPU_CAP_DUAL_HEAVY_NANO = (1u << 5), /* Dual Heavy+Nano TPU topology (Malibu) */
  FREETPU_CAP_SPLIT_MAILBOXES = (1u << 6), /* Split KCI/VII/IIF + VFIO guest mailboxes */
  FREETPU_CAP_CPU_SME2        = (1u << 7)  /* Host CPU exposes ARMv9 SME2 */
};

/* =========================================================================
 * Opaque Handles & Public Structs
 * ========================================================================= */

typedef struct freetpu_context freetpu_context_t;
typedef struct freetpu_buffer  freetpu_buffer_t;
typedef struct freetpu_graph   freetpu_graph_t;

/* Opaque non-zero asynchronous execution handle (0 == invalid) */
typedef uint64_t freetpu_exec_handle_t;

/* ggml-compatible quantized weight block layouts */
#if defined(__GNUC__) || defined(__clang__)
typedef struct __attribute__((packed)) freetpu_block_q8_0 {
  uint16_t d;
  int8_t   qs[FREETPU_QK8_0];
} freetpu_block_q8_0_t;
typedef struct __attribute__((packed)) freetpu_block_q4_0 {
  uint16_t d;
  uint8_t  qs[FREETPU_QK8_0 / 2];
} freetpu_block_q4_0_t;
typedef struct __attribute__((packed)) freetpu_block_q4_k {
  uint16_t d;
  uint16_t dmin;
  uint8_t  scales[FREETPU_K_SCALE_SIZE];
  uint8_t  qs[FREETPU_QK_K / 2];
} freetpu_block_q4_k_t;
typedef struct __attribute__((packed)) freetpu_block_q6_k {
  uint8_t  ql[FREETPU_QK_K / 2];
  uint8_t  qh[FREETPU_QK_K / 4];
  int8_t   scales[FREETPU_QK_K / 16];
  uint16_t d;
} freetpu_block_q6_k_t;
typedef struct __attribute__((packed)) freetpu_block_iq4_nl {
  uint16_t d;
  uint8_t  qs[FREETPU_QK4_NL / 2];
} freetpu_block_iq4_nl_t;
typedef struct __attribute__((packed)) freetpu_block_iq4_xs {
  uint16_t d;
  uint16_t scales_h;
  uint8_t  scales_l[FREETPU_QK_K / 64];
  uint8_t  qs[FREETPU_QK_K / 2];
} freetpu_block_iq4_xs_t;
#else
#pragma pack(push, 1)
typedef struct freetpu_block_q8_0 {
  uint16_t d;
  int8_t   qs[FREETPU_QK8_0];
} freetpu_block_q8_0_t;
typedef struct freetpu_block_q4_0 {
  uint16_t d;
  uint8_t  qs[FREETPU_QK8_0 / 2];
} freetpu_block_q4_0_t;
typedef struct freetpu_block_q4_k {
  uint16_t d;
  uint16_t dmin;
  uint8_t  scales[FREETPU_K_SCALE_SIZE];
  uint8_t  qs[FREETPU_QK_K / 2];
} freetpu_block_q4_k_t;
typedef struct freetpu_block_q6_k {
  uint8_t  ql[FREETPU_QK_K / 2];
  uint8_t  qh[FREETPU_QK_K / 4];
  int8_t   scales[FREETPU_QK_K / 16];
  uint16_t d;
} freetpu_block_q6_k_t;
typedef struct freetpu_block_iq4_nl {
  uint16_t d;
  uint8_t  qs[FREETPU_QK4_NL / 2];
} freetpu_block_iq4_nl_t;
typedef struct freetpu_block_iq4_xs {
  uint16_t d;
  uint16_t scales_h;
  uint8_t  scales_l[FREETPU_QK_K / 64];
  uint8_t  qs[FREETPU_QK_K / 2];
} freetpu_block_iq4_xs_t;
#pragma pack(pop)
#endif

/* Context creation configuration (zero-initialized struct is valid and uses defaults) */
typedef struct freetpu_config {
  uint32_t    struct_size;           /* Optional: sizeof(freetpu_config_t) or 0 */
  int         mock_mode;             /* 1 = offline mock device (no /dev/edgetpu-soc required) */
  const char* device_path;           /* NULL -> "/dev/edgetpu-soc" */
  const char* dma_heap_path;         /* NULL -> "/dev/dma_heap/system" */
  uint32_t    max_inflight;          /* 0 -> default 16 (clamped to [1, FREETPU_MAX_CREDITS]) */
  uint32_t    graph_cache_capacity;  /* 0 -> default 256 cached registered graphs */
  uint32_t    buffer_pool_max_bytes; /* 0 -> default 64 MiB pooled DMA-BUF capacity */
  uint32_t    timeout_ms;            /* 0 -> default 5000 ms */
  uint8_t     core_power_state;      /* 0 -> derived from perf_mode or default */
  uint8_t     mem_power_state;       /* 0 -> derived from perf_mode or default */
  uint8_t     qos_class;             /* 0 -> derived from perf_mode or default */
  uint8_t     cluster_id;            /* 0 -> use .dgc0 cluster_id (default 0x02 on Tensor G5) */
  uint8_t     priority;              /* VII queue priority (default 0) */
  uint8_t     perf_mode;             /* 0 = default, 1..5 = DVFS perf tier (5 = max clocks) */
  uint8_t     reserved[2];
} freetpu_config_t;

/* Execution telemetry returned by invoke / wait / matmul */
typedef struct freetpu_invoke_stats {
  uint64_t hw_execution_us; /* Firmware-reported hardware execution time (us) */
  uint64_t wall_time_us;    /* Host monotonic round-trip time (us) */
  uint64_t seq;             /* VII mailbox sequence number */
  uint32_t model_handle;    /* Firmware graph handle (RegisterModelResponse) */
  uint16_t vii_resp_code;   /* VII response status code (0 = OK) */
  uint16_t flags;           /* Bitmask of enum freetpu_stat_flags */
  uint32_t tiles_dispatched;/* Number of hardware/mock tile dispatches (matmul) */
  uint32_t cache_hits;      /* Number of graph cache hits during operation */
} freetpu_invoke_stats_t;

/* Built-in microsecond stage profiler (enable via FREETPU_PROFILE=1 or freetpu_context_set_profile) */
typedef struct freetpu_profile_stats {
  uint64_t quant_us;                  /* Activation quantization + outlier peel + RMS shift */
  uint64_t hash_us;                   /* Weight tile hashing + cache lookup */
  uint64_t weight_pack_us;            /* Cold Q4_0/Q8_0/INT8 requant + ext[2] pack + upload */
  uint64_t dma_sync_us;               /* Input/output DMA-BUF write/read/sync time */
  uint64_t submit_us;                 /* Graph acquire + VII async command submit ioctl */
  uint64_t wait_us;                   /* Host wait/spin/poll for VII completion */
  uint64_t dequant_us;                /* Sat check + int8->f32 dequant/accum + outlier + act */
  uint64_t hw_us;                     /* Cumulative TPU firmware-reported execution_us */
  uint64_t total_wall_us;             /* Cumulative freetpu_gemm_matmul_* wall time */
  uint64_t calls;                     /* Number of matmul calls executed */
  uint64_t tiles_dispatched;          /* Total hardware/mock tiles dispatched */
  uint64_t horiz_fusions;             /* Horizontal multi-job weight-concat fusions */
  uint64_t horiz_jobs_saved;          /* VII tile launches eliminated by horizontal fusion */
  uint64_t sat_retries;               /* On-TPU saturation retries */
  uint64_t spin_hits;                 /* VII completions harvested during user-space spin */
  uint64_t poll_waits;                /* Kernel poll(resp_efd) sleeps */
  uint64_t pool_hits;                 /* Snapshot of buffer pool hits */
  uint64_t pool_misses;               /* Snapshot of buffer pool misses */
  uint64_t weight_cache_hits;         /* Snapshot of ext[2] weight tile cache hits */
  uint64_t weight_cache_misses;       /* Snapshot of ext[2] weight tile cache misses */
  uint64_t weight_cache_bytes;        /* Current resident ext[2] DMA-BUF bytes */
  uint64_t weight_cache_peak_bytes;   /* Peak resident ext[2] DMA-BUF bytes */
  uint64_t weight_cache_budget_bytes; /* Effective LMKD-safe ext[2] DMA-BUF byte cap */
  uint64_t weight_cache_evictions;    /* Cumulative weight cache LRU evictions */
  uint64_t swiglu_calls;              /* Number of freetpu_gemm_swiglu_* calls executed */
  uint64_t swiglu_chunks_chained;     /* Single-VII in-SRAM SwiGLU chunks dispatched */
  uint64_t swiglu_fallbacks;          /* SwiGLU calls routed via M7A batched fallback */
} freetpu_profile_stats_t;

/* Parsed .dgc0 container metadata */
typedef struct freetpu_dgc0_info {
  uint32_t num_inputs;
  uint32_t num_outputs;
  uint64_t input_sizes[FREETPU_MAX_GRAPH_IO];
  uint64_t output_sizes[FREETPU_MAX_GRAPH_IO];
  uint64_t dive_scratch_size;
  uint64_t ext_vm_ir_size;
  uint64_t ext_image_size;
  uint64_t ext_params_size;
  uint64_t compiler_cl;
  uint32_t model_handle;
  uint8_t  cluster_id;
  uint8_t  has_params;
  uint8_t  cache_hit;
  uint8_t  reserved;
} freetpu_dgc0_info_t;

/* Descriptor passed to a pluggable clean-room (M, K, N) .dgc0 GEMM emitter */
typedef struct freetpu_gemm_desc {
  uint32_t       m_dim;
  uint32_t       k_dim;
  uint32_t       n_dim;
  float          s_in;
  int32_t        zp_in;
  float          s_w;
  int32_t        zp_w;
  float          s_out;
  int32_t        zp_out;
  uint32_t       activation;          /* enum freetpu_activation */
  const int8_t*  weights_nk;          /* Optional [n_dim, k_dim] int8 weights */
  const int32_t* bias_n;              /* Optional [n_dim] int32 biases (NULL -> zeros) */
  const uint8_t* packed_params;       /* Optional pre-packed ext[2] bytes */
  size_t         packed_params_bytes; /* Byte size of packed_params */
  uint64_t       cache_key;           /* Optional non-zero key for persistent graph cache */
} freetpu_gemm_desc_t;

/*
 * Pluggable clean-room .dgc0 emitter callback for (M, K, N) GEMM tiles.
 *
 * Contract:
 *   - Writes a complete valid .dgc0 binary into `out_buf` (capacity `out_cap`)
 *     and stores the exact byte length in `*out_size`, returning FREETPU_OK.
 *   - If `out_buf == NULL` or `out_cap` is too small, stores the required byte
 *     size in `*out_size` and returns FREETPU_ERR_OVERFLOW (libfreetpu will resize
 *     its scratch buffer and retry once).
 *   - Return FREETPU_ERR_UNSUPPORTED if the emitter does not support this tile shape
 *     (libfreetpu will fall back to CPU reference if allowed).
 */
typedef freetpu_status_t (*freetpu_gemm_emitter_fn)(const freetpu_gemm_desc_t* desc,
                                          uint8_t*              out_buf,
                                          size_t                out_cap,
                                          size_t*               out_size,
                                          void*                 user_data);

/* =========================================================================
 * Context Lifecycle & Diagnostics
 * ========================================================================= */

/* Returns 1 if FreeTPU hardware (/dev/edgetpu-soc + /dev/dma_heap/system) can be opened, else 0. */
int         freetpu_is_available(void);

#define FREETPU_HAS_TARGET_INFO 1

/* Target hardware & live driver descriptor (set struct_size = sizeof(freetpu_device_info_t)) */
typedef struct freetpu_device_info {
  uint32_t         struct_size;
  freetpu_target_t target;
  uint32_t         caps_flags;            /* Bitmask of enum freetpu_device_caps */
  uint32_t         iface_major;           /* EdgeTPU driver interface major (0 if unavailable) */
  uint32_t         iface_minor;           /* EdgeTPU driver interface minor */
  uint32_t         fw_major;              /* EdgeTPU firmware major */
  uint32_t         fw_minor;              /* EdgeTPU firmware minor */
  uint32_t         fw_vii;                /* EdgeTPU VII protocol version */
  uint32_t         fw_kci;                /* EdgeTPU KCI protocol version */
  uint32_t         credit_size;           /* Concurrent VII credits */
  uint64_t         sram_budget_bytes;     /* On-chip SRAM residency knee / narrow floor */
  uint32_t         tpu_max_freq_mhz;      /* Peak EdgeTPU OPP (MHz) */
  uint32_t         tpu_sweetspot_mhz;     /* Peak sustained throughput OPP (MHz) */
  uint32_t         gxp_core_count;        /* Aurora GXP DSP core count */
  uint32_t         gxp_iface_major;       /* GXP driver interface major (0 if unprobed) */
  uint32_t         gxp_iface_minor;       /* GXP driver interface minor */
  uint32_t         gxp_max_freq_mhz;      /* Peak GXP OPP (MHz) */
  uint64_t         gxp_dma_window_bytes;  /* GXP GCIP DMA aperture size (bytes) */
  uint32_t         host_perf_cpu_mask;    /* Non-LITTLE CPU mask (e.g. 0x7C on 7-core G6) */
  uint32_t         host_sme_thread_cap;   /* Recommended SME2 worker thread cap */
  char             target_name[32];       /* Canonical target name ("buenos_a0", "malibu") */
  char             tpu_codename[32];      /* Hardware IP codename ("buenos", "santafe") */
  char             iface_build[64];       /* EdgeTPU driver build tag if probed */
} freetpu_device_info_t;

const char*      freetpu_target_name(freetpu_target_t target);
freetpu_target_t freetpu_detect_target(void);
freetpu_status_t freetpu_query_device_info(const freetpu_context_t* ctx,
                                           freetpu_device_info_t*   out_info);

freetpu_config_t freetpu_config_default(void);

freetpu_status_t freetpu_context_create(const freetpu_config_t* config, freetpu_context_t** out_ctx);
void        freetpu_context_destroy(freetpu_context_t* ctx);

const char* freetpu_status_string(freetpu_status_t status);
const char* freetpu_context_last_error(const freetpu_context_t* ctx);
uint32_t    freetpu_context_credit_size(const freetpu_context_t* ctx);
int         freetpu_context_is_mock(const freetpu_context_t* ctx);
freetpu_status_t freetpu_context_set_perf_mode(freetpu_context_t* ctx, uint32_t perf_mode);
freetpu_status_t freetpu_context_set_profile(freetpu_context_t* ctx, int enable);
freetpu_status_t freetpu_context_get_profile(const freetpu_context_t* ctx, freetpu_profile_stats_t* out_profile);
freetpu_status_t freetpu_context_reset_profile(freetpu_context_t* ctx);

/*
 * ext[2] weight-cache byte cap. 0 restores MemAvailable auto-size.
 * Environment (wins over this setter):
 *   FREETPU_WEIGHT_CACHE_MB — MiB cap (16..8192). 0 / non-numeric is ignored.
 *   FREETPU_CACHE_CAP — values <= 1048576 stay the ggml graph-entry count.
 *     Values above that are an explicit weight-cache byte cap (>= 1.5 GiB).
 * Explicit caps are clamped to leave MemAvailable headroom (512 MiB, or half
 * when MemAvailable is at most 1024 MiB), subject to a 1 MiB minimum cache floor.
 */
#define FREETPU_HAS_WEIGHT_CACHE_STATS 1
freetpu_status_t freetpu_context_set_weight_cache_cap(freetpu_context_t* ctx, uint64_t cap_bytes);

/* Hit/miss/eviction + repack telemetry for the ext[2] weight cache. */
typedef struct freetpu_weight_cache_stats {
  uint64_t hits;
  uint64_t misses;
  uint64_t evictions;
  uint64_t bytes_resident;
  uint64_t peak_bytes;
  uint64_t budget_bytes;
  uint64_t pack_count;
  uint64_t pack_us;
  uint32_t entries;
  uint32_t reserved;
} freetpu_weight_cache_stats_t;

freetpu_status_t freetpu_context_get_weight_cache_stats(const freetpu_context_t* ctx,
                                              freetpu_weight_cache_stats_t* out_stats);

/*
 * Opt-in / defaultable FreeTile BUENOS_A0 VLIW/DGC0 emitter switch.
 *
 * When enabled (via FREETPU_FREETILE=1, compile-time FREETPU_FREETILE_DEFAULT_ON,
 * or freetpu_context_set_freetile(ctx, 1)), supported W8A8/W8A16/fused-activation kernels
 * are emitted through freetile::buenos_emitter with automatic fallback to the legacy
 * builtin freetpu_gemm_emitter for unsupported shapes or epilogues (e.g. chained SwiGLU).
 */
int         freetpu_context_get_freetile(const freetpu_context_t* ctx);
freetpu_status_t freetpu_context_set_freetile(freetpu_context_t* ctx, int enable);
freetpu_status_t freetpu_context_freetile_stats(const freetpu_context_t* ctx,
                                      uint64_t*           out_emitted,
                                      uint64_t*           out_fallbacks);

/* =========================================================================
 * DMA-BUF Slab / Pool Buffer API (/dev/dma_heap/system + EDGETPU_MAP_DMABUF)
 * ========================================================================= */

freetpu_status_t freetpu_buffer_alloc(freetpu_context_t* ctx,
                            size_t        size_bytes,
                            uint32_t      flags,
                            freetpu_buffer_t** out_buf);
void        freetpu_buffer_free(freetpu_buffer_t* buf);

void*       freetpu_buffer_data(freetpu_buffer_t* buf);
size_t      freetpu_buffer_size(const freetpu_buffer_t* buf);
uint64_t    freetpu_buffer_iova(const freetpu_buffer_t* buf);

freetpu_status_t freetpu_buffer_sync_to_device(freetpu_buffer_t* buf);
freetpu_status_t freetpu_buffer_sync_to_cpu(freetpu_buffer_t* buf);

/* Convenience host-copy helpers with automatic DMA-BUF cache sync */
freetpu_status_t freetpu_buffer_write(freetpu_buffer_t* buf, const void* src, size_t bytes, size_t offset);
freetpu_status_t freetpu_buffer_read(freetpu_buffer_t* buf, void* dst, size_t bytes, size_t offset);

freetpu_status_t freetpu_context_buffer_pool_stats(const freetpu_context_t* ctx,
                                         size_t*             out_pooled_bytes,
                                         size_t*             out_pooled_count,
                                         uint64_t*           out_pool_hits,
                                         uint64_t*           out_pool_misses);

/*
 * Maps an external Linux DMA-BUF file descriptor into ctx's grouped EdgeTPU
 * IOMMU domain (shared PASID with ctx->tpu_fd) via EDGETPU_MAP_DMABUF.
 *
 * `flags` accepts FREETPU_BUF_TO_DEVICE / FREETPU_BUF_FROM_DEVICE / FREETPU_BUF_BIDIRECTIONAL
 * (defaulting to bidirectional 36-bit IOVA). In mock_mode, validates arguments
 * and returns a deterministic non-zero 36-bit synthetic IOVA.
 */
freetpu_status_t freetpu_dmabuf_map(freetpu_context_t* ctx,
                          int           dmabuf_fd,
                          uint64_t      offset,
                          uint64_t      size,
                          uint32_t      flags,
                          uint64_t*     out_iova);

freetpu_status_t freetpu_dmabuf_unmap(freetpu_context_t* ctx, uint64_t iova);

/* =========================================================================
 * Graph Registration (Persistent LRU Handle Cache) & Sync/Async Execution
 * ========================================================================= */

/*
 * Registers a .dgc0 executable with the TPU firmware (or returns a cached handle).
 *
 * Caching:
 *   - If `cache_key != 0`, lookup/insert uses `cache_key`.
 *   - If `cache_key == 0`, lookup/insert hashes `(dgc0_bytes, dgc0_size)` with SHA-256.
 *   - Cache hits skip DMA upload and RegisterModel ioctl entirely (zero per-token
 *     registration overhead in llama.cpp decode loops).
 *   - Caller must release each returned handle with `freetpu_graph_release()`.
 */
freetpu_status_t freetpu_graph_register_dgc0(freetpu_context_t* ctx,
                                   const void*   dgc0_bytes,
                                   size_t        dgc0_size,
                                   uint64_t      cache_key,
                                   freetpu_graph_t**  out_graph);

freetpu_status_t freetpu_graph_register_dgc0_file(freetpu_context_t* ctx,
                                        const char*   path,
                                        uint64_t      cache_key,
                                        freetpu_graph_t**  out_graph);

void        freetpu_graph_release(freetpu_graph_t* graph);

freetpu_status_t freetpu_graph_get_info(const freetpu_graph_t* graph, freetpu_dgc0_info_t* out_info);

/* Parse a .dgc0 buffer offline without allocating device buffers or registering */
freetpu_status_t freetpu_dgc0_inspect(const void*     dgc0_bytes,
                            size_t          dgc0_size,
                            freetpu_dgc0_info_t* out_info);

freetpu_status_t freetpu_context_graph_cache_stats(const freetpu_context_t* ctx,
                                         size_t*             out_entries,
                                         uint64_t*           out_hits,
                                         uint64_t*           out_misses,
                                         uint64_t*           out_evictions);

/* Synchronous execution (submits + waits on a single VII credit) */
freetpu_status_t freetpu_graph_invoke(freetpu_graph_t*        graph,
                            freetpu_buffer_t* const* inputs,
                            uint32_t           num_inputs,
                            freetpu_buffer_t* const* outputs,
                            uint32_t           num_outputs,
                            freetpu_invoke_stats_t* out_stats);

/*
 * Asynchronous execution over the 16-credit Litebuf VII mailbox ring.
 *
 *   - Supports up to `freetpu_context_credit_size(ctx)` (16 on Tensor G5) concurrent
 *     in-flight commands.
 *   - Returns FREETPU_ERR_BUSY if all credits are currently occupied.
 *   - Input/output freetpu_buffer_t instances must remain valid until `freetpu_graph_wait()`
 *     completes for the returned handle.
 */
freetpu_status_t freetpu_graph_submit_async(freetpu_graph_t*        graph,
                                  freetpu_buffer_t* const* inputs,
                                  uint32_t           num_inputs,
                                  freetpu_buffer_t* const* outputs,
                                  uint32_t           num_outputs,
                                  freetpu_exec_handle_t*  out_handle);

/* Wait for a specific in-flight async handle (timeout_ms == 0 uses context default) */
freetpu_status_t freetpu_graph_wait(freetpu_context_t*      ctx,
                          freetpu_exec_handle_t   handle,
                          uint32_t           timeout_ms,
                          freetpu_invoke_stats_t* out_stats);

/* Drain and wait for all currently in-flight async handles */
freetpu_status_t freetpu_graph_wait_all(freetpu_context_t* ctx, uint32_t timeout_ms);

/* =========================================================================
 * Tensor G5 (Buenos) Weight Packing & Tiled GEMM API for llama.cpp
 * ========================================================================= */

/*
 * Returns exact packed ext[2] parameter byte size for a (k_dim, n_dim) INT8 FC/GEMM:
 *   n_pad = ceil(n_dim / 8) * 8
 *   k_pad = ceil(k_dim / 4) * 4
 *   bytes = n_pad * sizeof(int32_t) + (k_pad / 4) * n_pad * 4
 */
size_t freetpu_gemm_packed_weight_bytes(uint32_t k_dim, uint32_t n_dim);

/*
 * Packs INT8 [N, K] row-major weights + optional INT32 [N] bias into Tensor G5
 * buenos_a0 ext[2] format:
 *   1. int32[n_pad] little-endian bias (0 for padded channels [n_dim..n_pad) or NULL bias_n)
 *   2. uint8[k_pad/4, n_pad, 4] weights encoded as (int8_w + 128) & 0xFF
 *      (raw byte 0x00 for padded channels n >= n_dim; 128 for padded k >= k_dim).
 */
freetpu_status_t freetpu_gemm_pack_weights_int8(const int8_t*  weights_nk,
                                      const int32_t* bias_n,
                                      uint32_t       k_dim,
                                      uint32_t       n_dim,
                                      uint8_t*       out_packed,
                                      size_t         out_cap);

/* Attach/detach a pluggable clean-room (M, K, N) .dgc0 tile emitter callback */
freetpu_status_t freetpu_gemm_register_emitter(freetpu_context_t*      ctx,
                                     freetpu_gemm_emitter_fn fn,
                                     void*              user_data);

/*
 * Attach the clean-room C++17 Tensor G5/G6 .dgc0 emitter.
 *
 * `dive_interp_path` loads a target-specific external RV64 DIVE interpreter
 * (raw image or ext[1] of a .dgc0). Use Santafe on Malibu, not Buenos.
 * A known incompatible Buenos image returns FREETPU_ERR_UNSUPPORTED on
 * Malibu; other images are not certified by this check.
 * If NULL or empty, checks `FREETPU_DIVE_INTERP_PATH` and then
 * probes XDG/FHS/Android locations (`$XDG_DATA_HOME/freetpu/dive_interp_rv64.bin`,
 * `$HOME/.local/share/freetpu/dive_interp_rv64.bin`,
 * `/usr/local/share/freetpu/dive_interp_rv64.bin`,
 * `/usr/share/freetpu/dive_interp_rv64.bin`,
 * `/usr/lib/firmware/google/dive_interp_rv64.bin`,
 * `/lib/firmware/google/dive_interp_rv64.bin`,
 * `/usr/share/omamobile/tpu/dive_interp_rv64.bin`,
 * `/data/local/tmp/tpu_open_stack/dive_interp_rv64.bin`).
 */
freetpu_status_t freetpu_gemm_register_builtin_emitter(freetpu_context_t* ctx,
                                             const char*   dive_interp_path);

/*
 * Helper: extract the RV64 DIVE interpreter binary (ext[1]) from an existing
 * .dgc0 container file without embedding any proprietary binary inside libfreetpu.
 * If `out_buf == NULL` or `out_cap` is too small, stores required byte count in
 * `*out_size` and returns FREETPU_ERR_OVERFLOW.
 */
freetpu_status_t freetpu_gemm_extract_dive_interp_from_dgc0(const char* dgc0_path,
                                                  uint8_t*    out_buf,
                                                  size_t      out_cap,
                                                  size_t*     out_size);

/* Configure maximum single-tile (M, K, N) dimensions for automatic GEMM tiling */
freetpu_status_t freetpu_gemm_set_tile_limits(freetpu_context_t* ctx,
                                    uint32_t      max_m,
                                    uint32_t      max_k,
                                    uint32_t      max_n);

/*
 * Tiled INT8 matrix multiplication with INT32 accumulation:
 *   C[m, n] = bias[n] + sum_{k=0..K-1} (A[m, k] - zp_a) * (B[n, k] - zp_b)
 *
 * Layouts:
 *   a_mk   : [m_dim, k_dim] row-major int8
 *   b_nk   : [n_dim, k_dim] row-major int8 (transposed B, matching TFLite FC / ggml)
 *   bias_n : optional [n_dim] int32 (may be NULL)
 *   c_mn   : [m_dim, n_dim] row-major int32
 *
 * Automatically tiles arbitrary LLM shapes (e.g. M=1..64, K=2048..4096, N=2048..11008)
 * across the attached buenos .dgc0 emitter + graph cache, falling back to an exact
 * tiled CPU reference when mock_mode=1 or no emitter is registered.
 */
freetpu_status_t freetpu_gemm_matmul_int8(freetpu_context_t*      ctx,
                                const int8_t*      a_mk,
                                const int8_t*      b_nk,
                                const int32_t*     bias_n,
                                int32_t*           c_mn,
                                uint32_t           m_dim,
                                uint32_t           k_dim,
                                uint32_t           n_dim,
                                int32_t            zp_a,
                                int32_t            zp_b,
                                freetpu_invoke_stats_t* out_stats);

/*
 * Tiled FP32 x Q8_0 matrix multiplication for llama.cpp (ggml-freetpu):
 *   C[m, n] = sum_{k=0..K-1} A[m, k] * dequant_q8_0(B[n, k])
 *
 * Layouts:
 *   a_mk      : [m_dim, k_dim] row-major float32
 *   b_nk_q8_0 : [n_dim, k_dim / 32] contiguous freetpu_block_q8_0_t blocks (k_dim % 32 == 0)
 *   c_mn      : [m_dim, n_dim] row-major float32
 */
freetpu_status_t freetpu_gemm_matmul_f32_q8_0(freetpu_context_t*      ctx,
                                    const float*       a_mk,
                                    const void*        b_nk_q8_0,
                                    float*             c_mn,
                                    uint32_t           m_dim,
                                    uint32_t           k_dim,
                                    uint32_t           n_dim,
                                    freetpu_invoke_stats_t* out_stats);

/*
 * Batched multi-projection FP32 x {Q8_0, Q4_0, Q4_K, Q6_K, IQ4_NL, IQ4_XS} matmul sharing one input A[m_dim, k_dim]:
 *   - `is_q4_0`: encodes `freetpu_quant_type_t` (0=Q8_0, 1=Q4_0, 2=Q4_K, 3=Q6_K, 4=IQ4_NL, 5=IQ4_XS),
 *     preserving 100% binary & source ABI compatibility with existing Q8_0/Q4_0 callers.
 *   - Hashes raw ggml block bytes in O(1) and unpacks ONCE on weight-cache miss directly
 *     into cached ext[2] DMA-BUF (zero per-token CPU unpack).
 *   - `num_jobs > 1`: quantizes & outlier-peels shared A ONCE and pipelines all sibling
 *     projections (e.g. Q/K/V or gate/up, including mixed Q4_K + Q6_K) concurrently into
 *     the 16-credit async VII ring.
 *   - `activation`: FREETPU_ACT_NONE, FREETPU_ACT_RELU, FREETPU_ACT_RELU6, FREETPU_ACT_SILU, or FREETPU_ACT_GELU.
 */
typedef struct freetpu_gemm_f32_quant_job {
  const void* b_nk;       /* Contiguous quantized weight blocks [n_dim, k_dim / qk] */
  float*      c_mn;       /* output [m_dim, n_dim] row-major float32 */
  uint32_t    n_dim;
  uint32_t    activation; /* enum freetpu_activation: FREETPU_ACT_NONE / FREETPU_ACT_RELU / FREETPU_ACT_RELU6 / FREETPU_ACT_SILU / FREETPU_ACT_GELU */
  uint8_t     is_q4_0;    /* freetpu_quant_type_t: 0=Q8_0, 1=Q4_0, 2=Q4_K, 3=Q6_K, 4=IQ4_NL, 5=IQ4_XS */
  uint8_t     reserved[3];
} freetpu_gemm_f32_quant_job_t;

#if defined(__GNUC__) || defined(__clang__)
#define FREETPU_STATIC_INLINE static inline __attribute__((unused))
#else
#define FREETPU_STATIC_INLINE static inline
#endif

FREETPU_STATIC_INLINE void freetpu_gemm_f32_quant_job_set_type(freetpu_gemm_f32_quant_job_t* job,
                                                     freetpu_quant_type_t          quant_type) {
  if (job) {
    job->is_q4_0 = (uint8_t)quant_type;
  }
}

FREETPU_STATIC_INLINE freetpu_quant_type_t freetpu_gemm_f32_quant_job_get_type(const freetpu_gemm_f32_quant_job_t* job) {
  return job ? (freetpu_quant_type_t)job->is_q4_0 : FREETPU_QUANT_Q8_0;
}

freetpu_status_t freetpu_gemm_matmul_f32_quant_batch(freetpu_context_t*                  ctx,
                                           const float*                   a_mk,
                                           uint32_t                       m_dim,
                                           uint32_t                       k_dim,
                                           const freetpu_gemm_f32_quant_job_t* jobs,
                                           uint32_t                       num_jobs,
                                           freetpu_invoke_stats_t*             out_stats);

/*
 * Chained zero-DRAM in-SRAM SwiGLU MLP block for llama.cpp (ggml-freetpu):
 *   C[m, n] = ((SiLU(A @ W_gate^T) * (A @ W_up^T)) @ W_down^T)[m, n]
 *
 * Executes gate -> 0x640 SiLU * up (0x100 MUL) -> down entirely inside Tensor G5
 * TPU SRAM in a single VII launch per H-chunk on supported LLM shapes:
 *   - SmolLM2-135M (K=576, H=1536, N=576): 1 VII call at M=1; 3 calls at M=64
 *     when chained prefill is enabled
 *   - Qwen2.5-1.5B (K=1536, H=8960, N=1536): 9 H=1024 chunks at M=1; 18 H=512
 *     chunks at M=64 when chained prefill is enabled
 *
 * Execution routing by M:
 *   - M == 1: chained in-SRAM execution (subject to the clipping guards below).
 *   - 2 <= M <= 8 (default): exact NEON FP32 CPU fallback to preserve small-prompt
 *     KV-cache precision without allocating extra weight-cache tiles.
 *   - M > 8 (default): separate batched M7A lt_64x* GEMMs on TPU.
 *   - Opt-in chained M=64 prefill: requires FREETPU_SWIGLU_PREFILL=1, batched
 *     large tiles enabled (default on unless FREETPU_DISABLE_BATCHED_LARGE_TILES=1),
 *     Q8_0 or Q4_0 weights, and passing the activation/norm clipping guards below.
 *
 * Automatically handles arbitrary M (chunking M > 64 internally), exact CPU FP32
 * reference in mock_mode=1, and clean M7A batched fallback for unsupported shapes,
 * extreme outlier rows, or FREETPU_DISABLE_SWIGLU_CHAIN=1.
 *
 * Intermediate clipping safety: by default, chained execution runs only when
 * O(K) Holder/L2/L1 norm bounds prove zero intermediate gate/up/mul INT8
 * clipping; unproven slices route directly to the hardware-checked M7A TPU
 * fallback with zero host projection recomputation. Set
 * FREETPU_SWIGLU_FAST_CHAIN=1 to enable statistical 3.65-sigma chained LLM
 * decode (guarded by O(K) crest/RMS/DC screening and down-output saturation
 * retries) without host-side gate/up projection recomputation.
 */
typedef struct freetpu_gemm_swiglu_quant_desc {
  const void* w_gate_hk;    /* [h_dim, k_dim] contiguous quantized weight blocks */
  const void* w_up_hk;      /* [h_dim, k_dim] contiguous quantized weight blocks */
  const void* w_down_nh;    /* [n_dim, h_dim] contiguous quantized weight blocks */
  uint32_t    m_dim;        /* arbitrary M (handles M=1, M=64, M=128, M=512, etc.) */
  uint32_t    k_dim;        /* multiple of gate/up block size (32 or 256) */
  uint32_t    h_dim;        /* multiple of down block size (32 or 256) */
  uint32_t    n_dim;
  uint8_t     gate_is_q4_0; /* freetpu_quant_type_t: 0=Q8_0, 1=Q4_0, 2=Q4_K, 3=Q6_K, 4=IQ4_NL, 5=IQ4_XS */
  uint8_t     up_is_q4_0;   /* freetpu_quant_type_t */
  uint8_t     down_is_q4_0; /* freetpu_quant_type_t */
  uint8_t     reserved;
} freetpu_gemm_swiglu_quant_desc_t;

FREETPU_STATIC_INLINE void freetpu_gemm_swiglu_quant_desc_set_types(freetpu_gemm_swiglu_quant_desc_t* desc,
                                                          freetpu_quant_type_t              gate_type,
                                                          freetpu_quant_type_t              up_type,
                                                          freetpu_quant_type_t              down_type) {
  if (desc) {
    desc->gate_is_q4_0 = (uint8_t)gate_type;
    desc->up_is_q4_0   = (uint8_t)up_type;
    desc->down_is_q4_0 = (uint8_t)down_type;
  }
}

/* Quantized weight format metadata & reference FP32 row dequantizer */
uint32_t    freetpu_quant_block_elements(freetpu_quant_type_t type);
size_t      freetpu_quant_block_bytes(freetpu_quant_type_t type);
const char* freetpu_quant_type_name(freetpu_quant_type_t type);
freetpu_status_t freetpu_quant_dequantize_row_f32(freetpu_quant_type_t type,
                                        const void*     src_blocks,
                                        uint32_t        k_dim,
                                        float*          dst_f32);

freetpu_status_t freetpu_gemm_swiglu_f32_quant(freetpu_context_t*                      ctx,
                                     const float*                       a_mk,
                                     const freetpu_gemm_swiglu_quant_desc_t* desc,
                                     float*                             c_mn,
                                     freetpu_invoke_stats_t*                 out_stats);

/*
 * Exact INT8 single-VII chained SwiGLU descriptor (for selftest & bit-exact silicon proof):
 *   gate  = clip_i8(rne((X @ Wg^T + Bg) * (s_in * s_wg / s_gate)))
 *   up    = clip_i8(rne((X @ Wu^T + Bu) * (s_in * s_wu / s_up)))
 *   silu  = clip_i8(rne(Horner_SiLU(gate * s_gate) / s_silu))
 *   prod  = clip_i8(rne((silu * up) * (s_silu * s_up / s_prod)))
 *   out   = clip_i8(rne((prod @ Wd^T + Bd) * (s_prod * s_wd / s_out)))
 *
 * Supported exact single-VII shapes:
 *   M=1 : (576, 512, 576), (576, 1536, 576), (1536, 512, 1536), (1536, 1024, 1536)
 *   M=64: (576, 512, 576), (1536, 512, 1536)
 */
typedef struct freetpu_swiglu_int8_desc {
  uint32_t       m_dim;
  uint32_t       k_dim;
  uint32_t       h_dim;
  uint32_t       n_dim;
  const int8_t*  wg_hk;  /* [h_dim, k_dim] row-major int8 */
  const int32_t* bg_h;   /* optional [h_dim] int32 (may be NULL -> 0) */
  const int8_t*  wu_hk;  /* [h_dim, k_dim] row-major int8 */
  const int32_t* bu_h;   /* optional [h_dim] int32 (may be NULL -> 0) */
  const int8_t*  wd_nh;  /* [n_dim, h_dim] row-major int8 */
  const int32_t* bd_n;   /* optional [n_dim] int32 (may be NULL -> 0) */
  float          s_in;
  float          s_wg;
  float          s_gate;
  float          s_wu;
  float          s_up;
  float          s_silu;
  float          s_prod;
  float          s_wd;
  float          s_out;
} freetpu_swiglu_int8_desc_t;

#define FREETPU_GEMM_WEIGHT_FLAG_IMMUTABLE 1u

freetpu_status_t freetpu_gemm_register_immutable_weights(freetpu_context_t* ctx,
                                               const void*   base,
                                               size_t        size,
                                               uint64_t      version);

freetpu_status_t freetpu_gemm_unregister_immutable_weights(freetpu_context_t* ctx,
                                                 const void*   base,
                                                 size_t        size);

typedef struct freetpu_prepack_stats {
  uint32_t tiles_checked;
  uint32_t tiles_prepacked;
  uint32_t tiles_already_cached;
  uint32_t tiles_skipped_budget;
  uint32_t graphs_precompiled;
  uint64_t bytes_resident;
} freetpu_prepack_stats_t;

/*
 * Pre-packs a batched group of static quantized weights (e.g. Q+K+V or single projection)
 * into ext[2] DMA-BUFs and pre-compiles their DIVE shape executables ONCE at model load
 * time, eliminating runtime cache misses, weight packing, and first-token graph compile
 * stalls. Stops cleanly without evicting resident entries if the weight-cache budget is full.
 * Note: jobs[j].c_mn may be NULL during prepack.
 */
freetpu_status_t freetpu_gemm_prepack_quant_batch(freetpu_context_t*                  ctx,
                                        uint32_t                       m_hint,
                                        uint32_t                       k_dim,
                                        const freetpu_gemm_f32_quant_job_t* jobs,
                                        uint32_t                       num_jobs,
                                        freetpu_prepack_stats_t*            out_stats);

freetpu_status_t freetpu_gemm_swiglu_int8(freetpu_context_t*                ctx,
                                const int8_t*                x_mk,
                                const freetpu_swiglu_int8_desc_t* desc,
                                int8_t*                      y_mn,
                                freetpu_invoke_stats_t*           out_stats);

/*
 * Native 7-chunk per-tensor W8A16(FP16) single-tile GEMM with full FP32 accumulator
 * and NEON per-channel scale epilogue (zero activation quantization, zero outlier peel):
 *   C[n] = (sum_{k=0..K-1} FP16(A[k]) * int8(W[n, k])) * sb_n[n]
 *
 * Supported 16-core M=1 shapes: K, N in {512, 1024, 1536, 2048}.
 * Automatically applies a power-of-2 row prescale guard when max(|A|) > 32768.0f
 * to prevent IEEE FP16 input saturation (max finite 65504.0f).
 */
freetpu_status_t freetpu_gemm_matmul_f32_w8a16_tile(freetpu_context_t*      ctx,
                                          const float*       a_k,
                                          const int8_t*      w_nk,
                                          const float*       sb_n,
                                          uint32_t           k_dim,
                                          uint32_t           n_dim,
                                          float*             c_n,
                                          freetpu_invoke_stats_t* out_stats);

/*
 * Zero-copy DMA-BUF native 7-chunk per-tensor W8A16(FP16) single-tile GEMM:
 *   out_f32[n] = sum_{k=0..k_dim-1} FP16(in_f32[k]) * int8(w_nk[n, k])
 *
 * Operates directly on caller-mapped 36-bit EdgeTPU IOVAs returned by
 * `freetpu_dmabuf_map()`, performing zero host copies, zero CPU mmap reads/writes,
 * and zero per-call EDGETPU_MAP_DMABUF ioctls.
 *
 * Supported 16-core M=1 shapes: K, N in {512, 1024, 1536, 2048}.
 * `in_iova` and `out_iova` must be distinct IOVAs currently mapped on `ctx` via
 * `freetpu_dmabuf_map()` with mapped sizes >= `in_bytes` (>= k_dim * 4) and
 * >= `out_bytes` (>= n_dim * 4). Caller manages cross-accelerator visibility
 * (Vulkan fence/barrier or DMA_BUF_IOCTL_SYNC) and IEEE FP16 input range
 * (|x| <= 65504.0f); per-channel scaling may be applied downstream on GPU/CPU.
 * Requires live hardware execution with a registered builtin emitter + DIVE
 * interpreter; fails closed with `FREETPU_ERR_UNSUPPORTED` (zero hardware credit)
 * in mock mode or when the emitter is unavailable.
 */
#define FREETPU_HAS_W8A16_DMABUF 1
freetpu_status_t freetpu_gemm_matmul_f32_w8a16_dmabuf(freetpu_context_t*      ctx,
                                            uint64_t           in_iova,
                                            size_t             in_bytes,
                                            const int8_t*      w_nk,
                                            uint32_t           k_dim,
                                            uint32_t           n_dim,
                                            uint64_t           out_iova,
                                            size_t             out_bytes,
                                            freetpu_invoke_stats_t* out_stats);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FREETPU_H_ */
