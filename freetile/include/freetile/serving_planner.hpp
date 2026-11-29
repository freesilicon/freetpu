// SPDX-License-Identifier: Apache-2.0
// Clean-room host planner for multi-generation Cloud TPU serving.
// Profiles, roofline offload, paged-KV gather, MoE routing, 4-bit codebook
// dequant, and prefix-aware request scheduling. No device, cloud, or USB access.
//
// ChipTarget in tile_ir.hpp is unchanged: v5p lives only in this planner so the
// existing V5E / V6E / TPU7X / BUENOS_A0 lowering enum stays stable.
//
// Builds under -std=c++17 -Wall -Wextra -Wpedantic -Werror.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace freetile {

enum class TpuGeneration : uint8_t {
    V5E = 0,
    V5P = 1,
    V6E = 2,
    TPU7X = 3,
};

enum class IciTopology : uint8_t {
    TORUS_2D = 0,
    TORUS_3D = 1,
};

// Published per-chip peaks are integer TFLOPs / TOPS / GBps from the Cloud TPU
// architecture tables. VMEM figures are FreeTile planning budgets: 16 MiB per
// 128-wide TensorCore (v5e and each v5p TensorCore), 32 MiB for v6e, and
// 64 MiB per tpu7x chiplet (the same budgets as target_profile()).
struct GenerationProfile {
    TpuGeneration generation = TpuGeneration::V5E;
    const char* name = "invalid";
    const char* architecture = "invalid";
    int32_t mxu_m = 0;
    int32_t mxu_n = 0;
    int32_t mxus_per_tensorcore = 0;
    int32_t tensorcores_per_chip = 0;
    int32_t sparsecores_per_chip = 0;
    int32_t chiplets_per_chip = 0;
    int32_t vpu_lanes = 0;
    int32_t vpu_sublanes = 0;
    int32_t bf16_tflops = 0;
    int32_t int8_tops = 0;
    int32_t fp8_tflops = 0;
    int32_t hbm_bw_gbps = 0;
    int32_t ici_bw_gbps = 0;
    int32_t ici_ports = 0;
    int32_t d2d_link_multiplier = 0;
    IciTopology ici_topology = IciTopology::TORUS_2D;
    uint64_t hbm_bytes_per_chip = 0;
    uint64_t hbm_bytes_per_chiplet = 0;
    uint64_t vmem_bytes_per_tensorcore = 0;
    uint64_t vmem_bytes_per_chip = 0;
    uint64_t vmem_bytes_per_chiplet = 0;
    uint64_t smem_bytes = 0;
    bool has_sparsecore = false;
    bool supports_int8 = false;
    bool supports_bf16 = false;
    bool supports_fp8 = false;
    bool supports_native_fp8 = false;
    bool supports_fp4 = false;
    bool supports_mxfp4 = false;
    bool supports_native_fp4 = false;
    bool supports_native_s4 = false;
    bool int8_peak_published = false;
    bool fp8_peak_published = false;
    bool valid = false;
};

inline int32_t mxus_per_chip(const GenerationProfile& profile) {
    const int64_t product = static_cast<int64_t>(profile.mxus_per_tensorcore) *
                            static_cast<int64_t>(profile.tensorcores_per_chip);
    if (product > static_cast<int64_t>(0x7fffffff)) {
        return 0x7fffffff;
    }
    if (product < static_cast<int64_t>(-0x7fffffff - 1)) {
        return static_cast<int32_t>(-0x7fffffff - 1);
    }
    return static_cast<int32_t>(product);
}

GenerationProfile generation_profile(TpuGeneration generation);
bool parse_generation(const char* text, TpuGeneration* out);
const char* ici_topology_name(IciTopology topology);

enum class NativeQuant : uint8_t {
    INT8 = 0,
    BF16 = 1,
    FP8 = 2,
    FP4 = 3,
    MXFP4 = 4,
};

bool generation_supports_quant(const GenerationProfile& profile, NativeQuant quant);

enum class ServingOpKind : uint8_t {
    DENSE_MATMUL = 0,
    PAGED_KV_GATHER = 1,
    MOE_SCATTER_GATHER = 2,
};

enum class OffloadUnit : uint8_t {
    MXU = 0,
    VPU = 1,
    SPARSECORE = 2,
};

enum class DispatchMode : uint8_t {
    AUTO = 0,
    FORCE_SPARSECORE = 1,
    FORCE_VPU = 2,
};

struct IntensitySample {
    double flops = 0.0;
    double hbm_bytes = 0.0;
    double working_set_bytes = 0.0;
};

struct RooflineKnees {
    double clock_hz = 0.0;
    double mxu_bf16_flops_per_s = 0.0;
    double mxu_int8_ops_per_s = 0.0;
    double vpu_bf16_flops_per_s = 0.0;
    double hbm_bytes_per_s = 0.0;
    double mxu_hbm_knee_flops_per_byte = 0.0;
    double vpu_hbm_knee_flops_per_byte = 0.0;
    double int8_hbm_knee_ops_per_byte = 0.0;
};

struct OffloadDecision {
    bool ok = false;
    OffloadUnit unit = OffloadUnit::VPU;
    bool compute_bound = false;
    bool hbm_bound = false;
    bool vmem_resident = false;
    double arithmetic_intensity = 0.0;
    double mxu_hbm_knee = 0.0;
    double vpu_hbm_knee = 0.0;
    const char* error = "";
};

// Clock is derived from the published BF16 peak and the MXU lattice:
//   clock = bf16_flops / (mxus_per_chip * 2 * mxu_m * mxu_n)
// because one MXU cycle contributes 2*m*n BF16 FLOPs. The VPU model is one
// BF16 FMA per lane-sublane per cycle, with one VPU per TensorCore.
RooflineKnees roofline_knees(const GenerationProfile& profile);

// Dense matmul stays on the MXU. Gather / scatter uses SparseCore only when
// the chip has one, the caller did not force the VPU, and the working set
// does not fit in on-chip VMEM while its arithmetic intensity is below the
// VPU/HBM knee. Forced SparseCore dispatch on a chip without SparseCore
// (v5e) fails with a stable error string.
OffloadDecision decide_offload(const GenerationProfile& profile,
                               ServingOpKind kind,
                               const IntensitySample& sample,
                               DispatchMode mode);

IntensitySample matmul_intensity(int64_t m, int64_t k, int64_t n, uint32_t elem_bytes);

const char* offload_unit_name(OffloadUnit unit);
const char* forced_sparsecore_error(TpuGeneration generation);

// -----------------------------------------------------------------------------
// 4-bit codebook dequant
// -----------------------------------------------------------------------------

constexpr uint32_t kCodebookEntries = 16u;

enum class CodebookFormat : uint8_t {
    IQ4_XS = 0,
    NF4 = 1,
    BOF4 = 2,
    FP4_MXFP4 = 3,
};

enum class CodebookPath : uint8_t {
    LUT = 0,
    SELECT_TREE = 1,
    NATIVE_FP4 = 2,
};

enum class CodebookLowering : uint8_t {
    VREG_SELECT_TREE = 0,
    VPERM = 1,
    NATIVE_FP4 = 2,
};

struct CodebookDescriptor {
    CodebookFormat format = CodebookFormat::IQ4_XS;
    const char* name = "";
    uint32_t group_size = 0;
    float centers[kCodebookEntries] = {};
};

// IQ4_XS uses the 16-entry IQ4 non-linear integer lattice.
// NF4 uses the 16-entry normal-float codebook.
// BOF4 is the block-offset lattice center = nibble - 8 (the Q4_0 offsets).
// FP4/MXFP4 uses the 16 OCP E2M1 finite values, including signed zero.
// group_size is the scale-group length: 32, 64, 32, and 32 respectively.
CodebookDescriptor codebook_descriptor(CodebookFormat format);

// 256-wide MXU generations (v6e, tpu7x) report VPERM. 128-wide generations
// (v5e, v5p) report a VREG select tree. NATIVE_FP4 is reported only when the
// profile sets supports_native_fp4 and the format is FP4/MXFP4. Published
// profiles leave that flag clear.
CodebookLowering codebook_lowering(const GenerationProfile& profile, CodebookFormat format);
const char* codebook_lowering_name(CodebookLowering lowering);
const char* codebook_format_name(CodebookFormat format);

// Depth-first 4-bit trie. Returns the nibble itself when the tree is well formed.
uint8_t codebook_select_tree_index(uint8_t nibble);

// packed holds (n_values + 1) / 2 bytes. Even elements use the low nibble.
// NATIVE_FP4 is rejected unless format is FP4_MXFP4.
// out[i] = center * scale, one multiply, so LUT / select-tree / E2M1 agree in bits.
bool dequant_codebook(CodebookFormat format,
                      CodebookPath path,
                      const uint8_t* packed,
                      uint32_t n_values,
                      float scale,
                      float* out,
                      const char** err);

// OCP E8M0 power-of-two scale, 2^(exponent - 127). 0xFF is NaN and fails.
bool mxfp4_e8m0_scale(uint8_t exponent, float* out_scale, const char** err);

// -----------------------------------------------------------------------------
// Paged KV gather
// -----------------------------------------------------------------------------

struct PagedKvRequest {
    TpuGeneration generation = TpuGeneration::V5E;
    DispatchMode dispatch = DispatchMode::AUTO;
    uint32_t page_size = 0;
    uint32_t kv_dim = 0;
    uint32_t num_sequences = 0;
    const uint32_t* seq_lens = nullptr;
};

struct PagedKvPlan {
    bool ok = false;
    OffloadUnit unit = OffloadUnit::VPU;
    bool vmem_resident = false;
    uint32_t page_size = 0;
    uint32_t kv_dim = 0;
    uint32_t num_sequences = 0;
    uint32_t num_pages = 0;
    uint32_t block_stride = 0;
    uint32_t total_tokens = 0;
    std::vector<uint32_t> seq_len;
    std::vector<uint32_t> seq_offset;
    std::vector<uint32_t> block_table;
    const char* error = "";
};

// Sequential bump allocator: each sequence starts on a fresh page. Sequences
// do not share a page. block_table[seq * block_stride + page] is the page id,
// or 0xffffffff when that slot is unused.
bool plan_paged_kv(const PagedKvRequest& request, PagedKvPlan* out);

// tokens is the concatenated sequence-major KV store, total_tokens * kv_dim.
// pages is num_pages * page_size * kv_dim, with unused tail slots left at 0.
bool paged_kv_pack(const PagedKvPlan& plan, const float* tokens, float* pages, const char** err);
bool paged_kv_gather(const PagedKvPlan& plan, const float* pages, float* tokens, const char** err);
bool paged_kv_scatter(const PagedKvPlan& plan, const float* tokens, float* pages, const char** err);

// -----------------------------------------------------------------------------
// MoE token routing
// -----------------------------------------------------------------------------

struct MoeRouteRequest {
    TpuGeneration generation = TpuGeneration::V5E;
    DispatchMode dispatch = DispatchMode::AUTO;
    uint32_t num_tokens = 0;
    uint32_t num_experts = 0;
    uint32_t top_k = 0;
    double capacity_factor = 1.0;
    uint32_t hidden_dim = 0;
    const float* scores = nullptr;
};

struct MoeRoutePlan {
    bool ok = false;
    OffloadUnit unit = OffloadUnit::VPU;
    bool vmem_resident = false;
    uint32_t num_tokens = 0;
    uint32_t num_experts = 0;
    uint32_t top_k = 0;
    uint32_t capacity = 0;
    uint32_t hidden_dim = 0;
    uint32_t dropped = 0;
    std::vector<int32_t> assignment;
    std::vector<int32_t> scatter_index;
    std::vector<int32_t> compact_tokens;
    std::vector<uint32_t> expert_counts;
    const char* error = "";
};

// capacity = ceil(capacity_factor * num_tokens * top_k / num_experts).
// Ties break toward the lower expert id. Overflow drops later tokens.
// Duplicate (token, expert) pairs share one compact slot.
// AUTO on v5e selects the VPU. FORCE_SPARSECORE on v5e fails.
bool plan_moe_route(const MoeRouteRequest& request, MoeRoutePlan* out);

// Reference expert: y = x * float(expert_id + 1), accumulated in top-k order.
// Bit-exact against a direct per-token loop that uses the same assignment.
bool moe_apply_reference(const MoeRoutePlan& plan,
                         const float* token_hidden,
                         float* token_out,
                         const char** err);

// -----------------------------------------------------------------------------
// Prefix-aware bucketed router
// -----------------------------------------------------------------------------

enum class SliceShape : uint8_t {
    SLICE_1X1 = 0,
    SLICE_2X2 = 1,
    SLICE_2X4 = 2,
    TPU7X_DUAL_CHIPLET = 3,
};

enum class RequestPhase : uint8_t {
    PREFILL = 0,
    DECODE = 1,
};

struct SliceTopology {
    SliceShape shape = SliceShape::SLICE_1X1;
    uint32_t dim_x = 1;
    uint32_t dim_y = 1;
    uint32_t chiplets_per_chip = 1;
    const char* name = "1x1";
};

struct ChipPlacement {
    uint32_t device = 0;
    uint32_t package = 0;
    uint32_t chip_x = 0;
    uint32_t chip_y = 0;
    uint32_t chiplet = 0;
};

struct ServingRequest {
    uint64_t request_id = 0;
    const char* prefix = nullptr;
    size_t prefix_len = 0;
    uint32_t prompt_tokens = 0;
    uint32_t generated_tokens = 0;
    uint32_t draft_tokens = 0;
    uint32_t draft_accepted = 0;
};

struct ScheduleLimits {
    uint32_t max_decode_tokens = 0;
    uint32_t max_prefill_tokens = 0;
    uint32_t verify_gamma = 0;
    uint32_t verify_step_budget = 0;
};

struct DraftVerifyBudget {
    uint32_t verified = 0;
    uint32_t accepted = 0;
    uint32_t rejected = 0;
    uint32_t pending = 0;
};

struct ScheduledItem {
    uint64_t request_id = 0;
    RequestPhase phase = RequestPhase::PREFILL;
    uint32_t length_bucket = 0;
    uint32_t scheduled_tokens = 0;
    ChipPlacement place;
    DraftVerifyBudget verify;
};

struct ScheduleStep {
    bool ok = false;
    std::vector<ScheduledItem> items;
    uint32_t decode_tokens = 0;
    uint32_t prefill_tokens = 0;
    uint32_t verify_tokens = 0;
    const char* error = "";
};

inline uint32_t slice_device_count(const SliceTopology& topology) {
    if (topology.dim_x == 0u || topology.dim_y == 0u || topology.chiplets_per_chip == 0u) {
        return 0u;
    }
    const uint64_t total = static_cast<uint64_t>(topology.dim_x) *
                           static_cast<uint64_t>(topology.dim_y) *
                           static_cast<uint64_t>(topology.chiplets_per_chip);
    if (total > 0xffffffffull) {
        return 0u;
    }
    return static_cast<uint32_t>(total);
}

SliceTopology slice_topology(SliceShape shape);
uint64_t fnv1a64(const void* data, size_t size);
uint64_t request_prefix_hash(const ServingRequest& request);
uint32_t length_bucket(uint32_t tokens);

// device = prefix_hash % device_count. A non-empty prefix sticks to one device.
// A null or empty prefix falls back to the little-endian request id.
bool place_prefix(const SliceTopology& topology, uint64_t prefix_hash, ChipPlacement* out);
bool d2d_buddy(const SliceTopology& topology, const ChipPlacement& place, ChipPlacement* buddy);

// Decode is scheduled before prefill. Inside a phase, shorter length buckets
// go first, then shorter sequences, then smaller request ids. A request that
// does not fit is skipped so a later smaller request can still fill the step.
// Speculative draft tokens consume verify_gamma per request and
// verify_step_budget across the step. accepted + rejected = verified, and
// pending = draft_tokens - verified.
bool schedule_serving_step(const SliceTopology& topology,
                           const ServingRequest* requests,
                           size_t request_count,
                           const ScheduleLimits& limits,
                           ScheduleStep* out);

}  // namespace freetile
