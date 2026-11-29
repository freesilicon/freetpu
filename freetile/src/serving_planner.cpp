// SPDX-License-Identifier: Apache-2.0
// Host reference for the multi-generation Cloud TPU serving planner.

#include "freetile/serving_planner.hpp"

#include <algorithm>
#include <cstring>
#include <string>

namespace freetile {
namespace {

constexpr uint32_t kInvalidPage = 0xffffffffu;
constexpr uint64_t kMaxWorkingSetBytes = 1ull << 40;
constexpr uint32_t kMaxSequences = 1u << 20;
constexpr uint32_t kMaxPageSize = 1u << 16;
constexpr uint32_t kMaxKvDim = 1u << 16;
constexpr uint32_t kMaxTotalTokens = 1u << 24;
constexpr uint32_t kMaxMoeTokens = 1u << 20;
constexpr uint32_t kMaxExperts = 4096u;
constexpr uint32_t kMaxTopK = 64u;
constexpr size_t kMaxScheduleRequests = 100000u;

constexpr uint64_t kMib = 1024ull * 1024ull;
constexpr uint64_t kGib = 1024ull * 1024ull * 1024ull;
constexpr size_t kMaxBlockTableEntries = 1u << 26;
constexpr size_t kMaxMoeAssignmentEntries = 1u << 26;
constexpr size_t kMaxMoeCompactEntries = 1u << 26;
constexpr uint64_t kMaxMoeWorkspaceFloats = 1ull << 28;

bool fail(const char** err, const char* message) {
    if (err != nullptr) {
        *err = message;
    }
    return false;
}

bool is_finite(double value) {
    return value == value && value < 1.0e300 && value > -1.0e300;
}

float bits_to_f32(uint32_t bits) {
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

float apply_sign(float magnitude, bool negative) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &magnitude, sizeof(bits));
    if (negative) {
        bits |= 0x80000000u;
    } else {
        bits &= 0x7fffffffu;
    }
    return bits_to_f32(bits);
}

float decode_e2m1(uint8_t nibble) {
    const bool negative = (nibble & 0x8u) != 0u;
    const uint32_t exp = (static_cast<uint32_t>(nibble) >> 1) & 0x3u;
    const uint32_t man = static_cast<uint32_t>(nibble) & 0x1u;
    float magnitude = 0.0f;
    if (exp == 0u) {
        magnitude = (man == 0u) ? 0.0f : 0.5f;
    } else {
        const float base = (man == 0u) ? 1.0f : 1.5f;
        magnitude = base * static_cast<float>(1u << (exp - 1u));
    }
    return apply_sign(magnitude, negative);
}

char ascii_lower(char ch) {
    if (ch >= 'A' && ch <= 'Z') {
        return static_cast<char>(ch - 'A' + 'a');
    }
    return ch;
}

bool contains_text(const std::string& haystack, const char* needle) {
    return haystack.find(needle) != std::string::npos;
}

uint32_t positive_ceil_u32(double raw, bool* overflow) {
    if (!is_finite(raw) || raw < 0.0 || raw >= 4294967296.0) {
        *overflow = true;
        return 0u;
    }
    const uint32_t truncated = static_cast<uint32_t>(raw);
    if (raw > static_cast<double>(truncated)) {
        if (truncated == 0xffffffffu) {
            *overflow = true;
            return 0u;
        }
        return truncated + 1u;
    }
    return truncated;
}

struct SelectNode {
    uint8_t bit = 0;
    uint8_t leaf = 0;
    uint16_t left = 0;
    uint16_t right = 0;
};

constexpr uint16_t kSelectNodeCount = 31u;

struct SelectTree {
    SelectNode nodes[kSelectNodeCount];
    uint16_t count = 0;
};

uint16_t build_select_node(SelectTree* tree, int bit, uint8_t prefix) {
    const uint16_t idx = tree->count++;
    if (bit < 0) {
        tree->nodes[idx].bit = 0xffu;
        tree->nodes[idx].leaf = prefix;
        tree->nodes[idx].left = 0u;
        tree->nodes[idx].right = 0u;
        return idx;
    }
    tree->nodes[idx].bit = static_cast<uint8_t>(bit);
    tree->nodes[idx].leaf = 0u;
    const uint16_t left = build_select_node(tree, bit - 1, prefix);
    const uint8_t right_prefix = static_cast<uint8_t>(prefix | static_cast<uint8_t>(1u << bit));
    const uint16_t right = build_select_node(tree, bit - 1, right_prefix);
    tree->nodes[idx].left = left;
    tree->nodes[idx].right = right;
    return idx;
}

const SelectTree& select_tree() {
    static const SelectTree tree = []() {
        SelectTree built;
        build_select_node(&built, 3, 0u);
        return built;
    }();
    return tree;
}

uint8_t walk_select_tree(uint8_t nibble) {
    const SelectTree& tree = select_tree();
    uint16_t idx = 0u;
    for (int guard = 0; guard < 8; ++guard) {
        const SelectNode& node = tree.nodes[idx];
        if (node.bit == 0xffu) {
            return node.leaf;
        }
        const bool set = ((static_cast<uint32_t>(nibble) >> node.bit) & 0x1u) != 0u;
        idx = set ? node.right : node.left;
    }
    return 0u;
}

void fill_iq4_xs(float* centers) {
    static const int8_t kValues[kCodebookEntries] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    for (uint32_t i = 0u; i < kCodebookEntries; ++i) {
        centers[i] = static_cast<float>(kValues[i]);
    }
}

void fill_nf4(float* centers) {
    // Exact f32 bits of the public 16-entry normal-float codebook.
    static const uint32_t kBits[kCodebookEntries] = {
        0xbf800000u, 0xbf3239b1u, 0xbf066b30u, 0xbeca32a0u,
        0xbe91a24du, 0xbe3d353fu, 0xbdba7871u, 0x00000000u,
        0x3da2faffu, 0x3e24cae3u, 0x3e7c04ddu, 0x3ead033au,
        0x3ee1a4b8u, 0x3f1007abu, 0x3f3913b3u, 0x3f800000u
    };
    for (uint32_t i = 0u; i < kCodebookEntries; ++i) {
        centers[i] = bits_to_f32(kBits[i]);
    }
}

void fill_bof4(float* centers) {
    for (uint32_t i = 0u; i < kCodebookEntries; ++i) {
        centers[i] = static_cast<float>(static_cast<int32_t>(i) - 8);
    }
}

void fill_fp4(float* centers) {
    for (uint32_t i = 0u; i < kCodebookEntries; ++i) {
        centers[i] = decode_e2m1(static_cast<uint8_t>(i));
    }
}

GenerationProfile make_v5e() {
    GenerationProfile p;
    p.generation = TpuGeneration::V5E;
    p.name = "v5e";
    p.architecture = "v5e";
    p.mxu_m = 128;
    p.mxu_n = 128;
    p.mxus_per_tensorcore = 4;
    p.tensorcores_per_chip = 1;
    p.sparsecores_per_chip = 0;
    p.chiplets_per_chip = 1;
    p.vpu_lanes = 128;
    p.vpu_sublanes = 8;
    p.bf16_tflops = 197;
    p.int8_tops = 393;
    p.fp8_tflops = 0;
    p.hbm_bw_gbps = 819;
    p.ici_bw_gbps = 400;
    p.ici_ports = 4;
    p.d2d_link_multiplier = 0;
    p.ici_topology = IciTopology::TORUS_2D;
    p.hbm_bytes_per_chip = 16ull * kGib;
    p.hbm_bytes_per_chiplet = p.hbm_bytes_per_chip;
    p.vmem_bytes_per_tensorcore = 16ull * kMib;
    p.vmem_bytes_per_chip = 16ull * kMib;
    p.vmem_bytes_per_chiplet = 16ull * kMib;
    p.smem_bytes = 1ull * kMib;
    p.has_sparsecore = false;
    p.supports_int8 = true;
    p.supports_bf16 = true;
    p.supports_fp8 = false;
    p.supports_native_fp8 = false;
    p.supports_fp4 = false;
    p.supports_mxfp4 = false;
    p.supports_native_fp4 = false;
    p.supports_native_s4 = true;
    p.int8_peak_published = true;
    p.fp8_peak_published = false;
    p.valid = true;
    return p;
}

GenerationProfile make_v5p() {
    GenerationProfile p;
    p.generation = TpuGeneration::V5P;
    p.name = "v5p";
    p.architecture = "v5p";
    p.mxu_m = 128;
    p.mxu_n = 128;
    p.mxus_per_tensorcore = 4;
    p.tensorcores_per_chip = 2;
    p.sparsecores_per_chip = 4;
    p.chiplets_per_chip = 1;
    p.vpu_lanes = 128;
    p.vpu_sublanes = 8;
    p.bf16_tflops = 459;
    p.int8_tops = 918;
    p.fp8_tflops = 459;
    p.hbm_bw_gbps = 2765;
    p.ici_bw_gbps = 1200;
    p.ici_ports = 0;
    p.d2d_link_multiplier = 0;
    p.ici_topology = IciTopology::TORUS_3D;
    p.hbm_bytes_per_chip = 95ull * kGib;
    p.hbm_bytes_per_chiplet = p.hbm_bytes_per_chip;
    p.vmem_bytes_per_tensorcore = 16ull * kMib;
    p.vmem_bytes_per_chip = 32ull * kMib;
    p.vmem_bytes_per_chiplet = 32ull * kMib;
    p.smem_bytes = 1ull * kMib;
    p.has_sparsecore = true;
    p.supports_int8 = true;
    p.supports_bf16 = true;
    p.supports_fp8 = true;
    p.supports_native_fp8 = false;
    p.supports_fp4 = false;
    p.supports_mxfp4 = false;
    p.supports_native_fp4 = false;
    p.supports_native_s4 = true;
    p.int8_peak_published = false;
    p.fp8_peak_published = true;
    p.valid = true;
    return p;
}

GenerationProfile make_v6e() {
    GenerationProfile p;
    p.generation = TpuGeneration::V6E;
    p.name = "v6e";
    p.architecture = "Trillium";
    p.mxu_m = 256;
    p.mxu_n = 256;
    p.mxus_per_tensorcore = 2;
    p.tensorcores_per_chip = 1;
    p.sparsecores_per_chip = 2;
    p.chiplets_per_chip = 1;
    p.vpu_lanes = 128;
    p.vpu_sublanes = 8;
    p.bf16_tflops = 918;
    p.int8_tops = 1836;
    p.fp8_tflops = 918;
    p.hbm_bw_gbps = 1638;
    p.ici_bw_gbps = 800;
    p.ici_ports = 4;
    p.d2d_link_multiplier = 0;
    p.ici_topology = IciTopology::TORUS_2D;
    p.hbm_bytes_per_chip = 32ull * kGib;
    p.hbm_bytes_per_chiplet = p.hbm_bytes_per_chip;
    p.vmem_bytes_per_tensorcore = 32ull * kMib;
    p.vmem_bytes_per_chip = 32ull * kMib;
    p.vmem_bytes_per_chiplet = 32ull * kMib;
    p.smem_bytes = 1ull * kMib;
    p.has_sparsecore = true;
    p.supports_int8 = true;
    p.supports_bf16 = true;
    p.supports_fp8 = true;
    p.supports_native_fp8 = false;
    p.supports_fp4 = false;
    p.supports_mxfp4 = false;
    p.supports_native_fp4 = false;
    p.supports_native_s4 = true;
    p.int8_peak_published = true;
    p.fp8_peak_published = true;
    p.valid = true;
    return p;
}

GenerationProfile make_tpu7x() {
    GenerationProfile p;
    p.generation = TpuGeneration::TPU7X;
    p.name = "tpu7x";
    p.architecture = "Ironwood";
    p.mxu_m = 256;
    p.mxu_n = 256;
    p.mxus_per_tensorcore = 2;
    p.tensorcores_per_chip = 2;
    p.sparsecores_per_chip = 4;
    p.chiplets_per_chip = 2;
    p.vpu_lanes = 128;
    p.vpu_sublanes = 8;
    p.bf16_tflops = 2307;
    p.int8_tops = 4614;
    p.fp8_tflops = 4614;
    p.hbm_bw_gbps = 7380;
    p.ici_bw_gbps = 1200;
    p.ici_ports = 0;
    p.d2d_link_multiplier = 6;
    p.ici_topology = IciTopology::TORUS_3D;
    p.hbm_bytes_per_chiplet = 96ull * kGib;
    p.hbm_bytes_per_chip = 192ull * kGib;
    p.vmem_bytes_per_tensorcore = 64ull * kMib;
    p.vmem_bytes_per_chiplet = 64ull * kMib;
    p.vmem_bytes_per_chip = 128ull * kMib;
    p.smem_bytes = 1ull * kMib;
    p.has_sparsecore = true;
    p.supports_int8 = true;
    p.supports_bf16 = true;
    p.supports_fp8 = true;
    p.supports_native_fp8 = true;
    p.supports_fp4 = false;
    p.supports_mxfp4 = false;
    p.supports_native_fp4 = false;
    p.supports_native_s4 = false;
    p.int8_peak_published = false;
    p.fp8_peak_published = true;
    p.valid = true;
    return p;
}

bool profile_ready(const GenerationProfile& profile) {
    return profile.valid && profile.mxu_m > 0 && profile.mxu_n > 0 &&
           profile.mxus_per_tensorcore > 0 && profile.tensorcores_per_chip > 0 &&
           profile.chiplets_per_chip > 0 && profile.vpu_lanes > 0 &&
           profile.vpu_sublanes > 0 && profile.hbm_bw_gbps > 0 &&
           profile.bf16_tflops > 0 && profile.vmem_bytes_per_chip > 0;
}

bool valid_codebook_format(CodebookFormat format) {
    switch (format) {
        case CodebookFormat::IQ4_XS:
        case CodebookFormat::NF4:
        case CodebookFormat::BOF4:
        case CodebookFormat::FP4_MXFP4:
            return true;
    }
    return false;
}

bool valid_codebook_path(CodebookPath path) {
    switch (path) {
        case CodebookPath::LUT:
        case CodebookPath::SELECT_TREE:
        case CodebookPath::NATIVE_FP4:
            return true;
    }
    return false;
}

bool paged_plan_consistent(const PagedKvPlan& plan) {
    if (!plan.ok || plan.page_size == 0u || plan.kv_dim == 0u || plan.num_pages == 0u ||
        plan.num_sequences == 0u || plan.block_stride == 0u) {
        return false;
    }
    if (plan.seq_len.size() != static_cast<size_t>(plan.num_sequences)) {
        return false;
    }
    if (plan.seq_offset.size() != static_cast<size_t>(plan.num_sequences) + 1u) {
        return false;
    }
    const uint64_t expected_entries =
        static_cast<uint64_t>(plan.num_sequences) * plan.block_stride;
    if (expected_entries > 0xffffffffull ||
        plan.block_table.size() != static_cast<size_t>(expected_entries)) {
        return false;
    }
    if (expected_entries > kMaxBlockTableEntries) {
        return false;
    }
    uint64_t cursor = 0u;
    for (uint32_t seq = 0u; seq < plan.num_sequences; ++seq) {
        if (plan.seq_offset[seq] != static_cast<uint32_t>(cursor)) {
            return false;
        }
        const uint32_t len = plan.seq_len[seq];
        if (len == 0u) {
            return false;
        }
        const uint64_t pages =
            (static_cast<uint64_t>(len) + plan.page_size - 1u) / plan.page_size;
        if (pages > plan.block_stride) {
            return false;
        }
        for (uint64_t page = 0u; page < pages; ++page) {
            const uint32_t id =
                plan.block_table[static_cast<size_t>(seq) * plan.block_stride + page];
            if (id >= plan.num_pages) {
                return false;
            }
        }
        cursor += len;
        if (cursor > 0xffffffffull) {
            return false;
        }
    }
    if (plan.seq_offset[plan.num_sequences] != static_cast<uint32_t>(cursor)) {
        return false;
    }
    if (plan.total_tokens != static_cast<uint32_t>(cursor)) {
        return false;
    }
    return true;
}

bool moe_plan_consistent(const MoeRoutePlan& plan) {
    if (!plan.ok || plan.num_tokens == 0u || plan.num_experts == 0u || plan.top_k == 0u ||
        plan.hidden_dim == 0u) {
        return false;
    }
    const uint64_t assign = static_cast<uint64_t>(plan.num_tokens) * plan.top_k;
    if (assign > kMaxMoeAssignmentEntries ||
        plan.assignment.size() != static_cast<size_t>(assign) ||
        plan.scatter_index.size() != static_cast<size_t>(assign)) {
        return false;
    }
    const uint64_t compact = static_cast<uint64_t>(plan.num_experts) * plan.capacity;
    if (compact > kMaxMoeCompactEntries ||
        plan.compact_tokens.size() != static_cast<size_t>(compact)) {
        return false;
    }
    if (plan.expert_counts.size() != static_cast<size_t>(plan.num_experts)) {
        return false;
    }
    for (uint32_t expert = 0u; expert < plan.num_experts; ++expert) {
        if (plan.expert_counts[expert] > plan.capacity) {
            return false;
        }
    }
    for (size_t i = 0u; i < compact; ++i) {
        const int32_t token = plan.compact_tokens[i];
        if (token < -1 || token >= static_cast<int32_t>(plan.num_tokens)) {
            return false;
        }
    }
    for (size_t i = 0u; i < assign; ++i) {
        const int32_t index = plan.scatter_index[i];
        if (index < -1 || static_cast<uint64_t>(static_cast<uint32_t>(index)) >= compact) {
            if (index != -1) {
                return false;
            }
        }
    }
    return true;
}

uint32_t context_length(const ServingRequest& request, RequestPhase phase) {
    if (phase == RequestPhase::PREFILL) {
        return request.prompt_tokens;
    }
    const uint32_t prompt = request.prompt_tokens;
    const uint32_t generated = request.generated_tokens;
    if (prompt > 0xffffffffu - generated) {
        return 0xffffffffu;
    }
    return prompt + generated;
}

bool resolve_phase(const ServingRequest& request, RequestPhase* phase, const char** err) {
    if (request.prefix_len > 0u && request.prefix == nullptr) {
        return fail(err, "prefix length set without prefix bytes");
    }
    if (request.draft_accepted > request.draft_tokens) {
        return fail(err, "draft_accepted exceeds draft_tokens");
    }
    if (request.generated_tokens == 0u) {
        if (request.prompt_tokens == 0u) {
            return fail(err, "request needs prompt tokens or generated tokens");
        }
        *phase = RequestPhase::PREFILL;
        return true;
    }
    *phase = RequestPhase::DECODE;
    return true;
}

}  // namespace

GenerationProfile generation_profile(TpuGeneration generation) {
    switch (generation) {
        case TpuGeneration::V5E: return make_v5e();
        case TpuGeneration::V5P: return make_v5p();
        case TpuGeneration::V6E: return make_v6e();
        case TpuGeneration::TPU7X: return make_tpu7x();
    }
    GenerationProfile invalid;
    return invalid;
}

bool parse_generation(const char* text, TpuGeneration* out) {
    if (text == nullptr || out == nullptr || text[0] == '\0') {
        return false;
    }
    std::string lower;
    lower.reserve(64u);
    for (const char* cursor = text; *cursor != '\0' && lower.size() < 128u; ++cursor) {
        lower.push_back(ascii_lower(*cursor));
    }
    if (contains_text(lower, "tpu7x") || contains_text(lower, "ironwood")) {
        *out = TpuGeneration::TPU7X;
        return true;
    }
    if (contains_text(lower, "ct6e") || contains_text(lower, "v6e") ||
        contains_text(lower, "trillium") || contains_text(lower, "v6")) {
        *out = TpuGeneration::V6E;
        return true;
    }
    if (contains_text(lower, "ct5p") || contains_text(lower, "v5p")) {
        *out = TpuGeneration::V5P;
        return true;
    }
    if (contains_text(lower, "ct5lp") || contains_text(lower, "v5e") ||
        contains_text(lower, "v5-lite") || contains_text(lower, "v5lite")) {
        *out = TpuGeneration::V5E;
        return true;
    }
    return false;
}

const char* ici_topology_name(IciTopology topology) {
    switch (topology) {
        case IciTopology::TORUS_2D: return "torus_2d";
        case IciTopology::TORUS_3D: return "torus_3d";
    }
    return "invalid";
}

bool generation_supports_quant(const GenerationProfile& profile, NativeQuant quant) {
    switch (quant) {
        case NativeQuant::INT8: return profile.supports_int8;
        case NativeQuant::BF16: return profile.supports_bf16;
        case NativeQuant::FP8: return profile.supports_fp8;
        case NativeQuant::FP4: return profile.supports_fp4;
        case NativeQuant::MXFP4: return profile.supports_mxfp4;
    }
    return false;
}

RooflineKnees roofline_knees(const GenerationProfile& profile) {
    RooflineKnees knees;
    if (!profile_ready(profile)) {
        return knees;
    }
    const double bf16_flops = static_cast<double>(profile.bf16_tflops) * 1.0e12;
    const double mxus = static_cast<double>(profile.mxus_per_tensorcore) *
                        static_cast<double>(profile.tensorcores_per_chip);
    const double lattice = mxus * 2.0 * static_cast<double>(profile.mxu_m) *
                           static_cast<double>(profile.mxu_n);
    knees.mxu_bf16_flops_per_s = bf16_flops;
    knees.clock_hz = bf16_flops / lattice;
    knees.vpu_bf16_flops_per_s =
        static_cast<double>(profile.tensorcores_per_chip) *
        static_cast<double>(profile.vpu_lanes) *
        static_cast<double>(profile.vpu_sublanes) * 2.0 * knees.clock_hz;
    knees.hbm_bytes_per_s = static_cast<double>(profile.hbm_bw_gbps) * 1.0e9;
    knees.mxu_hbm_knee_flops_per_byte = bf16_flops / knees.hbm_bytes_per_s;
    knees.vpu_hbm_knee_flops_per_byte = knees.vpu_bf16_flops_per_s / knees.hbm_bytes_per_s;
    if (profile.int8_tops > 0) {
        knees.mxu_int8_ops_per_s = static_cast<double>(profile.int8_tops) * 1.0e12;
        knees.int8_hbm_knee_ops_per_byte = knees.mxu_int8_ops_per_s / knees.hbm_bytes_per_s;
    }
    return knees;
}

const char* offload_unit_name(OffloadUnit unit) {
    switch (unit) {
        case OffloadUnit::MXU: return "mxu";
        case OffloadUnit::VPU: return "vpu";
        case OffloadUnit::SPARSECORE: return "sparsecore";
    }
    return "invalid";
}

const char* forced_sparsecore_error(TpuGeneration generation) {
    if (generation == TpuGeneration::V5E) {
        return "v5e has no SparseCore; refusing forced SparseCore dispatch";
    }
    return "generation has no SparseCore; refusing forced SparseCore dispatch";
}

OffloadDecision decide_offload(const GenerationProfile& profile,
                               ServingOpKind kind,
                               const IntensitySample& sample,
                               DispatchMode mode) {
    OffloadDecision decision;
    if (!profile_ready(profile)) {
        decision.error = "generation profile is incomplete";
        return decision;
    }
    if (!is_finite(sample.flops) || !is_finite(sample.hbm_bytes) ||
        !is_finite(sample.working_set_bytes) || sample.flops < 0.0 ||
        sample.hbm_bytes < 0.0 || sample.working_set_bytes < 0.0) {
        decision.error = "intensity sample must be finite and non-negative";
        return decision;
    }
    const RooflineKnees knees = roofline_knees(profile);
    if (sample.hbm_bytes > 0.0) {
        decision.arithmetic_intensity = sample.flops / sample.hbm_bytes;
    } else if (sample.flops > 0.0) {
        decision.arithmetic_intensity = 1.0e300;
    }
    decision.mxu_hbm_knee = knees.mxu_hbm_knee_flops_per_byte;
    decision.vpu_hbm_knee = knees.vpu_hbm_knee_flops_per_byte;

    if (kind == ServingOpKind::DENSE_MATMUL) {
        if (mode == DispatchMode::FORCE_SPARSECORE) {
            decision.error = "dense matmul cannot be forced onto SparseCore";
            return decision;
        }
        decision.unit = OffloadUnit::MXU;
        decision.compute_bound = decision.arithmetic_intensity >= decision.mxu_hbm_knee;
        decision.hbm_bound = !decision.compute_bound;
        decision.ok = true;
        return decision;
    }

    if (mode == DispatchMode::FORCE_SPARSECORE && !profile.has_sparsecore) {
        decision.error = forced_sparsecore_error(profile.generation);
        return decision;
    }

    const bool fits_vmem = sample.working_set_bytes <= static_cast<double>(profile.vmem_bytes_per_chip);
    const bool below_vpu_knee = decision.arithmetic_intensity < decision.vpu_hbm_knee;
    if (mode == DispatchMode::FORCE_VPU || !profile.has_sparsecore) {
        decision.unit = OffloadUnit::VPU;
    } else if (mode == DispatchMode::FORCE_SPARSECORE) {
        decision.unit = OffloadUnit::SPARSECORE;
    } else if (fits_vmem || !below_vpu_knee) {
        decision.unit = OffloadUnit::VPU;
    } else {
        decision.unit = OffloadUnit::SPARSECORE;
    }
    decision.vmem_resident = decision.unit == OffloadUnit::VPU && fits_vmem;
    decision.compute_bound = decision.unit == OffloadUnit::VPU && !below_vpu_knee;
    decision.hbm_bound = !decision.compute_bound && !decision.vmem_resident;
    decision.ok = true;
    return decision;
}

IntensitySample matmul_intensity(int64_t m, int64_t k, int64_t n, uint32_t elem_bytes) {
    IntensitySample sample;
    if (m <= 0 || k <= 0 || n <= 0 || elem_bytes == 0u) {
        sample.flops = -1.0;
        return sample;
    }
    const double md = static_cast<double>(m);
    const double kd = static_cast<double>(k);
    const double nd = static_cast<double>(n);
    sample.flops = 2.0 * md * kd * nd;
    const double elements = md * kd + kd * nd + md * nd;
    sample.hbm_bytes = elements * static_cast<double>(elem_bytes);
    sample.working_set_bytes = sample.hbm_bytes;
    return sample;
}

CodebookDescriptor codebook_descriptor(CodebookFormat format) {
    CodebookDescriptor descriptor;
    descriptor.format = format;
    switch (format) {
        case CodebookFormat::IQ4_XS:
            descriptor.name = "iq4_xs";
            descriptor.group_size = 32u;
            fill_iq4_xs(descriptor.centers);
            break;
        case CodebookFormat::NF4:
            descriptor.name = "nf4";
            descriptor.group_size = 64u;
            fill_nf4(descriptor.centers);
            break;
        case CodebookFormat::BOF4:
            descriptor.name = "bof4";
            descriptor.group_size = 32u;
            fill_bof4(descriptor.centers);
            break;
        case CodebookFormat::FP4_MXFP4:
            descriptor.name = "fp4_mxfp4";
            descriptor.group_size = 32u;
            fill_fp4(descriptor.centers);
            break;
    }
    return descriptor;
}

CodebookLowering codebook_lowering(const GenerationProfile& profile, CodebookFormat format) {
    if (format == CodebookFormat::FP4_MXFP4 && profile.supports_native_fp4) {
        return CodebookLowering::NATIVE_FP4;
    }
    if (profile.mxu_m >= 256 && profile.mxu_n >= 256) {
        return CodebookLowering::VPERM;
    }
    return CodebookLowering::VREG_SELECT_TREE;
}

const char* codebook_lowering_name(CodebookLowering lowering) {
    switch (lowering) {
        case CodebookLowering::VREG_SELECT_TREE: return "vreg_select_tree";
        case CodebookLowering::VPERM: return "vperm";
        case CodebookLowering::NATIVE_FP4: return "native_fp4";
    }
    return "invalid";
}

const char* codebook_format_name(CodebookFormat format) {
    return codebook_descriptor(format).name;
}

uint8_t codebook_select_tree_index(uint8_t nibble) {
    return walk_select_tree(static_cast<uint8_t>(nibble & 0x0fu));
}

bool dequant_codebook(CodebookFormat format,
                      CodebookPath path,
                      const uint8_t* packed,
                      uint32_t n_values,
                      float scale,
                      float* out,
                      const char** err) {
    if (n_values > 0u && (packed == nullptr || out == nullptr)) {
        return fail(err, "dequant buffers are required");
    }
    if (out == nullptr && n_values == 0u) {
        return true;
    }
    if (!valid_codebook_format(format) || !valid_codebook_path(path)) {
        return fail(err, "unknown codebook format or path");
    }
    if (!is_finite(static_cast<double>(scale))) {
        return fail(err, "codebook scale must be finite");
    }
    if (path == CodebookPath::NATIVE_FP4 && format != CodebookFormat::FP4_MXFP4) {
        return fail(err, "native FP4 dequant applies only to FP4/MXFP4");
    }
    const CodebookDescriptor descriptor = codebook_descriptor(format);
    for (uint32_t i = 0u; i < n_values; ++i) {
        const uint8_t byte = packed[i >> 1];
        const uint8_t nibble = (i & 1u) != 0u ? static_cast<uint8_t>(byte >> 4)
                                              : static_cast<uint8_t>(byte & 0x0fu);
        float center = 0.0f;
        if (path == CodebookPath::NATIVE_FP4) {
            center = decode_e2m1(nibble);
        } else if (path == CodebookPath::SELECT_TREE) {
            center = descriptor.centers[walk_select_tree(nibble)];
        } else {
            center = descriptor.centers[nibble];
        }
        out[i] = center * scale;
    }
    return true;
}

bool mxfp4_e8m0_scale(uint8_t exponent, float* out_scale, const char** err) {
    if (out_scale == nullptr) {
        return fail(err, "scale output is required");
    }
    if (exponent == 0xffu) {
        return fail(err, "E8M0 exponent 0xFF is NaN");
    }
    if (exponent == 0u) {
        *out_scale = bits_to_f32(0x00400000u);
        return true;
    }
    *out_scale = bits_to_f32(static_cast<uint32_t>(exponent) << 23);
    return true;
}

bool plan_paged_kv(const PagedKvRequest& request, PagedKvPlan* out) {
    if (out == nullptr) {
        return false;
    }
    *out = PagedKvPlan{};
    const GenerationProfile profile = generation_profile(request.generation);
    if (!profile.valid) {
        out->error = "unknown generation";
        return false;
    }
    if (request.page_size == 0u || request.page_size > kMaxPageSize ||
        request.kv_dim == 0u || request.kv_dim > kMaxKvDim ||
        request.num_sequences == 0u || request.num_sequences > kMaxSequences ||
        request.seq_lens == nullptr) {
        out->error = "paged KV request is out of range";
        return false;
    }

    uint32_t stride = 0u;
    uint64_t total_tokens = 0u;
    uint64_t total_pages = 0u;
    for (uint32_t seq = 0u; seq < request.num_sequences; ++seq) {
        const uint32_t len = request.seq_lens[seq];
        if (len == 0u) {
            out->error = "sequence length must be positive";
            return false;
        }
        const uint64_t pages =
            (static_cast<uint64_t>(len) + request.page_size - 1u) / request.page_size;
        if (pages > 0xffffffffu) {
            out->error = "sequence page count overflows";
            return false;
        }
        if (static_cast<uint32_t>(pages) > stride) {
            stride = static_cast<uint32_t>(pages);
        }
        total_pages += pages;
        total_tokens += len;
    }
    if (total_tokens > kMaxTotalTokens || total_pages > kMaxTotalTokens || total_pages == 0u) {
        out->error = "paged KV working set is out of range";
        return false;
    }
    const uint64_t block_entries =
        static_cast<uint64_t>(request.num_sequences) * stride;
    if (block_entries > kMaxBlockTableEntries) {
        out->error = "paged KV block table is out of range";
        return false;
    }
    const uint64_t page_bytes = static_cast<uint64_t>(request.page_size) *
                                static_cast<uint64_t>(request.kv_dim) * sizeof(float);
    if (page_bytes == 0u || total_pages > kMaxWorkingSetBytes / page_bytes) {
        out->error = "paged KV byte count overflows";
        return false;
    }
    const uint64_t working = total_pages * page_bytes;
    IntensitySample sample;
    sample.flops = 0.0;
    sample.hbm_bytes = static_cast<double>(working);
    sample.working_set_bytes = sample.hbm_bytes;
    const OffloadDecision decision =
        decide_offload(profile, ServingOpKind::PAGED_KV_GATHER, sample, request.dispatch);
    if (!decision.ok) {
        out->error = decision.error;
        return false;
    }

    out->page_size = request.page_size;
    out->kv_dim = request.kv_dim;
    out->num_sequences = request.num_sequences;
    out->num_pages = static_cast<uint32_t>(total_pages);
    out->block_stride = stride;
    out->total_tokens = static_cast<uint32_t>(total_tokens);
    out->unit = decision.unit;
    out->vmem_resident = decision.vmem_resident;
    out->seq_len.assign(request.seq_lens, request.seq_lens + request.num_sequences);
    out->seq_offset.assign(static_cast<size_t>(request.num_sequences) + 1u, 0u);
    out->block_table.assign(static_cast<size_t>(request.num_sequences) * stride, kInvalidPage);

    uint32_t next_page = 0u;
    uint32_t cursor = 0u;
    for (uint32_t seq = 0u; seq < request.num_sequences; ++seq) {
        out->seq_offset[seq] = cursor;
        const uint32_t len = out->seq_len[seq];
        const uint32_t pages = static_cast<uint32_t>(
            (static_cast<uint64_t>(len) + request.page_size - 1u) / request.page_size);
        for (uint32_t page = 0u; page < pages; ++page) {
            out->block_table[static_cast<size_t>(seq) * stride + page] = next_page++;
        }
        cursor += len;
    }
    out->seq_offset[request.num_sequences] = cursor;
    out->ok = true;
    return true;
}

bool paged_plan_ready(const PagedKvPlan& plan, const char** err) {
    if (!paged_plan_consistent(plan)) {
        return fail(err, "paged KV plan is not ready");
    }
    return true;
}

bool paged_kv_pack(const PagedKvPlan& plan, const float* tokens, float* pages, const char** err) {
    if (!paged_plan_ready(plan, err)) {
        return false;
    }
    if (tokens == nullptr || pages == nullptr) {
        return fail(err, "paged KV buffers are required");
    }
    const uint64_t page_floats = static_cast<uint64_t>(plan.num_pages) *
                                 static_cast<uint64_t>(plan.page_size) *
                                 static_cast<uint64_t>(plan.kv_dim);
    std::memset(pages, 0, static_cast<size_t>(page_floats) * sizeof(float));
    for (uint32_t seq = 0u; seq < plan.num_sequences; ++seq) {
        const uint32_t len = plan.seq_len[seq];
        for (uint32_t token = 0u; token < len; ++token) {
            const uint32_t page_slot = token / plan.page_size;
            const uint32_t page = plan.block_table[static_cast<size_t>(seq) * plan.block_stride + page_slot];
            const uint32_t offset = token % plan.page_size;
            const size_t src_index =
                (static_cast<size_t>(plan.seq_offset[seq]) + token) *
                static_cast<size_t>(plan.kv_dim);
            const size_t dst_index =
                (static_cast<size_t>(page) * static_cast<size_t>(plan.page_size) + offset) *
                static_cast<size_t>(plan.kv_dim);
            const float* src = tokens + src_index;
            float* dst = pages + dst_index;
            std::memcpy(dst, src, static_cast<size_t>(plan.kv_dim) * sizeof(float));
        }
    }
    return true;
}

bool paged_kv_gather(const PagedKvPlan& plan, const float* pages, float* tokens, const char** err) {
    if (!paged_plan_ready(plan, err)) {
        return false;
    }
    if (pages == nullptr || tokens == nullptr) {
        return fail(err, "paged KV buffers are required");
    }
    for (uint32_t seq = 0u; seq < plan.num_sequences; ++seq) {
        const uint32_t len = plan.seq_len[seq];
        for (uint32_t token = 0u; token < len; ++token) {
            const uint32_t page_slot = token / plan.page_size;
            const uint32_t page = plan.block_table[static_cast<size_t>(seq) * plan.block_stride + page_slot];
            const uint32_t offset = token % plan.page_size;
            const size_t src_index =
                (static_cast<size_t>(page) * static_cast<size_t>(plan.page_size) + offset) *
                static_cast<size_t>(plan.kv_dim);
            const size_t dst_index =
                (static_cast<size_t>(plan.seq_offset[seq]) + token) *
                static_cast<size_t>(plan.kv_dim);
            const float* src = pages + src_index;
            float* dst = tokens + dst_index;
            std::memcpy(dst, src, static_cast<size_t>(plan.kv_dim) * sizeof(float));
        }
    }
    return true;
}

bool paged_kv_scatter(const PagedKvPlan& plan, const float* tokens, float* pages, const char** err) {
    return paged_kv_pack(plan, tokens, pages, err);
}

bool plan_moe_route(const MoeRouteRequest& request, MoeRoutePlan* out) {
    if (out == nullptr) {
        return false;
    }
    *out = MoeRoutePlan{};
    const GenerationProfile profile = generation_profile(request.generation);
    if (!profile.valid) {
        out->error = "unknown generation";
        return false;
    }
    if (request.num_tokens == 0u || request.num_tokens > kMaxMoeTokens ||
        request.num_experts == 0u || request.num_experts > kMaxExperts ||
        request.top_k == 0u || request.top_k > kMaxTopK ||
        request.top_k > request.num_experts || request.hidden_dim == 0u ||
        request.scores == nullptr) {
        out->error = "MoE route request is out of range";
        return false;
    }
    if (!is_finite(request.capacity_factor) || request.capacity_factor < 0.0) {
        out->error = "capacity factor must be finite and non-negative";
        return false;
    }
    const size_t score_count = static_cast<size_t>(request.num_tokens) * request.num_experts;
    for (size_t i = 0u; i < score_count; ++i) {
        if (!is_finite(static_cast<double>(request.scores[i]))) {
            out->error = "MoE scores must be finite";
            return false;
        }
    }
    bool overflow = false;
    const double raw = request.capacity_factor * static_cast<double>(request.num_tokens) *
                       static_cast<double>(request.top_k) /
                       static_cast<double>(request.num_experts);
    const uint32_t capacity = positive_ceil_u32(raw, &overflow);
    if (overflow) {
        out->error = "expert capacity overflows";
        return false;
    }
    const uint64_t hidden_bytes = static_cast<uint64_t>(request.num_tokens) *
                                  static_cast<uint64_t>(request.hidden_dim) * sizeof(float);
    if (hidden_bytes == 0u || hidden_bytes > kMaxWorkingSetBytes) {
        out->error = "MoE hidden working set is out of range";
        return false;
    }
    IntensitySample sample;
    sample.flops = 0.0;
    sample.hbm_bytes = static_cast<double>(hidden_bytes) * 2.0;
    sample.working_set_bytes = static_cast<double>(hidden_bytes);
    const OffloadDecision decision =
        decide_offload(profile, ServingOpKind::MOE_SCATTER_GATHER, sample, request.dispatch);
    if (!decision.ok) {
        out->error = decision.error;
        return false;
    }

    const uint64_t assign_count_u64 =
        static_cast<uint64_t>(request.num_tokens) * request.top_k;
    const uint64_t compact_count_u64 =
        static_cast<uint64_t>(request.num_experts) * capacity;
    if (assign_count_u64 > kMaxMoeAssignmentEntries ||
        compact_count_u64 > kMaxMoeCompactEntries) {
        out->error = "MoE route tables are out of range";
        return false;
    }
    const size_t assign_count = static_cast<size_t>(assign_count_u64);
    const size_t compact_count = static_cast<size_t>(compact_count_u64);
    out->num_tokens = request.num_tokens;
    out->num_experts = request.num_experts;
    out->top_k = request.top_k;
    out->capacity = capacity;
    out->hidden_dim = request.hidden_dim;
    out->unit = decision.unit;
    out->vmem_resident = decision.vmem_resident;
    out->assignment.assign(assign_count, -1);
    out->scatter_index.assign(assign_count, -1);
    out->compact_tokens.assign(compact_count, -1);
    out->expert_counts.assign(request.num_experts, 0u);

    std::vector<uint8_t> chosen(request.num_experts, 0u);
    for (uint32_t token = 0u; token < request.num_tokens; ++token) {
        std::fill(chosen.begin(), chosen.end(), 0u);
        const float* row = request.scores + static_cast<size_t>(token) * request.num_experts;
        for (uint32_t rank = 0u; rank < request.top_k; ++rank) {
            int32_t best = -1;
            float best_score = 0.0f;
            for (uint32_t expert = 0u; expert < request.num_experts; ++expert) {
                if (chosen[expert] != 0u) {
                    continue;
                }
                const float score = row[expert];
                if (best < 0 || score > best_score || (score == best_score && static_cast<int32_t>(expert) < best)) {
                    best = static_cast<int32_t>(expert);
                    best_score = score;
                }
            }
            if (best < 0) {
                out->error = "failed to select an expert";
                *out = MoeRoutePlan{};
                out->error = "failed to select an expert";
                return false;
            }
            chosen[static_cast<uint32_t>(best)] = 1u;
            const size_t slot = static_cast<size_t>(token) * request.top_k + rank;
            const uint32_t expert = static_cast<uint32_t>(best);
            int32_t existing = -1;
            const uint32_t count = out->expert_counts[expert];
            const size_t base = static_cast<size_t>(expert) * capacity;
            for (uint32_t local = 0u; local < count; ++local) {
                if (out->compact_tokens[base + local] == static_cast<int32_t>(token)) {
                    existing = static_cast<int32_t>(base + local);
                    break;
                }
            }
            if (existing >= 0) {
                out->assignment[slot] = best;
                out->scatter_index[slot] = existing;
                continue;
            }
            if (count >= capacity) {
                out->dropped += 1u;
                continue;
            }
            out->compact_tokens[base + count] = static_cast<int32_t>(token);
            out->expert_counts[expert] = count + 1u;
            out->assignment[slot] = best;
            out->scatter_index[slot] = static_cast<int32_t>(base + count);
        }
    }
    out->ok = true;
    return true;
}

bool moe_apply_reference(const MoeRoutePlan& plan,
                         const float* token_hidden,
                         float* token_out,
                         const char** err) {
    if (!moe_plan_consistent(plan)) {
        return fail(err, "MoE plan is not ready");
    }
    if (token_hidden == nullptr || token_out == nullptr) {
        return fail(err, "MoE hidden buffers are required");
    }
    const uint32_t hidden = plan.hidden_dim;
    const size_t compact_count = plan.compact_tokens.size();
    const uint64_t workspace_floats =
        static_cast<uint64_t>(compact_count) * static_cast<uint64_t>(hidden);
    if (workspace_floats > kMaxMoeWorkspaceFloats) {
        return fail(err, "MoE workspace is out of range");
    }
    std::vector<float> workspace(static_cast<size_t>(workspace_floats), 0.0f);
    for (uint32_t expert = 0u; expert < plan.num_experts; ++expert) {
        const float weight = static_cast<float>(expert + 1u);
        const size_t base = static_cast<size_t>(expert) * plan.capacity;
        for (uint32_t local = 0u; local < plan.expert_counts[expert]; ++local) {
            const int32_t token = plan.compact_tokens[base + local];
            if (token < 0 || static_cast<uint32_t>(token) >= plan.num_tokens) {
                return fail(err, "compact expert slot is empty");
            }
            const float* src = token_hidden + static_cast<size_t>(token) * hidden;
            float* dst = workspace.data() + (base + local) * hidden;
            for (uint32_t lane = 0u; lane < hidden; ++lane) {
                dst[lane] = src[lane] * weight;
            }
        }
    }
    const size_t token_floats = static_cast<size_t>(plan.num_tokens) * hidden;
    std::fill(token_out, token_out + token_floats, 0.0f);
    for (uint32_t token = 0u; token < plan.num_tokens; ++token) {
        float* dst = token_out + static_cast<size_t>(token) * hidden;
        for (uint32_t rank = 0u; rank < plan.top_k; ++rank) {
            const int32_t index = plan.scatter_index[static_cast<size_t>(token) * plan.top_k + rank];
            if (index < 0) {
                continue;
            }
            const float* src = workspace.data() + static_cast<size_t>(index) * hidden;
            for (uint32_t lane = 0u; lane < hidden; ++lane) {
                dst[lane] += src[lane];
            }
        }
    }
    return true;
}

SliceTopology slice_topology(SliceShape shape) {
    SliceTopology topology;
    switch (shape) {
        case SliceShape::SLICE_1X1:
            topology.shape = shape;
            topology.dim_x = 1u;
            topology.dim_y = 1u;
            topology.chiplets_per_chip = 1u;
            topology.name = "1x1";
            return topology;
        case SliceShape::SLICE_2X2:
            topology.shape = shape;
            topology.dim_x = 2u;
            topology.dim_y = 2u;
            topology.chiplets_per_chip = 1u;
            topology.name = "2x2";
            return topology;
        case SliceShape::SLICE_2X4:
            topology.shape = shape;
            topology.dim_x = 2u;
            topology.dim_y = 4u;
            topology.chiplets_per_chip = 1u;
            topology.name = "2x4";
            return topology;
        case SliceShape::TPU7X_DUAL_CHIPLET:
            topology.shape = shape;
            topology.dim_x = 1u;
            topology.dim_y = 1u;
            topology.chiplets_per_chip = 2u;
            topology.name = "tpu7x-dual-chiplet";
            return topology;
    }
    return topology;
}

uint64_t fnv1a64(const void* data, size_t size) {
    uint64_t hash = 14695981039346656037ull;
    if (data == nullptr) {
        return hash;
    }
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0u; i < size; ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ull;
    }
    return hash;
}

uint64_t request_prefix_hash(const ServingRequest& request) {
    if (request.prefix != nullptr && request.prefix_len > 0u) {
        return fnv1a64(request.prefix, request.prefix_len);
    }
    uint8_t bytes[8];
    uint64_t id = request.request_id;
    for (int lane = 0; lane < 8; ++lane) {
        bytes[lane] = static_cast<uint8_t>(id & 0xffu);
        id >>= 8;
    }
    return fnv1a64(bytes, 8u);
}

uint32_t length_bucket(uint32_t tokens) {
    static const uint32_t kBounds[] = {128u, 512u, 2048u, 8192u};
    for (uint32_t bucket = 0u; bucket < 4u; ++bucket) {
        if (tokens <= kBounds[bucket]) {
            return bucket;
        }
    }
    return 4u;
}

bool place_prefix(const SliceTopology& topology, uint64_t prefix_hash, ChipPlacement* out) {
    if (out == nullptr) {
        return false;
    }
    const uint32_t devices = slice_device_count(topology);
    if (devices == 0u || topology.dim_x == 0u || topology.chiplets_per_chip == 0u) {
        return false;
    }
    const uint32_t device = static_cast<uint32_t>(prefix_hash % devices);
    const uint32_t package = device / topology.chiplets_per_chip;
    out->device = device;
    out->package = package;
    out->chiplet = device % topology.chiplets_per_chip;
    out->chip_x = package % topology.dim_x;
    out->chip_y = package / topology.dim_x;
    return true;
}

bool d2d_buddy(const SliceTopology& topology, const ChipPlacement& place, ChipPlacement* buddy) {
    if (buddy == nullptr || topology.chiplets_per_chip != 2u) {
        return false;
    }
    const uint32_t devices = slice_device_count(topology);
    if (devices == 0u || place.device >= devices || place.chiplet > 1u) {
        return false;
    }
    const uint64_t packages =
        static_cast<uint64_t>(topology.dim_x) * static_cast<uint64_t>(topology.dim_y);
    if (static_cast<uint64_t>(place.package) >= packages) {
        return false;
    }
    if (place.chip_x >= topology.dim_x || place.chip_y >= topology.dim_y) {
        return false;
    }
    *buddy = place;
    buddy->chiplet = place.chiplet ^ 1u;
    buddy->device = place.package * topology.chiplets_per_chip + buddy->chiplet;
    return true;
}

bool schedule_serving_step(const SliceTopology& topology,
                           const ServingRequest* requests,
                           size_t request_count,
                           const ScheduleLimits& limits,
                           ScheduleStep* out) {
    if (out == nullptr) {
        return false;
    }
    *out = ScheduleStep{};
    if (slice_device_count(topology) == 0u) {
        out->error = "slice topology has no devices";
        return false;
    }
    if (request_count > kMaxScheduleRequests) {
        out->error = "too many requests in one step";
        return false;
    }
    if (request_count > 0u && requests == nullptr) {
        out->error = "request list is required";
        return false;
    }

    struct Order {
        int phase_rank = 0;
        uint32_t bucket = 0;
        uint32_t length = 0;
        uint64_t request_id = 0;
        size_t index = 0;
        RequestPhase phase = RequestPhase::PREFILL;
    };
    std::vector<Order> order;
    order.reserve(request_count);
    for (size_t index = 0u; index < request_count; ++index) {
        RequestPhase phase = RequestPhase::PREFILL;
        if (!resolve_phase(requests[index], &phase, &out->error)) {
            *out = ScheduleStep{};
            resolve_phase(requests[index], &phase, &out->error);
            return false;
        }
        Order item;
        item.phase = phase;
        item.phase_rank = (phase == RequestPhase::DECODE) ? 0 : 1;
        item.length = context_length(requests[index], phase);
        item.bucket = length_bucket(item.length);
        item.request_id = requests[index].request_id;
        item.index = index;
        order.push_back(item);
    }
    std::sort(order.begin(), order.end(), [](const Order& lhs, const Order& rhs) {
        if (lhs.phase_rank != rhs.phase_rank) {
            return lhs.phase_rank < rhs.phase_rank;
        }
        if (lhs.bucket != rhs.bucket) {
            return lhs.bucket < rhs.bucket;
        }
        if (lhs.length != rhs.length) {
            return lhs.length < rhs.length;
        }
        if (lhs.request_id != rhs.request_id) {
            return lhs.request_id < rhs.request_id;
        }
        return lhs.index < rhs.index;
    });

    uint64_t decode_left = limits.max_decode_tokens;
    uint64_t prefill_left = limits.max_prefill_tokens;
    uint64_t verify_left = limits.verify_step_budget;
    uint64_t decode_tokens = 0u;
    uint64_t prefill_tokens = 0u;
    uint64_t verify_tokens = 0u;
    out->items.reserve(request_count);
    for (const Order& item : order) {
        const ServingRequest& request = requests[item.index];
        ChipPlacement place;
        if (!place_prefix(topology, request_prefix_hash(request), &place)) {
            out->error = "failed to place request";
            out->items.clear();
            return false;
        }
        ScheduledItem scheduled;
        scheduled.request_id = request.request_id;
        scheduled.phase = item.phase;
        scheduled.length_bucket = item.bucket;
        scheduled.place = place;
        if (item.phase == RequestPhase::DECODE) {
            const uint64_t wanted = request.draft_tokens;
            const uint64_t gamma = limits.verify_gamma;
            uint64_t verified = wanted;
            if (verified > gamma) {
                verified = gamma;
            }
            if (verified > verify_left) {
                verified = verify_left;
            }
            const uint64_t charge = 1ull + verified;
            if (charge > decode_left) {
                continue;
            }
            const uint32_t verified_u32 = static_cast<uint32_t>(verified);
            uint32_t accepted = request.draft_accepted;
            if (accepted > verified_u32) {
                accepted = verified_u32;
            }
            scheduled.verify.verified = verified_u32;
            scheduled.verify.accepted = accepted;
            scheduled.verify.rejected = verified_u32 - accepted;
            scheduled.verify.pending = request.draft_tokens - verified_u32;
            scheduled.scheduled_tokens = static_cast<uint32_t>(charge);
            decode_left -= charge;
            verify_left -= verified;
            decode_tokens += charge;
            verify_tokens += verified;
        } else {
            const uint64_t charge = request.prompt_tokens;
            if (charge > prefill_left) {
                continue;
            }
            scheduled.scheduled_tokens = request.prompt_tokens;
            prefill_left -= charge;
            prefill_tokens += charge;
        }
        out->items.push_back(scheduled);
    }
    if (decode_tokens > 0xffffffffu || prefill_tokens > 0xffffffffu || verify_tokens > 0xffffffffu) {
        out->error = "scheduled token count overflows";
        out->items.clear();
        return false;
    }
    out->decode_tokens = static_cast<uint32_t>(decode_tokens);
    out->prefill_tokens = static_cast<uint32_t>(prefill_tokens);
    out->verify_tokens = static_cast<uint32_t>(verify_tokens);
    out->ok = true;
    out->error = "";
    return true;
}

}  // namespace freetile
