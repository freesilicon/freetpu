#include "freetile/serving_planner.hpp"
#include "freetile/tile_ir.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#define CHECK_TRUE(cond, msg)                                                          \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));     \
            return 1;                                                                  \
        }                                                                              \
    } while (0)

namespace {

uint32_t fbits(float value) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

float ffrom(uint32_t bits) {
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

bool close_rel(double got, double expect) {
    const double diff = got - expect;
    const double denom = expect < 0.0 ? -expect : expect;
    const double limit = denom * 1.0e-12;
    return diff <= limit && diff >= -limit;
}

uint32_t page_index(const freetile::PagedKvPlan& plan, uint32_t seq, uint32_t token) {
    const uint32_t slot = token / plan.page_size;
    const uint32_t page = plan.block_table[static_cast<size_t>(seq) * plan.block_stride + slot];
    const uint32_t offset = token % plan.page_size;
    return (page * plan.page_size + offset) * plan.kv_dim;
}

void naive_moe(const freetile::MoeRoutePlan& plan, const std::vector<float>& in, std::vector<float>* out) {
    const uint32_t hidden = plan.hidden_dim;
    out->assign(static_cast<size_t>(plan.num_tokens) * hidden, 0.0f);
    for (uint32_t token = 0u; token < plan.num_tokens; ++token) {
        for (uint32_t rank = 0u; rank < plan.top_k; ++rank) {
            const int32_t expert = plan.assignment[static_cast<size_t>(token) * plan.top_k + rank];
            if (expert < 0) {
                continue;
            }
            const float weight = static_cast<float>(expert + 1);
            for (uint32_t lane = 0u; lane < hidden; ++lane) {
                (*out)[static_cast<size_t>(token) * hidden + lane] +=
                    in[static_cast<size_t>(token) * hidden + lane] * weight;
            }
        }
    }
}

freetile::ServingRequest req(uint64_t id,
                             const char* prefix,
                             uint32_t prompt,
                             uint32_t generated,
                             uint32_t drafts,
                             uint32_t accepted) {
    freetile::ServingRequest request;
    request.request_id = id;
    request.prefix = prefix;
    request.prefix_len = prefix == nullptr ? 0u : std::strlen(prefix);
    request.prompt_tokens = prompt;
    request.generated_tokens = generated;
    request.draft_tokens = drafts;
    request.draft_accepted = accepted;
    return request;
}

}  // namespace

int main() {
    using freetile::ChipTarget;
    using freetile::CodebookFormat;
    using freetile::CodebookLowering;
    using freetile::CodebookPath;
    using freetile::DispatchMode;
    using freetile::OffloadUnit;
    using freetile::ServingOpKind;
    using freetile::TpuGeneration;

    const freetile::GenerationProfile v5e = freetile::generation_profile(TpuGeneration::V5E);
    const freetile::GenerationProfile v5p = freetile::generation_profile(TpuGeneration::V5P);
    const freetile::GenerationProfile v6e = freetile::generation_profile(TpuGeneration::V6E);
    const freetile::GenerationProfile t7x = freetile::generation_profile(TpuGeneration::TPU7X);
    const freetile::GenerationProfile gens[] = {v5e, v5p, v6e, t7x};

    // Published peaks, SparseCore gating, and FreeTile VMEM budgets.
    {
        CHECK_TRUE(v5e.valid && std::strcmp(v5e.name, "v5e") == 0, "v5e name");
        CHECK_TRUE(!v5e.has_sparsecore && v5e.sparsecores_per_chip == 0, "v5e has no SparseCore");
        CHECK_TRUE(v5e.mxu_m == 128 && v5e.mxu_n == 128 && freetile::mxus_per_chip(v5e) == 4, "v5e MXU");
        CHECK_TRUE(v5e.tensorcores_per_chip == 1 && v5e.bf16_tflops == 197 && v5e.int8_tops == 393, "v5e peaks");
        CHECK_TRUE(v5e.int8_peak_published && !v5e.supports_fp8 && v5e.fp8_tflops == 0, "v5e quant");
        CHECK_TRUE(v5e.hbm_bytes_per_chip == (16ull << 30) && v5e.hbm_bw_gbps == 819, "v5e HBM");
        CHECK_TRUE(v5e.ici_bw_gbps == 400 && v5e.ici_ports == 4, "v5e ICI");
        CHECK_TRUE(v5e.ici_topology == freetile::IciTopology::TORUS_2D, "v5e torus");
        CHECK_TRUE(v5e.vmem_bytes_per_chip == freetile::target_profile(ChipTarget::V5E).vmem_bytes, "v5e VMEM");
        CHECK_TRUE(v5e.supports_native_s4 == freetile::target_profile(ChipTarget::V5E).supports_s4_native, "v5e s4");
        CHECK_TRUE(!v5e.supports_fp4 && !v5e.supports_mxfp4 && !v5e.supports_native_fp4, "v5e no fp4");

        CHECK_TRUE(v5p.has_sparsecore && v5p.sparsecores_per_chip == 4 && v5p.tensorcores_per_chip == 2, "v5p cores");
        CHECK_TRUE(v5p.mxu_m == 128 && freetile::mxus_per_chip(v5p) == 8 && v5p.bf16_tflops == 459, "v5p MXU");
        CHECK_TRUE(v5p.fp8_tflops == 459 && v5p.supports_fp8 && !v5p.supports_native_fp8, "v5p fp8 equals bf16");
        CHECK_TRUE(v5p.hbm_bytes_per_chip == (95ull << 30) && v5p.hbm_bw_gbps == 2765, "v5p HBM");
        CHECK_TRUE(v5p.ici_bw_gbps == 1200 && v5p.ici_topology == freetile::IciTopology::TORUS_3D, "v5p ICI");
        CHECK_TRUE(!v5p.int8_peak_published && v5p.int8_tops == 2 * v5p.bf16_tflops, "v5p modeled int8");
        CHECK_TRUE(v5p.vmem_bytes_per_tensorcore == (16ull << 20) && v5p.vmem_bytes_per_chip == (32ull << 20), "v5p VMEM");

        CHECK_TRUE(std::strcmp(v6e.architecture, "Trillium") == 0, "v6e architecture");
        CHECK_TRUE(v6e.has_sparsecore && v6e.sparsecores_per_chip == 2, "v6e SparseCore");
        CHECK_TRUE(v6e.mxu_m == 256 && v6e.mxu_n == 256 && freetile::mxus_per_chip(v6e) == 2, "v6e MXU");
        CHECK_TRUE(v6e.bf16_tflops == 918 && v6e.int8_tops == 1836 && v6e.int8_peak_published, "v6e peaks");
        CHECK_TRUE(v6e.fp8_tflops == 918 && v6e.supports_fp8 && !v6e.supports_native_fp8, "v6e fp8");
        CHECK_TRUE(v6e.hbm_bytes_per_chip == (32ull << 30) && v6e.hbm_bw_gbps == 1638, "v6e HBM");
        CHECK_TRUE(v6e.ici_bw_gbps == 800 && v6e.ici_ports == 4, "v6e ICI");
        CHECK_TRUE(v6e.vmem_bytes_per_chip == freetile::target_profile(ChipTarget::V6E).vmem_bytes, "v6e VMEM");
        CHECK_TRUE(v6e.bf16_tflops * 8 == 7344, "v6e-8 aggregate BF16");

        CHECK_TRUE(std::strcmp(t7x.architecture, "Ironwood") == 0 && t7x.chiplets_per_chip == 2, "tpu7x chiplet");
        CHECK_TRUE(t7x.has_sparsecore && t7x.sparsecores_per_chip == 4 && t7x.tensorcores_per_chip == 2, "tpu7x cores");
        CHECK_TRUE(t7x.mxu_m == 256 && freetile::mxus_per_chip(t7x) == 4, "tpu7x MXU");
        CHECK_TRUE(t7x.bf16_tflops == 2307 && t7x.fp8_tflops == 4614 && t7x.supports_native_fp8, "tpu7x fp8");
        CHECK_TRUE(t7x.hbm_bytes_per_chiplet == (96ull << 30) && t7x.hbm_bytes_per_chip == (192ull << 30), "tpu7x HBM");
        CHECK_TRUE(t7x.hbm_bw_gbps == 7380 && t7x.ici_bw_gbps == 1200 && t7x.d2d_link_multiplier == 6, "tpu7x links");
        CHECK_TRUE(t7x.vmem_bytes_per_chiplet == freetile::target_profile(ChipTarget::TPU7X).vmem_bytes, "tpu7x VMEM");
        CHECK_TRUE(t7x.vmem_bytes_per_chip == 2u * t7x.vmem_bytes_per_chiplet, "tpu7x chip VMEM");
        CHECK_TRUE(!t7x.supports_native_s4 && !t7x.supports_fp4 && !t7x.supports_mxfp4, "tpu7x no native fp4");
        CHECK_TRUE(!t7x.int8_peak_published && t7x.int8_tops == t7x.fp8_tflops, "tpu7x modeled int8");

        for (const freetile::GenerationProfile& profile : gens) {
            CHECK_TRUE(profile.supports_bf16 && profile.supports_int8, "every generation has int8 and bf16");
            CHECK_TRUE(profile.hbm_bytes_per_chip == profile.hbm_bytes_per_chiplet * static_cast<uint64_t>(profile.chiplets_per_chip),
                       "HBM chiplet rollup");
            CHECK_TRUE(profile.has_sparsecore == (profile.sparsecores_per_chip > 0), "SparseCore flag");
            CHECK_TRUE(profile.supports_fp8 == (profile.fp8_tflops > 0), "fp8 flag");
            CHECK_TRUE(profile.supports_native_fp8 == (profile.fp8_tflops > profile.bf16_tflops), "native fp8 flag");
            const freetile::RooflineKnees knees = freetile::roofline_knees(profile);
            const double bf16 = static_cast<double>(profile.bf16_tflops) * 1.0e12;
            const double hbm = static_cast<double>(profile.hbm_bw_gbps) * 1.0e9;
            const double lattice = static_cast<double>(freetile::mxus_per_chip(profile)) * 2.0 *
                                   static_cast<double>(profile.mxu_m) * static_cast<double>(profile.mxu_n);
            CHECK_TRUE(close_rel(knees.mxu_hbm_knee_flops_per_byte, bf16 / hbm), "MXU knee");
            CHECK_TRUE(close_rel(knees.clock_hz, bf16 / lattice), "derived clock");
            CHECK_TRUE(knees.vpu_hbm_knee_flops_per_byte < knees.mxu_hbm_knee_flops_per_byte, "VPU knee below MXU");
        }
        const freetile::RooflineKnees v6e_knees = freetile::roofline_knees(v6e);
        CHECK_TRUE(v6e_knees.mxu_hbm_knee_flops_per_byte > 560.0 &&
                       v6e_knees.mxu_hbm_knee_flops_per_byte < 561.0,
                   "v6e BF16 ridge near 560 FLOPs/byte");

        TpuGeneration parsed = TpuGeneration::V5E;
        CHECK_TRUE(freetile::parse_generation("TPU v6e Trillium", &parsed) && parsed == TpuGeneration::V6E, "parse v6e");
        CHECK_TRUE(freetile::parse_generation("Ironwood tpu7x-4t", &parsed) && parsed == TpuGeneration::TPU7X, "parse tpu7x");
        CHECK_TRUE(freetile::parse_generation("ct5p-hightpu-4t", &parsed) && parsed == TpuGeneration::V5P, "parse v5p");
        CHECK_TRUE(freetile::parse_generation("ct5lp-hightpu-1t", &parsed) && parsed == TpuGeneration::V5E, "parse v5e");
        CHECK_TRUE(!freetile::parse_generation("v5", &parsed), "bare v5 is ambiguous");
        CHECK_TRUE(!freetile::generation_supports_quant(v5e, freetile::NativeQuant::FP8), "v5e fp8 unsupported");
        CHECK_TRUE(freetile::generation_supports_quant(t7x, freetile::NativeQuant::FP8), "tpu7x fp8 supported");
        CHECK_TRUE(!freetile::generation_supports_quant(t7x, freetile::NativeQuant::MXFP4), "mxfp4 unsupported");
    }

    // Roofline knees decide MXU vs VPU vs SparseCore.
    {
        const freetile::IntensitySample wide = freetile::matmul_intensity(4096, 4096, 4096, 2u);
        const freetile::IntensitySample narrow = freetile::matmul_intensity(1024, 1024, 1024, 2u);
        const freetile::OffloadDecision wide_v6 =
            freetile::decide_offload(v6e, ServingOpKind::DENSE_MATMUL, wide, DispatchMode::AUTO);
        const freetile::OffloadDecision narrow_v6 =
            freetile::decide_offload(v6e, ServingOpKind::DENSE_MATMUL, narrow, DispatchMode::AUTO);
        const freetile::OffloadDecision narrow_v5 =
            freetile::decide_offload(v5e, ServingOpKind::DENSE_MATMUL, narrow, DispatchMode::AUTO);
        CHECK_TRUE(wide_v6.ok && wide_v6.unit == OffloadUnit::MXU && wide_v6.compute_bound, "wide matmul is MXU compute-bound");
        CHECK_TRUE(narrow_v6.ok && narrow_v6.unit == OffloadUnit::MXU && narrow_v6.hbm_bound && !narrow_v6.compute_bound,
                   "1024 matmul is HBM-bound on v6e");
        CHECK_TRUE(narrow_v5.ok && narrow_v5.unit == OffloadUnit::MXU && narrow_v5.compute_bound,
                   "1024 matmul is compute-bound on v5e");
        const freetile::OffloadDecision forced_matmul =
            freetile::decide_offload(v6e, ServingOpKind::DENSE_MATMUL, wide, DispatchMode::FORCE_SPARSECORE);
        CHECK_TRUE(!forced_matmul.ok, "dense matmul rejects forced SparseCore");

        for (const freetile::GenerationProfile& profile : gens) {
            freetile::IntensitySample resident;
            resident.flops = 0.0;
            resident.hbm_bytes = static_cast<double>(profile.vmem_bytes_per_chip);
            resident.working_set_bytes = resident.hbm_bytes;
            const freetile::OffloadDecision fit = freetile::decide_offload(
                profile, ServingOpKind::PAGED_KV_GATHER, resident, DispatchMode::AUTO);
            CHECK_TRUE(fit.ok && fit.unit == OffloadUnit::VPU && fit.vmem_resident, "VMEM-resident gather stays on the VPU");

            freetile::IntensitySample spilled = resident;
            spilled.working_set_bytes += 1.0;
            spilled.hbm_bytes += 1.0;
            const freetile::OffloadDecision spill = freetile::decide_offload(
                profile, ServingOpKind::PAGED_KV_GATHER, spilled, DispatchMode::AUTO);
            if (profile.has_sparsecore) {
                CHECK_TRUE(spill.ok && spill.unit == OffloadUnit::SPARSECORE && spill.hbm_bound, "large gather uses SparseCore");
            } else {
                CHECK_TRUE(spill.ok && spill.unit == OffloadUnit::VPU && !spill.vmem_resident && spill.hbm_bound,
                           "v5e large gather falls back to the VPU");
            }
            const freetile::OffloadDecision forced = freetile::decide_offload(
                profile, ServingOpKind::MOE_SCATTER_GATHER, spilled, DispatchMode::FORCE_SPARSECORE);
            if (profile.has_sparsecore) {
                CHECK_TRUE(forced.ok && forced.unit == OffloadUnit::SPARSECORE, "forced SparseCore on a capable chip");
            } else {
                CHECK_TRUE(!forced.ok, "forced SparseCore fails closed");
                CHECK_TRUE(std::strcmp(forced.error, "v5e has no SparseCore; refusing forced SparseCore dispatch") == 0,
                           "v5e forced SparseCore error");
            }
        }

        const freetile::RooflineKnees knees = freetile::roofline_knees(v6e);
        freetile::IntensitySample heavy;
        heavy.working_set_bytes = static_cast<double>(v6e.vmem_bytes_per_chip) * 2.0;
        heavy.hbm_bytes = heavy.working_set_bytes;
        heavy.flops = heavy.hbm_bytes * (knees.vpu_hbm_knee_flops_per_byte * 2.0);
        const freetile::OffloadDecision compute_gather =
            freetile::decide_offload(v6e, ServingOpKind::PAGED_KV_GATHER, heavy, DispatchMode::AUTO);
        CHECK_TRUE(compute_gather.ok && compute_gather.unit == OffloadUnit::VPU && compute_gather.compute_bound,
                   "gather above the VPU knee stays on the VPU");

        freetile::IntensitySample bad;
        bad.flops = -1.0;
        CHECK_TRUE(!freetile::decide_offload(v6e, ServingOpKind::DENSE_MATMUL, bad, DispatchMode::AUTO).ok,
                   "negative intensity is rejected");
    }

    // Ragged paged-KV gather matches the dense token stream on every generation.
    {
        const uint32_t page_size = 4u;
        const uint32_t kv_dim = 2u;
        const uint32_t lens[] = {3u, 5u, 1u};
        std::vector<float> source;
        for (uint32_t seq = 0u; seq < 3u; ++seq) {
            for (uint32_t token = 0u; token < lens[seq]; ++token) {
                source.push_back(static_cast<float>((seq + 1u) * 1000u + token * 10u));
                source.push_back(static_cast<float>((seq + 1u) * 1000u + token * 10u + 1u));
            }
        }
        CHECK_TRUE(source.size() == 18u, "3+5+1 tokens, two lanes");

        for (const freetile::GenerationProfile& profile : gens) {
            freetile::PagedKvRequest request;
            request.generation = profile.generation;
            request.dispatch = DispatchMode::AUTO;
            request.page_size = page_size;
            request.kv_dim = kv_dim;
            request.num_sequences = 3u;
            request.seq_lens = lens;
            freetile::PagedKvPlan plan;
            CHECK_TRUE(freetile::plan_paged_kv(request, &plan), "paged plan");
            CHECK_TRUE(plan.ok && plan.num_pages == 4u && plan.block_stride == 2u && plan.total_tokens == 9u, "page geometry");
            CHECK_TRUE(plan.block_table[0] == 0u && plan.block_table[1] == 0xffffffffu, "seq0 pages");
            CHECK_TRUE(plan.block_table[2] == 1u && plan.block_table[3] == 2u, "seq1 pages");
            CHECK_TRUE(plan.block_table[4] == 3u && plan.block_table[5] == 0xffffffffu, "seq2 pages");
            CHECK_TRUE(plan.unit == OffloadUnit::VPU && plan.vmem_resident, "tiny cache stays in VMEM");

            std::vector<float> pages(static_cast<size_t>(plan.num_pages) * page_size * kv_dim, 7.0f);
            const char* err = "";
            CHECK_TRUE(freetile::paged_kv_pack(plan, source.data(), pages.data(), &err), "pack");
            CHECK_TRUE(pages[page_index(plan, 0u, 0u)] == source[0] && pages[page_index(plan, 1u, 0u)] == source[6],
                       "pack places seq0 and seq1 on distinct pages");
            CHECK_TRUE(pages[(0u * page_size + 3u) * kv_dim] == 0.0f && pages[(0u * page_size + 3u) * kv_dim + 1u] == 0.0f,
                       "partial page tail is zero");
            std::vector<float> gathered(source.size(), 0.0f);
            CHECK_TRUE(freetile::paged_kv_gather(plan, pages.data(), gathered.data(), &err), "gather");
            CHECK_TRUE(std::memcmp(gathered.data(), source.data(), source.size() * sizeof(float)) == 0, "ragged gather parity");

            gathered[0] = 42.0f;
            gathered[1] = -3.0f;
            CHECK_TRUE(freetile::paged_kv_scatter(plan, gathered.data(), pages.data(), &err), "scatter");
            CHECK_TRUE(pages[page_index(plan, 0u, 0u)] == 42.0f && pages[page_index(plan, 0u, 0u) + 1u] == -3.0f,
                       "scatter writes the dense update");
            std::vector<float> roundtrip(source.size(), 0.0f);
            CHECK_TRUE(freetile::paged_kv_gather(plan, pages.data(), roundtrip.data(), &err), "gather after scatter");
            CHECK_TRUE(std::memcmp(roundtrip.data(), gathered.data(), gathered.size() * sizeof(float)) == 0,
                       "scatter/gather round trip");
        }

        const uint32_t one_len[] = {65552u};
        freetile::PagedKvRequest large;
        large.generation = TpuGeneration::V6E;
        large.page_size = 16u;
        large.kv_dim = 128u;
        large.num_sequences = 1u;
        large.seq_lens = one_len;
        large.dispatch = DispatchMode::AUTO;
        freetile::PagedKvPlan large_plan;
        CHECK_TRUE(freetile::plan_paged_kv(large, &large_plan), "large v6e plan");
        CHECK_TRUE(large_plan.unit == OffloadUnit::SPARSECORE && large_plan.num_pages == 4097u, "large v6e gather uses SparseCore");
        large.generation = TpuGeneration::V5E;
        CHECK_TRUE(freetile::plan_paged_kv(large, &large_plan) && large_plan.unit == OffloadUnit::VPU,
                   "large v5e gather stays on the VPU");
        large.dispatch = DispatchMode::FORCE_SPARSECORE;
        CHECK_TRUE(!freetile::plan_paged_kv(large, &large_plan), "v5e paged plan rejects forced SparseCore");
        CHECK_TRUE(std::strcmp(large_plan.error, "v5e has no SparseCore; refusing forced SparseCore dispatch") == 0,
                   "paged v5e error text");

        freetile::PagedKvRequest forced;
        forced.generation = TpuGeneration::TPU7X;
        forced.dispatch = DispatchMode::FORCE_SPARSECORE;
        forced.page_size = page_size;
        forced.kv_dim = kv_dim;
        forced.num_sequences = 3u;
        forced.seq_lens = lens;
        freetile::PagedKvPlan forced_plan;
        CHECK_TRUE(freetile::plan_paged_kv(forced, &forced_plan) && forced_plan.unit == OffloadUnit::SPARSECORE,
                   "tpu7x can force SparseCore");
        std::vector<float> pages(static_cast<size_t>(forced_plan.num_pages) * page_size * kv_dim, 0.0f);
        std::vector<float> gathered(source.size(), 0.0f);
        const char* err = "";
        CHECK_TRUE(freetile::paged_kv_pack(forced_plan, source.data(), pages.data(), &err), "forced pack");
        CHECK_TRUE(freetile::paged_kv_gather(forced_plan, pages.data(), gathered.data(), &err), "forced gather");
        CHECK_TRUE(std::memcmp(gathered.data(), source.data(), source.size() * sizeof(float)) == 0,
                   "forced SparseCore gather stays bit-exact");
    }

    // MoE scatter/gather parity, capacity drops, and the v5e fallback.
    {
        const uint32_t tokens = 4u;
        const uint32_t experts = 4u;
        const uint32_t top_k = 2u;
        const float scores[] = {
            0.9f, 0.8f, 0.1f, 0.0f,
            0.7f, 0.6f, 0.2f, 0.1f,
            0.1f, 0.0f, 0.9f, 0.8f,
            0.2f, 0.1f, 0.7f, 0.6f,
        };
        freetile::MoeRouteRequest request;
        request.generation = TpuGeneration::V5P;
        request.num_tokens = tokens;
        request.num_experts = experts;
        request.top_k = top_k;
        request.capacity_factor = 1.0;
        request.hidden_dim = 2u;
        request.scores = scores;
        freetile::MoeRoutePlan plan;
        CHECK_TRUE(freetile::plan_moe_route(request, &plan), "moe plan");
        CHECK_TRUE(plan.capacity == 2u && plan.dropped == 0u, "capacity 2 accepts every assignment");
        const int32_t expect_assign[] = {0, 1, 0, 1, 2, 3, 2, 3};
        CHECK_TRUE(plan.assignment.size() == 8u, "assignment width");
        for (size_t i = 0u; i < 8u; ++i) {
            CHECK_TRUE(plan.assignment[i] == expect_assign[i], "full-capacity assignment");
        }
        CHECK_TRUE(plan.expert_counts[0] == 2u && plan.expert_counts[1] == 2u, "deduped expert counts");

        request.capacity_factor = 0.5;
        CHECK_TRUE(freetile::plan_moe_route(request, &plan), "tight moe plan");
        CHECK_TRUE(plan.capacity == 1u && plan.dropped == 4u, "half capacity drops four assignments");
        CHECK_TRUE(plan.assignment[0] == 0 && plan.assignment[1] == 1, "token 0 kept");
        CHECK_TRUE(plan.assignment[2] == -1 && plan.assignment[3] == -1, "token 1 dropped");
        CHECK_TRUE(plan.assignment[4] == 2 && plan.assignment[5] == 3, "token 2 kept");
        CHECK_TRUE(plan.assignment[6] == -1 && plan.assignment[7] == -1, "token 3 dropped");

        std::vector<float> hidden = {0.1f, 0.25f, 0.5f, -0.5f, 1.0f, 2.0f, 3.0f, -4.0f};
        std::vector<float> got;
        std::vector<float> naive;
        const char* err = "";
        for (TpuGeneration generation : {TpuGeneration::V5E, TpuGeneration::V5P, TpuGeneration::V6E, TpuGeneration::TPU7X}) {
            request.generation = generation;
            request.capacity_factor = 0.5;
            request.dispatch = DispatchMode::AUTO;
            request.hidden_dim = 2u;
            CHECK_TRUE(freetile::plan_moe_route(request, &plan), "auto moe");
            if (generation == TpuGeneration::V5E) {
                CHECK_TRUE(plan.unit == OffloadUnit::VPU, "v5e MoE falls back to the VPU");
            } else {
                CHECK_TRUE(plan.unit == OffloadUnit::VPU && plan.vmem_resident, "tiny MoE batch stays in VMEM");
            }
            got.assign(hidden.size(), 0.0f);
            CHECK_TRUE(freetile::moe_apply_reference(plan, hidden.data(), got.data(), &err), "moe apply");
            naive_moe(plan, hidden, &naive);
            CHECK_TRUE(std::memcmp(got.data(), naive.data(), got.size() * sizeof(float)) == 0, "moe scatter/gather parity");
            if (generation != TpuGeneration::V5E) {
                request.dispatch = DispatchMode::FORCE_SPARSECORE;
                CHECK_TRUE(freetile::plan_moe_route(request, &plan) && plan.unit == OffloadUnit::SPARSECORE, "forced moe");
                CHECK_TRUE(freetile::moe_apply_reference(plan, hidden.data(), got.data(), &err), "forced apply");
                naive_moe(plan, hidden, &naive);
                CHECK_TRUE(std::memcmp(got.data(), naive.data(), got.size() * sizeof(float)) == 0, "forced moe parity");
            }
        }
        request.generation = TpuGeneration::V5E;
        request.dispatch = DispatchMode::FORCE_SPARSECORE;
        CHECK_TRUE(!freetile::plan_moe_route(request, &plan), "v5e moe rejects forced SparseCore");
        CHECK_TRUE(std::strstr(plan.error, "v5e") != nullptr && std::strstr(plan.error, "SparseCore") != nullptr,
                   "v5e moe error names the chip and SparseCore");

        const float ties[] = {1.0f, 1.0f, 0.0f, 0.0f};
        request.dispatch = DispatchMode::AUTO;
        request.num_tokens = 1u;
        request.top_k = 1u;
        request.capacity_factor = 1.0;
        request.scores = ties;
        request.hidden_dim = 2u;
        CHECK_TRUE(freetile::plan_moe_route(request, &plan) && plan.assignment[0] == 0, "tie breaks to the lower expert");
        request.top_k = 2u;
        CHECK_TRUE(freetile::plan_moe_route(request, &plan) && plan.assignment[0] == 0 && plan.assignment[1] == 1,
                   "second tie takes the next expert");

        request.num_tokens = tokens;
        request.top_k = top_k;
        request.scores = scores;
        request.capacity_factor = 0.0;
        CHECK_TRUE(freetile::plan_moe_route(request, &plan) && plan.capacity == 0u && plan.dropped == tokens * top_k,
                   "zero capacity drops every assignment");
        got.assign(hidden.size(), 1.0f);
        CHECK_TRUE(freetile::moe_apply_reference(plan, hidden.data(), got.data(), &err), "zero-capacity apply");
        for (float value : got) {
            CHECK_TRUE(value == 0.0f, "dropped tokens contribute nothing");
        }

        const float nan_scores[] = {ffrom(0x7fc00000u), 0.0f, 0.0f, 0.0f};
        request.num_tokens = 1u;
        request.top_k = 1u;
        request.capacity_factor = 1.0;
        request.scores = nan_scores;
        CHECK_TRUE(!freetile::plan_moe_route(request, &plan), "non-finite scores fail");

        std::vector<float> wide_scores(64u * 2u, 0.0f);
        for (uint32_t token = 0u; token < 64u; ++token) {
            wide_scores[token * 2u + (token & 1u)] = 1.0f;
        }
        request.generation = TpuGeneration::V6E;
        request.num_tokens = 64u;
        request.num_experts = 2u;
        request.top_k = 1u;
        request.capacity_factor = 1.0;
        request.hidden_dim = 131073u;
        request.scores = wide_scores.data();
        request.dispatch = DispatchMode::AUTO;
        CHECK_TRUE(freetile::plan_moe_route(request, &plan) && plan.unit == OffloadUnit::SPARSECORE,
                   "large v6e MoE routing uses SparseCore");
        request.generation = TpuGeneration::V5E;
        CHECK_TRUE(freetile::plan_moe_route(request, &plan) && plan.unit == OffloadUnit::VPU,
                   "large v5e MoE routing stays on the VPU");
        request.dispatch = DispatchMode::FORCE_SPARSECORE;
        CHECK_TRUE(!freetile::plan_moe_route(request, &plan), "large v5e MoE still refuses SparseCore");
    }

    // Codebook dequant is 0 ULP across LUT, select-tree, and native FP4.
    {
        const int8_t iq4[] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        const uint32_t nf4_bits[] = {
            0xbf800000u, 0xbf3239b1u, 0xbf066b30u, 0xbeca32a0u,
            0xbe91a24du, 0xbe3d353fu, 0xbdba7871u, 0x00000000u,
            0x3da2faffu, 0x3e24cae3u, 0x3e7c04ddu, 0x3ead033au,
            0x3ee1a4b8u, 0x3f1007abu, 0x3f3913b3u, 0x3f800000u
        };
        const float fp4_mag[] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        const freetile::CodebookDescriptor iq = freetile::codebook_descriptor(CodebookFormat::IQ4_XS);
        const freetile::CodebookDescriptor nf = freetile::codebook_descriptor(CodebookFormat::NF4);
        const freetile::CodebookDescriptor bof = freetile::codebook_descriptor(CodebookFormat::BOF4);
        const freetile::CodebookDescriptor fp4 = freetile::codebook_descriptor(CodebookFormat::FP4_MXFP4);
        CHECK_TRUE(iq.group_size == 32u && nf.group_size == 64u && bof.group_size == 32u && fp4.group_size == 32u,
                   "codebook group sizes");
        for (uint32_t i = 0u; i < 16u; ++i) {
            CHECK_TRUE(iq.centers[i] == static_cast<float>(iq4[i]), "iq4_xs center");
            CHECK_TRUE(fbits(nf.centers[i]) == nf4_bits[i], "nf4 center bits");
            CHECK_TRUE(bof.centers[i] == static_cast<float>(static_cast<int>(i) - 8), "bof4 center");
            const uint32_t expect = fbits(fp4_mag[i & 7u]) | ((i & 8u) != 0u ? 0x80000000u : 0u);
            CHECK_TRUE(fbits(fp4.centers[i]) == expect, "fp4 e2m1 center");
            CHECK_TRUE(freetile::codebook_select_tree_index(static_cast<uint8_t>(i)) == i, "select tree index");
        }
        CHECK_TRUE(fbits(fp4.centers[8]) == 0x80000000u, "fp4 keeps signed zero");

        const CodebookFormat formats[] = {
            CodebookFormat::IQ4_XS, CodebookFormat::NF4, CodebookFormat::BOF4, CodebookFormat::FP4_MXFP4
        };
        float e8 = 0.0f;
        const char* err = "";
        CHECK_TRUE(freetile::mxfp4_e8m0_scale(127u, &e8, &err) && fbits(e8) == 0x3f800000u, "e8m0 bias 127");
        CHECK_TRUE(freetile::mxfp4_e8m0_scale(129u, &e8, &err) && e8 == 4.0f, "e8m0 2^2");
        CHECK_TRUE(freetile::mxfp4_e8m0_scale(0u, &e8, &err) && fbits(e8) == 0x00400000u, "e8m0 2^-127");
        CHECK_TRUE(!freetile::mxfp4_e8m0_scale(255u, &e8, &err), "e8m0 0xFF is NaN");

        const float scales[] = {1.0f, -1.0f, 0.5f, 2.0f, e8};
        for (CodebookFormat format : formats) {
            const freetile::CodebookDescriptor descriptor = freetile::codebook_descriptor(format);
            std::vector<uint8_t> packed((descriptor.group_size + 1u) / 2u, 0u);
            for (uint32_t i = 0u; i < descriptor.group_size; ++i) {
                const uint8_t nibble = static_cast<uint8_t>(i & 15u);
                if ((i & 1u) == 0u) {
                    packed[i >> 1] = nibble;
                } else {
                    packed[i >> 1] = static_cast<uint8_t>(packed[i >> 1] | static_cast<uint8_t>(nibble << 4));
                }
            }
            for (float scale : scales) {
                std::vector<float> lut(descriptor.group_size, 0.0f);
                std::vector<float> tree(descriptor.group_size, 0.0f);
                CHECK_TRUE(freetile::dequant_codebook(format, CodebookPath::LUT, packed.data(), descriptor.group_size,
                                                      scale, lut.data(), &err),
                           "lut dequant");
                CHECK_TRUE(freetile::dequant_codebook(format, CodebookPath::SELECT_TREE, packed.data(),
                                                      descriptor.group_size, scale, tree.data(), &err),
                           "select-tree dequant");
                CHECK_TRUE(std::memcmp(lut.data(), tree.data(), lut.size() * sizeof(float)) == 0, "0 ULP lut vs select tree");
                if (format == CodebookFormat::FP4_MXFP4) {
                    std::vector<float> native(descriptor.group_size, 0.0f);
                    CHECK_TRUE(freetile::dequant_codebook(format, CodebookPath::NATIVE_FP4, packed.data(),
                                                          descriptor.group_size, scale, native.data(), &err),
                               "native fp4 dequant");
                    CHECK_TRUE(std::memcmp(lut.data(), native.data(), lut.size() * sizeof(float)) == 0,
                               "0 ULP lut vs native fp4");
                } else {
                    CHECK_TRUE(!freetile::dequant_codebook(format, CodebookPath::NATIVE_FP4, packed.data(),
                                                           descriptor.group_size, scale, lut.data(), &err),
                               "native fp4 rejects integer codebooks");
                }
            }
            for (const freetile::GenerationProfile& profile : gens) {
                const CodebookLowering lowering = freetile::codebook_lowering(profile, format);
                if (profile.mxu_m >= 256) {
                    CHECK_TRUE(lowering == CodebookLowering::VPERM, "256-wide MXU uses VPERM");
                    CHECK_TRUE(std::strcmp(freetile::codebook_lowering_name(lowering), "vperm") == 0, "vperm name");
                } else {
                    CHECK_TRUE(lowering == CodebookLowering::VREG_SELECT_TREE, "128-wide MXU uses a VREG select tree");
                }
            }
        }
        freetile::GenerationProfile native_fp4 = t7x;
        native_fp4.supports_native_fp4 = true;
        native_fp4.supports_mxfp4 = true;
        CHECK_TRUE(freetile::codebook_lowering(native_fp4, CodebookFormat::FP4_MXFP4) == CodebookLowering::NATIVE_FP4,
                   "native fp4 lowering when the profile allows it");
        CHECK_TRUE(freetile::codebook_lowering(native_fp4, CodebookFormat::IQ4_XS) == CodebookLowering::VPERM,
                   "integer codebooks stay on VPERM");
        CHECK_TRUE(freetile::codebook_lowering(v5e, CodebookFormat::NF4) == CodebookLowering::VREG_SELECT_TREE,
                   "v5e NF4 select tree");
        CHECK_TRUE(std::strcmp(freetile::codebook_lowering_name(CodebookLowering::VREG_SELECT_TREE), "vreg_select_tree") == 0,
                   "select tree name");
        CHECK_TRUE(std::strcmp(freetile::codebook_lowering_name(CodebookLowering::NATIVE_FP4), "native_fp4") == 0,
                   "native fp4 name");

        const uint8_t mixed = 0xa5u;
        float one = 0.0f;
        CHECK_TRUE(freetile::dequant_codebook(CodebookFormat::BOF4, CodebookPath::LUT, &mixed, 1u, 1.0f, &one, &err),
                   "single nibble");
        CHECK_TRUE(one == static_cast<float>(5 - 8), "low nibble is consumed first");
    }

    // Prefix affinity, length buckets, and speculative draft/target budgets.
    {
        CHECK_TRUE(freetile::fnv1a64("", 0u) == 0xcbf29ce484222325ull, "fnv empty");
        CHECK_TRUE(freetile::fnv1a64("a", 1u) == 0xaf63dc4c8601ec8cull, "fnv a");
        CHECK_TRUE(freetile::fnv1a64("hello", 5u) == 0xa430d84680aabd0bull, "fnv hello");
        CHECK_TRUE(freetile::length_bucket(128u) == 0u && freetile::length_bucket(129u) == 1u, "bucket edge 128");
        CHECK_TRUE(freetile::length_bucket(512u) == 1u && freetile::length_bucket(513u) == 2u, "bucket edge 512");
        CHECK_TRUE(freetile::length_bucket(8192u) == 3u && freetile::length_bucket(8193u) == 4u, "bucket edge 8192");

        const freetile::SliceTopology one = freetile::slice_topology(freetile::SliceShape::SLICE_1X1);
        const freetile::SliceTopology grid = freetile::slice_topology(freetile::SliceShape::SLICE_2X2);
        const freetile::SliceTopology host = freetile::slice_topology(freetile::SliceShape::SLICE_2X4);
        const freetile::SliceTopology dual = freetile::slice_topology(freetile::SliceShape::TPU7X_DUAL_CHIPLET);
        CHECK_TRUE(freetile::slice_device_count(one) == 1u && std::strcmp(one.name, "1x1") == 0, "1x1");
        CHECK_TRUE(freetile::slice_device_count(grid) == 4u && grid.dim_x == 2u && grid.dim_y == 2u, "2x2");
        CHECK_TRUE(freetile::slice_device_count(host) == 8u && host.dim_x == 2u && host.dim_y == 4u, "2x4");
        CHECK_TRUE(freetile::slice_device_count(dual) == 2u && dual.chiplets_per_chip == 2u, "dual chiplet");

        freetile::ChipPlacement place;
        for (uint32_t device = 0u; device < 4u; ++device) {
            CHECK_TRUE(freetile::place_prefix(grid, device, &place) && place.device == device, "2x2 distinct devices");
            CHECK_TRUE(place.chip_x == device % 2u && place.chip_y == device / 2u && place.chiplet == 0u, "2x2 coordinates");
        }
        CHECK_TRUE(freetile::place_prefix(grid, 4u, &place) && place.device == 0u, "prefix hash wraps the slice");
        CHECK_TRUE(freetile::place_prefix(one, 99u, &place) && place.device == 0u, "1x1 has one device");
        CHECK_TRUE(freetile::place_prefix(host, 7u, &place) && place.device == 7u && place.chip_x == 1u && place.chip_y == 3u,
                   "2x4 corner");

        freetile::ChipPlacement buddy;
        CHECK_TRUE(freetile::place_prefix(dual, 0u, &place) && place.chiplet == 0u, "chiplet 0");
        CHECK_TRUE(freetile::d2d_buddy(dual, place, &buddy) && buddy.chiplet == 1u && buddy.package == place.package &&
                       buddy.device == 1u,
                   "d2d buddy");
        freetile::ChipPlacement other;
        CHECK_TRUE(freetile::place_prefix(dual, 1u, &other) && other.device == buddy.device, "hash 1 is the buddy device");
        CHECK_TRUE(!freetile::d2d_buddy(grid, place, &buddy), "single-chiplet slices have no d2d buddy");

        const freetile::ServingRequest sticky_a = req(1u, "shared-prefix", 32u, 1u, 0u, 0u);
        const freetile::ServingRequest sticky_b = req(99u, "shared-prefix", 32u, 1u, 0u, 0u);
        CHECK_TRUE(freetile::request_prefix_hash(sticky_a) == freetile::request_prefix_hash(sticky_b), "prefix hash sticks");
        freetile::ChipPlacement sticky_place_a;
        freetile::ChipPlacement sticky_place_b;
        CHECK_TRUE(freetile::place_prefix(host, freetile::request_prefix_hash(sticky_a), &sticky_place_a), "place a");
        CHECK_TRUE(freetile::place_prefix(host, freetile::request_prefix_hash(sticky_b), &sticky_place_b), "place b");
        CHECK_TRUE(sticky_place_a.device == sticky_place_b.device, "same prefix lands on one chip");
        const freetile::ServingRequest bare_a = req(1u, nullptr, 32u, 1u, 0u, 0u);
        const freetile::ServingRequest bare_b = req(2u, nullptr, 32u, 1u, 0u, 0u);
        CHECK_TRUE(freetile::request_prefix_hash(bare_a) != freetile::request_prefix_hash(bare_b),
                   "missing prefix falls back to the request id");

        freetile::ScheduleLimits limits;
        limits.max_decode_tokens = 10u;
        limits.max_prefill_tokens = 200u;
        limits.verify_gamma = 4u;
        limits.verify_step_budget = 16u;
        const freetile::ServingRequest mixed[] = {
            req(1u, "prefill", 100u, 0u, 0u, 0u),
            req(5u, "decode", 10u, 1u, 0u, 0u),
        };
        freetile::ScheduleStep step;
        CHECK_TRUE(freetile::schedule_serving_step(host, mixed, 2u, limits, &step), "mixed schedule");
        CHECK_TRUE(step.items.size() == 2u && step.items[0].request_id == 5u && step.items[0].phase == freetile::RequestPhase::DECODE,
                   "decode is scheduled first");
        CHECK_TRUE(step.items[1].request_id == 1u && step.items[1].phase == freetile::RequestPhase::PREFILL, "prefill follows");
        freetile::ChipPlacement expected;
        CHECK_TRUE(freetile::place_prefix(host, freetile::request_prefix_hash(mixed[1]), &expected) &&
                       step.items[0].place.device == expected.device &&
                       step.items[0].place.chip_x == expected.chip_x &&
                       step.items[0].place.device < freetile::slice_device_count(host),
                   "decode placement follows the prefix hash");
        CHECK_TRUE(freetile::place_prefix(host, freetile::request_prefix_hash(mixed[0]), &expected) &&
                       step.items[1].place.device == expected.device &&
                       step.items[1].place.chip_y == expected.chip_y,
                   "prefill placement follows the prefix hash");

        const freetile::ServingRequest bucketed[] = {
            req(1u, "long", 128u, 1u, 0u, 0u),
            req(9u, "short", 127u, 1u, 0u, 0u),
        };
        CHECK_TRUE(freetile::schedule_serving_step(grid, bucketed, 2u, limits, &step), "bucket schedule");
        CHECK_TRUE(step.items.size() == 2u && step.items[0].request_id == 9u && step.items[0].length_bucket == 0u,
                   "shorter decode bucket runs first");
        CHECK_TRUE(step.items[1].request_id == 1u && step.items[1].length_bucket == 1u, "129-token context is bucket 1");

        limits.max_decode_tokens = 4u;
        freetile::ServingRequest many[10];
        for (uint32_t i = 0u; i < 10u; ++i) {
            many[i] = req(i + 1u, "decode-bucket", 16u, 1u, 0u, 0u);
        }
        CHECK_TRUE(freetile::schedule_serving_step(one, many, 10u, limits, &step), "budget schedule");
        CHECK_TRUE(step.items.size() == 4u && step.decode_tokens == 4u, "decode budget admits four target tokens");
        for (uint32_t i = 0u; i < 4u; ++i) {
            CHECK_TRUE(step.items[i].request_id == i + 1u, "lowest request ids fill the budget");
            CHECK_TRUE(step.items[i].place.device == 0u, "shared prefix stays on the only chip");
        }

        limits.max_decode_tokens = 3u;
        limits.verify_gamma = 4u;
        limits.verify_step_budget = 100u;
        const freetile::ServingRequest skip_wide[] = {
            req(1u, "wide", 16u, 1u, 10u, 3u),
            req(2u, "cheap", 16u, 1u, 0u, 0u),
        };
        CHECK_TRUE(freetile::schedule_serving_step(grid, skip_wide, 2u, limits, &step), "skip wide");
        CHECK_TRUE(step.items.size() == 1u && step.items[0].request_id == 2u, "a too-wide draft request is skipped");

        limits.max_decode_tokens = 20u;
        limits.verify_step_budget = 5u;
        const freetile::ServingRequest drafts[] = {
            req(1u, "draft-a", 16u, 1u, 10u, 3u),
            req(2u, "draft-b", 16u, 1u, 4u, 4u),
        };
        CHECK_TRUE(freetile::schedule_serving_step(dual, drafts, 2u, limits, &step), "speculative schedule");
        CHECK_TRUE(step.items.size() == 2u && step.verify_tokens == 5u && step.decode_tokens == 7u, "verify budget is 5");
        CHECK_TRUE(step.items[0].verify.verified == 4u && step.items[0].verify.accepted == 3u &&
                       step.items[0].verify.rejected == 1u && step.items[0].verify.pending == 6u,
                   "first request verifies four drafts");
        CHECK_TRUE(step.items[1].verify.verified == 1u && step.items[1].verify.accepted == 1u &&
                       step.items[1].verify.rejected == 0u && step.items[1].verify.pending == 3u,
                   "second request gets the remaining verify token");
        CHECK_TRUE(step.items[0].verify.accepted + step.items[0].verify.rejected == step.items[0].verify.verified,
                   "accepted plus rejected equals verified");

        limits.max_decode_tokens = 0u;
        limits.max_prefill_tokens = 500u;
        limits.verify_step_budget = 0u;
        const freetile::ServingRequest prefills[] = {
            req(3u, "p100", 100u, 0u, 0u, 0u),
            req(2u, "p200", 200u, 0u, 0u, 0u),
            req(1u, "p3000", 3000u, 0u, 0u, 0u),
        };
        CHECK_TRUE(freetile::schedule_serving_step(host, prefills, 3u, limits, &step), "prefill schedule");
        CHECK_TRUE(step.items.size() == 2u && step.prefill_tokens == 300u, "prefill budget skips the 3000-token prompt");
        CHECK_TRUE(step.items[0].request_id == 3u && step.items[1].request_id == 2u, "shorter prefills run first");

        const freetile::ServingRequest empty_req = req(1u, "x", 0u, 0u, 0u, 0u);
        CHECK_TRUE(!freetile::schedule_serving_step(one, &empty_req, 1u, limits, &step), "empty request fails");
        CHECK_TRUE(freetile::schedule_serving_step(one, nullptr, 0u, limits, &step) && step.ok && step.items.empty(),
                   "empty step is a successful no-op");
    }

    std::printf("freetile serving planner tests passed\n");
    return 0;
}
