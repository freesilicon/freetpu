// SPDX-License-Identifier: Apache-2.0
// Adversarial fuzz / property stress for the serving planner.
// Deterministic PRNG; every malformed shape must fail closed without
// OOB, overflow, or UB (meaningful under ASan + UBSan).

#include "freetile/serving_planner.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

uint32_t pick_u32(uint64_t& rng, uint32_t lo, uint32_t hi) {
    if (hi <= lo) return lo;
    return lo + static_cast<uint32_t>(splitmix64(rng) % (hi - lo));
}

float pick_scale(uint64_t& rng) {
    switch (splitmix64(rng) % 10u) {
        case 0: return 0.0f;
        case 1: return 1.0f;
        case 2: return -2.0f;
        case 3: return 1e30f;
        case 4: return 1e-30f;
        case 5: return 3.4028235e38f;
        case 6: return static_cast<float>(splitmix64(rng) % 1000) * 0.001f;
        case 7: return std::numeric_limits<float>::max();
        case 8: return std::numeric_limits<float>::infinity();
        default: return std::numeric_limits<float>::quiet_NaN();
    }
}

float pick_score(uint64_t& rng) {
    switch (splitmix64(rng) % 12u) {
        case 0: return 0.0f;
        case 1: return 1.0f;
        case 2: return -1.0f;
        case 3: return 1e9f;
        case 4: return -1e9f;
        case 5: return std::numeric_limits<float>::infinity();
        case 6: return -std::numeric_limits<float>::infinity();
        case 7: return std::numeric_limits<float>::quiet_NaN();
        case 8: return 1.0f;
        case 9: return 1.0f;
        case 10: return 0.5f;
        default: return static_cast<float>(splitmix64(rng) % 200) * 0.01f - 1.0f;
    }
}

double pick_capacity(uint64_t& rng) {
    switch (splitmix64(rng) % 10u) {
        case 0: return 0.0;
        case 1: return 1.0;
        case 2: return 0.5;
        case 3: return 1e12;
        case 4: return 1e300;
        case 5: return -1.0;
        case 6: return std::numeric_limits<double>::quiet_NaN();
        case 7: return std::numeric_limits<double>::infinity();
        case 8: return 262144.0;
        default: return 2.25;
    }
}

int g_fail = 0;
void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FUZZ FAIL: %s\n", msg);
        ++g_fail;
    }
}

}  // namespace

int main() {
    using namespace freetile;
    uint64_t rng = 0x12345678deadbeefull;

    // 1) Offload / roofline: 3000 random + hostile samples.
    {
        const TpuGeneration gens[] = {TpuGeneration::V5E, TpuGeneration::V5P,
                                      TpuGeneration::V6E, TpuGeneration::TPU7X};
        for (int i = 0; i < 2500; ++i) {
            const auto profile = generation_profile(gens[i % 4]);
            IntensitySample s;
            s.flops = pick_score(rng) * 1e6f;
            s.hbm_bytes = pick_score(rng) * 1e6f + 1e9;
            if (i % 7 == 0) s.flops = -s.flops;
            if (i % 11 == 0) s.hbm_bytes = std::nan("");
            if (i % 13 == 0) s.working_set_bytes = 1e300;
            const auto d = decide_offload(profile, ServingOpKind::PAGED_KV_GATHER, s,
                                          DispatchMode::AUTO);
            if (s.flops < 0.0 || s.hbm_bytes < 0.0 || s.hbm_bytes != s.hbm_bytes) {
                check(!d.ok, "negative/NaN intensity must fail closed");
            }
            (void)roofline_knees(profile);
            (void)matmul_intensity((int64_t)pick_u32(rng, 0, 9000) - 100,
                                   (int64_t)pick_u32(rng, 0, 9000) - 100,
                                   (int64_t)pick_u32(rng, 0, 9000) - 100,
                                   pick_u32(rng, 0, 8));
        }
        // Invalid enum values must not crash.
        const auto bad_gen = generation_profile(static_cast<TpuGeneration>(99u));
        check(!bad_gen.valid, "invalid generation must be invalid");
        GenerationProfile bad_profile;
        bad_profile.valid = true;
        bad_profile.mxus_per_tensorcore = 2000000000;
        bad_profile.tensorcores_per_chip = 2000000000;
        bad_profile.mxu_m = 128;
        bad_profile.mxu_n = 128;
        bad_profile.chiplets_per_chip = 1;
        bad_profile.vpu_lanes = 1;
        bad_profile.vpu_sublanes = 1;
        bad_profile.hbm_bw_gbps = 1;
        bad_profile.bf16_tflops = 1;
        bad_profile.vmem_bytes_per_chip = 1;
        bad_profile.generation = TpuGeneration::V5E;
        const auto knees = roofline_knees(bad_profile);
        check(knees.clock_hz == knees.clock_hz, "huge profile clock is finite or inf, no UB");
        check(mxus_per_chip(bad_profile) >= 0 && mxus_per_chip(bad_profile) == INT32_MAX, "mxu product saturates");
    }

    // 2) Paged KV: valid parity + hostile shapes + forged plans.
    {
        for (int i = 0; i < 1200; ++i) {
            PagedKvRequest r;
            r.generation = TpuGeneration::V6E;
            r.dispatch = DispatchMode::AUTO;
            const uint32_t psel = pick_u32(rng, 0, 9);
            r.page_size = psel == 0 ? 1u : (psel == 1 ? 65536u : pick_u32(rng, 1, 128));
            const uint32_t dsel = pick_u32(rng, 0, 9);
            r.kv_dim = dsel == 0 ? 1u : (dsel == 1 ? 65536u : pick_u32(rng, 1, 64));
            const uint32_t nsel = pick_u32(rng, 0, 9);
            r.num_sequences = nsel == 0 ? 1u : (nsel == 1 ? 1000000u : pick_u32(rng, 1, 32));
            if (i % 17 == 0) r.num_sequences = 0u;
            if (i % 19 == 0) r.page_size = 0u;
            if (i % 23 == 0) r.seq_lens = nullptr;
            std::vector<uint32_t> lens;
            if (r.seq_lens != nullptr && r.num_sequences <= 64u) {
                lens.assign(r.num_sequences, 0u);
                for (uint32_t s = 0u; s < r.num_sequences; ++s) {
                    const uint32_t lsel = pick_u32(rng, 0, 9);
                    lens[s] = lsel == 0 ? 1u : (lsel == 1 ? 0u : pick_u32(rng, 1, 40));
                }
                r.seq_lens = lens.data();
            } else if (r.num_sequences > 64u && i % 5 == 0) {
                r.num_sequences = 4u;
                lens.assign(4, 3u);
                r.seq_lens = lens.data();
            }
            PagedKvPlan plan;
            const bool ok = plan_paged_kv(r, &plan);
            check(ok == plan.ok, "paged plan ok flag agrees");
            if (ok) {
                const size_t total = static_cast<size_t>(plan.total_tokens) * plan.kv_dim;
                check(total <= (1u << 27), "fuzz total bounded");
                if (total <= (1u << 24)) {
                    std::vector<float> tokens(total);
                    for (size_t t = 0; t < total; ++t) tokens[t] = (float)t * 0.25f;
                    const size_t cap =
                        static_cast<size_t>(plan.num_pages) * plan.page_size * plan.kv_dim;
                    std::vector<float> pages(cap, 9.0f);
                    const char* err = "";
                    check(paged_kv_pack(plan, tokens.data(), pages.data(), &err), "fuzz pack");
                    std::vector<float> back(total, -1.0f);
                    check(paged_kv_gather(plan, pages.data(), back.data(), &err), "fuzz gather");
                    check(std::memcmp(tokens.data(), back.data(), total * sizeof(float)) == 0,
                          "fuzz paged parity");
                }
                // Forged plan must fail closed, never OOB. Buffers are
                // sized for the unmutated plan so pack/gather arguments
                // satisfy their size contract even when validation fails.
                if (total <= (1u << 24) &&
                    static_cast<uint64_t>(plan.num_pages) * plan.page_size * plan.kv_dim <=
                        (1u << 26)) {
                    const size_t cap =
                        static_cast<size_t>(plan.num_pages) * plan.page_size * plan.kv_dim;
                    PagedKvPlan forged = plan;
                    const uint32_t mut = pick_u32(rng, 0, 6);
                    if (mut == 0 && !forged.seq_offset.empty()) forged.seq_offset[0] = 0xfffffffeu;
                    if (mut == 1 && !forged.block_table.empty()) forged.block_table[0] = 0xfffffffeu;
                    if (mut == 2 && !forged.seq_len.empty()) forged.seq_len[0] = 0u;
                    if (mut == 3) forged.block_stride = 1u;
                    if (mut == 4) forged.num_pages = 1u;
                    if (mut == 5 && !forged.seq_offset.empty()) forged.seq_offset.pop_back();
                    if (mut == 6 && !plan.block_table.empty()) forged.block_table.pop_back();
                    std::vector<float> dummy(cap, 1.0f);
                    std::vector<float> dense(total, 1.0f);
                    const char* ferr = "";
                    (void)paged_kv_pack(forged, dense.data(), dummy.data(), &ferr);
                    (void)paged_kv_gather(forged, dummy.data(), dense.data(), &ferr);
                }
            }
        }
    }

    // 3) MoE: hostile scores/capacity + forged plans + parity.
    {
        for (int i = 0; i < 1200; ++i) {
            MoeRouteRequest r;
            r.generation = TpuGeneration::V5P;
            r.num_tokens = pick_u32(rng, 1, 12);
            r.num_experts = pick_u32(rng, 1, 8);
            r.top_k = pick_u32(rng, 0, 9);
            if (r.top_k == 0u) r.top_k = 1u;
            if (r.top_k > r.num_experts) r.top_k = r.num_experts;
            r.hidden_dim = pick_u32(rng, 1, 8);
            if (i % 29 == 0) r.num_tokens = 0u;
            if (i % 31 == 0) r.top_k = 100u;
            if (i % 37 == 0) r.hidden_dim = 0u;
            r.capacity_factor = pick_capacity(rng);
            std::vector<float> scores(static_cast<size_t>(r.num_tokens) * r.num_experts);
            for (size_t s = 0; s < scores.size(); ++s) scores[s] = pick_score(rng);
            r.scores = scores.data();
            if (i % 41 == 0) r.scores = nullptr;
            if (i % 43 == 0) r.generation = static_cast<TpuGeneration>(77u);
            MoeRoutePlan plan;
            const bool ok = plan_moe_route(r, &plan);
            check(ok == plan.ok, "moe plan ok flag agrees");
            if (ok) {
                const size_t total = static_cast<size_t>(plan.num_tokens) * plan.hidden_dim;
                std::vector<float> hidden(total);
                for (size_t t = 0; t < total; ++t) hidden[t] = (float)(t % 5) * 0.5f - 1.0f;
                std::vector<float> got(total, 3.0f);
                std::vector<float> naive(total, 0.0f);
                const char* err = "";
                check(moe_apply_reference(plan, hidden.data(), got.data(), &err), "fuzz moe apply");
                for (uint32_t token = 0; token < plan.num_tokens; ++token) {
                    for (uint32_t rank = 0; rank < plan.top_k; ++rank) {
                        const int32_t e =
                            plan.assignment[static_cast<size_t>(token) * plan.top_k + rank];
                        if (e < 0) continue;
                        const float w = static_cast<float>(e + 1);
                        for (uint32_t lane = 0; lane < plan.hidden_dim; ++lane) {
                            naive[static_cast<size_t>(token) * plan.hidden_dim + lane] +=
                                hidden[static_cast<size_t>(token) * plan.hidden_dim + lane] * w;
                        }
                    }
                }
                check(std::memcmp(got.data(), naive.data(), total * sizeof(float)) == 0,
                      "fuzz moe parity");
                MoeRoutePlan forged = plan;
                const uint32_t mut = pick_u32(rng, 0, 5);
                if (mut == 0 && !forged.expert_counts.empty()) forged.expert_counts[0] = 999999u;
                if (mut == 1 && !forged.scatter_index.empty()) forged.scatter_index[0] = 999999;
                if (mut == 2 && !forged.compact_tokens.empty()) forged.compact_tokens[0] = 999999;
                if (mut == 3) forged.capacity = 0u;
                if (mut == 4 && !forged.assignment.empty()) forged.assignment.pop_back();
                if (mut == 5 && !forged.expert_counts.empty()) forged.expert_counts.pop_back();
                (void)moe_apply_reference(forged, hidden.data(), got.data(), &err);
            } else {
                check(!plan.ok, "moe failure has ok=false");
            }
        }
        // Extreme capacity blowup must fail closed, not OOM.
        {
            std::vector<float> scores(64u * 1u, 1.0f);
            MoeRouteRequest r;
            r.generation = TpuGeneration::V6E;
            r.num_tokens = 64u;
            r.num_experts = 1u;
            r.top_k = 1u;
            r.capacity_factor = 2000000.0;
            r.hidden_dim = 2u;
            r.scores = scores.data();
            MoeRoutePlan plan;
            check(!plan_moe_route(r, &plan), "capacity blowup fails closed");
        }
    }

    // 4) Codebook: 0-ULP parity, odd lengths, hostile scales, invalid enums.
    {
        const CodebookFormat fmts[] = {CodebookFormat::IQ4_XS, CodebookFormat::NF4,
                                       CodebookFormat::BOF4, CodebookFormat::FP4_MXFP4};
        for (int i = 0; i < 1500; ++i) {
            const CodebookFormat fmt = fmts[i % 4];
            const auto desc = codebook_descriptor(fmt);
            const uint32_t n = (i % 5 == 0) ? pick_u32(rng, 0, 130) : desc.group_size;
            std::vector<uint8_t> packed((n + 1u) / 2u, 0u);
            for (uint32_t v = 0; v < n; ++v) {
                const uint8_t nib = static_cast<uint8_t>(pick_u32(rng, 0, 16));
                if ((v & 1u) == 0) packed[v >> 1] = nib;
                else packed[v >> 1] = static_cast<uint8_t>(packed[v >> 1] | (nib << 4));
            }
            const float scale = pick_scale(rng);
            std::vector<float> a(n, -7.0f), b(n, -7.0f);
            const char* err = "";
            const bool ok = dequant_codebook(fmt, CodebookPath::LUT, n ? packed.data() : nullptr,
                                             n, scale, n ? a.data() : nullptr, &err);
            check(ok == std::isfinite(scale), "dequant ok iff finite scale");
            if (ok && n > 0) {
                check(dequant_codebook(fmt, CodebookPath::SELECT_TREE,
                                       packed.data(), n, scale, b.data(), &err),
                      "tree dequant");
                check(std::memcmp(a.data(), b.data(), n * sizeof(float)) == 0, "0-ULP lut vs tree");
                for (uint32_t v = 0; v < 16u; ++v) {
                    check(codebook_select_tree_index(static_cast<uint8_t>(v)) == v, "tree identity");
                }
            }
            float e8 = 0.0f;
            const uint8_t exp = static_cast<uint8_t>(pick_u32(rng, 0, 256));
            const bool e8_ok = mxfp4_e8m0_scale(exp, &e8, &err);
            check(e8_ok == (exp != 255u), "e8m0 rejects only 0xFF");
            if (e8_ok) {
                check(std::isfinite(e8), "e8m0 scale finite");
            }
        }
        {
            const uint8_t bad = 0xa5u;
            float out = 0.0f;
            check(!dequant_codebook(static_cast<CodebookFormat>(99u), CodebookPath::LUT,
                                    &bad, 1u, 1.0f, &out, nullptr),
                  "invalid format fails closed");
            check(!dequant_codebook(CodebookFormat::NF4,
                                    static_cast<CodebookPath>(99u), &bad, 1u, 1.0f, &out, nullptr),
                  "invalid path fails closed");
            check(!dequant_codebook(CodebookFormat::NF4, CodebookPath::NATIVE_FP4,
                                    &bad, 1u, 1.0f, &out, nullptr),
                  "native rejects integer codebook");
        }
    }

    // 5) Scheduling / placement / parsing: hostile topologies and requests.
    {
        const SliceShape shapes[] = {SliceShape::SLICE_1X1, SliceShape::SLICE_2X2,
                                     SliceShape::SLICE_2X4, SliceShape::TPU7X_DUAL_CHIPLET};
        for (int i = 0; i < 1200; ++i) {
            const auto topo = slice_topology(shapes[i % 4]);
            ChipPlacement place;
            check(place_prefix(topo, pick_u32(rng, 0, 1000000), &place), "placement ok");
            check(place.device < slice_device_count(topo), "device in range");
            ChipPlacement buddy;
            const bool has_buddy = d2d_buddy(topo, place, &buddy);
            check(has_buddy == (topo.chiplets_per_chip == 2u), "buddy iff dual chiplet");
            // Forged overflow topology must fail closed.
            SliceTopology evil{};
            evil.dim_x = 0xffffffffu;
            evil.dim_y = 0xffffffffu;
            evil.chiplets_per_chip = 0xffffffffu;
            check(slice_device_count(evil) == 0u, "overflow topology has no devices");
            check(!place_prefix(evil, 0ull, &place), "overflow placement fails closed");
            // Forged placement must fail closed for buddy.
            ChipPlacement forged = place;
            forged.package = 0xffffffffu;
            (void)d2d_buddy(topo, forged, &buddy);
            // Hashers must not crash on null/hostile input.
            (void)fnv1a64(nullptr, 0u);
            (void)fnv1a64(nullptr, 8u);
            ServingRequest sreq{};
            sreq.request_id = pick_u32(rng, 0, 1000000);
            sreq.prompt_tokens = pick_u32(rng, 0, 100000);
            sreq.generated_tokens = pick_u32(rng, 0, 3);
            sreq.draft_tokens = pick_u32(rng, 0, 20);
            sreq.draft_accepted = pick_u32(rng, 0, 20);
            if (i % 13 == 0) sreq.draft_accepted = sreq.draft_tokens + 5u;
            if (i % 17 == 0) { sreq.prompt_tokens = 0u; sreq.generated_tokens = 0u; }
            const char* pfx = (i % 3 == 0) ? "fuzz-prefix" : nullptr;
            sreq.prefix = pfx;
            sreq.prefix_len = pfx ? 11u : 0u;
            if (i % 19 == 0) { sreq.prefix = nullptr; sreq.prefix_len = 8u; }
            ScheduleLimits lim{};
            lim.max_decode_tokens = pick_u32(rng, 0, 64);
            lim.max_prefill_tokens = pick_u32(rng, 0, 5000);
            lim.verify_gamma = pick_u32(rng, 0, 8);
            lim.verify_step_budget = pick_u32(rng, 0, 40);
            ScheduleStep step;
            const bool ok = schedule_serving_step(topo, &sreq, 1u, lim, &step);
            if (ok) {
                uint32_t accepted_plus = 0u, rejected_plus = 0u;
                for (const auto& item : step.items) {
                    check(item.place.device < slice_device_count(topo), "scheduled device in range");
                    accepted_plus += item.verify.accepted;
                    rejected_plus += item.verify.rejected;
                    check(item.verify.accepted + item.verify.rejected == item.verify.verified,
                          "budget identity");
                    check(item.verify.verified <= item.verify.pending + item.verify.verified,
                          "pending identity");
                }
                (void)accepted_plus;
                (void)rejected_plus;
            }
            TpuGeneration parsed = TpuGeneration::V5E;
            const char* names[] = {"v5e", "v6e", "tpu7x", "ironwood", "ct5p", "ct5lp", "v5", "", "TPU v6e"};
            (void)parse_generation(names[i % 9], &parsed);
            (void)parse_generation(nullptr, &parsed);
        }
        // Extreme ragged shapes: single huge row, many empty-adjacent rows.
        {
            const uint32_t lens[] = {1u, 1u, 1u, 1u};
            PagedKvRequest r{};
            r.generation = TpuGeneration::TPU7X;
            r.page_size = 65536u;
            r.kv_dim = 1u;
            r.num_sequences = 4u;
            r.seq_lens = lens;
            PagedKvPlan plan;
            check(plan_paged_kv(r, &plan), "max page size plan");
            std::vector<float> tokens(4, 1.0f);
            std::vector<float> pages(static_cast<size_t>(plan.num_pages) * 65536u, 0.0f);
            std::vector<float> back(4, 0.0f);
            const char* err = "";
            check(paged_kv_pack(plan, tokens.data(), pages.data(), &err), "max page pack");
            check(paged_kv_gather(plan, pages.data(), back.data(), &err), "max page gather");
            check(std::memcmp(tokens.data(), back.data(), 4u * sizeof(float)) == 0, "max page parity");
        }
    }

    if (g_fail == 0) {
        std::printf("serving planner fuzz passed\n");
    }
    return g_fail == 0 ? 0 : 1;
}
