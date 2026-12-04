// Bit-exact (0.0 max abs diff) parity tests for the branchless VREG
// 4-bit select-tree LUT (freetpu#43): select-tree vs direct-index
// reference IQ4_XS/IQ4_NL dequant + matmul, NF4/FP4 codebooks,
// 2/3-bit composition, FreeTile planning on non-power-of-2 MoE shapes,
// and zero-gather StableHLO emission.
#include "freetile/mosaic_emitter.hpp"
#include "freetile/select_tree_lut.hpp"
#include "freetile/tile_ir.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int g_fail = 0;
#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
            ++g_fail;                                                          \
            return;                                                            \
        }                                                                      \
    } while (0)

uint16_t f32_to_fp16(float f) { // round-to-nearest-even, test data only
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int exp = static_cast<int>((x >> 23) & 0xFFu) - 112;
    uint32_t frac = x & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t half = sign | (static_cast<uint32_t>(exp) << 10) | (frac >> 13);
    if ((frac & 0x1FFFu) > 0x1000u || ((frac & 0x1FFFu) == 0x1000u && (half & 1u))) ++half;
    return static_cast<uint16_t>(half);
}

void write_u16_le(uint8_t* dst, uint16_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

std::vector<uint8_t> make_iq4xs_weights(uint32_t n, uint32_t k, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> raw(static_cast<size_t>(n) * (k / 256) * sizeof(freetile::BlockIq4Xs));
    for (auto& b : raw) b = static_cast<uint8_t>(rng() & 0xFFu);
    // Force finite, non-denormal scales: d = 0.01f in every superblock.
    const uint16_t d = f32_to_fp16(0.01f);
    for (size_t i = 0; i < raw.size() / sizeof(freetile::BlockIq4Xs); ++i)
        write_u16_le(raw.data() + i * sizeof(freetile::BlockIq4Xs), d);
    return raw;
}

uint32_t f32_bits(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

bool vec_bit_exact_finite(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || f32_bits(a[i]) != f32_bits(b[i])) {
            return false;
        }
    }
    return true;
}

void test_scalar_tree_exhaustive() {
    for (auto cb : {freetile::Codebook4::IQ4_NL, freetile::Codebook4::IQ4_XS,
                    freetile::Codebook4::NF4, freetile::Codebook4::FP4_E2M1}) {
        const auto& t = freetile::codebook4_table_f32(cb);
        for (uint32_t idx = 0; idx < 16; ++idx) {
            CHECK(freetile::select_tree4_f32(idx, t.data()) == t[idx], "select_tree4_f32 exhaustive");
            CHECK(freetile::select_tree_f32(idx, t.data(), 4) == t[idx], "select_tree_f32 bits=4");
        }
    }
    int32_t ti[16];
    for (int i = 0; i < 16; ++i) ti[i] = freetile::kValuesIq4Nl[static_cast<size_t>(i)];
    for (uint32_t idx = 0; idx < 16; ++idx)
        CHECK(freetile::select_tree4_i32(idx, ti) == ti[idx], "select_tree4_i32 exhaustive");
    CHECK(freetile::select_tree_select_count(4) == 15, "4-bit tree = 15 selects");
    CHECK(freetile::select_tree_select_count(3) == 7, "3-bit tree = 7 selects");
    CHECK(freetile::select_tree_select_count(2) == 3, "2-bit tree = 3 selects");
    // 2/3-bit composition on the same primitive (IQ2/IQ3-style sub-lookups).
    const float t2[4] = {-1.5f, -0.5f, 0.25f, 2.0f};
    const float t3[8] = {-3.f, -2.f, -1.f, -0.125f, 0.125f, 1.f, 2.f, 3.f};
    for (uint32_t i = 0; i < 4; ++i) CHECK(freetile::select_tree_f32(i, t2, 2) == t2[i], "2-bit tree");
    for (uint32_t i = 0; i < 8; ++i) CHECK(freetile::select_tree_f32(i, t3, 3) == t3[i], "3-bit tree");
    bool threw = false;
    try { (void)freetile::select_tree_f32(0, t2, 5); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw, "bits=5 rejected");
    std::printf("[PASS] test_scalar_tree_exhaustive\n");
}

void test_codebook_tables() {
    const auto& iq = freetile::codebook4_table_f32(freetile::Codebook4::IQ4_XS);
    CHECK(iq[0] == -127.0f && iq[7] == -10.0f && iq[8] == 1.0f && iq[15] == 113.0f, "IQ4 table values");
    for (size_t i = 0; i < 16; ++i) {
        CHECK(iq[i] == static_cast<float>(freetile::kValuesIq4Nl[i]), "kIq4 matches kValuesIq4Nl");
    }
    CHECK(freetile::codebook4_table_f32(freetile::Codebook4::IQ4_NL) == iq, "IQ4_NL == IQ4_XS table");
    const auto& nf = freetile::codebook4_table_f32(freetile::Codebook4::NF4);
    CHECK(nf[0] == -1.0f && nf[7] == 0.0f && nf[15] == 1.0f, "NF4 endpoints/zero");
    for (int i = 1; i < 16; ++i) CHECK(nf[static_cast<size_t>(i)] > nf[static_cast<size_t>(i - 1)], "NF4 monotonic");
    const auto& fp = freetile::codebook4_table_f32(freetile::Codebook4::FP4_E2M1);
    CHECK(fp[0] == 0.0f && fp[1] == 0.5f && fp[6] == 4.0f && fp[7] == 6.0f && fp[15] == -6.0f, "FP4 E2M1 values");
    std::printf("[PASS] test_codebook_tables\n");
}

void test_dequant_bit_exact() {
    std::mt19937 rng(1234);
    // IQ4_NL rows.
    {
        std::vector<uint8_t> raw(64 * sizeof(freetile::BlockIq4Nl));
        for (auto& b : raw) b = static_cast<uint8_t>(rng() & 0xFFu);
        const uint16_t d = f32_to_fp16(0.02f);
        for (int i = 0; i < 64; ++i) write_u16_le(raw.data() + static_cast<size_t>(i) * sizeof(freetile::BlockIq4Nl), d);
        std::vector<float> a(2048), b(2048);
        freetile::dequant_iq4_nl_row(raw.data(), 2048, a.data(), true);
        freetile::dequant_iq4_nl_row(raw.data(), 2048, b.data(), false);
        CHECK(vec_bit_exact_finite(a, b), "IQ4_NL dequant 0.0 bit-exact");
    }
    // NF4 + FP4 rows (including signed -0.0 preservation on FP4 index 8).
    for (auto cb : {freetile::Codebook4::NF4, freetile::Codebook4::FP4_E2M1}) {
        std::vector<uint8_t> nib(1024);
        for (auto& x : nib) x = static_cast<uint8_t>(rng() & 0xFFu);
        nib[0] = 0x08u; // index 8 (-0.0f in FP4_E2M1), index 0 (+0.0f)
        std::vector<float> scales(64, 0.05f), a(2048), b(2048);
        freetile::dequant_codebook4_row(cb, nib.data(), scales.data(), 2048, a.data(), true);
        freetile::dequant_codebook4_row(cb, nib.data(), scales.data(), 2048, b.data(), false);
        CHECK(vec_bit_exact_finite(a, b), "NF4/FP4 dequant bit-exact");
        if (cb == freetile::Codebook4::FP4_E2M1) {
            CHECK(f32_bits(a[0]) == 0x80000000u && f32_bits(b[0]) == 0x80000000u,
                  "FP4 index 8 preserves -0.0f sign bit");
        }
    }
    std::printf("[PASS] test_dequant_bit_exact (IQ4_NL/NF4/FP4)\n");
}

void scalar_iq4_xs_ref(const uint8_t* raw, uint32_t k, float* out) {
    for (uint32_t i = 0; i < k; ++i) {
        const uint8_t* blk = raw + (i / 256u) * sizeof(freetile::BlockIq4Xs);
        const uint32_t sb_idx = i % 256u;
        const uint32_t ib = sb_idx / 32u;
        const uint32_t in_ib = sb_idx % 32u;
        const uint16_t d16 = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const uint16_t sh = static_cast<uint16_t>(blk[2]) | (static_cast<uint16_t>(blk[3]) << 8);
        const uint8_t* scales_l = blk + 4u;
        const uint8_t* qs = blk + 8u;
        const float d = freetile::fp16_to_f32(d16);
        const int32_t ls = static_cast<int32_t>(
            ((scales_l[ib / 2u] >> (4u * (ib & 1u))) & 0x0Fu) |
            (((sh >> (2u * ib)) & 3u) << 4));
        const float dl = d * static_cast<float>(ls - 32);
        const uint8_t byte = qs[ib * 16u + (in_ib % 16u)];
        const uint8_t q = (in_ib < 16u) ? (byte & 0x0Fu) : (byte >> 4);
        out[i] = dl * static_cast<float>(freetile::kValuesIq4Nl[q]);
    }
}

void test_short_tails_and_null_guards() {
    std::mt19937 rng(2026);
    const uint32_t tail_ks[] = {0, 1, 2, 15, 16, 17, 31, 32, 33, 64, 255, 256, 257, 300};
    const uint16_t d = f32_to_fp16(0.03f);
    for (uint32_t k : tail_ks) {
        // Exact-sized output buffers place ASan redzones immediately after out[k - 1].
        const size_t nsb = k == 0 ? 1u : (static_cast<size_t>(k - 1u) / 256u) + 1u;
        std::vector<uint8_t> raw_xs(nsb * sizeof(freetile::BlockIq4Xs));
        for (auto& b : raw_xs) b = static_cast<uint8_t>(rng() & 0xFFu);
        for (size_t i = 0; i < nsb; ++i) write_u16_le(raw_xs.data() + i * sizeof(freetile::BlockIq4Xs), d);

        std::vector<float> a_xs(k), b_xs(k), ref_xs(k);
        freetile::dequant_iq4_xs_row(raw_xs.data(), k, a_xs.data(), true);
        freetile::dequant_iq4_xs_row(raw_xs.data(), k, b_xs.data(), false);
        scalar_iq4_xs_ref(raw_xs.data(), k, ref_xs.data());
        CHECK(vec_bit_exact_finite(a_xs, b_xs), "IQ4_XS tail tree vs direct bit-exact");
        CHECK(vec_bit_exact_finite(a_xs, ref_xs), "IQ4_XS tail tree vs scalar ref bit-exact");

        const size_t nbnl = k == 0 ? 1u : (static_cast<size_t>(k - 1u) / 32u) + 1u;
        std::vector<uint8_t> raw_nl(nbnl * sizeof(freetile::BlockIq4Nl));
        for (auto& b : raw_nl) b = static_cast<uint8_t>(rng() & 0xFFu);
        for (size_t i = 0; i < nbnl; ++i) write_u16_le(raw_nl.data() + i * sizeof(freetile::BlockIq4Nl), d);

        std::vector<float> a_nl(k), b_nl(k);
        freetile::dequant_iq4_nl_row(raw_nl.data(), k, a_nl.data(), true);
        freetile::dequant_iq4_nl_row(raw_nl.data(), k, b_nl.data(), false);
        CHECK(vec_bit_exact_finite(a_nl, b_nl), "IQ4_NL tail tree vs direct bit-exact");
    }
    // Non-multiple-of-256 matmul tails (e.g. k=1 and k=257) + k=0 zero-fill.
    {
        std::vector<float> cz(6, 99.0f);
        freetile::iq4xs_dequant_matmul(nullptr, nullptr, cz.data(), 2, 0, 3, true);
        for (float v : cz) CHECK(f32_bits(v) == 0u, "k=0 matmul zeroes c_mn");
    }
    for (uint32_t k : {1u, 31u, 257u}) {
        const uint32_t m = 3u, n = 5u;
        const size_t nsb = (static_cast<size_t>(k - 1u) / 256u) + 1u;
        std::vector<uint8_t> w(static_cast<size_t>(n) * nsb * sizeof(freetile::BlockIq4Xs));
        for (auto& b : w) b = static_cast<uint8_t>(rng() & 0xFFu);
        for (size_t i = 0; i < w.size() / sizeof(freetile::BlockIq4Xs); ++i)
            write_u16_le(w.data() + i * sizeof(freetile::BlockIq4Xs), d);
        std::vector<float> a(static_cast<size_t>(m) * k);
        for (auto& v : a) v = static_cast<float>(static_cast<int>(rng() % 2001) - 1000) * 0.001f;
        std::vector<float> ca(static_cast<size_t>(m) * n), cb(static_cast<size_t>(m) * n);
        freetile::iq4xs_dequant_matmul(a.data(), w.data(), ca.data(), m, k, n, true);
        freetile::iq4xs_dequant_matmul(a.data(), w.data(), cb.data(), m, k, n, false);
        CHECK(vec_bit_exact_finite(ca, cb), "IQ4_XS tail matmul bit-exact");
    }
    float dummy = 0.0f;
    uint8_t dummy_blk[sizeof(freetile::BlockIq4Xs)] = {};
    auto expect_throw = [](auto fn, const char* msg) {
        bool threw = false;
        try { fn(); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw, msg);
    };
    expect_throw([&]() { freetile::dequant_iq4_xs_row(nullptr, 1, &dummy, true); }, "xs null blocks");
    expect_throw([&]() { freetile::dequant_iq4_xs_row(dummy_blk, 1, nullptr, true); }, "xs null out");
    expect_throw([&]() { freetile::dequant_iq4_nl_row(nullptr, 1, &dummy, true); }, "nl null blocks");
    expect_throw([&]() { freetile::dequant_iq4_nl_row(dummy_blk, 1, nullptr, true); }, "nl null out");
    std::printf("[PASS] test_short_tails_and_null_guards (k=0..300 IQ4_XS/NL + tail matmul)\n");
}

void test_iq4xs_matmul_shapes() {
    // Issue shapes (M x K x N). Full dequant parity over every weight of
    // every shape; matmul parity at full K,N with M capped at 8 for CI
    // speed, except 1x2304x2304 which runs fully. K,N are never capped.
    struct Shape { uint32_t m, k, n; };
    const Shape shapes[] = {{1, 2304, 2304}, {64, 2304, 2304}, {128, 2304, 2304},
                            {128, 3072, 3072}, {128, 4096, 4096}, {64, 6144, 6144}};
    for (const Shape& s : shapes) {
        auto w = make_iq4xs_weights(s.n, s.k, 42 + s.k);
        const size_t row_bytes = static_cast<size_t>(s.k / 256) * sizeof(freetile::BlockIq4Xs);
        std::vector<float> wa(s.k), wb(s.k);
        for (uint32_t r = 0; r < s.n; ++r) {
            freetile::dequant_iq4_xs_row(w.data() + r * row_bytes, s.k, wa.data(), true);
            freetile::dequant_iq4_xs_row(w.data() + r * row_bytes, s.k, wb.data(), false);
            CHECK(vec_bit_exact_finite(wa, wb), "IQ4_XS full-shape dequant bit-exact");
        }
        const uint32_t mm = std::min<uint32_t>(s.m, 8);
        std::mt19937 rng(7);
        std::vector<float> a(static_cast<size_t>(mm) * s.k);
        for (auto& v : a) v = static_cast<float>(static_cast<int>(rng() % 2001) - 1000) * 0.001f;
        std::vector<float> ca(static_cast<size_t>(mm) * s.n), cb(static_cast<size_t>(mm) * s.n);
        freetile::iq4xs_dequant_matmul(a.data(), w.data(), ca.data(), mm, s.k, s.n, true);
        freetile::iq4xs_dequant_matmul(a.data(), w.data(), cb.data(), mm, s.k, s.n, false);
        CHECK(vec_bit_exact_finite(ca, cb), "IQ4_XS dequant+matmul bit-exact");
        std::printf("  shape M=%u K=%u N=%u (matmul M_tile=%u): max_abs_diff=0.0\n", s.m, s.k, s.n, mm);
    }
    std::printf("[PASS] test_iq4xs_matmul_shapes (6 MoE shapes, 0.0 diff)\n");
}

void test_stablehlo_emission_zero_gather() {
    for (auto cb : {freetile::Codebook4::IQ4_XS, freetile::Codebook4::NF4, freetile::Codebook4::FP4_E2M1}) {
        std::string out;
        const std::string mlir = freetile::emit_stablehlo_select_tree_lut4("%arg0", {2304, 2304}, cb, 0, &out);
        CHECK(!out.empty(), "emission returns SSA");
        CHECK(freetile::count_mlir_ops(mlir, "\"stablehlo.select\"") == 15, "exactly 15 selects");
        CHECK(freetile::count_mlir_ops(mlir, "stablehlo.gather") == 0, "zero gather ops");
        CHECK(freetile::count_mlir_ops(mlir, "\"stablehlo.gather\"") == 0, "zero quoted gather ops");
        CHECK(mlir.find("tensor<2304x2304xui32>") != std::string::npos, "2304x2304 ui32 type");
        CHECK(mlir.find("tensor<2304x2304xf32>") != std::string::npos, "2304x2304 f32 type");
    }
    std::string out0, out1;
    int next_ssa = 0;
    const std::string m0 = freetile::emit_stablehlo_select_tree_lut4("%arg0", {4, 8}, freetile::Codebook4::IQ4_XS, 0, &out0, &next_ssa);
    const std::string m1 = freetile::emit_stablehlo_select_tree_lut4("%arg1", {4, 8}, freetile::Codebook4::NF4, next_ssa, &out1);
    CHECK(next_ssa > 0 && m0.find(out0 + " =") != std::string::npos &&
              m1.find(out1 + " =") != std::string::npos &&
              m1.find(out0 + " =") == std::string::npos && out0 != out1,
          "next_ssa avoids SSA collision");
    bool threw = false;
    try { (void)freetile::emit_stablehlo_select_tree_lut4("%a", {}, freetile::Codebook4::IQ4_XS, 0, nullptr); }
    catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw, "empty dims rejected");
    threw = false;
    try { (void)freetile::emit_stablehlo_select_tree_lut4("%a", {int64_t{1} << 32, int64_t{1} << 32},
                                                           freetile::Codebook4::IQ4_XS, 0, nullptr); }
    catch (const std::overflow_error&) { threw = true; }
    CHECK(threw, "overflowing snippet dims rejected");
    std::printf("[PASS] test_stablehlo_emission_zero_gather\n");
}

void test_tile_ir_planning() {
    CHECK(std::string(freetile::quant_format_name(freetile::QuantFormat::IQ4_XS)) == "iq4_xs", "name iq4_xs");
    CHECK(freetile::quant_is_codebook4(freetile::QuantFormat::IQ4_XS), "IQ4_XS is codebook4");
    CHECK(freetile::quant_is_codebook4(freetile::QuantFormat::NF4), "NF4 is codebook4");
    CHECK(!freetile::quant_is_codebook4(freetile::QuantFormat::Q4_K), "Q4_K not codebook4");
    CHECK(freetile::quant_block_size(freetile::QuantFormat::IQ4_XS) == 32, "IQ4_XS block 32");
    for (auto fmt : {freetile::QuantFormat::IQ4_XS, freetile::QuantFormat::IQ4_NL,
                     freetile::QuantFormat::NF4, freetile::QuantFormat::FP4}) {
        freetile::TileKernel k_cb; std::string reason;
        CHECK(freetile::plan_quant_matmul_kernel(
                  freetile::ChipTarget::V6E, 64, 2304, 2304, fmt,
                  freetile::DType::BF16, freetile::DType::F32, true, &k_cb, &reason),
              ("codebook plan failed: " + reason).c_str());
        CHECK(k_cb.preferred_lowering == freetile::LoweringTarget::STABLEHLO_SELECT_TREE,
              "codebook plan prefers STABLEHLO_SELECT_TREE");
    }
    // Non-power-of-2 MoE shapes plan cleanly on v5e and v6e (M<=64 planner scope).
    for (auto target : {freetile::ChipTarget::V5E, freetile::ChipTarget::V6E}) {
        for (int64_t kn : {2304, 3072, 4096, 6144}) {
            freetile::TileKernel kern; std::string reason;
            const bool ok = freetile::plan_quant_matmul_kernel(
                target, 64, kn, kn, freetile::QuantFormat::IQ4_XS,
                freetile::DType::BF16, freetile::DType::F32, true, &kern, &reason);
            CHECK(ok, ("IQ4_XS plan failed: " + reason).c_str());
            CHECK(kern.matmul.weight_dtype == freetile::DType::U4, "codebook weight dtype U4");
            CHECK(kern.preferred_lowering == freetile::LoweringTarget::STABLEHLO_SELECT_TREE,
                  "IQ4_XS prefers STABLEHLO_SELECT_TREE");
            CHECK(kern.name.find("iq4_xs") != std::string::npos, "kernel name carries iq4_xs");
            // Mosaic must refuse codebook formats (StableHLO tree is the path).
            bool threw = false;
            try { (void)freetile::emit_mosaic_kernel(kern); }
            catch (const std::runtime_error& e) {
                threw = std::string(e.what()).find("select-tree") != std::string::npos;
            }
            CHECK(threw, "mosaic refuses codebook format with select-tree diagnostic");
        }
    }
    std::printf("[PASS] test_tile_ir_planning (v5e/v6e x 2304/3072/4096/6144)\n");
}
void test_packed_codebook4_and_portable_op() {
    std::mt19937 rng(4343);
    const uint16_t d = f32_to_fp16(0.025f);
    for (auto cb : {freetile::Codebook4::NF4, freetile::Codebook4::FP4_E2M1, freetile::Codebook4::IQ4_NL}) {
        for (uint32_t k : {0u, 1u, 17u, 32u, 257u, 2304u}) {
            const size_t nb = k == 0u ? 1u : (static_cast<size_t>(k - 1u) / 32u) + 1u;
            std::vector<uint8_t> raw(nb * sizeof(freetile::BlockCodebook4));
            for (auto& b : raw) b = static_cast<uint8_t>(rng() & 0xFFu);
            for (size_t i = 0; i < nb; ++i) write_u16_le(raw.data() + i * sizeof(freetile::BlockCodebook4), d);
            std::vector<float> a(k), b(k);
            freetile::dequant_packed_codebook4_row(cb, raw.data(), k, a.data(), true);
            freetile::dequant_packed_codebook4_row(cb, raw.data(), k, b.data(), false);
            CHECK(vec_bit_exact_finite(a, b), "packed codebook4 dequant bit-exact");
        }
    }

    // Generic 2-bit (3 selects) and 3-bit (7 selects) scalar sub-lookup StableHLO emission
    // (composable primitive for future grid-codebook sub-tables such as IQ2_XXS/IQ3_XXS).
    const float t2[4] = {-1.5f, -0.5f, 0.5f, 1.5f};
    const float t3[8] = {-3.5f, -2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 3.5f};
    std::string out2, out3;
    const std::string mlir2 =
        freetile::emit_stablehlo_select_tree_lut("%arg0", {2304, 2304}, t2, 2u, "lut2", 0, &out2);
    const std::string mlir3 =
        freetile::emit_stablehlo_select_tree_lut("%arg0", {3072, 3072}, t3, 3u, "lut3", 0, &out3);
    CHECK(!out2.empty() && freetile::count_mlir_ops(mlir2, "\"stablehlo.select\"") == 3 &&
              freetile::count_mlir_ops(mlir2, "stablehlo.gather") == 0,
          "2-bit scalar sub-lookup emits 3 selects, 0 gather");
    CHECK(!out3.empty() && freetile::count_mlir_ops(mlir3, "\"stablehlo.select\"") == 7 &&
              freetile::count_mlir_ops(mlir3, "stablehlo.gather") == 0,
          "3-bit scalar sub-lookup emits 7 selects, 0 gather");

    // Portable FreeTile `codebook_dequant` semantic op across all 4 hardware targets
    // and v5e 16 MiB VMEM gather-cliff boundary characterization (<= 5.31M vs >= 9.44M).
    const auto op_v5e_cliff = freetile::plan_codebook_dequant_op(
        freetile::QuantFormat::IQ4_XS, 2304, 2304, freetile::CodebookTargetBackend::CLOUD_TPU_SELECT_TREE);
    CHECK(op_v5e_cliff.index_bits == 4u && op_v5e_cliff.select_ops == 15u &&
              op_v5e_cliff.v5e_gather_cliff_zone &&
              std::string(op_v5e_cliff.target_primitive) == "stablehlo.select_tree",
          "2304x2304 IQ4_XS is inside v5e gather-cliff band");
    const auto op_v5e_above = freetile::plan_codebook_dequant_op(
        freetile::QuantFormat::IQ4_XS, 3072, 3072, freetile::CodebookTargetBackend::CLOUD_TPU_SELECT_TREE);
    CHECK(!op_v5e_above.v5e_gather_cliff_zone && op_v5e_above.weight_elements == 3072u * 3072u,
          "3072x3072 IQ4_XS exceeds 5.31M v5e cliff band");

    const auto op_sme2 = freetile::plan_codebook_dequant_op(
        freetile::QuantFormat::IQ4_XS, 2304, 2304, freetile::CodebookTargetBackend::ARM_SME2_LUTI4);
    CHECK(std::string(op_sme2.target_primitive) == "sme2.luti4" &&
              std::string(freetile::codebook_backend_name(op_sme2.backend)) == "arm_sme2_luti4",
          "ARM SME2 lowers IQ4_XS to sme2.luti4");
    const auto op_hvx = freetile::plan_codebook_dequant_op(
        freetile::QuantFormat::IQ4_NL, 4096, 4096, freetile::CodebookTargetBackend::QUALCOMM_HVX_VLUT);
    CHECK(op_hvx.index_bits == 4u && op_hvx.select_ops == 15u &&
              std::string(op_hvx.target_primitive) == "hvx.vlut",
          "Qualcomm HVX lowers IQ4_NL to hvx.vlut");
    const auto op_pvr = freetile::plan_codebook_dequant_op(
        freetile::QuantFormat::NF4, 6144, 6144, freetile::CodebookTargetBackend::POWERVR_VOLCANIC_SELECT_TREE);
    CHECK(std::string(op_pvr.target_primitive) == "volcanic.select_tree",
          "PowerVR Volcanic lowers NF4 to volcanic.select_tree");

    bool rejected = false;
    try { (void)freetile::plan_codebook_dequant_op(freetile::QuantFormat::Q4_K, 2304, 2304); }
    catch (const std::invalid_argument&) { rejected = true; }
    CHECK(rejected, "non-codebook format rejected by plan_codebook_dequant_op");
    std::printf("[PASS] test_packed_codebook4_and_portable_op (packed NF4/FP4, 2/3-bit 3/7-select IR, 4 backends)\n");
}
} // namespace

int main() {
    test_scalar_tree_exhaustive();
    test_codebook_tables();
    test_dequant_bit_exact();
    test_short_tails_and_null_guards();
    test_iq4xs_matmul_shapes();
    test_stablehlo_emission_zero_gather();
    test_tile_ir_planning();
    test_packed_codebook4_and_portable_op();
    if (g_fail != 0) { std::printf("FAILED (%d)\n", g_fail); return 1; }
    std::printf("ALL PASSED (select-tree LUT, 0 failures)\n");
    return 0;
}
