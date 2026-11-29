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

std::vector<uint8_t> make_iq4xs_weights(uint32_t n, uint32_t k, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> raw(static_cast<size_t>(n) * (k / 256) * sizeof(freetile::BlockIq4Xs));
    for (auto& b : raw) b = static_cast<uint8_t>(rng() & 0xFFu);
    // Force finite, non-denormal scales: d = 0.01f in every superblock.
    auto* blks = reinterpret_cast<freetile::BlockIq4Xs*>(raw.data());
    const uint16_t d = f32_to_fp16(0.01f);
    for (size_t i = 0; i < raw.size() / sizeof(freetile::BlockIq4Xs); ++i)
        std::memcpy(&blks[i].d, &d, 2);
    return raw;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(a[i] - b[i])));
    return m;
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
        auto* blks = reinterpret_cast<freetile::BlockIq4Nl*>(raw.data());
        const uint16_t d = f32_to_fp16(0.02f);
        for (int i = 0; i < 64; ++i) std::memcpy(&blks[i].d, &d, 2);
        std::vector<float> a(2048), b(2048);
        freetile::dequant_iq4_nl_row(raw.data(), 2048, a.data(), true);
        freetile::dequant_iq4_nl_row(raw.data(), 2048, b.data(), false);
        CHECK(max_abs_diff(a, b) == 0.0, "IQ4_NL dequant 0.0 diff");
    }
    // NF4 + FP4 rows.
    for (auto cb : {freetile::Codebook4::NF4, freetile::Codebook4::FP4_E2M1}) {
        std::vector<uint8_t> nib(1024);
        for (auto& x : nib) x = static_cast<uint8_t>(rng() & 0xFFu);
        std::vector<float> scales(64, 0.05f), a(2048), b(2048);
        freetile::dequant_codebook4_row(cb, nib.data(), scales.data(), 2048, a.data(), true);
        freetile::dequant_codebook4_row(cb, nib.data(), scales.data(), 2048, b.data(), false);
        CHECK(max_abs_diff(a, b) == 0.0, "NF4/FP4 dequant 0.0 diff");
    }
    std::printf("[PASS] test_dequant_bit_exact (IQ4_NL/NF4/FP4)\n");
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
            CHECK(max_abs_diff(wa, wb) == 0.0, "IQ4_XS full-shape dequant 0.0 diff");
        }
        const uint32_t mm = std::min<uint32_t>(s.m, 8);
        std::mt19937 rng(7);
        std::vector<float> a(static_cast<size_t>(mm) * s.k);
        for (auto& v : a) v = static_cast<float>(static_cast<int>(rng() % 2001) - 1000) * 0.001f;
        std::vector<float> ca(static_cast<size_t>(mm) * s.n), cb(static_cast<size_t>(mm) * s.n);
        freetile::iq4xs_dequant_matmul(a.data(), w.data(), ca.data(), mm, s.k, s.n, true);
        freetile::iq4xs_dequant_matmul(a.data(), w.data(), cb.data(), mm, s.k, s.n, false);
        CHECK(max_abs_diff(ca, cb) == 0.0, "IQ4_XS dequant+matmul 0.0 diff");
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
    bool threw = false;
    try { (void)freetile::emit_stablehlo_select_tree_lut4("%a", {}, freetile::Codebook4::IQ4_XS, 0, nullptr); }
    catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw, "empty dims rejected");
    std::printf("[PASS] test_stablehlo_emission_zero_gather\n");
}

void test_tile_ir_planning() {
    CHECK(std::string(freetile::quant_format_name(freetile::QuantFormat::IQ4_XS)) == "iq4_xs", "name iq4_xs");
    CHECK(freetile::quant_is_codebook4(freetile::QuantFormat::IQ4_XS), "IQ4_XS is codebook4");
    CHECK(freetile::quant_is_codebook4(freetile::QuantFormat::NF4), "NF4 is codebook4");
    CHECK(!freetile::quant_is_codebook4(freetile::QuantFormat::Q4_K), "Q4_K not codebook4");
    CHECK(freetile::quant_block_size(freetile::QuantFormat::IQ4_XS) == 32, "IQ4_XS block 32");
    // Non-power-of-2 MoE shapes plan cleanly on v5e and v6e (M<=64 planner scope).
    for (auto target : {freetile::ChipTarget::V5E, freetile::ChipTarget::V6E}) {
        for (int64_t kn : {2304, 3072, 4096, 6144}) {
            freetile::TileKernel kern; std::string reason;
            const bool ok = freetile::plan_quant_matmul_kernel(
                target, 64, kn, kn, freetile::QuantFormat::IQ4_XS,
                freetile::DType::BF16, freetile::DType::F32, true, &kern, &reason);
            CHECK(ok, ("IQ4_XS plan failed: " + reason).c_str());
            CHECK(kern.matmul.weight_dtype == freetile::DType::U4, "codebook weight dtype U4");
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
} // namespace

int main() {
    test_scalar_tree_exhaustive();
    test_codebook_tables();
    test_dequant_bit_exact();
    test_iq4xs_matmul_shapes();
    test_stablehlo_emission_zero_gather();
    test_tile_ir_planning();
    if (g_fail != 0) { std::printf("FAILED (%d)\n", g_fail); return 1; }
    std::printf("ALL PASSED (select-tree LUT, 0 failures)\n");
    return 0;
}
