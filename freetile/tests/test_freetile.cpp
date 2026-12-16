#include "freetile/buenos_emitter.hpp"
#include "freetile/mosaic_emitter.hpp"
#include "freetile/tile_ir.hpp"

#include <cstdio>
#include <cstring>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK_TRUE(cond, msg)                                                                  \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));             \
            return 1;                                                                          \
        }                                                                                      \
    } while (0)

int main() {
    // 1. Target profiles & chip detection
    {
        const auto v5e = freetile::target_profile(freetile::ChipTarget::V5E);
        const auto v6e = freetile::target_profile(freetile::ChipTarget::V6E);
        const auto t7x = freetile::target_profile(freetile::ChipTarget::TPU7X);
        const auto b0 = freetile::target_profile(freetile::ChipTarget::BUENOS_A0);
        CHECK_TRUE(v5e.mxu_m == 128 && v5e.vmem_bytes == 16ULL * 1024ULL * 1024ULL && v5e.supports_mosaic, "V5E profile");
        CHECK_TRUE(v6e.mxu_m == 256 && v6e.vmem_bytes == 32ULL * 1024ULL * 1024ULL && v6e.supports_mosaic, "V6E profile");
        CHECK_TRUE(t7x.mxu_m == 256 && t7x.vmem_bytes == 64ULL * 1024ULL * 1024ULL &&
                   t7x.supports_mosaic && !t7x.supports_s4_native, "TPU7X profile");
        CHECK_TRUE(!b0.supports_mosaic && b0.lane_align == 64, "BUENOS_A0 hook profile");
        CHECK_TRUE(freetile::detect_chip_target("TPU v5 lite") == freetile::ChipTarget::V5E, "detect v5e");
        CHECK_TRUE(freetile::detect_chip_target("TPU v6e Trillium") == freetile::ChipTarget::V6E, "detect v6e");
        CHECK_TRUE(freetile::detect_chip_target("tpu7x-4t") == freetile::ChipTarget::TPU7X, "detect tpu7x");
        CHECK_TRUE(freetile::detect_chip_target("Pixel Tensor G5 buenos") == freetile::ChipTarget::BUENOS_A0, "detect buenos");
    }

    // 2. Auto-tiling planner + Mosaic emission for Llama-3.1-8B Q4_K projections
    {
        freetile::TileKernel k_ffn;
        std::string reason;
        const bool ok = freetile::plan_quant_matmul_kernel(
            freetile::ChipTarget::V5E, 1, 4096, 14336, freetile::QuantFormat::Q4_K,
            freetile::DType::BF16, freetile::DType::F32, false, &k_ffn, &reason);
        CHECK_TRUE(ok, ("Q4_K 4096x14336 plan failed: " + reason).c_str());
        CHECK_TRUE(k_ffn.matmul.m_padded == 8, "M=1 pads to 8");
        CHECK_TRUE(k_ffn.grid.bn == 2048 && k_ffn.grid.bk == 2048, "Picks 2048x2048 tile for 4096x14336");
        CHECK_TRUE(k_ffn.grid.dims.size() == 2 && k_ffn.grid.dims[0] == 7 && k_ffn.grid.dims[1] == 2, "Grid 7x2");
        CHECK_TRUE(k_ffn.scratch.size() == 1, "Multi-K allocates scratch");

        const auto emitted = freetile::emit_mosaic_kernel(k_ffn);
        CHECK_TRUE(emitted.mosaic_mlir.find("stable_mosaic.version = 17") != std::string::npos, "Mosaic v17 attr");
        CHECK_TRUE(emitted.mosaic_mlir.find("stable_mosaic.arith.sitofp") != std::string::npos, "S4 sitofp");
        CHECK_TRUE(emitted.mosaic_mlir.find("value = 8.000000e+00 : bf16") != std::string::npos, "Q4_K S4 +8 unshift const");
        CHECK_TRUE(emitted.mosaic_mlir.find("stable_mosaic.arith.addf") != std::string::npos, "Q4_K S4 +8 addf");
        CHECK_TRUE(emitted.mosaic_mlir.find("stable_mosaic.tpu.matmul") != std::string::npos, "tpu.matmul");
        CHECK_TRUE(emitted.mosaic_mlir.find("stable_mosaic.vector.multi_reduction") != std::string::npos, "Q4_K F32 x_sum");
        CHECK_TRUE(emitted.mosaic_mlir.find("stable_mosaic.arith.truncf") == std::string::npos,
                   "F32-output Q4_K never truncates F32 x_sum to BF16");
        CHECK_TRUE(emitted.mosaic_mlir.find("@transform_4") != std::string::npos, "5 window transforms");
        CHECK_TRUE(emitted.mosaic_mlir.find("memref<8x2048xf32, #tpu.memory_space<vmem>>") != std::string::npos, "F32 output");
        CHECK_TRUE(emitted.backend_config_json.find("\"serialization_format\": 1") != std::string::npos, "serialization_format 1");

        freetile::TileKernel k_q4k_u4;
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
            freetile::ChipTarget::V5E, 1, 1024, 1024, freetile::QuantFormat::Q4_K,
            freetile::DType::BF16, freetile::DType::F32, true, &k_q4k_u4), "Q4_K U4 1024x1024");
        const auto em_q4k_u4 = freetile::emit_mosaic_kernel(k_q4k_u4);
        CHECK_TRUE(em_q4k_u4.mosaic_mlir.find("stable_mosaic.arith.uitofp") != std::string::npos, "Q4_K U4 uitofp");
        CHECK_TRUE(em_q4k_u4.mosaic_mlir.find("vector<1024x1024xi4>") != std::string::npos, "Q4_K U4 signless vector i4");
        CHECK_TRUE(em_q4k_u4.mosaic_mlir.find("memref<1024x1024xi4, #tpu.memory_space<vmem>>") != std::string::npos,
                   "Q4_K U4 signless memref i4");
        CHECK_TRUE(em_q4k_u4.mosaic_mlir.find("xui4") == std::string::npos, "Q4_K U4 emits zero ui4 inside Mosaic");
        CHECK_TRUE(em_q4k_u4.mosaic_mlir.find("value = 8.000000e+00 : bf16") == std::string::npos, "Q4_K U4 has no +8 shift");
    }

    // 3. Single-K Q6_K and Q4_0 and Q8_0
    {
        freetile::TileKernel k_q6;
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
            freetile::ChipTarget::V5E, 4, 2048, 2048, freetile::QuantFormat::Q6_K,
            freetile::DType::BF16, freetile::DType::BF16, false, &k_q6), "Q6_K 2048x2048 single-K");
        CHECK_TRUE(k_q6.grid.dims.size() == 1 && k_q6.scratch.empty(), "Single-K 1D grid, zero scratch");
        const auto em6 = freetile::emit_mosaic_kernel(k_q6);
        CHECK_TRUE(em6.mosaic_mlir.find("stable_mosaic.arith.truncf") != std::string::npos, "BF16 output truncf");
        CHECK_TRUE(em6.mosaic_mlir.find("stable_mosaic.vector.multi_reduction") == std::string::npos, "Q6_K has no min term");

        freetile::TileKernel k_q40;
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
            freetile::ChipTarget::V5E, 1, 1024, 1024, freetile::QuantFormat::Q4_0,
            freetile::DType::BF16, freetile::DType::F32, true, &k_q40), "Q4_0 U4 1024x1024");
        const auto em40 = freetile::emit_mosaic_kernel(k_q40);
        CHECK_TRUE(em40.mosaic_mlir.find("stable_mosaic.arith.uitofp") != std::string::npos, "Q4_0 U4 uitofp");
        CHECK_TRUE(em40.mosaic_mlir.find("vector<1024x1024xi4>") != std::string::npos, "Q4_0 U4 signless vector i4");
        CHECK_TRUE(em40.mosaic_mlir.find("xui4") == std::string::npos, "Q4_0 U4 emits zero ui4 inside Mosaic");
        CHECK_TRUE(em40.mosaic_mlir.find("stable_mosaic.arith.subf") != std::string::npos, "Q4_0 U4 -8");

        freetile::TileKernel k_q80;
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
            freetile::ChipTarget::V5E, 8, 4096, 1024, freetile::QuantFormat::Q8_0,
            freetile::DType::BF16, freetile::DType::F32, false, &k_q80), "Q8_0 4096x1024");
        const auto em80 = freetile::emit_mosaic_kernel(k_q80);
        CHECK_TRUE(em80.mosaic_mlir.find("stable_mosaic.scf.if") != std::string::npos, "Multi-K scf.if");
    }

    // 4. Ineligible shapes & BUENOS_A0 hook behavior
    {
        freetile::TileKernel bad;
        std::string reason;
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
            freetile::ChipTarget::V5E, 1, 4096, 128256, freetile::QuantFormat::Q6_K,
            freetile::DType::BF16, freetile::DType::F32, false, &bad, &reason),
            "128256 is divisible by 128 so Q6_K succeeds");

        CHECK_TRUE(!freetile::plan_quant_matmul_kernel(
            freetile::ChipTarget::V5E, 1, 4096, 32064, freetile::QuantFormat::Q4_K,
            freetile::DType::BF16, freetile::DType::F32, false, &bad, &reason),
            "N=32064 (not div by 128) cleanly rejected");
        CHECK_TRUE(!reason.empty(), "Rejection provides reason");

        freetile::TileKernel b0_k;
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
            freetile::ChipTarget::BUENOS_A0, 1, 1024, 1024, freetile::QuantFormat::Q8_0,
            freetile::DType::BF16, freetile::DType::BF16, false, &b0_k), "BUENOS_A0 plans TileKernel IR");
        CHECK_TRUE(b0_k.preferred_lowering == freetile::LoweringTarget::FREETPU_DGC0_HOOK,
                   "BUENOS_A0 selects FREETPU_DGC0_HOOK");
        bool threw = false;
        try {
            (void)freetile::emit_mosaic_kernel(b0_k);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK_TRUE(threw, "BUENOS_A0 cleanly rejects Mosaic emission");
    }

    // 5. Base64 sanity check ("Man" -> "TWFu", "Ma" -> "TWE=", "M" -> "TQ==")
    {
        CHECK_TRUE(freetile::base64_encode("Man") == "TWFu", "b64 Man");
        CHECK_TRUE(freetile::base64_encode("Ma") == "TWE=", "b64 Ma");
        CHECK_TRUE(freetile::base64_encode("M") == "TQ==", "b64 M");
    }

    // 6. TilePlannerConfig extension hook seam (allows external tuning overrides with zero fork)
    {
        auto custom_hook = [](freetile::ChipTarget, int64_t, int64_t, int64_t, freetile::QuantFormat,
                              freetile::DType, freetile::DType, bool, void* user_data) -> freetile::TileShapeOverride {
            int* called = static_cast<int*>(user_data);
            *called += 1;
            return {true, 16, 512, 512};
        };
        int hook_calls = 0;
        freetile::TilePlannerConfig cfg;
        cfg.schedule_hook = custom_hook;
        cfg.hook_user_data = &hook_calls;
        freetile::TileKernel k_ov;
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
            freetile::ChipTarget::V5E, 1, 4096, 14336, freetile::QuantFormat::Q4_K,
            freetile::DType::BF16, freetile::DType::F32, false, &k_ov, nullptr, &cfg),
            "Hook override plans Q4_K kernel");
        CHECK_TRUE(hook_calls == 1, "Schedule hook invoked once");
        CHECK_TRUE(k_ov.grid.bm == 16 && k_ov.grid.bn == 512 && k_ov.grid.bk == 512,
                   "Schedule hook overrides (bm, bn, bk)");
    }

    // 7. Validation rejects mismatched operand & scratch windows against grid tile dims
    {
        freetile::TileKernel k_val;
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
            freetile::ChipTarget::V5E, 1, 512, 256, freetile::QuantFormat::Q4_K,
            freetile::DType::BF16, freetile::DType::F32, false, &k_val), "Plan Q4_K 512x256");
        CHECK_TRUE(k_val.grid.bn == 256, "bn == 256");

        // Mutate output window from 256 -> 128 on bn=256 grid: divides global N=256, must still fail
        freetile::TileKernel bad_out = k_val;
        bad_out.operands.back().window_bounds[1] = 128;
        std::string verr;
        CHECK_TRUE(!bad_out.validate(&verr), "Output window 128 != bn 256 rejected");
        bool threw = false;
        try {
            (void)freetile::emit_mosaic_kernel(bad_out);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK_TRUE(threw, "emit_mosaic_kernel throws on mismatched output window");

        // Mutate scale window rows
        freetile::TileKernel bad_d = k_val;
        bad_d.operands[2].window_bounds[0] = 8;
        CHECK_TRUE(!bad_d.validate(&verr), "Scale window mismatch rejected");

        // Mutate scratch accumulator window on multi-K kernel
        freetile::TileKernel k_mk;
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
            freetile::ChipTarget::V5E, 1, 4096, 1024, freetile::QuantFormat::Q8_0,
            freetile::DType::BF16, freetile::DType::F32, false, &k_mk), "Plan multi-K Q8_0");
        CHECK_TRUE(k_mk.scratch.size() == 1, "Multi-K has scratch");
        k_mk.scratch[0].window_bounds[1] = 128;
        CHECK_TRUE(!k_mk.validate(&verr), "Scratch window mismatch rejected");
    }

    // 8. Default dense planner handles aligned K < 128 (e.g. M=8, K=64, N=128 and K=96) without schedule hook
    {
        freetile::TileKernel k_d64;
        std::string reason;
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
            freetile::ChipTarget::V5E, 8, 64, 128, freetile::QuantFormat::NONE,
            freetile::DType::BF16, freetile::DType::F32, false, &k_d64, &reason),
            ("Dense M=8 K=64 N=128 plan failed: " + reason).c_str());
        CHECK_TRUE(k_d64.grid.bm == 8 && k_d64.grid.bk == 64 && k_d64.grid.bn == 128,
                   "Dense K=64 selects 8x64x128 tile");
        CHECK_TRUE(k_d64.grid.dims.size() == 1 && k_d64.grid.dims[0] == 1, "Dense K=64 single-K 1D grid");
        CHECK_TRUE(k_d64.validate(&reason), "Dense K=64 validates cleanly");
        const auto em_d64 = freetile::emit_mosaic_kernel(k_d64);
        CHECK_TRUE(em_d64.mosaic_mlir.find("vector<8x64xbf16>") != std::string::npos, "Dense K=64 vector<8x64xbf16>");

        freetile::TileKernel k_d96;
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
            freetile::ChipTarget::V5E, 8, 96, 128, freetile::QuantFormat::NONE,
            freetile::DType::BF16, freetile::DType::BF16, false, &k_d96, &reason),
            ("Dense M=8 K=96 N=128 plan failed: " + reason).c_str());
        CHECK_TRUE(k_d96.grid.bk == 96 && k_d96.validate(&reason), "Dense K=96 selects bk=96 and validates");

        // M=8, K=192, N=128 on V5E: 192 % 128 != 0, so split-K bk=64 is illegal; whole-K bk=192 fits VMEM
        freetile::TileKernel k_d192;
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
            freetile::ChipTarget::V5E, 8, 192, 128, freetile::QuantFormat::NONE,
            freetile::DType::BF16, freetile::DType::F32, false, &k_d192, &reason),
            ("Dense M=8 K=192 N=128 plan failed: " + reason).c_str());
        CHECK_TRUE(k_d192.grid.bk == 192 && k_d192.grid.dims.size() == 1 && k_d192.validate(&reason),
                   "Dense K=192 selects whole-K bk=192 (1D grid) instead of unaligned split-K bk=64");

        // Manually constructed unaligned split-K (bk=64 on K=192) on V5E must fail validate() & throw on emit
        freetile::TileKernel bad_splitk = k_d192;
        bad_splitk.grid.bk = 64;
        bad_splitk.grid.dims = {1, 3};
        bad_splitk.grid.semantics = {freetile::DimensionSemantics::PARALLEL, freetile::DimensionSemantics::ARBITRARY};
        bad_splitk.operands[0].window_bounds = {8, 64};
        bad_splitk.operands[1].window_bounds = {64, 128};
        bad_splitk.scratch.push_back(
            {"acc", freetile::MemorySpace::VMEM, freetile::DType::F32, {8, 128}, {8, 128}, false, true});
        std::string verr;
        CHECK_TRUE(!bad_splitk.validate(&verr), "Unaligned Mosaic split-K bk=64 on K=192 rejected by validate()");
        bool threw = false;
        try {
            (void)freetile::emit_mosaic_kernel(bad_splitk);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK_TRUE(threw, "Unaligned Mosaic split-K bk=64 throws in emit_mosaic_kernel()");

        // When K is not divisible by 128 and whole-K exceeds V5E 16 MiB VMEM (65600*128*2 = 16.8 MiB),
        // planner must cleanly fail instead of emitting an unaligned split-K window
        freetile::TileKernel bad_huge;
        std::string huge_reason;
        CHECK_TRUE(!freetile::plan_quant_matmul_kernel(
            freetile::ChipTarget::V5E, 8, 65600, 128, freetile::QuantFormat::NONE,
            freetile::DType::BF16, freetile::DType::F32, false, &bad_huge, &huge_reason),
            "Oversized non-128-aligned dense K cleanly fails when whole-K exceeds VMEM");
        CHECK_TRUE(!huge_reason.empty(), "Oversized non-128-aligned dense K provides diagnostic");
    }

    // 9. Positional activation window transforms (renaming operand 0 to "act" preserves transforms)
    {
        // Single-K multi-N kernel (N=4096, bn=2048 -> 2 N tiles)
        freetile::TileKernel k_sk;
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
            freetile::ChipTarget::V5E, 1, 512, 4096, freetile::QuantFormat::Q4_K,
            freetile::DType::BF16, freetile::DType::F32, false, &k_sk), "Plan single-K multi-N Q4_K");
        CHECK_TRUE(k_sk.grid.dims.size() == 1 && k_sk.grid.dims[0] == 2, "Single-K 2 N tiles");
        const auto em_sk_orig = freetile::emit_mosaic_kernel(k_sk);
        k_sk.operands[0].name = "act";
        const auto em_sk_renamed = freetile::emit_mosaic_kernel(k_sk);
        CHECK_TRUE(em_sk_renamed.mosaic_mlir == em_sk_orig.mosaic_mlir,
                   "Single-K multi-N window transforms ignore activation name");

        // Multi-K kernel (K=4096, N=4096 -> 2D grid)
        freetile::TileKernel k_mk;
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
            freetile::ChipTarget::V5E, 1, 4096, 4096, freetile::QuantFormat::Q4_K,
            freetile::DType::BF16, freetile::DType::F32, false, &k_mk), "Plan multi-K Q4_K");
        CHECK_TRUE(k_mk.grid.dims.size() == 2, "Multi-K 2D grid");
        const auto em_mk_orig = freetile::emit_mosaic_kernel(k_mk);
        k_mk.operands[0].name = "act";
        const auto em_mk_renamed = freetile::emit_mosaic_kernel(k_mk);
        CHECK_TRUE(em_mk_renamed.mosaic_mlir == em_mk_orig.mosaic_mlir,
                   "Multi-K window transforms ignore activation name");

        // Multi-K with PARALLEL K axis must fail validation & throw on emit
        freetile::TileKernel bad_sem = k_mk;
        bad_sem.grid.semantics[1] = freetile::DimensionSemantics::PARALLEL;
        std::string verr;
        CHECK_TRUE(!bad_sem.validate(&verr), "Multi-K PARALLEL K axis rejected by validate()");
        bool threw = false;
        try {
            (void)freetile::emit_mosaic_kernel(bad_sem);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK_TRUE(threw, "Multi-K PARALLEL K axis throws in emit_mosaic_kernel()");
    }

    // 10. Unknown QuantFormat rejected cleanly before modulo
    {
        freetile::TileKernel bad_fmt;
        std::string reason;
        const bool ok = freetile::plan_quant_matmul_kernel(
            freetile::ChipTarget::V5E, 1, 512, 256, static_cast<freetile::QuantFormat>(99),
            freetile::DType::BF16, freetile::DType::F32, false, &bad_fmt, &reason);
        CHECK_TRUE(!ok && !reason.empty(), "Unknown QuantFormat cleanly rejected with diagnostic");
    }

    // 11. F32 scales/mins preserved without BF16 narrowing in TileKernel & Mosaic MLIR
    {
        freetile::TileKernel k_f32s;
        std::string reason;
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
            freetile::ChipTarget::V5E, 1, 256, 128, freetile::QuantFormat::Q4_K,
            freetile::DType::F32, freetile::DType::F32, false, &k_f32s, &reason),
            ("Q4_K F32 scales plan failed: " + reason).c_str());
        CHECK_TRUE(k_f32s.matmul.scale_dtype == freetile::DType::F32 &&
                   k_f32s.operands[2].dtype == freetile::DType::F32 &&
                   k_f32s.operands[3].dtype == freetile::DType::F32,
                   "Q4_K preserves F32 d/m operand dtypes");
        const auto em_f32s = freetile::emit_mosaic_kernel(k_f32s);
        CHECK_TRUE(em_f32s.mosaic_mlir.find("memref<8x128xf32, #tpu.memory_space<vmem>>") != std::string::npos,
                   "F32 scale/min memrefs emitted as f32");
        CHECK_TRUE(em_f32s.mosaic_mlir.find("vector<1x128xbf16>) -> vector<1x128xf32>") == std::string::npos,
                   "F32 scale/min skips bf16->f32 extf");
    }

    // 12. Unsupported memory spaces (e.g. 4096x4096 BF16 HBM weight window on V5E) rejected
    {
        freetile::TileKernel bad_hbm;
        bad_hbm.name = "ft_dense_hbm_bypass";
        bad_hbm.target = freetile::ChipTarget::V5E;
        bad_hbm.grid.dims = {1};
        bad_hbm.grid.semantics = {freetile::DimensionSemantics::PARALLEL};
        bad_hbm.grid.bm = 8;
        bad_hbm.grid.bn = 4096;
        bad_hbm.grid.bk = 4096;
        bad_hbm.matmul.m = 8;
        bad_hbm.matmul.m_padded = 8;
        bad_hbm.matmul.n = 4096;
        bad_hbm.matmul.k = 4096;
        bad_hbm.matmul.quant = freetile::QuantFormat::NONE;
        bad_hbm.matmul.quant_block_size = 1;
        bad_hbm.matmul.has_min = false;
        bad_hbm.matmul.act_dtype = freetile::DType::BF16;
        bad_hbm.matmul.weight_dtype = freetile::DType::BF16;
        bad_hbm.matmul.out_dtype = freetile::DType::F32;
        bad_hbm.operands.push_back({"x", freetile::MemorySpace::VMEM, freetile::DType::BF16, {8, 4096}, {8, 4096}, false, false});
        bad_hbm.operands.push_back({"w", freetile::MemorySpace::HBM, freetile::DType::BF16, {4096, 4096}, {4096, 4096}, false, false});
        bad_hbm.operands.push_back({"out", freetile::MemorySpace::VMEM, freetile::DType::F32, {8, 4096}, {8, 4096}, true, false});

        std::string verr;
        CHECK_TRUE(!bad_hbm.validate(&verr), "4096x4096 HBM-tagged weight window rejected by validate()");
        bool threw = false;
        try {
            (void)freetile::emit_mosaic_kernel(bad_hbm);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK_TRUE(threw, "4096x4096 HBM-tagged weight window throws in emit_mosaic_kernel()");

        // Even a small SMEM-tagged operand must be rejected on Mosaic targets
        freetile::TileKernel bad_smem;
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
            freetile::ChipTarget::V5E, 8, 64, 128, freetile::QuantFormat::NONE,
            freetile::DType::BF16, freetile::DType::F32, false, &bad_smem), "Plan small dense kernel");
        bad_smem.operands[1].space = freetile::MemorySpace::SMEM;
        CHECK_TRUE(!bad_smem.validate(&verr), "SMEM-tagged weight window rejected on Mosaic target");
    }

    // 13. Classic locale invariant (digit-grouping global locale must never emit "2,048")
    {
        struct CommaNumpunct : std::numpunct<char> {
            char do_thousands_sep() const override { return ','; }
            std::string do_grouping() const override { return "\3"; }
        };
        const std::locale prev_loc = std::locale::global(std::locale(std::locale::classic(), new CommaNumpunct()));
        struct LocaleGuard {
            std::locale prev;
            ~LocaleGuard() { std::locale::global(prev); }
        } guard{prev_loc};

        freetile::TileKernel k_loc;
        std::string reason;
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
            freetile::ChipTarget::V5E, 1, 4096, 14336, freetile::QuantFormat::Q4_K,
            freetile::DType::BF16, freetile::DType::F32, false, &k_loc, &reason), "Plan under grouping locale");
        CHECK_TRUE(k_loc.name.find(',') == std::string::npos, "Kernel name contains no locale commas");
        const auto em_loc = freetile::emit_mosaic_kernel(k_loc);
        CHECK_TRUE(em_loc.mosaic_mlir.find("2,048") == std::string::npos, "Mosaic MLIR contains no grouped 2,048");
        CHECK_TRUE(em_loc.mosaic_mlir.find("memref<8x2048xf32, #tpu.memory_space<vmem>>") != std::string::npos,
                   "Mosaic MLIR preserves clean 2048 dimension under grouping locale");
        CHECK_TRUE(em_loc.cache_key.find(',') == std::string::npos, "Mosaic cache_key contains no locale commas");
    }

    // 14. Unsafe kernel names (quotes, backslashes, whitespace, leading digits) rejected
    {
        freetile::TileKernel k_name;
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
            freetile::ChipTarget::V5E, 8, 64, 128, freetile::QuantFormat::NONE,
            freetile::DType::BF16, freetile::DType::F32, false, &k_name), "Plan dense kernel for name test");
        std::string verr;
        for (const char* bad : {"bad\"name\\x", "bad name", "123leading_digit", "bad\nname"}) {
            k_name.name = bad;
            CHECK_TRUE(!k_name.validate(&verr), "Unsafe kernel.name rejected by validate()");
            bool threw = false;
            try {
                (void)freetile::emit_mosaic_kernel(k_name);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            CHECK_TRUE(threw, "Unsafe kernel.name throws in emit_mosaic_kernel()");
        }

        // Valid kernel.name colliding with default "transform_0" must disambiguate transform symbol
        k_name.name = "transform_0";
        CHECK_TRUE(k_name.validate(&verr), "kernel.name='transform_0' validates cleanly");
        const auto em_col = freetile::emit_mosaic_kernel(k_name);
        const size_t first_sym = em_col.mosaic_mlir.find("sym_name = \"transform_0\"");
        CHECK_TRUE(first_sym != std::string::npos, "Entry point keeps sym_name = \"transform_0\"");
        CHECK_TRUE(em_col.mosaic_mlir.find("sym_name = \"transform_0\"", first_sym + 1) == std::string::npos,
                   "No duplicate sym_name = \"transform_0\" in emitted module");
        CHECK_TRUE(em_col.mosaic_mlir.find("transform_indices = @_transform_0") != std::string::npos &&
                   em_col.mosaic_mlir.find("sym_name = \"_transform_0\"") != std::string::npos,
                   "Colliding transform_0 disambiguated to @_transform_0");
    }

    // 15. escape_mlir_string_literal escapes all ASCII control bytes (incl. \f, \v, \r, \0, 0x7F)
    {
        std::string raw("a\"b\\c\nd\te\vf\fg\rh");
        raw.push_back('\0');
        raw.push_back(static_cast<char>(0x7F));
        const std::string esc = freetile::escape_mlir_string_literal(raw);
        CHECK_TRUE(esc == "a\\\"b\\\\c\\nd\\te\\0Bf\\0Cg\\0Dh\\00\\7F",
                   "escape_mlir_string_literal matches MLIR lexer escape grammar");
        for (unsigned char c : esc) {
            CHECK_TRUE(c >= 0x20U && c < 0x7FU, "Escaped MLIR string contains only printable ASCII");
        }
    }

    // 16. Zero-dep BUENOS_A0 VLIW / DGC0 emitter (Q8_0, W8A16/BF16, Mode-A SiLU/GELU, locale safety)
    {
        std::vector<uint8_t> dummy_interp(4096u, 0xABu);
        dummy_interp[0] = 0x7fu;
        dummy_interp[1] = 'E';
        dummy_interp[2] = 'L';
        dummy_interp[3] = 'F';

        // 16a. Lower plan_quant_matmul_kernel(BUENOS_A0, 1x1024x1024 Q8_0 BF16->BF16) via AUTO -> W8A16_PT_1X
        freetile::TileKernel k_b0_w8a16;
        std::string reason;
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
                       freetile::ChipTarget::BUENOS_A0, 1, 1024, 1024, freetile::QuantFormat::Q8_0,
                       freetile::DType::BF16, freetile::DType::BF16, false, &k_b0_w8a16, &reason),
                   ("BUENOS_A0 Q8_0 BF16 plan failed: " + reason).c_str());
        freetile::BuenosEmitOptions w16_opts;
        w16_opts.w8a16_pt_scale = 0.015625f;
        w16_opts.dive_interp = dummy_interp.data();
        w16_opts.dive_interp_size = dummy_interp.size();
        const auto w16_res = freetile::emit_buenos_kernel(k_b0_w8a16, w16_opts);
        CHECK_TRUE(w16_res.resolved_mode == freetile::BuenosKernelMode::W8A16_PT_1X, "AUTO selects W8A16_PT_1X");
        CHECK_TRUE(!w16_res.dgc0.empty() && (w16_res.dgc0.size() % 64u) == 0u, "W8A16 DGC0 64-byte aligned");
        freetile::BuenosDgc0Summary w16_sum;
        CHECK_TRUE(freetile::inspect_buenos_dgc0(w16_res.dgc0.data(), w16_res.dgc0.size(), &w16_sum, &reason),
                   ("inspect_buenos_dgc0 W8A16 failed: " + reason).c_str());
        CHECK_TRUE(w16_sum.input_sizes.size() == 1u && w16_sum.input_sizes[0] == 1024u * 4u, "W8A16 FP32 input size");
        CHECK_TRUE(w16_sum.output_sizes.size() == 1u && w16_sum.output_sizes[0] == 1024u * 4u, "W8A16 FP32 output size");
        CHECK_TRUE(w16_sum.has_params && w16_sum.ext2_size == 1024u * 1024u, "W8A16 ext2 size");

        // 16b. Plan and emit W8A8 with Mode-A fused SiLU & GELU epilogues + simulator check
        for (const auto act : {freetile::EpilogueActivation::SILU, freetile::EpilogueActivation::GELU}) {
            freetile::TileKernel k_fused;
            CHECK_TRUE(freetile::plan_buenos_matmul_kernel(
                           4, 32, 32, freetile::QuantFormat::Q8_0,
                           freetile::DType::S8, freetile::DType::S8, act, &k_fused, &reason),
                       ("plan_buenos_matmul_kernel fused failed: " + reason).c_str());
            freetile::BuenosEmitOptions fopts;
            fopts.dive_interp = dummy_interp.data();
            fopts.dive_interp_size = dummy_interp.size();
            const auto fres = freetile::emit_buenos_kernel(k_fused, fopts);
            CHECK_TRUE(fres.resolved_mode == freetile::BuenosKernelMode::W8A8_INT8, "Fused W8A8_INT8 mode");
            CHECK_TRUE(fres.mode_a_max_lsb_err > 0.0f && fres.mode_a_max_lsb_err < 0.05f, "Mode-A LSB error bound");
            uint8_t probe[4] = {0u, 64u, 128u, 255u};
            int8_t out_q[4] = {0, 0, 0, 0};
            CHECK_TRUE(freetile::buenos_simulate_c5_mode_a_fused(fres.chunks[5], probe, 4, out_q, &reason),
                       ("buenos_simulate_c5_mode_a_fused failed: " + reason).c_str());
            // At u_mid = 128 (q_mid = 0, x = 0), both SiLU(0) and GELU(0) equal 0.
            CHECK_TRUE(out_q[2] == 0, "Mode-A fused activation preserves f(0) == 0");
            freetile::BuenosDgc0Summary fsum;
            CHECK_TRUE(freetile::inspect_buenos_dgc0(fres.dgc0.data(), fres.dgc0.size(), &fsum, &reason),
                       ("inspect_buenos_dgc0 fused failed: " + reason).c_str());
            CHECK_TRUE(fsum.input_sizes.size() == 1u && fsum.input_sizes[0] == 4u * 32u, "Fused input size");
            CHECK_TRUE(fsum.output_sizes.size() == 1u && fsum.output_sizes[0] == 4u * 32u, "Fused output size");
        }

        // 16c. Dynamic-weights 2-input 0-param DGC0
        freetile::TileKernel k_dyn;
        CHECK_TRUE(freetile::plan_buenos_matmul_kernel(
                       1, 1024, 1024, freetile::QuantFormat::Q8_0,
                       freetile::DType::S8, freetile::DType::S8,
                       freetile::EpilogueActivation::NONE, &k_dyn, &reason),
                   "Plan BUENOS_A0 lt_1x1024x1024");
        freetile::BuenosEmitOptions dopts;
        dopts.mode = freetile::BuenosKernelMode::W8A8_DYN_WEIGHTS;
        dopts.dive_interp = dummy_interp.data();
        dopts.dive_interp_size = dummy_interp.size();
        const auto dres = freetile::emit_buenos_kernel(k_dyn, dopts);
        freetile::BuenosDgc0Summary dsum;
        CHECK_TRUE(freetile::inspect_buenos_dgc0(dres.dgc0.data(), dres.dgc0.size(), &dsum, &reason),
                   ("inspect_buenos_dgc0 dyn failed: " + reason).c_str());
        CHECK_TRUE(dsum.input_sizes.size() == 2u && !dsum.has_params, "Dynamic weights has 2 inputs & 0 params");
        CHECK_TRUE(dsum.input_sizes[1] == dres.ext2_bytes, "Dynamic weights input[1] matches ext2_bytes");

        // 16d. Mosaic emitter rejects non-NONE epilogue activation cleanly; Buenos rejects Cloud TPU targets
        freetile::TileKernel k_v5e;
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
                       freetile::ChipTarget::V5E, 8, 64, 128, freetile::QuantFormat::NONE,
                       freetile::DType::BF16, freetile::DType::F32, false, &k_v5e),
                   "Plan V5E dense kernel");
        bool threw_buenos = false;
        try {
            (void)freetile::emit_buenos_kernel(k_v5e);
        } catch (const std::runtime_error&) {
            threw_buenos = true;
        }
        CHECK_TRUE(threw_buenos, "emit_buenos_kernel rejects V5E target");

        k_v5e.matmul.activation = freetile::EpilogueActivation::SILU;
        bool threw_mosaic_act = false;
        try {
            (void)freetile::emit_mosaic_kernel(k_v5e);
        } catch (const std::runtime_error&) {
            threw_mosaic_act = true;
        }
        CHECK_TRUE(threw_mosaic_act, "emit_mosaic_kernel rejects fused SiLU epilogue");
    }

    // 17. Whole-K candidate included for lane-aligned non-power-of-two K (e.g. K=384, 1536)
    //     under tight VMEM budgets where split-K double-buffering + scratch exceeds the cap.
    {
        auto bm512_only_hook = [](freetile::ChipTarget, int64_t, int64_t, int64_t, freetile::QuantFormat,
                                  freetile::DType, freetile::DType, bool, void*) -> freetile::TileShapeOverride {
            return {true, 512, 0, 0};
        };
        auto bm512_bk384_hook = [](freetile::ChipTarget, int64_t, int64_t, int64_t, freetile::QuantFormat,
                                   freetile::DType, freetile::DType, bool, void*) -> freetile::TileShapeOverride {
            return {true, 512, 0, 384};
        };

        const size_t cap_5pct = (freetile::target_profile(freetile::ChipTarget::V5E).vmem_bytes * 5ULL) / 100ULL;

        freetile::TilePlannerConfig cfg_no_bk_hint;
        cfg_no_bk_hint.max_vmem_pct = 5;
        cfg_no_bk_hint.schedule_hook = bm512_only_hook;

        freetile::TilePlannerConfig cfg_with_bk_hint;
        cfg_with_bk_hint.max_vmem_pct = 5;
        cfg_with_bk_hint.schedule_hook = bm512_bk384_hook;

        freetile::TileKernel k_auto, k_hinted;
        std::string reason;
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
                       freetile::ChipTarget::V5E, 64, 384, 128, freetile::QuantFormat::NONE,
                       freetile::DType::BF16, freetile::DType::F32, false, &k_auto, &reason, &cfg_no_bk_hint),
                   ("Dense V5E K=384 5%-VMEM plan without bk hint failed: " + reason).c_str());
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
                       freetile::ChipTarget::V5E, 64, 384, 128, freetile::QuantFormat::NONE,
                       freetile::DType::BF16, freetile::DType::F32, false, &k_hinted, &reason, &cfg_with_bk_hint),
                   ("Dense V5E K=384 5%-VMEM plan with bk=384 hint failed: " + reason).c_str());

        CHECK_TRUE(k_auto.grid.bm == 512 && k_auto.grid.bn == 128 && k_auto.grid.bk == 384,
                   "K=384 tight-VMEM selects whole-K bk=384 without needing bk hint");
        CHECK_TRUE(k_auto.grid.dims.size() == 1 && k_auto.grid.dims[0] == 1 && k_auto.scratch.empty(),
                   "Whole-K bk=384 uses 1D grid with zero scratch");
        CHECK_TRUE(k_auto.vmem_footprint_bytes() == 753664ULL && k_auto.vmem_footprint_bytes() <= cap_5pct,
                   "Whole-K bk=384 footprint 753664 B fits within 5% V5E VMEM cap (838860 B)");
        CHECK_TRUE(k_auto.vmem_footprint_bytes() == k_hinted.vmem_footprint_bytes() &&
                       k_auto.grid.bk == k_hinted.grid.bk,
                   "Un-hinted plan matches bk=384 hinted plan");
        CHECK_TRUE(k_auto.validate(&reason), ("Whole-K K=384 validate failed: " + reason).c_str());
        const auto em_384 = freetile::emit_mosaic_kernel(k_auto);
        CHECK_TRUE(em_384.mosaic_mlir.find("vector<512x384xbf16>") != std::string::npos,
                   "Whole-K K=384 emits clean Mosaic MLIR");

        // Also verify K=1536 lane-aligned dense planning validates cleanly on V5E without regressions.
        freetile::TileKernel k_1536;
        CHECK_TRUE(freetile::plan_quant_matmul_kernel(
                       freetile::ChipTarget::V5E, 64, 1536, 128, freetile::QuantFormat::NONE,
                       freetile::DType::BF16, freetile::DType::F32, false, &k_1536, &reason),
                   ("Dense V5E K=1536 plan failed: " + reason).c_str());
        CHECK_TRUE(k_1536.validate(&reason), ("Dense V5E K=1536 validate failed: " + reason).c_str());
    }

    // 18. inspect_buenos_dgc0 rejects uint64_t offset+size wraparound & zero-size ext slices
    {
        std::vector<uint8_t> dummy_interp(4096u, 0xABu);
        dummy_interp[0] = 0x7fu;
        dummy_interp[1] = 'E';
        dummy_interp[2] = 'L';
        dummy_interp[3] = 'F';
        freetile::TileKernel tk;
        std::string reason;
        CHECK_TRUE(freetile::plan_buenos_matmul_kernel(
                       1, 64, 64, freetile::QuantFormat::Q8_0,
                       freetile::DType::S8, freetile::DType::S8,
                       freetile::EpilogueActivation::NONE, &tk, &reason),
                   "Plan 1x64x64 for DGC0 wraparound test");
        freetile::BuenosEmitOptions opts;
        opts.dive_interp = dummy_interp.data();
        opts.dive_interp_size = dummy_interp.size();
        const auto emitted = freetile::emit_buenos_kernel(tk, opts);
        CHECK_TRUE(!emitted.dgc0.empty(), "Emitted DGC0 non-empty");

        // Locate external_buffers[0] offset inside DGC0 FlatBuffer by finding ext0_offset u64.
        freetile::BuenosDgc0Summary sum;
        CHECK_TRUE(freetile::inspect_buenos_dgc0(emitted.dgc0.data(), emitted.dgc0.size(), &sum, &reason),
                   "Baseline inspect_buenos_dgc0 passes");

        std::vector<uint8_t> wrapped = emitted.dgc0;
        bool patched = false;
        for (size_t i = 0; i + 16u <= wrapped.size(); ++i) {
            uint64_t v0 = 0, v1 = 0;
            std::memcpy(&v0, wrapped.data() + i, 8u);
            std::memcpy(&v1, wrapped.data() + i + 8u, 8u);
            if ((v0 == sum.ext0_offset && v1 == sum.ext0_size) ||
                (v1 == sum.ext0_offset && v0 == sum.ext0_size)) {
                const uint64_t huge_off = std::numeric_limits<uint64_t>::max() - 8ULL;
                const uint64_t huge_sz = 16ULL;
                if (v0 == sum.ext0_offset) {
                    std::memcpy(wrapped.data() + i, &huge_off, 8u);
                    std::memcpy(wrapped.data() + i + 8u, &huge_sz, 8u);
                } else {
                    std::memcpy(wrapped.data() + i + 8u, &huge_off, 8u);
                    std::memcpy(wrapped.data() + i, &huge_sz, 8u);
                }
                patched = true;
                break;
            }
        }
        CHECK_TRUE(patched, "Located ext0 (offset, size) pair in DGC0");
        freetile::BuenosDgc0Summary bad_sum;
        CHECK_TRUE(!freetile::inspect_buenos_dgc0(wrapped.data(), wrapped.size(), &bad_sum, &reason),
                   "inspect_buenos_dgc0 rejects uint64_t offset+size wraparound");
    }

    std::printf("PASS: all freetile unit tests succeeded!\n");
    return 0;
}
