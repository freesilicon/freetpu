// SPDX-License-Identifier: Apache-2.0
// Offline unit tests for Tensor G6 (malibu) target detection, ABI invariants,
// perf-core affinity masks, and mock GEMM execution.

#include "freetpu.h"
#include "freetpu_internal.h"
#include "malibu_hw_defs.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);     \
      ++g_failures;                                                              \
    }                                                                            \
  } while (0)

void test_target_string_detection() {
  CHECK(ob::detect_target_from_strings("malibu", nullptr, nullptr, nullptr) ==
        FREETPU_TARGET_MALIBU);
  CHECK(ob::detect_target_from_strings("Tensor-G6", nullptr, nullptr, nullptr) ==
        FREETPU_TARGET_MALIBU);
  CHECK(ob::detect_target_from_strings("santafe", nullptr, nullptr, nullptr) ==
        FREETPU_TARGET_MALIBU);
  CHECK(ob::detect_target_from_strings("G6", nullptr, nullptr, nullptr) ==
        FREETPU_TARGET_MALIBU);
  CHECK(ob::detect_target_from_strings("buenos_a0", nullptr, nullptr, nullptr) ==
        FREETPU_TARGET_BUENOS_A0);
  CHECK(ob::detect_target_from_strings("g5", nullptr, nullptr, nullptr) ==
        FREETPU_TARGET_BUENOS_A0);

  // DT compatible & platform hints
  CHECK(ob::detect_target_from_strings(nullptr, "google,malibu google,edgetpu-malibu", nullptr, nullptr) ==
        FREETPU_TARGET_MALIBU);
  CHECK(ob::detect_target_from_strings(nullptr, "google,laguna", nullptr, nullptr) ==
        FREETPU_TARGET_BUENOS_A0);
  CHECK(ob::detect_target_from_strings(nullptr, nullptr, "36558000.santafe", nullptr) ==
        FREETPU_TARGET_MALIBU);
  CHECK(ob::detect_target_from_strings(nullptr, nullptr, "388a0000.gxp", nullptr) ==
        FREETPU_TARGET_UNKNOWN);
  CHECK(ob::detect_target_from_strings(nullptr, nullptr, nullptr, "androidboot.hardware=malibu") ==
        FREETPU_TARGET_MALIBU);

  // Env override takes precedence over DT/cmdline
  CHECK(ob::detect_target_from_strings("malibu", "google,laguna", nullptr, nullptr) ==
        FREETPU_TARGET_MALIBU);
  CHECK(ob::detect_target_from_strings("buenos", "google,malibu", nullptr, nullptr) ==
        FREETPU_TARGET_BUENOS_A0);

  CHECK(std::strcmp(freetpu_target_name(FREETPU_TARGET_MALIBU), "malibu") == 0);
  CHECK(std::strcmp(freetpu_target_name(FREETPU_TARGET_BUENOS_A0), "buenos_a0") == 0);
  CHECK(std::strcmp(freetpu_target_name(FREETPU_TARGET_UNKNOWN), "unknown") == 0);
  std::printf("[PASS] test_target_string_detection\n");
}

void test_perf_cpu_mask_g5_and_g6() {
  // Tensor G5: 2x LITTLE (2.25 GHz) + 5x MID (3.05 GHz) + 1x BIG (3.78 GHz) -> 0xFC
  const uint64_t g5_freqs[8] = {
      2246000ULL, 2246000ULL, 3052000ULL, 3052000ULL,
      3052000ULL, 3052000ULL, 3052000ULL, 3782000ULL};
  CHECK(ob::compute_perf_cpu_mask(g5_freqs, 8u, 0xFFu) == 0xFCu);

  // Tensor G6 (malibu): 2x Eff (2.65 GHz) + 4x Mid (3.38 GHz) + 1x Prime (4.11 GHz) -> 0x7C
  const uint64_t g6_freqs[7] = {
      2649000ULL, 2649000ULL, 3379000ULL, 3379000ULL,
      3379000ULL, 3379000ULL, 4109000ULL};
  CHECK(ob::compute_perf_cpu_mask(g6_freqs, 7u, 0x7Fu) == FREETPU_MALIBU_PERF_CPU_MASK);
  CHECK(ob::compute_perf_cpu_mask(g6_freqs, 7u, 0x4Cu) == 0x4Cu);  // Honors caller taskset

  // Degenerate / homogeneous frequencies return 0 (no-op affinity)
  const uint64_t flat_freqs[4] = {2000000ULL, 2000000ULL, 2000000ULL, 2000000ULL};
  CHECK(ob::compute_perf_cpu_mask(flat_freqs, 4u, 0x0Fu) == 0u);
  CHECK(ob::compute_perf_cpu_mask(nullptr, 4u, 0x0Fu) == 0u);
  std::printf("[PASS] test_perf_cpu_mask_g5_and_g6\n");
}

void test_query_device_info_and_mock_gemm() {
  CHECK(freetpu_query_device_info(nullptr, nullptr) == FREETPU_ERR_INVALID_ARG);

  freetpu_device_info_t bad_sz {};
  bad_sz.struct_size = 4u;
  CHECK(freetpu_query_device_info(nullptr, &bad_sz) == FREETPU_ERR_INVALID_ARG);

  ::setenv("FREETPU_TARGET", "malibu", 1);
  CHECK(freetpu_detect_target() == FREETPU_TARGET_MALIBU);

  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  cfg.max_inflight = 12u;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
  CHECK(ctx != nullptr);

  freetpu_device_info_t info {};
  info.struct_size = sizeof(info);
  CHECK(freetpu_query_device_info(ctx, &info) == FREETPU_OK);
  CHECK(info.target == FREETPU_TARGET_MALIBU);
  CHECK((info.caps_flags & FREETPU_CAP_MOCK) != 0u);
  CHECK((info.caps_flags & FREETPU_CAP_DUAL_HEAVY_NANO) != 0u);
  CHECK((info.caps_flags & FREETPU_CAP_SPLIT_MAILBOXES) != 0u);
  CHECK(info.credit_size == 12u);
  CHECK(info.sram_budget_bytes == FREETPU_MALIBU_TPU_SRAM_KNEE_BYTES);
  CHECK(info.tpu_max_freq_mhz == FREETPU_MALIBU_TPU_MAX_FREQ_MHZ);
  CHECK(info.tpu_sweetspot_mhz == FREETPU_MALIBU_TPU_SWEETSPOT_MHZ);
  CHECK(info.gxp_core_count == FREETPU_MALIBU_GXP_CORE_COUNT);
  CHECK(info.gxp_max_freq_mhz == FREETPU_MALIBU_GXP_MAX_FREQ_MHZ);
  CHECK(info.gxp_dma_window_bytes == FREETPU_MALIBU_GXP_DMA_WINDOW_SIZE);
  CHECK(info.host_perf_cpu_mask == FREETPU_MALIBU_PERF_CPU_MASK);
  CHECK(info.host_sme_thread_cap == FREETPU_MALIBU_SME2_THREAD_CAP);
  CHECK(std::strcmp(info.target_name, "malibu") == 0);
  CHECK(std::strcmp(info.tpu_codename, "santafe") == 0);

  // Run mock GEMM under Malibu target context to verify end-to-end compatibility
  constexpr uint32_t M = 1u, K = 64u, N = 64u;
  std::vector<int8_t> a(M * K, 3);
  std::vector<int8_t> b(N * K, -2);
  std::vector<int32_t> bias(N, 7);
  std::vector<int32_t> c(M * N, 0);
  freetpu_invoke_stats_t stats {};
  CHECK(freetpu_gemm_matmul_int8(ctx, a.data(), b.data(), bias.data(), c.data(),
                                 M, K, N, 0, 0, &stats) == FREETPU_OK);
  for (uint32_t n = 0; n < N; ++n) {
    CHECK(c[n] == (7 - 6 * static_cast<int32_t>(K)));
  }

  freetpu_context_destroy(ctx);
  ::unsetenv("FREETPU_TARGET");
  std::printf("[PASS] test_query_device_info_and_mock_gemm\n");
}

void test_interpreter_target_guard() {
  // Public fingerprints only; no device images needed for this regression.
  const auto digest = [](const char* hex) {
    ob::Sha256Digest result{};
    for (auto& byte : result.bytes) {
      unsigned value = 0;
      CHECK(std::sscanf(hex, "%2x", &value) == 1);
      byte = static_cast<uint8_t>(value);
      hex += 2;
    }
    return result;
  };
  const auto buenos = digest("c125a6aa05274d480454ee4a62bc9a91e0d49354aeec61a630d31c920437e3ea");
  const auto santafe = digest("837ddab95a2a5e0ed37e63aefec5c2eac2b282f3005ac295641096f926136567");
  CHECK(ob::known_incompatible_interpreter(FREETPU_TARGET_MALIBU, buenos));
  CHECK(!ob::known_incompatible_interpreter(FREETPU_TARGET_BUENOS_A0, buenos));
  CHECK(!ob::known_incompatible_interpreter(FREETPU_TARGET_MALIBU, santafe));
  std::printf("[PASS] test_interpreter_target_guard\n");
}

void test_santafe_dgc0_synthesis() {
  ::setenv("FREETPU_TARGET", "malibu", 1);
  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK && ctx != nullptr);

  ob::ParsedDgc0 empty_parsed{};
  empty_parsed.cluster_id = LITEBUF_DEFAULT_CLUSTER_ID;
  empty_parsed.exec_field_31 = 0u;
  CHECK(ob::resolve_cluster_id(ctx, &empty_parsed) == 0u);
  CHECK(ob::resolve_tile_group_mask(ctx, &empty_parsed) == 3u);

  ob::ParsedDgc0 with_mask{};
  with_mask.exec_field_31 = 3u;
  CHECK(ob::resolve_tile_group_mask(ctx, &with_mask) == 3u);

  freetpu_config_t ov_cfg = freetpu_config_default();
  ov_cfg.mock_mode = 1;
  ov_cfg.cluster_id = 5u;
  freetpu_context_t* ov_ctx = nullptr;
  CHECK(freetpu_context_create(&ov_cfg, &ov_ctx) == FREETPU_OK && ov_ctx != nullptr);
  CHECK(ob::resolve_cluster_id(ov_ctx, &empty_parsed) == 5u);
  freetpu_context_destroy(ov_ctx);

  const std::vector<uint8_t> synth_interp(4096u, 0x13u);
  std::string err;

  struct I8Case {
    uint32_t k;
    uint32_t n;
    bool bias;
    float s_in;
    float s_w;
    float s_out;
    uint32_t c3_bytes;
    uint32_t c5_bytes;
    uint32_t c6_bytes;
    uint32_t f14;
  };
  const I8Case i8_cases[] = {
      {64u, 64u, false, 0.02f, 0.01f, 0.05f, 3568u, 1824u, 1184u, 5376u},
      {64u, 64u, true, 0.50f, 0.25f, 1.00f, 3728u, 1824u, 1184u, 5376u},
      {128u, 128u, false, 0.02f, 0.01f, 0.05f, 4288u, 2144u, 1632u, 6400u},
      {512u, 512u, false, 0.02f, 0.01f, 0.05f, 9408u, 4064u, 4320u, 9024u},
  };
  for (const I8Case& tc : i8_cases) {
    std::vector<int8_t> w(static_cast<size_t>(tc.n) * tc.k, 3);
    std::vector<int32_t> bias(tc.n, tc.bias ? 7 : 0);
    freetpu_gemm_desc_t desc{};
    desc.m_dim = 1u;
    desc.k_dim = tc.k;
    desc.n_dim = tc.n;
    desc.s_in = tc.s_in;
    desc.s_w = tc.s_w;
    desc.s_out = tc.s_out;
    desc.weights_nk = w.data();
    desc.bias_n = tc.bias ? bias.data() : nullptr;

    ob::GemmSynthResult parts{};
    CHECK(ob::synthesize_gemm_parts(desc, &parts, &err, FREETPU_TARGET_MALIBU) == FREETPU_OK);
    CHECK(parts.chunks[0].size() == 352u);
    CHECK(parts.chunks[1].size() == 80u);
    CHECK(parts.chunks[2].size() == 96u);
    CHECK(parts.chunks[3].size() == tc.c3_bytes);
    CHECK(parts.chunks[4].size() == 96u);
    CHECK(parts.chunks[5].size() == tc.c5_bytes);
    CHECK(parts.chunks[6].size() == tc.c6_bytes);
    CHECK(parts.exec_field_14 == tc.f14);
    CHECK(parts.dive_scratch_size == 192512u);

    std::vector<uint8_t> dgc0;
    CHECK(ob::build_dgc0_from_parts(desc, parts, synth_interp.data(), synth_interp.size(),
                                    &dgc0, &err, FREETPU_TARGET_MALIBU) == FREETPU_OK);
    CHECK((dgc0.size() % 64u) == 0u);
    ob::ParsedDgc0 parsed{};
    CHECK(ob::parse_dgc0_buffer(dgc0.data(), dgc0.size(), &parsed, &err) == FREETPU_OK);
    CHECK(parsed.exec_field_14 == tc.f14);
    CHECK(parsed.exec_field_31 == 3u);
    CHECK(parsed.dive_scratch_size == 192512u);
    CHECK(ob::resolve_cluster_id(ctx, &parsed) == 0u);
    CHECK(!parsed.input_sizes.empty() && parsed.input_sizes[0] == tc.k);
    CHECK(!parsed.output_sizes.empty() && parsed.output_sizes[0] == tc.n);
  }

  // Negative INT8 guards on malibu
  {
    freetpu_gemm_desc_t bad{};
    bad.m_dim = 64u;
    bad.k_dim = 64u;
    bad.n_dim = 64u;
    bad.s_in = 0.02f;
    bad.s_w = 0.01f;
    bad.s_out = 0.05f;
    ob::GemmSynthResult parts{};
    CHECK(ob::synthesize_gemm_parts(bad, &parts, &err, FREETPU_TARGET_MALIBU) ==
          FREETPU_ERR_UNSUPPORTED);
    bad.m_dim = 1u;
    bad.k_dim = 128u;
    bad.n_dim = 64u;
    CHECK(ob::synthesize_gemm_parts(bad, &parts, &err, FREETPU_TARGET_MALIBU) ==
          FREETPU_ERR_UNSUPPORTED);
    bad.k_dim = 64u;
    bad.zp_in = -128;
    CHECK(ob::synthesize_gemm_parts(bad, &parts, &err, FREETPU_TARGET_MALIBU) ==
          FREETPU_ERR_UNSUPPORTED);
    bad.zp_in = 0;
    bad.activation = 1u;
    CHECK(ob::synthesize_gemm_parts(bad, &parts, &err, FREETPU_TARGET_MALIBU) ==
          FREETPU_ERR_UNSUPPORTED);
    bad.activation = 0u;
    std::vector<uint8_t> dyn_dgc0;
    CHECK(ob::build_dgc0_dyn_weights(bad, synth_interp.data(), synth_interp.size(),
                                     &dyn_dgc0, nullptr, &err, FREETPU_TARGET_MALIBU) ==
          FREETPU_ERR_UNSUPPORTED);
  }

  // W8A16 PT 1x shapes on malibu
  struct W8Case {
    uint32_t k;
    uint32_t n;
    uint32_t c3_bytes;
    uint32_t scratch;
  };
  const W8Case w8_cases[] = {
      {512u, 512u, 8224u, 196608u},
      {1024u, 1024u, 8208u, 200704u},
      {1536u, 2048u, 8192u, 208896u},
      {2048u, 2048u, 8224u, 208896u},
  };
  CHECK(ob::is_w8a16_pt_1x_shape(1u, 576u, 512u, FREETPU_TARGET_MALIBU) == false);
  CHECK(ob::is_w8a16_pt_1x_shape(1u, 512u, 512u, FREETPU_TARGET_MALIBU) == true);
  for (const W8Case& wc : w8_cases) {
    ob::GemmSynthResult wparts{};
    CHECK(ob::synthesize_w8a16_pt_1x_parts(wc.k, wc.n, 0.01f, nullptr, &wparts, &err,
                                           FREETPU_TARGET_MALIBU) == FREETPU_OK);
    CHECK(wparts.chunks[0].size() == 352u);
    CHECK(wparts.chunks[1].size() == 80u);
    CHECK(wparts.chunks[2].size() == 96u);
    CHECK(wparts.chunks[3].size() == wc.c3_bytes);
    CHECK(wparts.chunks[4].size() == 96u);
    CHECK(wparts.chunks[5].size() == 2992u);
    CHECK(wparts.chunks[6].size() == 4320u);
    CHECK(wparts.dive_scratch_size == wc.scratch);
    const uint32_t exp_f14 = 320u + 32u * wc.k + 4u * wc.n;
    CHECK(wparts.exec_field_14 == exp_f14);

    std::vector<uint8_t> wdgc0;
    CHECK(ob::build_dgc0_w8a16_pt_1x(wc.k, wc.n, 0.01f, nullptr,
                                     synth_interp.data(), synth_interp.size(),
                                     &wdgc0, &err, FREETPU_TARGET_MALIBU) == FREETPU_OK);
    ob::ParsedDgc0 parsed{};
    CHECK(ob::parse_dgc0_buffer(wdgc0.data(), wdgc0.size(), &parsed, &err) == FREETPU_OK);
    CHECK(parsed.exec_field_14 == exp_f14);
    CHECK(parsed.exec_field_31 == 3u);
    CHECK(parsed.dive_scratch_size == wc.scratch);
    CHECK(ob::resolve_cluster_id(ctx, &parsed) == 0u);
    CHECK(!parsed.input_sizes.empty() && parsed.input_sizes[0] == 4u * wc.k);
    CHECK(!parsed.output_sizes.empty() && parsed.output_sizes[0] == 4u * wc.n);
  }
  {
    std::vector<uint8_t> bad_w;
    CHECK(ob::build_dgc0_w8a16_pt_1x(576u, 512u, 0.01f, nullptr,
                                     synth_interp.data(), synth_interp.size(),
                                     &bad_w, &err, FREETPU_TARGET_MALIBU) ==
          FREETPU_ERR_UNSUPPORTED);
  }

  freetpu_context_destroy(ctx);
  ::unsetenv("FREETPU_TARGET");
  std::printf("[PASS] test_santafe_dgc0_synthesis\n");
}

}  // namespace

int main() {
  ::unsetenv("FREETPU_TARGET");
  test_target_string_detection();
  test_perf_cpu_mask_g5_and_g6();
  test_query_device_info_and_mock_gemm();
  test_interpreter_target_guard();
  test_santafe_dgc0_synthesis();
  if (g_failures != 0) {
    std::fprintf(stderr, "FREETPU MALIBU TESTS FAILED (%d failures)\n", g_failures);
    return 1;
  }
  std::printf("ALL FREETPU MALIBU TESTS PASSED (5/5 suites)\n");
  return 0;
}
