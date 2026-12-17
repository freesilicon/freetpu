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

}  // namespace

int main() {
  ::unsetenv("FREETPU_TARGET");
  test_target_string_detection();
  test_perf_cpu_mask_g5_and_g6();
  test_query_device_info_and_mock_gemm();
  if (g_failures != 0) {
    std::fprintf(stderr, "FREETPU MALIBU TESTS FAILED (%d failures)\n", g_failures);
    return 1;
  }
  std::printf("ALL FREETPU MALIBU TESTS PASSED (3/3 suites)\n");
  return 0;
}
