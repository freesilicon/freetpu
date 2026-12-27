// SPDX-License-Identifier: Apache-2.0
// Offline unit tests for Tensor G6 (malibu) target detection, ABI invariants,
// perf-core affinity masks, and mock GEMM execution.

#include "freetpu.h"
#include "freetpu_internal.h"
#include "freetpu_quant_unpack.hpp"
#include "malibu_hw_defs.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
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

void test_default_w8a16_mode_by_target() {
  ::unsetenv("FREETPU_W8A16");

  // Tensor G6 defaults to W8A16 enabled unless FREETPU_W8A16 is explicitly set.
  ::setenv("FREETPU_TARGET", "malibu", 1);
  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
  CHECK(ctx->detected_target == FREETPU_TARGET_MALIBU);
  CHECK(ctx->w8a16_mode == 1u);
  freetpu_context_destroy(ctx);
  ctx = nullptr;

  ::setenv("FREETPU_W8A16", "0", 1);
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
  CHECK(ctx->detected_target == FREETPU_TARGET_MALIBU);
  CHECK(ctx->w8a16_mode == 0u);
  freetpu_context_destroy(ctx);
  ctx = nullptr;

  // Tensor G5 keeps W8A16 opt-in (default 0).
  ::unsetenv("FREETPU_W8A16");
  ::setenv("FREETPU_TARGET", "buenos_a0", 1);
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
  CHECK(ctx->detected_target == FREETPU_TARGET_BUENOS_A0);
  CHECK(ctx->w8a16_mode == 0u);
  freetpu_context_destroy(ctx);
  ctx = nullptr;

  ::unsetenv("FREETPU_TARGET");
  std::printf("[PASS] test_default_w8a16_mode_by_target\n");
}

uint16_t test_f32_to_f16_rne(float f) {
  uint32_t x = 0u;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - exp);
    const uint32_t half = 1u << (shift - 1u);
    uint32_t res = mant >> shift;
    if ((mant & ((1u << shift) - 1u)) > half ||
        ((mant & ((1u << shift) - 1u)) == half && (res & 1u))) {
      ++res;
    }
    return static_cast<uint16_t>(sign | res);
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  const uint32_t round_bit = 0x00001000u;
  if ((mant & 0x00001FFFu) > round_bit ||
      ((mant & 0x00001FFFu) == round_bit && (mant & 0x00002000u))) {
    mant += 0x00002000u;
    if (mant & 0x00800000u) {
      mant = 0u;
      const int32_t nexp = exp + 1;
      if (nexp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
      return static_cast<uint16_t>(sign | (static_cast<uint32_t>(nexp) << 10));
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

void build_mock_vii_resp(uint8_t out[LITEBUF_VII_RESPONSE_BYTES],
                         uint16_t resp_type,
                         uint64_t exec_us = 0u) {
  std::memset(out, 0, LITEBUF_VII_RESPONSE_BYTES);
  struct litebuf_header hdr {};
  hdr.schema_id = LITEBUF_SCHEMA_RUNTIME_MESSAGES;
  hdr.log2_alignment = LITEBUF_LOG2_ALIGN_16;
  hdr.root_offset = LITEBUF_HEADER_SIZE;
  std::memcpy(out, &hdr, sizeof(hdr));
  struct litebuf_vii_response_root root {};
  root.table_size = 12u;
  root.union_offset = 16;
  root.union_type = resp_type;
  std::memcpy(out + LITEBUF_HEADER_SIZE, &root, sizeof(root));
  if (resp_type == LITEBUF_VII_RESP_EXECUTE) {
    uint16_t m_sz = 12u;
    uint32_t lo = static_cast<uint32_t>(exec_us & 0xffffffffu);
    uint32_t hi = static_cast<uint32_t>(exec_us >> 32);
    std::memcpy(out + 0x20u, &m_sz, 2u);
    std::memcpy(out + 0x24u, &lo, 4u);
    std::memcpy(out + 0x28u, &hi, 4u);
  }
}

void test_q8_0_w8a16_quant_batch_via_hooks() {
  struct HookTransport {
    struct Pending {
      uint64_t seq = 0u;
      uint16_t cmd_type = 0u;
      uint64_t in_iova = 0u;
      uint64_t out_iova = 0u;
      uint64_t param_iova = 0u;
      uint32_t hw_k = 0u;
      uint32_t hw_n = 0u;
    };
    uint64_t clock_ns = 1'000'000'000ULL;
    uint32_t next_handle = 0x4000u;
    std::deque<Pending> q;

    static const uint8_t* find_ptr(freetpu_context* ctx, uint64_t iova, bool is_input, bool is_param) {
      if (!is_param) {
        const auto& a4k = is_input ? ctx->gemm_in_bufs_4k : ctx->gemm_out_bufs_4k;
        const auto& astd = is_input ? ctx->gemm_in_bufs : ctx->gemm_out_bufs;
        for (uint32_t i = 0u; i < FREETPU_MAX_CREDITS; ++i) {
          if (a4k[i] && a4k[i]->slab.iova == iova) return a4k[i]->slab.data;
          if (astd[i] && astd[i]->slab.iova == iova) return astd[i]->slab.data;
        }
        return nullptr;
      }
      for (const ob::CachedWeightTile* t : ctx->weight_cache_lru) {
        if (t && t->ext2_buf && t->ext2_buf->slab.iova == iova) {
          return t->ext2_buf->slab.data;
        }
      }
      return nullptr;
    }

    static uint64_t now_ns(void* ud) { return static_cast<HookTransport*>(ud)->clock_ns; }

    static int submit_cmd(freetpu_context* ctx,
                          const void* outer_buf,
                          size_t outer_len,
                          uint64_t seq,
                          int* out_errno,
                          void* ud) {
      auto* t = static_cast<HookTransport*>(ud);
      const auto* p = static_cast<const uint8_t*>(outer_buf);
      struct litebuf_header hdr{};
      struct litebuf_vii_command_root root{};
      std::memcpy(&hdr, p, sizeof(hdr));
      std::memcpy(&root, p + hdr.root_offset, sizeof(root));
      Pending pe{};
      pe.seq = seq;
      pe.cmd_type = root.union_type;
      if (root.union_type == LITEBUF_VII_CMD_EXECUTE) {
        struct litebuf_vii_execute vex{};
        std::memcpy(&vex, p + hdr.root_offset + root.union_offset, sizeof(vex));
        const uint8_t* inner = nullptr;
        for (uint32_t i = 0u; i < ctx->credit_size; ++i) {
          if (ctx->credits[i].exec_cmd_buf &&
              ctx->credits[i].exec_cmd_buf->slab.iova == vex.dive_cmd_address) {
            inner = ctx->credits[i].exec_cmd_buf->slab.data;
            break;
          }
        }
        if (!inner || outer_len == 0u) {
          if (out_errno) *out_errno = EINVAL;
          return -1;
        }
        struct litebuf_header dhdr{};
        struct litebuf_dive_command_root droot{};
        std::memcpy(&dhdr, inner, sizeof(dhdr));
        std::memcpy(&droot, inner + dhdr.root_offset, sizeof(droot));
        const uint8_t* dex_p = inner + dhdr.root_offset + droot.union_offset;
        struct litebuf_dive_execute dex{};
        std::memcpy(&dex, dex_p, sizeof(dex));
        struct litebuf_dive_buffer_slice in_sl{}, out_sl{}, p_sl{};
        std::memcpy(&in_sl, dex_p + dex.inputs_offset, sizeof(in_sl));
        std::memcpy(&out_sl, dex_p + dex.outputs_offset, sizeof(out_sl));
        std::memcpy(&p_sl, dex_p + dex.parameters_offset, sizeof(p_sl));
        pe.in_iova = in_sl.address;
        pe.out_iova = out_sl.address;
        pe.param_iova = p_sl.address;
        pe.hw_k = static_cast<uint32_t>(in_sl.size_bytes / sizeof(float));
        pe.hw_n = static_cast<uint32_t>(out_sl.size_bytes / sizeof(float));
        if (!ob::is_w8a16_pt_1x_shape(1u, pe.hw_k, pe.hw_n, FREETPU_TARGET_MALIBU) ||
            p_sl.size_bytes != static_cast<uint64_t>(pe.hw_k) * pe.hw_n) {
          if (out_errno) *out_errno = EINVAL;
          return -1;
        }
      }
      t->q.push_back(pe);
      return 0;
    }

    static int pop_resp(freetpu_context* ctx,
                        uint8_t resp_buf[LITEBUF_VII_RESPONSE_BYTES],
                        uint64_t* out_seq,
                        uint16_t* out_code,
                        int* out_errno,
                        void* ud) {
      auto* t = static_cast<HookTransport*>(ud);
      if (t->q.empty()) {
        if (out_errno) *out_errno = ENOENT;
        return -1;
      }
      const Pending item = t->q.front();
      t->q.pop_front();
      *out_seq = item.seq;
      *out_code = 0u;
      t->clock_ns += 50'000ULL;
      if (item.cmd_type == LITEBUF_VII_CMD_REGISTER_MODEL) {
        build_mock_vii_resp(resp_buf, LITEBUF_VII_RESP_REGISTER_MODEL);
        uint16_t m_sz = 8u;
        uint32_t handle = t->next_handle++;
        std::memcpy(resp_buf + 0x20u, &m_sz, 2u);
        std::memcpy(resp_buf + 0x24u, &handle, 4u);
      } else if (item.cmd_type == LITEBUF_VII_CMD_EXECUTE) {
        const float* in_ptr =
            reinterpret_cast<const float*>(find_ptr(ctx, item.in_iova, true, false));
        float* out_ptr =
            const_cast<float*>(reinterpret_cast<const float*>(find_ptr(ctx, item.out_iova, false, false)));
        const uint8_t* w_ext2 = find_ptr(ctx, item.param_iova, false, true);
        if (!in_ptr || !out_ptr || !w_ext2) {
          if (out_errno) *out_errno = EFAULT;
          return -1;
        }
        const size_t grp_stride = static_cast<size_t>(item.hw_k / 2u) * 64u;
        for (uint32_t n = 0u; n < item.hw_n; ++n) {
          const uint32_t ng = n / 32u;
          const uint32_t ni = n % 32u;
          const uint8_t* gbase = w_ext2 + static_cast<size_t>(ng) * grp_stride + ni * 2u;
          float acc = 0.0f;
          for (uint32_t kp = 0u; kp < item.hw_k / 2u; ++kp) {
            const uint8_t* blk = gbase + static_cast<size_t>(kp) * 64u;
            const int8_t w0 = static_cast<int8_t>(blk[0] ^ 0x80u);
            const int8_t w1 = static_cast<int8_t>(blk[1] ^ 0x80u);
            acc += ob::round_f32_to_fp16_f32(in_ptr[kp * 2u + 0u]) * static_cast<float>(w0);
            acc += ob::round_f32_to_fp16_f32(in_ptr[kp * 2u + 1u]) * static_cast<float>(w1);
          }
          out_ptr[n] = acc;
        }
        build_mock_vii_resp(resp_buf, LITEBUF_VII_RESP_EXECUTE, 42u);
      } else {
        build_mock_vii_resp(resp_buf, LITEBUF_VII_RESP_VOID_OK);
      }
      return 0;
    }

    static int poll_fds(freetpu_context*, int, bool* out_resp, bool* out_err, int*, void* ud) {
      auto* t = static_cast<HookTransport*>(ud);
      *out_err = false;
      *out_resp = !t->q.empty();
      return *out_resp ? 1 : 0;
    }
  };

  ::unsetenv("FREETPU_W8A16");
  ::setenv("FREETPU_TARGET", "malibu", 1);

  HookTransport transport{};
  ob::DeviceTestHooks hooks{};
  hooks.user_data = &transport;
  hooks.now_ns = &HookTransport::now_ns;
  hooks.submit_cmd = &HookTransport::submit_cmd;
  hooks.pop_resp = &HookTransport::pop_resp;
  hooks.poll_fds = &HookTransport::poll_fds;

  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
  ctx->test_hooks = &hooks;
  CHECK(ctx->detected_target == FREETPU_TARGET_MALIBU);
  CHECK(ctx->w8a16_mode == 1u);
  ctx->builtin_emitter_active = true;
  ctx->builtin_dive_interp.assign(1024u, 0x13u);
  ctx->gemm_emitter = reinterpret_cast<freetpu_gemm_emitter_fn>(1);

  std::mt19937 rng(7331u);
  auto make_q8 = [&](uint32_t n, uint32_t k) {
    const uint32_t nb = k / FREETPU_QK8_0;
    std::vector<freetpu_block_q8_0_t> w(static_cast<size_t>(n) * nb);
    std::uniform_real_distribution<float> sd(0.005f, 0.02f);
    std::uniform_int_distribution<int> qd(-127, 127);
    for (auto& blk : w) {
      blk.d = test_f32_to_f16_rne(sd(rng));
      for (uint32_t j = 0u; j < FREETPU_QK8_0; ++j) blk.qs[j] = static_cast<int8_t>(qd(rng));
    }
    return w;
  };
  auto check_rel = [&](const std::vector<float>& got, const std::vector<float>& ref) {
    double e2 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
      const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
      e2 += d * d;
      n2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    const double rel = (n2 > 0.0) ? std::sqrt(e2 / n2) : std::sqrt(e2);
    CHECK(rel < 1e-2);
  };

  struct Shape { uint32_t m, k, n; };
  const Shape shapes[] = {
      {1u, 576u, 576u},
      {1u, 576u, 192u},
      {1u, 896u, 128u},
      {1u, 896u, 4864u},
      {4u, 576u, 1536u},
      {1u, 32u, 32u},
  };
  CHECK(freetpu_context_set_profile(ctx, 1) == FREETPU_OK);
  for (const Shape& s : shapes) {
    auto w = make_q8(s.n, s.k);
    std::vector<float> a(static_cast<size_t>(s.m) * s.k);
    std::normal_distribution<float> ad(0.0f, 1.0f);
    for (float& v : a) v = ad(rng);
    std::vector<float> c(static_cast<size_t>(s.m) * s.n, -123.0f);
    std::vector<float> ref(c.size(), 0.0f);
    ob::quant::cpu_matmul_f32_tile(FREETPU_QUANT_Q8_0, a.data(), w.data(), ref.data(),
                                   s.k, s.n, 0u, s.m, 0u, s.k, 0u, s.n);

    freetpu_gemm_f32_quant_job_t pj{};
    pj.b_nk = w.data();
    pj.n_dim = s.n;
    pj.activation = FREETPU_ACT_NONE;
    freetpu_gemm_f32_quant_job_set_type(&pj, FREETPU_QUANT_Q8_0);
    freetpu_prepack_stats_t ps{};
    CHECK(freetpu_gemm_prepack_quant_batch(ctx, s.m, s.k, &pj, 1u, &ps) == FREETPU_OK);
    CHECK(ps.tiles_prepacked > 0u);

    freetpu_invoke_stats_t st{};
    CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, a.data(), w.data(), c.data(), s.m, s.k, s.n, &st) == FREETPU_OK);
    CHECK((st.flags & FREETPU_STAT_FLAG_CPU_FALLBACK) == 0u);
    CHECK((st.flags & FREETPU_STAT_FLAG_EMITTER_USED) != 0u);
    CHECK(st.tiles_dispatched > 0u);
    CHECK(st.cache_hits == st.tiles_dispatched);  // prepack also built the graphs
    CHECK(st.hw_execution_us > 0u);
    check_rel(c, ref);
  }

  // Horizontally fused Q+K+V (576, 576+192+192 -> 1 tile of 1x1024x1024)
  {
    const uint32_t k = 576u, nq = 576u, nk = 192u, nv = 192u;
    auto wq = make_q8(nq, k);
    auto wk = make_q8(nk, k);
    auto wv = make_q8(nv, k);
    std::vector<float> a(k);
    std::normal_distribution<float> ad(0.0f, 1.0f);
    for (float& v : a) v = ad(rng);
    std::vector<float> cq(nq, 0.0f), ck(nk, 0.0f), cv(nv, 0.0f);
    std::vector<float> rq(nq, 0.0f), rk(nk, 0.0f), rv(nv, 0.0f);
    ob::quant::cpu_matmul_f32_tile(FREETPU_QUANT_Q8_0, a.data(), wq.data(), rq.data(), k, nq, 0u, 1u, 0u, k, 0u, nq);
    ob::quant::cpu_matmul_f32_tile(FREETPU_QUANT_Q8_0, a.data(), wk.data(), rk.data(), k, nk, 0u, 1u, 0u, k, 0u, nk);
    ob::quant::cpu_matmul_f32_tile(FREETPU_QUANT_Q8_0, a.data(), wv.data(), rv.data(), k, nv, 0u, 1u, 0u, k, 0u, nv);
    freetpu_gemm_f32_quant_job_t jobs[3]{};
    jobs[0].b_nk = wq.data(); jobs[0].c_mn = cq.data(); jobs[0].n_dim = nq;
    jobs[1].b_nk = wk.data(); jobs[1].c_mn = ck.data(); jobs[1].n_dim = nk;
    jobs[2].b_nk = wv.data(); jobs[2].c_mn = cv.data(); jobs[2].n_dim = nv;
    for (auto& j : jobs) {
      j.activation = FREETPU_ACT_NONE;
      freetpu_gemm_f32_quant_job_set_type(&j, FREETPU_QUANT_Q8_0);
    }
    freetpu_invoke_stats_t st{};
    CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a.data(), 1u, k, jobs, 3u, &st) == FREETPU_OK);
    CHECK((st.flags & FREETPU_STAT_FLAG_CPU_FALLBACK) == 0u);
    CHECK(st.tiles_dispatched == 1u);
    check_rel(cq, rq);
    check_rel(ck, rk);
    check_rel(cv, rv);
  }

  freetpu_profile_stats_t prof{};
  CHECK(freetpu_context_get_profile(ctx, &prof) == FREETPU_OK);
  CHECK(ctx->prof.cpu_fallbacks == 0u);
  CHECK(prof.weight_cache_evictions == 0u);
  CHECK(prof.horiz_fusions == 1u);
  CHECK(prof.horiz_jobs_saved == 2u);

  ctx->test_hooks = nullptr;
  ctx->gemm_emitter = nullptr;
  ctx->builtin_emitter_active = false;
  freetpu_context_destroy(ctx);
  ::unsetenv("FREETPU_TARGET");
  std::printf("[PASS] test_q8_0_w8a16_quant_batch_via_hooks\n");
}

struct TestFbView {
  const uint8_t* data = nullptr;
  size_t size = 0u;

  template <typename T>
  bool read(size_t off, T* out) const {
    if (off > size || sizeof(T) > size - off) return false;
    std::memcpy(out, data + off, sizeof(T));
    return true;
  }

  bool follow_uoffset(size_t field_pos, size_t* target) const {
    uint32_t rel = 0u;
    if (!read(field_pos, &rel) || rel < 4u || field_pos > size - rel) return false;
    *target = field_pos + rel;
    return *target <= size;
  }

  bool read_vtable(size_t table_pos, size_t* vt_pos, uint16_t* vt_sz, uint16_t* obj_sz) const {
    int32_t soff = 0;
    if (!read(table_pos, &soff)) return false;
    size_t vp = 0u;
    if (soff >= 0) {
      const size_t u = static_cast<size_t>(soff);
      if (u > table_pos) return false;
      vp = table_pos - u;
    } else {
      const size_t u = static_cast<size_t>(-static_cast<int64_t>(soff));
      if (u > size - table_pos) return false;
      vp = table_pos + u;
    }
    uint16_t vs = 0u, os = 0u;
    if (!read(vp, &vs) || !read(vp + 2u, &os) || vs < 4u || os < 4u || (vs & 1u) != 0u ||
        vp > size - vs || table_pos > size - os) {
      return false;
    }
    *vt_pos = vp;
    *vt_sz = vs;
    *obj_sz = os;
    return true;
  }

  bool field_pos(size_t table_pos, uint16_t slot, size_t* out_pos) const {
    size_t vp = 0u;
    uint16_t vs = 0u, os = 0u;
    if (!read_vtable(table_pos, &vp, &vs, &os)) return false;
    const size_t slot_off = 4u + static_cast<size_t>(slot) * 2u;
    if (slot_off + 2u > vs) return false;
    uint16_t foff = 0u;
    if (!read(vp + slot_off, &foff) || foff == 0u || foff >= os) return false;
    *out_pos = table_pos + foff;
    return true;
  }

  bool read_byte_vec(size_t table_pos, uint16_t slot, size_t* data_off, uint32_t* len) const {
    size_t fp = 0u, vp = 0u;
    uint32_t n = 0u;
    if (!field_pos(table_pos, slot, &fp) || !follow_uoffset(fp, &vp) ||
        !read(vp, &n) || vp + 4u > size || n > size - (vp + 4u)) {
      return false;
    }
    *data_off = vp + 4u;
    *len = n;
    return true;
  }

  bool read_uoffset_vec(size_t table_pos, uint16_t slot, std::vector<size_t>* elems) const {
    elems->clear();
    size_t fp = 0u, vp = 0u;
    uint32_t n = 0u;
    if (!field_pos(table_pos, slot, &fp) || !follow_uoffset(fp, &vp) || !read(vp, &n)) {
      return false;
    }
    if (vp + 4u > size || static_cast<size_t>(n) * 4u > size - (vp + 4u)) return false;
    elems->reserve(n);
    for (uint32_t i = 0u; i < n; ++i) {
      size_t target = 0u;
      if (!follow_uoffset(vp + 4u + static_cast<size_t>(i) * 4u, &target)) return false;
      elems->push_back(target);
    }
    return true;
  }
};

void test_dgc0_flatbuffer_strict_compat() {

  auto verify_container = [&](const std::vector<uint8_t>& dgc0,
                              uint32_t expected_cluster_id,
                              const char* expected_arch) {
    CHECK(dgc0.size() >= 16u);
    CHECK(std::memcmp(dgc0.data() + 4u, "DGC0", 4u) == 0);

    TestFbView dgc{dgc0.data(), dgc0.size()};
    uint32_t dgc_root = 0u;
    CHECK(dgc.read(0u, &dgc_root));

    size_t dws_off = 0u;
    uint32_t dws_len = 0u;
    CHECK(dgc.read_byte_vec(dgc_root, 0u, &dws_off, &dws_len));
    CHECK((dws_off % 64u) == 0u);
    CHECK(dws_len >= 16u);
    CHECK(std::memcmp(dgc0.data() + dws_off + 4u, "DWS0", 4u) == 0);

    TestFbView dws{dgc0.data() + dws_off, dws_len};
    uint32_t pkg_root = 0u;
    CHECK(dws.read(0u, &pkg_root));

    // DWS0 root slot 11: 1-element vector<uint32_t> == {expected_cluster_id}
    size_t f11_fp = 0u, f11_vp = 0u;
    uint32_t f11_len = 0u, f11_val = 0xffffffffu;
    CHECK(dws.field_pos(pkg_root, 11u, &f11_fp));
    CHECK(dws.follow_uoffset(f11_fp, &f11_vp));
    CHECK(dws.read(f11_vp, &f11_len));
    CHECK(f11_len == 1u);
    CHECK(dws.read(f11_vp + 4u, &f11_val));
    CHECK(f11_val == expected_cluster_id);

    // Navigate SubGraph[0] -> OpExecutableCall (detail_type == 2)
    std::vector<size_t> sgs;
    CHECK(dws.read_uoffset_vec(pkg_root, 3u, &sgs) && !sgs.empty());
    std::vector<size_t> ops;
    CHECK(dws.read_uoffset_vec(sgs[0], 3u, &ops) && !ops.empty());

    size_t call_detail = 0u;
    bool found_call = false;
    for (size_t op_pos : ops) {
      size_t dt_fp = 0u;
      uint8_t dt = 0u;
      if (dws.field_pos(op_pos, 0u, &dt_fp) && dws.read(dt_fp, &dt) && dt == 2u) {
        size_t det_fp = 0u;
        CHECK(dws.field_pos(op_pos, 1u, &det_fp));
        CHECK(dws.follow_uoffset(det_fp, &call_detail));
        found_call = true;
        break;
      }
    }
    CHECK(found_call);

    // OpExecutableCall slot 0: MultiExecutable byte vector data start is 64-byte aligned
    size_t me_off = 0u;
    uint32_t me_len = 0u;
    CHECK(dws.read_byte_vec(call_detail, 0u, &me_off, &me_len));
    CHECK((me_off % 64u) == 0u);
    CHECK(((dws_off + me_off) % 64u) == 0u);

    // OpExecutableCall slot 1: ExecutableBinding slot 6 must be absent
    std::vector<size_t> bindings;
    CHECK(dws.read_uoffset_vec(call_detail, 1u, &bindings) && !bindings.empty());
    for (size_t bnd_pos : bindings) {
      size_t slot6_fp = 0u;
      CHECK(!dws.field_pos(bnd_pos, 6u, &slot6_fp));
    }

    // MultiExecutable Executable[0] slot 8 (hardware_cluster_id) == expected_cluster_id
    TestFbView me{dws.data + me_off, me_len};
    uint32_t me_root = 0u;
    CHECK(me.read(0u, &me_root));
    std::vector<size_t> execs;
    CHECK(me.read_uoffset_vec(me_root, 1u, &execs) && !execs.empty());
    size_t ex0 = execs[0];

    size_t cl_fp = 0u;
    uint32_t hw_cluster_id = 0xffffffffu;
    CHECK(me.field_pos(ex0, 8u, &cl_fp));
    CHECK(me.read(cl_fp, &hw_cluster_id));
    CHECK(hw_cluster_id == expected_cluster_id);

    size_t arch_off = 0u;
    uint32_t arch_len = 0u;
    CHECK(me.read_byte_vec(ex0, 1u, &arch_off, &arch_len));
    CHECK(std::string(reinterpret_cast<const char*>(me.data + arch_off), arch_len) == expected_arch);

    // parse_dgc0_buffer succeeds and resolves cluster_id
    ob::ParsedDgc0 parsed{};
    std::string perr;
    CHECK(ob::parse_dgc0_buffer(dgc0.data(), dgc0.size(), &parsed, &perr) == FREETPU_OK);
    CHECK(parsed.cluster_id == static_cast<uint8_t>(expected_cluster_id));
  };

  const std::vector<uint8_t> synth_interp(4096u, 0x13u);
  std::string err;

  // 1. santafe_a0 INT8 static
  {
    std::vector<int8_t> w(64u * 64u, 3);
    freetpu_gemm_desc_t desc{};
    desc.m_dim = 1u;
    desc.k_dim = 64u;
    desc.n_dim = 64u;
    desc.s_in = 0.02f;
    desc.s_w = 0.01f;
    desc.s_out = 0.05f;
    desc.weights_nk = w.data();
    ob::GemmSynthResult parts{};
    std::vector<uint8_t> dgc0;
    CHECK(ob::synthesize_gemm_parts(desc, &parts, &err, FREETPU_TARGET_MALIBU) == FREETPU_OK);
    CHECK(ob::build_dgc0_from_parts(desc, parts, synth_interp.data(), synth_interp.size(),
                                    &dgc0, &err, FREETPU_TARGET_MALIBU) == FREETPU_OK);
    verify_container(dgc0, 0u, "santafe_a0");
  }

  // 2. santafe_a0 W8A16
  {
    std::vector<uint8_t> wdgc0;
    CHECK(ob::build_dgc0_w8a16_pt_1x(512u, 512u, 0.01f, nullptr,
                                     synth_interp.data(), synth_interp.size(),
                                     &wdgc0, &err, FREETPU_TARGET_MALIBU) == FREETPU_OK);
    verify_container(wdgc0, 0u, "santafe_a0");
  }

  // 3. buenos_a0 INT8 static
  {
    std::vector<int8_t> w(64u * 64u, 3);
    freetpu_gemm_desc_t desc{};
    desc.m_dim = 1u;
    desc.k_dim = 64u;
    desc.n_dim = 64u;
    desc.s_in = 0.02f;
    desc.s_w = 0.01f;
    desc.s_out = 0.05f;
    desc.weights_nk = w.data();
    ob::GemmSynthResult parts{};
    std::vector<uint8_t> dgc0;
    CHECK(ob::synthesize_gemm_parts(desc, &parts, &err, FREETPU_TARGET_BUENOS_A0) == FREETPU_OK);
    CHECK(ob::build_dgc0_from_parts(desc, parts, synth_interp.data(), synth_interp.size(),
                                    &dgc0, &err, FREETPU_TARGET_BUENOS_A0) == FREETPU_OK);
    verify_container(dgc0, 2u, "buenos_a0");
  }

  // 4. buenos_a0 INT8 dynamic weights
  {
    freetpu_gemm_desc_t desc{};
    desc.m_dim = 1u;
    desc.k_dim = 64u;
    desc.n_dim = 64u;
    desc.s_in = 0.02f;
    desc.s_w = 0.01f;
    desc.s_out = 0.05f;
    std::vector<uint8_t> dgc0;
    uint32_t ext2_bytes = 0u;
    CHECK(ob::build_dgc0_dyn_weights(desc, synth_interp.data(), synth_interp.size(),
                                     &dgc0, &ext2_bytes, &err, FREETPU_TARGET_BUENOS_A0) == FREETPU_OK);
    CHECK(ext2_bytes > 0u);
    verify_container(dgc0, 2u, "buenos_a0");
  }

  // 5. buenos_a0 W8A16
  {
    std::vector<uint8_t> wdgc0;
    CHECK(ob::build_dgc0_w8a16_pt_1x(512u, 512u, 0.01f, nullptr,
                                     synth_interp.data(), synth_interp.size(),
                                     &wdgc0, &err, FREETPU_TARGET_BUENOS_A0) == FREETPU_OK);
    verify_container(wdgc0, 2u, "buenos_a0");
  }

  std::printf("[PASS] test_dgc0_flatbuffer_strict_compat\n");
}

}  // namespace

int main() {
  ::unsetenv("FREETPU_TARGET");
  test_target_string_detection();
  test_perf_cpu_mask_g5_and_g6();
  test_query_device_info_and_mock_gemm();
  test_interpreter_target_guard();
  test_santafe_dgc0_synthesis();
  test_default_w8a16_mode_by_target();
  test_q8_0_w8a16_quant_batch_via_hooks();
  test_dgc0_flatbuffer_strict_compat();
  if (g_failures != 0) {
    std::fprintf(stderr, "FREETPU MALIBU TESTS FAILED (%d failures)\n", g_failures);
    return 1;
  }
  std::printf("ALL FREETPU MALIBU TESTS PASSED (8/8 suites)\n");
  return 0;
}
