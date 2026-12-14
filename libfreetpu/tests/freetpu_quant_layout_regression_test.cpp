// SPDX-License-Identifier: Apache-2.0
// Offline regression suite for libfreetpu quantization, F16 conversion,
// memory layout / alignment, edge shapes, and fail-closed error handling.

#include "freetpu.h"
#include "freetpu_internal.h"
#include "freetpu_quant_unpack.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
      ++g_failures;                                                            \
      return;                                                                  \
    }                                                                          \
  } while (0)

uint16_t encode_f16_rne(float x) {
  uint32_t bits = 0u;
  std::memcpy(&bits, &x, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const uint32_t exp_raw = (bits >> 23) & 0xFFu;
  const uint32_t mant = bits & 0x007FFFFFu;
  if (exp_raw == 0xFFu) {
    if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
  }
  int32_t exp = static_cast<int32_t>(exp_raw) - 127 + 15;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    const uint32_t m = mant | 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - exp);
    const uint32_t half_bit = 1u << (shift - 1u);
    const uint32_t rem = m & ((1u << shift) - 1u);
    uint32_t q = m >> shift;
    if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) {
      q += 1u;
    }
    return static_cast<uint16_t>(sign | q);
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  const uint32_t rem = mant & 0x1FFFu;
  uint32_t q = mant >> 13;
  if (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0u)) {
    q += 1u;
    if (q == 0x0400u) {
      q = 0u;
      exp += 1;
      if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | q);
}

uint32_t f32_bits(float x) {
  uint32_t bits = 0u;
  std::memcpy(&bits, &x, sizeof(bits));
  return bits;
}

float ref_f16_to_f32(uint16_t h) {
  const uint32_t sign = (h & 0x8000u) ? 1u : 0u;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  if (exp == 0u) {
    if (mant == 0u) return sign ? -0.0f : 0.0f;
    const float v = std::ldexp(static_cast<float>(mant), -24);
    return sign ? -v : v;
  }
  if (exp == 31u) {
    if (mant == 0u) return sign ? -std::numeric_limits<float>::infinity()
                                : std::numeric_limits<float>::infinity();
    return std::numeric_limits<float>::quiet_NaN();
  }
  const float v = std::ldexp(static_cast<float>(1024u + mant), static_cast<int>(exp) - 25);
  return sign ? -v : v;
}

float ref_apply_act(float x, uint32_t act) {
  switch (act) {
    case FREETPU_ACT_RELU:
      return x > 0.0f ? x : 0.0f;
    case FREETPU_ACT_RELU6:
      return x < 0.0f ? 0.0f : (x > 6.0f ? 6.0f : x);
    case FREETPU_ACT_SILU:
      return x / (1.0f + std::exp(-x));
    case FREETPU_ACT_GELU: {
      constexpr float kSqrt2OverPi = 0.7978845608028654f;
      return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
    }
    default:
      return x;
  }
}

std::vector<uint8_t> make_q8_0_matrix(uint32_t n_rows, uint32_t k_dim, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> d_dist(0.004f, 0.05f);
  std::uniform_int_distribution<int> q_dist(-127, 127);
  const uint32_t nb = k_dim / FREETPU_QK8_0;
  std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * nb * sizeof(freetpu_block_q8_0_t), 0u);
  for (uint32_t r = 0u; r < n_rows; ++r) {
    for (uint32_t b = 0u; b < nb; ++b) {
      auto* blk = reinterpret_cast<freetpu_block_q8_0_t*>(
          buf.data() + (static_cast<size_t>(r) * nb + b) * sizeof(freetpu_block_q8_0_t));
      const float dval = d_dist(rng) * ((rng() & 1u) ? -1.0f : 1.0f);
      const uint16_t dh = encode_f16_rne(dval);
      std::memcpy(&blk->d, &dh, sizeof(dh));
      for (uint32_t j = 0u; j < FREETPU_QK8_0; ++j) {
        blk->qs[j] = static_cast<int8_t>(q_dist(rng));
      }
    }
  }
  return buf;
}

std::vector<uint8_t> make_q4_0_matrix(uint32_t n_rows, uint32_t k_dim, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> d_dist(0.004f, 0.05f);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  const uint32_t nb = k_dim / FREETPU_QK8_0;
  std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * nb * sizeof(freetpu_block_q4_0_t), 0u);
  for (uint32_t r = 0u; r < n_rows; ++r) {
    for (uint32_t b = 0u; b < nb; ++b) {
      auto* blk = reinterpret_cast<freetpu_block_q4_0_t*>(
          buf.data() + (static_cast<size_t>(r) * nb + b) * sizeof(freetpu_block_q4_0_t));
      const float dval = d_dist(rng) * ((rng() & 1u) ? -1.0f : 1.0f);
      const uint16_t dh = encode_f16_rne(dval);
      std::memcpy(&blk->d, &dh, sizeof(dh));
      for (uint32_t j = 0u; j < FREETPU_QK8_0 / 2u; ++j) {
        blk->qs[j] = static_cast<uint8_t>(byte_dist(rng));
      }
    }
  }
  return buf;
}

std::vector<float> ref_dequant_matrix(freetpu_quant_type_t qt,
                                      const uint8_t* raw,
                                      uint32_t n_rows,
                                      uint32_t k_dim) {
  const uint32_t qk = freetpu_quant_block_elements(qt);
  const size_t row_bytes = static_cast<size_t>(k_dim / qk) * freetpu_quant_block_bytes(qt);
  std::vector<float> out(static_cast<size_t>(n_rows) * k_dim, 0.0f);
  for (uint32_t r = 0u; r < n_rows; ++r) {
    ob::quant::dequant_row_scalar_f32(qt, raw + static_cast<size_t>(r) * row_bytes,
                                      k_dim, out.data() + static_cast<size_t>(r) * k_dim);
  }
  return out;
}

std::vector<float> ref_matmul_f64(const float* a_mk,
                                  const float* w_nk,
                                  uint32_t M,
                                  uint32_t K,
                                  uint32_t N,
                                  uint32_t act) {
  std::vector<float> out(static_cast<size_t>(M) * N, 0.0f);
  for (uint32_t m = 0u; m < M; ++m) {
    for (uint32_t n = 0u; n < N; ++n) {
      double acc = 0.0;
      for (uint32_t k = 0u; k < K; ++k) {
        acc += static_cast<double>(a_mk[static_cast<size_t>(m) * K + k]) *
               static_cast<double>(w_nk[static_cast<size_t>(n) * K + k]);
      }
      out[static_cast<size_t>(m) * N + n] = ref_apply_act(static_cast<float>(acc), act);
    }
  }
  return out;
}

double compute_nmse(const std::vector<float>& got, const std::vector<float>& ref) {
  if (got.size() != ref.size() || got.empty()) return 1.0;
  double err_sq = 0.0;
  double ref_sq = 0.0;
  for (size_t i = 0u; i < got.size(); ++i) {
    const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
    err_sq += d * d;
    ref_sq += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
  }
  return (ref_sq > 0.0) ? (err_sq / ref_sq) : err_sq;
}

class TempInterpFile {
 public:
  ~TempInterpFile() {
    if (!path_.empty()) ::unlink(path_.c_str());
  }
  bool create() {
    char tmpl[] = "/tmp/freetpu_reg_interp_XXXXXX";
    int fd = ::mkstemp(tmpl);
    if (fd < 0) return false;
    std::vector<uint8_t> img(65536u, 0x5Au);
    size_t off = 0u;
    while (off < img.size()) {
      const ssize_t n = ::write(fd, img.data() + off, img.size() - off);
      if (n <= 0) {
        ::close(fd);
        ::unlink(tmpl);
        return false;
      }
      off += static_cast<size_t>(n);
    }
    ::close(fd);
    path_ = tmpl;
    return true;
  }
  const char* path() const { return path_.c_str(); }

 private:
  std::string path_;
};

// ---------------------------------------------------------------------------
// 1. Exhaustive IEEE-754 F16 decode (all 65,536 values) & RNE round-trip
// ---------------------------------------------------------------------------
void test_f16_exhaustive_and_rne() {
  for (uint32_t raw = 0u; raw <= 0xFFFFu; ++raw) {
    const uint16_t h = static_cast<uint16_t>(raw);
    const float got = ob::quant::fp16_to_fp32_scalar(h);
    const float ref = ref_f16_to_f32(h);
    if (std::isnan(ref)) {
      CHECK(std::isnan(got));
    } else {
      CHECK(f32_bits(got) == f32_bits(ref));
    }
#if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 hw_h{};
    std::memcpy(&hw_h, &h, sizeof(h));
    const float hw_f = static_cast<float>(hw_h);
    if (std::isnan(ref)) {
      CHECK(std::isnan(hw_f));
    } else {
      CHECK(f32_bits(got) == f32_bits(hw_f));
    }
#endif
  }

  // RNE rounding boundary vectors for ob::round_f32_to_fp16_f32
  // 1.0f has FP16 ULP = 2^-10 = 1/1024; midpoint 1 + 2^-11 rounds to even (1.0f),
  // 1 + 3*2^-11 rounds up to 1 + 2^-9.
  CHECK(f32_bits(ob::round_f32_to_fp16_f32(0.0f)) == 0x00000000u);
  CHECK(f32_bits(ob::round_f32_to_fp16_f32(-0.0f)) == 0x80000000u);
  CHECK(f32_bits(ob::round_f32_to_fp16_f32(-1.0e-12f)) == 0x80000000u);
  CHECK(ob::round_f32_to_fp16_f32(1.0f + std::ldexp(1.0f, -11)) == 1.0f);
  CHECK(ob::round_f32_to_fp16_f32(1.0f + std::ldexp(3.0f, -11)) == 1.0f + std::ldexp(1.0f, -9));
  // Subnormal-to-normal boundary: 0x03FF = 1023 * 2^-24, halfway to 0x0400 = 1024 * 2^-24 rounds to even 0x0400.
  CHECK(ob::round_f32_to_fp16_f32(std::ldexp(1023.5f, -24)) == std::ldexp(1.0f, -14));
  // Max finite FP16 (65504.0f) and overflow boundary (65520.0f -> +Inf).
  CHECK(ob::round_f32_to_fp16_f32(65504.0f) == 65504.0f);
  CHECK(ob::round_f32_to_fp16_f32(65519.99f) == 65504.0f);
  CHECK(std::isinf(ob::round_f32_to_fp16_f32(65520.0f)) && ob::round_f32_to_fp16_f32(65520.0f) > 0.0f);
  CHECK(std::isinf(ob::round_f32_to_fp16_f32(-65520.0f)) && ob::round_f32_to_fp16_f32(-65520.0f) < 0.0f);
  CHECK(std::isnan(ob::round_f32_to_fp16_f32(std::numeric_limits<float>::quiet_NaN())));

  std::printf("[PASS] test_f16_exhaustive_and_rne (65536/65536 bit-exact + RNE boundaries)\n");
}

// ---------------------------------------------------------------------------
// 2. Q8_0 / Q4_0 Special FP16 Scales, Bit-Exact NEON vs Scalar, & Alignment
// ---------------------------------------------------------------------------
void test_q8_q4_special_scales_and_misaligned_buffers() {
  // ABI offsets & packed block sizes
  CHECK(sizeof(freetpu_block_q8_0_t) == 34u);
  CHECK(offsetof(freetpu_block_q8_0_t, d) == 0u);
  CHECK(offsetof(freetpu_block_q8_0_t, qs) == 2u);
  CHECK(sizeof(freetpu_block_q4_0_t) == 18u);
  CHECK(offsetof(freetpu_block_q4_0_t, d) == 0u);
  CHECK(offsetof(freetpu_block_q4_0_t, qs) == 2u);

  // Special FP16 scales: +0, -0, min subnormal, max subnormal, min normal, -1.0, max finite.
  const uint16_t special_scales[] = {
      0x0000u, 0x8000u, 0x0001u, 0x03FFu, 0x0400u, 0xBC00u, 0x3C00u, 0x7BFFu
  };
  for (uint16_t dh : special_scales) {
    const float d = ref_f16_to_f32(dh);
    // Q8_0 extreme endpoints (-128, -1, 0, +1, +127)
    freetpu_block_q8_0_t q8{};
    std::memcpy(&q8.d, &dh, 2u);
    for (uint32_t j = 0u; j < 32u; ++j) {
      q8.qs[j] = (j == 0u) ? static_cast<int8_t>(-128)
                           : ((j == 31u) ? static_cast<int8_t>(127)
                                         : static_cast<int8_t>(static_cast<int>(j) - 16));
    }
    std::vector<float> f_fast(32u), f_scal(32u);
    CHECK(freetpu_quant_dequantize_row_f32(FREETPU_QUANT_Q8_0, &q8, 32u, f_fast.data()) == FREETPU_OK);
    ob::quant::dequant_row_scalar_f32(FREETPU_QUANT_Q8_0, &q8, 32u, f_scal.data());
    for (uint32_t j = 0u; j < 32u; ++j) {
      const float expected = d * static_cast<float>(q8.qs[j]);
      CHECK(f32_bits(f_fast[j]) == f32_bits(expected));
      CHECK(f32_bits(f_scal[j]) == f32_bits(expected));
    }

    // Q4_0 exhaustive nibble pairs 0x00..0xFF across 16 bytes
    freetpu_block_q4_0_t q4{};
    std::memcpy(&q4.d, &dh, 2u);
    for (uint32_t j = 0u; j < 16u; ++j) {
      q4.qs[j] = static_cast<uint8_t>((j & 0x0Fu) | (((15u - j) & 0x0Fu) << 4));
    }
    CHECK(freetpu_quant_dequantize_row_f32(FREETPU_QUANT_Q4_0, &q4, 32u, f_fast.data()) == FREETPU_OK);
    ob::quant::dequant_row_scalar_f32(FREETPU_QUANT_Q4_0, &q4, 32u, f_scal.data());
    for (uint32_t j = 0u; j < 16u; ++j) {
      const float exp_lo = d * static_cast<float>(static_cast<int>(q4.qs[j] & 0x0Fu) - 8);
      const float exp_hi = d * static_cast<float>(static_cast<int>(q4.qs[j] >> 4) - 8);
      CHECK(f32_bits(f_fast[j]) == f32_bits(exp_lo));
      CHECK(f32_bits(f_scal[j]) == f32_bits(exp_lo));
      CHECK(f32_bits(f_fast[j + 16u]) == f32_bits(exp_hi));
      CHECK(f32_bits(f_scal[j + 16u]) == f32_bits(exp_hi));
    }
  }

  // Misaligned buffer regression: place Q8_0 & Q4_0 matrices at unaligned byte offsets +1, +2, +3, +5, +7.
  constexpr uint32_t kM = 5u;
  constexpr uint32_t kK = 96u;
  constexpr uint32_t kN = 11u;
  const auto q8_aligned = make_q8_0_matrix(kN, kK, 101u);
  const auto q4_aligned = make_q4_0_matrix(kN, kK, 202u);

  std::mt19937 rng(303u);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> a(static_cast<size_t>(kM) * kK);
  for (float& v : a) v = nd(rng);

  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);

  const uint32_t offsets[] = {1u, 2u, 3u, 5u, 7u};
  const freetpu_quant_type_t types[] = {FREETPU_QUANT_Q8_0, FREETPU_QUANT_Q4_0};

  for (freetpu_quant_type_t qt : types) {
    const std::vector<uint8_t>& src = (qt == FREETPU_QUANT_Q8_0) ? q8_aligned : q4_aligned;
    const size_t row_bytes = static_cast<size_t>(kK / 32u) * freetpu_quant_block_bytes(qt);
    std::vector<float> ref_row(kK, 0.0f);
    CHECK(freetpu_quant_dequantize_row_f32(qt, src.data(), kK, ref_row.data()) == FREETPU_OK);

    std::vector<float> c_aligned(static_cast<size_t>(kM) * kN, 0.0f);
    freetpu_gemm_f32_quant_job_t ja{};
    ja.b_nk = src.data();
    ja.c_mn = c_aligned.data();
    ja.n_dim = kN;
    freetpu_gemm_f32_quant_job_set_type(&ja, qt);
    CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a.data(), kM, kK, &ja, 1u, nullptr) == FREETPU_OK);

    for (uint32_t off : offsets) {
      std::vector<uint8_t> backing(src.size() + 16u, 0xCCu);
      uint8_t* ptr = backing.data() + off;
      std::memcpy(ptr, src.data(), src.size());

      // Row dequant + slice dequant + column extract + requant_rows (both tk=32 fast path & tk=96 general path)
      std::vector<float> got_row(kK, 0.0f);
      CHECK(freetpu_quant_dequantize_row_f32(qt, ptr, kK, got_row.data()) == FREETPU_OK);
      for (uint32_t k = 0u; k < kK; ++k) CHECK(f32_bits(got_row[k]) == f32_bits(ref_row[k]));

      std::vector<float> got_slice(40u, 0.0f);
      ob::quant::dequant_row_slice_f32(qt, ptr, kK, 0u, 20u, 40u, got_slice.data());
      for (uint32_t k = 0u; k < 40u; ++k) CHECK(f32_bits(got_slice[k]) == f32_bits(ref_row[20u + k]));

      std::vector<float> col_al(kN, 0.0f), col_un(kN, 0.0f);
      for (uint32_t col_k : {0u, 15u, 16u, 31u, 32u, 63u, 95u}) {
        ob::quant::extract_column_f32(qt, src.data(), kK, 0u, kN, col_k, col_al.data());
        ob::quant::extract_column_f32(qt, ptr, kK, 0u, kN, col_k, col_un.data());
        for (uint32_t r = 0u; r < kN; ++r) CHECK(f32_bits(col_al[r]) == f32_bits(col_un[r]));
      }

      // Single-block tk=32 zero-conversion fast path (with hw_k=64 zero-padding)
      std::vector<int8_t> bq_al(static_cast<size_t>(kN) * 64u, 0x7F);
      std::vector<int8_t> bq_un(static_cast<size_t>(kN) * 64u, 0x7F);
      std::vector<float> sb_al(kN, 0.0f), sb_un(kN, 0.0f);
      ob::quant::requant_rows(qt, src.data(), kK, 0u, kN, 32u, 32u, 64u,
                              bq_al.data(), sb_al.data(), nullptr, nullptr);
      ob::quant::requant_rows(qt, ptr, kK, 0u, kN, 32u, 32u, 64u,
                              bq_un.data(), sb_un.data(), nullptr, nullptr);
      CHECK(bq_al == bq_un);
      CHECK(sb_al == sb_un);
      for (uint32_t r = 0u; r < kN; ++r) {
        for (uint32_t k = 32u; k < 64u; ++k) CHECK(bq_un[static_cast<size_t>(r) * 64u + k] == 0);
      }

      // Full-row matmul bit-exact parity on misaligned pointer
      std::vector<float> c_unaligned(static_cast<size_t>(kM) * kN, 0.0f);
      freetpu_gemm_f32_quant_job_t ju{};
      ju.b_nk = ptr;
      ju.c_mn = c_unaligned.data();
      ju.n_dim = kN;
      freetpu_gemm_f32_quant_job_set_type(&ju, qt);
      CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a.data(), kM, kK, &ju, 1u, nullptr) == FREETPU_OK);
      for (size_t i = 0u; i < c_aligned.size(); ++i) {
        CHECK(f32_bits(c_aligned[i]) == f32_bits(c_unaligned[i]));
      }
      // Verify row_bytes stride for last row didn't cross backing tail guard
      CHECK(backing[off - 1u] == 0xCCu);
      CHECK(backing[off + src.size()] == 0xCCu);
      (void)row_bytes;
    }
  }

  freetpu_context_destroy(ctx);
  std::printf("[PASS] test_q8_q4_special_scales_and_misaligned_buffers (offsets +1/+2/+3/+5/+7)\n");
}

// ---------------------------------------------------------------------------
// 3. Packed ext[2] Weight Layouts (INT8 + W8A16) & Buffer Slab Alignment
// ---------------------------------------------------------------------------
void test_memory_layout_and_alignment() {
  // INT8 ext[2] padding & layout across non-multiple K and N
  const uint32_t ks[] = {1u, 2u, 3u, 4u, 5u, 7u, 31u, 32u, 33u};
  const uint32_t ns[] = {1u, 2u, 3u, 7u, 8u, 9u, 15u, 16u, 17u, 31u, 32u, 33u};
  for (uint32_t K : ks) {
    for (uint32_t N : ns) {
      const uint32_t k_pad = ((K + 3u) / 4u) * 4u;
      const uint32_t n_pad = ((N + 7u) / 8u) * 8u;
      const size_t expected_bytes = static_cast<size_t>(n_pad) * 4u + static_cast<size_t>(k_pad) * n_pad;
      CHECK(freetpu_gemm_packed_weight_bytes(K, N) == expected_bytes);

      std::vector<int8_t> w(static_cast<size_t>(N) * K);
      std::vector<int32_t> bias(N);
      for (uint32_t n = 0u; n < N; ++n) {
        bias[n] = (n == 0u) ? -123456 : static_cast<int32_t>(n * 37u - 500);
        for (uint32_t k = 0u; k < K; ++k) {
          if (n == 0u && k == 0u) w[0] = -128;
          else if (n == N - 1u && k == K - 1u) w[static_cast<size_t>(n) * K + k] = 127;
          else w[static_cast<size_t>(n) * K + k] = static_cast<int8_t>(((n * 13u + k * 7u) % 255u) - 127);
        }
      }

      std::vector<uint8_t> packed(expected_bytes + 8u, 0xAAu);
      CHECK(freetpu_gemm_pack_weights_int8(w.data(), bias.data(), K, N, packed.data(), expected_bytes) == FREETPU_OK);
      // Tail sentinel untouched
      for (size_t i = expected_bytes; i < packed.size(); ++i) CHECK(packed[i] == 0xAAu);

      // Verify bias region [0..n_pad)
      for (uint32_t n = 0u; n < n_pad; ++n) {
        uint32_t u = 0u;
        std::memcpy(&u, packed.data() + static_cast<size_t>(n) * 4u, 4u);
        const int32_t got_b = static_cast<int32_t>(u);
        CHECK(got_b == (n < N ? bias[n] : 0));
      }

      // Verify weights region [k_pad/4, n_pad, 4]
      const uint8_t* wbase = packed.data() + static_cast<size_t>(n_pad) * 4u;
      for (uint32_t k4 = 0u; k4 < k_pad / 4u; ++k4) {
        for (uint32_t n = 0u; n < n_pad; ++n) {
          const uint8_t* p = wbase + (static_cast<size_t>(k4) * n_pad + n) * 4u;
          for (uint32_t lane = 0u; lane < 4u; ++lane) {
            const uint32_t k = k4 * 4u + lane;
            if (n >= N) {
              CHECK(p[lane] == 0x00u);
            } else if (k >= K) {
              CHECK(p[lane] == 0x80u);
            } else {
              const uint8_t exp_u = static_cast<uint8_t>((static_cast<int32_t>(w[static_cast<size_t>(n) * K + k]) + 128) & 0xFF);
              CHECK(p[lane] == exp_u);
            }
          }
        }
      }

      // NULL bias_n must zero-fill all bias slots
      std::vector<uint8_t> packed_nb(expected_bytes, 0xFFu);
      CHECK(freetpu_gemm_pack_weights_int8(w.data(), nullptr, K, N, packed_nb.data(), expected_bytes) == FREETPU_OK);
      for (size_t i = 0u; i < static_cast<size_t>(n_pad) * 4u; ++i) CHECK(packed_nb[i] == 0u);
    }
  }

  // W8A16 ext[2] layout parity across scalar tail (K=2, 6, 14) and NEON + tail (K=18, 34, 512)
  const uint32_t w16_ks[] = {2u, 6u, 14u, 16u, 18u, 34u, 512u};
  const uint32_t w16_ns[] = {32u, 64u};
  for (uint32_t N : w16_ns) {
    for (uint32_t K : w16_ks) {
      CHECK(ob::pack_w8a16_ext2_size(N, K) == static_cast<size_t>(N) * K);
      std::vector<int8_t> w(static_cast<size_t>(N) * K);
      for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t k = 0u; k < K; ++k) {
          w[static_cast<size_t>(n) * K + k] = static_cast<int8_t>(((n * 19u + k * 23u) & 0xFFu) - 128);
        }
      }
      std::vector<uint8_t> ext2(static_cast<size_t>(N) * K, 0u);
      ob::pack_w8a16_ext2_into(ext2.data(), N, K, w.data());
      const uint32_t k_pairs = K / 2u;
      for (uint32_t nt = 0u; nt < N / 32u; ++nt) {
        for (uint32_t kp = 0u; kp < k_pairs; ++kp) {
          const uint8_t* blk = ext2.data() + (static_cast<size_t>(nt) * k_pairs + kp) * 64u;
          for (uint32_t nr = 0u; nr < 32u; ++nr) {
            const uint8_t e0 = static_cast<uint8_t>(static_cast<uint8_t>(w[static_cast<size_t>(nt * 32u + nr) * K + kp * 2u + 0u]) ^ 0x80u);
            const uint8_t e1 = static_cast<uint8_t>(static_cast<uint8_t>(w[static_cast<size_t>(nt * 32u + nr) * K + kp * 2u + 1u]) ^ 0x80u);
            CHECK(blk[nr * 2u + 0u] == e0);
            CHECK(blk[nr * 2u + 1u] == e1);
          }
        }
      }
      // NULL weights_nk fills 0x80
      std::vector<uint8_t> zeros(static_cast<size_t>(N) * K, 0u);
      ob::pack_w8a16_ext2_into(zeros.data(), N, K, nullptr);
      for (uint8_t b : zeros) CHECK(b == 0x80u);
    }
  }
  // Unaligned N or K in pack_w8a16_ext2_into must no-op without modifying dst
  {
    uint8_t sentinel[128];
    std::memset(sentinel, 0x5Au, sizeof(sentinel));
    ob::pack_w8a16_ext2_into(sentinel, 31u, 16u, nullptr);
    ob::pack_w8a16_ext2_into(sentinel, 32u, 15u, nullptr);
    for (uint8_t b : sentinel) CHECK(b == 0x5Au);
  }

  // DMA-BUF mock IOVA 4 KiB page alignment across odd allocation sizes
  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
  const size_t alloc_sizes[] = {1u, 18u, 34u, 127u, 4095u, 4096u, 4097u, 65535u, 65536u};
  for (size_t sz : alloc_sizes) {
    freetpu_buffer_t* buf = nullptr;
    CHECK(freetpu_buffer_alloc(ctx, sz, FREETPU_BUF_BIDIRECTIONAL | FREETPU_BUF_ZERO_INIT, &buf) == FREETPU_OK);
    CHECK(freetpu_buffer_size(buf) == sz);
    CHECK((freetpu_buffer_iova(buf) & 4095ULL) == 0ULL);
    CHECK(freetpu_buffer_data(buf) != nullptr);
    freetpu_buffer_free(buf);
  }
  freetpu_context_destroy(ctx);
  std::printf("[PASS] test_memory_layout_and_alignment (INT8 ext2 + W8A16 ext2 + 4K IOVA)\n");
}

// ---------------------------------------------------------------------------
// 4. Q8_0 / Q4_0 Edge Shapes, Custom Tiling Remainders & Activations
// ---------------------------------------------------------------------------
void test_q8_q4_edge_shapes_and_activations() {
  TempInterpFile interp;
  CHECK(interp.create());

  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  freetpu_context_t* ctx_plain = nullptr;
  freetpu_context_t* ctx_tiled = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx_plain) == FREETPU_OK);
  CHECK(freetpu_context_create(&cfg, &ctx_tiled) == FREETPU_OK);
  CHECK(freetpu_gemm_register_builtin_emitter(ctx_tiled, interp.path()) == FREETPU_OK);
  // Force multi-tile K/M/N splitting across odd remainders
  CHECK(freetpu_gemm_set_tile_limits(ctx_tiled, 8u, 64u, 16u) == FREETPU_OK);

  struct ShapeCase {
    uint32_t M;
    uint32_t K;
    uint32_t N;
  };
  const ShapeCase shapes[] = {
      {1u,  32u,  1u},
      {1u,  32u,  7u},
      {1u,  96u,  9u},
      {3u,  32u, 17u},
      {7u,  64u, 15u},
      {15u, 96u, 31u},
      {16u, 32u, 32u},
      {17u, 128u, 33u},
      {33u, 64u, 19u},
      {1u, 576u, 13u},
  };

  std::mt19937 rng(707u);
  std::normal_distribution<float> nd(0.0f, 0.8f);

  const freetpu_quant_type_t types[] = {FREETPU_QUANT_Q8_0, FREETPU_QUANT_Q4_0};
  const uint32_t acts[] = {
      FREETPU_ACT_NONE, FREETPU_ACT_RELU, FREETPU_ACT_RELU6, FREETPU_ACT_SILU, FREETPU_ACT_GELU
  };

  for (size_t si = 0u; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
    const ShapeCase& sc = shapes[si];
    std::vector<float> a(static_cast<size_t>(sc.M) * sc.K);
    for (float& v : a) v = nd(rng);

    for (freetpu_quant_type_t qt : types) {
      const auto w_raw = (qt == FREETPU_QUANT_Q8_0)
          ? make_q8_0_matrix(sc.N, sc.K, 1000u + static_cast<uint32_t>(si))
          : make_q4_0_matrix(sc.N, sc.K, 2000u + static_cast<uint32_t>(si));
      const auto w_ref = ref_dequant_matrix(qt, w_raw.data(), sc.N, sc.K);
      const uint32_t act = acts[si % (sizeof(acts) / sizeof(acts[0]))];
      const auto y_ref = ref_matmul_f64(a.data(), w_ref.data(), sc.M, sc.K, sc.N, act);

      for (freetpu_context_t* ctx : {ctx_plain, ctx_tiled}) {
        std::vector<float> y_got(static_cast<size_t>(sc.M) * sc.N, -999.0f);
        freetpu_invoke_stats_t stats{};
        if (qt == FREETPU_QUANT_Q8_0 && act == FREETPU_ACT_NONE) {
          CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, a.data(), w_raw.data(), y_got.data(),
                                             sc.M, sc.K, sc.N, &stats) == FREETPU_OK);
        } else {
          freetpu_gemm_f32_quant_job_t job{};
          job.b_nk = w_raw.data();
          job.c_mn = y_got.data();
          job.n_dim = sc.N;
          job.activation = act;
          freetpu_gemm_f32_quant_job_set_type(&job, qt);
          CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a.data(), sc.M, sc.K, &job, 1u, &stats) == FREETPU_OK);
        }
        CHECK((stats.flags & FREETPU_STAT_FLAG_MOCK) != 0u);
        for (float v : y_got) CHECK(std::isfinite(v));
        const double nmse = compute_nmse(y_got, y_ref);
        CHECK(nmse < 1e-5);
      }
    }
  }

  // Mixed Q8_0 + Q4_0 batched projections sharing A with distinct odd N and activations
  {
    constexpr uint32_t M = 17u, K = 96u, N0 = 13u, N1 = 29u, N2 = 7u;
    std::vector<float> a(static_cast<size_t>(M) * K);
    for (float& v : a) v = nd(rng);
    const auto w0 = make_q8_0_matrix(N0, K, 4101u);
    const auto w1 = make_q4_0_matrix(N1, K, 4102u);
    const auto w2 = make_q8_0_matrix(N2, K, 4103u);

    std::vector<float> c0(static_cast<size_t>(M) * N0, 0.0f);
    std::vector<float> c1(static_cast<size_t>(M) * N1, 0.0f);
    std::vector<float> c2(static_cast<size_t>(M) * N2, 0.0f);
    freetpu_gemm_f32_quant_job_t jobs[3]{};
    jobs[0] = {w0.data(), c0.data(), N0, FREETPU_ACT_RELU, static_cast<uint8_t>(FREETPU_QUANT_Q8_0), {0, 0, 0}};
    jobs[1] = {w1.data(), c1.data(), N1, FREETPU_ACT_SILU, static_cast<uint8_t>(FREETPU_QUANT_Q4_0), {0, 0, 0}};
    jobs[2] = {w2.data(), c2.data(), N2, FREETPU_ACT_GELU, static_cast<uint8_t>(FREETPU_QUANT_Q8_0), {0, 0, 0}};
    CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx_tiled, a.data(), M, K, jobs, 3u, nullptr) == FREETPU_OK);

    const auto r0 = ref_matmul_f64(a.data(), ref_dequant_matrix(FREETPU_QUANT_Q8_0, w0.data(), N0, K).data(), M, K, N0, FREETPU_ACT_RELU);
    const auto r1 = ref_matmul_f64(a.data(), ref_dequant_matrix(FREETPU_QUANT_Q4_0, w1.data(), N1, K).data(), M, K, N1, FREETPU_ACT_SILU);
    const auto r2 = ref_matmul_f64(a.data(), ref_dequant_matrix(FREETPU_QUANT_Q8_0, w2.data(), N2, K).data(), M, K, N2, FREETPU_ACT_GELU);
    CHECK(compute_nmse(c0, r0) < 1e-5);
    CHECK(compute_nmse(c1, r1) < 1e-5);
    CHECK(compute_nmse(c2, r2) < 1e-5);
  }

  freetpu_context_destroy(ctx_tiled);
  freetpu_context_destroy(ctx_plain);
  std::printf("[PASS] test_q8_q4_edge_shapes_and_activations (10 edge shapes x 2 quants + mixed batch)\n");
}

// ---------------------------------------------------------------------------
// 5. W8A16 (FP16) Tile Shapes, Prescale Guard (>32768), & Epilogue Tails
// ---------------------------------------------------------------------------
void test_w8a16_f16_prescale_and_epilogue() {
  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);

  std::mt19937 rng(808u);
  std::uniform_int_distribution<int> w_dist(-127, 127);

  // Supported W8A16 non-square & corner shapes + prescale guard stress
  struct W16Case {
    uint32_t K;
    uint32_t N;
    float a_scale;
    float sb_scale;
  };
  const W16Case cases[] = {
      { 512u,  512u,     1.0f,    1.0e-3f},
      { 512u, 1024u, 32768.0f,    1.0e-6f},  // exact threshold: prescale_inv == 1.0f
      {1024u,  512u, 32769.0f,    1.0e-6f},  // just above threshold: triggers power-of-2 prescale
      {1536u,  512u, 1.0e6f,      1.0e-9f},  // far above FP16 max (65504): must NOT saturate to Inf
      {2048u,  512u, 1.0e20f,     1.0e-23f}, // extreme magnitude: FP64 epilogue prevents intermediate overflow
      { 512u,  512u,     0.0f,    1.0e-3f},  // all-zero activations
  };

  for (const W16Case& tc : cases) {
    std::vector<float> a(tc.K, 0.0f);
    std::vector<int8_t> w(static_cast<size_t>(tc.N) * tc.K);
    std::vector<float> sb(tc.N);
    for (uint32_t k = 0u; k < tc.K; ++k) {
      const float frac = (k == 0u) ? 1.0f : (static_cast<float>((static_cast<int>(k % 17u) - 8)) / 8.0f);
      a[k] = tc.a_scale * frac;
    }
    for (uint32_t n = 0u; n < tc.N; ++n) {
      sb[n] = tc.sb_scale * (1.0f + 0.01f * static_cast<float>(n % 13u));
      for (uint32_t k = 0u; k < tc.K; ++k) {
        w[static_cast<size_t>(n) * tc.K + k] = static_cast<int8_t>(w_dist(rng));
      }
    }

    std::vector<float> c_got(tc.N, 0.0f);
    freetpu_invoke_stats_t stats{};
    CHECK(freetpu_gemm_matmul_f32_w8a16_tile(ctx, a.data(), w.data(), sb.data(),
                                             tc.K, tc.N, c_got.data(), &stats) == FREETPU_OK);
    CHECK((stats.flags & FREETPU_STAT_FLAG_MOCK) != 0u);

    std::vector<float> c_ref(tc.N, 0.0f);
    for (uint32_t n = 0u; n < tc.N; ++n) {
      double acc = 0.0;
      for (uint32_t k = 0u; k < tc.K; ++k) {
        acc += static_cast<double>(a[k]) * static_cast<double>(w[static_cast<size_t>(n) * tc.K + k]);
      }
      c_ref[n] = static_cast<float>(acc * static_cast<double>(sb[n]));
      CHECK(std::isfinite(c_got[n]));
    }
    if (tc.a_scale == 0.0f) {
      for (float v : c_got) CHECK(v == 0.0f);
    } else {
      CHECK(compute_nmse(c_got, c_ref) < 1e-4);
    }
  }

  // Direct w8a16_pt_epilogue_f32 tail-length coverage (store_first & accumulate, prescale=1 and !=1)
  const uint32_t tns[] = {1u, 3u, 7u, 15u, 16u, 17u, 31u, 33u};
  for (uint32_t tn : tns) {
    std::vector<float> y_raw(tn), sb(tn), c_store(tn, 99.0f), c_acc(tn, 1.5f);
    for (uint32_t i = 0u; i < tn; ++i) {
      y_raw[i] = static_cast<float>(static_cast<int>(i) - 10) * 3.25f;
      sb[i] = 0.05f * static_cast<float>(i + 1u);
    }
    ob::w8a16_pt_epilogue_f32(c_store.data(), y_raw.data(), sb.data(), tn, 1.0f, true);
    ob::w8a16_pt_epilogue_f32(c_acc.data(), y_raw.data(), sb.data(), tn, 1.0f, false);
    for (uint32_t i = 0u; i < tn; ++i) {
      CHECK(std::fabs(c_store[i] - (y_raw[i] * sb[i])) < 1e-5f);
      CHECK(std::fabs(c_acc[i] - (1.5f + y_raw[i] * sb[i])) < 1e-5f);
    }

    // Prescaled FP64 intermediate check (prescale_inv * sb stays finite)
    std::vector<float> c_ps(tn, 0.0f), sb_tiny(tn, 1.0e-30f);
    ob::w8a16_pt_epilogue_f32(c_ps.data(), y_raw.data(), sb_tiny.data(), tn, 1.0e30f, true);
    for (uint32_t i = 0u; i < tn; ++i) {
      CHECK(std::isfinite(c_ps[i]));
      CHECK(std::fabs(c_ps[i] - y_raw[i]) < 1e-4f);
    }
  }

  freetpu_context_destroy(ctx);
  std::printf("[PASS] test_w8a16_f16_prescale_and_epilogue (6 shapes + prescale guard + 8 epilogue tails)\n");
}

// ---------------------------------------------------------------------------
// 6. Fail-Closed Error Handling & Arithmetic Overflow Hardening
// ---------------------------------------------------------------------------
void test_error_handling_and_overflow_guards() {
  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  freetpu_context_t* ctx = nullptr;
  CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);

  // 6a. Packed weight byte size overflow & pack error paths
  CHECK(freetpu_gemm_packed_weight_bytes(0u, 8u) == 0u);
  CHECK(freetpu_gemm_packed_weight_bytes(4u, 0u) == 0u);
  CHECK(freetpu_gemm_packed_weight_bytes(0xFFFFFFFDu, 8u) == 0u);
  CHECK(freetpu_gemm_packed_weight_bytes(8u, 0xFFFFFFF9u) == 0u);
  CHECK(freetpu_gemm_packed_weight_bytes(0xFFFFFFFFu, 0xFFFFFFFFu) == 0u);

  int8_t w_dummy[64]{};
  uint8_t out_dummy[1024]{};
  CHECK(freetpu_gemm_pack_weights_int8(nullptr, nullptr, 4u, 8u, out_dummy, sizeof(out_dummy)) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_pack_weights_int8(w_dummy, nullptr, 4u, 8u, nullptr, sizeof(out_dummy)) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_pack_weights_int8(w_dummy, nullptr, 0u, 8u, out_dummy, sizeof(out_dummy)) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_pack_weights_int8(w_dummy, nullptr, 4u, 0u, out_dummy, sizeof(out_dummy)) == FREETPU_ERR_INVALID_ARG);
  const size_t need_4_8 = freetpu_gemm_packed_weight_bytes(4u, 8u);
  CHECK(need_4_8 == 64u);
  CHECK(freetpu_gemm_pack_weights_int8(w_dummy, nullptr, 4u, 8u, out_dummy, need_4_8 - 1u) == FREETPU_ERR_OVERFLOW);
  CHECK(freetpu_gemm_pack_weights_int8(w_dummy, nullptr, 0xFFFFFFFDu, 8u, out_dummy, sizeof(out_dummy)) == FREETPU_ERR_OVERFLOW);

  // 6b. Quant dequantizer invalid args & unaligned K for Q8_0 / Q4_0
  float f_dummy[128]{};
  uint8_t q_dummy[512]{};
  CHECK(freetpu_quant_dequantize_row_f32(FREETPU_QUANT_Q8_0, nullptr, 32u, f_dummy) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_quant_dequantize_row_f32(FREETPU_QUANT_Q8_0, q_dummy, 32u, nullptr) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_quant_dequantize_row_f32(FREETPU_QUANT_Q8_0, q_dummy, 0u, f_dummy) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_quant_dequantize_row_f32(static_cast<freetpu_quant_type_t>(6), q_dummy, 32u, f_dummy) == FREETPU_ERR_INVALID_ARG);
  for (uint32_t bad_k : {1u, 15u, 16u, 31u, 33u, 48u, 63u, 65u}) {
    CHECK(freetpu_quant_dequantize_row_f32(FREETPU_QUANT_Q8_0, q_dummy, bad_k, f_dummy) == FREETPU_ERR_INVALID_ARG);
    CHECK(freetpu_quant_dequantize_row_f32(FREETPU_QUANT_Q4_0, q_dummy, bad_k, f_dummy) == FREETPU_ERR_INVALID_ARG);
  }

  // Out-of-bounds sub-slice guards must not read/write past bounds
  {
    std::vector<float> guard_out(32u, 42.0f);
    ob::quant::dequant_row_slice_f32(FREETPU_QUANT_Q8_0, q_dummy, 32u, 0u, 32u, 1u, guard_out.data());
    ob::quant::dequant_row_slice_f32(FREETPU_QUANT_Q8_0, q_dummy, 32u, 0u, 20u, 16u, guard_out.data());
    for (float v : guard_out) CHECK(v == 42.0f);
    CHECK(ob::quant::row_max_abs_f32(FREETPU_QUANT_Q8_0, q_dummy, 32u, 0u, 32u, 1u) == 0.0f);
    CHECK(ob::quant::row_max_abs_f32(FREETPU_QUANT_Q8_0, q_dummy, 32u, 0u, 20u, 16u) == 0.0f);
  }

  // 6c. Quantized matmul & prepack fail-closed validation (including bad activations & partial-batch rejection)
  std::vector<float> a_ok(64u, 1.0f);
  std::vector<float> c_sentinel(64u, 777.0f);
  const auto q8_ok = make_q8_0_matrix(8u, 64u, 909u);
  freetpu_gemm_f32_quant_job_t good_job{};
  good_job.b_nk = q8_ok.data();
  good_job.c_mn = c_sentinel.data();
  good_job.n_dim = 8u;
  good_job.activation = FREETPU_ACT_NONE;
  freetpu_gemm_f32_quant_job_set_type(&good_job, FREETPU_QUANT_Q8_0);

  CHECK(freetpu_gemm_matmul_f32_quant_batch(nullptr, a_ok.data(), 1u, 64u, &good_job, 1u, nullptr) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, nullptr, 1u, 64u, &good_job, 1u, nullptr) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a_ok.data(), 1u, 64u, nullptr, 1u, nullptr) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a_ok.data(), 1u, 64u, &good_job, 0u, nullptr) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a_ok.data(), 0u, 64u, &good_job, 1u, nullptr) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a_ok.data(), 1u, 0u, &good_job, 1u, nullptr) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a_ok.data(), 1u, 48u, &good_job, 1u, nullptr) == FREETPU_ERR_INVALID_ARG);

  // Invalid activation in job[1] must fail-closed BEFORE mutating job[0].c_mn!
  for (uint32_t bad_act : {2u, 6u, 99u}) {
    freetpu_gemm_f32_quant_job_t pair[2] = {good_job, good_job};
    pair[1].activation = bad_act;
    CHECK(freetpu_gemm_matmul_f32_quant_batch(ctx, a_ok.data(), 1u, 64u, pair, 2u, nullptr) == FREETPU_ERR_INVALID_ARG);
    for (float v : c_sentinel) CHECK(v == 777.0f);
    CHECK(freetpu_gemm_prepack_quant_batch(ctx, 1u, 64u, pair, 2u, nullptr) == FREETPU_ERR_INVALID_ARG);
  }

  // Tile limits zero-dim rejection
  CHECK(freetpu_gemm_set_tile_limits(nullptr, 8u, 64u, 16u) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_set_tile_limits(ctx, 0u, 64u, 16u) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_set_tile_limits(ctx, 8u, 0u, 16u) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_set_tile_limits(ctx, 8u, 64u, 0u) == FREETPU_ERR_INVALID_ARG);

  // 6d. W8A16 tile & DMA-BUF error handling
  std::vector<float> a512(512u, 1.0f), sb512(512u, 1.0f), c512(512u, 0.0f);
  std::vector<int8_t> w512(512u * 512u, 1);
  CHECK(freetpu_gemm_matmul_f32_w8a16_tile(nullptr, a512.data(), w512.data(), sb512.data(), 512u, 512u, c512.data(), nullptr) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_matmul_f32_w8a16_tile(ctx, nullptr, w512.data(), sb512.data(), 512u, 512u, c512.data(), nullptr) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_matmul_f32_w8a16_tile(ctx, a512.data(), nullptr, sb512.data(), 512u, 512u, c512.data(), nullptr) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_matmul_f32_w8a16_tile(ctx, a512.data(), w512.data(), nullptr, 512u, 512u, c512.data(), nullptr) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_matmul_f32_w8a16_tile(ctx, a512.data(), w512.data(), sb512.data(), 512u, 512u, nullptr, nullptr) == FREETPU_ERR_INVALID_ARG);
  const uint32_t bad_w16[][2] = {{0u, 512u}, {512u, 0u}, {32u, 512u}, {256u, 512u}, {512u, 256u}, {576u, 576u}, {4096u, 512u}};
  for (const auto& sp : bad_w16) {
    CHECK(freetpu_gemm_matmul_f32_w8a16_tile(ctx, a512.data(), w512.data(), sb512.data(), sp[0], sp[1], c512.data(), nullptr) == FREETPU_ERR_UNSUPPORTED);
  }

  CHECK(freetpu_gemm_matmul_f32_w8a16_dmabuf(ctx, 0ULL, 2048u, w512.data(), 512u, 512u, 0x2000ULL, 2048u, nullptr) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_matmul_f32_w8a16_dmabuf(ctx, 0x1000ULL, 2048u, w512.data(), 512u, 512u, 0x1000ULL, 2048u, nullptr) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_matmul_f32_w8a16_dmabuf(ctx, 0x1000ULL, 2048u, w512.data(), 256u, 512u, 0x2000ULL, 2048u, nullptr) == FREETPU_ERR_UNSUPPORTED);
  CHECK(freetpu_gemm_matmul_f32_w8a16_dmabuf(ctx, 0x1000ULL, 2044u, w512.data(), 512u, 512u, 0x2000ULL, 2048u, nullptr) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_gemm_matmul_f32_w8a16_dmabuf(ctx, 0x1000ULL, 2048u, w512.data(), 512u, 512u, 0x2000ULL, 2048u, nullptr) == FREETPU_ERR_NOT_FOUND);

  // 6e. Buffer alloc/write/read overflow & invalid-arg guards
  freetpu_buffer_t* b = nullptr;
  CHECK(freetpu_buffer_alloc(nullptr, 64u, 0u, &b) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_buffer_alloc(ctx, 0u, 0u, &b) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_buffer_alloc(ctx, 64u, 0u, nullptr) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_buffer_alloc(ctx, std::numeric_limits<size_t>::max(), 0u, &b) == FREETPU_ERR_OVERFLOW);

  CHECK(freetpu_buffer_alloc(ctx, 64u, FREETPU_BUF_ZERO_INIT, &b) == FREETPU_OK);
  uint8_t byte = 0x11u;
  CHECK(freetpu_buffer_write(b, nullptr, 1u, 0u) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_buffer_read(b, nullptr, 1u, 0u) == FREETPU_ERR_INVALID_ARG);
  CHECK(freetpu_buffer_write(b, nullptr, 0u, 0u) == FREETPU_OK);
  CHECK(freetpu_buffer_read(b, nullptr, 0u, 0u) == FREETPU_OK);
  CHECK(freetpu_buffer_write(b, &byte, 1u, std::numeric_limits<size_t>::max()) == FREETPU_ERR_OVERFLOW);
  CHECK(freetpu_buffer_read(b, &byte, 1u, std::numeric_limits<size_t>::max()) == FREETPU_ERR_OVERFLOW);
  CHECK(freetpu_buffer_write(b, &byte, std::numeric_limits<size_t>::max(), 1u) == FREETPU_ERR_OVERFLOW);
  freetpu_buffer_free(b);

  freetpu_context_destroy(ctx);
  std::printf("[PASS] test_error_handling_and_overflow_guards\n");
}

}  // namespace

int main() {
  test_f16_exhaustive_and_rne();
  test_q8_q4_special_scales_and_misaligned_buffers();
  test_memory_layout_and_alignment();
  test_q8_q4_edge_shapes_and_activations();
  test_w8a16_f16_prescale_and_epilogue();
  test_error_handling_and_overflow_guards();

  if (g_failures != 0) {
    std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("ALL FREETPU QUANT/LAYOUT REGRESSION TESTS PASSED (6/6 suites)\n");
  return 0;
}
