// SPDX-License-Identifier: Apache-2.0
// Live Tensor G6 Q8_0 / W8A16 parity and phase-breakdown silicon oracle.
#include "freetpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

#define REQUIRE(expr)                                                          \
  do {                                                                         \
    if (!(expr)) {                                                             \
      std::fprintf(stderr, "oracle failure at line %d: %s\n", __LINE__, #expr); \
      return false;                                                            \
    }                                                                          \
  } while (0)

uint16_t f32_to_f16_rne(float f) {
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

float f16_to_f32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      exp = 1u;
      while ((mant & 0x0400u) == 0u) {
        mant <<= 1u;
        --exp;
      }
      mant &= 0x03FFu;
      bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

std::vector<freetpu_block_q8_0_t> make_q8_weights(std::mt19937& rng, uint32_t n, uint32_t k) {
  const uint32_t nb_k = k / FREETPU_QK8_0;
  std::vector<freetpu_block_q8_0_t> out(static_cast<size_t>(n) * nb_k);
  std::uniform_real_distribution<float> scale_dist(0.002f, 0.025f);
  std::uniform_int_distribution<int> q_dist(-127, 127);
  for (size_t i = 0; i < out.size(); ++i) {
    out[i].d = f32_to_f16_rne(scale_dist(rng));
    for (uint32_t j = 0; j < FREETPU_QK8_0; ++j) {
      out[i].qs[j] = static_cast<int8_t>(q_dist(rng));
    }
  }
  return out;
}

std::vector<float> make_f32_activations(std::mt19937& rng, uint32_t m, uint32_t k) {
  std::vector<float> out(static_cast<size_t>(m) * k);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  for (float& v : out) v = dist(rng);
  return out;
}

void ref_matmul_f32_q8_0(const float* a_mk,
                         const freetpu_block_q8_0_t* b_nk,
                         uint32_t m,
                         uint32_t k,
                         uint32_t n,
                         double* out_mn) {
  const uint32_t nb_k = k / FREETPU_QK8_0;
  for (uint32_t mi = 0u; mi < m; ++mi) {
    const float* a_row = a_mk + static_cast<size_t>(mi) * k;
    for (uint32_t ni = 0u; ni < n; ++ni) {
      const freetpu_block_q8_0_t* row = b_nk + static_cast<size_t>(ni) * nb_k;
      double acc = 0.0;
      for (uint32_t bi = 0u; bi < nb_k; ++bi) {
        const double d = static_cast<double>(f16_to_f32(row[bi].d));
        const uint32_t base_k = bi * FREETPU_QK8_0;
        for (uint32_t j = 0u; j < FREETPU_QK8_0; ++j) {
          acc += static_cast<double>(a_row[base_k + j]) *
                 (d * static_cast<double>(row[bi].qs[j]));
        }
      }
      out_mn[static_cast<size_t>(mi) * n + ni] = acc;
    }
  }
}

double compute_rel_l2(const float* got, const double* ref, size_t count) {
  double err2 = 0.0;
  double norm2 = 0.0;
  for (size_t i = 0; i < count; ++i) {
    if (!std::isfinite(got[i])) return std::numeric_limits<double>::infinity();
    const double d = static_cast<double>(got[i]) - ref[i];
    err2 += d * d;
    norm2 += ref[i] * ref[i];
  }
  if (norm2 == 0.0) return std::sqrt(err2);
  return std::sqrt(err2 / norm2);
}

bool run_single_case(freetpu_context_t* ctx,
                     std::mt19937& rng,
                     const char* label,
                     uint32_t m,
                     uint32_t k,
                     uint32_t n,
                     uint32_t iters) {
  auto w = make_q8_weights(rng, n, k);
  auto a = make_f32_activations(rng, m, k);
  std::vector<float> c(static_cast<size_t>(m) * n, std::numeric_limits<float>::quiet_NaN());
  std::vector<double> ref(static_cast<size_t>(m) * n, 0.0);
  ref_matmul_f32_q8_0(a.data(), w.data(), m, k, n, ref.data());

  const size_t w_bytes = w.size() * sizeof(freetpu_block_q8_0_t);
  REQUIRE(freetpu_gemm_register_immutable_weights(ctx, w.data(), w_bytes, 1u) == FREETPU_OK);

  freetpu_gemm_f32_quant_job_t pj{};
  pj.b_nk = w.data();
  pj.c_mn = nullptr;
  pj.n_dim = n;
  pj.activation = FREETPU_ACT_NONE;
  freetpu_gemm_f32_quant_job_set_type(&pj, FREETPU_QUANT_Q8_0);
  freetpu_prepack_stats_t pstats{};
  REQUIRE(freetpu_gemm_prepack_quant_batch(ctx, m, k, &pj, 1u, &pstats) == FREETPU_OK);

  REQUIRE(freetpu_context_reset_profile(ctx) == FREETPU_OK);

  double worst_rel = 0.0;
  std::vector<uint64_t> hw_samples;
  std::vector<uint64_t> wall_samples;
  hw_samples.reserve(iters);
  wall_samples.reserve(iters);
  uint32_t last_tiles = 0u;

  for (uint32_t it = 0u; it <= iters; ++it) {
    std::fill(c.begin(), c.end(), std::numeric_limits<float>::quiet_NaN());
    freetpu_invoke_stats_t s{};
    REQUIRE(freetpu_gemm_matmul_f32_q8_0(ctx, a.data(), w.data(), c.data(), m, k, n, &s) == FREETPU_OK);
    REQUIRE((s.flags & (FREETPU_STAT_FLAG_MOCK | FREETPU_STAT_FLAG_CPU_FALLBACK)) == 0u);
    REQUIRE((s.flags & FREETPU_STAT_FLAG_EMITTER_USED) != 0u);
    REQUIRE(s.tiles_dispatched > 0u && s.hw_execution_us > 0u);
    const double rel = compute_rel_l2(c.data(), ref.data(), c.size());
    worst_rel = std::max(worst_rel, rel);
    REQUIRE(std::isfinite(rel) && rel < 0.05);
    last_tiles = s.tiles_dispatched;
    if (it > 0u) {
      hw_samples.push_back(s.hw_execution_us);
      wall_samples.push_back(s.wall_time_us);
    }
  }

  freetpu_profile_stats_t prof{};
  REQUIRE(freetpu_context_get_profile(ctx, &prof) == FREETPU_OK);
  REQUIRE(prof.weight_cache_evictions == 0u);
  REQUIRE(prof.weight_cache_hits > 0u);

  std::sort(hw_samples.begin(), hw_samples.end());
  std::sort(wall_samples.begin(), wall_samples.end());
  const size_t p50 = hw_samples.size() / 2u;
  const size_t p95 = (hw_samples.size() * 95u) / 100u;

  std::printf(
      "%-18s M=%2u K=%4u N=%4u tiles=%2u hw_us=%llu/%llu/%llu wall_us=%llu/%llu/%llu "
      "relL2=%.6f hash=%llu pack=%llu dma=%llu sub=%llu wait=%llu deq=%llu "
      "w_hit=%llu w_evict=%llu\n",
      label, m, k, n, last_tiles,
      static_cast<unsigned long long>(hw_samples.front()),
      static_cast<unsigned long long>(hw_samples[p50]),
      static_cast<unsigned long long>(hw_samples[std::min(p95, hw_samples.size() - 1u)]),
      static_cast<unsigned long long>(wall_samples.front()),
      static_cast<unsigned long long>(wall_samples[p50]),
      static_cast<unsigned long long>(wall_samples[std::min(p95, wall_samples.size() - 1u)]),
      worst_rel,
      static_cast<unsigned long long>(prof.hash_us),
      static_cast<unsigned long long>(prof.weight_pack_us),
      static_cast<unsigned long long>(prof.dma_sync_us),
      static_cast<unsigned long long>(prof.submit_us),
      static_cast<unsigned long long>(prof.wait_us),
      static_cast<unsigned long long>(prof.dequant_us),
      static_cast<unsigned long long>(prof.weight_cache_hits),
      static_cast<unsigned long long>(prof.weight_cache_evictions));

  REQUIRE(freetpu_gemm_unregister_immutable_weights(ctx, w.data(), w_bytes) == FREETPU_OK);
  return true;
}

bool run_qkv_fused_case(freetpu_context_t* ctx,
                        std::mt19937& rng,
                        const char* label,
                        uint32_t m,
                        uint32_t k,
                        uint32_t nq,
                        uint32_t nk,
                        uint32_t nv,
                        uint32_t iters) {
  auto wq = make_q8_weights(rng, nq, k);
  auto wk = make_q8_weights(rng, nk, k);
  auto wv = make_q8_weights(rng, nv, k);
  auto a = make_f32_activations(rng, m, k);
  std::vector<float> cq(static_cast<size_t>(m) * nq, 0.0f);
  std::vector<float> ck(static_cast<size_t>(m) * nk, 0.0f);
  std::vector<float> cv(static_cast<size_t>(m) * nv, 0.0f);
  std::vector<double> rq(cq.size()), rk(ck.size()), rv(cv.size());
  ref_matmul_f32_q8_0(a.data(), wq.data(), m, k, nq, rq.data());
  ref_matmul_f32_q8_0(a.data(), wk.data(), m, k, nk, rk.data());
  ref_matmul_f32_q8_0(a.data(), wv.data(), m, k, nv, rv.data());

  REQUIRE(freetpu_gemm_register_immutable_weights(ctx, wq.data(), wq.size() * sizeof(freetpu_block_q8_0_t), 1u) == FREETPU_OK);
  REQUIRE(freetpu_gemm_register_immutable_weights(ctx, wk.data(), wk.size() * sizeof(freetpu_block_q8_0_t), 1u) == FREETPU_OK);
  REQUIRE(freetpu_gemm_register_immutable_weights(ctx, wv.data(), wv.size() * sizeof(freetpu_block_q8_0_t), 1u) == FREETPU_OK);

  freetpu_gemm_f32_quant_job_t jobs[3]{};
  jobs[0].b_nk = wq.data(); jobs[0].c_mn = cq.data(); jobs[0].n_dim = nq;
  jobs[1].b_nk = wk.data(); jobs[1].c_mn = ck.data(); jobs[1].n_dim = nk;
  jobs[2].b_nk = wv.data(); jobs[2].c_mn = cv.data(); jobs[2].n_dim = nv;
  for (int i = 0; i < 3; ++i) {
    jobs[i].activation = FREETPU_ACT_NONE;
    freetpu_gemm_f32_quant_job_set_type(&jobs[i], FREETPU_QUANT_Q8_0);
  }

  freetpu_prepack_stats_t pstats{};
  REQUIRE(freetpu_gemm_prepack_quant_batch(ctx, m, k, jobs, 3u, &pstats) == FREETPU_OK);
  REQUIRE(freetpu_context_reset_profile(ctx) == FREETPU_OK);

  double worst_rel = 0.0;
  uint32_t last_tiles = 0u;
  std::vector<uint64_t> hw_samples, wall_samples;
  for (uint32_t it = 0u; it <= iters; ++it) {
    std::fill(cq.begin(), cq.end(), std::numeric_limits<float>::quiet_NaN());
    std::fill(ck.begin(), ck.end(), std::numeric_limits<float>::quiet_NaN());
    std::fill(cv.begin(), cv.end(), std::numeric_limits<float>::quiet_NaN());
    freetpu_invoke_stats_t s{};
    REQUIRE(freetpu_gemm_matmul_f32_quant_batch(ctx, a.data(), m, k, jobs, 3u, &s) == FREETPU_OK);
    REQUIRE((s.flags & (FREETPU_STAT_FLAG_MOCK | FREETPU_STAT_FLAG_CPU_FALLBACK)) == 0u);
    REQUIRE((s.flags & FREETPU_STAT_FLAG_EMITTER_USED) != 0u);
    REQUIRE(s.tiles_dispatched > 0u && s.hw_execution_us > 0u);
    worst_rel = std::max(worst_rel, compute_rel_l2(cq.data(), rq.data(), cq.size()));
    worst_rel = std::max(worst_rel, compute_rel_l2(ck.data(), rk.data(), ck.size()));
    worst_rel = std::max(worst_rel, compute_rel_l2(cv.data(), rv.data(), cv.size()));
    REQUIRE(std::isfinite(worst_rel) && worst_rel < 0.05);
    last_tiles = s.tiles_dispatched;
    if (it > 0u) {
      hw_samples.push_back(s.hw_execution_us);
      wall_samples.push_back(s.wall_time_us);
    }
  }

  freetpu_profile_stats_t prof{};
  REQUIRE(freetpu_context_get_profile(ctx, &prof) == FREETPU_OK);
  REQUIRE(prof.weight_cache_evictions == 0u);
  REQUIRE(prof.horiz_fusions > 0u);

  std::sort(hw_samples.begin(), hw_samples.end());
  std::sort(wall_samples.begin(), wall_samples.end());
  const size_t p50 = hw_samples.size() / 2u;
  std::printf(
      "%-18s M=%2u K=%4u N=%u+%u+%u tiles=%2u hf=%llu saved=%llu "
      "hw_p50=%llu wall_p50=%llu relL2=%.6f w_evict=%llu\n",
      label, m, k, nq, nk, nv, last_tiles,
      static_cast<unsigned long long>(prof.horiz_fusions),
      static_cast<unsigned long long>(prof.horiz_jobs_saved),
      static_cast<unsigned long long>(hw_samples[p50]),
      static_cast<unsigned long long>(wall_samples[p50]),
      worst_rel,
      static_cast<unsigned long long>(prof.weight_cache_evictions));

  REQUIRE(freetpu_gemm_unregister_immutable_weights(ctx, wq.data(), wq.size() * sizeof(freetpu_block_q8_0_t)) == FREETPU_OK);
  REQUIRE(freetpu_gemm_unregister_immutable_weights(ctx, wk.data(), wk.size() * sizeof(freetpu_block_q8_0_t)) == FREETPU_OK);
  REQUIRE(freetpu_gemm_unregister_immutable_weights(ctx, wv.data(), wv.size() * sizeof(freetpu_block_q8_0_t)) == FREETPU_OK);
  return true;
}

bool run(freetpu_context_t* ctx, const char* interp, uint32_t iters) {
  freetpu_device_info_t info{};
  info.struct_size = sizeof(info);
  REQUIRE(freetpu_query_device_info(ctx, &info) == FREETPU_OK);
  REQUIRE(info.target == FREETPU_TARGET_MALIBU);
  REQUIRE((info.caps_flags & FREETPU_CAP_MOCK) == 0u);
  REQUIRE((info.caps_flags & FREETPU_CAP_EDGETPU_SOC) != 0u);
  REQUIRE(freetpu_context_set_profile(ctx, 1) == FREETPU_OK);
  REQUIRE(freetpu_gemm_register_builtin_emitter(ctx, interp) == FREETPU_OK);

  std::printf("Tensor G6 Q8_0 oracle: caps=0x%x credits=%u iters=%u\n",
              info.caps_flags, info.credit_size, iters);

  std::mt19937 rng(20261221u);
  struct Shape { const char* name; uint32_t m, k, n; };
  const Shape shapes[] = {
      {"smollm_q_m1",     1u,  576u,  576u},
      {"smollm_kv_m1",    1u,  576u,  192u},
      {"smollm_gu_m1",    1u,  576u, 1536u},
      {"smollm_dn_m1",    1u, 1536u,  576u},
      {"qwen05_q_m1",     1u,  896u,  896u},
      {"qwen05_kv_m1",    1u,  896u,  128u},
      {"qwen05_gu_m1",    1u,  896u, 4864u},
      {"qwen05_dn_m1",    1u, 4864u,  896u},
      {"smollm_q_m16",   16u,  576u,  576u},
      {"smollm_gu_m16",  16u,  576u, 1536u},
      {"qwen05_q_m16",   16u,  896u,  896u},
      {"qwen05_kv_m16",  16u,  896u,  128u},
  };
  for (const Shape& s : shapes) {
    REQUIRE(run_single_case(ctx, rng, s.name, s.m, s.k, s.n, iters));
  }
  REQUIRE(run_qkv_fused_case(ctx, rng, "smollm_qkv_m1",  1u, 576u, 576u, 192u, 192u, iters));
  REQUIRE(run_qkv_fused_case(ctx, rng, "qwen05_qkv_m1",  1u, 896u, 896u, 128u, 128u, iters));
  REQUIRE(run_qkv_fused_case(ctx, rng, "smollm_qkv_m16", 16u, 576u, 576u, 192u, 192u, iters));

  std::printf("PASS tensor_g6_q8_oracle\n");
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3 || std::getenv("FREETPU_TARGET")) {
    std::fprintf(stderr, "usage: tensor_g6_q8_oracle <interpreter> [iters] (unset FREETPU_TARGET)\n");
    return 2;
  }
  uint32_t iters = 100u;
  if (argc == 3) {
    const long v = std::strtol(argv[2], nullptr, 10);
    if (v >= 1 && v <= 1000) iters = static_cast<uint32_t>(v);
  }
  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 0;
  freetpu_context_t* ctx = nullptr;
  const freetpu_status_t st = freetpu_context_create(&cfg, &ctx);
  if (st != FREETPU_OK) {
    std::fprintf(stderr, "context: %s\n", freetpu_status_string(st));
    return 1;
  }
  const bool ok = run(ctx, argv[1], iters);
  if (!ok) {
    std::fprintf(stderr, "last runtime diagnostic: %s\n", freetpu_context_last_error(ctx));
  }
  freetpu_context_destroy(ctx);
  return ok ? 0 : 1;
}
