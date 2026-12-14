// SPDX-License-Identifier: Apache-2.0
// Reproducible offline host micro-benchmark for libfreetpu quantization unpack,
// weight packing (INT8 & W8A16 ext[2]), and mock-mode Q8_0 / Q4_0 / F16 GEMM paths.
// Zero hardware required; supports --smoke and --json for automated CI verification.

#include "freetpu.h"
#include "freetpu_internal.h"
#include "freetpu_quant_unpack.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using SteadyClock = std::chrono::steady_clock;

inline double elapsed_us(SteadyClock::time_point t0, SteadyClock::time_point t1) {
  return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

uint16_t encode_f16(float x) {
  uint32_t bits = 0u;
  std::memcpy(&bits, &x, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const uint32_t exp_raw = (bits >> 23) & 0xFFu;
  const uint32_t mant = bits & 0x007FFFFFu;
  if (exp_raw == 0xFFu) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  int32_t exp = static_cast<int32_t>(exp_raw) - 127 + 15;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

struct Options {
  bool smoke = false;
  bool json = false;
  uint32_t warmup = 3u;
  uint32_t iters = 15u;
};

void print_usage(const char* argv0) {
  std::fprintf(stderr,
               "Usage: %s [options]\n"
               "  --smoke        Fast small-shape preset for CI\n"
               "  --warmup <n>   Warmup iterations per kernel (default: 3, smoke: 1)\n"
               "  --iters <n>    Timed iterations per kernel (default: 15, smoke: 3)\n"
               "  --json         Emit machine-readable JSON report to stdout\n"
               "  --help         Show this help\n",
               argv0);
}

bool parse_args(int argc, char** argv, Options* opt) {
  bool custom_warmup = false;
  bool custom_iters = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      std::exit(0);
    } else if (arg == "--smoke") {
      opt->smoke = true;
    } else if (arg == "--json") {
      opt->json = true;
    } else if (arg == "--warmup" && i + 1 < argc) {
      opt->warmup = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
      custom_warmup = true;
    } else if (arg == "--iters" && i + 1 < argc) {
      opt->iters = std::max<uint32_t>(1u, static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)));
      custom_iters = true;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return false;
    }
  }
  if (opt->smoke) {
    if (!custom_warmup) opt->warmup = 1u;
    if (!custom_iters) opt->iters = 3u;
  }
  return true;
}

struct BenchResult {
  std::string name;
  std::string shape;
  double min_us = 0.0;
  double median_us = 0.0;
  double p95_us = 0.0;
  double throughput = 0.0;
  std::string unit;
  double checksum = 0.0;
};

template <typename Fn>
BenchResult run_bench(const std::string& name,
                      const std::string& shape,
                      uint32_t warmup,
                      uint32_t iters,
                      double work_amount,
                      const std::string& unit,
                      Fn&& fn) {
  double checksum = 0.0;
  for (uint32_t w = 0u; w < warmup; ++w) {
    checksum += fn();
  }
  std::vector<double> samples;
  samples.reserve(iters);
  for (uint32_t it = 0u; it < iters; ++it) {
    const auto t0 = SteadyClock::now();
    checksum += fn();
    const auto t1 = SteadyClock::now();
    samples.push_back(std::max(1e-3, elapsed_us(t0, t1)));
  }
  std::sort(samples.begin(), samples.end());
  const double min_us = samples.front();
  const double median_us = samples[samples.size() / 2u];
  const size_t p95_idx = std::min(samples.size() - 1u, (samples.size() * 95u) / 100u);
  const double p95_us = samples[p95_idx];

  BenchResult res;
  res.name = name;
  res.shape = shape;
  res.min_us = min_us;
  res.median_us = median_us;
  res.p95_us = p95_us;
  res.throughput = (median_us > 0.0) ? (work_amount / (median_us * 1e-6)) : 0.0;
  res.unit = unit;
  res.checksum = checksum;
  return res;
}

std::vector<uint8_t> make_quant_matrix(freetpu_quant_type_t qt, uint32_t N, uint32_t K, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_int_distribution<int> i8_dist(-120, 120);
  const uint32_t qk = freetpu_quant_block_elements(qt);
  const size_t blk_sz = freetpu_quant_block_bytes(qt);
  const uint32_t nb = K / qk;
  std::vector<uint8_t> buf(static_cast<size_t>(N) * nb * blk_sz, 0u);
  const uint16_t dh = encode_f16(0.015625f);
  const uint16_t dmh = encode_f16(0.0078125f);
  for (uint32_t r = 0u; r < N; ++r) {
    for (uint32_t b = 0u; b < nb; ++b) {
      uint8_t* p = buf.data() + (static_cast<size_t>(r) * nb + b) * blk_sz;
      if (qt == FREETPU_QUANT_Q8_0) {
        auto* blk = reinterpret_cast<freetpu_block_q8_0_t*>(p);
        std::memcpy(&blk->d, &dh, 2u);
        for (uint32_t j = 0u; j < 32u; ++j) blk->qs[j] = static_cast<int8_t>(i8_dist(rng));
      } else if (qt == FREETPU_QUANT_Q4_0) {
        auto* blk = reinterpret_cast<freetpu_block_q4_0_t*>(p);
        std::memcpy(&blk->d, &dh, 2u);
        for (uint32_t j = 0u; j < 16u; ++j) blk->qs[j] = static_cast<uint8_t>(byte_dist(rng));
      } else if (qt == FREETPU_QUANT_Q4_K) {
        auto* blk = reinterpret_cast<freetpu_block_q4_k_t*>(p);
        std::memcpy(&blk->d, &dh, 2u);
        std::memcpy(&blk->dmin, &dmh, 2u);
        for (uint32_t j = 0u; j < FREETPU_K_SCALE_SIZE; ++j) blk->scales[j] = static_cast<uint8_t>(byte_dist(rng) & 0x3Fu);
        for (uint32_t j = 0u; j < 128u; ++j) blk->qs[j] = static_cast<uint8_t>(byte_dist(rng));
      } else if (qt == FREETPU_QUANT_Q6_K) {
        auto* blk = reinterpret_cast<freetpu_block_q6_k_t*>(p);
        std::memcpy(&blk->d, &dh, 2u);
        for (uint32_t j = 0u; j < 128u; ++j) blk->ql[j] = static_cast<uint8_t>(byte_dist(rng));
        for (uint32_t j = 0u; j < 64u; ++j) blk->qh[j] = static_cast<uint8_t>(byte_dist(rng));
        for (uint32_t j = 0u; j < 16u; ++j) blk->scales[j] = static_cast<int8_t>(i8_dist(rng));
      } else if (qt == FREETPU_QUANT_IQ4_NL) {
        auto* blk = reinterpret_cast<freetpu_block_iq4_nl_t*>(p);
        std::memcpy(&blk->d, &dh, 2u);
        for (uint32_t j = 0u; j < 16u; ++j) blk->qs[j] = static_cast<uint8_t>(byte_dist(rng));
      } else {
        auto* blk = reinterpret_cast<freetpu_block_iq4_xs_t*>(p);
        std::memcpy(&blk->d, &dh, 2u);
        const uint16_t sh = static_cast<uint16_t>(rng() & 0xFFFFu);
        std::memcpy(&blk->scales_h, &sh, 2u);
        for (uint32_t j = 0u; j < 4u; ++j) blk->scales_l[j] = static_cast<uint8_t>(byte_dist(rng));
        for (uint32_t j = 0u; j < 128u; ++j) blk->qs[j] = static_cast<uint8_t>(byte_dist(rng));
      }
    }
  }
  return buf;
}

class TempInterp {
 public:
  ~TempInterp() {
    if (!path_.empty()) ::unlink(path_.c_str());
  }
  bool create() {
    char tmpl[] = "/tmp/freetpu_bench_interp_XXXXXX";
    int fd = ::mkstemp(tmpl);
    if (fd < 0) return false;
    std::vector<uint8_t> img(65536u, 0x3Cu);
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

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  if (!parse_args(argc, argv, &opt)) return 2;

  const uint32_t dq_rows = opt.smoke ? 64u : 512u;
  const uint32_t dq_k = opt.smoke ? 512u : 2048u;
  const uint32_t pack_k = opt.smoke ? 512u : 1024u;
  const uint32_t pack_n = opt.smoke ? 512u : 1024u;
  const uint32_t gemm_k = opt.smoke ? 256u : 576u;
  const uint32_t gemm_n = opt.smoke ? 256u : 576u;
  const uint32_t prefill_m = opt.smoke ? 8u : 32u;

  std::vector<BenchResult> results;
  bool ok = true;

  // 1. Dequantization throughput (GB/s output F32) across Q8_0, Q4_0, Q4_K, Q6_K, IQ4_NL, IQ4_XS
  std::vector<float> dq_out(dq_k, 0.0f);
  const freetpu_quant_type_t qtypes[] = {
      FREETPU_QUANT_Q8_0, FREETPU_QUANT_Q4_0, FREETPU_QUANT_Q4_K,
      FREETPU_QUANT_Q6_K, FREETPU_QUANT_IQ4_NL, FREETPU_QUANT_IQ4_XS
  };
  for (uint32_t ti = 0u; ti < 6u; ++ti) {
    const freetpu_quant_type_t qt = qtypes[ti];
    const auto mat = make_quant_matrix(qt, dq_rows, dq_k, 100u + ti);
    const size_t row_bytes = static_cast<size_t>(dq_k / freetpu_quant_block_elements(qt)) *
                             freetpu_quant_block_bytes(qt);
    const double out_gb = static_cast<double>(dq_rows) * static_cast<double>(dq_k) * sizeof(float) * 1e-9;
    const std::string shape = std::to_string(dq_rows) + "x" + std::to_string(dq_k);
    results.push_back(run_bench(
        std::string("dequant_") + freetpu_quant_type_name(qt), shape,
        opt.warmup, opt.iters, out_gb, "GB/s", [&]() -> double {
          double acc = 0.0;
          for (uint32_t r = 0u; r < dq_rows; ++r) {
            if (freetpu_quant_dequantize_row_f32(
                    qt, mat.data() + static_cast<size_t>(r) * row_bytes, dq_k, dq_out.data()) != FREETPU_OK) {
              ok = false;
            }
            acc += static_cast<double>(dq_out[r & (dq_k - 1u)]);
          }
          return acc;
        }));
  }

  // 2. Weight requantization (Q8_0 & Q4_0 -> symmetric INT8) and ext[2] packing (INT8 & W8A16)
  {
    std::vector<int8_t> bq(static_cast<size_t>(pack_n) * pack_k, 0);
    std::vector<float> sb(pack_n, 0.0f);
    const double bytes_gb = static_cast<double>(pack_n) * static_cast<double>(pack_k) * 1e-9;
    const std::string shape = std::to_string(pack_n) + "x" + std::to_string(pack_k);

    for (freetpu_quant_type_t qt : {FREETPU_QUANT_Q8_0, FREETPU_QUANT_Q4_0}) {
      const auto mat = make_quant_matrix(qt, pack_n, pack_k, qt == FREETPU_QUANT_Q8_0 ? 201u : 202u);
      results.push_back(run_bench(
          std::string("requant_") + freetpu_quant_type_name(qt), shape,
          opt.warmup, opt.iters, bytes_gb, "GB/s", [&]() -> double {
            ob::quant::requant_rows(qt, mat.data(), pack_k, 0u, pack_n, 0u, pack_k, pack_k,
                                    bq.data(), sb.data(), nullptr, nullptr);
            return static_cast<double>(sb[0]) + static_cast<double>(bq[pack_k - 1u]);
          }));
    }

    const size_t ext2_int8_sz = freetpu_gemm_packed_weight_bytes(pack_k, pack_n);
    std::vector<uint8_t> ext2_int8(ext2_int8_sz, 0u);
    std::vector<int32_t> bias(pack_n, 7);
    results.push_back(run_bench(
        "pack_ext2_int8", shape, opt.warmup, opt.iters,
        static_cast<double>(ext2_int8_sz) * 1e-9, "GB/s", [&]() -> double {
          if (freetpu_gemm_pack_weights_int8(
                  bq.data(), bias.data(), pack_k, pack_n, ext2_int8.data(), ext2_int8.size()) != FREETPU_OK) {
            ok = false;
          }
          return static_cast<double>(ext2_int8[ext2_int8_sz - 1u]);
        }));

    std::vector<uint8_t> ext2_w16(ob::pack_w8a16_ext2_size(pack_n, pack_k), 0u);
    results.push_back(run_bench(
        "pack_ext2_w8a16_f16", shape, opt.warmup, opt.iters,
        static_cast<double>(ext2_w16.size()) * 1e-9, "GB/s", [&]() -> double {
          ob::pack_w8a16_ext2_into(ext2_w16.data(), pack_n, pack_k, bq.data());
          return static_cast<double>(ext2_w16[ext2_w16.size() - 1u]);
        }));
  }

  // 3. End-to-end mock-mode GEMM (Q8_0, Q4_0, W8A16 FP16) + immutable weight-cache hit check
  TempInterp interp;
  if (!interp.create()) {
    std::fprintf(stderr, "Failed to create temporary synthetic interpreter\n");
    return 1;
  }
  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = 1;
  freetpu_context_t* ctx = nullptr;
  if (freetpu_context_create(&cfg, &ctx) != FREETPU_OK ||
      freetpu_gemm_register_builtin_emitter(ctx, interp.path()) != FREETPU_OK) {
    std::fprintf(stderr, "Failed to initialize mock FreeTPU context\n");
    if (ctx) freetpu_context_destroy(ctx);
    return 1;
  }

  std::mt19937 rng(404u);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> a_prefill(static_cast<size_t>(prefill_m) * gemm_k);
  for (float& v : a_prefill) v = nd(rng);
  std::vector<float> c_buf(static_cast<size_t>(prefill_m) * gemm_n, 0.0f);

  uint64_t weight_cache_hits = 0u;
  for (freetpu_quant_type_t qt : {FREETPU_QUANT_Q8_0, FREETPU_QUANT_Q4_0}) {
    const auto w_raw = make_quant_matrix(qt, gemm_n, gemm_k, qt == FREETPU_QUANT_Q8_0 ? 301u : 302u);
    if (freetpu_gemm_register_immutable_weights(ctx, w_raw.data(), w_raw.size(), 1u) != FREETPU_OK) {
      ok = false;
    }
    freetpu_gemm_f32_quant_job_t job{};
    job.b_nk = w_raw.data();
    job.c_mn = c_buf.data();
    job.n_dim = gemm_n;
    job.activation = FREETPU_ACT_NONE;
    freetpu_gemm_f32_quant_job_set_type(&job, qt);

    const double dec_gflops = 2.0 * 1.0 * static_cast<double>(gemm_k) * static_cast<double>(gemm_n) * 1e-9;
    results.push_back(run_bench(
        std::string("mock_gemm_decode_") + freetpu_quant_type_name(qt),
        "1x" + std::to_string(gemm_k) + "x" + std::to_string(gemm_n),
        opt.warmup, opt.iters, dec_gflops, "GFLOP/s", [&]() -> double {
          if (freetpu_gemm_matmul_f32_quant_batch(ctx, a_prefill.data(), 1u, gemm_k, &job, 1u, nullptr) != FREETPU_OK) {
            ok = false;
          }
          return static_cast<double>(c_buf[0]) + static_cast<double>(c_buf[gemm_n - 1u]);
        }));

    const double pre_gflops = 2.0 * static_cast<double>(prefill_m) * static_cast<double>(gemm_k) * static_cast<double>(gemm_n) * 1e-9;
    results.push_back(run_bench(
        std::string("mock_gemm_prefill_") + freetpu_quant_type_name(qt),
        std::to_string(prefill_m) + "x" + std::to_string(gemm_k) + "x" + std::to_string(gemm_n),
        opt.warmup, opt.iters, pre_gflops, "GFLOP/s", [&]() -> double {
          if (freetpu_gemm_matmul_f32_quant_batch(ctx, a_prefill.data(), prefill_m, gemm_k, &job, 1u, nullptr) != FREETPU_OK) {
            ok = false;
          }
          return static_cast<double>(c_buf[0]) + static_cast<double>(c_buf[static_cast<size_t>(prefill_m) * gemm_n - 1u]);
        }));

    (void)freetpu_gemm_unregister_immutable_weights(ctx, w_raw.data(), w_raw.size());
  }

  freetpu_weight_cache_stats_t wc_stats{};
  if (freetpu_context_get_weight_cache_stats(ctx, &wc_stats) == FREETPU_OK) {
    weight_cache_hits = wc_stats.hits;
  } else {
    ok = false;
  }

  // W8A16 (FP16) mock tile (supported 512x512 shape)
  {
    constexpr uint32_t kW16 = 512u;
    std::vector<float> a_w16(kW16);
    for (float& v : a_w16) v = nd(rng);
    std::vector<int8_t> w_w16(static_cast<size_t>(kW16) * kW16, 3);
    std::vector<float> sb_w16(kW16, 0.01f);
    std::vector<float> c_w16(kW16, 0.0f);
    const double gflops = 2.0 * static_cast<double>(kW16) * static_cast<double>(kW16) * 1e-9;
    results.push_back(run_bench(
        "mock_gemm_w8a16_f16", "1x512x512", opt.warmup, opt.iters, gflops, "GFLOP/s", [&]() -> double {
          if (freetpu_gemm_matmul_f32_w8a16_tile(
                  ctx, a_w16.data(), w_w16.data(), sb_w16.data(), kW16, kW16, c_w16.data(), nullptr) != FREETPU_OK) {
            ok = false;
          }
          return static_cast<double>(c_w16[0]) + static_cast<double>(c_w16[kW16 - 1u]);
        }));
  }

  freetpu_context_destroy(ctx);

  for (const BenchResult& r : results) {
    if (!std::isfinite(r.median_us) || r.median_us <= 0.0 ||
        !std::isfinite(r.throughput) || r.throughput <= 0.0 ||
        !std::isfinite(r.checksum)) {
      ok = false;
    }
  }
  if (!opt.smoke && weight_cache_hits == 0u) {
    ok = false;
  }

  if (opt.json) {
    std::printf("{\n");
    std::printf("  \"mode\": \"mock\",\n");
    std::printf("  \"smoke\": %s,\n", opt.smoke ? "true" : "false");
    std::printf("  \"warmup\": %u,\n", opt.warmup);
    std::printf("  \"iters\": %u,\n", opt.iters);
    std::printf("  \"weight_cache_hits\": %llu,\n", static_cast<unsigned long long>(weight_cache_hits));
    std::printf("  \"self_check\": \"%s\",\n", ok ? "PASS" : "FAIL");
    std::printf("  \"benchmarks\": [\n");
    for (size_t i = 0u; i < results.size(); ++i) {
      const BenchResult& r = results[i];
      std::printf("    {\"name\": \"%s\", \"shape\": \"%s\", \"min_us\": %.3f, \"median_us\": %.3f, \"p95_us\": %.3f, \"throughput\": %.3f, \"unit\": \"%s\"}%s\n",
                  r.name.c_str(), r.shape.c_str(), r.min_us, r.median_us, r.p95_us,
                  r.throughput, r.unit.c_str(), (i + 1u < results.size()) ? "," : "");
    }
    std::printf("  ]\n");
    std::printf("}\n");
  } else {
    std::printf("%-26s %-14s %10s %10s %10s %12s\n",
                "benchmark", "shape", "min_us", "median_us", "p95_us", "throughput");
    for (const BenchResult& r : results) {
      std::printf("%-26s %-14s %10.2f %10.2f %10.2f %8.2f %s\n",
                  r.name.c_str(), r.shape.c_str(), r.min_us, r.median_us, r.p95_us,
                  r.throughput, r.unit.c_str());
    }
    std::printf("weight_cache_hits=%llu self_check=%s\n",
                static_cast<unsigned long long>(weight_cache_hits), ok ? "PASS" : "FAIL");
  }

  return ok ? 0 : 1;
}
