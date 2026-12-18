// SPDX-License-Identifier: Apache-2.0
// Live only: every dispatch must produce a new VII completion and match FP64.
#include "freetpu.h"

#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {
#define REQUIRE(expr) do { if (!(expr)) { \
  std::fprintf(stderr, "oracle failure at line %d: %s\n", __LINE__, #expr); \
  return false; \
} } while (0)

constexpr unsigned kPasses = 100;
constexpr size_t kBytes = 2048 * sizeof(float);

struct Mapping {
  freetpu_context_t* ctx;
  int fd = -1;
  void* data = MAP_FAILED;
  uint64_t iova = 0;

  bool init() {
    int heap = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
    REQUIRE(heap >= 0);
    dma_heap_allocation_data alloc{};
    alloc.len = kBytes;
    alloc.fd_flags = O_RDWR | O_CLOEXEC;
    int rc = ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &alloc);
    close(heap);
    REQUIRE(rc == 0);
    fd = static_cast<int>(alloc.fd);
    data = mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    REQUIRE(data != MAP_FAILED);
    REQUIRE(freetpu_dmabuf_map(ctx, fd, 0, kBytes, FREETPU_BUF_BIDIRECTIONAL, &iova) == FREETPU_OK);
    return iova != 0;
  }

  bool transfer(std::vector<float>& v, bool write) {
    const size_t bytes = v.size() * sizeof(float);
    REQUIRE(bytes <= kBytes);
    dma_buf_sync sync{};
    sync.flags = DMA_BUF_SYNC_START | (write ? DMA_BUF_SYNC_WRITE : DMA_BUF_SYNC_READ);
    REQUIRE(ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) == 0);
    if (write) std::memcpy(data, v.data(), bytes);
    else std::memcpy(v.data(), data, bytes);
    sync.flags |= DMA_BUF_SYNC_END;
    REQUIRE(ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) == 0);
    return true;
  }

  bool unmap() {
    const auto status = freetpu_dmabuf_unmap(ctx, iova);
    iova = 0;
    return status == FREETPU_OK;
  }
  ~Mapping() {
    if (iova) unmap();
    if (data != MAP_FAILED) munmap(data, kBytes);
    if (fd >= 0) close(fd);
  }
};

struct Counters {
  uint64_t calls = 0, hw = 0, seq = 0;

  bool check(freetpu_context_t* ctx, const freetpu_invoke_stats_t& s, bool hit) {
    REQUIRE((s.flags & (FREETPU_STAT_FLAG_MOCK | FREETPU_STAT_FLAG_CPU_FALLBACK)) == 0);
    REQUIRE((s.flags & FREETPU_STAT_FLAG_EMITTER_USED) != 0);
    REQUIRE(((s.flags & FREETPU_STAT_FLAG_CACHE_HIT) != 0) == hit && s.cache_hits == unsigned(hit));
    REQUIRE(s.tiles_dispatched == 1 && s.vii_resp_code == 0 && s.hw_execution_us > 0);
    REQUIRE(s.wall_time_us > 0 && (calls == 0 || s.seq > seq));
    seq = s.seq;
    ++calls;
    hw += s.hw_execution_us;
    freetpu_profile_stats_t p{};
    REQUIRE(freetpu_context_get_profile(ctx, &p) == FREETPU_OK);
    REQUIRE(p.calls == calls && p.tiles_dispatched == calls && p.hw_us == hw);
    return true;
  }
};

struct Results {
  std::vector<double> hw, wall, gops;
  double worst_abs = 0, worst_rel = 0;

  bool check(const std::vector<float>& out, const std::vector<double>& ref, bool exact) {
    double err2 = 0, norm2 = 0;
    for (size_t i = 0; i < out.size(); ++i) {
      REQUIRE(std::isfinite(out[i]));
      const double delta = out[i] - ref[i];
      worst_abs = std::max(worst_abs, std::abs(delta));
      err2 += delta * delta;
      norm2 += ref[i] * ref[i];
    }
    REQUIRE(norm2 > 0);
    const double rel = std::sqrt(err2 / norm2);
    worst_rel = std::max(worst_rel, rel);
    REQUIRE(exact ? err2 == 0 : rel < 5e-4);
    return true;
  }

  void add(const freetpu_invoke_stats_t& s, unsigned k, unsigned n) {
    hw.push_back(s.hw_execution_us);
    wall.push_back(s.wall_time_us);
    gops.push_back(2.0 * k * n / (1000.0 * s.hw_execution_us));
  }

  void report() {
    // Nearest rank for exactly 100 warm samples, sorted independently.
    for (auto* series : {&hw, &wall, &gops}) {
      std::sort(series->begin(), series->end());
      const auto& v = *series;
      std::printf(" %.3f/%.3f/%.3f/%.3f", v.front(), v[49], v[94], v.back());
    }
    std::printf(" max_abs=%.9g max_relL2=%.9g\n", worst_abs, worst_rel);
  }
};

bool run(freetpu_context_t* ctx, const char* interp) {
  freetpu_device_info_t info{};
  info.struct_size = sizeof(info);
  REQUIRE(freetpu_query_device_info(ctx, &info) == FREETPU_OK);
  REQUIRE(info.target == FREETPU_TARGET_MALIBU && std::strcmp(info.tpu_codename, "santafe") == 0);
  REQUIRE((info.caps_flags & FREETPU_CAP_MOCK) == 0 && (info.caps_flags & FREETPU_CAP_EDGETPU_SOC));
  REQUIRE(freetpu_context_set_profile(ctx, 1) == FREETPU_OK);
  Mapping in{ctx}, out{ctx};
  REQUIRE(in.init() && out.init() && in.iova != out.iova);

  // Seed nonzero credit before each rejected call to catch stale caller stats.
  std::vector<int8_t> dummy(512 * 512, 1);
  auto rejects = [&](uint64_t dst, size_t bytes, unsigned k, freetpu_status_t expected) {
    freetpu_invoke_stats_t s{};
    s.hw_execution_us = s.tiles_dispatched = s.cache_hits = s.flags = 1;
    REQUIRE(freetpu_gemm_matmul_f32_w8a16_dmabuf(ctx, in.iova, bytes, dummy.data(), k, 512,
                                                 dst, kBytes, &s) == expected);
    REQUIRE(!s.hw_execution_us && !s.tiles_dispatched && !s.cache_hits && !s.flags);
    freetpu_profile_stats_t p{};
    REQUIRE(freetpu_context_get_profile(ctx, &p) == FREETPU_OK);
    return !p.calls && !p.tiles_dispatched && !p.hw_us;
  };
  REQUIRE(rejects(out.iova, kBytes, 512, FREETPU_ERR_UNSUPPORTED)); // no emitter
  REQUIRE(freetpu_gemm_register_builtin_emitter(ctx, interp) == FREETPU_OK);
  REQUIRE(rejects(in.iova, kBytes, 512, FREETPU_ERR_INVALID_ARG));
  REQUIRE(rejects(out.iova, 2047, 512, FREETPU_ERR_INVALID_ARG));
  REQUIRE(rejects(out.iova, kBytes + 1, 512, FREETPU_ERR_INVALID_ARG));
  REQUIRE(rejects(out.iova, kBytes, 256, FREETPU_ERR_UNSUPPORTED));
  REQUIRE(rejects(out.iova + 1, kBytes, 512, FREETPU_ERR_NOT_FOUND));
  std::printf("%s/%s controls=6/6; min/p50/p95/max: hw_us wall_us GOPS\n",
              info.target_name, info.tpu_codename);

  Counters counters;
  std::mt19937 rng(8401);
  struct Shape { unsigned k, n; bool exact; };
  const Shape shapes[] = {{512, 512, true}, {1536, 2048, false}, {2048, 2048, false}};
  for (const auto& shape : shapes) {
    const unsigned k = shape.k, n = shape.n;
    std::vector<int8_t> weights(k * n);
    for (auto& w : weights) w = static_cast<int>(rng() % 255) - 127;
    std::vector<float> a(k), scales(n, 1.0f), y(n);
    std::vector<double> ref(n);
    Results results[2];
    for (unsigned pass = 0; pass <= kPasses; ++pass) {
      // Fresh row per pair. At K=512 the dyadic dot is exactly representable
      // even in the worst case (512 * 63 * 127 < 2^24 before division).
      for (auto& x : a) x = shape.exact ? (static_cast<int>(rng() % 127) - 63) / 32.0f
                                       : (static_cast<int>(rng() % 65535) - 32767) / 32768.0f;
      for (unsigned j = 0; j < n; ++j) {
        double dot = 0;
        for (unsigned i = 0; i < k; ++i) dot += double(a[i]) * weights[j * k + i];
        ref[j] = dot;
      }
      for (int dma : {0, 1}) {
        std::fill(y.begin(), y.end(), std::numeric_limits<float>::quiet_NaN());
        freetpu_invoke_stats_t s{};
        freetpu_status_t status;
        if (dma) {
          REQUIRE(in.transfer(a, true) && out.transfer(y, true));
          status = freetpu_gemm_matmul_f32_w8a16_dmabuf(ctx, in.iova, k * sizeof(float), weights.data(),
                                                        k, n, out.iova, n * sizeof(float), &s);
          REQUIRE(status == FREETPU_OK && out.transfer(y, false));
        } else {
          status = freetpu_gemm_matmul_f32_w8a16_tile(ctx, a.data(), weights.data(), scales.data(),
                                                      k, n, y.data(), &s);
          REQUIRE(status == FREETPU_OK);
        }
        if (!counters.check(ctx, s, pass != 0 || dma) || !results[dma].check(y, ref, shape.exact)) {
          std::fprintf(stderr, "K=%u N=%u pass=%u dma=%d flags=%x seq=%llu hw=%llu\n", k, n, pass,
                       dma, s.flags, (unsigned long long)s.seq, (unsigned long long)s.hw_execution_us);
          return false;
        }
        if (pass) results[dma].add(s, k, n);
      }
    }
    for (int dma : {0, 1}) {
      std::printf("1x%ux%u %s %zu/%u", k, n, dma ? "dmabuf" : "tile", results[dma].hw.size(), kPasses);
      results[dma].report();
    }
  }
  REQUIRE(in.unmap() && out.unmap());
  std::printf("PASS calls=tiles=%llu hw_us=%llu\n", (unsigned long long)counters.calls,
              (unsigned long long)counters.hw);
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 || std::getenv("FREETPU_TARGET")) {
    std::fprintf(stderr, "usage: malibu_w8a16_oracle <interpreter> (unset FREETPU_TARGET)\n");
    return 2;
  }
  freetpu_context_t* ctx = nullptr;
  auto cfg = freetpu_config_default();
  cfg.mock_mode = 0;
  const auto status = freetpu_context_create(&cfg, &ctx);
  if (status != FREETPU_OK) {
    std::fprintf(stderr, "context: %s\n", freetpu_status_string(status));
    return 1;
  }
  const bool ok = run(ctx, argv[1]);
  if (!ok) std::fprintf(stderr, "last runtime diagnostic: %s\n", freetpu_context_last_error(ctx));
  freetpu_context_destroy(ctx);
  return ok ? 0 : 1;
}
