// Adversarial hardening tests for libopenbuenos weight-cache cap path.
// Covers: extreme env vars, cap values, churn, shrink, concurrent access,
// oversized tiles, SIZE_MAX/overflow guards. Built standalone with
// ASan+UBSan (and TSan for the concurrency suite) against the host sources.
#include "freetpu.h"
#include "ob_internal.h"
#include "litebuf_vii_wire.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace {

std::atomic<int> g_failures{0};

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "[FAIL] %s:%d: CHECK(%s)\n", __FILE__, __LINE__,   \
                   #cond);                                                     \
      g_failures.fetch_add(1, std::memory_order_relaxed);                      \
    }                                                                          \
  } while (0)

constexpr uint64_t kMiB = 1024ull * 1024ull;
constexpr uint64_t kGiB = 1024ull * kMiB;
#if UINTPTR_MAX == UINT64_MAX
constexpr size_t kLargeHostMem = static_cast<size_t>(16ull * kGiB);
#else
constexpr size_t kLargeHostMem = static_cast<size_t>(3584ull * kMiB);
#endif

struct FixedProbe {
  size_t bytes = 0;
  bool fail = false;
};

bool probe_fn(size_t* out, void* user) {
  auto* p = static_cast<FixedProbe*>(user);
  if (!out || !p || p->fail) return false;
  *out = p->bytes;
  return true;
}

struct CtxGuard {
  ob_context_t* ctx = nullptr;
  ~CtxGuard() {
    if (ctx) ob_context_destroy(ctx);
  }
};

CtxGuard make_ctx(FixedProbe* mem) {
  ob_config_t cfg = ob_config_default();
  cfg.mock_mode = 1;
  ob_context_t* raw = nullptr;
  if (ob_context_create(&cfg, &raw) != OB_OK) return CtxGuard{};
  if (mem) {
    raw->mem_probe.fn = probe_fn;
    raw->mem_probe.user = mem;
  }
  return CtxGuard{raw};
}

void unset_cache_env() {
  ::unsetenv("FREETPU_WEIGHT_CACHE_MB");
  ::unsetenv("FREETPU_CACHE_CAP");
  ::unsetenv("FREETPU_WEIGHT_CACHE_ENTRIES");
  ::unsetenv("OPENBUENOS_WEIGHT_CACHE_MB");
  ::unsetenv("OPENBUENOS_CACHE_CAP");
  ::unsetenv("OPENBUENOS_WEIGHT_CACHE_ENTRIES");
}

void test_env_extremes() {
  unset_cache_env();
  FixedProbe mem;
  mem.bytes = kLargeHostMem;
  auto g = make_ctx(&mem);
  CHECK(g.ctx != nullptr);

  // OPENBUENOS_WEIGHT_CACHE_MB hostile values.
  const char* bad_mb[] = {"", "abc", "-16", "-8192", "0", "16.5", "100abc",
                          "0x40", "1e3", "  -5", "\n-16", "\v-16", "+", "++16", "+ 16", "+-16"};
  for (const char* v : bad_mb) {
    ::setenv("OPENBUENOS_WEIGHT_CACHE_MB", v, 1);
    // All must be ignored -> auto 1536 MiB at >= 4 GiB / 3.5 GiB.
    CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 1536ull * kMiB);
  }
  ::setenv("OPENBUENOS_WEIGHT_CACHE_MB", "1", 1);
  CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 16ull * kMiB);
  ::setenv("OPENBUENOS_WEIGHT_CACHE_MB", "15", 1);
  CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 16ull * kMiB);
  ::setenv("OPENBUENOS_WEIGHT_CACHE_MB", "+64", 1);
  CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 64ull * kMiB);
  if (sizeof(size_t) >= 8u) {
    ::setenv("OPENBUENOS_WEIGHT_CACHE_MB", "8193", 1);
    CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 8192ull * kMiB);
    ::setenv("OPENBUENOS_WEIGHT_CACHE_MB", "99999999999999999999999999", 1);
    CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 8192ull * kMiB);
  }
  ::setenv("OPENBUENOS_WEIGHT_CACHE_MB", "  100  ", 1);
  CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 100ull * kMiB);
  ::unsetenv("OPENBUENOS_WEIGHT_CACHE_MB");

  // OPENBUENOS_CACHE_CAP hostile & signed-positive values.
  const char* small_cap[] = {"0", "1", "1048576", "+64", "-5", "-1048577", "\n-2000000", "nope", ""};
  for (const char* v : small_cap) {
    ::setenv("OPENBUENOS_CACHE_CAP", v, 1);
    CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 1536ull * kMiB);
  }
  ::setenv("OPENBUENOS_CACHE_CAP", "1048577", 1);
  CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 1048577ull);
  ::setenv("OPENBUENOS_CACHE_CAP", "+2147483648", 1);
  if (sizeof(size_t) >= 8u) {
    CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 2ull * kGiB);
  } else {
    CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 2048ull * kMiB);
  }
  ::setenv("OPENBUENOS_WEIGHT_CACHE_ENTRIES", "+64", 1);
  g.ctx->weight_cache_max_entries = 0u;
  (void)ob::weight_cache_sim_access(g.ctx, 9999u, 1ull * kMiB, nullptr);
  CHECK(g.ctx->weight_cache_max_entries == 64u);
  ::unsetenv("OPENBUENOS_WEIGHT_CACHE_ENTRIES");
  if (sizeof(size_t) >= 8u) {
    ::setenv("OPENBUENOS_CACHE_CAP", "9223372036854775807", 1);
    CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 8192ull * kMiB);
    ::setenv("OPENBUENOS_CACHE_CAP", "18446744073709551615", 1);
    CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 8192ull * kMiB);
  }
  ::setenv("OPENBUENOS_CACHE_CAP", "1610612736", 1);
  CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 1536ull * kMiB);
  ::unsetenv("OPENBUENOS_CACHE_CAP");

  // Canonical FREETPU_* overrides: hostile values, >= 1.5 GiB support, entry cap, and precedence.
  for (const char* v : bad_mb) {
    ::setenv("FREETPU_WEIGHT_CACHE_MB", v, 1);
    CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 1536ull * kMiB);
  }
  ::unsetenv("FREETPU_WEIGHT_CACHE_MB");
  for (const char* v : small_cap) {
    ::setenv("FREETPU_CACHE_CAP", v, 1);
    CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 1536ull * kMiB);
  }
  ::setenv("FREETPU_CACHE_CAP", "1610612736", 1);  // 1.5 GiB
  CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 1536ull * kMiB);
  ::setenv("FREETPU_CACHE_CAP", "2147483648", 1);  // 2 GiB
  if (sizeof(size_t) >= 8u) {
    CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 2ull * kGiB);
  }
  // Canonical FREETPU_CACHE_CAP beats legacy OPENBUENOS_WEIGHT_CACHE_MB and OPENBUENOS_CACHE_CAP.
  ::setenv("OPENBUENOS_WEIGHT_CACHE_MB", "512", 1);
  ::setenv("OPENBUENOS_CACHE_CAP", "1073741824", 1);
  if (sizeof(size_t) >= 8u) {
    CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 2ull * kGiB);
  }
  // Canonical FREETPU_WEIGHT_CACHE_MB beats FREETPU_CACHE_CAP and all legacy/API caps.
  ::setenv("FREETPU_WEIGHT_CACHE_MB", "1700", 1);
  CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 1700ull * kMiB);
  // Cross-unit canonical alias precedence: valid canonical graph-entry count
  // (<= 1048576) must NOT fall through to a legacy OPENBUENOS_CACHE_CAP byte cap.
  unset_cache_env();
  ::setenv("FREETPU_CACHE_CAP", "4096", 1);
  ::setenv("OPENBUENOS_CACHE_CAP", "939524096", 1);  // 896 MiB legacy byte cap
  CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 1536ull * kMiB);
  unset_cache_env();

  // Canonical FREETPU_WEIGHT_CACHE_ENTRIES beats OPENBUENOS_WEIGHT_CACHE_ENTRIES,
  // and respects low-FD ceiling when device RLIMIT_NOFILE narrowed default_max_entries.
  ::setenv("OPENBUENOS_WEIGHT_CACHE_ENTRIES", "128", 1);
  ::setenv("FREETPU_WEIGHT_CACHE_ENTRIES", "256", 1);
  g.ctx->weight_cache_max_entries = 0u;
  (void)ob::weight_cache_sim_access(g.ctx, 9998u, 1ull * kMiB, nullptr);
  CHECK(g.ctx->weight_cache_max_entries == 256u);
  const size_t saved_default_entries = g.ctx->weight_cache_default_max_entries;
  g.ctx->weight_cache_default_max_entries = 256u;
  ::setenv("FREETPU_WEIGHT_CACHE_ENTRIES", "4096", 1);
  g.ctx->weight_cache_max_entries = 0u;
  (void)ob::weight_cache_sim_access(g.ctx, 9997u, 1ull * kMiB, nullptr);
  CHECK(g.ctx->weight_cache_max_entries == 256u);
  g.ctx->weight_cache_default_max_entries = saved_default_entries;
  g.ctx->weight_cache_max_entries = 0u;
  unset_cache_env();

  // Precedence: legacy MB env beats legacy CACHE_CAP env beats API cap.
  ::setenv("OPENBUENOS_CACHE_CAP", "2147483648", 1);
  CHECK(freetpu_context_set_weight_cache_cap(g.ctx, 1024ull * kMiB) == OB_OK);
  CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 2ull * kGiB);
  ::setenv("OPENBUENOS_WEIGHT_CACHE_MB", "1600", 1);
  CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 1600ull * kMiB);
  ::unsetenv("OPENBUENOS_WEIGHT_CACHE_MB");
  ::unsetenv("OPENBUENOS_CACHE_CAP");
  CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 1024ull * kMiB);
  // Canonical API alias telemetry check.
#if !defined(FREETPU_HAS_WEIGHT_CACHE_STATS) || !FREETPU_HAS_WEIGHT_CACHE_STATS
#error "FREETPU_HAS_WEIGHT_CACHE_STATS must be defined and non-zero"
#endif
  freetpu_weight_cache_stats_t ft_stats{};
  CHECK(freetpu_context_get_weight_cache_stats(g.ctx, &ft_stats) == OB_OK);
  CHECK(ft_stats.budget_bytes == 1024ull * kMiB);
  // API caps 0 / 1 / UINT64_MAX.
  CHECK(ob_context_set_weight_cache_cap(g.ctx, 0u) == OB_OK);
  CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 1536ull * kMiB);
  CHECK(ob_context_set_weight_cache_cap(g.ctx, 1u) == OB_OK);
  CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 1ull * kMiB);
#if UINTPTR_MAX == UINT64_MAX
  CHECK(ob_context_set_weight_cache_cap(g.ctx,
                                        std::numeric_limits<uint64_t>::max()) == OB_OK);
  CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 8192ull * kMiB);
  // >4 GiB API cap with headroom clamp.
  mem.bytes = static_cast<size_t>(4ull * kGiB);
  CHECK(ob_context_set_weight_cache_cap(g.ctx, 8ull * kGiB) == OB_OK);
  CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 4ull * kGiB - 512ull * kMiB);
#endif
  unset_cache_env();
}

void test_mem_tiers() {
  unset_cache_env();
  FixedProbe mem;
  auto g = make_ctx(&mem);
  CHECK(g.ctx != nullptr);
  const struct {
    uint64_t avail;
    uint64_t cap;
  } tiers[] = {{0, 1ull * kMiB},
               {1ull * kMiB, 1ull * kMiB},
               {640ull * kMiB, (640ull * kMiB) / 3u},
               {641ull * kMiB, (641ull * kMiB) / 3u},
               {2ull * kGiB, 1ull * kGiB},
#if UINTPTR_MAX == UINT64_MAX
               {4ull * kGiB, 1536ull * kMiB},
               {16ull * kGiB, 1536ull * kMiB},
               {64ull * kGiB, 1536ull * kMiB}
#else
               {3584ull * kMiB, 1536ull * kMiB}
#endif
  };
  for (size_t i = 0; i < sizeof(tiers) / sizeof(tiers[0]); ++i) {
    if (tiers[i].avail > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) continue;
    mem.bytes = static_cast<size_t>(tiers[i].avail);
    CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == tiers[i].cap);
    CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) <=
          tiers[i].avail || tiers[i].cap == 1ull * kMiB);
  }
  // Probe failure with no sample falls back to mock default.
  mem.fail = true;
  mem.bytes = 0u;
  CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 256ull * kMiB);
  CHECK(ob_context_set_weight_cache_cap(g.ctx, 1792ull * kMiB) == OB_OK);
  CHECK(ob::compute_weight_cache_budget_bytes(g.ctx) == 1792ull * kMiB);
  CHECK(ob_context_set_weight_cache_cap(g.ctx, 0u) == OB_OK);
  unset_cache_env();
}

void test_churn_shrink_oversize() {
  unset_cache_env();
  // Churn: 200k random-ish insert/evict ops with shrinking budget.
  FixedProbe mem;
  mem.bytes = kLargeHostMem;
  auto g = make_ctx(&mem);
  CHECK(g.ctx != nullptr);
  uint64_t calls = 0;
  for (uint32_t i = 0; i < 200000u; ++i) {
    if (i == 100000u) {
      // Shrink budget mid-stream: resident tiles become oversized.
      CHECK(ob_context_set_weight_cache_cap(g.ctx, 32ull * kMiB) == OB_OK);
      mem.fail = true;  // keep explicit API cap exact
    }
    const size_t tile_bytes =
        static_cast<size_t>(1ull + (i * 2654435761u % 4096u)) * 1024u;
    bool hit = true;
    ob::weight_cache_sim_access(g.ctx, i % 50000u, tile_bytes, &hit);
    ++calls;
    if ((i & 0xFFFFu) == 0u) {
      ob_weight_cache_stats_t s{};
      CHECK(ob_context_get_weight_cache_stats(g.ctx, &s) == OB_OK);
      CHECK(s.bytes_resident <= s.budget_bytes);
      CHECK(s.bytes_resident == g.ctx->weight_cache_bytes);
      CHECK(g.ctx->weight_cache_map.size() <= 16384u);
    }
  }
  ob_weight_cache_stats_t s{};
  CHECK(ob_context_get_weight_cache_stats(g.ctx, &s) == OB_OK);
  CHECK(s.hits + s.misses == calls);
  CHECK(s.bytes_resident <= s.budget_bytes);
  CHECK(s.entries == g.ctx->weight_cache_map.size());

  // Oversized single tile: must not be resident, must not corrupt accounting.
  FixedProbe mem2;
  mem2.bytes = kLargeHostMem;
  auto g2 = make_ctx(&mem2);
  CHECK(ob_context_set_weight_cache_cap(g2.ctx, 64ull * kMiB) == OB_OK);
  mem2.fail = true;
  bool hit = true;
  CHECK(!ob::weight_cache_sim_access(g2.ctx, 999u, 128ull * kMiB, &hit));
  CHECK(!hit);
  ob_weight_cache_stats_t s2{};
  CHECK(ob_context_get_weight_cache_stats(g2.ctx, &s2) == OB_OK);
  CHECK(s2.bytes_resident == 0u);
  // SIZE_MAX tile: saturating adds must reject without wrapping accounting.
  CHECK(!ob::weight_cache_sim_access(g2.ctx, 1000u,
                                     std::numeric_limits<size_t>::max(), &hit));
  CHECK(!hit);
  CHECK(ob_context_get_weight_cache_stats(g2.ctx, &s2) == OB_OK);
  CHECK(s2.bytes_resident == 0u);
  // Idle cap shrink must trim residency immediately below the new budget.
  CHECK(ob_context_set_weight_cache_cap(g2.ctx, 16ull * kMiB) == OB_OK);
  CHECK(ob::weight_cache_sim_access(g2.ctx, 1001u, 8ull * kMiB, &hit));
  CHECK(!hit);
  CHECK(ob::weight_cache_sim_access(g2.ctx, 1002u, 8ull * kMiB, &hit));
  CHECK(!hit);
  CHECK(ob_context_get_weight_cache_stats(g2.ctx, &s2) == OB_OK);
  CHECK(s2.bytes_resident == 16ull * kMiB);
  CHECK(ob_context_set_weight_cache_cap(g2.ctx, 8ull * kMiB) == OB_OK);
  CHECK(ob_context_get_weight_cache_stats(g2.ctx, &s2) == OB_OK);
  CHECK(s2.bytes_resident <= s2.budget_bytes);
  CHECK(s2.bytes_resident == 8ull * kMiB);

  // Shrink below remaining tile via mem_probe: find self-evicts and the
  // host helper must reclaim the orphan (no leak, miss reported).
  CHECK(ob_context_set_weight_cache_cap(g2.ctx, 0u) == OB_OK);
  mem2.fail = false;
  mem2.bytes = static_cast<size_t>(3ull * kMiB);  // auto cap = 1 MiB
  CHECK(!ob::weight_cache_sim_access(g2.ctx, 1002u, 8ull * kMiB, &hit));
  CHECK(!hit);
  CHECK(ob_context_get_weight_cache_stats(g2.ctx, &s2) == OB_OK);
  CHECK(s2.bytes_resident == 0u);
  // SIZE_MAX tile with pinned non-empty residency and huge cap: must reject without wrapping.
  mem2.fail = true;
  CHECK(ob_context_set_weight_cache_cap(g2.ctx, std::numeric_limits<uint64_t>::max()) == OB_OK);
  CHECK(ob::weight_cache_sim_access(g2.ctx, 1003u, 1ull * kMiB, &hit));
  g2.ctx->weight_cache_lru.front()->in_use = 1u;
  CHECK(!ob::weight_cache_sim_access(g2.ctx, 1004u,
                                     std::numeric_limits<size_t>::max(), &hit));
  CHECK(!hit);
  CHECK(ob_context_get_weight_cache_stats(g2.ctx, &s2) == OB_OK);
  CHECK(s2.bytes_resident == 1ull * kMiB);
  g2.ctx->weight_cache_lru.front()->in_use = 0u;
  CHECK(ob_context_set_weight_cache_cap(g2.ctx, 1ull * kMiB) == OB_OK);
  // Zero-byte access rejected.
  CHECK(!ob::weight_cache_sim_access(g2.ctx, 1002u, 0u, &hit));
  // Null-arg stats rejected.
  CHECK(ob_context_get_weight_cache_stats(nullptr, nullptr) == OB_ERR_INVALID_ARG);
  CHECK(ob_context_get_weight_cache_stats(g2.ctx, nullptr) == OB_ERR_INVALID_ARG);
  CHECK(ob_context_set_weight_cache_cap(nullptr, 1u) == OB_ERR_INVALID_ARG);
  unset_cache_env();
}

void test_concurrent() {
  unset_cache_env();
  FixedProbe mem;
  mem.bytes = kLargeHostMem;
  auto g = make_ctx(&mem);
  CHECK(g.ctx != nullptr);
  constexpr int kThreads = 8;
  constexpr int kIters = 20000;
  std::atomic<uint64_t> calls{0};
  std::atomic<bool> stop_caps{false};
  std::vector<std::thread> ts;
  for (int t = 0; t < kThreads; ++t) {
    ts.emplace_back([&] {
      for (int i = 0; i < kIters; ++i) {
        bool hit = false;
        // 1500 * 256 KiB = 375 MiB working set exceeds both 128 MiB and 256 MiB churn caps.
        ob::weight_cache_sim_access(g.ctx, static_cast<uint64_t>(i % 1500),
                                    static_cast<size_t>(256u * 1024u), &hit);
        calls.fetch_add(1u, std::memory_order_relaxed);
        ob_weight_cache_stats_t s{};
        ob_context_get_weight_cache_stats(g.ctx, &s);
        ob_profile_stats_t p{};
        ob_context_get_profile(g.ctx, &p);
        CHECK(s.bytes_resident <= s.budget_bytes);
      }
    });
  }
  std::thread cap_churn([&] {
    uint64_t v = 128ull * kMiB;
    while (!stop_caps.load(std::memory_order_relaxed)) {
      ob_context_set_weight_cache_cap(g.ctx, v);
      v = v > 128ull * kMiB ? 128ull * kMiB : 256ull * kMiB;
    }
  });
  for (auto& th : ts) th.join();
  stop_caps.store(true);
  cap_churn.join();
  ob_weight_cache_stats_t s{};
  CHECK(ob_context_get_weight_cache_stats(g.ctx, &s) == OB_OK);
  CHECK(s.evictions > 0u);
  CHECK(s.bytes_resident <= s.budget_bytes);
  CHECK(s.hits + s.misses >= calls.load());
  unset_cache_env();
}

}  // namespace

int main() {
  unset_cache_env();
  test_env_extremes();
  test_mem_tiers();
  test_churn_shrink_oversize();
  test_concurrent();
  const int fails = g_failures.load(std::memory_order_relaxed);
  if (fails == 0) {
    std::printf("[PASS] adversarial weight-cache hardening suite\n");
    return 0;
  }
  std::fprintf(stderr, "ADVERSARIAL SUITE FAILED (%d failures)\n", fails);
  return 1;
}
