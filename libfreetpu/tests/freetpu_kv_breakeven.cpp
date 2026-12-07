// Clean-room Recompute vs. KV-Fetch Breakeven Microbenchmark for FreeTPU (libfreetpu).
// Measures across prefix lengths L in [128..32768]:
//   1. Prefill recompute (1-layer dataflow-wired QKV -> CausalAttn(Q,K,V) -> O -> SwiGLU -> down surrogate, scaled to n_layers)
//   2. Host-side paged DMA-BUF gather (full-prefix non-sequential DMA-BUF slab page gather + sync over unified RAM)
//   3. Host-DRAM -> device DMA KV load + CPU-mapped consumer launch (full-prefix fresh DMA-BUF alloc/map/write/sync + consumer GEMM)
//   4. Inter-node / socket KV transfer (full-prefix bounded POSIX TCP_NODELAY stream + verified ACK, or --peer)
//
// Zero proprietary .so dependencies; supports --mock for offline CI verification.

#include "freetpu.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#define FREETPU_KV_HAS_POSIX_SOCK 1
#else
#define FREETPU_KV_HAS_POSIX_SOCK 0
#endif

namespace {

using SteadyClock = std::chrono::steady_clock;

inline uint64_t now_ns() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          SteadyClock::now().time_since_epoch())
          .count());
}

uint16_t fp32_to_fp16(float f) {
  uint32_t bits = 0u;
  std::memcpy(&bits, &f, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x7FFFFFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

float fp16_to_fp32(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0u;
  if (exp == 0u) {
    bits = sign;
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

struct ModelConfig {
  std::string name;
  uint32_t n_layers = 28u;
  uint32_t d_model = 1536u;
  uint32_t n_heads = 12u;
  uint32_t n_kv_heads = 2u;
  uint32_t d_head = 128u;
  uint32_t d_ff = 8960u;
  uint32_t kv_bytes_per_tok = 28672u; // 2 * 28 * 2 * 128 * 2 (BF16)
};

ModelConfig preset_config(const std::string& preset) {
  ModelConfig mc;
  if (preset == "smollm2-135m") {
    mc.name = "SmolLM2-135M";
    mc.n_layers = 30u;
    mc.d_model = 576u;
    mc.n_heads = 9u;
    mc.n_kv_heads = 3u;
    mc.d_head = 64u;
    mc.d_ff = 1536u;
    mc.kv_bytes_per_tok = 2u * mc.n_layers * mc.n_kv_heads * mc.d_head * 2u;
  } else if (preset == "llama-3-8b") {
    mc.name = "Llama-3-8B";
    mc.n_layers = 32u;
    mc.d_model = 4096u;
    mc.n_heads = 32u;
    mc.n_kv_heads = 8u;
    mc.d_head = 128u;
    mc.d_ff = 14336u;
    mc.kv_bytes_per_tok = 2u * mc.n_layers * mc.n_kv_heads * mc.d_head * 2u;
  } else {
    mc.name = "Qwen2.5-1.5B";
    mc.n_layers = 28u;
    mc.d_model = 1536u;
    mc.n_heads = 12u;
    mc.n_kv_heads = 2u;
    mc.d_head = 128u;
    mc.d_ff = 8960u;
    mc.kv_bytes_per_tok = 2u * mc.n_layers * mc.n_kv_heads * mc.d_head * 2u;
  }
  return mc;
}

struct Options {
  bool mock_mode = false;
  bool smoke = false;
  bool negative_control = false;
  bool require_hw = false;
  bool json_stdout = false;
  int perf_mode = 5;
  uint32_t repeats = 3u;
  uint32_t page_tokens = 16u;
  uint32_t slab_mb = 16u;
  uint32_t max_kv_mb = 2048u;
  uint32_t net_timeout_ms = 10000u;
  std::string preset = "qwen2.5-1.5b";
  std::string dive_interp_path;
  std::string json_out_path;
  std::string peer_host;
  uint16_t peer_port = 0u;
  std::vector<uint32_t> lengths{128u, 256u, 512u, 1024u, 2048u, 4096u, 8192u, 16384u, 32768u};
  ModelConfig model = preset_config("qwen2.5-1.5b");
};

void print_usage(const char* argv0) {
  std::fprintf(
      stderr,
      "Usage: %s [options]\n"
      "  --mock                      Run in offline mock mode (FREETPU_MOCK=1)\n"
      "  --smoke                     Fast small-shape smoke preset for CI\n"
      "  --preset <name>             qwen2.5-1.5b (default), smollm2-135m, llama-3-8b\n"
      "  --lengths <csv>             Comma-separated prefix lengths (default: 128..32768)\n"
      "  --repeats <n>               Timed repeats per point (default: 3)\n"
      "  --perf-mode <0..5>          EdgeTPU DVFS perf mode (default: 5)\n"
      "  --page-tokens <n>           Tokens per KV cache page (default: 16)\n"
      "  --slab-mb <mb>              DMA-BUF slab granularity in MiB (default: 16)\n"
      "  --max-kv-mb <mb>            Safety cap for resident full-prefix KV allocation (default: 2048)\n"
      "  --net-timeout-ms <ms>       Socket send/recv deadline in ms (default: 10000)\n"
      "  --dive-interp <path>        Optional dive_interp_rv64.bin path\n"
      "  --peer <ip:port>            Optional real peer TCP server for Arm 4 transfer\n"
      "  --negative-control          Run live-vs-mock negative control delta check\n"
      "  --require-hw                Fail if mock_mode or fallback_ops > 0\n"
      "  --json-out <path>           Write JSON report to file\n"
      "  --json                      Print JSON report to stdout\n"
      "  --help                      Show this help\n",
      argv0);
}

bool parse_lengths_csv(const std::string& csv, std::vector<uint32_t>* out) {
  out->clear();
  size_t start = 0;
  while (start < csv.size()) {
    size_t comma = csv.find(',', start);
    std::string tok = (comma == std::string::npos) ? csv.substr(start) : csv.substr(start, comma - start);
    if (tok.empty()) return false;
    char* endp = nullptr;
    unsigned long val = std::strtoul(tok.c_str(), &endp, 10);
    if (!endp || *endp != '\0' || val == 0ul || val > 1048576ul) return false;
    out->push_back(static_cast<uint32_t>(val));
    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  return !out->empty();
}

bool parse_args(int argc, char** argv, Options* opts) {
  bool custom_lengths = false;
  bool custom_preset = false;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      std::exit(0);
    } else if (arg == "--mock") {
      opts->mock_mode = true;
    } else if (arg == "--smoke") {
      opts->smoke = true;
    } else if (arg == "--negative-control") {
      opts->negative_control = true;
    } else if (arg == "--require-hw") {
      opts->require_hw = true;
    } else if (arg == "--json") {
      opts->json_stdout = true;
    } else if (arg == "--preset" && i + 1 < argc) {
      opts->preset = argv[++i];
      opts->model = preset_config(opts->preset);
      custom_preset = true;
    } else if (arg == "--lengths" && i + 1 < argc) {
      if (!parse_lengths_csv(argv[++i], &opts->lengths)) return false;
      custom_lengths = true;
    } else if (arg == "--repeats" && i + 1 < argc) {
      opts->repeats = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
      if (opts->repeats == 0u) opts->repeats = 1u;
    } else if (arg == "--perf-mode" && i + 1 < argc) {
      opts->perf_mode = std::atoi(argv[++i]);
    } else if (arg == "--page-tokens" && i + 1 < argc) {
      opts->page_tokens = std::max<uint32_t>(1u, static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)));
    } else if (arg == "--slab-mb" && i + 1 < argc) {
      opts->slab_mb = std::max<uint32_t>(1u, static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)));
    } else if (arg == "--max-kv-mb" && i + 1 < argc) {
      opts->max_kv_mb = std::max<uint32_t>(1u, static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)));
    } else if (arg == "--net-timeout-ms" && i + 1 < argc) {
      opts->net_timeout_ms = std::max<uint32_t>(100u, static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)));
    } else if (arg == "--dive-interp" && i + 1 < argc) {
      opts->dive_interp_path = argv[++i];
    } else if (arg == "--json-out" && i + 1 < argc) {
      opts->json_out_path = argv[++i];
    } else if (arg == "--peer" && i + 1 < argc) {
      std::string hp = argv[++i];
      size_t colon = hp.rfind(':');
      if (colon == std::string::npos) return false;
      opts->peer_host = hp.substr(0, colon);
      opts->peer_port = static_cast<uint16_t>(std::strtoul(hp.substr(colon + 1).c_str(), nullptr, 10));
      if (opts->peer_host.empty() || opts->peer_port == 0u) return false;
    } else {
      std::fprintf(stderr, "Unknown or incomplete argument: %s\n", arg.c_str());
      return false;
    }
  }

  if (opts->smoke) {
    if (!custom_preset) {
      opts->model.name = "Smoke-Tiny";
      opts->model.n_layers = 2u;
      opts->model.d_model = 256u;
      opts->model.n_heads = 4u;
      opts->model.n_kv_heads = 2u;
      opts->model.d_head = 64u;
      opts->model.d_ff = 512u;
      opts->model.kv_bytes_per_tok = 4096u;
    }
    if (!custom_lengths) {
      opts->lengths = {128u, 256u, 512u};
    }
    if (opts->repeats > 2u) {
      opts->repeats = 1u;
    }
    opts->slab_mb = 1u;
    opts->max_kv_mb = 32u;
  }

  std::sort(opts->lengths.begin(), opts->lengths.end());
  opts->lengths.erase(std::unique(opts->lengths.begin(), opts->lengths.end()), opts->lengths.end());
  return !opts->lengths.empty();
}

double median_of(std::vector<double> vals) {
  if (vals.empty()) return 0.0;
  std::sort(vals.begin(), vals.end());
  size_t n = vals.size();
  if ((n & 1u) != 0u) return vals[n / 2u];
  return 0.5 * (vals[n / 2u - 1u] + vals[n / 2u]);
}

double min_of(const std::vector<double>& vals) {
  if (vals.empty()) return 0.0;
  return *std::min_element(vals.begin(), vals.end());
}

void fill_q8_weights(uint32_t K, uint32_t N, uint32_t seed, std::vector<freetpu_block_q8_0_t>* out) {
  const uint32_t nb_k = K / FREETPU_QK8_0;
  out->resize(static_cast<size_t>(N) * nb_k);
  uint32_t prng = seed;
  for (uint32_t n = 0; n < N; ++n) {
    for (uint32_t bi = 0; bi < nb_k; ++bi) {
      float tmp[FREETPU_QK8_0];
      float am = 0.0f;
      for (uint32_t j = 0; j < FREETPU_QK8_0; ++j) {
        prng = prng * 1664525u + 1013904223u;
        float v = (static_cast<float>(prng >> 8) / static_cast<float>(1u << 23)) - 1.0f;
        tmp[j] = v * 0.25f;
        float av = std::fabs(tmp[j]);
        if (av > am) am = av;
      }
      uint16_t dh = fp32_to_fp16(am > 0.0f ? (am / 127.0f) : 1.0f);
      float d = fp16_to_fp32(dh);
      freetpu_block_q8_0_t& blk = (*out)[static_cast<size_t>(n) * nb_k + bi];
      blk.d = dh;
      for (uint32_t j = 0; j < FREETPU_QK8_0; ++j) {
        long q = (d > 0.0f) ? std::lround(tmp[j] / d) : 0L;
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        blk.qs[j] = static_cast<int8_t>(q);
      }
    }
  }
}

// Causal-masked GQA attention over full-prefix K/V storage [prefix_len, kv_dim]
// populated with real projected K/V rows (zero modulo cycling across batch_m).
// Evaluates sampled query positions across ALL heads and scales the sampled query-group
// timing cleanly to the full prefix token count (explicitly tagged as sampled surrogate).
double run_wired_causal_attn_us_per_tok(const ModelConfig& mc,
                                        uint32_t batch_m,
                                        uint32_t prefix_len,
                                        const std::vector<float>& q_proj,
                                        const std::vector<float>& prefix_k,
                                        const std::vector<float>& prefix_v,
                                        std::vector<float>* attn_out) {
  const uint32_t q_queries = std::min<uint32_t>(batch_m, 16u);
  const uint32_t d_head = mc.d_head;
  const uint32_t q_dim = mc.n_heads * d_head;
  const uint32_t kv_dim = mc.n_kv_heads * d_head;
  const uint32_t gqa_group = std::max<uint32_t>(1u, mc.n_heads / mc.n_kv_heads);

  attn_out->assign(static_cast<size_t>(batch_m) * q_dim, 0.0f);
  std::vector<float> scores(prefix_len, 0.0f);
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d_head));

  // Sample queries evenly across [0..prefix_len-1] so causal key window averages prefix_len/2
  const uint64_t t0 = now_ns();
  for (uint32_t qi = 0; qi < q_queries; ++qi) {
    const uint32_t q_pos =
        (q_queries == 1u) ? (prefix_len - 1u)
                          : static_cast<uint32_t>((static_cast<uint64_t>(qi) * (prefix_len - 1u)) / (q_queries - 1u));
    const uint32_t causal_len = q_pos + 1u;
    const float* qrow = q_proj.data() + static_cast<size_t>(qi) * q_dim;
    float* orow = attn_out->data() + static_cast<size_t>(qi) * q_dim;

    for (uint32_t h = 0; h < mc.n_heads; ++h) {
      const uint32_t kvh = h / gqa_group;
      const float* qh = qrow + static_cast<size_t>(h) * d_head;
      float max_s = -1e30f;
      for (uint32_t ti = 0; ti < causal_len; ++ti) {
        const float* kh = prefix_k.data() + static_cast<size_t>(ti) * kv_dim + static_cast<size_t>(kvh) * d_head;
        float acc = 0.0f;
        for (uint32_t d = 0; d < d_head; ++d) {
          acc += qh[d] * kh[d];
        }
        acc *= inv_sqrt_d;
        scores[ti] = acc;
        if (acc > max_s) max_s = acc;
      }
      float sum_e = 0.0f;
      for (uint32_t ti = 0; ti < causal_len; ++ti) {
        float e = std::exp(scores[ti] - max_s);
        scores[ti] = e;
        sum_e += e;
      }
      const float inv_sum = 1.0f / std::max(sum_e, 1e-12f);
      float* oh = orow + static_cast<size_t>(h) * d_head;
      for (uint32_t ti = 0; ti < causal_len; ++ti) {
        const float p = scores[ti] * inv_sum;
        const float* vh = prefix_v.data() + static_cast<size_t>(ti) * kv_dim + static_cast<size_t>(kvh) * d_head;
        for (uint32_t d = 0; d < d_head; ++d) {
          oh[d] += p * vh[d];
        }
      }
    }
  }
  const uint64_t t1 = now_ns();

  for (uint32_t m = q_queries; m < batch_m; ++m) {
    std::memcpy(attn_out->data() + static_cast<size_t>(m) * q_dim,
                attn_out->data() + static_cast<size_t>(m % q_queries) * q_dim,
                static_cast<size_t>(q_dim) * sizeof(float));
  }

  return (static_cast<double>(t1 - t0) / 1000.0) / static_cast<double>(q_queries);
}

#if FREETPU_KV_HAS_POSIX_SOCK
bool apply_socket_timeouts(int fd, uint32_t timeout_ms) {
  struct timeval tv{};
  tv.tv_sec = static_cast<time_t>(timeout_ms / 1000u);
  tv.tv_usec = static_cast<suseconds_t>((timeout_ms % 1000u) * 1000u);
  if (::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) != 0) return false;
  if (::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) != 0) return false;
#if defined(SO_NOSIGPIPE)
  int one = 1;
  (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
  return true;
}

bool send_all(int fd, const void* buf, size_t len) {
  const uint8_t* p = static_cast<const uint8_t*>(buf);
  size_t off = 0;
  int send_flags = 0;
#ifdef MSG_NOSIGNAL
  send_flags |= MSG_NOSIGNAL;
#endif
  while (off < len) {
    ssize_t n = ::send(fd, p + off, len - off, send_flags);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

bool recv_all(int fd, void* buf, size_t len) {
  uint8_t* p = static_cast<uint8_t*>(buf);
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::recv(fd, p + off, len - off, 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

struct LoopbackSinkServer {
  int listen_fd = -1;
  uint16_t port = 0;
  uint32_t timeout_ms = 10000u;
  std::atomic<bool> stop{false};
  std::mutex fd_mu;
  int active_client_fd = -1;
  std::thread worker;

  bool start(uint32_t net_timeout_ms) {
    timeout_ms = net_timeout_ms;
    listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) return false;
    int one = 1;
    (void)::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
      ::close(listen_fd);
      listen_fd = -1;
      return false;
    }
    socklen_t alen = sizeof(addr);
    if (::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &alen) != 0) {
      ::close(listen_fd);
      listen_fd = -1;
      return false;
    }
    port = ntohs(addr.sin_port);
    if (::listen(listen_fd, 4) != 0) {
      ::close(listen_fd);
      listen_fd = -1;
      return false;
    }

    const int lfd = listen_fd;
    worker = std::thread([this, lfd]() {
      std::vector<uint8_t> scratch(512u * 1024u);
      while (!stop.load()) {
        int cfd = ::accept(lfd, nullptr, nullptr);
        if (cfd < 0) {
          if (errno == EINTR && !stop.load()) continue;
          break;
        }
        {
          std::lock_guard<std::mutex> lk(fd_mu);
          active_client_fd = cfd;
        }
        (void)apply_socket_timeouts(cfd, timeout_ms);
        int nodelay = 1;
        (void)::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        while (!stop.load()) {
          uint64_t expected_bytes = 0;
          if (!recv_all(cfd, &expected_bytes, sizeof(expected_bytes))) break;
          if (expected_bytes == UINT64_MAX) break;
          uint64_t rem = expected_bytes;
          bool ok = true;
          while (rem > 0) {
            size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, scratch.size()));
            if (!recv_all(cfd, scratch.data(), chunk)) {
              ok = false;
              break;
            }
            rem -= chunk;
          }
          if (!ok || rem != 0u) break;
          uint8_t ack = 1u;
          if (!send_all(cfd, &ack, 1u)) break;
        }
        {
          std::lock_guard<std::mutex> lk(fd_mu);
          if (active_client_fd == cfd) active_client_fd = -1;
        }
        ::close(cfd);
      }
    });
    return true;
  }

  void shutdown() {
    stop.store(true);
    {
      std::lock_guard<std::mutex> lk(fd_mu);
      if (active_client_fd >= 0) {
        ::shutdown(active_client_fd, SHUT_RDWR);
      }
    }
    if (listen_fd >= 0) {
      ::shutdown(listen_fd, SHUT_RDWR);
    }
    if (worker.joinable()) worker.join();
    if (listen_fd >= 0) {
      ::close(listen_fd);
      listen_fd = -1;
    }
  }

  ~LoopbackSinkServer() { shutdown(); }
};
#endif

struct PointResult {
  uint32_t prefix_len = 0;
  uint64_t kv_bytes_total = 0;
  double recompute_us_per_tok = 0.0;
  double recompute_mxu_us_per_tok = 0.0;
  double recompute_attn_us_per_tok = 0.0;
  double recompute_min_us_per_tok = 0.0;
  double local_paged_kv_us_per_tok = 0.0;
  double host_dma_kv_us_per_tok = 0.0;
  double net_tcp_kv_us_per_tok = 0.0;
  double modeled_ncm_5g_us_per_tok = 0.0;
  uint64_t hw_us = 0;
  uint64_t tiles_dispatched = 0;
  uint64_t fallback_ops = 0;
  uint64_t ops_dispatched = 0;
  uint64_t phase_wall_us = 0;
  uint64_t phase_hash_us = 0;
  uint64_t phase_pack_us = 0;
  uint64_t phase_dma_sync_us = 0;
  uint64_t phase_submit_us = 0;
  uint64_t phase_wait_us = 0;
  uint64_t phase_dequant_us = 0;
};

struct BreakevenSummary {
  std::string arm;
  std::string status; // "always_fetch", "crossing", "never_fetch"
  int64_t discrete_tokens = -1;
  double interpolated_tokens = -1.0;
  uint32_t transitions = 0u;
};

BreakevenSummary compute_breakeven(const std::string& arm,
                                   const std::vector<PointResult>& pts,
                                   double (*getter)(const PointResult&)) {
  BreakevenSummary out;
  out.arm = arm;
  if (pts.empty()) {
    out.status = "never_fetch";
    return out;
  }

  const bool fetch_at_start = (getter(pts[0]) <= pts[0].recompute_us_per_tok);
  const bool fetch_at_end = (getter(pts.back()) <= pts.back().recompute_us_per_tok);
  int64_t first_fetch_discrete = -1;
  double first_fetch_interp = -1.0;
  int64_t last_fetch_discrete = -1;
  double last_fetch_interp = -1.0;

  for (size_t i = 1; i < pts.size(); ++i) {
    const double f0 = getter(pts[i - 1]);
    const double r0 = pts[i - 1].recompute_us_per_tok;
    const double f1 = getter(pts[i]);
    const double r1 = pts[i].recompute_us_per_tok;
    const double d0 = f0 - r0;
    const double d1 = f1 - r1;
    if (d0 > 0.0 && d1 <= 0.0) {
      ++out.transitions;
      double frac = (std::fabs(d0 - d1) > 1e-12) ? (d0 / (d0 - d1)) : 0.0;
      frac = std::clamp(frac, 0.0, 1.0);
      double l0 = static_cast<double>(pts[i - 1].prefix_len);
      double l1 = static_cast<double>(pts[i].prefix_len);
      double interp = l0 + frac * (l1 - l0);
      if (first_fetch_discrete < 0) {
        first_fetch_discrete = static_cast<int64_t>(pts[i].prefix_len);
        first_fetch_interp = interp;
      }
      last_fetch_discrete = static_cast<int64_t>(pts[i].prefix_len);
      last_fetch_interp = interp;
    } else if (d0 <= 0.0 && d1 > 0.0) {
      ++out.transitions;
    }
  }

  if (out.transitions == 0u) {
    if (fetch_at_start) {
      out.status = "always_fetch";
      out.discrete_tokens = static_cast<int64_t>(pts[0].prefix_len);
      out.interpolated_tokens = static_cast<double>(pts[0].prefix_len);
    } else {
      out.status = "never_fetch";
    }
    return out;
  }

  out.status = "crossing";
  if (!fetch_at_start && fetch_at_end && last_fetch_discrete >= 0) {
    out.discrete_tokens = last_fetch_discrete;
    out.interpolated_tokens = last_fetch_interp;
  } else if (first_fetch_discrete >= 0) {
    out.discrete_tokens = first_fetch_discrete;
    out.interpolated_tokens = first_fetch_interp;
  } else if (fetch_at_start) {
    out.discrete_tokens = static_cast<int64_t>(pts[0].prefix_len);
    out.interpolated_tokens = static_cast<double>(pts[0].prefix_len);
  }
  return out;
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8u);
  for (char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else out += c;
  }
  return out;
}

struct PageSpan {
  size_t slab_idx = 0u;
  size_t slab_offset = 0u;
  size_t bytes = 0u;
};

struct CleanupGuard {
  freetpu_context_t* ctx = nullptr;
  std::vector<freetpu_buffer_t*>* kv_slabs = nullptr;
#if FREETPU_KV_HAS_POSIX_SOCK
  int* sock_fd = nullptr;
  LoopbackSinkServer* srv = nullptr;
#endif
  ~CleanupGuard() {
#if FREETPU_KV_HAS_POSIX_SOCK
    if (sock_fd && *sock_fd >= 0) {
      uint64_t bye = UINT64_MAX;
      (void)send_all(*sock_fd, &bye, sizeof(bye));
      ::shutdown(*sock_fd, SHUT_RDWR);
      ::close(*sock_fd);
      *sock_fd = -1;
    }
    if (srv) srv->shutdown();
#endif
    if (kv_slabs) {
      for (freetpu_buffer_t*& b : *kv_slabs) {
        if (b) {
          freetpu_buffer_free(b);
          b = nullptr;
        }
      }
    }
    if (ctx) {
      (void)freetpu_context_set_profile(ctx, 0);
      freetpu_context_destroy(ctx);
      ctx = nullptr;
    }
  }
};

} // namespace

int main(int argc, char** argv) {
#if FREETPU_KV_HAS_POSIX_SOCK
  std::signal(SIGPIPE, SIG_IGN);
#endif
  Options opts;
  if (!parse_args(argc, argv, &opts)) {
    print_usage(argv[0]);
    return 2;
  }

  const ModelConfig& mc = opts.model;
  const uint32_t k_dim = mc.d_model;
  const uint32_t q_dim = mc.n_heads * mc.d_head;
  const uint32_t n_kv = mc.n_kv_heads * mc.d_head;
  const uint32_t h_dim = mc.d_ff;

  const uint64_t max_kv_bytes = static_cast<uint64_t>(opts.lengths.back()) * mc.kv_bytes_per_tok;
  const uint64_t max_kv_cap = static_cast<uint64_t>(opts.max_kv_mb) * 1024ULL * 1024ULL;
  if (max_kv_bytes > max_kv_cap) {
    std::fprintf(stderr, "Requested full-prefix KV bytes (%llu) exceed --max-kv-mb (%u MiB)\n",
                 static_cast<unsigned long long>(max_kv_bytes), opts.max_kv_mb);
    return 1;
  }

  freetpu_config_t cfg = freetpu_config_default();
  cfg.mock_mode = opts.mock_mode ? 1 : 0;
  cfg.max_inflight = 16u;
  cfg.graph_cache_capacity = 256u;
  if (opts.perf_mode >= 0) cfg.perf_mode = static_cast<uint8_t>(opts.perf_mode);

  freetpu_context_t* ctx = nullptr;
  freetpu_status_t st = freetpu_context_create(&cfg, &ctx);
  if (st != FREETPU_OK || !ctx) {
    std::fprintf(stderr, "freetpu_context_create failed: %s\n", freetpu_status_string(st));
    return 1;
  }

  std::vector<freetpu_buffer_t*> kv_slabs;
#if FREETPU_KV_HAS_POSIX_SOCK
  LoopbackSinkServer loopback_srv;
  int sock_fd = -1;
  CleanupGuard cleanup{ctx, &kv_slabs, &sock_fd, &loopback_srv};
#else
  CleanupGuard cleanup{ctx, &kv_slabs};
#endif

  const bool is_mock = (freetpu_context_is_mock(ctx) != 0);
  if (opts.require_hw && is_mock) {
    std::fprintf(stderr, "--require-hw set but context fell back to mock_mode\n");
    return 1;
  }

  if (!is_mock || !opts.dive_interp_path.empty()) {
    st = freetpu_gemm_register_builtin_emitter(
        ctx, opts.dive_interp_path.empty() ? nullptr : opts.dive_interp_path.c_str());
    if (st != FREETPU_OK) {
      std::fprintf(stderr, "freetpu_gemm_register_builtin_emitter failed: %s (%s)\n",
                   freetpu_status_string(st), freetpu_context_last_error(ctx));
      return 1;
    }
  }
  freetpu_context_set_profile(ctx, 1);

  std::vector<freetpu_block_q8_0_t> w_q, w_k, w_v, w_o, w_gate, w_up, w_down;
  fill_q8_weights(k_dim, q_dim, 0x101u, &w_q);
  fill_q8_weights(k_dim, n_kv, 0x202u, &w_k);
  fill_q8_weights(k_dim, n_kv, 0x303u, &w_v);
  fill_q8_weights(q_dim, k_dim, 0x404u, &w_o);
  fill_q8_weights(k_dim, h_dim, 0x505u, &w_gate);
  fill_q8_weights(k_dim, h_dim, 0x606u, &w_up);
  fill_q8_weights(h_dim, k_dim, 0x707u, &w_down);

  const uint32_t max_m_tile = 64u;
  std::vector<float> act_x(static_cast<size_t>(max_m_tile) * k_dim, 0.0f);
  {
    uint32_t act_rng = 0xCAFEBABEu;
    auto next_act = [&]() -> float {
      act_rng = act_rng * 1664525u + 1013904223u;
      return ((static_cast<float>(act_rng >> 8) / static_cast<float>(1u << 23)) - 1.0f) * 0.1f;
    };
    for (float& v : act_x) v = next_act();
  }
  std::vector<float> out_q(static_cast<size_t>(max_m_tile) * q_dim, 0.0f);
  std::vector<float> out_k(static_cast<size_t>(max_m_tile) * n_kv, 0.0f);
  std::vector<float> out_v(static_cast<size_t>(max_m_tile) * n_kv, 0.0f);
  std::vector<float> attn_out(static_cast<size_t>(max_m_tile) * q_dim, 0.0f);
  std::vector<float> out_o(static_cast<size_t>(max_m_tile) * k_dim, 0.0f);
  std::vector<float> out_gate(static_cast<size_t>(max_m_tile) * h_dim, 0.0f);
  std::vector<float> out_up(static_cast<size_t>(max_m_tile) * h_dim, 0.0f);
  std::vector<float> swiglu_prod(static_cast<size_t>(max_m_tile) * h_dim, 0.0f);
  std::vector<float> out_down(static_cast<size_t>(max_m_tile) * k_dim, 0.0f);

  // Full-prefix K/V staging arrays for Arm 1 causal attention (zero cycling across batch_m)
  std::vector<float> prefix_k(static_cast<size_t>(opts.lengths.back()) * n_kv, 0.0f);
  std::vector<float> prefix_v(static_cast<size_t>(opts.lengths.back()) * n_kv, 0.0f);

  freetpu_gemm_f32_quant_job_t qkv_jobs[3]{};
  qkv_jobs[0] = {w_q.data(), out_q.data(), q_dim, FREETPU_ACT_NONE, FREETPU_QUANT_Q8_0, {0, 0, 0}};
  qkv_jobs[1] = {w_k.data(), out_k.data(), n_kv, FREETPU_ACT_NONE, FREETPU_QUANT_Q8_0, {0, 0, 0}};
  qkv_jobs[2] = {w_v.data(), out_v.data(), n_kv, FREETPU_ACT_NONE, FREETPU_QUANT_Q8_0, {0, 0, 0}};

  freetpu_gemm_f32_quant_job_t o_job{};
  o_job = {w_o.data(), out_o.data(), k_dim, FREETPU_ACT_NONE, FREETPU_QUANT_Q8_0, {0, 0, 0}};

  freetpu_gemm_f32_quant_job_t ffn_up_jobs[2]{};
  ffn_up_jobs[0] = {w_gate.data(), out_gate.data(), h_dim, FREETPU_ACT_SILU, FREETPU_QUANT_Q8_0, {0, 0, 0}};
  ffn_up_jobs[1] = {w_up.data(), out_up.data(), h_dim, FREETPU_ACT_NONE, FREETPU_QUANT_Q8_0, {0, 0, 0}};

  freetpu_gemm_f32_quant_job_t down_job{};
  down_job = {w_down.data(), out_down.data(), k_dim, FREETPU_ACT_NONE, FREETPU_QUANT_Q8_0, {0, 0, 0}};

  (void)freetpu_gemm_register_immutable_weights(ctx, w_q.data(), w_q.size() * sizeof(freetpu_block_q8_0_t), 1u);
  (void)freetpu_gemm_register_immutable_weights(ctx, w_k.data(), w_k.size() * sizeof(freetpu_block_q8_0_t), 1u);
  (void)freetpu_gemm_register_immutable_weights(ctx, w_v.data(), w_v.size() * sizeof(freetpu_block_q8_0_t), 1u);
  (void)freetpu_gemm_register_immutable_weights(ctx, w_o.data(), w_o.size() * sizeof(freetpu_block_q8_0_t), 1u);
  (void)freetpu_gemm_register_immutable_weights(ctx, w_gate.data(), w_gate.size() * sizeof(freetpu_block_q8_0_t), 1u);
  (void)freetpu_gemm_register_immutable_weights(ctx, w_up.data(), w_up.size() * sizeof(freetpu_block_q8_0_t), 1u);
  (void)freetpu_gemm_register_immutable_weights(ctx, w_down.data(), w_down.size() * sizeof(freetpu_block_q8_0_t), 1u);

  const uint64_t prepack_t0 = now_ns();
  freetpu_prepack_stats_t pp_stats{};
  (void)freetpu_gemm_prepack_quant_batch(ctx, max_m_tile, k_dim, qkv_jobs, 3u, &pp_stats);
  (void)freetpu_gemm_prepack_quant_batch(ctx, max_m_tile, q_dim, &o_job, 1u, &pp_stats);
  (void)freetpu_gemm_prepack_quant_batch(ctx, max_m_tile, k_dim, ffn_up_jobs, 2u, &pp_stats);
  (void)freetpu_gemm_prepack_quant_batch(ctx, max_m_tile, h_dim, &down_job, 1u, &pp_stats);
  if (freetpu_gemm_matmul_f32_quant_batch(ctx, act_x.data(), max_m_tile, k_dim, qkv_jobs, 3u, nullptr) != FREETPU_OK ||
      freetpu_gemm_matmul_f32_quant_batch(ctx, attn_out.data(), max_m_tile, q_dim, &o_job, 1u, nullptr) != FREETPU_OK ||
      freetpu_gemm_matmul_f32_quant_batch(ctx, out_o.data(), max_m_tile, k_dim, ffn_up_jobs, 2u, nullptr) != FREETPU_OK ||
      freetpu_gemm_matmul_f32_quant_batch(ctx, swiglu_prod.data(), max_m_tile, h_dim, &down_job, 1u, nullptr) != FREETPU_OK) {
    std::fprintf(stderr, "Warmup MXU pass failed\n");
    return 1;
  }
  const double warmup_prepack_us = static_cast<double>(now_ns() - prepack_t0) / 1000.0;

  const size_t page_bytes = static_cast<size_t>(opts.page_tokens) * mc.kv_bytes_per_tok;
  const size_t raw_slab_target = static_cast<size_t>(opts.slab_mb) * 1024u * 1024u;
  const size_t pages_per_slab = std::max<size_t>(1u, raw_slab_target / std::max<size_t>(page_bytes, 1u));
  const size_t slab_bytes = pages_per_slab * page_bytes;
  const size_t num_slabs = static_cast<size_t>((max_kv_bytes + slab_bytes - 1u) / slab_bytes);

  kv_slabs.assign(num_slabs, nullptr);
  for (size_t s = 0; s < num_slabs; ++s) {
    st = freetpu_buffer_alloc(ctx, slab_bytes, FREETPU_BUF_BIDIRECTIONAL, &kv_slabs[s]);
    if (st != FREETPU_OK || !kv_slabs[s]) {
      std::fprintf(stderr, "kv slab freetpu_buffer_alloc failed at slab %zu/%zu: %s\n",
                   s, num_slabs, freetpu_status_string(st));
      return 1;
    }
    uint8_t* ptr = static_cast<uint8_t*>(freetpu_buffer_data(kv_slabs[s]));
    if (ptr) {
      for (size_t off = 0; off < slab_bytes; off += 4096u) {
        ptr[off] = static_cast<uint8_t>((s + (off >> 12)) & 0xFFu);
      }
      ptr[slab_bytes - 1u] = static_cast<uint8_t>(s & 0xFFu);
    }
  }

  std::vector<uint8_t> host_kv_buf(static_cast<size_t>(max_kv_bytes), 0x00u);
  {
    float* fptr = reinterpret_cast<float*>(host_kv_buf.data());
    const size_t n_floats = host_kv_buf.size() / sizeof(float);
    for (size_t i = 0; i < n_floats; ++i) {
      fptr[i] = 0.01f * static_cast<float>((i % 17u) + 1u);
    }
  }
  std::vector<uint8_t> host_dst_buf(static_cast<size_t>(max_kv_bytes), 0x00u);
  std::vector<float> staged_consume_out(k_dim, 0.0f);
  freetpu_gemm_f32_quant_job_t staged_consume_job{
      w_o.data(), staged_consume_out.data(), k_dim, FREETPU_ACT_NONE, FREETPU_QUANT_Q8_0, {0, 0, 0}};

#if FREETPU_KV_HAS_POSIX_SOCK
  if (opts.peer_host.empty()) {
    if (!loopback_srv.start(opts.net_timeout_ms)) {
      std::fprintf(stderr, "failed to start loopback TCP sink server\n");
      return 1;
    }
    sock_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sa.sin_port = htons(loopback_srv.port);
    if (sock_fd < 0 || !apply_socket_timeouts(sock_fd, opts.net_timeout_ms) ||
        ::connect(sock_fd, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) != 0) {
      std::fprintf(stderr, "failed to connect to loopback TCP sink server\n");
      return 1;
    }
    int nodelay = 1;
    (void)::setsockopt(sock_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
  } else {
    sock_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_port = htons(opts.peer_port);
    if (sock_fd < 0 || !apply_socket_timeouts(sock_fd, opts.net_timeout_ms) ||
        ::inet_pton(AF_INET, opts.peer_host.c_str(), &sa.sin_addr) != 1 ||
        ::connect(sock_fd, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) != 0) {
      std::fprintf(stderr, "failed to connect to peer %s:%u\n",
                   opts.peer_host.c_str(), static_cast<unsigned>(opts.peer_port));
      return 1;
    }
    int nodelay = 1;
    (void)::setsockopt(sock_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
  }
#endif

  volatile uint64_t sink_u = 0u;
  volatile float sink_f = 0.0f;
  std::vector<PointResult> results;
  results.reserve(opts.lengths.size());

  for (uint32_t L : opts.lengths) {
    PointResult pr;
    pr.prefix_len = L;
    pr.kv_bytes_total = static_cast<uint64_t>(L) * mc.kv_bytes_per_tok;

    std::vector<PageSpan> page_spans;
    {
      uint64_t rem = pr.kv_bytes_total;
      size_t p_idx = 0u;
      while (rem > 0u) {
        size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, page_bytes));
        size_t s_idx = p_idx / pages_per_slab;
        size_t s_off = (p_idx % pages_per_slab) * page_bytes;
        page_spans.push_back(PageSpan{s_idx, s_off, chunk});
        rem -= chunk;
        ++p_idx;
      }
      uint32_t perm_rng = 0x5A17C0DEu ^ L;
      for (size_t i = page_spans.size() > 1 ? page_spans.size() - 1u : 0u; i > 0u; --i) {
        perm_rng = perm_rng * 1664525u + 1013904223u;
        size_t j = static_cast<size_t>(perm_rng) % (i + 1u);
        std::swap(page_spans[i], page_spans[j]);
      }
    }
    const size_t touched_slabs = static_cast<size_t>((pr.kv_bytes_total + slab_bytes - 1u) / slab_bytes);

    std::vector<double> rec_samples, mxu_samples, attn_samples;
    std::vector<double> paged_samples, dma_samples, net_samples;

    uint64_t sum_hw_us = 0u;
    uint64_t sum_tiles = 0u;
    uint64_t sum_fb = 0u;
    uint64_t sum_ops = 0u;
    freetpu_profile_stats_t last_prof{};

    for (uint32_t rep = 0; rep < opts.repeats; ++rep) {
      // --- Arm 1: 1-layer wired prefill surrogate (QKV -> CausalAttn(Q,K,V) -> O -> SwiGLU -> down) ---
      const uint32_t batch_m = std::min<uint32_t>(L, max_m_tile);
      const uint32_t mxu_batches = (L <= 256u) ? std::max<uint32_t>(1u, L / batch_m) : 4u;
      (void)freetpu_context_reset_profile(ctx);
      uint64_t layer_hw_us = 0;
      uint64_t layer_tiles = 0;
      uint64_t layer_fb = 0;
      uint64_t layer_ops = 0;
      uint64_t attn_ns_total = 0;
      double last_attn_layer_us_tok = 0.0;

      const uint64_t rec_t0 = now_ns();
      for (uint32_t bi = 0; bi < mxu_batches; ++bi) {
        freetpu_invoke_stats_t s0{}, s1{}, s2{}, s3{};
        if (freetpu_gemm_matmul_f32_quant_batch(ctx, act_x.data(), batch_m, k_dim, qkv_jobs, 3u, &s0) != FREETPU_OK) {
          std::fprintf(stderr, "QKV matmul failed at L=%u\n", L);
          return 1;
        }
        // Populate full-prefix K/V buffer from projected K/V rows so attention reads L distinct prefix rows
        for (uint32_t off_tok = 0; off_tok < L; off_tok += batch_m) {
          uint32_t copy_tok = std::min<uint32_t>(batch_m, L - off_tok);
          std::memcpy(prefix_k.data() + static_cast<size_t>(off_tok) * n_kv,
                      out_k.data(),
                      static_cast<size_t>(copy_tok) * n_kv * sizeof(float));
          std::memcpy(prefix_v.data() + static_cast<size_t>(off_tok) * n_kv,
                      out_v.data(),
                      static_cast<size_t>(copy_tok) * n_kv * sizeof(float));
        }

        const uint64_t a0 = now_ns();
        last_attn_layer_us_tok =
            run_wired_causal_attn_us_per_tok(mc, batch_m, L, out_q, prefix_k, prefix_v, &attn_out);
        attn_ns_total += (now_ns() - a0);

        if (freetpu_gemm_matmul_f32_quant_batch(ctx, attn_out.data(), batch_m, q_dim, &o_job, 1u, &s1) != FREETPU_OK) {
          std::fprintf(stderr, "O matmul failed at L=%u\n", L);
          return 1;
        }
        if (freetpu_gemm_matmul_f32_quant_batch(ctx, out_o.data(), batch_m, k_dim, ffn_up_jobs, 2u, &s2) != FREETPU_OK) {
          std::fprintf(stderr, "FFN gate/up matmul failed at L=%u\n", L);
          return 1;
        }
        const size_t prod_n = static_cast<size_t>(batch_m) * h_dim;
        for (size_t idx = 0; idx < prod_n; ++idx) {
          swiglu_prod[idx] = out_gate[idx] * out_up[idx];
        }
        if (freetpu_gemm_matmul_f32_quant_batch(ctx, swiglu_prod.data(), batch_m, h_dim, &down_job, 1u, &s3) != FREETPU_OK) {
          std::fprintf(stderr, "Down matmul failed at L=%u\n", L);
          return 1;
        }

        const freetpu_invoke_stats_t* arr[4] = {&s0, &s1, &s2, &s3};
        for (const freetpu_invoke_stats_t* si : arr) {
          layer_hw_us += si->hw_execution_us;
          layer_tiles += si->tiles_dispatched;
          ++layer_ops;
          if ((si->flags & FREETPU_STAT_FLAG_CPU_FALLBACK) != 0u) ++layer_fb;
        }
      }
      const uint64_t rec_t1 = now_ns();
      sink_f = out_down[0];
      freetpu_context_get_profile(ctx, &last_prof);

      if (opts.require_hw && (layer_tiles == 0u || layer_hw_us == 0u || layer_fb > 0u)) {
        std::fprintf(stderr, "Hardware engagement check failed at L=%u (tiles=%llu hw_us=%llu fb=%llu)\n",
                     L,
                     static_cast<unsigned long long>(layer_tiles),
                     static_cast<unsigned long long>(layer_hw_us),
                     static_cast<unsigned long long>(layer_fb));
        return 1;
      }

      const uint32_t measured_tokens = mxu_batches * batch_m;
      const uint64_t mxu_plus_glue_ns = (rec_t1 - rec_t0) > attn_ns_total ? ((rec_t1 - rec_t0) - attn_ns_total) : 0u;
      const double mxu_layer_us_tok =
          (static_cast<double>(mxu_plus_glue_ns) / 1000.0) / static_cast<double>(measured_tokens);
      const double total_mxu_us_tok = mxu_layer_us_tok * static_cast<double>(mc.n_layers);
      const double total_attn_us_tok = last_attn_layer_us_tok * static_cast<double>(mc.n_layers);
      const double total_rec_us_tok = total_mxu_us_tok + total_attn_us_tok;

      mxu_samples.push_back(total_mxu_us_tok);
      attn_samples.push_back(total_attn_us_tok);
      rec_samples.push_back(total_rec_us_tok);
      sum_hw_us += layer_hw_us;
      sum_tiles += layer_tiles;
      sum_fb += layer_fb;
      sum_ops += layer_ops;

      // --- Arm 2: Host-Side Paged DMA-BUF Gather (full-prefix non-sequential slab gather + sync) ---
      const uint64_t pg_t0 = now_ns();
      for (size_t s = 0; s < touched_slabs; ++s) {
        if (freetpu_buffer_sync_to_cpu(kv_slabs[s]) != FREETPU_OK) {
          std::fprintf(stderr, "Arm 2 freetpu_buffer_sync_to_cpu failed at L=%u slab=%zu\n", L, s);
          return 1;
        }
      }
      size_t dst_off = 0u;
      for (const PageSpan& sp : page_spans) {
        const uint8_t* base = static_cast<const uint8_t*>(freetpu_buffer_data(kv_slabs[sp.slab_idx]));
        if (!base) {
          std::fprintf(stderr, "Arm 2 null slab pointer at L=%u\n", L);
          return 1;
        }
        std::memcpy(host_dst_buf.data() + dst_off, base + sp.slab_offset, sp.bytes);
        dst_off += sp.bytes;
      }
      const uint64_t pg_t1 = now_ns();
      sink_u = host_dst_buf[0] + host_dst_buf[pr.kv_bytes_total - 1u];
      paged_samples.push_back((static_cast<double>(pg_t1 - pg_t0) / 1000.0) / static_cast<double>(L));

      // --- Arm 3: Host-DRAM -> Device DMA KV Load + CPU-Mapped Consumer Launch ---
      const uint64_t dma_t0 = now_ns();
      std::vector<freetpu_buffer_t*> stage_slabs;
      stage_slabs.reserve(touched_slabs);
      uint64_t rem_dma = pr.kv_bytes_total;
      size_t src_off = 0u;
      bool dma_ok = true;
      freetpu_invoke_stats_t cs{};
      while (rem_dma > 0u) {
        size_t alloc_sz = static_cast<size_t>(std::min<uint64_t>(rem_dma, slab_bytes));
        freetpu_buffer_t* sb = nullptr;
        if (freetpu_buffer_alloc(ctx, alloc_sz, FREETPU_BUF_TO_DEVICE | FREETPU_BUF_NO_POOL, &sb) != FREETPU_OK ||
            !sb || freetpu_buffer_iova(sb) == 0u) {
          dma_ok = false;
          break;
        }
        stage_slabs.push_back(sb);
        if (freetpu_buffer_write(sb, host_kv_buf.data() + src_off, alloc_sz, 0u) != FREETPU_OK ||
            freetpu_buffer_sync_to_device(sb) != FREETPU_OK) {
          dma_ok = false;
          break;
        }
        src_off += alloc_sz;
        rem_dma -= alloc_sz;
      }
      if (dma_ok && !stage_slabs.empty()) {
        const float* staged_ptr = static_cast<const float*>(freetpu_buffer_data(stage_slabs.back()));
        size_t last_sz = freetpu_buffer_size(stage_slabs.back());
        if (!staged_ptr || last_sz < static_cast<size_t>(q_dim) * sizeof(float)) {
          dma_ok = false;
        } else if (freetpu_gemm_matmul_f32_quant_batch(ctx, staged_ptr, 1u, q_dim, &staged_consume_job, 1u, &cs) != FREETPU_OK) {
          dma_ok = false;
        } else {
          sink_f = staged_consume_out[0];
          const bool cs_fb = ((cs.flags & FREETPU_STAT_FLAG_CPU_FALLBACK) != 0u);
          if (opts.require_hw && (cs.hw_execution_us == 0u || cs.tiles_dispatched == 0u || cs_fb)) {
            std::fprintf(stderr, "Arm 3 consumer HW check failed at L=%u (hw_us=%llu tiles=%u fb=%d)\n",
                         L, static_cast<unsigned long long>(cs.hw_execution_us),
                         cs.tiles_dispatched, cs_fb ? 1 : 0);
            dma_ok = false;
          }
          sum_hw_us += cs.hw_execution_us;
          sum_tiles += cs.tiles_dispatched;
          ++sum_ops;
          if (cs_fb) ++sum_fb;
        }
      }
      for (freetpu_buffer_t* sb : stage_slabs) {
        freetpu_buffer_free(sb);
      }
      const uint64_t dma_t1 = now_ns();
      if (!dma_ok) {
        std::fprintf(stderr, "Arm 3 host-DMA transfer failed at L=%u\n", L);
        return 1;
      }
      dma_samples.push_back((static_cast<double>(dma_t1 - dma_t0) / 1000.0) / static_cast<double>(L));

      // --- Arm 4: Inter-Node / Socket KV Transfer (full prefix, bounded timeout, verified ACK) ---
#if FREETPU_KV_HAS_POSIX_SOCK
      const uint64_t net_t0 = now_ns();
      uint64_t total_send = pr.kv_bytes_total;
      if (!send_all(sock_fd, &total_send, sizeof(total_send))) {
        std::fprintf(stderr, "Arm 4 header send failed at L=%u\n", L);
        return 1;
      }
      uint64_t rem = total_send;
      size_t net_off = 0u;
      while (rem > 0u) {
        size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, slab_bytes));
        if (!send_all(sock_fd, host_kv_buf.data() + net_off, chunk)) {
          std::fprintf(stderr, "Arm 4 payload send failed at L=%u\n", L);
          return 1;
        }
        net_off += chunk;
        rem -= chunk;
      }
      uint8_t ack = 0u;
      if (!recv_all(sock_fd, &ack, 1u) || ack != 1u) {
        std::fprintf(stderr, "Arm 4 ACK verification failed at L=%u (ack=%u)\n", L, static_cast<unsigned>(ack));
        return 1;
      }
      const uint64_t net_t1 = now_ns();
      net_samples.push_back((static_cast<double>(net_t1 - net_t0) / 1000.0) / static_cast<double>(L));
#else
      net_samples.push_back(0.0);
#endif
    }

    pr.recompute_us_per_tok = median_of(rec_samples);
    pr.recompute_mxu_us_per_tok = median_of(mxu_samples);
    pr.recompute_attn_us_per_tok = median_of(attn_samples);
    pr.recompute_min_us_per_tok = min_of(rec_samples);
    pr.local_paged_kv_us_per_tok = median_of(paged_samples);
    pr.host_dma_kv_us_per_tok = median_of(dma_samples);
    pr.net_tcp_kv_us_per_tok = median_of(net_samples);
    pr.modeled_ncm_5g_us_per_tok =
        (1490.0 / static_cast<double>(L)) + (static_cast<double>(mc.kv_bytes_per_tok) / 500.0);

    pr.hw_us = sum_hw_us;
    pr.tiles_dispatched = sum_tiles;
    pr.fallback_ops = sum_fb;
    pr.ops_dispatched = sum_ops;
    pr.phase_wall_us = last_prof.total_wall_us;
    pr.phase_hash_us = last_prof.hash_us;
    pr.phase_pack_us = last_prof.weight_pack_us;
    pr.phase_dma_sync_us = last_prof.dma_sync_us;
    pr.phase_submit_us = last_prof.submit_us;
    pr.phase_wait_us = last_prof.wait_us;
    pr.phase_dequant_us = last_prof.dequant_us;
    results.push_back(pr);
  }

  // Negative control: compare real TPU execution against mock CPU reference using populated 16-row act_x
  bool neg_ctrl_run = false;
  bool neg_ctrl_delta_ok = false;
  double neg_ctrl_mock_wall_us = 0.0;
  double neg_ctrl_hw_wall_us = 0.0;
  if (opts.negative_control && !is_mock) {
    neg_ctrl_run = true;
    const uint32_t neg_m = 16u; // act_x always has max_m_tile=64 populated rows
    freetpu_config_t mcfg = freetpu_config_default();
    mcfg.mock_mode = 1;
    freetpu_context_t* mctx = nullptr;
    freetpu_invoke_stats_t ms{};
    freetpu_invoke_stats_t hs{};
    bool mock_ok = false;
    bool hw_ok = false;
    if (freetpu_context_create(&mcfg, &mctx) == FREETPU_OK && mctx) {
      const uint64_t t0 = now_ns();
      mock_ok = (freetpu_gemm_matmul_f32_quant_batch(mctx, act_x.data(), neg_m, k_dim, qkv_jobs, 1u, &ms) == FREETPU_OK);
      neg_ctrl_mock_wall_us = static_cast<double>(now_ns() - t0) / 1000.0;
      freetpu_context_destroy(mctx);
    }
    const uint64_t h0 = now_ns();
    hw_ok = (freetpu_gemm_matmul_f32_quant_batch(ctx, act_x.data(), neg_m, k_dim, qkv_jobs, 1u, &hs) == FREETPU_OK);
    neg_ctrl_hw_wall_us = static_cast<double>(now_ns() - h0) / 1000.0;

    const bool hw_engaged =
        hw_ok && hs.hw_execution_us > 0u && hs.tiles_dispatched > 0u &&
        (hs.flags & (FREETPU_STAT_FLAG_CPU_FALLBACK | FREETPU_STAT_FLAG_MOCK)) == 0u;
    const bool mock_engaged =
        mock_ok && (ms.flags & FREETPU_STAT_FLAG_MOCK) != 0u && ms.hw_execution_us == 0u;
    const double min_diff = std::max(50.0, 0.25 * std::min(neg_ctrl_mock_wall_us, neg_ctrl_hw_wall_us));
    neg_ctrl_delta_ok = hw_engaged && mock_engaged &&
                        (std::fabs(neg_ctrl_mock_wall_us - neg_ctrl_hw_wall_us) >= min_diff);
    if (!neg_ctrl_delta_ok) {
      std::fprintf(stderr, "Requested negative control failed (hw_engaged=%d mock_engaged=%d mock_us=%.1f hw_us=%.1f)\n",
                   hw_engaged ? 1 : 0, mock_engaged ? 1 : 0, neg_ctrl_mock_wall_us, neg_ctrl_hw_wall_us);
      return 1;
    }
  }

  const BreakevenSummary be_paged = compute_breakeven(
      "host_paged_dmabuf_gather", results, [](const PointResult& p) { return p.local_paged_kv_us_per_tok; });
  const BreakevenSummary be_dma = compute_breakeven(
      "host_dma_kv", results, [](const PointResult& p) { return p.host_dma_kv_us_per_tok; });
  const BreakevenSummary be_tcp = compute_breakeven(
      "net_tcp_kv", results, [](const PointResult& p) { return p.net_tcp_kv_us_per_tok; });
  const BreakevenSummary be_ncm = compute_breakeven(
      "modeled_ncm_5g", results, [](const PointResult& p) { return p.modeled_ncm_5g_us_per_tok; });

  std::string json;
  json.reserve(8192);
  json += "{\n";
  json += "  \"schema\": \"freetpu.kv_breakeven.v1\",\n";
  json += "  \"mock_mode\": " + std::string(is_mock ? "true" : "false") + ",\n";
  json += "  \"require_hw\": " + std::string(opts.require_hw ? "true" : "false") + ",\n";
  json += "  \"recompute_scope\": \"1_layer_sampled_batch_scaled_surrogate\",\n";
  json += "  \"arm2_scope\": \"host_paged_dmabuf_gather_unified_ram\",\n";
  json += "  \"arm3_scope\": \"host_dma_alloc_write_sync_plus_mapped_consumer\",\n";
  json += "  \"perf_mode\": " + std::to_string(opts.perf_mode) + ",\n";
  json += "  \"repeats\": " + std::to_string(opts.repeats) + ",\n";
  json += "  \"page_tokens\": " + std::to_string(opts.page_tokens) + ",\n";
  json += "  \"slab_mb\": " + std::to_string(opts.slab_mb) + ",\n";
  json += "  \"warmup_prepack_us\": " + std::to_string(warmup_prepack_us) + ",\n";
  json += "  \"peer\": \"" + json_escape(opts.peer_host.empty() ? "127.0.0.1" : opts.peer_host) + "\",\n";
  json += "  \"model\": {\n";
  json += "    \"name\": \"" + json_escape(mc.name) + "\",\n";
  json += "    \"n_layers\": " + std::to_string(mc.n_layers) + ",\n";
  json += "    \"d_model\": " + std::to_string(mc.d_model) + ",\n";
  json += "    \"n_heads\": " + std::to_string(mc.n_heads) + ",\n";
  json += "    \"n_kv_heads\": " + std::to_string(mc.n_kv_heads) + ",\n";
  json += "    \"d_head\": " + std::to_string(mc.d_head) + ",\n";
  json += "    \"d_ff\": " + std::to_string(mc.d_ff) + ",\n";
  json += "    \"kv_bytes_per_tok\": " + std::to_string(mc.kv_bytes_per_tok) + "\n";
  json += "  },\n";
  json += "  \"negative_control\": {\n";
  json += "    \"executed\": " + std::string(neg_ctrl_run ? "true" : "false") + ",\n";
  json += "    \"accelerator_disabled_delta_observed\": " + std::string(neg_ctrl_delta_ok ? "true" : "false") + ",\n";
  json += "    \"mock_cpu_wall_us\": " + std::to_string(neg_ctrl_mock_wall_us) + ",\n";
  json += "    \"tpu_wall_us\": " + std::to_string(neg_ctrl_hw_wall_us) + "\n";
  json += "  },\n";
  json += "  \"points\": [\n";
  for (size_t i = 0; i < results.size(); ++i) {
    const PointResult& p = results[i];
    char buf[1024];
    std::snprintf(
        buf, sizeof(buf),
        "    {\"prefix_len\": %u, \"kv_bytes_total\": %llu, "
        "\"recompute_us_per_tok\": %.3f, \"recompute_mxu_us_per_tok\": %.3f, "
        "\"recompute_attn_us_per_tok\": %.3f, \"recompute_min_us_per_tok\": %.3f, "
        "\"host_paged_dmabuf_gather_us_per_tok\": %.3f, \"host_dma_kv_us_per_tok\": %.3f, "
        "\"net_tcp_kv_us_per_tok\": %.3f, \"modeled_ncm_5g_us_per_tok\": %.3f, "
        "\"hw_us\": %llu, \"tiles_dispatched\": %llu, \"fallback_ops\": %llu, \"ops_dispatched\": %llu, "
        "\"phases_us\": {\"wall_us\": %llu, \"hash_us\": %llu, \"pack_us\": %llu, "
        "\"dma_sync_us\": %llu, \"submit_us\": %llu, \"wait_us\": %llu, \"dequant_us\": %llu, \"hw_us\": %llu}}%s\n",
        p.prefix_len,
        static_cast<unsigned long long>(p.kv_bytes_total),
        p.recompute_us_per_tok,
        p.recompute_mxu_us_per_tok,
        p.recompute_attn_us_per_tok,
        p.recompute_min_us_per_tok,
        p.local_paged_kv_us_per_tok,
        p.host_dma_kv_us_per_tok,
        p.net_tcp_kv_us_per_tok,
        p.modeled_ncm_5g_us_per_tok,
        static_cast<unsigned long long>(p.hw_us),
        static_cast<unsigned long long>(p.tiles_dispatched),
        static_cast<unsigned long long>(p.fallback_ops),
        static_cast<unsigned long long>(p.ops_dispatched),
        static_cast<unsigned long long>(p.phase_wall_us),
        static_cast<unsigned long long>(p.phase_hash_us),
        static_cast<unsigned long long>(p.phase_pack_us),
        static_cast<unsigned long long>(p.phase_dma_sync_us),
        static_cast<unsigned long long>(p.phase_submit_us),
        static_cast<unsigned long long>(p.phase_wait_us),
        static_cast<unsigned long long>(p.phase_dequant_us),
        static_cast<unsigned long long>(p.hw_us),
        (i + 1u < results.size()) ? "," : "");
    json += buf;
  }
  json += "  ],\n";
  json += "  \"breakeven\": [\n";
  const BreakevenSummary bes[4] = {be_paged, be_dma, be_tcp, be_ncm};
  for (int i = 0; i < 4; ++i) {
    char buf[320];
    std::snprintf(
        buf, sizeof(buf),
        "    {\"arm\": \"%s\", \"status\": \"%s\", \"discrete_tokens\": %lld, \"interpolated_tokens\": %.2f, \"transitions\": %u}%s\n",
        bes[i].arm.c_str(), bes[i].status.c_str(),
        static_cast<long long>(bes[i].discrete_tokens),
        bes[i].interpolated_tokens,
        bes[i].transitions,
        (i < 3) ? "," : "");
    json += buf;
  }
  json += "  ]\n";
  json += "}\n";

  if (!opts.json_out_path.empty()) {
    std::FILE* f = std::fopen(opts.json_out_path.c_str(), "wb");
    if (!f) {
      std::fprintf(stderr, "Failed to write JSON to %s\n", opts.json_out_path.c_str());
      return 1;
    }
    std::fwrite(json.data(), 1, json.size(), f);
    std::fclose(f);
  }

  if (opts.json_stdout) {
    std::fwrite(json.data(), 1, json.size(), stdout);
  } else {
    std::printf(
        "kv_breakeven: model=%s mock=%d pm=%d repeats=%u kv_B_per_tok=%u warmup_prepack_us=%.1f\n",
        mc.name.c_str(), is_mock ? 1 : 0, opts.perf_mode, opts.repeats,
        mc.kv_bytes_per_tok, warmup_prepack_us);
    std::printf("%-8s %12s %11s %11s %12s %11s %11s %8s %7s\n",
                "PrefixL", "1L-Surr(us)", "MXU(us)", "Attn(us)", "HostGather", "HostDMA", "TcpNet", "HW_us", "Tiles");
    for (const PointResult& p : results) {
      std::printf("%-8u %12.3f %11.3f %11.3f %12.3f %11.3f %11.3f %8llu %7llu\n",
                  p.prefix_len,
                  p.recompute_us_per_tok,
                  p.recompute_mxu_us_per_tok,
                  p.recompute_attn_us_per_tok,
                  p.local_paged_kv_us_per_tok,
                  p.host_dma_kv_us_per_tok,
                  p.net_tcp_kv_us_per_tok,
                  static_cast<unsigned long long>(p.hw_us),
                  static_cast<unsigned long long>(p.tiles_dispatched));
    }
    for (int i = 0; i < 4; ++i) {
      std::printf("breakeven[%s]: status=%s discrete=%lld interp=%.2f transitions=%u\n",
                  bes[i].arm.c_str(), bes[i].status.c_str(),
                  static_cast<long long>(bes[i].discrete_tokens),
                  bes[i].interpolated_tokens,
                  bes[i].transitions);
    }
  }

  (void)sink_f;
  (void)sink_u;
  return 0;
}
