#include "freetpu_internal.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

#if defined(__linux__)
#include <fcntl.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <unistd.h>
#include "edgetpu_buenos_uapi.h"
#endif

namespace ob {

FdSafeCacheCaps compute_fd_safe_cache_caps(rlim_t nofile,
                                           uint32_t requested_graph_cache_capacity) {
  FdSafeCacheCaps caps{};
  caps.graph_cache_capacity = requested_graph_cache_capacity;
  caps.pool_max_count = kDefaultBufferPoolMaxCount;
  caps.weight_cache_default_max_entries = kDefaultWeightCacheMaxEntries;

  if (nofile == RLIM_INFINITY) {
    return caps;
  }

  // Each cached DGC0 graph holds up to 4 DMA-BUF FDs (scratch, vm_ir, reg_cmd,
  // and optional params). Reserve process + context baseline FDs outside caches.
  constexpr rlim_t kMaxFdsPerCachedGraph = 4u;

  if (nofile >= 1024u && nofile <= 2048u) {
    // Preserve historical <= 2048 limits (96 graphs + 48 pool + 256 weights <= 688 FDs).
    caps.graph_cache_capacity = std::min<uint32_t>(requested_graph_cache_capacity, 96u);
    caps.pool_max_count = 48u;
    caps.weight_cache_default_max_entries = 256u;
    return caps;
  }

  // Scale graph/pool/headroom caps below 8192 so neither consumes an outsized
  // share of the FD table, and keep full defaults once nofile >= 8192 (with
  // weight_cache_default_max_entries clamped to the remaining FD budget).
  const bool below_1024 = (nofile < 1024u);
  const rlim_t max_graph = below_1024 ? std::max<rlim_t>(4u, nofile / 16u) : (nofile / 16u);
  const rlim_t max_pool =
      below_1024
          ? std::min<rlim_t>(48u, std::max<rlim_t>(4u, nofile / 16u))
          : std::min<rlim_t>(static_cast<rlim_t>(kDefaultBufferPoolMaxCount), nofile / 32u);
  const rlim_t max_weight =
      below_1024 ? 256u : static_cast<rlim_t>(kDefaultWeightCacheMaxEntries);
  const rlim_t headroom =
      std::clamp<rlim_t>(nofile / 4u, below_1024 ? 16u : 512u, 2048u);

  caps.graph_cache_capacity = static_cast<uint32_t>(
      std::min<rlim_t>(static_cast<rlim_t>(requested_graph_cache_capacity), max_graph));
  caps.pool_max_count = static_cast<size_t>(max_pool);

  const rlim_t reserved =
      headroom + static_cast<rlim_t>(caps.graph_cache_capacity) * kMaxFdsPerCachedGraph +
      static_cast<rlim_t>(caps.pool_max_count);
  const rlim_t avail = (nofile > reserved) ? (nofile - reserved) : 1u;
  caps.weight_cache_default_max_entries = static_cast<size_t>(std::min<rlim_t>(max_weight, avail));
  return caps;
}

namespace {

// Pre-allocate one 4 KiB inner-DIVE Execute command DMA-BUF per credit slot.
freetpu_status_t init_credit_slots(freetpu_context* ctx) {
  for (uint32_t i = 0; i < ctx->credit_size; ++i) {
    ctx->credits[i] = CreditSlot{};
    freetpu_status_t st = freetpu_buffer_alloc(ctx, 4096u,
                                     FREETPU_BUF_BIDIRECTIONAL | FREETPU_BUF_NO_POOL | FREETPU_BUF_ZERO_INIT,
                                     &ctx->credits[i].exec_cmd_buf);
    if (st != FREETPU_OK) {
      for (uint32_t j = 0; j < i; ++j) {
        freetpu_buffer_free(ctx->credits[j].exec_cmd_buf);
        ctx->credits[j].exec_cmd_buf = nullptr;
      }
      return st;
    }
  }
  return FREETPU_OK;
}

void destroy_credit_slots(freetpu_context* ctx) {
  for (uint32_t i = 0; i < FREETPU_MAX_CREDITS; ++i) {
    for (freetpu_buffer* rb : ctx->credits[i].retired_bufs) {
      if (rb) freetpu_buffer_free(rb);
    }
    ctx->credits[i].retired_bufs.clear();
    if (ctx->credits[i].exec_cmd_buf) {
      freetpu_buffer_free(ctx->credits[i].exec_cmd_buf);
      ctx->credits[i].exec_cmd_buf = nullptr;
    }
    ctx->credits[i].state = CreditSlot::FREE;
    ctx->credits[i].handle = 0;
    ctx->credits[i].graph_entry = nullptr;
  }
  ctx->inflight_count = 0;
}

uint64_t device_now_ns(const freetpu_context* ctx) {
  if (ctx && ctx->test_hooks && ctx->test_hooks->now_ns) {
    return ctx->test_hooks->now_ns(ctx->test_hooks->user_data);
  }
  return monotonic_now_ns();
}

uint64_t add_ns_saturated(uint64_t base_ns, uint64_t delta_ns) {
  constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
  return (delta_ns > kMaxU64 - base_ns) ? kMaxU64 : (base_ns + delta_ns);
}

bool has_transport_hooks(const freetpu_context* ctx) {
  return ctx && ctx->test_hooks &&
         (ctx->test_hooks->submit_cmd != nullptr ||
          ctx->test_hooks->pop_resp != nullptr ||
          ctx->test_hooks->poll_fds != nullptr);
}

bool use_transport_path(const freetpu_context* ctx) {
  return ctx && (!ctx->mock_mode || has_transport_hooks(ctx));
}

uint32_t alloc_seq_locked(freetpu_context* ctx) {
  // buenos.ko requires seq >> 32 == 0 (32-bit sequence number).
  // Skip any sequence number still held by an IN_FLIGHT slot across 31-bit wrap.
  for (uint32_t attempt = 0u; attempt <= ctx->credit_size; ++attempt) {
    const uint32_t s = ctx->next_seq;
    ctx->next_seq = (ctx->next_seq + 1u) & 0x7fffffffu;
    bool in_use = false;
    for (uint32_t i = 0u; i < ctx->credit_size; ++i) {
      if (ctx->credits[i].state == CreditSlot::IN_FLIGHT && ctx->credits[i].seq == s) {
        in_use = true;
        break;
      }
    }
    if (!in_use) return s;
  }
  const uint32_t s = ctx->next_seq;
  ctx->next_seq = (ctx->next_seq + 1u) & 0x7fffffffu;
  return s;
}

int device_ioctl_submit_cmd_locked(freetpu_context* ctx,
                                   const void* outer_buf,
                                   size_t outer_len,
                                   uint32_t seq,
                                   int* out_errno) {
  if (ctx->test_hooks && ctx->test_hooks->submit_cmd) {
    return ctx->test_hooks->submit_cmd(
        ctx, outer_buf, outer_len, static_cast<uint64_t>(seq), out_errno,
        ctx->test_hooks->user_data);
  }
#if defined(__linux__)
  struct edgetpu_vii_litebuf_command_ioctl cmd {};
  cmd.litebuf_address = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(outer_buf));
  cmd.litebuf_size = static_cast<__u32>(outer_len);
  cmd.seq = static_cast<uint64_t>(seq);
  if (::ioctl(ctx->tpu_fd, EDGETPU_VII_LITEBUF_COMMAND, &cmd) == 0) {
    return 0;
  }
  if (out_errno) *out_errno = errno;
  return -1;
#else
  (void)outer_buf;
  (void)outer_len;
  (void)seq;
  if (out_errno) *out_errno = ENOSYS;
  return -1;
#endif
}

int device_ioctl_pop_resp_locked(freetpu_context* ctx,
                                 uint8_t resp_buf[LITEBUF_VII_RESPONSE_BYTES],
                                 uint64_t* out_seq,
                                 uint16_t* out_code,
                                 int* out_errno) {
  if (ctx->test_hooks && ctx->test_hooks->pop_resp) {
    return ctx->test_hooks->pop_resp(
        ctx, resp_buf, out_seq, out_code, out_errno, ctx->test_hooks->user_data);
  }
#if defined(__linux__)
  struct edgetpu_vii_litebuf_response_ioctl r {};
  r.litebuf_address = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(resp_buf));
  if (::ioctl(ctx->tpu_fd, EDGETPU_VII_LITEBUF_RESPONSE, &r) == 0) {
    if (out_seq) *out_seq = r.seq;
    if (out_code) *out_code = r.code;
    return 0;
  }
  if (out_errno) *out_errno = errno;
  return -1;
#else
  (void)resp_buf;
  (void)out_seq;
  (void)out_code;
  if (out_errno) *out_errno = ENOSYS;
  return -1;
#endif
}

// Pop one VII response from kernel and either deliver to `target_seq` or stash in
// the matching in-flight CreditSlot (handles out-of-order completions safely).
// Returns:
//   1  = matched target_seq (written to target_resp / target_code)
//   0  = popped and stashed another slot's response (caller should keep draining)
//  -1  = queue empty (ENOENT / EAGAIN)
//  -2  = fatal ioctl error (out_err populated)
int pop_and_demux_one_locked(freetpu_context* ctx,
                             bool has_target,
                             uint32_t target_seq,
                             struct litebuf_vii_parsed_response* target_resp,
                             uint16_t* target_code,
                             std::string* out_err) {
  uint8_t resp_buf[LITEBUF_VII_RESPONSE_BYTES]{};
  uint64_t r_seq = 0;
  uint16_t r_code = 0;

  while (true) {
    int e = 0;
    if (device_ioctl_pop_resp_locked(ctx, resp_buf, &r_seq, &r_code, &e) == 0) {
      break;
    }
    if (e == EINTR) {
      continue;  // Retry interrupted response probe instead of reporting empty queue
    }
    if (e == ENOENT || e == EAGAIN) return -1;
    if (out_err) {
      *out_err = "EDGETPU_VII_LITEBUF_RESPONSE failed errno=" + std::to_string(e);
    }
    return -2;
  }

  struct litebuf_vii_parsed_response parsed =
      litebuf_parse_vii_response(resp_buf, sizeof(resp_buf));
  uint64_t now_ns = device_now_ns(ctx);

  if (has_target && r_seq == static_cast<uint64_t>(target_seq)) {
    if (target_resp) *target_resp = parsed;
    if (target_code) *target_code = r_code;
    return 1;
  }

  // Demux into matching in-flight async credit slot
  for (uint32_t i = 0; i < ctx->credit_size; ++i) {
    CreditSlot& slot = ctx->credits[i];
    if (slot.state == CreditSlot::IN_FLIGHT &&
        static_cast<uint64_t>(slot.seq) == r_seq) {
      slot.complete_time_ns = now_ns;
      slot.vii_resp_code = r_code;
      if (r_code != 0) {
        slot.state = CreditSlot::FAILED;
        slot.error_status = FREETPU_ERR_FW_ERROR;
        slot.error_msg = "Firmware returned non-zero VII code=" + std::to_string(r_code);
      } else if (!parsed.valid) {
        slot.state = CreditSlot::FAILED;
        slot.error_status = FREETPU_ERR_FW_ERROR;
        slot.error_msg = "Invalid ViiResponse Litebuf payload";
      } else if (parsed.response_type == LITEBUF_VII_RESP_ERROR) {
        slot.state = CreditSlot::FAILED;
        slot.error_status = FREETPU_ERR_FW_ERROR;
        slot.error_msg = "ViiResponse ERROR code=" + std::to_string(parsed.error_code);
      } else if (parsed.response_type != LITEBUF_VII_RESP_EXECUTE) {
        slot.state = CreditSlot::FAILED;
        slot.error_status = FREETPU_ERR_FW_ERROR;
        slot.error_msg = "Unexpected ViiResponse type=" + std::to_string(parsed.response_type);
      } else {
        slot.state = CreditSlot::COMPLETED;
        slot.hw_execution_us = parsed.execution_us;
        slot.error_status = FREETPU_OK;
      }
      return 0;
    }
  }
  return 0;
}

freetpu_status_t poll_eventfds_locked(freetpu_context* ctx, uint64_t deadline_ns,
                                 std::string* err) {
  uint64_t now_ns = device_now_ns(ctx);
  if (now_ns >= deadline_ns) {
    if (err) *err = "Timed out waiting for VII response";
    return FREETPU_ERR_TIMEOUT;
  }
  const uint64_t rem_ns = deadline_ns - now_ns;
  constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
  uint64_t rem_ms_u64 = (rem_ns > kMaxU64 - 999999ULL)
                            ? (kMaxU64 / 1000000ULL)
                            : ((rem_ns + 999999ULL) / 1000000ULL);
  if (rem_ms_u64 < 1ULL) rem_ms_u64 = 1ULL;
  if (rem_ms_u64 > static_cast<uint64_t>(INT_MAX)) {
    rem_ms_u64 = static_cast<uint64_t>(INT_MAX);
  }
  const int rem_ms = static_cast<int>(rem_ms_u64);

  int prc = 0;
  int poll_errno = 0;
  bool resp_ready = false;
  bool err_ready = false;

  if (ctx->test_hooks && ctx->test_hooks->poll_fds) {
    prc = ctx->test_hooks->poll_fds(
        ctx, rem_ms, &resp_ready, &err_ready, &poll_errno, ctx->test_hooks->user_data);
  } else {
#if defined(__linux__)
    struct pollfd pfds[2] = {{ctx->resp_efd, POLLIN, 0}, {ctx->err_efd, POLLIN, 0}};
    prc = ::poll(pfds, 2, rem_ms);
    if (prc < 0) {
      poll_errno = errno;
    } else if (prc > 0) {
      if (pfds[1].revents & POLLIN) {
        uint64_t val = 0;
        if (::read(ctx->err_efd, &val, sizeof(val)) > 0) {
          err_ready = true;
        }
      }
      if (pfds[0].revents & POLLIN) {
        uint64_t val = 0;
        ssize_t unused = ::read(ctx->resp_efd, &val, sizeof(val));
        (void)unused;
        resp_ready = true;
      }
    }
#else
    if (err) *err = "Hardware poll requires Linux/Android";
    return FREETPU_ERR_UNSUPPORTED;
#endif
  }

  if (prc < 0) {
    if (poll_errno == EINTR) return FREETPU_OK;
    if (err) *err = "poll(resp_efd) failed errno=" + std::to_string(poll_errno);
    return FREETPU_ERR_IOCTL;
  }
  if (prc == 0) {
    if (device_now_ns(ctx) >= deadline_ns) {
      if (err) *err = "poll(resp_efd) timed out";
      return FREETPU_ERR_TIMEOUT;
    }
    return FREETPU_OK;  // Clock has not reached deadline_ns yet; caller re-probes & continues
  }
  if (err_ready) {
    if (err) *err = "EdgeTPU fatal error eventfd signaled";
    return FREETPU_ERR_DEVICE;
  }
  (void)resp_ready;
  return FREETPU_OK;
}

freetpu_status_t device_release_fw_wakelock_locked(freetpu_context* ctx, uint32_t timeout_ms) {
  if (!ctx || !ctx->fw_wakelock_held) return FREETPU_OK;
  uint8_t outer_wl[64]{};
  size_t wl_len = litebuf_build_vii_wakelock(
      outer_wl, sizeof(outer_wl), 0,
      ctx->fw_wakelock_core, ctx->fw_wakelock_mem, ctx->fw_wakelock_bitset);
  if (wl_len == 0u) return FREETPU_ERR_OVERFLOW;
  if (ctx->test_hooks && ctx->test_hooks->on_wakelock_before_rpc) {
    ctx->test_hooks->on_wakelock_before_rpc(ctx, false, ctx->test_hooks->user_data);
  }
  struct litebuf_vii_parsed_response resp {};
  uint16_t code = 0;
  freetpu_status_t st = device_submit_control(ctx, outer_wl, wl_len, &resp, &code, timeout_ms);
  if (st == FREETPU_OK) {
    ctx->fw_wakelock_held = false;
    ctx->fw_wakelock_core = 0u;
    ctx->fw_wakelock_mem = 0u;
    ctx->fw_wakelock_bitset = 0u;
  }
  return st;
}

void collect_reapable_abandoned_slots_locked(freetpu_context* ctx,
                                             bool allow_mock_inflight,
                                             std::vector<CachedGraph*>* reaped_entries,
                                             std::vector<freetpu_buffer*>* reaped_bufs) {
  for (uint32_t i = 0; i < ctx->credit_size; ++i) {
    CreditSlot& s = ctx->credits[i];
    const bool ready =
        (s.state == CreditSlot::COMPLETED || s.state == CreditSlot::FAILED ||
         (allow_mock_inflight && s.state == CreditSlot::IN_FLIGHT));
    if (s.abandoned && ready) {
      if (s.graph_entry) reaped_entries->push_back(s.graph_entry);
      for (freetpu_buffer* rb : s.retired_bufs) {
        if (rb) reaped_bufs->push_back(rb);
      }
      s.retired_bufs.clear();
      s.state = CreditSlot::FREE;
      s.abandoned = false;
      s.handle = 0;
      s.seq = 0;
      s.graph_entry = nullptr;
      s.error_msg.clear();
      if (ctx->inflight_count > 0u) ctx->inflight_count -= 1u;
    }
  }
}

freetpu_status_t device_wait_handle_until(freetpu_context* ctx,
                                     freetpu_exec_handle_t handle,
                                     uint64_t deadline_ns,
                                     freetpu_invoke_stats_t* out_stats);

}  // namespace

freetpu_status_t device_open(freetpu_context* ctx) {
  ctx->detected_target = freetpu_detect_target();
  if (ctx->mock_mode) {
    if (ctx->detected_target == FREETPU_TARGET_UNKNOWN) {
      ctx->detected_target = FREETPU_TARGET_BUENOS_A0;
    }
    ctx->credit_size =
        (ctx->cfg.max_inflight > 0 && ctx->cfg.max_inflight <= FREETPU_MAX_CREDITS)
            ? ctx->cfg.max_inflight
            : FREETPU_MAX_CREDITS;
    ctx->fw_major = 1u;
    ctx->fw_minor = 1u;
    ctx->fw_vii = 3u;
    ctx->fw_kci = 3u;
    return init_credit_slots(ctx);
  }

  if (context_is_southbound(ctx)) {
    ctx->credit_size = 1u;
    freetpu_status_t st = ctx->transport_ops->open(ctx);
    if (st != FREETPU_OK) {
      return st;
    }
    ctx->credits[0] = CreditSlot{};
    return FREETPU_OK;
  }

#if defined(__linux__)
  ctx->tpu_fd = ::open(ctx->device_path.c_str(), O_RDWR | O_CLOEXEC);
  if (ctx->tpu_fd < 0) {
    set_last_error(ctx, "open(" + ctx->device_path + ") failed errno=" +
                            std::to_string(errno));
    return FREETPU_ERR_DEVICE;
  }
  ctx->dma_heap_fd = ::open(ctx->dma_heap_path.c_str(), O_RDONLY | O_CLOEXEC);

  struct edgetpu_interface_version_ioctl iface {};
  if (::ioctl(ctx->tpu_fd, EDGETPU_GET_INTERFACE_VERSION, &iface) == 0) {
    ctx->iface_major = iface.version_major;
    ctx->iface_minor = iface.version_minor;
    iface.version_build[sizeof(iface.version_build) - 1] = '\0';
    std::snprintf(ctx->iface_build, sizeof(ctx->iface_build), "%s", iface.version_build);
  }

  uint64_t dev_credits = FREETPU_MAX_CREDITS;
  if (::ioctl(ctx->tpu_fd, EDGETPU_GET_CREDIT_SIZE, &dev_credits) != 0) {
    dev_credits = 8u;  // AOSP fallback if ENOTTY
  }
  if (dev_credits == 0u || dev_credits > FREETPU_MAX_CREDITS) {
    dev_credits = FREETPU_MAX_CREDITS;
  }
  uint32_t req_credits =
      (ctx->cfg.max_inflight > 0) ? ctx->cfg.max_inflight : static_cast<uint32_t>(dev_credits);
  ctx->credit_size = std::min<uint32_t>(req_credits, static_cast<uint32_t>(dev_credits));
  if (ctx->credit_size < 1u) ctx->credit_size = 1u;

  struct edgetpu_mailbox_attr attr {};
  attr.cmd_queue_size = 24;
  attr.resp_queue_size = 12;
  attr.sizeof_cmd = 48;
  attr.sizeof_resp = 24;
  attr.priority = 8;
  attr.cmdq_tail_doorbell = 1;
  attr.partition_type = 0;
  attr.client_priv = 1;
  if (::ioctl(ctx->tpu_fd, EDGETPU_CREATE_GROUP, &attr) != 0) {
    set_last_error(ctx, "EDGETPU_CREATE_GROUP failed errno=" + std::to_string(errno));
    device_close(ctx);
    return FREETPU_ERR_IOCTL;
  }

  ctx->resp_efd = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  ctx->err_efd = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  if (ctx->resp_efd < 0 || ctx->err_efd < 0) {
    set_last_error(ctx, "eventfd creation failed errno=" + std::to_string(errno));
    device_close(ctx);
    return FREETPU_ERR_DEVICE;
  }

  struct edgetpu_event_register ev0 {
      EDGETPU_EVENT_RESPDATA, static_cast<__u32>(ctx->resp_efd)};
  if (::ioctl(ctx->tpu_fd, EDGETPU_SET_EVENTFD, &ev0) != 0) {
    set_last_error(ctx, "EDGETPU_SET_EVENTFD(RESPDATA) failed errno=" +
                            std::to_string(errno));
    device_close(ctx);
    return FREETPU_ERR_IOCTL;
  }
  struct edgetpu_event_register ev1 {
      EDGETPU_EVENT_FATAL_ERROR, static_cast<__u32>(ctx->err_efd)};
  ::ioctl(ctx->tpu_fd, EDGETPU_SET_EVENTFD, &ev1);

  if (::ioctl(ctx->tpu_fd, EDGETPU_ACQUIRE_WAKE_LOCK) != 0) {
    set_last_error(ctx, "EDGETPU_ACQUIRE_WAKE_LOCK failed errno=" +
                            std::to_string(errno));
    device_close(ctx);
    return FREETPU_ERR_IOCTL;
  }
  ctx->wake_locked = true;

  struct edgetpu_fw_version fw {};
  if (::ioctl(ctx->tpu_fd, EDGETPU_FIRMWARE_VERSION, &fw) == 0) {
    ctx->fw_major = fw.major_version;
    ctx->fw_minor = fw.minor_version;
    ctx->fw_vii = fw.vii_version;
    ctx->fw_kci = fw.kci_version;
  }

  freetpu_status_t st = init_credit_slots(ctx);
  if (st != FREETPU_OK) {
    device_close(ctx);
    return st;
  }
  return FREETPU_OK;
#else
  set_last_error(ctx, "Hardware /dev/edgetpu-soc requires Linux/Android (use mock_mode=1 on host)");
  return FREETPU_ERR_UNSUPPORTED;
#endif
}

void device_release_fw_wakelock(freetpu_context* ctx) {
  if (!ctx || context_is_southbound(ctx)) return;
  std::lock_guard<std::mutex> wlk(ctx->wakelock_mu);
  uint32_t timeout_ms = 0u;
  {
    std::lock_guard<std::mutex> vlk(ctx->vii_mu);
    timeout_ms = ctx->cfg.timeout_ms;
  }
  (void)device_release_fw_wakelock_locked(ctx, timeout_ms);
}

void device_sync_fw_wakelock(freetpu_context* ctx) {
  if (!ctx || context_is_southbound(ctx)) return;
  std::lock_guard<std::mutex> wlk(ctx->wakelock_mu);
  for (int iter = 0; iter < 64; ++iter) {
    bool want_wl = false;
    uint8_t bitset = 0u;
    uint8_t core_ps = 0u;
    uint8_t mem_ps = 0u;
    uint32_t timeout_ms = 0u;
    {
      std::lock_guard<std::mutex> vlk(ctx->vii_mu);
      want_wl = ctx->fw_wakelock_enabled && (ctx->cfg.perf_mode >= 1u);
      const uint8_t cl = resolve_cluster_id(ctx, nullptr);
      bitset = static_cast<uint8_t>(1u << (cl & 7u));
      core_ps = ctx->cfg.core_power_state;
      mem_ps = ctx->cfg.mem_power_state;
      timeout_ms = ctx->cfg.timeout_ms;
    }

    if (!want_wl) {
      if (!ctx->fw_wakelock_held) return;
      if (device_release_fw_wakelock_locked(ctx, timeout_ms) != FREETPU_OK) {
        return;  // Keep held state intact when firmware release fails
      }
      continue;
    }

    if (ctx->fw_wakelock_held &&
        ctx->fw_wakelock_core == core_ps &&
        ctx->fw_wakelock_mem == mem_ps &&
        ctx->fw_wakelock_bitset == bitset) {
      return;
    }

    if (ctx->fw_wakelock_held) {
      if (device_release_fw_wakelock_locked(ctx, timeout_ms) != FREETPU_OK) {
        return;  // Keep existing held tuple intact if release fails
      }
    }

    uint8_t outer_wl[64]{};
    size_t wl_len = litebuf_build_vii_wakelock(
        outer_wl, sizeof(outer_wl), 1, core_ps, mem_ps, bitset);
    if (wl_len == 0u) return;

    if (ctx->test_hooks && ctx->test_hooks->on_wakelock_before_rpc) {
      ctx->test_hooks->on_wakelock_before_rpc(ctx, true, ctx->test_hooks->user_data);
    }

    struct litebuf_vii_parsed_response resp {};
    uint16_t code = 0;
    freetpu_status_t st = device_submit_control(
        ctx, outer_wl, wl_len, &resp, &code, timeout_ms);
    if (st != FREETPU_OK) return;

    ctx->fw_wakelock_held = true;
    ctx->fw_wakelock_core = core_ps;
    ctx->fw_wakelock_mem = mem_ps;
    ctx->fw_wakelock_bitset = bitset;
    // Re-read desired config under vii_mu in case another setter updated cfg during RPC.
  }
}

void device_close(freetpu_context* ctx) {
  if (!ctx) return;
  if (context_is_southbound(ctx)) {
    destroy_credit_slots(ctx);
    // Unregister pooled buffers before closing SouthBound so fds remain open
    // through thrUnregisterBuffer and thrContextDelete sees zero live buffers.
    buffer_pool_clear(ctx);
    ctx->transport_ops->close(ctx);
    return;
  }
  device_release_fw_wakelock(ctx);
#if defined(__linux__)
  if (!ctx->mock_mode) {
    if (ctx->wake_locked && ctx->tpu_fd >= 0) {
      ::ioctl(ctx->tpu_fd, EDGETPU_RELEASE_WAKE_LOCK);
      ctx->wake_locked = false;
    }
    if (ctx->err_efd >= 0) {
      ::close(ctx->err_efd);
      ctx->err_efd = -1;
    }
    if (ctx->resp_efd >= 0) {
      ::close(ctx->resp_efd);
      ctx->resp_efd = -1;
    }
    if (ctx->dma_heap_fd >= 0) {
      ::close(ctx->dma_heap_fd);
      ctx->dma_heap_fd = -1;
    }
    if (ctx->tpu_fd >= 0) {
      ::close(ctx->tpu_fd);
      ctx->tpu_fd = -1;
    }
  }
#endif
  destroy_credit_slots(ctx);
}

freetpu_status_t device_submit_control(freetpu_context* ctx,
                                  const void* outer_buf,
                                  size_t outer_len,
                                  struct litebuf_vii_parsed_response* parsed_out,
                                  uint16_t* resp_code_out,
                                  uint32_t timeout_ms) {
  if (!ctx || !outer_buf || outer_len < LITEBUF_HEADER_SIZE + sizeof(struct litebuf_vii_command_root)) {
    return FREETPU_ERR_INVALID_ARG;
  }
  if (parsed_out) std::memset(parsed_out, 0, sizeof(*parsed_out));
  if (resp_code_out) *resp_code_out = 0;

  std::lock_guard<std::mutex> lk(ctx->vii_mu);
  const uint32_t seq = alloc_seq_locked(ctx);

  if (!use_transport_path(ctx)) {
    // Validate outer Litebuf header & command root structurally
    const uint8_t* p = static_cast<const uint8_t*>(outer_buf);
    struct litebuf_header hdr {};
    struct litebuf_vii_command_root root {};
    std::memcpy(&hdr, p, sizeof(hdr));
    if (hdr.schema_id != LITEBUF_SCHEMA_RUNTIME_MESSAGES ||
        hdr.root_offset + sizeof(root) > outer_len) {
      set_last_error(ctx, "Mock control submit received malformed outer Litebuf header");
      return FREETPU_ERR_INVALID_ARG;
    }
    std::memcpy(&root, p + hdr.root_offset, sizeof(root));
    if (parsed_out) {
      parsed_out->valid = 1;
      parsed_out->fw_status_word = seq;
      if (root.union_type == LITEBUF_VII_CMD_REGISTER_MODEL) {
        parsed_out->response_type = LITEBUF_VII_RESP_REGISTER_MODEL;
        parsed_out->handle = ctx->next_mock_model_handle++;
      } else if (root.union_type == LITEBUF_VII_CMD_UNREGISTER_MODEL) {
        parsed_out->response_type = LITEBUF_VII_RESP_VOID_OK;
      } else if (root.union_type == LITEBUF_VII_CMD_EXECUTE) {
        parsed_out->response_type = LITEBUF_VII_RESP_EXECUTE;
        parsed_out->execution_us = 100u;
      } else {
        parsed_out->response_type = LITEBUF_VII_RESP_VOID_OK;
      }
    }
    return FREETPU_OK;
  }

#if !defined(__linux__)
  if (!has_transport_hooks(ctx)) {
    (void)timeout_ms;
    return FREETPU_ERR_UNSUPPORTED;
  }
#endif

  const uint32_t wait_ms = (timeout_ms > 0u) ? timeout_ms : ctx->cfg.timeout_ms;
  const uint64_t deadline_ns =
      add_ns_saturated(device_now_ns(ctx), static_cast<uint64_t>(wait_ms) * 1000000ULL);

  while (true) {
    int ioctl_errno = 0;
    if (device_ioctl_submit_cmd_locked(ctx, outer_buf, outer_len, seq, &ioctl_errno) == 0) {
      break;
    }
    if (ioctl_errno == EINTR) {
      if (device_now_ns(ctx) >= deadline_ns) {
        set_last_error(ctx, "EDGETPU_VII_LITEBUF_COMMAND(seq=" + std::to_string(seq) +
                                ") timed out on EINTR");
        return FREETPU_ERR_TIMEOUT;
      }
      continue;
    }
    if (ioctl_errno == EAGAIN) {
      // Opportunistically drain queued responses so mailbox backpressure can clear.
      std::string drain_err;
      int drc = pop_and_demux_one_locked(ctx, false, 0u, nullptr, nullptr, &drain_err);
      if (drc == -2) {
        set_last_error(ctx, drain_err);
        return FREETPU_ERR_IOCTL;
      }
      const uint64_t now_ns = device_now_ns(ctx);
      if (now_ns >= deadline_ns) {
        set_last_error(ctx, "EDGETPU_VII_LITEBUF_COMMAND(seq=" + std::to_string(seq) +
                                ") timed out on EAGAIN (queue full)");
        return FREETPU_ERR_BUSY;
      }
      if (drc == 0) {
        continue;
      }
      const uint64_t slice_deadline_ns =
          std::min<uint64_t>(deadline_ns, add_ns_saturated(now_ns, 1000000ULL));
      std::string perr;
      freetpu_status_t pst = poll_eventfds_locked(ctx, slice_deadline_ns, &perr);
      if (pst == FREETPU_ERR_IOCTL || pst == FREETPU_ERR_DEVICE || pst == FREETPU_ERR_UNSUPPORTED) {
        set_last_error(ctx, perr);
        return pst;
      }
      if (device_now_ns(ctx) >= deadline_ns) {
        set_last_error(ctx, "EDGETPU_VII_LITEBUF_COMMAND(seq=" + std::to_string(seq) +
                                ") timed out on EAGAIN (queue full)");
        return FREETPU_ERR_BUSY;
      }
      continue;
    }
    set_last_error(ctx, "EDGETPU_VII_LITEBUF_COMMAND(seq=" + std::to_string(seq) +
                            ") failed errno=" + std::to_string(ioctl_errno));
    return FREETPU_ERR_IOCTL;
  }

  while (true) {
    struct litebuf_vii_parsed_response parsed {};
    uint16_t code = 0;
    std::string err;
    int rc = pop_and_demux_one_locked(ctx, true, seq, &parsed, &code, &err);
    if (rc == 1) {
      if (resp_code_out) *resp_code_out = code;
      if (parsed_out) *parsed_out = parsed;
      if (code != 0) {
        set_last_error(ctx, "Firmware returned non-zero VII response code=" +
                                std::to_string(code));
        return FREETPU_ERR_FW_ERROR;
      }
      if (!parsed.valid) {
        set_last_error(ctx, "Invalid ViiResponse Litebuf payload");
        return FREETPU_ERR_FW_ERROR;
      }
      if (parsed.response_type == LITEBUF_VII_RESP_ERROR) {
        set_last_error(ctx, "ViiResponse ERROR code=" +
                                std::to_string(parsed.error_code));
        return FREETPU_ERR_FW_ERROR;
      }
      return FREETPU_OK;
    }
    if (rc == 0) {
      continue;  // Stashed an unrelated async slot response; keep draining
    }
    if (rc == -2) {
      set_last_error(ctx, err);
      return FREETPU_ERR_IOCTL;
    }

    freetpu_status_t pst = poll_eventfds_locked(ctx, deadline_ns, &err);
    if (pst != FREETPU_OK) {
      set_last_error(ctx, err);
      return pst;
    }
  }
}

freetpu_status_t device_submit_execute_async(freetpu_context* ctx,
                                        CachedGraph* entry,
                                        freetpu_buffer* const* inputs,
                                        uint32_t num_inputs,
                                        freetpu_buffer* const* outputs,
                                        uint32_t num_outputs,
                                        freetpu_exec_handle_t* out_handle,
                                        const freetpu_buffer* override_params) {
  if (!ctx || !entry || !out_handle) return FREETPU_ERR_INVALID_ARG;
  *out_handle = 0;

  if (num_inputs != entry->parsed.input_sizes.size() ||
      num_outputs != entry->parsed.output_sizes.size()) {
    set_last_error(ctx, "Input/output tensor count mismatch against .dgc0 executable");
    return FREETPU_ERR_INVALID_ARG;
  }

  if (context_is_southbound(ctx)) {
    if (override_params != nullptr) {
      set_last_error(ctx, "SouthBound transport does not support VII override_params; "
                          "pass dynamic weights as an input buffer");
      return FREETPU_ERR_UNSUPPORTED;
    }
    if (!entry->transport_model) {
      set_last_error(ctx, "Graph is not loaded on SouthBound transport");
      return FREETPU_ERR_DEVICE;
    }
    if (entry->southbound_tainted) {
      set_last_error(ctx, "Graph was involved in an uncertain SouthBound execution failure "
                          "and cannot be reused");
      return FREETPU_ERR_DEVICE;
    }
    uint64_t in_handles[FREETPU_MAX_GRAPH_IO]{};
    uint64_t out_handles[FREETPU_MAX_GRAPH_IO]{};
    for (uint32_t i = 0; i < num_inputs; ++i) {
      if (!inputs || !inputs[i] || inputs[i]->ctx != ctx ||
          !inputs[i]->slab.southbound_registered) {
        return FREETPU_ERR_INVALID_ARG;
      }
      if (inputs[i]->slab.southbound_tainted) {
        set_last_error(ctx, "Input buffer[" + std::to_string(i) +
                                "] was involved in an uncertain SouthBound execution failure "
                                "and cannot be reused");
        return FREETPU_ERR_DEVICE;
      }
      if (inputs[i]->requested_size < entry->parsed.input_sizes[i]) {
        set_last_error(ctx, "Input buffer[" + std::to_string(i) + "] smaller than .dgc0 requirement");
        return FREETPU_ERR_INVALID_ARG;
      }
      in_handles[i] = inputs[i]->slab.iova;
    }
    for (uint32_t i = 0; i < num_outputs; ++i) {
      if (!outputs || !outputs[i] || outputs[i]->ctx != ctx ||
          !outputs[i]->slab.southbound_registered) {
        return FREETPU_ERR_INVALID_ARG;
      }
      if (outputs[i]->slab.southbound_tainted) {
        set_last_error(ctx, "Output buffer[" + std::to_string(i) +
                                "] was involved in an uncertain SouthBound execution failure "
                                "and cannot be reused");
        return FREETPU_ERR_DEVICE;
      }
      if (outputs[i]->requested_size < entry->parsed.output_sizes[i]) {
        set_last_error(ctx, "Output buffer[" + std::to_string(i) + "] smaller than .dgc0 requirement");
        return FREETPU_ERR_INVALID_ARG;
      }
      out_handles[i] = outputs[i]->slab.iova;
    }

    CreditSlot* slot = nullptr;
    freetpu_exec_handle_t handle = 0u;
    uint32_t seq = 0u;
    {
      std::lock_guard<std::mutex> lk(ctx->vii_mu);
      if (ctx->inflight_count >= ctx->credit_size) {
        set_last_error(ctx, "SouthBound execution credit occupied (max_inflight=" +
                                std::to_string(ctx->credit_size) + ")");
        return FREETPU_ERR_BUSY;
      }
      for (uint32_t i = 0; i < ctx->credit_size; ++i) {
        if (ctx->credits[i].state == CreditSlot::FREE) {
          slot = &ctx->credits[i];
          break;
        }
      }
      if (!slot) return FREETPU_ERR_BUSY;
      seq = alloc_seq_locked(ctx);
      handle = ctx->next_exec_handle++;
      slot->state = CreditSlot::IN_FLIGHT;
      slot->abandoned = false;
      slot->handle = handle;
      slot->seq = seq;
      slot->graph_entry = entry;
      slot->vii_resp_code = 0u;
      slot->error_status = FREETPU_OK;
      slot->error_msg.clear();
      ctx->inflight_count += 1u;
    }

    const uint64_t t0 = device_now_ns(ctx);
    bool run_uncertain = false;
    const freetpu_status_t rst = ctx->transport_ops->run_graph(
        ctx, entry->transport_model,
        num_inputs > 0u ? in_handles : nullptr, num_inputs,
        num_outputs > 0u ? out_handles : nullptr, num_outputs,
        &run_uncertain);
    const uint64_t t1 = device_now_ns(ctx);

    if (rst != FREETPU_OK) {
      if (run_uncertain) {
        // invoke() or wait() failed: it is unknown whether the TPU has stopped
        // accessing the attached buffers or model. Quarantine the graph (remove
        // from LRU cache and hold a pin) and taint/retain every input and output
        // buffer until SouthboundDevice teardown in freetpu_context_destroy().
        {
          std::lock_guard<std::mutex> clk(ctx->cache_mu);
          if (entry->in_cache) {
            ctx->cache_lru.erase(entry->lru_it);
            ctx->cache_map.erase(entry->key);
            entry->in_cache = false;
          }
          entry->southbound_tainted = true;
          entry->ref_count += 1u;
        }
        {
          std::lock_guard<std::mutex> rlk(ctx->southbound_retain_mu);
          ctx->southbound_tainted_graphs.push_back(entry);
          auto quarantine_buf = [&](freetpu_buffer* b) {
            if (!b || b->slab.southbound_tainted) return;
            b->slab.southbound_tainted = true;
            buffer_retain(b);
            ctx->southbound_tainted_buffers.push_back(b);
          };
          for (uint32_t i = 0; i < num_inputs; ++i) quarantine_buf(inputs[i]);
          for (uint32_t i = 0; i < num_outputs; ++i) quarantine_buf(outputs[i]);
        }
      }
      std::lock_guard<std::mutex> lk(ctx->vii_mu);
      slot->state = CreditSlot::FREE;
      slot->abandoned = false;
      slot->handle = 0u;
      slot->seq = 0u;
      slot->graph_entry = nullptr;
      slot->error_msg.clear();
      if (ctx->inflight_count > 0u) ctx->inflight_count -= 1u;
      return rst;
    }
    std::lock_guard<std::mutex> lk(ctx->vii_mu);
    slot->submit_time_ns = t0;
    slot->complete_time_ns = t1;
    slot->hw_execution_us = (t1 >= t0) ? ((t1 - t0) / 1000ULL) : 0u;
    slot->state = CreditSlot::COMPLETED;
    slot->error_status = FREETPU_OK;
    *out_handle = handle;
    return FREETPU_OK;
  }

  struct litebuf_dive_buffer_slice in_slices[FREETPU_MAX_GRAPH_IO]{};
  struct litebuf_dive_buffer_slice out_slices[FREETPU_MAX_GRAPH_IO]{};

  for (uint32_t i = 0; i < num_inputs; ++i) {
    if (!inputs || !inputs[i] || inputs[i]->ctx != ctx) return FREETPU_ERR_INVALID_ARG;
    if (inputs[i]->requested_size < entry->parsed.input_sizes[i]) {
      set_last_error(ctx, "Input buffer[" + std::to_string(i) + "] smaller than .dgc0 requirement");
      return FREETPU_ERR_INVALID_ARG;
    }
    in_slices[i].address = inputs[i]->slab.iova;
    in_slices[i].size_bytes = entry->parsed.input_sizes[i];
  }
  for (uint32_t i = 0; i < num_outputs; ++i) {
    if (!outputs || !outputs[i] || outputs[i]->ctx != ctx) return FREETPU_ERR_INVALID_ARG;
    if (outputs[i]->requested_size < entry->parsed.output_sizes[i]) {
      set_last_error(ctx, "Output buffer[" + std::to_string(i) + "] smaller than .dgc0 requirement");
      return FREETPU_ERR_INVALID_ARG;
    }
    out_slices[i].address = outputs[i]->slab.iova;
    out_slices[i].size_bytes = entry->parsed.output_sizes[i];
  }

  struct litebuf_dive_buffer_slice param_slice {};
  uint32_t param_count = 0;
  const freetpu_buffer* pbuf = override_params ? override_params : entry->params_buf;
  if (entry->parsed.has_params && pbuf) {
    param_slice.address = pbuf->slab.iova;
    param_slice.size_bytes = entry->parsed.ext_params.size;
    param_count = 1u;
  }

  uint8_t inner_exec[512]{};
  size_t inner_exec_len = litebuf_build_dive_execute(
      inner_exec, sizeof(inner_exec),
      in_slices, num_inputs,
      out_slices, num_outputs,
      param_count ? &param_slice : nullptr, param_count);
  if (inner_exec_len == 0u) {
    set_last_error(ctx, "Failed to serialize inner DIVE Execute Litebuf");
    return FREETPU_ERR_OVERFLOW;
  }

  const bool use_transport = use_transport_path(ctx);
  std::vector<CachedGraph*> reaped_entries;
  std::vector<freetpu_buffer*> reaped_bufs;
  {
    std::lock_guard<std::mutex> lk(ctx->vii_mu);
    if (use_transport) {
      bool has_abandoned = false;
      for (uint32_t i = 0; i < ctx->credit_size; ++i) {
        if (ctx->credits[i].state == CreditSlot::IN_FLIGHT && ctx->credits[i].abandoned) {
          has_abandoned = true;
          break;
        }
      }
      while (has_abandoned) {
        std::string rerr;
        if (pop_and_demux_one_locked(ctx, false, 0u, nullptr, nullptr, &rerr) != 0) break;
      }
    }
    collect_reapable_abandoned_slots_locked(ctx, !use_transport, &reaped_entries, &reaped_bufs);
  }
  if (!reaped_entries.empty()) {
    std::lock_guard<std::mutex> clk(ctx->cache_mu);
    for (CachedGraph* ge : reaped_entries) {
      graph_entry_unref_locked(ctx, ge);
    }
  }
  for (freetpu_buffer* rb : reaped_bufs) {
    freetpu_buffer_free(rb);
  }

  std::lock_guard<std::mutex> lk(ctx->vii_mu);
  if (ctx->inflight_count >= ctx->credit_size) {
    set_last_error(ctx, "All VII execution credits occupied (max_inflight=" +
                            std::to_string(ctx->credit_size) + ")");
    return FREETPU_ERR_BUSY;
  }

  // Find a FREE credit slot
  CreditSlot* slot = nullptr;
  for (uint32_t i = 0; i < ctx->credit_size; ++i) {
    if (ctx->credits[i].state == CreditSlot::FREE) {
      slot = &ctx->credits[i];
      break;
    }
  }
  if (!slot || !slot->exec_cmd_buf) {
    return FREETPU_ERR_BUSY;
  }

  freetpu_status_t wst = freetpu_buffer_write(slot->exec_cmd_buf, inner_exec, inner_exec_len, 0u);
  if (wst != FREETPU_OK) return wst;

  uint8_t cluster = resolve_cluster_id(ctx, &entry->parsed);
  uint8_t outer_exec[128]{};
  // Positional wire bytes +0x1c..+0x1f (per docs/baremetal-vii/dvfs_power_states.md):
  //   +0x1c = fw_priority, +0x1d = tpu_core_power_state,
  //   +0x1e = memory_power_state, +0x1f = qos_class
  size_t outer_exec_len = litebuf_build_vii_execute(
      outer_exec, sizeof(outer_exec),
      slot->exec_cmd_buf->slab.iova, static_cast<uint32_t>(inner_exec_len),
      entry->model_handle,
      ctx->fw_priority, ctx->cfg.core_power_state,
      ctx->cfg.mem_power_state, ctx->cfg.qos_class, cluster,
      LITEBUF_CORE_SESSION_NONE, ctx->cfg.priority);
  if (outer_exec_len == 0u) {
    set_last_error(ctx, "Failed to serialize outer VII Execute Litebuf");
    return FREETPU_ERR_OVERFLOW;
  }

  const uint32_t seq = alloc_seq_locked(ctx);
  const uint64_t now_ns = device_now_ns(ctx);

  if (use_transport) {
#if !defined(__linux__)
    if (!has_transport_hooks(ctx)) {
      return FREETPU_ERR_UNSUPPORTED;
    }
#endif
    while (true) {
      int ioctl_errno = 0;
      if (device_ioctl_submit_cmd_locked(ctx, outer_exec, outer_exec_len, seq, &ioctl_errno) == 0) {
        break;
      }
      if (ioctl_errno == EINTR) continue;
      if (ioctl_errno == EAGAIN) {
        set_last_error(ctx, "EDGETPU_VII_LITEBUF_COMMAND returned EAGAIN (queue full)");
        return FREETPU_ERR_BUSY;
      }
      set_last_error(ctx, "EDGETPU_VII_LITEBUF_COMMAND(seq=" + std::to_string(seq) +
                              ") failed errno=" + std::to_string(ioctl_errno));
      return FREETPU_ERR_IOCTL;
    }
  }

  const freetpu_exec_handle_t handle = ctx->next_exec_handle++;
  slot->state = CreditSlot::IN_FLIGHT;
  slot->abandoned = false;
  slot->handle = handle;
  slot->seq = seq;
  slot->graph_entry = entry;
  slot->submit_time_ns = now_ns;
  slot->complete_time_ns = 0;
  slot->hw_execution_us = use_transport ? 0u : 380u;
  slot->vii_resp_code = 0;
  slot->error_status = FREETPU_OK;
  slot->error_msg.clear();
  ctx->inflight_count += 1u;

  *out_handle = handle;
  return FREETPU_OK;
}

namespace {

freetpu_status_t device_wait_handle_until(freetpu_context* ctx,
                                     freetpu_exec_handle_t handle,
                                     uint64_t deadline_ns,
                                     freetpu_invoke_stats_t* out_stats) {
  if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
  if (!ctx || handle == 0u) return FREETPU_ERR_INVALID_ARG;

  const bool use_transport = use_transport_path(ctx);
  CachedGraph* completed_entry = nullptr;
  std::vector<CachedGraph*> reaped_entries;
  std::vector<freetpu_buffer*> retired_to_free;
  freetpu_status_t result = FREETPU_OK;
  freetpu_invoke_stats_t stats {};

  {
    std::lock_guard<std::mutex> lk(ctx->vii_mu);
    CreditSlot* slot = nullptr;
    for (uint32_t i = 0; i < ctx->credit_size; ++i) {
      if (ctx->credits[i].state != CreditSlot::FREE &&
          ctx->credits[i].handle == handle) {
        slot = &ctx->credits[i];
        break;
      }
    }
    if (!slot) {
      set_last_error(ctx, "Unknown or already-completed freetpu_exec_handle_t");
      return FREETPU_ERR_NOT_FOUND;
    }

    if (context_is_southbound(ctx)) {
      if (slot->state == CreditSlot::COMPLETED && slot->hw_execution_us > 0u) {
        if (ctx->ema_hw_us == 0u) {
          ctx->ema_hw_us = slot->hw_execution_us;
        } else {
          ctx->ema_hw_us = (ctx->ema_hw_us * 3u + slot->hw_execution_us) >> 2u;
        }
      }
    } else if (!use_transport) {
      slot->complete_time_ns = device_now_ns(ctx);
      slot->state = CreditSlot::COMPLETED;
      slot->vii_resp_code = 0;
      slot->error_status = FREETPU_OK;
    } else {
#if !defined(__linux__)
      if (!has_transport_hooks(ctx)) {
        (void)deadline_ns;
        return FREETPU_ERR_UNSUPPORTED;
      }
#endif
      const uint64_t wait_start_ns = device_now_ns(ctx);

      // Adaptive bounded user-space spin before poll(resp_efd):
      // eliminates 150-350 us kernel wake/schedule jitter when TPU finishes in 40-400 us
      // (covers both SmolLM2 ~266 us and Qwen2.5 SwiGLU ~215-350 us chunks),
      // while sleeping in poll() immediately for long ops (ema_hw_us >= 600 us),
      // spin_us == 0, or deterministic fake-clock tests.
      const bool fake_clock = (ctx->test_hooks && ctx->test_hooks->now_ns != nullptr);
      const bool allow_spin = !fake_clock && (ctx->spin_us > 0u) &&
                              (ctx->ema_hw_us == 0u || ctx->ema_hw_us < 600u);
      const uint64_t spin_deadline_ns = allow_spin
          ? std::min<uint64_t>(deadline_ns,
                               add_ns_saturated(wait_start_ns,
                                                static_cast<uint64_t>(ctx->spin_us) * 1000ULL))
          : 0u;
      bool used_poll = false;
      uint32_t spin_iters = 0u;

      while (slot->state == CreditSlot::IN_FLIGHT) {
        std::string err;
        int rc = pop_and_demux_one_locked(ctx, false, 0u, nullptr, nullptr, &err);
        if (rc == 0) {
          continue;  // Keep draining any ready responses
        }
        if (rc == -2) {
          set_last_error(ctx, err);
          return FREETPU_ERR_IOCTL;
        }
        if (slot->state != CreditSlot::IN_FLIGHT) break;

        if (allow_spin && !used_poll) {
          uint64_t now_ns = device_now_ns(ctx);
          if (now_ns < spin_deadline_ns) {
            ++spin_iters;
            // Pace non-blocking ioctl probes every ~4 us to avoid kernel lock contention
            // with the IRQ handler while catching completion within <= 4 us.
            const uint64_t next_probe_ns =
                std::min<uint64_t>(spin_deadline_ns, add_ns_saturated(now_ns, 4000ULL));
            while (device_now_ns(ctx) < next_probe_ns) {
#if defined(__aarch64__)
              asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
              asm volatile("pause" ::: "memory");
#endif
            }
            continue;
          }
        }

        used_poll = true;
        ctx->prof.poll_waits += 1u;
        freetpu_status_t pst = poll_eventfds_locked(ctx, deadline_ns, &err);
        if (pst != FREETPU_OK) {
          set_last_error(ctx, err);
          return pst;
        }
      }
      if (!used_poll && spin_iters > 0u) {
        ctx->prof.spin_hits += 1u;
      }
      if (slot->state == CreditSlot::COMPLETED && slot->hw_execution_us > 0u) {
        if (ctx->ema_hw_us == 0u) {
          ctx->ema_hw_us = slot->hw_execution_us;
        } else {
          ctx->ema_hw_us = (ctx->ema_hw_us * 3u + slot->hw_execution_us) >> 2u;
        }
      }
    }

    // Harvest slot & release credit
    result = (slot->state == CreditSlot::COMPLETED) ? FREETPU_OK : slot->error_status;
    const bool completed_ok = (result == FREETPU_OK);
    completed_entry = slot->graph_entry;
    stats.hw_execution_us = completed_ok ? slot->hw_execution_us : 0u;
    uint64_t dt_ns = (slot->complete_time_ns >= slot->submit_time_ns)
                         ? (slot->complete_time_ns - slot->submit_time_ns)
                         : 0u;
    stats.wall_time_us = dt_ns / 1000ULL;
    stats.seq = slot->seq;
    stats.model_handle = completed_entry ? completed_entry->model_handle : 0u;
    stats.vii_resp_code = slot->vii_resp_code;
    stats.flags = (!use_transport && ctx->mock_mode)
                      ? static_cast<uint16_t>(FREETPU_STAT_FLAG_MOCK)
                      : static_cast<uint16_t>(0u);
    stats.tiles_dispatched = completed_ok ? 1u : 0u;

    if (result != FREETPU_OK && !slot->error_msg.empty()) {
      set_last_error(ctx, slot->error_msg);
    }

    slot->state = CreditSlot::FREE;
    slot->abandoned = false;
    slot->handle = 0;
    slot->seq = 0;
    slot->graph_entry = nullptr;
    slot->error_msg.clear();
    retired_to_free = std::move(slot->retired_bufs);
    slot->retired_bufs.clear();
    if (ctx->inflight_count > 0u) ctx->inflight_count -= 1u;

    collect_reapable_abandoned_slots_locked(ctx, !use_transport, &reaped_entries, &retired_to_free);
  }

  // Release graph refs outside vii_mu to respect cache_mu -> vii_mu lock order
  if (completed_entry || !reaped_entries.empty()) {
    std::lock_guard<std::mutex> clk(ctx->cache_mu);
    if (completed_entry) graph_entry_unref_locked(ctx, completed_entry);
    for (CachedGraph* ge : reaped_entries) {
      graph_entry_unref_locked(ctx, ge);
    }
  }
  for (freetpu_buffer* rb : retired_to_free) {
    if (rb) freetpu_buffer_free(rb);
  }

  if (out_stats) *out_stats = stats;
  return result;
}

}  // namespace

freetpu_status_t device_wait_handle(freetpu_context* ctx,
                               freetpu_exec_handle_t handle,
                               uint32_t timeout_ms,
                               freetpu_invoke_stats_t* out_stats) {
  if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
  if (!ctx || handle == 0u) return FREETPU_ERR_INVALID_ARG;
  const uint32_t wait_ms = (timeout_ms > 0u) ? timeout_ms : ctx->cfg.timeout_ms;
  const uint64_t deadline_ns =
      add_ns_saturated(device_now_ns(ctx), static_cast<uint64_t>(wait_ms) * 1000000ULL);
  return device_wait_handle_until(ctx, handle, deadline_ns, out_stats);
}

bool device_try_wait_handle(freetpu_context* ctx,
                            freetpu_exec_handle_t handle,
                            freetpu_status_t* out_status,
                            freetpu_invoke_stats_t* out_stats) {
  if (!ctx || handle == 0u) {
    if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
    if (out_status) *out_status = FREETPU_ERR_INVALID_ARG;
    return true;
  }

  const bool use_transport = use_transport_path(ctx);
  CachedGraph* completed_entry = nullptr;
  std::vector<CachedGraph*> reaped_entries;
  std::vector<freetpu_buffer*> retired_to_free;
  freetpu_status_t result = FREETPU_OK;
  freetpu_invoke_stats_t stats {};

  {
    std::lock_guard<std::mutex> lk(ctx->vii_mu);
    CreditSlot* slot = nullptr;
    for (uint32_t i = 0; i < ctx->credit_size; ++i) {
      if (ctx->credits[i].state != CreditSlot::FREE &&
          ctx->credits[i].handle == handle) {
        slot = &ctx->credits[i];
        break;
      }
    }
    if (!slot) {
      set_last_error(ctx, "Unknown or already-completed freetpu_exec_handle_t");
      if (out_stats) std::memset(out_stats, 0, sizeof(*out_stats));
      if (out_status) *out_status = FREETPU_ERR_NOT_FOUND;
      return true;
    }

    if (context_is_southbound(ctx)) {
      if (slot->state == CreditSlot::IN_FLIGHT) {
        return false;
      }
      if (slot->state == CreditSlot::COMPLETED && slot->hw_execution_us > 0u) {
        if (ctx->ema_hw_us == 0u) {
          ctx->ema_hw_us = slot->hw_execution_us;
        } else {
          ctx->ema_hw_us = (ctx->ema_hw_us * 3u + slot->hw_execution_us) >> 2u;
        }
      }
    } else if (!use_transport) {
      slot->complete_time_ns = device_now_ns(ctx);
      slot->state = CreditSlot::COMPLETED;
      slot->vii_resp_code = 0;
      slot->error_status = FREETPU_OK;
    } else {
#if !defined(__linux__)
      if (!has_transport_hooks(ctx)) {
        return false;
      }
#endif
      while (slot->state == CreditSlot::IN_FLIGHT) {
        std::string err;
        int rc = pop_and_demux_one_locked(ctx, false, 0u, nullptr, nullptr, &err);
        if (rc == 0) continue;
        if (rc == -2) {
          // Keep the handle IN_FLIGHT so the caller's blocking wait / cleanup path
          // retains DMA buffer ownership and retires the slot cleanly.
          set_last_error(ctx, err);
          return false;
        }
        break;
      }
      if (slot->state == CreditSlot::IN_FLIGHT) {
        return false;
      }
      if (slot->state == CreditSlot::COMPLETED && slot->hw_execution_us > 0u) {
        if (ctx->ema_hw_us == 0u) {
          ctx->ema_hw_us = slot->hw_execution_us;
        } else {
          ctx->ema_hw_us = (ctx->ema_hw_us * 3u + slot->hw_execution_us) >> 2u;
        }
      }
    }

    result = (slot->state == CreditSlot::COMPLETED) ? FREETPU_OK : slot->error_status;
    const bool completed_ok = (result == FREETPU_OK);
    completed_entry = slot->graph_entry;
    stats.hw_execution_us = completed_ok ? slot->hw_execution_us : 0u;
    uint64_t dt_ns = (slot->complete_time_ns >= slot->submit_time_ns)
                         ? (slot->complete_time_ns - slot->submit_time_ns)
                         : 0u;
    stats.wall_time_us = dt_ns / 1000ULL;
    stats.seq = slot->seq;
    stats.model_handle = completed_entry ? completed_entry->model_handle : 0u;
    stats.vii_resp_code = slot->vii_resp_code;
    stats.flags = (!use_transport && ctx->mock_mode)
                      ? static_cast<uint16_t>(FREETPU_STAT_FLAG_MOCK)
                      : static_cast<uint16_t>(0u);
    stats.tiles_dispatched = completed_ok ? 1u : 0u;

    if (result != FREETPU_OK && !slot->error_msg.empty()) {
      set_last_error(ctx, slot->error_msg);
    }

    slot->state = CreditSlot::FREE;
    slot->abandoned = false;
    slot->handle = 0;
    slot->seq = 0;
    slot->graph_entry = nullptr;
    slot->error_msg.clear();
    retired_to_free = std::move(slot->retired_bufs);
    slot->retired_bufs.clear();
    if (ctx->inflight_count > 0u) ctx->inflight_count -= 1u;

    collect_reapable_abandoned_slots_locked(ctx, !use_transport, &reaped_entries, &retired_to_free);
  }

  if (completed_entry || !reaped_entries.empty()) {
    std::lock_guard<std::mutex> clk(ctx->cache_mu);
    if (completed_entry) graph_entry_unref_locked(ctx, completed_entry);
    for (CachedGraph* ge : reaped_entries) {
      graph_entry_unref_locked(ctx, ge);
    }
  }
  for (freetpu_buffer* rb : retired_to_free) {
    if (rb) freetpu_buffer_free(rb);
  }

  if (out_stats) *out_stats = stats;
  if (out_status) *out_status = result;
  return true;
}

freetpu_status_t device_wait_all(freetpu_context* ctx, uint32_t timeout_ms) {
  if (!ctx) return FREETPU_ERR_INVALID_ARG;
  const uint32_t wait_ms = (timeout_ms > 0u) ? timeout_ms : ctx->cfg.timeout_ms;
  const uint64_t deadline_ns =
      add_ns_saturated(device_now_ns(ctx), static_cast<uint64_t>(wait_ms) * 1000000ULL);

  freetpu_status_t first_err = FREETPU_OK;
  std::vector<freetpu_exec_handle_t> skipped_handles;
  while (true) {
    freetpu_exec_handle_t next_handle = 0;
    {
      std::lock_guard<std::mutex> lk(ctx->vii_mu);
      // Prefer already-finished slots before blocking on IN_FLIGHT slots.
      for (int pass = 0; pass < 2 && next_handle == 0u; ++pass) {
        for (uint32_t i = 0; i < ctx->credit_size; ++i) {
          const CreditSlot& s = ctx->credits[i];
          if (s.state == CreditSlot::FREE) continue;
          const bool finished = (s.state == CreditSlot::COMPLETED || s.state == CreditSlot::FAILED);
          if ((pass == 0) != finished) continue;
          if (std::find(skipped_handles.begin(), skipped_handles.end(), s.handle) !=
              skipped_handles.end()) {
            continue;
          }
          next_handle = s.handle;
          break;
        }
      }
    }
    if (next_handle == 0u) break;
    if (ctx->test_hooks && ctx->test_hooks->on_wait_all_before_wait) {
      ctx->test_hooks->on_wait_all_before_wait(ctx, next_handle, ctx->test_hooks->user_data);
    }
    freetpu_status_t st = device_wait_handle_until(ctx, next_handle, deadline_ns, nullptr);
    if (st == FREETPU_ERR_NOT_FOUND) {
      // Another waiter concurrently harvested this handle; not an error.
      continue;
    }
    if (st != FREETPU_OK) {
      if (first_err == FREETPU_OK) first_err = st;
      // Do not re-select stalled/failed IN_FLIGHT handles; preserve DMA ownership intact.
      skipped_handles.push_back(next_handle);
    }
  }
  return first_err;
}

bool device_attach_inflight_buffers(freetpu_context* ctx,
                                    freetpu_exec_handle_t handle,
                                    std::initializer_list<freetpu_buffer*> bufs) {
  if (!ctx || handle == 0u) return false;
  CachedGraph* reaped_entry = nullptr;
  std::vector<freetpu_buffer*> reaped_bufs;
  {
    std::lock_guard<std::mutex> lk(ctx->vii_mu);
    CreditSlot* slot = nullptr;
    for (uint32_t i = 0; i < ctx->credit_size; ++i) {
      if (ctx->credits[i].state != CreditSlot::FREE &&
          ctx->credits[i].handle == handle) {
        slot = &ctx->credits[i];
        break;
      }
    }
    if (!slot) return false;
    slot->abandoned = true;
    for (freetpu_buffer* b : bufs) {
      if (!b) continue;
      if (std::find(slot->retired_bufs.begin(), slot->retired_bufs.end(), b) ==
          slot->retired_bufs.end()) {
        buffer_retain(b);
        slot->retired_bufs.push_back(b);
      }
    }
    if (slot->state == CreditSlot::COMPLETED || slot->state == CreditSlot::FAILED) {
      reaped_entry = slot->graph_entry;
      reaped_bufs = std::move(slot->retired_bufs);
      slot->retired_bufs.clear();
      slot->state = CreditSlot::FREE;
      slot->abandoned = false;
      slot->handle = 0;
      slot->seq = 0;
      slot->graph_entry = nullptr;
      slot->error_msg.clear();
      if (ctx->inflight_count > 0u) ctx->inflight_count -= 1u;
    }
  }
  if (reaped_entry) {
    std::lock_guard<std::mutex> clk(ctx->cache_mu);
    graph_entry_unref_locked(ctx, reaped_entry);
  }
  for (freetpu_buffer* rb : reaped_bufs) {
    if (rb) freetpu_buffer_free(rb);
  }
  return true;
}

}  // namespace ob

namespace {

bool read_env_u8(const char* name, uint8_t* out) {
  const char* s = std::getenv(name);
  if (!s || !s[0]) return false;
  char* end = nullptr;
  unsigned long v = std::strtoul(s, &end, 0);
  if (end == s || v > 255ul) return false;
  *out = static_cast<uint8_t>(v);
  return true;
}

bool read_env_u32(const char* name, uint32_t* out) {
  const char* s = std::getenv(name);
  if (!s || !s[0]) return false;
  char* end = nullptr;
  unsigned long v = std::strtoul(s, &end, 0);
  if (end == s || v > 0xfffffffful) return false;
  *out = static_cast<uint32_t>(v);
  return true;
}

bool read_env_flag(const char* name, bool default_val) {
  const char* s = std::getenv(name);
  if (!s || !s[0]) return default_val;
  return (s[0] != '0');
}

bool read_env_opt_in_one(const char* name) {
  const char* s = std::getenv(name);
  return (s != nullptr && s[0] == '1');
}

struct ObPowerProfile {
  uint8_t fw_priority;           // Execute +0x1c (default 0x0b; 0x00..0x01 foreground peak)
  uint8_t tpu_core_power_state;  // Execute +0x1d & WakeLock +0x02 (0x03..0x19; >=0x1a rejected)
  uint8_t memory_power_state;    // Execute +0x1e & WakeLock +0x03 (0x01..0x15; >=0x16 rejected)
  uint8_t qos_class;             // Execute +0x1f ({0,1,2,4,5}; 3 invalid)
};

// Silicon-verified Tensor G5 (buenos_a0 / rango) power profiles (docs/baremetal-vii/dvfs_power_states.md):
//   0: MIN      (  38.4 MHz, sleep OPP, no FW WakeLock)
//   1: LOW      (  mid OPP,  + FW WakeLock)
//   2: BALANCED (1113.6 MHz, + FW WakeLock)
//   3: HIGH     (1113-1286 MHz, + FW WakeLock)
//   4: MAX      (1286.4 MHz, mem=0x0d, 983.6 INT8 GOPS on 64x1536x1536)
//   5: PEAK     (1286.4 MHz, mem=0x15, 27.59 GB/s, 152 us / 0.482 ms sync wall)
static constexpr ObPowerProfile kObPowerProfiles[6] = {
    {0x0bu, 0x03u, 0x01u, 0x01u},
    {0x0bu, 0x0cu, 0x09u, 0x01u},
    {0x0bu, 0x16u, 0x0du, 0x01u},
    {0x0bu, 0x16u, 0x15u, 0x01u},
    {0x00u, 0x19u, 0x0du, 0x01u},
    {0x01u, 0x19u, 0x15u, 0x02u},
};

void apply_perf_mode_to_cfg(freetpu_config_t* cfg, uint32_t perf_mode, uint8_t* out_fw_prio) {
  if (!cfg) return;
  if (perf_mode > 5u) perf_mode = 5u;
  cfg->perf_mode = static_cast<uint8_t>(perf_mode);
  const ObPowerProfile& p = kObPowerProfiles[perf_mode];
  cfg->core_power_state = p.tpu_core_power_state;
  cfg->mem_power_state = p.memory_power_state;
  cfg->qos_class = p.qos_class;
  if (out_fw_prio) *out_fw_prio = p.fw_priority;
}

}  // namespace

extern "C" {

int freetpu_is_available(void) {
#if defined(__linux__)
  const int tpu_fd = ::open("/dev/edgetpu-soc", O_RDWR | O_CLOEXEC);
  if (tpu_fd < 0) {
    return 0;
  }
  ::close(tpu_fd);
  const int heap_fd = ::open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
  if (heap_fd < 0) {
    return 0;
  }
  ::close(heap_fd);
  return 1;
#else
  return 0;
#endif
}

freetpu_config_t freetpu_config_default(void) {
  freetpu_config_t cfg {};
  cfg.struct_size = static_cast<uint32_t>(sizeof(freetpu_config_t));
  cfg.mock_mode = 0;
  cfg.device_path = "/dev/edgetpu-soc";
  cfg.dma_heap_path = "/dev/dma_heap/system";
  cfg.max_inflight = FREETPU_MAX_CREDITS;
  cfg.graph_cache_capacity = ob::kDefaultGraphCacheCapacity;
  cfg.buffer_pool_max_bytes = static_cast<uint32_t>(ob::kDefaultBufferPoolMaxBytes);
  cfg.timeout_ms = ob::kDefaultTimeoutMs;
  cfg.cluster_id = 0u;  // 0 -> use .dgc0 cluster_id
  cfg.priority = 0u;
  apply_perf_mode_to_cfg(&cfg, 5u, nullptr);  // Default: 1286.4 MHz peak OPP
  return cfg;
}

freetpu_status_t freetpu_context_create(const freetpu_config_t* config, freetpu_context_t** out_ctx) {
  if (!out_ctx) return FREETPU_ERR_INVALID_ARG;
  *out_ctx = nullptr;

  bool cluster_overridden = false;
  const freetpu_config_t def = freetpu_config_default();
  freetpu_config_t eff = def;
  uint8_t fw_prio = kObPowerProfiles[5].fw_priority;
  if (config) {
    eff.mock_mode = config->mock_mode;
    if (config->device_path && config->device_path[0]) eff.device_path = config->device_path;
    if (config->dma_heap_path && config->dma_heap_path[0]) eff.dma_heap_path = config->dma_heap_path;
    if (config->max_inflight > 0u) eff.max_inflight = config->max_inflight;
    if (config->graph_cache_capacity > 0u) eff.graph_cache_capacity = config->graph_cache_capacity;
    if (config->buffer_pool_max_bytes > 0u) eff.buffer_pool_max_bytes = config->buffer_pool_max_bytes;
    if (config->timeout_ms > 0u) eff.timeout_ms = config->timeout_ms;
    const bool from_default_struct = (config->struct_size == sizeof(freetpu_config_t));
    if (config->perf_mode != 0u) {
      apply_perf_mode_to_cfg(&eff, config->perf_mode, &fw_prio);
    } else if (from_default_struct) {
      apply_perf_mode_to_cfg(&eff, 0u, &fw_prio);
    }
    if (config->core_power_state != 0u && config->core_power_state != def.core_power_state) {
      eff.core_power_state = config->core_power_state;
    }
    if (config->mem_power_state != 0u && config->mem_power_state != def.mem_power_state) {
      eff.mem_power_state = config->mem_power_state;
    }
    if (config->qos_class != 0u && config->qos_class != def.qos_class) {
      eff.qos_class = config->qos_class;
    }
    eff.cluster_id = config->cluster_id;
    if (config->cluster_id != 0u) {
      cluster_overridden = true;
    }
    eff.priority = config->priority;
  }
  // Environment overrides take precedence over struct defaults for A/B benchmarking
  uint8_t env_pm = 0u;
  if (read_env_u8("FREETPU_PERF_MODE", &env_pm)) {
    apply_perf_mode_to_cfg(&eff, env_pm, &fw_prio);
  }
  read_env_u8("FREETPU_FW_PRIORITY", &fw_prio);
  read_env_u8("FREETPU_CORE_POWER_STATE", &eff.core_power_state);
  read_env_u8("FREETPU_MEM_POWER_STATE", &eff.mem_power_state);
  read_env_u8("FREETPU_QOS_CLASS", &eff.qos_class);
  if (read_env_u8("FREETPU_CLUSTER_ID", &eff.cluster_id)) {
    cluster_overridden = true;
  }
  read_env_u8("FREETPU_PRIORITY", &eff.priority);

  bool wl_enabled = true;
  uint8_t env_wl = 1u;
  if (read_env_u8("FREETPU_WAKELOCK", &env_wl)) {
    wl_enabled = (env_wl != 0u);
  }

  ob::TransportKind req_transport = ob::TransportKind::Direct;
  if (const char* t_env = std::getenv("FREETPU_TRANSPORT"); t_env && t_env[0]) {
    if (std::strcmp(t_env, "direct") == 0) {
      req_transport = ob::TransportKind::Direct;
    } else if (std::strcmp(t_env, "southbound") == 0) {
      req_transport = ob::TransportKind::Southbound;
    } else {
      return FREETPU_ERR_INVALID_ARG;
    }
  }
  if (eff.mock_mode == 0 && req_transport == ob::TransportKind::Southbound) {
    if (!ob::southbound_is_compiled_in() || !ob::southbound_transport_ops()) {
      return FREETPU_ERR_UNSUPPORTED;
    }
  }

  freetpu_context* ctx = new (std::nothrow) freetpu_context();
  if (!ctx) return FREETPU_ERR_NO_MEMORY;

  ctx->cfg = eff;
  if (eff.mock_mode == 0 && req_transport == ob::TransportKind::Southbound) {
    ctx->transport = ob::TransportKind::Southbound;
    ctx->transport_ops = ob::southbound_transport_ops();
    if (const char* sb_lib = std::getenv("FREETPU_SOUTHBOUND_LIB"); sb_lib && sb_lib[0]) {
      ctx->southbound_library_path = sb_lib;
    }
  }
  ctx->cluster_id_overridden = cluster_overridden;
  ctx->fw_priority = fw_prio;
  ctx->fw_wakelock_enabled = wl_enabled;
  ctx->profile_enabled = read_env_flag("FREETPU_PROFILE", false);
  ctx->verbose_enabled = read_env_flag("FREETPU_VERBOSE", false);
  ctx->strict_weight_hash = read_env_flag("FREETPU_STRICT_WEIGHT_HASH", true);
  ctx->large_tiles_enabled = !read_env_opt_in_one("FREETPU_DISABLE_LARGE_TILES");
  ctx->batched_large_tiles_enabled =
      ctx->large_tiles_enabled && !read_env_opt_in_one("FREETPU_DISABLE_BATCHED_LARGE_TILES");
  ctx->horiz_fusion_enabled = !read_env_flag("FREETPU_DISABLE_HORIZ_FUSION", false);
  ctx->swiglu_chain_enabled = !read_env_flag("FREETPU_DISABLE_SWIGLU_CHAIN", false);
  ctx->swiglu_fast_chain_enabled = read_env_flag("FREETPU_SWIGLU_FAST_CHAIN", false);
  ctx->swiglu_prefill_enabled = read_env_flag("FREETPU_SWIGLU_PREFILL", false);
  if (const char* s = std::getenv("FREETPU_SWIGLU_MAX_CREST"); s && s[0]) {
    char* end = nullptr;
    float v = std::strtof(s, &end);
    if (end != s && v >= 0.0f) {
      ctx->swiglu_max_crest = v;
    }
  }
  uint32_t env_swap_slots = 1u;
  if (read_env_u32("FREETPU_PARAM_SWAP_SLOTS", &env_swap_slots)) {
    if (env_swap_slots < 1u) env_swap_slots = 1u;
    if (env_swap_slots > FREETPU_MAX_CREDITS) env_swap_slots = FREETPU_MAX_CREDITS;
  }
  ctx->param_swap_slots = env_swap_slots;
  uint32_t env_spin_us = 450u;
  if (read_env_u32("FREETPU_SPIN_US", &env_spin_us)) {
    if (env_spin_us > 10000u) env_spin_us = 10000u;
  }
  ctx->spin_us = env_spin_us;
  uint32_t env_threads = ob::kDefaultWorkerThreads;
  if (read_env_u32("FREETPU_THREADS", &env_threads)) {
    if (env_threads < 1u) env_threads = 1u;
    if (env_threads > 16u) env_threads = 16u;
  }
  ctx->num_threads = env_threads;
  ctx->worker_pool.init(ctx->num_threads);
  ctx->async_dequant_enabled = read_env_flag("FREETPU_ASYNC_DEQUANT", true);
  const char* env_w8a16 = std::getenv("FREETPU_W8A16");
  const bool has_env_w8a16 = (env_w8a16 != nullptr && env_w8a16[0] != '\0');
  ctx->w8a16_mode = read_env_flag("FREETPU_W8A16", false) ? 1u : 0u;
#if defined(FREETPU_FREETILE_DEFAULT_ON_VAL) && FREETPU_FREETILE_DEFAULT_ON_VAL
  const bool freetile_default = ob::freetile_is_compiled_in();
#else
  const bool freetile_default = false;
#endif
  ctx->freetile_enabled =
      ob::freetile_is_compiled_in() && read_env_flag("FREETPU_FREETILE", freetile_default);
  uint32_t env_max_out = ob::kDefaultMaxCachedOutlierCols;
  if (read_env_u32("FREETPU_MAX_OUTLIER_COLS", &env_max_out)) {
    if (env_max_out > 1024u) env_max_out = 1024u;
  }
  ctx->max_cached_outlier_cols = env_max_out;
  ctx->device_path = eff.device_path;
  ctx->dma_heap_path = eff.dma_heap_path;
  ctx->mock_mode = (eff.mock_mode != 0);
  ctx->cache_capacity = eff.graph_cache_capacity;
  ctx->pool_max_bytes = static_cast<size_t>(eff.buffer_pool_max_bytes);
#if defined(__linux__)
  if (!ctx->mock_mode) {
    struct rlimit rl {};
    if (::getrlimit(RLIMIT_NOFILE, &rl) == 0) {
      constexpr rlim_t kDesiredNofile = 8192u;
      if (rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur < kDesiredNofile) {
        rlim_t target = (rl.rlim_max == RLIM_INFINITY)
                            ? kDesiredNofile
                            : std::min<rlim_t>(rl.rlim_max, kDesiredNofile);
        if (target > rl.rlim_cur) {
          struct rlimit raised = rl;
          raised.rlim_cur = target;
          if (::setrlimit(RLIMIT_NOFILE, &raised) == 0) {
            ::getrlimit(RLIMIT_NOFILE, &rl);
          }
        }
      }
      if (rl.rlim_cur != RLIM_INFINITY) {
        const ob::FdSafeCacheCaps fd_caps =
            ob::compute_fd_safe_cache_caps(rl.rlim_cur, ctx->cache_capacity);
        ctx->cache_capacity = fd_caps.graph_cache_capacity;
        ctx->pool_max_count = fd_caps.pool_max_count;
        ctx->weight_cache_default_max_entries = fd_caps.weight_cache_default_max_entries;
      }
    }
  }
#endif

  freetpu_status_t st = ob::device_open(ctx);
  if (st != FREETPU_OK) {
    ob::buffer_pool_clear(ctx);
    delete ctx;
    return st;
  }
  if (!has_env_w8a16 && ctx->detected_target == FREETPU_TARGET_MALIBU) {
    ctx->w8a16_mode = 1u;
  }
  ob::device_sync_fw_wakelock(ctx);

  // Core split for Tensor G6 GEMMs. Anything but a single digit from 2 to 6 keeps the single-core streams.
  const char* env_cores = std::getenv("FREETPU_GEMM_CORES");
  if (ctx->detected_target == FREETPU_TARGET_MALIBU && ob::freetile_is_compiled_in() &&
      env_cores != nullptr && env_cores[0] >= '2' && env_cores[0] <= '6' && env_cores[1] == '\0') {
    ctx->gemm_cores = static_cast<uint32_t>(env_cores[0] - '0');
  }

  *out_ctx = ctx;
  return FREETPU_OK;
}

void freetpu_context_destroy(freetpu_context_t* ctx) {
  if (!ctx) return;
  ob::device_wait_all(ctx, ctx->cfg.timeout_ms);
  if (ctx->profile_enabled || (ctx->verbose_enabled && (ctx->prof.calls > 0u || ctx->prof.swiglu_calls > 0u))) {
    freetpu_profile_stats_t ps {};
    if (freetpu_context_get_profile(ctx, &ps) == FREETPU_OK) {
      std::fprintf(
          stderr,
          "libfreetpu: profile calls=%llu tiles=%llu horiz_fusions=%llu horiz_saved=%llu "
          "swiglu_calls=%llu swiglu_chained=%llu swiglu_fb=%llu "
          "hw_us=%llu wall_us=%llu quant_us=%llu hash_us=%llu pack_us=%llu dma_sync_us=%llu "
          "submit_us=%llu wait_us=%llu dequant_us=%llu sat_retries=%llu spin_hits=%llu "
          "poll_waits=%llu pool_hits=%llu pool_misses=%llu w_hits=%llu w_misses=%llu "
          "w_evict=%llu w_bytes=%llu w_peak_bytes=%llu w_budget_bytes=%llu "
          "w_entries=%llu w_peak_entries=%llu w_pack=%llu cpu_fb=%llu\n",
          static_cast<unsigned long long>(ps.calls),
          static_cast<unsigned long long>(ps.tiles_dispatched),
          static_cast<unsigned long long>(ps.horiz_fusions),
          static_cast<unsigned long long>(ps.horiz_jobs_saved),
          static_cast<unsigned long long>(ps.swiglu_calls),
          static_cast<unsigned long long>(ps.swiglu_chunks_chained),
          static_cast<unsigned long long>(ps.swiglu_fallbacks),
          static_cast<unsigned long long>(ps.hw_us),
          static_cast<unsigned long long>(ps.total_wall_us),
          static_cast<unsigned long long>(ps.quant_us),
          static_cast<unsigned long long>(ps.hash_us),
          static_cast<unsigned long long>(ps.weight_pack_us),
          static_cast<unsigned long long>(ps.dma_sync_us),
          static_cast<unsigned long long>(ps.submit_us),
          static_cast<unsigned long long>(ps.wait_us),
          static_cast<unsigned long long>(ps.dequant_us),
          static_cast<unsigned long long>(ps.sat_retries),
          static_cast<unsigned long long>(ps.spin_hits),
          static_cast<unsigned long long>(ps.poll_waits),
          static_cast<unsigned long long>(ps.pool_hits),
          static_cast<unsigned long long>(ps.pool_misses),
          static_cast<unsigned long long>(ps.weight_cache_hits),
          static_cast<unsigned long long>(ps.weight_cache_misses),
          static_cast<unsigned long long>(ps.weight_cache_evictions),
          static_cast<unsigned long long>(ps.weight_cache_bytes),
          static_cast<unsigned long long>(ps.weight_cache_peak_bytes),
          static_cast<unsigned long long>(ps.weight_cache_budget_bytes),
          static_cast<unsigned long long>(ctx->weight_cache_map.size()),
          static_cast<unsigned long long>(ctx->weight_cache_peak_entries),
          static_cast<unsigned long long>(ctx->weight_pack_count),
          static_cast<unsigned long long>(ctx->prof.cpu_fallbacks));
    }
  }
  ctx->async_dequant.shutdown();
  ob::gemm_release_pipeline_buffers(ctx);
  ctx->worker_pool.shutdown();
  ob::graph_cache_clear(ctx);
  ob::shared_image_clear(ctx);
  ob::ext_dmabuf_clear(ctx);
  ob::southbound_retry_deferred_slabs(ctx);
  ob::device_close(ctx);
  ob::southbound_release_retained_after_close(ctx);
  ob::buffer_pool_clear(ctx);
  delete ctx;
}

const char* freetpu_status_string(freetpu_status_t status) {
  switch (status) {
    case FREETPU_OK:              return "FREETPU_OK";
    case FREETPU_ERR_INVALID_ARG: return "FREETPU_ERR_INVALID_ARG";
    case FREETPU_ERR_NO_MEMORY:   return "FREETPU_ERR_NO_MEMORY";
    case FREETPU_ERR_DEVICE:      return "FREETPU_ERR_DEVICE";
    case FREETPU_ERR_IOCTL:       return "FREETPU_ERR_IOCTL";
    case FREETPU_ERR_TIMEOUT:     return "FREETPU_ERR_TIMEOUT";
    case FREETPU_ERR_BAD_DGC0:    return "FREETPU_ERR_BAD_DGC0";
    case FREETPU_ERR_BUSY:        return "FREETPU_ERR_BUSY";
    case FREETPU_ERR_NOT_FOUND:   return "FREETPU_ERR_NOT_FOUND";
    case FREETPU_ERR_UNSUPPORTED: return "FREETPU_ERR_UNSUPPORTED";
    case FREETPU_ERR_FW_ERROR:    return "FREETPU_ERR_FW_ERROR";
    case FREETPU_ERR_OVERFLOW:    return "FREETPU_ERR_OVERFLOW";
    case FREETPU_ERR_IO:          return "FREETPU_ERR_IO";
    default:                 return "FREETPU_ERR_UNKNOWN";
  }
}

const char* freetpu_context_last_error(const freetpu_context_t* ctx) {
  if (!ctx) return "";
  std::lock_guard<std::mutex> lk(ctx->err_mu);
  return ctx->last_error.c_str();
}

uint32_t freetpu_context_credit_size(const freetpu_context_t* ctx) {
  return ctx ? ctx->credit_size : 0u;
}

int freetpu_context_is_mock(const freetpu_context_t* ctx) {
  return (ctx && ctx->mock_mode) ? 1 : 0;
}

freetpu_status_t freetpu_context_set_perf_mode(freetpu_context_t* ctx, uint32_t perf_mode) {
  if (!ctx || perf_mode > 5u) return FREETPU_ERR_INVALID_ARG;
  {
    std::lock_guard<std::mutex> lk(ctx->vii_mu);
    apply_perf_mode_to_cfg(&ctx->cfg, perf_mode, &ctx->fw_priority);
  }
  if (ob::context_is_southbound(ctx)) {
    return ctx->transport_ops->set_perf_mode(ctx, perf_mode);
  }
  ob::device_sync_fw_wakelock(ctx);
  return FREETPU_OK;
}

freetpu_status_t freetpu_context_set_profile(freetpu_context_t* ctx, int enable) {
  if (!ctx) return FREETPU_ERR_INVALID_ARG;
  std::lock_guard<std::mutex> lk(ctx->gemm_mu);
  ctx->profile_enabled = (enable != 0);
  return FREETPU_OK;
}

freetpu_status_t freetpu_context_get_profile(const freetpu_context_t* ctx, freetpu_profile_stats_t* out_profile) {
  if (!ctx || !out_profile) return FREETPU_ERR_INVALID_ARG;
  std::memset(out_profile, 0, sizeof(*out_profile));
  freetpu_context* mctx = const_cast<freetpu_context*>(ctx);
  {
    std::lock_guard<std::mutex> glk(mctx->gemm_mu);
    out_profile->quant_us = mctx->prof.quant_ns / 1000ULL;
    out_profile->hash_us = mctx->prof.hash_ns / 1000ULL;
    out_profile->weight_pack_us = mctx->prof.weight_pack_ns / 1000ULL;
    out_profile->dma_sync_us = mctx->prof.dma_sync_ns / 1000ULL;
    out_profile->submit_us = mctx->prof.submit_ns / 1000ULL;
    out_profile->wait_us = mctx->prof.wait_ns / 1000ULL;
    out_profile->dequant_us = mctx->prof.dequant_ns / 1000ULL;
    out_profile->hw_us = mctx->prof.hw_us;
    out_profile->total_wall_us = mctx->prof.total_wall_ns / 1000ULL;
    out_profile->calls = mctx->prof.calls;
    out_profile->tiles_dispatched = mctx->prof.tiles_dispatched;
    out_profile->horiz_fusions = mctx->prof.horiz_fusions;
    out_profile->horiz_jobs_saved = mctx->prof.horiz_jobs_saved;
    out_profile->sat_retries = mctx->prof.sat_retries;
    out_profile->weight_cache_hits = mctx->weight_cache_hits;
    out_profile->weight_cache_misses = mctx->weight_cache_misses;
    out_profile->weight_cache_bytes = mctx->weight_cache_bytes;
    out_profile->weight_cache_peak_bytes = mctx->weight_cache_peak_bytes;
    out_profile->weight_cache_budget_bytes = ob::compute_weight_cache_budget_bytes(mctx);
    out_profile->weight_cache_evictions = mctx->weight_cache_evictions;
    out_profile->swiglu_calls = mctx->prof.swiglu_calls;
    out_profile->swiglu_chunks_chained = mctx->prof.swiglu_chunks_chained;
    out_profile->swiglu_fallbacks = mctx->prof.swiglu_fallbacks;
    {
      std::lock_guard<std::mutex> vlk(mctx->vii_mu);
      out_profile->spin_hits = mctx->prof.spin_hits;
      out_profile->poll_waits = mctx->prof.poll_waits;
    }
    {
      std::lock_guard<std::mutex> plk(mctx->pool_mu);
      out_profile->pool_hits = mctx->pool_hits;
      out_profile->pool_misses = mctx->pool_misses;
    }
  }
  return FREETPU_OK;
}

freetpu_status_t freetpu_context_set_weight_cache_cap(freetpu_context_t* ctx, uint64_t cap_bytes) {
  if (!ctx) return FREETPU_ERR_INVALID_ARG;
  std::lock_guard<std::mutex> lk(ctx->gemm_mu);
  ctx->weight_cache_cap_bytes = cap_bytes;
  ctx->weight_cache_max_bytes = 0u;
  ob::weight_cache_evict_locked(ctx, 0u, nullptr, 0u);
  return FREETPU_OK;
}

freetpu_status_t freetpu_context_get_weight_cache_stats(const freetpu_context_t* ctx,
                                              freetpu_weight_cache_stats_t* out_stats) {
  if (!ctx || !out_stats) return FREETPU_ERR_INVALID_ARG;
  std::memset(out_stats, 0, sizeof(*out_stats));
  freetpu_context* mctx = const_cast<freetpu_context*>(ctx);
  std::lock_guard<std::mutex> lk(mctx->gemm_mu);
  out_stats->hits = mctx->weight_cache_hits;
  out_stats->misses = mctx->weight_cache_misses;
  out_stats->evictions = mctx->weight_cache_evictions;
  out_stats->bytes_resident = mctx->weight_cache_bytes;
  out_stats->peak_bytes = mctx->weight_cache_peak_bytes;
  out_stats->budget_bytes = ob::compute_weight_cache_budget_bytes(mctx);
  out_stats->pack_count = mctx->weight_pack_count;
  out_stats->pack_us = mctx->prof.weight_pack_ns / 1000ULL;
  const size_t entries = mctx->weight_cache_map.size();
  out_stats->entries = static_cast<uint32_t>(
      std::min<size_t>(entries, static_cast<size_t>(std::numeric_limits<uint32_t>::max())));
  return FREETPU_OK;
}

freetpu_status_t freetpu_context_reset_profile(freetpu_context_t* ctx) {
  if (!ctx) return FREETPU_ERR_INVALID_ARG;
  std::lock_guard<std::mutex> glk(ctx->gemm_mu);
  std::lock_guard<std::mutex> vlk(ctx->vii_mu);
  ctx->prof = ob::ProfileCounters{};
  return FREETPU_OK;
}

int freetpu_context_get_freetile(const freetpu_context_t* ctx) {
  if (!ctx) return 0;
  return ctx->freetile_enabled ? 1 : 0;
}

freetpu_status_t freetpu_context_set_freetile(freetpu_context_t* ctx, int enable) {
  if (!ctx) return FREETPU_ERR_INVALID_ARG;
  if (enable != 0 && !ob::freetile_is_compiled_in()) {
    ob::set_last_error(ctx, "FreeTile BUENOS_A0 emitter is not compiled into libfreetpu");
    return FREETPU_ERR_UNSUPPORTED;
  }
  std::lock_guard<std::mutex> lk(ctx->gemm_mu);
  ctx->freetile_enabled = (enable != 0);
  return FREETPU_OK;
}

freetpu_status_t freetpu_context_freetile_stats(const freetpu_context_t* ctx,
                                      uint64_t* out_emitted,
                                      uint64_t* out_fallbacks) {
  if (!ctx) return FREETPU_ERR_INVALID_ARG;
  if (out_emitted) {
    *out_emitted = ctx->freetile_emits.load(std::memory_order_relaxed);
  }
  if (out_fallbacks) {
    *out_fallbacks = ctx->freetile_fallbacks.load(std::memory_order_relaxed);
  }
  return FREETPU_OK;
}

}  // extern "C"
