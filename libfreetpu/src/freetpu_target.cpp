// SPDX-License-Identifier: Apache-2.0
// Clean-room target detection and hardware topology query for Tensor G5/G6.

#include "freetpu_internal.h"
#include "malibu_hw_defs.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(__linux__)
#include <dirent.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include "gxp_malibu_uapi.h"
#endif

namespace ob {

namespace {

std::string to_lower_ascii(const char* s) {
  if (!s) return std::string();
  std::string out(s);
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

bool contains_ci(const std::string& lower_haystack, const char* lower_needle) {
  return !lower_haystack.empty() && lower_needle &&
         lower_haystack.find(lower_needle) != std::string::npos;
}

freetpu_target_t classify_text(const char* text, bool allow_short_gen) {
  if (!text || !text[0]) return FREETPU_TARGET_UNKNOWN;
  const std::string lower = to_lower_ascii(text);

  if (contains_ci(lower, "malibu") ||
      contains_ci(lower, "santafe") ||
      contains_ci(lower, "edgetpu-malibu") ||
      contains_ci(lower, "gxp-mbu") ||
      contains_ci(lower, "gchips-mbu") ||
      contains_ci(lower, "tensor-g6") ||
      contains_ci(lower, "tensor_g6") ||
      contains_ci(lower, "tensor g6") ||
      (allow_short_gen && (lower == "g6" || lower == "mbu"))) {
    return FREETPU_TARGET_MALIBU;
  }

  if (contains_ci(lower, "buenos") ||
      contains_ci(lower, "laguna") ||
      contains_ci(lower, "edgetpu-laguna") ||
      contains_ci(lower, "gxp-lga") ||
      contains_ci(lower, "tensor-g5") ||
      contains_ci(lower, "tensor_g5") ||
      contains_ci(lower, "tensor g5") ||
      (allow_short_gen && (lower == "g5" || lower == "lga"))) {
    return FREETPU_TARGET_BUENOS_A0;
  }

  return FREETPU_TARGET_UNKNOWN;
}

void copy_cstr(char* dst, size_t cap, const char* src) {
  if (!dst || cap == 0u) return;
  if (!src) {
    dst[0] = '\0';
    return;
  }
  std::snprintf(dst, cap, "%s", src);
}

#if defined(__linux__)

std::string read_small_proc_file(const char* path, size_t max_bytes) {
  const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) return std::string();
  std::string out;
  out.reserve(std::min<size_t>(max_bytes, 4096u));
  char buf[512];
  while (out.size() < max_bytes) {
    const size_t want = std::min<size_t>(sizeof(buf), max_bytes - out.size());
    const ssize_t n = ::read(fd, buf, want);
    if (n <= 0) break;
    for (ssize_t i = 0; i < n; ++i) {
      out.push_back((buf[i] == '\0') ? ' ' : buf[i]);
    }
  }
  ::close(fd);
  return out;
}

std::string collect_linux_device_hints() {
  std::string hints;
  if (::access("/dev/santafe", F_OK) == 0) {
    hints += " santafe";
  }
  auto scan_dir = [&](const char* dir_path) {
    DIR* d = ::opendir(dir_path);
    if (!d) return;
    while (struct dirent* ent = ::readdir(d)) {
      if (ent->d_name[0] == '.') continue;
      if (std::strstr(ent->d_name, "santafe") != nullptr ||
          std::strstr(ent->d_name, "buenos") != nullptr ||
          std::strstr(ent->d_name, "malibu") != nullptr ||
          std::strstr(ent->d_name, "edgetpu") != nullptr ||
          std::strstr(ent->d_name, "36558000") != nullptr ||
          std::strstr(ent->d_name, "388a0000") != nullptr) {
        hints += ' ';
        hints += ent->d_name;
      }
    }
    ::closedir(d);
  };
  scan_dir("/sys/class/edgetpu");
  scan_dir("/sys/bus/platform/devices");

  const std::string edgetpu_name =
      read_small_proc_file("/sys/class/edgetpu/edgetpu-soc/device/of_node/compatible", 512u);
  if (!edgetpu_name.empty()) {
    hints += ' ';
    hints += edgetpu_name;
  }
  const std::string gxp_compat =
      read_small_proc_file("/sys/class/misc/gxp/device/of_node/compatible", 512u);
  if (!gxp_compat.empty()) {
    hints += ' ';
    hints += gxp_compat;
  }
  return hints;
}

bool probe_cpuinfo_has_token(const char* token) {
  if (!token || !token[0]) return false;
  FILE* f = std::fopen("/proc/cpuinfo", "r");
  if (!f) return false;
  char line[1024];
  const size_t tok_len = std::strlen(token);
  bool found = false;
  while (std::fgets(line, sizeof(line), f) != nullptr) {
    if (std::strncmp(line, "Features", 8) != 0) continue;
    const char* p = line;
    while (*p != '\0') {
      while (*p != '\0' && (*p == ' ' || *p == '\t' || *p == ':' || *p == '\n' || *p == '\r')) {
        ++p;
      }
      const char* start = p;
      while (*p != '\0' && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') {
        ++p;
      }
      if (static_cast<size_t>(p - start) == tok_len &&
          std::strncmp(start, token, tok_len) == 0) {
        found = true;
        break;
      }
    }
    if (found) break;
  }
  std::fclose(f);
  return found;
}

bool probe_gxp_readonly_specs(uint32_t* out_core_count,
                              uint32_t* out_iface_major,
                              uint32_t* out_iface_minor) {
  const int gxp_fd = ::open("/dev/gxp", O_RDWR | O_CLOEXEC);
  if (gxp_fd < 0) return false;

  struct gxp_interface_version_ioctl ver {};
  if (::ioctl(gxp_fd, GXP_GET_INTERFACE_VERSION, &ver) == 0) {
    if (out_iface_major) *out_iface_major = ver.version_major;
    if (out_iface_minor) *out_iface_minor = ver.version_minor;
  }

  struct gxp_specs_ioctl specs {};
  if (::ioctl(gxp_fd, GXP_GET_SPECS, &specs) == 0 && specs.core_count > 0u) {
    if (out_core_count) *out_core_count = specs.core_count;
  }

  ::close(gxp_fd);
  return true;
}

#endif  // __linux__

}  // namespace

freetpu_target_t detect_target_from_strings(const char* env_override,
                                            const char* dt_compat,
                                            const char* dev_hint,
                                            const char* cmdline) {
  if (env_override && env_override[0]) {
    const freetpu_target_t env_target = classify_text(env_override, true);
    if (env_target != FREETPU_TARGET_UNKNOWN) {
      return env_target;
    }
  }
  if (const freetpu_target_t dt_target = classify_text(dt_compat, false);
      dt_target != FREETPU_TARGET_UNKNOWN) {
    return dt_target;
  }
  if (const freetpu_target_t dev_target = classify_text(dev_hint, false);
      dev_target != FREETPU_TARGET_UNKNOWN) {
    return dev_target;
  }
  if (const freetpu_target_t cmd_target = classify_text(cmdline, false);
      cmd_target != FREETPU_TARGET_UNKNOWN) {
    return cmd_target;
  }
  return FREETPU_TARGET_UNKNOWN;
}

void populate_target_topology(freetpu_target_t target, freetpu_device_info_t* out) {
  if (!out) return;
  out->target = target;
  copy_cstr(out->target_name, sizeof(out->target_name), freetpu_target_name(target));

  if (target == FREETPU_TARGET_MALIBU) {
    copy_cstr(out->tpu_codename, sizeof(out->tpu_codename), "santafe");
    out->credit_size = FREETPU_MALIBU_TPU_CREDIT_SIZE;
    out->sram_budget_bytes = FREETPU_MALIBU_TPU_SRAM_KNEE_BYTES;
    out->tpu_max_freq_mhz = FREETPU_MALIBU_TPU_MAX_FREQ_MHZ;
    out->tpu_sweetspot_mhz = FREETPU_MALIBU_TPU_SWEETSPOT_MHZ;
    out->gxp_core_count = FREETPU_MALIBU_GXP_CORE_COUNT;
    out->gxp_max_freq_mhz = FREETPU_MALIBU_GXP_MAX_FREQ_MHZ;
    out->gxp_dma_window_bytes = FREETPU_MALIBU_GXP_DMA_WINDOW_SIZE;
    out->host_perf_cpu_mask = FREETPU_MALIBU_PERF_CPU_MASK;
    out->host_sme_thread_cap = FREETPU_MALIBU_SME2_THREAD_CAP;
    out->caps_flags |= FREETPU_CAP_DUAL_HEAVY_NANO | FREETPU_CAP_SPLIT_MAILBOXES;
    return;
  }

  if (target == FREETPU_TARGET_BUENOS_A0) {
    copy_cstr(out->tpu_codename, sizeof(out->tpu_codename), "buenos");
    out->credit_size = FREETPU_BUENOS_CREDIT_SIZE;
    out->sram_budget_bytes = FREETPU_BUENOS_SRAM_NARROW_BYTES;
    out->tpu_max_freq_mhz = FREETPU_BUENOS_MAX_FREQ_MHZ;
    out->tpu_sweetspot_mhz = FREETPU_BUENOS_SWEETSPOT_MHZ;
    out->gxp_core_count = FREETPU_LAGUNA_GXP_CORE_COUNT;
    out->gxp_max_freq_mhz = FREETPU_LAGUNA_GXP_MAX_FREQ_MHZ;
    out->gxp_dma_window_bytes = FREETPU_LAGUNA_GXP_DMA_WINDOW_SIZE;
    out->host_perf_cpu_mask = 0xFCu; /* CPUs 2..7 on 8-core Tensor G5 */
    out->host_sme_thread_cap = 0u;
    return;
  }

  copy_cstr(out->tpu_codename, sizeof(out->tpu_codename), "unknown");
  out->credit_size = FREETPU_MAX_CREDITS;
}

}  // namespace ob

extern "C" {

const char* freetpu_target_name(freetpu_target_t target) {
  switch (target) {
    case FREETPU_TARGET_BUENOS_A0: return "buenos_a0";
    case FREETPU_TARGET_MALIBU:    return "malibu";
    case FREETPU_TARGET_UNKNOWN:
    default:                       return "unknown";
  }
}

freetpu_target_t freetpu_detect_target(void) {
  const char* env_target = std::getenv("FREETPU_TARGET");
  if (const freetpu_target_t env_only =
          ob::detect_target_from_strings(env_target, nullptr, nullptr, nullptr);
      env_only != FREETPU_TARGET_UNKNOWN) {
    return env_only;
  }

#if defined(__linux__)
  const std::string dt_compat =
      ob::read_small_proc_file("/proc/device-tree/compatible", 4096u);
  const std::string dev_hints = ob::collect_linux_device_hints();
  const std::string cmdline =
      ob::read_small_proc_file("/proc/cmdline", 4096u);

  const freetpu_target_t detected = ob::detect_target_from_strings(
      env_target,
      dt_compat.c_str(),
      dev_hints.c_str(),
      cmdline.c_str());
  if (detected != FREETPU_TARGET_UNKNOWN) {
    return detected;
  }

  uint32_t gxp_cores = 0u;
  if (ob::probe_gxp_readonly_specs(&gxp_cores, nullptr, nullptr)) {
    if (gxp_cores == FREETPU_MALIBU_GXP_CORE_COUNT) {
      return FREETPU_TARGET_MALIBU;
    }
    if (gxp_cores == FREETPU_LAGUNA_GXP_CORE_COUNT) {
      return FREETPU_TARGET_BUENOS_A0;
    }
  }
#endif

  return FREETPU_TARGET_UNKNOWN;
}

freetpu_status_t freetpu_query_device_info(const freetpu_context_t* ctx,
                                           freetpu_device_info_t*   out_info) {
  if (!out_info) return FREETPU_ERR_INVALID_ARG;
  if (out_info->struct_size != 0u &&
      out_info->struct_size < sizeof(freetpu_device_info_t)) {
    return FREETPU_ERR_INVALID_ARG;
  }

  std::memset(out_info, 0, sizeof(*out_info));
  out_info->struct_size = static_cast<uint32_t>(sizeof(freetpu_device_info_t));

  freetpu_target_t target = FREETPU_TARGET_UNKNOWN;
  if (ctx && ctx->detected_target != FREETPU_TARGET_UNKNOWN) {
    target = ctx->detected_target;
  } else {
    target = freetpu_detect_target();
  }
  if (ctx && ctx->mock_mode && target == FREETPU_TARGET_UNKNOWN) {
    target = FREETPU_TARGET_BUENOS_A0;
  }

  ob::populate_target_topology(target, out_info);

  if (ctx) {
    out_info->iface_major = ctx->iface_major;
    out_info->iface_minor = ctx->iface_minor;
    ob::copy_cstr(out_info->iface_build, sizeof(out_info->iface_build), ctx->iface_build);
    out_info->fw_major = ctx->fw_major;
    out_info->fw_minor = ctx->fw_minor;
    out_info->fw_vii = ctx->fw_vii;
    out_info->fw_kci = ctx->fw_kci;
    if (ctx->credit_size > 0u) {
      out_info->credit_size = ctx->credit_size;
    }
    if (ctx->mock_mode) {
      out_info->caps_flags |= FREETPU_CAP_MOCK;
    }
  }

#if defined(__linux__)
  if (!ctx || !ctx->mock_mode) {
    if (ctx && ctx->tpu_fd >= 0) {
      out_info->caps_flags |= FREETPU_CAP_EDGETPU_SOC;
    } else {
      const int tpu_fd = ::open("/dev/edgetpu-soc", O_RDWR | O_CLOEXEC);
      if (tpu_fd >= 0) {
        out_info->caps_flags |= FREETPU_CAP_EDGETPU_SOC;
        ::close(tpu_fd);
      }
    }
    if (ctx && ctx->dma_heap_fd >= 0) {
      out_info->caps_flags |= FREETPU_CAP_DMABUF_36BIT;
    } else {
      const int heap_fd = ::open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
      if (heap_fd >= 0) {
        out_info->caps_flags |= FREETPU_CAP_DMABUF_36BIT;
        ::close(heap_fd);
      }
    }
    if (::access("/dev/iif", F_OK) == 0) {
      out_info->caps_flags |= FREETPU_CAP_IIF;
    }
    uint32_t gxp_cores = 0u;
    uint32_t gxp_maj = 0u;
    uint32_t gxp_min = 0u;
    if (ob::probe_gxp_readonly_specs(&gxp_cores, &gxp_maj, &gxp_min)) {
      if (target == FREETPU_TARGET_UNKNOWN &&
          gxp_cores == FREETPU_MALIBU_GXP_CORE_COUNT) {
        ob::populate_target_topology(FREETPU_TARGET_MALIBU, out_info);
      } else if (target == FREETPU_TARGET_UNKNOWN &&
                 gxp_cores == FREETPU_LAGUNA_GXP_CORE_COUNT) {
        ob::populate_target_topology(FREETPU_TARGET_BUENOS_A0, out_info);
      }
      if (ctx && ctx->credit_size > 0u) {
        out_info->credit_size = ctx->credit_size;
      }
      out_info->caps_flags |= FREETPU_CAP_GXP_DSP;
      out_info->gxp_iface_major = gxp_maj;
      out_info->gxp_iface_minor = gxp_min;
      if (gxp_cores > 0u) {
        out_info->gxp_core_count = gxp_cores;
      }
    }
  }
  const uint32_t live_perf_mask = ob::probe_host_perf_cpu_mask(0xFFFFFFFFu);
  if (live_perf_mask != 0u) {
    out_info->host_perf_cpu_mask = live_perf_mask;
  }
  if (ob::probe_cpuinfo_has_token("sme2")) {
    out_info->caps_flags |= FREETPU_CAP_CPU_SME2;
    if (out_info->host_sme_thread_cap == 0u) {
      out_info->host_sme_thread_cap = FREETPU_MALIBU_SME2_THREAD_CAP;
    }
  }
#endif

  return FREETPU_OK;
}

}  // extern "C"