// SPDX-License-Identifier: Apache-2.0
// Standalone clean-room Tensor G6 (malibu) /dev/gxp + target topology probe.
// Links ONLY against libfreetpu.a + libc/libm/libpthread (zero vendor .so, zero dlopen).

#include "freetpu.h"
#include "malibu_hw_defs.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(__linux__)
#include <dirent.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "gxp_malibu_uapi.h"
#endif

namespace {

#if defined(__linux__)
struct LocalDmaHeapAllocationData {
  uint64_t len;
  uint32_t fd;
  uint32_t fd_flags;
  uint64_t heap_flags;
};

#define PROBE_DMA_HEAP_IOCTL_ALLOC _IOWR('H', 0x0, LocalDmaHeapAllocationData)

struct ScopedFd {
  int fd = -1;
  ScopedFd() = default;
  explicit ScopedFd(int f) : fd(f) {}
  ~ScopedFd() { reset(); }
  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;
  void reset(int next = -1) {
    if (fd >= 0) ::close(fd);
    fd = next;
  }
};

bool check_proc_maps_clean(int* out_vendor_hits) {
  int hits = 0;
  std::FILE* f = std::fopen("/proc/self/maps", "r");
  if (f) {
    char line[1024];
    while (std::fgets(line, sizeof(line), f) != nullptr) {
      if (std::strstr(line, "google") != nullptr ||
          std::strstr(line, "libgxp") != nullptr ||
          std::strstr(line, "libedgetpu") != nullptr ||
          std::strstr(line, "libtachyon") != nullptr ||
          std::strstr(line, "libdarwinn") != nullptr ||
          std::strstr(line, "libtflite") != nullptr ||
          std::strstr(line, "/vendor/lib") != nullptr) {
        ++hits;
      }
    }
    std::fclose(f);
  }
  if (out_vendor_hits) *out_vendor_hits = hits;
  return hits == 0;
}

void probe_node_access(const char* label, const char* path) {
  struct stat st {};
  if (::stat(path, &st) != 0) {
    std::printf("node[%s]: path=%s present=0 errno=%d (%s)\n",
                label, path, errno, std::strerror(errno));
    return;
  }
  const int rw_ok = (::access(path, R_OK | W_OK) == 0) ? 1 : 0;
  const int rw_err = rw_ok ? 0 : errno;
  std::printf("node[%s]: path=%s present=1 mode=0%o uid=%u gid=%u rw=%d errno=%d\n",
              label, path,
              static_cast<unsigned>(st.st_mode & 07777u),
              static_cast<unsigned>(st.st_uid),
              static_cast<unsigned>(st.st_gid),
              rw_ok, rw_err);
}

void probe_sysfs_edgetpu_ro() {
  DIR* d = ::opendir("/sys/class/edgetpu");
  if (!d) {
    std::printf("sysfs_edgetpu: open(/sys/class/edgetpu) errno=%d (%s)\n",
                errno, std::strerror(errno));
    return;
  }
  while (struct dirent* ent = ::readdir(d)) {
    if (ent->d_name[0] == '.') continue;
    std::printf("sysfs_edgetpu: entry=%s\n", ent->d_name);
  }
  ::closedir(d);
}

struct GxpProbeReport {
  bool opened = false;
  int open_errno = 0;
  uint16_t iface_major = 0;
  uint16_t iface_minor = 0;
  char iface_build[64]{};
  uint8_t core_count = 0;
  uint8_t features = 0;
  uint8_t telemetry_buf_sz = 0;
  uint8_t secure_tel_buf_sz = 0;
  uint8_t max_vd_alloc = 0;
  uint8_t max_vd_act = 0;
  uint16_t total_iova_size = 0;
  int ctr_rc = -1;
  int ctr_errno = 0;
  uint64_t ctr0 = 0;
  uint64_t ctr1 = 0;
  int vd1_rc = -1;
  int vd1_errno = 0;
  uint32_t vd1_id = 0;
  int vd2_rc = -1;
  int vd2_errno = 0;
  uint32_t vd2_id = 0;
  int vd3_rc = -1;
  int vd3_errno = 0;
  int wakelock_acq_rc = -1;
  int wakelock_acq_errno = 0;
  int wakelock_rel_rc = -1;
  int wakelock_rel_errno = 0;
  int dmabuf_map_rc = -1;
  int dmabuf_map_errno = 0;
  uint64_t dmabuf_iova = 0;
  int dmabuf_sync_rc = -1;
  int dmabuf_sync_errno = 0;
  int dmabuf_unmap_rc = -1;
  int iif_fence_rc = -1;
  int iif_fence_errno = 0;
  int direct_cmd_rc = -1;
  int direct_cmd_errno = 0;
  int vendor_map_hits = 0;
};

bool run_live_gxp_probe(const char* dev_gxp,
                        const char* dev_tpu,
                        const char* dma_heap_path,
                        bool strict,
                        GxpProbeReport* rep) {
  probe_node_access("gxp", dev_gxp);
  probe_node_access("edgetpu_soc", dev_tpu);
  probe_node_access("santafe", "/dev/santafe");
  probe_node_access("iif", "/dev/iif");
  probe_node_access("dma_heap", dma_heap_path);
  probe_sysfs_edgetpu_ro();

  {
    ScopedFd gxp(::open(dev_gxp, O_RDWR | O_CLOEXEC));
    if (gxp.fd < 0) {
      rep->opened = false;
      rep->open_errno = errno;
      std::printf("gxp_probe: open(%s) failed errno=%d (%s)\n",
                  dev_gxp, rep->open_errno, std::strerror(rep->open_errno));
      (void)check_proc_maps_clean(&rep->vendor_map_hits);
      return !strict;
    }
    rep->opened = true;

    struct gxp_interface_version_ioctl ver {};
    if (::ioctl(gxp.fd, GXP_GET_INTERFACE_VERSION, &ver) != 0) {
      std::fprintf(stderr, "gxp_probe: GXP_GET_INTERFACE_VERSION failed errno=%d (%s)\n",
                   errno, std::strerror(errno));
      return false;
    }
    rep->iface_major = ver.version_major;
    rep->iface_minor = ver.version_minor;
    ver.version_build[sizeof(ver.version_build) - 1] = '\0';
    std::snprintf(rep->iface_build, sizeof(rep->iface_build), "%s", ver.version_build);

    struct gxp_specs_ioctl specs {};
    if (::ioctl(gxp.fd, GXP_GET_SPECS, &specs) != 0) {
      std::fprintf(stderr, "gxp_probe: GXP_GET_SPECS failed errno=%d (%s)\n",
                   errno, std::strerror(errno));
      return false;
    }
    rep->core_count = specs.core_count;
    rep->features = specs.features;
    rep->telemetry_buf_sz = specs.telemetry_buffer_size;
    rep->secure_tel_buf_sz = specs.secure_telemetry_buffer_size;
    rep->max_vd_alloc = specs.max_vd_allocation;
    rep->max_vd_act = specs.max_vd_activation;
    rep->total_iova_size = specs.total_iova_size;

    // Verify MCU-mode rejection of legacy direct mailbox command (must fail non-destructively)
    struct gxp_mailbox_command_ioctl direct_cmd {};
    direct_cmd.num_cores = 1;
    direct_cmd.sequence_number = 1;
    rep->direct_cmd_rc = ::ioctl(gxp.fd, GXP_MAILBOX_COMMAND, &direct_cmd);
    rep->direct_cmd_errno = (rep->direct_cmd_rc == 0) ? 0 : errno;

    // Allocate 1-core VD on primary fd and exercise wake lock + global counter + DMA-BUF + IIF fence
    struct gxp_virtual_device_ioctl vd1 {};
    vd1.core_count = 1;
    vd1.flags = 0;
    rep->vd1_rc = ::ioctl(gxp.fd, GXP_ALLOCATE_VIRTUAL_DEVICE, &vd1);
    rep->vd1_errno = (rep->vd1_rc == 0) ? 0 : errno;
    rep->vd1_id = vd1.vdid;

    if (rep->vd1_rc == 0) {
      struct gxp_acquire_wakelock_ioctl wl {};
      wl.components_to_wake = WAKELOCK_BLOCK | WAKELOCK_VIRTUAL_DEVICE;
      wl.gxp_power_state = GXP_POWER_STATE_UUD;
      wl.memory_power_state = MEMORY_POWER_STATE_MIN;
      rep->wakelock_acq_rc = ::ioctl(gxp.fd, GXP_ACQUIRE_WAKE_LOCK, &wl);
      rep->wakelock_acq_errno = (rep->wakelock_acq_rc == 0) ? 0 : errno;

      if (rep->wakelock_acq_rc == 0) {
        uint64_t ctr0 = 0, ctr1 = 0;
        rep->ctr_rc = ::ioctl(gxp.fd, GXP_READ_GLOBAL_COUNTER, &ctr0);
        if (rep->ctr_rc == 0) {
          volatile uint32_t spin = 0u;
          for (uint32_t i = 0; i < 10000u; ++i) spin += i;
          (void)spin;
          rep->ctr_rc = ::ioctl(gxp.fd, GXP_READ_GLOBAL_COUNTER, &ctr1);
          if (rep->ctr_rc != 0) rep->ctr_errno = errno;
        } else {
          rep->ctr_errno = errno;
        }
        rep->ctr0 = ctr0;
        rep->ctr1 = ctr1;
      }

      ScopedFd heap(::open(dma_heap_path, O_RDONLY | O_CLOEXEC));
      if (heap.fd >= 0) {
        LocalDmaHeapAllocationData alloc {};
        alloc.len = 4096u;
        alloc.fd_flags = O_RDWR | O_CLOEXEC;
        if (::ioctl(heap.fd, PROBE_DMA_HEAP_IOCTL_ALLOC, &alloc) == 0) {
          ScopedFd dmabuf(static_cast<int>(alloc.fd));
          struct gxp_map_dmabuf_ioctl map_req {};
          map_req.virtual_core_list = 1u;
          map_req.dmabuf_fd = dmabuf.fd;
          map_req.flags = GXP_MAP_DMA_BIDIRECTIONAL;
          rep->dmabuf_map_rc = ::ioctl(gxp.fd, GXP_MAP_DMABUF, &map_req);
          rep->dmabuf_map_errno = (rep->dmabuf_map_rc == 0) ? 0 : errno;
          rep->dmabuf_iova = map_req.device_address;
          if (rep->dmabuf_map_rc == 0) {
            struct gxp_sync_ioctl sync_req {};
            sync_req.device_address = map_req.device_address;
            sync_req.size = 4096u;
            sync_req.offset = 0u;
            sync_req.flags = GXP_SYNC_FOR_DEVICE;
            rep->dmabuf_sync_rc = ::ioctl(gxp.fd, GXP_SYNC_BUFFER, &sync_req);
            rep->dmabuf_sync_errno = (rep->dmabuf_sync_rc == 0) ? 0 : errno;
            rep->dmabuf_unmap_rc = ::ioctl(gxp.fd, GXP_UNMAP_DMABUF, &map_req);
          }
        }
      }

      struct gxp_create_iif_fence_ioctl iif_req {};
      iif_req.signaler_ip = GXP_IIF_IP_DSP;
      iif_req.total_signalers = 1u;
      iif_req.fence = -1;
      rep->iif_fence_rc = ::ioctl(gxp.fd, GXP_CREATE_IIF_FENCE, &iif_req);
      rep->iif_fence_errno = (rep->iif_fence_rc == 0) ? 0 : errno;
      if (rep->iif_fence_rc == 0 && iif_req.fence >= 0) {
        ::close(iif_req.fence);
      }

      if (rep->wakelock_acq_rc == 0) {
        __u32 rel_flags = WAKELOCK_BLOCK | WAKELOCK_VIRTUAL_DEVICE;
        rep->wakelock_rel_rc = ::ioctl(gxp.fd, GXP_RELEASE_WAKE_LOCK, &rel_flags);
        rep->wakelock_rel_errno = (rep->wakelock_rel_rc == 0) ? 0 : errno;
      }
    }
  }

  // Test 2-core VD allocation on separate fd
  {
    ScopedFd gxp2(::open(dev_gxp, O_RDWR | O_CLOEXEC));
    if (gxp2.fd >= 0) {
      struct gxp_virtual_device_ioctl vd2 {};
      vd2.core_count = 2;
      rep->vd2_rc = ::ioctl(gxp2.fd, GXP_ALLOCATE_VIRTUAL_DEVICE, &vd2);
      rep->vd2_errno = (rep->vd2_rc == 0) ? 0 : errno;
      rep->vd2_id = vd2.vdid;
    }
  }

  // Negative control: 3-core VD must be rejected on 2-core Malibu
  {
    ScopedFd gxp3(::open(dev_gxp, O_RDWR | O_CLOEXEC));
    if (gxp3.fd >= 0) {
      struct gxp_virtual_device_ioctl vd3 {};
      vd3.core_count = 3;
      rep->vd3_rc = ::ioctl(gxp3.fd, GXP_ALLOCATE_VIRTUAL_DEVICE, &vd3);
      rep->vd3_errno = (rep->vd3_rc == 0) ? 0 : errno;
    }
  }

  return check_proc_maps_clean(&rep->vendor_map_hits);
}
#endif

void print_usage(const char* argv0) {
  std::fprintf(stderr,
               "Usage: %s [--dev-gxp /dev/gxp] [--dev-tpu /dev/edgetpu-soc] "
               "[--dma-heap /dev/dma_heap/system] [--mock] [--json] [--strict]\n",
               argv0);
}

}  // namespace

int main(int argc, char** argv) {
  const char* dev_gxp = "/dev/gxp";
  const char* dev_tpu = "/dev/edgetpu-soc";
  const char* dma_heap_path = "/dev/dma_heap/system";
  bool mock = false;
  bool json = false;
  bool strict = false;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--dev-gxp") == 0 && i + 1 < argc) {
      dev_gxp = argv[++i];
    } else if (std::strcmp(argv[i], "--dev-tpu") == 0 && i + 1 < argc) {
      dev_tpu = argv[++i];
    } else if (std::strcmp(argv[i], "--dma-heap") == 0 && i + 1 < argc) {
      dma_heap_path = argv[++i];
    } else if (std::strcmp(argv[i], "--mock") == 0) {
      mock = true;
    } else if (std::strcmp(argv[i], "--json") == 0) {
      json = true;
    } else if (std::strcmp(argv[i], "--strict") == 0) {
      strict = true;
    } else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
      print_usage(argv[0]);
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
      print_usage(argv[0]);
      return 2;
    }
  }

  if (mock) {
    const char* prev_env = std::getenv("FREETPU_TARGET");
    std::string saved_env = prev_env ? prev_env : "";
#if defined(_WIN32)
    _putenv_s("FREETPU_TARGET", "malibu");
#else
    ::setenv("FREETPU_TARGET", "malibu", 1);
#endif
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    freetpu_status_t st = freetpu_context_create(&cfg, &ctx);
    freetpu_device_info_t info {};
    info.struct_size = sizeof(info);
    if (st == FREETPU_OK && ctx) {
      st = freetpu_query_device_info(ctx, &info);
    }
    const bool ok =
        (st == FREETPU_OK) &&
        (info.target == FREETPU_TARGET_MALIBU) &&
        (info.gxp_core_count == FREETPU_MALIBU_GXP_CORE_COUNT) &&
        (info.gxp_dma_window_bytes == FREETPU_MALIBU_GXP_DMA_WINDOW_SIZE) &&
        (info.sram_budget_bytes == FREETPU_MALIBU_TPU_SRAM_KNEE_BYTES) &&
        (info.host_perf_cpu_mask == FREETPU_MALIBU_PERF_CPU_MASK);
    if (ctx) freetpu_context_destroy(ctx);
#if !defined(_WIN32)
    if (saved_env.empty()) {
      ::unsetenv("FREETPU_TARGET");
    } else {
      ::setenv("FREETPU_TARGET", saved_env.c_str(), 1);
    }
#endif
    if (!ok) {
      std::fprintf(stderr, "gxp_malibu_probe: FAIL (mock validation failed)\n");
      return 1;
    }
    if (json) {
      std::printf(
          "{\"mode\":\"mock\",\"target\":\"%s\",\"tpu_codename\":\"%s\","
          "\"gxp_cores\":%u,\"gxp_max_mhz\":%u,\"gxp_dma_bytes\":%llu,"
          "\"sram_budget_bytes\":%llu,\"perf_mask\":\"0x%x\",\"pass\":true}\n",
          info.target_name, info.tpu_codename,
          static_cast<unsigned>(info.gxp_core_count),
          static_cast<unsigned>(info.gxp_max_freq_mhz),
          static_cast<unsigned long long>(info.gxp_dma_window_bytes),
          static_cast<unsigned long long>(info.sram_budget_bytes),
          static_cast<unsigned>(info.host_perf_cpu_mask));
    } else {
      std::printf("gxp_malibu_probe: PASS mock=1 target=%s gxp_cores=%u dma_bytes=0x%llx\n",
                  info.target_name,
                  static_cast<unsigned>(info.gxp_core_count),
                  static_cast<unsigned long long>(info.gxp_dma_window_bytes));
    }
    return 0;
  }

#if defined(__linux__)
  freetpu_device_info_t info {};
  info.struct_size = sizeof(info);
  const freetpu_status_t ist = freetpu_query_device_info(nullptr, &info);
  GxpProbeReport rep {};
  const bool ok = run_live_gxp_probe(dev_gxp, dev_tpu, dma_heap_path, strict, &rep);

  std::printf(
      "gxp_probe: opened=%d errno=%d iface=%u.%u build=\"%s\" cores=%u feat=0x%x "
      "tel=%u sec_tel=%u max_vd_alloc=%u max_vd_act=%u iova_sz=%u "
      "ctr_rc=%d(errno=%d) ctr0=%llu ctr1=%llu direct_rc=%d(errno=%d) "
      "vd1_rc=%d(errno=%d,id=%u) vd2_rc=%d(errno=%d,id=%u) vd3_rc=%d(errno=%d) "
      "wl_acq_rc=%d(errno=%d) wl_rel_rc=%d(errno=%d) "
      "map_rc=%d(errno=%d,iova=0x%llx) sync_rc=%d(errno=%d) unmap_rc=%d "
      "iif_rc=%d(errno=%d) maps_vendor=%d\n",
      rep.opened ? 1 : 0, rep.open_errno,
      static_cast<unsigned>(rep.iface_major),
      static_cast<unsigned>(rep.iface_minor),
      rep.iface_build,
      static_cast<unsigned>(rep.core_count),
      static_cast<unsigned>(rep.features),
      static_cast<unsigned>(rep.telemetry_buf_sz),
      static_cast<unsigned>(rep.secure_tel_buf_sz),
      static_cast<unsigned>(rep.max_vd_alloc),
      static_cast<unsigned>(rep.max_vd_act),
      static_cast<unsigned>(rep.total_iova_size),
      rep.ctr_rc, rep.ctr_errno,
      static_cast<unsigned long long>(rep.ctr0),
      static_cast<unsigned long long>(rep.ctr1),
      rep.direct_cmd_rc, rep.direct_cmd_errno,
      rep.vd1_rc, rep.vd1_errno, static_cast<unsigned>(rep.vd1_id),
      rep.vd2_rc, rep.vd2_errno, static_cast<unsigned>(rep.vd2_id),
      rep.vd3_rc, rep.vd3_errno,
      rep.wakelock_acq_rc, rep.wakelock_acq_errno,
      rep.wakelock_rel_rc, rep.wakelock_rel_errno,
      rep.dmabuf_map_rc, rep.dmabuf_map_errno,
      static_cast<unsigned long long>(rep.dmabuf_iova),
      rep.dmabuf_sync_rc, rep.dmabuf_sync_errno, rep.dmabuf_unmap_rc,
      rep.iif_fence_rc, rep.iif_fence_errno,
      rep.vendor_map_hits);

  if (json) {
    std::printf(
        "{\"mode\":\"live\",\"query_status\":\"%s\",\"target\":\"%s\",\"tpu_codename\":\"%s\","
        "\"caps\":\"0x%x\",\"perf_mask\":\"0x%x\",\"sme2\":%d,"
        "\"gxp_opened\":%s,\"open_errno\":%d,\"gxp_iface\":\"%u.%u\",\"gxp_build\":\"%s\","
        "\"core_count\":%u,\"features\":%u,\"max_vd_alloc\":%u,\"max_vd_act\":%u,"
        "\"total_iova_size\":%u,\"ctr_rc\":%d,\"ctr_errno\":%d,\"ctr_delta\":%llu,"
        "\"direct_cmd_errno\":%d,\"vd1_rc\":%d,\"vd1_errno\":%d,\"vd2_rc\":%d,\"vd2_errno\":%d,"
        "\"vd3_rc\":%d,\"vd3_errno\":%d,\"wakelock_acq_rc\":%d,\"wakelock_acq_errno\":%d,"
        "\"wakelock_rel_rc\":%d,\"wakelock_rel_errno\":%d,\"dmabuf_map_rc\":%d,\"dmabuf_map_errno\":%d,"
        "\"dmabuf_iova\":\"0x%llx\",\"iif_fence_rc\":%d,\"iif_fence_errno\":%d,"
        "\"maps_vendor\":%d}\n",
        freetpu_status_string(ist),
        info.target_name, info.tpu_codename,
        static_cast<unsigned>(info.caps_flags),
        static_cast<unsigned>(info.host_perf_cpu_mask),
        ((info.caps_flags & FREETPU_CAP_CPU_SME2) != 0u) ? 1 : 0,
        rep.opened ? "true" : "false", rep.open_errno,
        static_cast<unsigned>(rep.iface_major),
        static_cast<unsigned>(rep.iface_minor),
        rep.iface_build,
        static_cast<unsigned>(rep.core_count),
        static_cast<unsigned>(rep.features),
        static_cast<unsigned>(rep.max_vd_alloc),
        static_cast<unsigned>(rep.max_vd_act),
        static_cast<unsigned>(rep.total_iova_size),
        rep.ctr_rc, rep.ctr_errno,
        static_cast<unsigned long long>(rep.ctr1 >= rep.ctr0 ? (rep.ctr1 - rep.ctr0) : 0ULL),
        rep.direct_cmd_errno,
        rep.vd1_rc, rep.vd1_errno,
        rep.vd2_rc, rep.vd2_errno,
        rep.vd3_rc, rep.vd3_errno,
        rep.wakelock_acq_rc, rep.wakelock_acq_errno,
        rep.wakelock_rel_rc, rep.wakelock_rel_errno,
        rep.dmabuf_map_rc, rep.dmabuf_map_errno,
        static_cast<unsigned long long>(rep.dmabuf_iova),
        rep.iif_fence_rc, rep.iif_fence_errno,
        rep.vendor_map_hits);
  }
  return ok ? 0 : 1;
#else
  (void)dev_gxp;
  (void)dev_tpu;
  (void)dma_heap_path;
  (void)strict;
  (void)json;
  std::fprintf(stderr, "gxp_malibu_probe: live /dev/gxp probe requires Linux (pass --mock on host)\n");
  return 1;
#endif
}
