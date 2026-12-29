#include "freetpu_internal.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>

#if defined(__linux__)
#include <fcntl.h>
#include <linux/ioctl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include "edgetpu_buenos_uapi.h"
#elif defined(FREETPU_WITH_SOUTHBOUND) && FREETPU_WITH_SOUTHBOUND
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace ob {

namespace {

#if defined(__linux__)
struct LocalDmaHeapAllocationData {
  uint64_t len;
  uint32_t fd;
  uint32_t fd_flags;
  uint64_t heap_flags;
};

struct LocalDmaBufSync {
  uint64_t flags;
};

#define FREETPU_DMA_HEAP_IOCTL_ALLOC _IOWR('H', 0x0, LocalDmaHeapAllocationData)
#define FREETPU_DMA_BUF_IOCTL_SYNC   _IOW('b', 0x0, LocalDmaBufSync)
#define FREETPU_DMA_BUF_SYNC_READ    (1ULL << 0)
#define FREETPU_DMA_BUF_SYNC_WRITE   (2ULL << 0)
#define FREETPU_DMA_BUF_SYNC_START   (0ULL << 2)
#define FREETPU_DMA_BUF_SYNC_END     (1ULL << 2)

int sync_dmabuf_fd(int dmabuf_fd, uint64_t flags) {
  LocalDmaBufSync req{flags};
  if (::ioctl(dmabuf_fd, FREETPU_DMA_BUF_IOCTL_SYNC, &req) != 0) {
    return -errno;
  }
  return 0;
}
#endif

size_t compute_slab_size(size_t requested) {
  if (requested <= 4096u) return 4096u;
  // Power-of-two slab classes up to 64 KiB for high pool hit rates on small IO/cmd/param
  // buffers, and exact 4 KiB page-aligned slabs above 64 KiB (e.g. 192 KiB / 196 KiB
  // DIVE scratchpads) to avoid 64+ KiB waste per cached graph.
  constexpr size_t kPow2Max = 64u * 1024u;
  if (requested <= kPow2Max) {
    size_t s = 4096u;
    while (s < requested) s <<= 1u;
    return s;
  }
  // Page-align without wrapping. requested > SIZE_MAX-4095 makes the old
  // (requested+4095) sum collapse to a 0-byte slab that posix_memalign accepts.
  if (requested > (SIZE_MAX - 4095u)) return 0u;
  return (requested + 4095u) & ~static_cast<size_t>(4095u);
}

uint32_t map_flags_from_ob_flags(uint32_t flags) {
#if defined(__linux__)
  uint32_t dir = EDGETPU_MAP_DMA_BIDIRECTIONAL;
  if ((flags & FREETPU_BUF_TO_DEVICE) && !(flags & FREETPU_BUF_FROM_DEVICE)) {
    dir = EDGETPU_MAP_DMA_TO_DEVICE;
  } else if ((flags & FREETPU_BUF_FROM_DEVICE) && !(flags & FREETPU_BUF_TO_DEVICE)) {
    dir = EDGETPU_MAP_DMA_FROM_DEVICE;
  }
  return dir | EDGETPU_MAP_36BIT_IOVA;
#else
  (void)flags;
  return 0x8u;
#endif
}

#if defined(FREETPU_WITH_SOUTHBOUND) && FREETPU_WITH_SOUTHBOUND
// Allocates a MAP_SHARED unlinked temp-file backing buffer for host tests using
// an explicit FREETPU_SOUTHBOUND_LIB stand-in where /dev/dma_heap/system is absent.
freetpu_status_t alloc_southbound_test_file_slab(freetpu_context* ctx,
                                                 size_t slab_size,
                                                 PooledSlab* out) {
  const char* tmpdir = std::getenv("TMPDIR");
  std::string tmpl = (tmpdir && tmpdir[0]) ? std::string(tmpdir) : std::string("/tmp");
  if (!tmpl.empty() && tmpl.back() != '/') tmpl.push_back('/');
  tmpl += "freetpu_sb_XXXXXX";
  std::vector<char> path(tmpl.begin(), tmpl.end());
  path.push_back('\0');
  const int fd = ::mkstemp(path.data());
  if (fd < 0) {
    set_last_error(ctx, "mkstemp failed for SouthBound host buffer errno=" +
                            std::to_string(errno));
    return FREETPU_ERR_IO;
  }
  ::unlink(path.data());
  if (::ftruncate(fd, static_cast<off_t>(slab_size)) != 0) {
    const int e = errno;
    ::close(fd);
    set_last_error(ctx, "ftruncate failed for SouthBound host buffer errno=" + std::to_string(e));
    return FREETPU_ERR_NO_MEMORY;
  }
  void* ptr = ::mmap(nullptr, slab_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (ptr == MAP_FAILED) {
    const int e = errno;
    ::close(fd);
    set_last_error(ctx, "mmap failed for SouthBound host buffer errno=" + std::to_string(e));
    return FREETPU_ERR_NO_MEMORY;
  }
  out->dmabuf_fd = fd;
  out->data = static_cast<uint8_t*>(ptr);
  out->is_dmabuf = false;
  return FREETPU_OK;
}
#endif

freetpu_status_t alloc_raw_slab(freetpu_context* ctx, size_t slab_size, uint32_t map_flags,
                           PooledSlab* out) {
  *out = PooledSlab{};
  out->alloc_size = slab_size;
  out->map_flags = map_flags;
  out->die_index = 0xffffffffu;

  if (ctx->mock_mode) {
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, 4096u, slab_size) != 0 || !ptr) {
      set_last_error(ctx, "posix_memalign failed in mock buffer alloc");
      return FREETPU_ERR_NO_MEMORY;
    }
    std::memset(ptr, 0, slab_size);
    out->data = static_cast<uint8_t*>(ptr);
    out->dmabuf_fd = -1;
    // Assign unique 4K-aligned synthetic 36-bit IOVA
    out->iova = ctx->next_mock_iova;
    ctx->next_mock_iova += (slab_size + 4095u) & ~static_cast<size_t>(4095u);
    out->iova_mapped = true;
    return FREETPU_OK;
  }

#if defined(FREETPU_WITH_SOUTHBOUND) && FREETPU_WITH_SOUTHBOUND
  if (context_is_southbound(ctx)) {
    bool backed = false;
#if defined(__linux__)
    int heap_fd = ctx->dma_heap_fd;
    bool close_heap_fd = false;
    if (heap_fd < 0) {
      heap_fd = ::open(ctx->dma_heap_path.c_str(), O_RDONLY | O_CLOEXEC);
      if (heap_fd >= 0) close_heap_fd = true;
    }
    if (heap_fd >= 0) {
      LocalDmaHeapAllocationData req{};
      req.len = slab_size;
      req.fd = 0;
      req.fd_flags = O_RDWR | O_CLOEXEC;
      req.heap_flags = 0;
      if (::ioctl(heap_fd, FREETPU_DMA_HEAP_IOCTL_ALLOC, &req) == 0) {
        out->dmabuf_fd = static_cast<int>(req.fd);
        void* ptr = ::mmap(nullptr, slab_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                           out->dmabuf_fd, 0);
        if (ptr != MAP_FAILED) {
          out->data = static_cast<uint8_t*>(ptr);
          out->is_dmabuf = true;
          backed = true;
        } else {
          const int e = errno;
          ::close(out->dmabuf_fd);
          out->dmabuf_fd = -1;
          if (close_heap_fd) ::close(heap_fd);
          set_last_error(ctx, "mmap(dmabuf) failed errno=" + std::to_string(e));
          return FREETPU_ERR_NO_MEMORY;
        }
      }
      if (close_heap_fd) ::close(heap_fd);
    }
#endif
    if (!backed) {
      if (ctx->southbound_library_path.empty()) {
        set_last_error(ctx, "SouthBound buffer allocation requires " + ctx->dma_heap_path);
        return FREETPU_ERR_DEVICE;
      }
      freetpu_status_t fst = alloc_southbound_test_file_slab(ctx, slab_size, out);
      if (fst != FREETPU_OK) return fst;
    }

    uint64_t sb_handle = 0u;
    const freetpu_status_t rst =
        ctx->transport_ops->register_buffer(ctx, out->dmabuf_fd, 0u, slab_size, &sb_handle);
    if (rst != FREETPU_OK) {
      ::munmap(out->data, slab_size);
      ::close(out->dmabuf_fd);
      out->data = nullptr;
      out->dmabuf_fd = -1;
      out->is_dmabuf = false;
      return rst;
    }
    out->iova = sb_handle;
    out->southbound_registered = true;
    out->iova_mapped = true;
    return FREETPU_OK;
  }
#endif

#if defined(__linux__)
  int heap_fd = ctx->dma_heap_fd;
  bool close_heap_fd = false;
  if (heap_fd < 0) {
    heap_fd = ::open(ctx->dma_heap_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (heap_fd < 0) {
      set_last_error(ctx, "open(" + ctx->dma_heap_path + ") failed errno=" +
                              std::to_string(errno));
      return FREETPU_ERR_DEVICE;
    }
    close_heap_fd = true;
  }

  LocalDmaHeapAllocationData req{};
  req.len = slab_size;
  req.fd = 0;
  req.fd_flags = O_RDWR | O_CLOEXEC;
  req.heap_flags = 0;
  if (::ioctl(heap_fd, FREETPU_DMA_HEAP_IOCTL_ALLOC, &req) != 0) {
    int e = errno;
    if (close_heap_fd) ::close(heap_fd);
    set_last_error(ctx, "DMA_HEAP_IOCTL_ALLOC(" + std::to_string(slab_size) +
                            ") failed errno=" + std::to_string(e));
    return FREETPU_ERR_IOCTL;
  }
  if (close_heap_fd) ::close(heap_fd);
  out->dmabuf_fd = static_cast<int>(req.fd);

  void* ptr = ::mmap(nullptr, slab_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                     out->dmabuf_fd, 0);
  if (ptr == MAP_FAILED) {
    int e = errno;
    ::close(out->dmabuf_fd);
    out->dmabuf_fd = -1;
    set_last_error(ctx, "mmap(dmabuf) failed errno=" + std::to_string(e));
    return FREETPU_ERR_NO_MEMORY;
  }
  out->data = static_cast<uint8_t*>(ptr);

  struct edgetpu_map_dmabuf_ioctl m {};
  m.offset = 0;
  m.size = slab_size;
  m.dmabuf_fd = out->dmabuf_fd;
  m.flags = map_flags;
  m.die_index = out->die_index;
  if (::ioctl(ctx->tpu_fd, EDGETPU_MAP_DMABUF, &m) != 0) {
    int e = errno;
    ::munmap(out->data, slab_size);
    ::close(out->dmabuf_fd);
    out->data = nullptr;
    out->dmabuf_fd = -1;
    set_last_error(ctx, "EDGETPU_MAP_DMABUF failed errno=" + std::to_string(e));
    return FREETPU_ERR_IOCTL;
  }
  out->iova = m.device_address;
  out->is_dmabuf = true;
  out->iova_mapped = true;
  return FREETPU_OK;
#else
  set_last_error(ctx, "Non-mock DMA-BUF allocation requires Linux/Android");
  return FREETPU_ERR_UNSUPPORTED;
#endif
}

PoolEntry* pool_alloc_entry_locked(freetpu_context* ctx) {
  if (ctx->pool_free_entries) {
    PoolEntry* e = ctx->pool_free_entries;
    ctx->pool_free_entries = e->next;
    e->prev = nullptr;
    e->next = nullptr;
    return e;
  }
  return new (std::nothrow) PoolEntry();
}

void pool_recycle_entry_locked(freetpu_context* ctx, PoolEntry* e) {
  e->slab = PooledSlab{};
  e->prev = nullptr;
  e->next = ctx->pool_free_entries;
  ctx->pool_free_entries = e;
}

void pool_lru_push_front_locked(freetpu_context* ctx, PoolEntry* e) {
  e->prev = nullptr;
  e->next = ctx->pool_lru_head;
  if (ctx->pool_lru_head) {
    ctx->pool_lru_head->prev = e;
  } else {
    ctx->pool_lru_tail = e;
  }
  ctx->pool_lru_head = e;
}

void pool_lru_unlink_locked(freetpu_context* ctx, PoolEntry* e) {
  if (e->prev) {
    e->prev->next = e->next;
  } else {
    ctx->pool_lru_head = e->next;
  }
  if (e->next) {
    e->next->prev = e->prev;
  } else {
    ctx->pool_lru_tail = e->prev;
  }
  e->prev = nullptr;
  e->next = nullptr;
}

#if defined(FREETPU_WITH_SOUTHBOUND) && FREETPU_WITH_SOUTHBOUND
void release_southbound_slab_backing(PooledSlab* slab) {
  if (!slab) return;
  slab->southbound_registered = false;
  slab->iova_mapped = false;
  if (slab->data && slab->data != MAP_FAILED) {
    ::munmap(slab->data, slab->alloc_size);
    slab->data = nullptr;
  }
  if (slab->dmabuf_fd >= 0) {
    ::close(slab->dmabuf_fd);
    slab->dmabuf_fd = -1;
  }
  slab->is_dmabuf = false;
}
#endif

}  // namespace

void southbound_retry_deferred_slabs(freetpu_context* ctx) {
#if defined(FREETPU_WITH_SOUTHBOUND) && FREETPU_WITH_SOUTHBOUND
  if (!ctx || !context_southbound_open(ctx)) return;
  std::vector<PooledSlab> pending;
  {
    std::lock_guard<std::mutex> lk(ctx->southbound_retain_mu);
    pending.swap(ctx->southbound_deferred_slabs);
  }
  std::vector<PooledSlab> still_pending;
  for (PooledSlab& s : pending) {
    if (s.southbound_registered &&
        ctx->transport_ops->unregister_buffer(ctx, s.iova) != FREETPU_OK) {
      still_pending.push_back(s);
      continue;
    }
    release_southbound_slab_backing(&s);
  }
  if (!still_pending.empty()) {
    std::lock_guard<std::mutex> lk(ctx->southbound_retain_mu);
    ctx->southbound_deferred_slabs.insert(ctx->southbound_deferred_slabs.end(),
                                          still_pending.begin(), still_pending.end());
  }
#else
  (void)ctx;
#endif
}

void southbound_release_retained_after_close(freetpu_context* ctx) {
  if (!ctx) return;
  std::vector<CachedGraph*> graphs;
  std::vector<freetpu_buffer*> bufs;
  std::vector<PooledSlab> slabs;
  {
    std::lock_guard<std::mutex> lk(ctx->southbound_retain_mu);
    graphs.swap(ctx->southbound_tainted_graphs);
    bufs.swap(ctx->southbound_tainted_buffers);
    slabs.swap(ctx->southbound_deferred_slabs);
  }
  {
    std::lock_guard<std::mutex> clk(ctx->cache_mu);
    for (CachedGraph* g : graphs) {
      graph_entry_unref_locked(ctx, g);
    }
  }
  for (freetpu_buffer* b : bufs) {
    freetpu_buffer_free(b);
  }
#if defined(FREETPU_WITH_SOUTHBOUND) && FREETPU_WITH_SOUTHBOUND
  for (PooledSlab& s : slabs) {
    release_southbound_slab_backing(&s);
  }
#endif
  // Clean up any external dma-buf records whose unregister was refused before close.
  ext_dmabuf_clear(ctx);
}

void buffer_destroy_slab(freetpu_context* ctx, PooledSlab* slab) {
  if (!slab) return;
  if (ctx && ctx->mock_mode) {
    if (slab->data) {
      std::free(slab->data);
      slab->data = nullptr;
    }
    slab->iova_mapped = false;
    slab->dmabuf_fd = -1;
    return;
  }
#if defined(FREETPU_WITH_SOUTHBOUND) && FREETPU_WITH_SOUTHBOUND
  if (slab->southbound_registered) {
    if (ctx && context_southbound_open(ctx)) {
      southbound_retry_deferred_slabs(ctx);
      if (ctx->transport_ops->unregister_buffer(ctx, slab->iova) != FREETPU_OK) {
        // Keep descriptor and mapping alive for retry until unregistration
        // succeeds or SouthboundDevice is destroyed.
        std::lock_guard<std::mutex> lk(ctx->southbound_retain_mu);
        ctx->southbound_deferred_slabs.push_back(*slab);
        *slab = PooledSlab{};
        slab->dmabuf_fd = -1;
        return;
      }
    }
    release_southbound_slab_backing(slab);
    return;
  }
#endif
#if defined(__linux__)
  if (ctx && slab->iova_mapped && ctx->tpu_fd >= 0) {
    struct edgetpu_map_dmabuf_ioctl u {};
    u.offset = 0;
    u.size = slab->alloc_size;
    u.device_address = slab->iova;
    u.dmabuf_fd = slab->dmabuf_fd;
    u.flags = slab->map_flags;
    u.die_index = slab->die_index;
    ::ioctl(ctx->tpu_fd, EDGETPU_UNMAP_DMABUF, &u);
    slab->iova_mapped = false;
  }
  if (slab->data && slab->data != MAP_FAILED) {
    ::munmap(slab->data, slab->alloc_size);
    slab->data = nullptr;
  }
  if (slab->dmabuf_fd >= 0) {
    ::close(slab->dmabuf_fd);
    slab->dmabuf_fd = -1;
  }
#endif
}

void buffer_pool_clear(freetpu_context* ctx) {
  if (!ctx) return;
  std::lock_guard<std::mutex> lk(ctx->pool_mu);
  ob::PoolEntry* cur = ctx->pool_lru_head;
  while (cur) {
    ob::PoolEntry* next = cur->next;
    buffer_destroy_slab(ctx, &cur->slab);
    delete cur;
    cur = next;
  }
  ctx->pool_lru_head = nullptr;
  ctx->pool_lru_tail = nullptr;
  cur = ctx->pool_free_entries;
  while (cur) {
    ob::PoolEntry* next = cur->next;
    delete cur;
    cur = next;
  }
  ctx->pool_free_entries = nullptr;
  ctx->pool_buckets.clear();
  ctx->pool_current_bytes = 0;
  ctx->pool_current_count = 0;
}

void ext_dmabuf_clear(freetpu_context* ctx) {
  if (!ctx) return;
  if (context_southbound_open(ctx)) {
    std::vector<std::pair<uint64_t, ExternalDmabufMap>> entries;
    {
      std::lock_guard<std::mutex> lk(ctx->pool_mu);
      entries.reserve(ctx->ext_dmabuf_maps.size());
      for (const auto& kv : ctx->ext_dmabuf_maps) {
        entries.push_back(kv);
      }
    }
    for (const auto& kv : entries) {
      if (kv.second.southbound_registered &&
          ctx->transport_ops->unregister_buffer(ctx, kv.second.transport_handle) != FREETPU_OK) {
        // Retain refused external mapping until retry succeeds or device_close().
        continue;
      }
      freetpu_buffer* buf_to_free = nullptr;
      {
        std::lock_guard<std::mutex> lk(ctx->pool_mu);
        auto it = ctx->ext_dmabuf_maps.find(kv.first);
        if (it != ctx->ext_dmabuf_maps.end()) {
          buf_to_free = it->second.buf;
          ctx->ext_dmabuf_maps.erase(it);
        }
      }
      if (buf_to_free) {
        buf_to_free->slab.southbound_registered = false;
        buf_to_free->slab.iova_mapped = false;
        freetpu_buffer_free(buf_to_free);
      }
    }
    return;
  }

  std::vector<freetpu_buffer*> to_free;
  {
    std::lock_guard<std::mutex> lk(ctx->pool_mu);
    to_free.reserve(ctx->ext_dmabuf_maps.size());
    for (const auto& kv : ctx->ext_dmabuf_maps) {
      if (kv.second.buf) to_free.push_back(kv.second.buf);
    }
    ctx->ext_dmabuf_maps.clear();
  }
  for (freetpu_buffer* b : to_free) {
    if (b->slab.southbound_registered) {
      b->slab.southbound_registered = false;
      b->slab.iova_mapped = false;
    }
    freetpu_buffer_free(b);
  }
}

freetpu_status_t buffer_sync_begin_read(freetpu_buffer* buf) {
  if (!buf || !buf->ctx) return FREETPU_ERR_INVALID_ARG;
  if (buf->ctx->mock_mode || !buf->slab.is_dmabuf) return FREETPU_OK;
#if defined(__linux__)
  if (sync_dmabuf_fd(buf->slab.dmabuf_fd,
                     FREETPU_DMA_BUF_SYNC_START | FREETPU_DMA_BUF_SYNC_READ) != 0) {
    set_last_error(buf->ctx, "DMA_BUF_IOCTL_SYNC(START|READ) failed");
    return FREETPU_ERR_IOCTL;
  }
  return FREETPU_OK;
#else
  return FREETPU_ERR_UNSUPPORTED;
#endif
}

freetpu_status_t buffer_sync_end_read(freetpu_buffer* buf) {
  if (!buf || !buf->ctx) return FREETPU_ERR_INVALID_ARG;
  if (buf->ctx->mock_mode || !buf->slab.is_dmabuf) return FREETPU_OK;
#if defined(__linux__)
  if (sync_dmabuf_fd(buf->slab.dmabuf_fd,
                     FREETPU_DMA_BUF_SYNC_END | FREETPU_DMA_BUF_SYNC_READ) != 0) {
    set_last_error(buf->ctx, "DMA_BUF_IOCTL_SYNC(END|READ) failed");
    return FREETPU_ERR_IOCTL;
  }
  return FREETPU_OK;
#else
  return FREETPU_ERR_UNSUPPORTED;
#endif
}

freetpu_status_t buffer_sync_begin_write(freetpu_buffer* buf) {
  if (!buf || !buf->ctx) return FREETPU_ERR_INVALID_ARG;
  if (buf->ctx->mock_mode || !buf->slab.is_dmabuf) return FREETPU_OK;
#if defined(__linux__)
  if (sync_dmabuf_fd(buf->slab.dmabuf_fd,
                     FREETPU_DMA_BUF_SYNC_START | FREETPU_DMA_BUF_SYNC_WRITE) != 0) {
    set_last_error(buf->ctx, "DMA_BUF_IOCTL_SYNC(START|WRITE) failed");
    return FREETPU_ERR_IOCTL;
  }
  return FREETPU_OK;
#else
  return FREETPU_ERR_UNSUPPORTED;
#endif
}

freetpu_status_t buffer_sync_end_write(freetpu_buffer* buf) {
  if (!buf || !buf->ctx) return FREETPU_ERR_INVALID_ARG;
  if (buf->ctx->mock_mode || !buf->slab.is_dmabuf) return FREETPU_OK;
#if defined(__linux__)
  if (sync_dmabuf_fd(buf->slab.dmabuf_fd,
                     FREETPU_DMA_BUF_SYNC_END | FREETPU_DMA_BUF_SYNC_WRITE) != 0) {
    set_last_error(buf->ctx, "DMA_BUF_IOCTL_SYNC(END|WRITE) failed");
    return FREETPU_ERR_IOCTL;
  }
  return FREETPU_OK;
#else
  return FREETPU_ERR_UNSUPPORTED;
#endif
}

size_t buffer_slab_size(size_t requested) {
  return compute_slab_size(requested);
}

void buffer_retain(freetpu_buffer* buf) {
  if (!buf) return;
  buf->refcnt.fetch_add(1u, std::memory_order_relaxed);
}

}  // namespace ob

extern "C" {

freetpu_status_t freetpu_buffer_alloc(freetpu_context_t* ctx,
                            size_t size_bytes,
                            uint32_t flags,
                            freetpu_buffer_t** out_buf) {
  if (!ctx || !out_buf || size_bytes == 0) return FREETPU_ERR_INVALID_ARG;
  *out_buf = nullptr;

  const size_t slab_size = ob::compute_slab_size(size_bytes);
  if (slab_size < size_bytes) {
    ob::set_last_error(ctx, "buffer size overflow during slab rounding");
    return FREETPU_ERR_OVERFLOW;
  }
  // Always map bidirectional when pooled so any future caller can reuse the slab safely.
  const uint32_t map_flags =
      (flags & FREETPU_BUF_NO_POOL)
          ? ob::map_flags_from_ob_flags(flags)
          : ob::map_flags_from_ob_flags(FREETPU_BUF_BIDIRECTIONAL);

  ob::PooledSlab slab{};
  bool got_pooled = false;

  if (!(flags & FREETPU_BUF_NO_POOL)) {
    std::lock_guard<std::mutex> lk(ctx->pool_mu);
    // Exact match or best-fit fallback (<= 2x slab_size) via single O(log N) lower_bound.
    const size_t max_reuse =
        (slab_size <= (SIZE_MAX / 2u)) ? (slab_size * 2u) : SIZE_MAX;
    auto it = ctx->pool_buckets.lower_bound(slab_size);
    if (it != ctx->pool_buckets.end() && it->first <= max_reuse) {
      ob::PoolEntry* entry = it->second;
      ctx->pool_buckets.erase(it);
      ob::pool_lru_unlink_locked(ctx, entry);
      slab = entry->slab;
      ob::pool_recycle_entry_locked(ctx, entry);
      ctx->pool_current_bytes -= slab.alloc_size;
      ctx->pool_current_count -= 1u;
      ctx->pool_hits += 1u;
      got_pooled = true;
    } else {
      ctx->pool_misses += 1u;
    }
  }

  if (!got_pooled) {
    std::lock_guard<std::mutex> lk(ctx->pool_mu);
    freetpu_status_t st = ob::alloc_raw_slab(ctx, slab_size, map_flags, &slab);
    if (st != FREETPU_OK && ctx->pool_lru_head != nullptr) {
      ob::PoolEntry* cur = ctx->pool_lru_head;
      while (cur) {
        ob::PoolEntry* next = cur->next;
        ob::buffer_destroy_slab(ctx, &cur->slab);
        ob::pool_recycle_entry_locked(ctx, cur);
        cur = next;
      }
      ctx->pool_lru_head = nullptr;
      ctx->pool_lru_tail = nullptr;
      ctx->pool_buckets.clear();
      ctx->pool_current_bytes = 0;
      ctx->pool_current_count = 0;
      st = ob::alloc_raw_slab(ctx, slab_size, map_flags, &slab);
    }
    if (st != FREETPU_OK) return st;
  }

  freetpu_buffer* buf = new (std::nothrow) freetpu_buffer();
  if (!buf) {
    ob::buffer_destroy_slab(ctx, &slab);
    return FREETPU_ERR_NO_MEMORY;
  }
  buf->ctx = ctx;
  buf->slab = slab;
  buf->requested_size = size_bytes;
  buf->flags = flags;

  if ((flags & FREETPU_BUF_ZERO_INIT) && (got_pooled || !ctx->mock_mode)) {
#if defined(__linux__)
    if (!ctx->mock_mode && buf->slab.is_dmabuf) {
      ob::sync_dmabuf_fd(buf->slab.dmabuf_fd,
                         FREETPU_DMA_BUF_SYNC_START | FREETPU_DMA_BUF_SYNC_WRITE);
    }
#endif
    std::memset(buf->slab.data, 0, buf->slab.alloc_size);
#if defined(__linux__)
    if (!ctx->mock_mode && buf->slab.is_dmabuf) {
      ob::sync_dmabuf_fd(buf->slab.dmabuf_fd,
                         FREETPU_DMA_BUF_SYNC_END | FREETPU_DMA_BUF_SYNC_WRITE);
    }
#endif
  }

  *out_buf = buf;
  return FREETPU_OK;
}

void freetpu_buffer_free(freetpu_buffer_t* buf) {
  if (!buf) return;
  if (buf->refcnt.fetch_sub(1u, std::memory_order_acq_rel) > 1u) {
    return;
  }
  freetpu_context* ctx = buf->ctx;
  ob::PooledSlab slab = buf->slab;
  uint32_t flags = buf->flags;
  const bool is_external = buf->is_external_dmabuf;
  const uint64_t ext_offset = buf->external_offset;
  delete buf;

  if (!ctx) return;
  if (is_external) {
    if (slab.southbound_registered) {
      if (ob::context_southbound_open(ctx)) {
        (void)ctx->transport_ops->unregister_buffer(ctx, slab.iova);
      }
      return;
    }
#if defined(__linux__)
    if (!ctx->mock_mode && slab.iova_mapped && ctx->tpu_fd >= 0) {
      struct edgetpu_map_dmabuf_ioctl u {};
      u.offset = ext_offset;
      u.size = slab.alloc_size;
      u.device_address = slab.iova;
      u.dmabuf_fd = slab.dmabuf_fd;
      u.flags = slab.map_flags;
      u.die_index = slab.die_index;
      ::ioctl(ctx->tpu_fd, EDGETPU_UNMAP_DMABUF, &u);
    }
#else
    (void)ext_offset;
#endif
    return;
  }
  if ((flags & FREETPU_BUF_NO_POOL) || slab.southbound_tainted) {
    ob::buffer_destroy_slab(ctx, &slab);
    return;
  }

  std::lock_guard<std::mutex> lk(ctx->pool_mu);
  if (ctx->pool_max_bytes == 0u || ctx->pool_max_count == 0u ||
      slab.alloc_size > ctx->pool_max_bytes) {
    ob::buffer_destroy_slab(ctx, &slab);
    return;
  }
  // Evict oldest slabs until the returned slab fits within pool_max_bytes and FD-safe count cap.
  // Intrusive LRU tail + stored multimap iterator gives O(1) eviction without scanning buckets,
  // and C++17 node extraction reuses the evicted RB-tree node on re-insertion (0 allocs).
  std::multimap<size_t, ob::PoolEntry*>::node_type recycled_node;
  while (ctx->pool_lru_tail != nullptr &&
         (slab.alloc_size > ctx->pool_max_bytes - ctx->pool_current_bytes ||
          ctx->pool_current_count >= ctx->pool_max_count)) {
    ob::PoolEntry* victim_entry = ctx->pool_lru_tail;
    recycled_node = ctx->pool_buckets.extract(victim_entry->bucket_it);
    ob::pool_lru_unlink_locked(ctx, victim_entry);
    ob::PooledSlab victim = victim_entry->slab;
    ob::pool_recycle_entry_locked(ctx, victim_entry);
    ctx->pool_current_bytes -= victim.alloc_size;
    ctx->pool_current_count -= 1u;
    ob::buffer_destroy_slab(ctx, &victim);
  }

  ob::PoolEntry* entry = ob::pool_alloc_entry_locked(ctx);
  if (!entry) {
    ob::buffer_destroy_slab(ctx, &slab);
    return;
  }
  entry->slab = slab;
  ob::pool_lru_push_front_locked(ctx, entry);
  if (!recycled_node.empty()) {
    recycled_node.key() = slab.alloc_size;
    recycled_node.mapped() = entry;
    entry->bucket_it = ctx->pool_buckets.insert(std::move(recycled_node));
  } else {
    entry->bucket_it = ctx->pool_buckets.emplace(slab.alloc_size, entry);
  }
  ctx->pool_current_bytes += slab.alloc_size;
  ctx->pool_current_count += 1u;
}

void* freetpu_buffer_data(freetpu_buffer_t* buf) {
  return buf ? static_cast<void*>(buf->slab.data) : nullptr;
}

size_t freetpu_buffer_size(const freetpu_buffer_t* buf) {
  return buf ? buf->requested_size : 0u;
}

uint64_t freetpu_buffer_iova(const freetpu_buffer_t* buf) {
  return buf ? buf->slab.iova : 0u;
}

freetpu_status_t freetpu_buffer_sync_to_device(freetpu_buffer_t* buf) {
  if (!buf || !buf->ctx) return FREETPU_ERR_INVALID_ARG;
  if (buf->ctx->mock_mode || !buf->slab.is_dmabuf) return FREETPU_OK;
#if defined(__linux__)
  if (ob::sync_dmabuf_fd(buf->slab.dmabuf_fd,
                         FREETPU_DMA_BUF_SYNC_START | FREETPU_DMA_BUF_SYNC_WRITE) != 0 ||
      ob::sync_dmabuf_fd(buf->slab.dmabuf_fd,
                         FREETPU_DMA_BUF_SYNC_END | FREETPU_DMA_BUF_SYNC_WRITE) != 0) {
    ob::set_last_error(buf->ctx, "DMA_BUF_IOCTL_SYNC(WRITE) failed");
    return FREETPU_ERR_IOCTL;
  }
  return FREETPU_OK;
#else
  return FREETPU_ERR_UNSUPPORTED;
#endif
}

freetpu_status_t freetpu_buffer_sync_to_cpu(freetpu_buffer_t* buf) {
  if (!buf || !buf->ctx) return FREETPU_ERR_INVALID_ARG;
  if (buf->ctx->mock_mode || !buf->slab.is_dmabuf) return FREETPU_OK;
#if defined(__linux__)
  if (ob::sync_dmabuf_fd(buf->slab.dmabuf_fd,
                         FREETPU_DMA_BUF_SYNC_START | FREETPU_DMA_BUF_SYNC_READ) != 0 ||
      ob::sync_dmabuf_fd(buf->slab.dmabuf_fd,
                         FREETPU_DMA_BUF_SYNC_END | FREETPU_DMA_BUF_SYNC_READ) != 0) {
    ob::set_last_error(buf->ctx, "DMA_BUF_IOCTL_SYNC(READ) failed");
    return FREETPU_ERR_IOCTL;
  }
  return FREETPU_OK;
#else
  return FREETPU_ERR_UNSUPPORTED;
#endif
}

freetpu_status_t freetpu_buffer_write(freetpu_buffer_t* buf, const void* src, size_t bytes, size_t offset) {
  if (!buf || !buf->ctx) return FREETPU_ERR_INVALID_ARG;
  if (buf->slab.southbound_tainted) {
    ob::set_last_error(buf->ctx, "Buffer was involved in an uncertain SouthBound execution "
                                 "failure and cannot be overwritten");
    return FREETPU_ERR_DEVICE;
  }
  if (offset > buf->slab.alloc_size || bytes > buf->slab.alloc_size - offset) {
    return FREETPU_ERR_OVERFLOW;
  }
  if (bytes > 0 && !src) return FREETPU_ERR_INVALID_ARG;
  if (bytes > 0 && !buf->slab.data) return FREETPU_ERR_UNSUPPORTED;

#if defined(__linux__)
  if (!buf->ctx->mock_mode && buf->slab.is_dmabuf) {
    if (ob::sync_dmabuf_fd(buf->slab.dmabuf_fd,
                           FREETPU_DMA_BUF_SYNC_START | FREETPU_DMA_BUF_SYNC_WRITE) != 0) {
      ob::set_last_error(buf->ctx, "DMA_BUF_IOCTL_SYNC(START|WRITE) failed");
      return FREETPU_ERR_IOCTL;
    }
  }
#endif
  if (bytes > 0) {
    std::memcpy(buf->slab.data + offset, src, bytes);
  }
#if defined(__linux__)
  if (!buf->ctx->mock_mode && buf->slab.is_dmabuf) {
    if (ob::sync_dmabuf_fd(buf->slab.dmabuf_fd,
                           FREETPU_DMA_BUF_SYNC_END | FREETPU_DMA_BUF_SYNC_WRITE) != 0) {
      ob::set_last_error(buf->ctx, "DMA_BUF_IOCTL_SYNC(END|WRITE) failed");
      return FREETPU_ERR_IOCTL;
    }
  }
#endif
  return FREETPU_OK;
}

freetpu_status_t freetpu_buffer_read(freetpu_buffer_t* buf, void* dst, size_t bytes, size_t offset) {
  if (!buf || !buf->ctx) return FREETPU_ERR_INVALID_ARG;
  if (offset > buf->slab.alloc_size || bytes > buf->slab.alloc_size - offset) {
    return FREETPU_ERR_OVERFLOW;
  }
  if (bytes > 0 && !dst) return FREETPU_ERR_INVALID_ARG;
  if (bytes > 0 && !buf->slab.data) return FREETPU_ERR_UNSUPPORTED;

#if defined(__linux__)
  if (!buf->ctx->mock_mode && buf->slab.is_dmabuf) {
    if (ob::sync_dmabuf_fd(buf->slab.dmabuf_fd,
                           FREETPU_DMA_BUF_SYNC_START | FREETPU_DMA_BUF_SYNC_READ) != 0) {
      ob::set_last_error(buf->ctx, "DMA_BUF_IOCTL_SYNC(START|READ) failed");
      return FREETPU_ERR_IOCTL;
    }
  }
#endif
  if (bytes > 0) {
    std::memcpy(dst, buf->slab.data + offset, bytes);
  }
#if defined(__linux__)
  if (!buf->ctx->mock_mode && buf->slab.is_dmabuf) {
    if (ob::sync_dmabuf_fd(buf->slab.dmabuf_fd,
                           FREETPU_DMA_BUF_SYNC_END | FREETPU_DMA_BUF_SYNC_READ) != 0) {
      ob::set_last_error(buf->ctx, "DMA_BUF_IOCTL_SYNC(END|READ) failed");
      return FREETPU_ERR_IOCTL;
    }
  }
#endif
  return FREETPU_OK;
}

freetpu_status_t freetpu_context_buffer_pool_stats(const freetpu_context_t* ctx,
                                         size_t* out_pooled_bytes,
                                         size_t* out_pooled_count,
                                         uint64_t* out_pool_hits,
                                         uint64_t* out_pool_misses) {
  if (!ctx) return FREETPU_ERR_INVALID_ARG;
  std::lock_guard<std::mutex> lk(const_cast<freetpu_context*>(ctx)->pool_mu);
  if (out_pooled_bytes) *out_pooled_bytes = ctx->pool_current_bytes;
  if (out_pooled_count) *out_pooled_count = ctx->pool_current_count;
  if (out_pool_hits) *out_pool_hits = ctx->pool_hits;
  if (out_pool_misses) *out_pool_misses = ctx->pool_misses;
  return FREETPU_OK;
}

freetpu_status_t freetpu_dmabuf_map(freetpu_context_t* ctx,
                          int dmabuf_fd,
                          uint64_t offset,
                          uint64_t size,
                          uint32_t flags,
                          uint64_t* out_iova) {
  if (out_iova) *out_iova = 0u;
  if (!ctx || dmabuf_fd < 0 || size == 0u || !out_iova) {
    return FREETPU_ERR_INVALID_ARG;
  }
  if (offset > (UINT64_MAX - size) || size > (UINT64_MAX - 4095ULL) ||
      size > static_cast<uint64_t>(SIZE_MAX)) {
    return FREETPU_ERR_INVALID_ARG;
  }

  const uint32_t map_flags = ob::map_flags_from_ob_flags(flags);
  std::lock_guard<std::mutex> lk(ctx->pool_mu);

  if (ctx->mock_mode) {
    const uint64_t aligned = (size + 4095ULL) & ~4095ULL;
    const uint64_t step = (aligned > 0u) ? aligned : 4096ULL;
    if (step > UINT64_MAX - ctx->next_mock_iova) {
      return FREETPU_ERR_OVERFLOW;
    }
    const uint64_t iova = ctx->next_mock_iova;
    ctx->next_mock_iova += step;
    freetpu_buffer* ext_buf = new (std::nothrow) freetpu_buffer();
    if (!ext_buf) {
      return FREETPU_ERR_NO_MEMORY;
    }
    ext_buf->ctx = ctx;
    ext_buf->is_external_dmabuf = true;
    ext_buf->external_offset = offset;
    ext_buf->requested_size = static_cast<size_t>(size);
    ext_buf->flags = flags | FREETPU_BUF_NO_POOL;
    ext_buf->slab.dmabuf_fd = dmabuf_fd;
    ext_buf->slab.alloc_size = static_cast<size_t>(size);
    ext_buf->slab.iova = iova;
    ext_buf->slab.map_flags = map_flags;
    ext_buf->slab.die_index = 0xffffffffu;
    ext_buf->slab.iova_mapped = true;

    ob::ExternalDmabufMap rec{};
    rec.dmabuf_fd = dmabuf_fd;
    rec.offset = offset;
    rec.size = size;
    rec.iova = iova;
    rec.map_flags = map_flags;
    rec.die_index = 0xffffffffu;
    rec.buf = ext_buf;
    ctx->ext_dmabuf_maps[iova] = rec;
    *out_iova = iova;
    return FREETPU_OK;
  }

  if (ob::context_is_southbound(ctx)) {
    if (offset > static_cast<uint64_t>(SIZE_MAX)) {
      return FREETPU_ERR_INVALID_ARG;
    }
    uint64_t sb_handle = 0u;
    const freetpu_status_t rst = ctx->transport_ops->register_buffer(
        ctx, dmabuf_fd, static_cast<size_t>(offset), static_cast<size_t>(size), &sb_handle);
    if (rst != FREETPU_OK) return rst;

    const uint64_t aligned = (size + 4095ULL) & ~4095ULL;
    const uint64_t step = (aligned > 0u) ? aligned : 4096ULL;
    if (step > UINT64_MAX - ctx->next_mock_iova) {
      (void)ctx->transport_ops->unregister_buffer(ctx, sb_handle);
      return FREETPU_ERR_OVERFLOW;
    }
    const uint64_t token_iova = ctx->next_mock_iova;
    ctx->next_mock_iova += step;

    freetpu_buffer* ext_buf = new (std::nothrow) freetpu_buffer();
    if (!ext_buf) {
      (void)ctx->transport_ops->unregister_buffer(ctx, sb_handle);
      return FREETPU_ERR_NO_MEMORY;
    }
    ext_buf->ctx = ctx;
    ext_buf->is_external_dmabuf = true;
    ext_buf->external_offset = offset;
    ext_buf->requested_size = static_cast<size_t>(size);
    ext_buf->flags = flags | FREETPU_BUF_NO_POOL;
    ext_buf->slab.dmabuf_fd = dmabuf_fd;
    ext_buf->slab.alloc_size = static_cast<size_t>(size);
    ext_buf->slab.iova = sb_handle;
    ext_buf->slab.map_flags = map_flags;
    ext_buf->slab.die_index = 0xffffffffu;
    ext_buf->slab.southbound_registered = true;
    ext_buf->slab.iova_mapped = true;

    ob::ExternalDmabufMap rec{};
    rec.dmabuf_fd = dmabuf_fd;
    rec.offset = offset;
    rec.size = size;
    rec.iova = token_iova;
    rec.transport_handle = sb_handle;
    rec.map_flags = map_flags;
    rec.die_index = 0xffffffffu;
    rec.southbound_registered = true;
    rec.buf = ext_buf;
    ctx->ext_dmabuf_maps[token_iova] = rec;
    *out_iova = token_iova;
    return FREETPU_OK;
  }

#if defined(__linux__)
  if (ctx->tpu_fd < 0) {
    ob::set_last_error(ctx, "freetpu_dmabuf_map: EdgeTPU device fd is not open");
    return FREETPU_ERR_DEVICE;
  }
  struct edgetpu_map_dmabuf_ioctl m {};
  m.offset = offset;
  m.size = size;
  m.dmabuf_fd = dmabuf_fd;
  m.flags = map_flags;
  m.die_index = 0xffffffffu;
  if (::ioctl(ctx->tpu_fd, EDGETPU_MAP_DMABUF, &m) != 0) {
    const int e = errno;
    ob::set_last_error(ctx, "EDGETPU_MAP_DMABUF failed errno=" + std::to_string(e));
    return FREETPU_ERR_IOCTL;
  }
  freetpu_buffer* ext_buf = new (std::nothrow) freetpu_buffer();
  if (!ext_buf) {
    struct edgetpu_map_dmabuf_ioctl u {};
    u.offset = offset;
    u.size = size;
    u.device_address = m.device_address;
    u.dmabuf_fd = dmabuf_fd;
    u.flags = map_flags;
    u.die_index = m.die_index;
    ::ioctl(ctx->tpu_fd, EDGETPU_UNMAP_DMABUF, &u);
    return FREETPU_ERR_NO_MEMORY;
  }
  ext_buf->ctx = ctx;
  ext_buf->is_external_dmabuf = true;
  ext_buf->external_offset = offset;
  ext_buf->requested_size = static_cast<size_t>(size);
  ext_buf->flags = flags | FREETPU_BUF_NO_POOL;
  ext_buf->slab.dmabuf_fd = dmabuf_fd;
  ext_buf->slab.alloc_size = static_cast<size_t>(size);
  ext_buf->slab.iova = m.device_address;
  ext_buf->slab.map_flags = map_flags;
  ext_buf->slab.die_index = m.die_index;
  ext_buf->slab.iova_mapped = true;

  ob::ExternalDmabufMap rec{};
  rec.dmabuf_fd = dmabuf_fd;
  rec.offset = offset;
  rec.size = size;
  rec.iova = m.device_address;
  rec.map_flags = map_flags;
  rec.die_index = m.die_index;
  rec.buf = ext_buf;
  ctx->ext_dmabuf_maps[m.device_address] = rec;
  *out_iova = m.device_address;
  return FREETPU_OK;
#else
  ob::set_last_error(ctx, "Non-mock DMA-BUF mapping requires Linux/Android");
  return FREETPU_ERR_UNSUPPORTED;
#endif
}

freetpu_status_t freetpu_dmabuf_unmap(freetpu_context_t* ctx, uint64_t iova) {
  if (!ctx || iova == 0u) {
    return FREETPU_ERR_INVALID_ARG;
  }

  ob::ExternalDmabufMap rec{};
  bool is_sb = false;
  {
    std::lock_guard<std::mutex> lk(ctx->pool_mu);
    auto it = ctx->ext_dmabuf_maps.find(iova);
    if (it == ctx->ext_dmabuf_maps.end()) {
      return FREETPU_ERR_NOT_FOUND;
    }
    rec = it->second;
    is_sb = rec.southbound_registered;
    if (!is_sb) {
      ctx->ext_dmabuf_maps.erase(it);
    }
  }

  if (ctx->mock_mode) {
    if (rec.buf) freetpu_buffer_free(rec.buf);
    return FREETPU_OK;
  }

  if (is_sb) {
    if (ob::context_southbound_open(ctx)) {
      const freetpu_status_t ust =
          ctx->transport_ops->unregister_buffer(ctx, rec.transport_handle);
      if (ust != FREETPU_OK) {
        // Keep the token and registration intact so the caller can retry unmap.
        return ust;
      }
    }
    freetpu_buffer* buf_to_free = nullptr;
    {
      std::lock_guard<std::mutex> lk(ctx->pool_mu);
      auto it = ctx->ext_dmabuf_maps.find(iova);
      if (it != ctx->ext_dmabuf_maps.end()) {
        buf_to_free = it->second.buf;
        ctx->ext_dmabuf_maps.erase(it);
      }
    }
    if (buf_to_free) {
      buf_to_free->slab.southbound_registered = false;
      buf_to_free->slab.iova_mapped = false;
      freetpu_buffer_free(buf_to_free);
    }
    return FREETPU_OK;
  }

#if defined(__linux__)
  if (ctx->tpu_fd < 0) {
    if (rec.buf) {
      rec.buf->slab.iova_mapped = false;
      freetpu_buffer_free(rec.buf);
    }
    ob::set_last_error(ctx, "freetpu_dmabuf_unmap: EdgeTPU device fd is not open");
    return FREETPU_ERR_DEVICE;
  }
  if (rec.buf && rec.buf->refcnt.load(std::memory_order_acquire) > 1u) {
    // An abandoned timed-out credit still retains this IOVA; defer unmap until reaped.
    freetpu_buffer_free(rec.buf);
    return FREETPU_OK;
  }
  struct edgetpu_map_dmabuf_ioctl u {};
  u.offset = rec.offset;
  u.size = rec.size;
  u.device_address = rec.iova;
  u.dmabuf_fd = rec.dmabuf_fd;
  u.flags = rec.map_flags;
  u.die_index = rec.die_index;
  const int rc = ::ioctl(ctx->tpu_fd, EDGETPU_UNMAP_DMABUF, &u);
  const int saved_errno = (rc != 0) ? errno : 0;
  if (rec.buf) {
    rec.buf->slab.iova_mapped = false;
    freetpu_buffer_free(rec.buf);
  }
  if (rc != 0) {
    ob::set_last_error(ctx, "EDGETPU_UNMAP_DMABUF failed errno=" + std::to_string(saved_errno));
    return FREETPU_ERR_IOCTL;
  }
  return FREETPU_OK;
#else
  if (rec.buf) freetpu_buffer_free(rec.buf);
  ob::set_last_error(ctx, "Non-mock DMA-BUF unmapping requires Linux/Android");
  return FREETPU_ERR_UNSUPPORTED;
#endif
}

}  // extern "C"
