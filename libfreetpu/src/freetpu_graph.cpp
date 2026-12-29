#include "freetpu_internal.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ob {

namespace {

void destroy_cached_graph_resources(freetpu_context* ctx, CachedGraph* entry) {
  if (!entry) return;
  if (ctx && entry->transport_model && context_is_southbound(ctx)) {
    if (context_southbound_open(ctx)) {
      ctx->transport_ops->unload_graph(ctx, entry->transport_model);
    }
    entry->transport_model = nullptr;
    entry->model_handle = 0u;
  } else if (ctx && entry->model_handle != 0u) {
    uint8_t outer_unreg[64]{};
    size_t len = litebuf_build_vii_unregister_model(
        outer_unreg, sizeof(outer_unreg), entry->model_handle);
    if (len > 0u) {
      struct litebuf_vii_parsed_response resp {};
      uint16_t code = 0;
      device_submit_control(ctx, outer_unreg, len, &resp, &code, ctx->cfg.timeout_ms);
    }
    entry->model_handle = 0u;
  }
  if (entry->reg_cmd_buf) freetpu_buffer_free(entry->reg_cmd_buf);
  if (entry->params_buf && entry->owns_params_buf) freetpu_buffer_free(entry->params_buf);
  if (entry->vm_ir_buf) freetpu_buffer_free(entry->vm_ir_buf);
  if (entry->image_buf && entry->owns_image_buf) freetpu_buffer_free(entry->image_buf);
  if (entry->scratch_buf) freetpu_buffer_free(entry->scratch_buf);
  delete entry;
}

// Evict up to `max_evict` unreferenced LRU entries (called with ctx->cache_mu held).
size_t evict_unreferenced_batch_locked(freetpu_context* ctx, size_t max_evict) {
  size_t evicted = 0u;
  auto it = ctx->cache_lru.end();
  while (evicted < max_evict && it != ctx->cache_lru.begin()) {
    --it;
    CachedGraph* victim = *it;
    if (victim->ref_count == 0u) {
      it = ctx->cache_lru.erase(it);
      ctx->cache_map.erase(victim->key);
      victim->in_cache = false;
      ctx->cache_evictions += 1u;
      destroy_cached_graph_resources(ctx, victim);
      evicted += 1u;
    }
  }
  return evicted;
}

// Must be called with ctx->cache_mu held. Evicts unreferenced LRU entries
// until cache_lru.size() <= cache_capacity.
void evict_lru_locked(freetpu_context* ctx) {
  if (ctx->cache_lru.size() > ctx->cache_capacity) {
    evict_unreferenced_batch_locked(ctx, ctx->cache_lru.size() - ctx->cache_capacity);
  }
}

// Acquire shared read-only DMA-BUF for ext[1] RV64 DIVE interpreter when identical.
// Returns FREETPU_OK with `*out_buf` set and `*out_owned` indicating whether caller owns it.
freetpu_status_t acquire_image_buf(freetpu_context* ctx,
                              const uint8_t* image_bytes,
                              size_t image_size,
                              freetpu_buffer** out_buf,
                              bool* out_owned) {
  *out_buf = nullptr;
  *out_owned = true;
  if (!image_bytes || image_size == 0u) return FREETPU_ERR_INVALID_ARG;

  const char* share_env = std::getenv("FREETPU_SHARE_IMAGE");
  const bool allow_share = !(share_env && share_env[0] == '0' && share_env[1] == '\0');

  Sha256Digest digest{};
  if (allow_share) {
    sha256_compute(image_bytes, image_size, digest.bytes.data());

    std::lock_guard<std::mutex> lk(ctx->cache_mu);
    if (ctx->has_shared_image && ctx->shared_image_buf &&
        ctx->shared_image_size == image_size &&
        ctx->shared_image_sha256 == digest) {
      *out_buf = ctx->shared_image_buf;
      *out_owned = false;
      return FREETPU_OK;
    }
  }

  // Allocate & populate a new buffer outside cache_mu.
  // NOTE: Tensor G5 RV64 DIVE interpreter writes to its in-image .bss tail
  // (~0x9ac00..0x9c000) during RegisterModel, so image_buf MUST be mapped
  // FREETPU_BUF_BIDIRECTIONAL (matching tpu_baremetal_runner.cpp).
  freetpu_buffer* buf = nullptr;
  freetpu_status_t st = freetpu_buffer_alloc(
      ctx, image_size, FREETPU_BUF_BIDIRECTIONAL | FREETPU_BUF_NO_POOL | FREETPU_BUF_ZERO_INIT, &buf);
  if (st != FREETPU_OK) return st;
  st = freetpu_buffer_write(buf, image_bytes, image_size, 0u);
  if (st != FREETPU_OK) {
    freetpu_buffer_free(buf);
    return st;
  }

  if (!allow_share) {
    *out_buf = buf;
    *out_owned = true;
    return FREETPU_OK;
  }

  std::lock_guard<std::mutex> lk(ctx->cache_mu);
  if (!ctx->has_shared_image) {
    ctx->has_shared_image = true;
    ctx->shared_image_sha256 = digest;
    ctx->shared_image_size = image_size;
    ctx->shared_image_buf = buf;
    *out_buf = buf;
    *out_owned = false;
    return FREETPU_OK;
  }
  if (ctx->shared_image_buf && ctx->shared_image_size == image_size &&
      ctx->shared_image_sha256 == digest) {
    // Another thread populated the identical shared buffer first.
    freetpu_buffer_free(buf);
    *out_buf = ctx->shared_image_buf;
    *out_owned = false;
    return FREETPU_OK;
  }
  // Distinct ext[1] image: caller owns its private copy.
  *out_buf = buf;
  *out_owned = true;
  return FREETPU_OK;
}

constexpr size_t kSharedZeroParamsBytes = 8u * 1024u * 1024u;

freetpu_status_t acquire_shared_zero_params_buf(freetpu_context* ctx,
                                           size_t needed_bytes,
                                           freetpu_buffer** out_buf,
                                           bool* out_owned) {
  *out_buf = nullptr;
  *out_owned = true;
  const char* env = std::getenv("FREETPU_SHARE_ZERO_PARAMS");
  if ((env && env[0] == '0' && env[1] == '\0') || needed_bytes > kSharedZeroParamsBytes) {
    return FREETPU_ERR_UNSUPPORTED;
  }
  {
    std::lock_guard<std::mutex> lk(ctx->cache_mu);
    if (ctx->shared_zero_params_buf) {
      *out_buf = ctx->shared_zero_params_buf;
      *out_owned = false;
      return FREETPU_OK;
    }
  }
  freetpu_buffer* buf = nullptr;
  freetpu_status_t st = freetpu_buffer_alloc(
      ctx, kSharedZeroParamsBytes,
      FREETPU_BUF_BIDIRECTIONAL | FREETPU_BUF_NO_POOL | FREETPU_BUF_ZERO_INIT, &buf);
  if (st != FREETPU_OK) return st;
  {
    std::lock_guard<std::mutex> lk(ctx->cache_mu);
    if (!ctx->shared_zero_params_buf) {
      ctx->shared_zero_params_buf = buf;
      *out_buf = buf;
      *out_owned = false;
      return FREETPU_OK;
    }
    freetpu_buffer_free(buf);
    *out_buf = ctx->shared_zero_params_buf;
    *out_owned = false;
    return FREETPU_OK;
  }
}

freetpu_status_t upload_and_register_graph(freetpu_context* ctx,
                                      const uint8_t* blob,
                                      size_t blob_size,
                                      const ParsedDgc0& parsed,
                                      bool share_zero_params,
                                      CachedGraph** out_entry) {
  *out_entry = nullptr;
  CachedGraph* e = new (std::nothrow) CachedGraph();
  if (!e) return FREETPU_ERR_NO_MEMORY;
  e->ctx = ctx;
  e->parsed = parsed;

  if (context_is_southbound(ctx)) {
    void* sb_model = nullptr;
    const freetpu_status_t st =
        ctx->transport_ops->load_graph(ctx, blob, blob_size, parsed, &sb_model);
    if (st != FREETPU_OK) {
      delete e;
      return st;
    }
    e->transport_model = sb_model;
    e->model_handle = ctx->next_mock_model_handle.fetch_add(1u, std::memory_order_relaxed);
    *out_entry = e;
    return FREETPU_OK;
  }

  freetpu_status_t st = FREETPU_OK;
  do {
    if (parsed.dive_scratch_size >= UINT32_MAX || parsed.ext_dive_image.size > UINT32_MAX) {
      set_last_error(ctx, "DGC0 scratchpad or image size exceeds 32-bit firmware limit");
      st = FREETPU_ERR_OVERFLOW;
      break;
    }
    size_t scratch_sz =
        parsed.dive_scratch_size > 0u ? static_cast<size_t>(parsed.dive_scratch_size) : 4096u;
    st = freetpu_buffer_alloc(ctx, scratch_sz, FREETPU_BUF_BIDIRECTIONAL | FREETPU_BUF_ZERO_INIT, &e->scratch_buf);
    if (st != FREETPU_OK) break;

    st = acquire_image_buf(ctx,
                           blob + parsed.ext_dive_image.offset,
                           static_cast<size_t>(parsed.ext_dive_image.size),
                           &e->image_buf,
                           &e->owns_image_buf);
    if (st != FREETPU_OK) break;

    st = freetpu_buffer_alloc(ctx, static_cast<size_t>(parsed.ext_dive_vm_ir.size),
                         FREETPU_BUF_BIDIRECTIONAL, &e->vm_ir_buf);
    if (st != FREETPU_OK) break;
    st = freetpu_buffer_write(e->vm_ir_buf, blob + parsed.ext_dive_vm_ir.offset,
                         static_cast<size_t>(parsed.ext_dive_vm_ir.size), 0u);
    if (st != FREETPU_OK) break;

    struct litebuf_dive_buffer_slice param_slice {};
    uint32_t param_count = 0u;
    if (parsed.has_params) {
      bool shared_ok = false;
      if (share_zero_params) {
        freetpu_status_t sst = acquire_shared_zero_params_buf(
            ctx, static_cast<size_t>(parsed.ext_params.size),
            &e->params_buf, &e->owns_params_buf);
        if (sst == FREETPU_OK) {
          shared_ok = true;
        }
      }
      if (!shared_ok) {
        e->owns_params_buf = true;
        st = freetpu_buffer_alloc(ctx, static_cast<size_t>(parsed.ext_params.size),
                             FREETPU_BUF_BIDIRECTIONAL | FREETPU_BUF_ZERO_INIT, &e->params_buf);
        if (st != FREETPU_OK) break;
        st = freetpu_buffer_write(e->params_buf, blob + parsed.ext_params.offset,
                             static_cast<size_t>(parsed.ext_params.size), 0u);
        if (st != FREETPU_OK) break;
      }
      param_slice.address = e->params_buf->slab.iova;
      param_slice.size_bytes = parsed.ext_params.size;
      param_count = 1u;
    }

    uint8_t inner_reg[256]{};
    size_t inner_reg_len = litebuf_build_dive_register_interpreter(
        inner_reg, sizeof(inner_reg),
        e->vm_ir_buf->slab.iova, parsed.ext_dive_vm_ir.size,
        param_count ? &param_slice : nullptr, param_count, 0u, 0u);
    if (inner_reg_len == 0u) {
      set_last_error(ctx, "Failed building inner RegisterInterpreterModel Litebuf");
      st = FREETPU_ERR_OVERFLOW;
      break;
    }

    st = freetpu_buffer_alloc(ctx, inner_reg_len, FREETPU_BUF_BIDIRECTIONAL, &e->reg_cmd_buf);
    if (st != FREETPU_OK) break;
    st = freetpu_buffer_write(e->reg_cmd_buf, inner_reg, inner_reg_len, 0u);
    if (st != FREETPU_OK) break;

    uint8_t cluster = resolve_cluster_id(ctx, &parsed);
    struct litebuf_register_model_params rp {};
    rp.dive_cmd_address = e->reg_cmd_buf->slab.iova;
    rp.dive_cmd_size_bytes = static_cast<uint32_t>(inner_reg_len);
    rp.dive_image_address = e->image_buf->slab.iova;
    rp.dive_image_size_bytes = static_cast<uint32_t>(parsed.ext_dive_image.size);
    rp.dive_scratch_address = e->scratch_buf->slab.iova;
    rp.dive_scratch_size_bytes = static_cast<uint32_t>(parsed.dive_scratch_size);
    rp.dive_heap_size = parsed.dive_heap_size;
    rp.exec_field_29 = parsed.exec_field_29;
    rp.core_session_handle = 0u;
    rp.cluster_id = cluster;
    rp.exec_field_31 = resolve_tile_group_mask(ctx, &parsed);
    rp.exec_field_14 = parsed.exec_field_14;
    rp.compiler_cl = parsed.compiler_cl;
    rp.subgraph_flag_18 = parsed.subgraph_flag_18;
    rp.exec_field_34 = parsed.exec_field_34;
    rp.model_id = "Unknown";

    uint8_t outer_reg[256]{};
    size_t outer_reg_len = litebuf_build_vii_register_model(outer_reg, sizeof(outer_reg), &rp);
    if (outer_reg_len == 0u) {
      set_last_error(ctx, "Failed building outer RegisterModel Litebuf");
      st = FREETPU_ERR_OVERFLOW;
      break;
    }

    struct litebuf_vii_parsed_response reg_resp {};
    uint16_t resp_code = 0;
    st = device_submit_control(ctx, outer_reg, outer_reg_len, &reg_resp, &resp_code,
                               ctx->cfg.timeout_ms);
    if (st != FREETPU_OK) break;
    if (reg_resp.response_type != LITEBUF_VII_RESP_REGISTER_MODEL) {
      set_last_error(ctx, "Expected REGISTER_MODEL response type=2, got " +
                              std::to_string(reg_resp.response_type));
      st = FREETPU_ERR_FW_ERROR;
      break;
    }
    e->model_handle = reg_resp.handle;
    // RegisterModel is synchronous; return the 4 KiB inner registration command
    // buffer to the slab pool immediately so subsequent registrations reuse it
    // (zero per-graph FD retention and immediate buffer-pool hits).
    if (e->reg_cmd_buf) {
      freetpu_buffer_free(e->reg_cmd_buf);
      e->reg_cmd_buf = nullptr;
    }
  } while (false);

  if (st != FREETPU_OK) {
    destroy_cached_graph_resources(ctx, e);
    return st;
  }

  *out_entry = e;
  return FREETPU_OK;
}

}  // namespace

void graph_entry_unref_locked(freetpu_context* ctx, CachedGraph* entry) {
  if (!ctx || !entry) return;
  if (entry->ref_count > 0u) entry->ref_count -= 1u;
  if (entry->ref_count == 0u) {
    if (!entry->in_cache) {
      destroy_cached_graph_resources(ctx, entry);
    } else if (ctx->cache_lru.size() > ctx->cache_capacity) {
      evict_lru_locked(ctx);
    }
  }
}

void graph_cache_clear(freetpu_context* ctx) {
  if (!ctx) return;
  std::lock_guard<std::mutex> lk(ctx->cache_mu);
  for (CachedGraph* entry : ctx->cache_lru) {
    entry->in_cache = false;
    destroy_cached_graph_resources(ctx, entry);
  }
  ctx->cache_lru.clear();
  ctx->cache_map.clear();
}

void shared_image_clear(freetpu_context* ctx) {
  if (!ctx) return;
  std::lock_guard<std::mutex> lk(ctx->cache_mu);
  if (ctx->shared_image_buf) {
    freetpu_buffer_free(ctx->shared_image_buf);
    ctx->shared_image_buf = nullptr;
  }
  if (ctx->shared_zero_params_buf) {
    freetpu_buffer_free(ctx->shared_zero_params_buf);
    ctx->shared_zero_params_buf = nullptr;
  }
  ctx->has_shared_image = false;
  ctx->shared_image_size = 0;
}

bool graph_cache_lookup_entry_u64(freetpu_context* ctx, uint64_t cache_key, CachedGraph** out_entry) {
  if (!ctx || cache_key == 0u || !out_entry) return false;
  *out_entry = nullptr;
  CacheKey key {};
  key.is_u64 = true;
  key.u64_key = cache_key;

  std::lock_guard<std::mutex> lk(ctx->cache_mu);
  auto it = ctx->cache_map.find(key);
  if (it == ctx->cache_map.end()) return false;

  CachedGraph* entry = it->second;
  if (entry->lru_it != ctx->cache_lru.begin()) {
    ctx->cache_lru.splice(ctx->cache_lru.begin(), ctx->cache_lru, entry->lru_it);
  }
  entry->ref_count += 1u;
  ctx->cache_hits += 1u;
  *out_entry = entry;
  return true;
}

bool graph_cache_lookup_u64(freetpu_context* ctx, uint64_t cache_key, freetpu_graph_t** out_graph) {
  if (!ctx || cache_key == 0u || !out_graph) return false;
  *out_graph = nullptr;
  CachedGraph* entry = nullptr;
  if (!graph_cache_lookup_entry_u64(ctx, cache_key, &entry)) return false;

  freetpu_graph* handle = new (std::nothrow) freetpu_graph();
  if (!handle) {
    std::lock_guard<std::mutex> lk(ctx->cache_mu);
    ctx->cache_hits -= 1u;
    graph_entry_unref_locked(ctx, entry);
    return false;
  }
  handle->entry = entry;
  handle->was_cache_hit = true;
  *out_graph = handle;
  return true;
}

freetpu_status_t graph_submit_async_with_params(freetpu_graph_t* graph,
                                           freetpu_buffer* const* inputs,
                                           uint32_t num_inputs,
                                           freetpu_buffer* const* outputs,
                                           uint32_t num_outputs,
                                           const freetpu_buffer* override_params,
                                           freetpu_exec_handle_t* out_handle) {
  if (!graph || !graph->entry || !graph->entry->ctx || !out_handle) {
    return FREETPU_ERR_INVALID_ARG;
  }
  freetpu_context* ctx = graph->entry->ctx;
  ob::CachedGraph* entry = graph->entry;

  {
    std::lock_guard<std::mutex> lk(ctx->cache_mu);
    entry->ref_count += 1u;
  }

  freetpu_status_t st = device_submit_execute_async(
      ctx, entry, inputs, num_inputs, outputs, num_outputs, out_handle, override_params);
  if (st != FREETPU_OK) {
    std::lock_guard<std::mutex> lk(ctx->cache_mu);
    graph_entry_unref_locked(ctx, entry);
  }
  return st;
}

freetpu_status_t graph_register_dgc0_internal(freetpu_context* ctx,
                                         const void* dgc0_bytes,
                                         size_t dgc0_size,
                                         uint64_t cache_key,
                                         bool share_zero_params,
                                         CachedGraph** out_entry,
                                         bool* out_cache_hit) {
  if (!ctx || !out_entry) return FREETPU_ERR_INVALID_ARG;
  *out_entry = nullptr;
  if (out_cache_hit) *out_cache_hit = false;

  CacheKey key {};
  if (cache_key != 0u) {
    key.is_u64 = true;
    key.u64_key = cache_key;
  } else {
    if (!dgc0_bytes || dgc0_size == 0u) return FREETPU_ERR_INVALID_ARG;
    const uint8_t* hdr = static_cast<const uint8_t*>(dgc0_bytes);
    if (dgc0_size < 16u || std::memcmp(hdr + 4, "DGC0", 4) != 0) {
      set_last_error(ctx, "Buffer is not a valid DGC0 container");
      return FREETPU_ERR_BAD_DGC0;
    }
    key.is_u64 = false;
    sha256_compute(dgc0_bytes, dgc0_size, key.sha256.bytes.data());
  }

  {
    std::lock_guard<std::mutex> lk(ctx->cache_mu);
    auto it = ctx->cache_map.find(key);
    if (it != ctx->cache_map.end()) {
      CachedGraph* entry = it->second;
      if (entry->lru_it != ctx->cache_lru.begin()) {
        ctx->cache_lru.splice(ctx->cache_lru.begin(), ctx->cache_lru, entry->lru_it);
      }
      entry->ref_count += 1u;
      ctx->cache_hits += 1u;
      *out_entry = entry;
      if (out_cache_hit) *out_cache_hit = true;
      return FREETPU_OK;
    }
  }

  if (!dgc0_bytes || dgc0_size == 0u) {
    set_last_error(ctx, "Cache miss requires non-empty dgc0_bytes");
    return FREETPU_ERR_INVALID_ARG;
  }

  const uint8_t* bytes = static_cast<const uint8_t*>(dgc0_bytes);
  ParsedDgc0 parsed;
  std::string err;
  freetpu_status_t st = parse_dgc0_buffer(bytes, dgc0_size, &parsed, &err);
  if (st != FREETPU_OK) {
    set_last_error(ctx, err);
    return st;
  }

  CachedGraph* new_entry = nullptr;
  st = upload_and_register_graph(ctx, bytes, dgc0_size, parsed, share_zero_params, &new_entry);
  if (st != FREETPU_OK &&
      (st == FREETPU_ERR_FW_ERROR || st == FREETPU_ERR_NO_MEMORY || st == FREETPU_ERR_IOCTL)) {
    size_t evicted = 0u;
    {
      std::lock_guard<std::mutex> lk(ctx->cache_mu);
      if (!ctx->cache_lru.empty()) {
        size_t batch = std::max<size_t>(16u, ctx->cache_lru.size() / 4u);
        evicted = evict_unreferenced_batch_locked(ctx, batch);
      }
    }
    if (evicted > 0u) {
      st = upload_and_register_graph(ctx, bytes, dgc0_size, parsed, share_zero_params, &new_entry);
    }
  }
  if (st != FREETPU_OK) return st;

  new_entry->key = key;

  {
    std::lock_guard<std::mutex> lk(ctx->cache_mu);
    auto it = ctx->cache_map.find(key);
    if (it != ctx->cache_map.end()) {
      CachedGraph* existing = it->second;
      ctx->cache_lru.splice(ctx->cache_lru.begin(), ctx->cache_lru, existing->lru_it);
      existing->ref_count += 1u;
      ctx->cache_hits += 1u;
      *out_entry = existing;
      if (out_cache_hit) *out_cache_hit = true;
      destroy_cached_graph_resources(ctx, new_entry);
    } else {
      ctx->cache_misses += 1u;
      new_entry->ref_count = 1u;
      new_entry->in_cache = true;
      ctx->cache_lru.push_front(new_entry);
      new_entry->lru_it = ctx->cache_lru.begin();
      ctx->cache_map[key] = new_entry;
      evict_lru_locked(ctx);
      *out_entry = new_entry;
      if (out_cache_hit) *out_cache_hit = false;
    }
  }
  return FREETPU_OK;
}

}  // namespace ob

extern "C" {

freetpu_status_t freetpu_graph_register_dgc0(freetpu_context_t* ctx,
                                   const void* dgc0_bytes,
                                   size_t dgc0_size,
                                   uint64_t cache_key,
                                   freetpu_graph_t** out_graph) {
  if (!ctx || !out_graph) return FREETPU_ERR_INVALID_ARG;
  *out_graph = nullptr;

  ob::CachedGraph* entry = nullptr;
  bool was_hit = false;
  freetpu_status_t st = ob::graph_register_dgc0_internal(
      ctx, dgc0_bytes, dgc0_size, cache_key, false, &entry, &was_hit);
  if (st != FREETPU_OK) return st;

  freetpu_graph* handle = new (std::nothrow) freetpu_graph();
  if (!handle) {
    std::lock_guard<std::mutex> lk(ctx->cache_mu);
    ob::graph_entry_unref_locked(ctx, entry);
    return FREETPU_ERR_NO_MEMORY;
  }
  handle->entry = entry;
  handle->was_cache_hit = was_hit;
  *out_graph = handle;
  return FREETPU_OK;
}

freetpu_status_t freetpu_graph_register_dgc0_file(freetpu_context_t* ctx,
                                        const char* path,
                                        uint64_t cache_key,
                                        freetpu_graph_t** out_graph) {
  if (!ctx || !path || !path[0] || !out_graph) return FREETPU_ERR_INVALID_ARG;
  *out_graph = nullptr;

  // Fast path: when caller supplies an explicit cache_key, satisfy warm hits
  // directly from the in-memory LRU cache without touching the filesystem.
  if (cache_key != 0u && ob::graph_cache_lookup_u64(ctx, cache_key, out_graph)) {
    return FREETPU_OK;
  }

  int fd = ::open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    ob::set_last_error(ctx, std::string("open(") + path + ") failed errno=" +
                                std::to_string(errno));
    return FREETPU_ERR_IO;
  }
  struct stat st {};
  constexpr uint64_t kMaxDgc0FileBytes = 512ULL * 1024ULL * 1024ULL;
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
    ::close(fd);
    ob::set_last_error(ctx, std::string("fstat(") + path + ") failed, non-regular, or empty file");
    return FREETPU_ERR_IO;
  }
  const uint64_t file_bytes = static_cast<uint64_t>(st.st_size);
  if (file_bytes > kMaxDgc0FileBytes || file_bytes > static_cast<uint64_t>(SIZE_MAX)) {
    ::close(fd);
    ob::set_last_error(ctx, std::string("DGC0 file exceeds maximum size: ") + path);
    return FREETPU_ERR_OVERFLOW;
  }

  std::vector<uint8_t> blob(static_cast<size_t>(file_bytes));
  size_t got = 0;
  while (got < blob.size()) {
    ssize_t n = ::read(fd, blob.data() + got, blob.size() - got);
    if (n < 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      ob::set_last_error(ctx, std::string("read(") + path + ") failed errno=" +
                                  std::to_string(errno));
      return FREETPU_ERR_IO;
    }
    if (n == 0) break;
    got += static_cast<size_t>(n);
  }
  ::close(fd);
  if (got == 0u) {
    ob::set_last_error(ctx, std::string("read(") + path + ") returned 0 bytes");
    return FREETPU_ERR_IO;
  }
  blob.resize(got);

  return freetpu_graph_register_dgc0(ctx, blob.data(), blob.size(), cache_key, out_graph);
}

void freetpu_graph_release(freetpu_graph_t* graph) {
  if (!graph) return;
  ob::CachedGraph* entry = graph->entry;
  freetpu_context* ctx = entry ? entry->ctx : nullptr;
  delete graph;
  if (!ctx || !entry) return;
  std::lock_guard<std::mutex> lk(ctx->cache_mu);
  ob::graph_entry_unref_locked(ctx, entry);
}

freetpu_status_t freetpu_graph_get_info(const freetpu_graph_t* graph, freetpu_dgc0_info_t* out_info) {
  if (!graph || !graph->entry || !out_info) return FREETPU_ERR_INVALID_ARG;
  ob::fill_dgc0_info(graph->entry->parsed, graph->entry->model_handle,
                     graph->was_cache_hit, out_info);
  return FREETPU_OK;
}

freetpu_status_t freetpu_context_graph_cache_stats(const freetpu_context_t* ctx,
                                         size_t* out_entries,
                                         uint64_t* out_hits,
                                         uint64_t* out_misses,
                                         uint64_t* out_evictions) {
  if (!ctx) return FREETPU_ERR_INVALID_ARG;
  std::lock_guard<std::mutex> lk(const_cast<freetpu_context*>(ctx)->cache_mu);
  if (out_entries) *out_entries = ctx->cache_lru.size();
  if (out_hits) *out_hits = ctx->cache_hits;
  if (out_misses) *out_misses = ctx->cache_misses;
  if (out_evictions) *out_evictions = ctx->cache_evictions;
  return FREETPU_OK;
}

freetpu_status_t freetpu_graph_submit_async(freetpu_graph_t* graph,
                                  freetpu_buffer_t* const* inputs,
                                  uint32_t num_inputs,
                                  freetpu_buffer_t* const* outputs,
                                  uint32_t num_outputs,
                                  freetpu_exec_handle_t* out_handle) {
  if (!graph || !graph->entry || !graph->entry->ctx || !out_handle) {
    return FREETPU_ERR_INVALID_ARG;
  }
  freetpu_context* ctx = graph->entry->ctx;
  ob::CachedGraph* entry = graph->entry;

  // Pin entry while in-flight so freetpu_graph_release() is safe before wait()
  {
    std::lock_guard<std::mutex> lk(ctx->cache_mu);
    entry->ref_count += 1u;
  }

  freetpu_status_t st = ob::device_submit_execute_async(
      ctx, entry, inputs, num_inputs, outputs, num_outputs, out_handle);
  if (st != FREETPU_OK) {
    std::lock_guard<std::mutex> lk(ctx->cache_mu);
    ob::graph_entry_unref_locked(ctx, entry);
  }
  return st;
}

freetpu_status_t freetpu_graph_wait(freetpu_context_t* ctx,
                          freetpu_exec_handle_t handle,
                          uint32_t timeout_ms,
                          freetpu_invoke_stats_t* out_stats) {
  return ob::device_wait_handle(ctx, handle, timeout_ms, out_stats);
}

freetpu_status_t freetpu_graph_wait_all(freetpu_context_t* ctx, uint32_t timeout_ms) {
  return ob::device_wait_all(ctx, timeout_ms);
}

freetpu_status_t freetpu_graph_invoke(freetpu_graph_t* graph,
                            freetpu_buffer_t* const* inputs,
                            uint32_t num_inputs,
                            freetpu_buffer_t* const* outputs,
                            uint32_t num_outputs,
                            freetpu_invoke_stats_t* out_stats) {
  if (!graph || !graph->entry || !graph->entry->ctx) return FREETPU_ERR_INVALID_ARG;
  freetpu_context* ctx = graph->entry->ctx;

  freetpu_exec_handle_t h = 0;
  freetpu_status_t st = freetpu_graph_submit_async(graph, inputs, num_inputs, outputs, num_outputs, &h);
  if (st != FREETPU_OK) return st;

  st = freetpu_graph_wait(ctx, h, ctx->cfg.timeout_ms, out_stats);
  if (st == FREETPU_OK && out_stats && graph->was_cache_hit) {
    out_stats->flags |= FREETPU_STAT_FLAG_CACHE_HIT;
    out_stats->cache_hits = 1u;
  }
  return st;
}

}  // extern "C"
