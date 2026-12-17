#include "freetpu_internal.h"

#include <climits>
#include <cstring>

namespace ob {

namespace {

struct FbTable {
  size_t pos = 0;
  size_t vtable = 0;
  uint16_t vsz = 0;
  uint16_t osz = 0;
};

struct FbVec {
  size_t base = 0;
  uint32_t len = 0;
};

struct FbView {
  const uint8_t* data = nullptr;
  size_t size = 0;

  bool in_bounds(size_t off, size_t n) const {
    return off <= size && n <= size - off;
  }

  template <typename T>
  bool read(size_t off, T* out) const {
    if (!in_bounds(off, sizeof(T))) return false;
    std::memcpy(out, data + off, sizeof(T));
    return true;
  }

  bool follow_uoffset(size_t field_pos, size_t* target) const {
    uint32_t rel = 0;
    if (!read(field_pos, &rel) || rel < 4u) return false;
    if (field_pos > size - rel) return false;
    *target = field_pos + rel;
    return *target <= size;
  }

  bool read_table(size_t table_pos, FbTable* out) const {
    int32_t vtoff_rel = 0;
    if (!read(table_pos, &vtoff_rel)) return false;
    size_t vtable = 0;
    if (vtoff_rel >= 0) {
      const size_t u = static_cast<size_t>(vtoff_rel);
      if (u > table_pos) return false;
      vtable = table_pos - u;
    } else {
      // Cast via int64_t so INT32_MIN negation never invokes signed overflow.
      const size_t u = static_cast<size_t>(-static_cast<int64_t>(vtoff_rel));
      if (u > size - table_pos) return false;
      vtable = table_pos + u;
    }
    uint16_t vsz = 0, osz = 0;
    if (!read(vtable, &vsz) || !read(vtable + 2u, &osz) ||
        vsz < 4u || osz < 4u || (vsz & 1u) != 0u ||
        !in_bounds(vtable, vsz) || !in_bounds(table_pos, osz)) {
      return false;
    }
    out->pos = table_pos;
    out->vtable = vtable;
    out->vsz = vsz;
    out->osz = osz;
    return true;
  }

  enum class FieldStatus { Absent, Present, Corrupt };

  FieldStatus table_field_status(const FbTable& tbl,
                                 uint16_t slot,
                                 size_t* field_pos,
                                 size_t field_bytes = 1u) const {
    const size_t slot_off = 4u + static_cast<size_t>(slot) * 2u;
    if (slot_off + 2u > tbl.vsz) return FieldStatus::Absent;
    uint16_t foff = 0;
    std::memcpy(&foff, data + tbl.vtable + slot_off, sizeof(foff));
    if (foff == 0u) return FieldStatus::Absent;
    if (foff < 4u || field_bytes > tbl.osz || foff > tbl.osz - field_bytes) {
      return FieldStatus::Corrupt;
    }
    if (field_pos) *field_pos = tbl.pos + foff;
    return FieldStatus::Present;
  }

  template <typename T>
  bool read_field_checked(const FbTable& tbl, uint16_t slot, T def, T* out) const {
    size_t fp = 0;
    const FieldStatus st = table_field_status(tbl, slot, &fp, sizeof(T));
    if (st == FieldStatus::Corrupt) return false;
    if (st == FieldStatus::Absent) {
      *out = def;
      return true;
    }
    std::memcpy(out, data + fp, sizeof(T));
    return true;
  }

  FieldStatus byte_vector_status(const FbTable& tbl, uint16_t slot, FbView* sub) const {
    size_t fp = 0;
    const FieldStatus st = table_field_status(tbl, slot, &fp, 4u);
    if (st != FieldStatus::Present) return st;
    size_t vp = 0;
    uint32_t len = 0;
    if (!follow_uoffset(fp, &vp) || !read(vp, &len) || !in_bounds(vp + 4u, len)) {
      return FieldStatus::Corrupt;
    }
    sub->data = data + vp + 4u;
    sub->size = len;
    return FieldStatus::Present;
  }

  bool byte_vector_field(const FbTable& tbl, uint16_t slot, FbView* sub) const {
    return byte_vector_status(tbl, slot, sub) == FieldStatus::Present;
  }

  FieldStatus string_field_status(const FbTable& tbl, uint16_t slot, std::string* out) const {
    out->clear();
    FbView sub{};
    const FieldStatus st = byte_vector_status(tbl, slot, &sub);
    if (st == FieldStatus::Present) {
      out->assign(reinterpret_cast<const char*>(sub.data), sub.size);
    }
    return st;
  }

  FieldStatus uoffset_vector_status(const FbTable& tbl, uint16_t slot, FbVec* vec) const {
    vec->base = 0;
    vec->len = 0;
    size_t fp = 0;
    const FieldStatus st = table_field_status(tbl, slot, &fp, 4u);
    if (st != FieldStatus::Present) return st;
    size_t vp = 0;
    uint32_t len = 0;
    if (!follow_uoffset(fp, &vp) || !read(vp, &len) || len > 1000000u ||
        !in_bounds(vp + 4u, static_cast<size_t>(len) * 4u)) {
      return FieldStatus::Corrupt;
    }
    vec->base = vp + 4u;
    vec->len = len;
    return FieldStatus::Present;
  }

  bool uoffset_elem(const FbVec& vec, uint32_t idx, size_t* target) const {
    return follow_uoffset(vec.base + static_cast<size_t>(idx) * 4u, target);
  }

  FieldStatus i32_vector_status(const FbTable& tbl, uint16_t slot, FbVec* vec) const {
    return uoffset_vector_status(tbl, slot, vec);
  }

  int32_t i32_elem_unchecked(const FbVec& vec, uint32_t idx) const {
    int32_t v = 0;
    std::memcpy(&v, data + vec.base + static_cast<size_t>(idx) * 4u, sizeof(v));
    return v;
  }
};

size_t darwinn_dtype_bytes(uint8_t dtype) {
  switch (dtype) {
    case 1:
    case 2:
    case 8:
      return 1;
    case 3:
    case 5:
      return 2;
    case 4:
    case 6:
      return 4;
    case 7:
      return 8;
    default:
      return 1;
  }
}

void reset_parsed_dgc0(ParsedDgc0* out) {
  out->input_sizes.clear();
  out->output_sizes.clear();
  out->dive_scratch_size = 0;
  out->compiler_cl = 0;
  out->dive_heap_size = 0;
  out->exec_field_29 = 0;
  out->exec_field_14 = 0;
  out->cluster_id = LITEBUF_DEFAULT_CLUSTER_ID;
  out->exec_field_31 = 0;
  out->exec_field_34 = 0;
  out->subgraph_flag_18 = 0;
  out->ext_dive_vm_ir = Dgc0Slice{};
  out->ext_dive_image = Dgc0Slice{};
  out->has_params = false;
  out->ext_params = Dgc0Slice{};
}

}  // namespace

freetpu_status_t parse_dgc0_buffer(const uint8_t* data, size_t size,
                              ParsedDgc0* out, std::string* err) {
  if (!data || !out || size < 16u || std::memcmp(data + 4, "DGC0", 4) != 0) {
    if (err) *err = "Buffer is not a valid DGC0 container";
    return FREETPU_ERR_BAD_DGC0;
  }

  reset_parsed_dgc0(out);
  auto fail = [&](freetpu_status_t st, const char* msg) -> freetpu_status_t {
    reset_parsed_dgc0(out);
    if (err) *err = msg;
    return st;
  };

  FbView dgc{data, size};
  uint32_t dgc_root_pos = 0;
  FbTable dgc_root{};
  if (!dgc.read(0, &dgc_root_pos) || !dgc.read_table(dgc_root_pos, &dgc_root)) {
    return fail(FREETPU_ERR_BAD_DGC0, "Invalid DGC0 root table");
  }

  FbVec ext_vec{};
  if (dgc.uoffset_vector_status(dgc_root, 7u, &ext_vec) != FbView::FieldStatus::Present ||
      ext_vec.len < 2u) {
    return fail(FREETPU_ERR_BAD_DGC0, "Missing DGC0 external_buffers (< 2 entries)");
  }

  auto read_ext = [&](uint32_t idx, Dgc0Slice* s) -> bool {
    size_t tp = 0;
    FbTable ext_tbl{};
    if (!dgc.uoffset_elem(ext_vec, idx, &tp) || !dgc.read_table(tp, &ext_tbl)) {
      return false;
    }
    if (!dgc.read_field_checked(ext_tbl, 0u, uint64_t{0}, &s->offset) ||
        !dgc.read_field_checked(ext_tbl, 1u, uint64_t{0}, &s->size)) {
      return false;
    }
    return s->size > 0u && s->offset <= size && s->size <= size - s->offset;
  };
  if (!read_ext(0u, &out->ext_dive_vm_ir) || !read_ext(1u, &out->ext_dive_image)) {
    return fail(FREETPU_ERR_BAD_DGC0, "Out-of-bounds DGC0 external buffer ext[0]/ext[1]");
  }
  if (ext_vec.len >= 3u) {
    if (!read_ext(2u, &out->ext_params)) {
      return fail(FREETPU_ERR_BAD_DGC0, "Out-of-bounds DGC0 external buffer ext[2]");
    }
    out->has_params = true;
  }

  FbView dws{};
  if (!dgc.byte_vector_field(dgc_root, 0u, &dws) || dws.size < 16u ||
      std::memcmp(dws.data + 4, "DWS0", 4) != 0) {
    return fail(FREETPU_ERR_BAD_DGC0, "Missing or invalid nested Package DWS0 in DGC0 slot 0");
  }

  uint32_t pkg_root_pos = 0;
  FbTable pkg_root{};
  if (!dws.read(0, &pkg_root_pos) || !dws.read_table(pkg_root_pos, &pkg_root)) {
    return fail(FREETPU_ERR_BAD_DGC0, "Invalid DWS0 root table");
  }

  uint32_t pkg_cl = 0u;
  if (!dws.read_field_checked(pkg_root, 10u, uint32_t{0}, &pkg_cl)) {
    return fail(FREETPU_ERR_BAD_DGC0, "Corrupt DWS0 compiler_cl field");
  }
  out->compiler_cl = pkg_cl;
  if (out->compiler_cl == 0u) {
    uint64_t dgc_cl = 0u;
    if (!dgc.read_field_checked(dgc_root, 5u, uint64_t{0}, &dgc_cl)) {
      return fail(FREETPU_ERR_BAD_DGC0, "Corrupt DGC0 compiler_cl field");
    }
    out->compiler_cl = dgc_cl;
  }

  FbVec subgraphs{};
  size_t sg_pos = 0;
  FbTable sg{};
  if (dws.uoffset_vector_status(pkg_root, 3u, &subgraphs) != FbView::FieldStatus::Present ||
      subgraphs.len == 0u || !dws.uoffset_elem(subgraphs, 0u, &sg_pos) ||
      !dws.read_table(sg_pos, &sg)) {
    return fail(FREETPU_ERR_BAD_DGC0, "No valid SubGraph[0] in DWS0");
  }
  if (!dws.read_field_checked(sg, 18u, uint8_t{0}, &out->subgraph_flag_18)) {
    return fail(FREETPU_ERR_BAD_DGC0, "Corrupt DWS0 SubGraph flag_18 field");
  }

  FbVec tensors{};
  const FbView::FieldStatus tensors_st = dws.uoffset_vector_status(sg, 0u, &tensors);
  if (tensors_st == FbView::FieldStatus::Corrupt) {
    return fail(FREETPU_ERR_BAD_DGC0, "Corrupt DGC0 SubGraph tensors vector");
  }
  if (tensors_st == FbView::FieldStatus::Present) {
    for (uint32_t ti = 0u; ti < tensors.len; ++ti) {
      size_t tp = 0;
      FbTable tensor_tbl{};
      if (!dws.uoffset_elem(tensors, ti, &tp) || !dws.read_table(tp, &tensor_tbl)) {
        return fail(FREETPU_ERR_BAD_DGC0, "Corrupt DGC0 tensor table");
      }
      uint8_t storage = 0u;
      if (!dws.read_field_checked(tensor_tbl, 5u, uint8_t{0}, &storage)) {
        return fail(FREETPU_ERR_BAD_DGC0, "Corrupt DGC0 tensor storage field");
      }
      if (storage == 3u) {  // SCRATCHPAD
        FbVec dims{};
        const FbView::FieldStatus dims_st = dws.i32_vector_status(tensor_tbl, 0u, &dims);
        if (dims_st == FbView::FieldStatus::Corrupt) {
          return fail(FREETPU_ERR_BAD_DGC0, "Corrupt or oversized DGC0 scratchpad dimensions");
        }
        uint8_t dt = 2u;
        if (!dws.read_field_checked(tensor_tbl, 1u, uint8_t{2}, &dt)) {
          return fail(FREETPU_ERR_BAD_DGC0, "Corrupt DGC0 scratchpad dtype field");
        }
        // litebuf_vii_register_model.dive_scratch_size_bytes is uint32_t; enforce
        // strict < UINT32_MAX so registration never narrows or wraps.
        constexpr uint64_t kMaxDiveScratchBytes = static_cast<uint64_t>(UINT32_MAX) - 1u;
        uint64_t bytes = darwinn_dtype_bytes(dt);
        bool scratch_overflow = (bytes > kMaxDiveScratchBytes);
        if (dims_st == FbView::FieldStatus::Present) {
          for (uint32_t di = 0u; di < dims.len; ++di) {
            const int32_t d = dws.i32_elem_unchecked(dims, di);
            if (d < 0) {
              return fail(FREETPU_ERR_BAD_DGC0, "Negative DGC0 scratchpad dimension");
            }
            if (d == 0) {
              bytes = 0u;
              continue;
            }
            const uint64_t factor = static_cast<uint64_t>(d);
            if (bytes > (kMaxDiveScratchBytes / factor)) {
              scratch_overflow = true;
              break;
            }
            bytes *= factor;
          }
        }
        if (scratch_overflow) {
          return fail(FREETPU_ERR_OVERFLOW, "DGC0 scratchpad dimension product overflows");
        }
        if (bytes > out->dive_scratch_size) out->dive_scratch_size = bytes;
      }
    }
  }

  FbVec ops{};
  if (dws.uoffset_vector_status(sg, 3u, &ops) != FbView::FieldStatus::Present || ops.len == 0u) {
    return fail(FREETPU_ERR_BAD_DGC0, "No operations in SubGraph[0]");
  }

  FbTable op_call{};
  bool found_call = false;
  for (uint32_t oi = 0u; oi < ops.len; ++oi) {
    size_t op_pos = 0;
    FbTable op_tbl{};
    if (!dws.uoffset_elem(ops, oi, &op_pos) || !dws.read_table(op_pos, &op_tbl)) {
      return fail(FREETPU_ERR_BAD_DGC0, "Corrupt operation table in SubGraph[0]");
    }
    uint8_t detail_type = 0u;
    if (!dws.read_field_checked(op_tbl, 0u, uint8_t{0}, &detail_type)) {
      return fail(FREETPU_ERR_BAD_DGC0, "Corrupt operation detail_type in SubGraph[0]");
    }
    if (detail_type == 2u) {  // OpExecutableCall
      size_t fp = 0, call_pos = 0;
      if (dws.table_field_status(op_tbl, 1u, &fp, 4u) != FbView::FieldStatus::Present ||
          !dws.follow_uoffset(fp, &call_pos) || !dws.read_table(call_pos, &op_call)) {
        return fail(FREETPU_ERR_BAD_DGC0, "Corrupt OpExecutableCall detail table");
      }
      found_call = true;
      break;
    }
  }
  if (!found_call) {
    return fail(FREETPU_ERR_BAD_DGC0, "No OpExecutableCall (detail_type=2) in SubGraph[0]");
  }

  FbView mexec{};
  if (!dws.byte_vector_field(op_call, 0u, &mexec) || mexec.size < 8u) {
    return fail(FREETPU_ERR_BAD_DGC0, "Missing nested MultiExecutable in OpExecutableCall");
  }
  uint32_t me_root_pos = 0;
  FbTable me_root{};
  if (!mexec.read(0, &me_root_pos) || !mexec.read_table(me_root_pos, &me_root)) {
    return fail(FREETPU_ERR_BAD_DGC0, "Invalid MultiExecutable root table");
  }
  FbVec execs{};
  size_t ex_pos = 0;
  FbTable ex{};
  if (mexec.uoffset_vector_status(me_root, 1u, &execs) != FbView::FieldStatus::Present ||
      execs.len == 0u || !mexec.uoffset_elem(execs, 0u, &ex_pos) ||
      !mexec.read_table(ex_pos, &ex)) {
    return fail(FREETPU_ERR_BAD_DGC0, "No valid Executable[0] in MultiExecutable");
  }

  auto read_io_sizes = [&](uint16_t slot, std::vector<uint64_t>* sizes) -> freetpu_status_t {
    sizes->clear();
    FbVec vec{};
    if (mexec.uoffset_vector_status(ex, slot, &vec) != FbView::FieldStatus::Present ||
        vec.len == 0u) {
      return FREETPU_ERR_BAD_DGC0;
    }
    if (vec.len > FREETPU_MAX_GRAPH_IO) {
      return FREETPU_ERR_BAD_DGC0;
    }
    sizes->reserve(vec.len);
    for (uint32_t i = 0u; i < vec.len; ++i) {
      size_t tp = 0;
      FbTable io_tbl{};
      if (!mexec.uoffset_elem(vec, i, &tp) || !mexec.read_table(tp, &io_tbl)) {
        return FREETPU_ERR_BAD_DGC0;
      }
      uint64_t sz64 = 0u;
      uint32_t sz32 = 0u;
      if (!mexec.read_field_checked(io_tbl, 3u, uint64_t{0}, &sz64) ||
          !mexec.read_field_checked(io_tbl, 1u, uint32_t{0}, &sz32)) {
        return FREETPU_ERR_BAD_DGC0;
      }
      const uint64_t sz = (sz64 != 0u) ? sz64 : static_cast<uint64_t>(sz32);
      if (sz == 0u) {
        return FREETPU_ERR_BAD_DGC0;
      }
      sizes->push_back(sz);
    }
    return FREETPU_OK;
  };
  if (read_io_sizes(3u, &out->input_sizes) != FREETPU_OK ||
      read_io_sizes(4u, &out->output_sizes) != FREETPU_OK) {
    return fail(FREETPU_ERR_BAD_DGC0, "Executable missing or invalid input/output descriptor");
  }

  int64_t raw_heap_size = 0;
  int64_t raw_field_29 = 0;
  uint32_t hw_cluster = LITEBUF_DEFAULT_CLUSTER_ID;
  if (!mexec.read_field_checked(ex, 14u, uint32_t{0}, &out->exec_field_14) ||
      !mexec.read_field_checked(ex, 28u, int64_t{0}, &raw_heap_size) ||
      !mexec.read_field_checked(ex, 29u, int64_t{0}, &raw_field_29) ||
      !mexec.read_field_checked(ex, 31u, uint8_t{0}, &out->exec_field_31) ||
      !mexec.read_field_checked(ex, 34u, uint8_t{0}, &out->exec_field_34) ||
      !mexec.read_field_checked(ex, 8u, static_cast<uint32_t>(LITEBUF_DEFAULT_CLUSTER_ID),
                                &hw_cluster)) {
    return fail(FREETPU_ERR_BAD_DGC0, "Corrupt Executable metadata field");
  }
  if (raw_heap_size < static_cast<int64_t>(INT32_MIN) ||
      raw_heap_size > static_cast<int64_t>(INT32_MAX) ||
      raw_field_29 < static_cast<int64_t>(INT32_MIN) ||
      raw_field_29 > static_cast<int64_t>(INT32_MAX)) {
    return fail(FREETPU_ERR_OVERFLOW, "Executable heap/field_29 overflows int32_t");
  }
  out->dive_heap_size = static_cast<int32_t>(raw_heap_size);
  out->exec_field_29 = static_cast<int32_t>(raw_field_29);

  std::string exec_arch;
  if (mexec.string_field_status(ex, 1u, &exec_arch) == FbView::FieldStatus::Corrupt) {
    return fail(FREETPU_ERR_BAD_DGC0, "Corrupt Executable arch field");
  }
  if (exec_arch.rfind("santafe", 0) == 0) {
    out->cluster_id = 0u;
  } else {
    out->cluster_id = static_cast<uint8_t>(hw_cluster & 0xffu);
  }
  return FREETPU_OK;
}

void fill_dgc0_info(const ParsedDgc0& parsed, uint32_t model_handle,
                    bool cache_hit, freetpu_dgc0_info_t* out) {
  if (!out) return;
  std::memset(out, 0, sizeof(*out));
  out->num_inputs = static_cast<uint32_t>(parsed.input_sizes.size());
  out->num_outputs = static_cast<uint32_t>(parsed.output_sizes.size());
  for (uint32_t i = 0; i < out->num_inputs && i < FREETPU_MAX_GRAPH_IO; ++i) {
    out->input_sizes[i] = parsed.input_sizes[i];
  }
  for (uint32_t i = 0; i < out->num_outputs && i < FREETPU_MAX_GRAPH_IO; ++i) {
    out->output_sizes[i] = parsed.output_sizes[i];
  }
  out->dive_scratch_size = parsed.dive_scratch_size;
  out->ext_vm_ir_size = parsed.ext_dive_vm_ir.size;
  out->ext_image_size = parsed.ext_dive_image.size;
  out->ext_params_size = parsed.has_params ? parsed.ext_params.size : 0u;
  out->compiler_cl = parsed.compiler_cl;
  out->model_handle = model_handle;
  out->cluster_id = parsed.cluster_id;
  out->has_params = parsed.has_params ? 1u : 0u;
  out->cache_hit = cache_hit ? 1u : 0u;
}

}  // namespace ob

extern "C" {

freetpu_status_t freetpu_dgc0_inspect(const void* dgc0_bytes,
                            size_t dgc0_size,
                            freetpu_dgc0_info_t* out_info) {
  if (!dgc0_bytes || dgc0_size == 0 || !out_info) return FREETPU_ERR_INVALID_ARG;
  ob::ParsedDgc0 parsed;
  std::string err;
  freetpu_status_t st = ob::parse_dgc0_buffer(
      static_cast<const uint8_t*>(dgc0_bytes), dgc0_size, &parsed, &err);
  if (st != FREETPU_OK) return st;
  ob::fill_dgc0_info(parsed, 0u, false, out_info);
  return FREETPU_OK;
}

}  // extern "C"
