// SPDX-License-Identifier: Apache-2.0
// Clean-room DMG0 model container builder and validator for the optional
// SouthBound transport. Built strictly from FlatBuffers wire encoding and
// FreeTPU's existing clean-room DGC0 framing (zero dlopen, zero vendor headers).

#include "freetpu_internal.h"
#include "freetpu_southbound.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace ob {
namespace {

constexpr size_t kDgc0ExternalAlign = 64u;
constexpr size_t kDmg0GraphAlign = 4096u;
constexpr size_t kMaxFunctionNameBytes = 256u;
constexpr size_t kMaxGraphsPerContainer = 1024u;
constexpr size_t kDmg0HeaderOverheadReserve = 64u * 1024u;
constexpr uint64_t kDmg0Version = 1u;
constexpr uint32_t kDmg0Flags = 7u;

freetpu_status_t fail_err(std::string* error, freetpu_status_t status, std::string message) {
  if (error) *error = std::move(message);
  return status;
}

bool align_up_checked(size_t value, size_t align, size_t* out) {
  if (align == 0u || (align & (align - 1u)) != 0u) return false;
  const size_t mask = align - 1u;
  if (value > SIZE_MAX - mask) return false;
  *out = (value + mask) & ~mask;
  return true;
}

bool add_checked(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return false;
  *out = a + b;
  return true;
}

// Minimal back-to-front FlatBuffer encoder (Apache-2.0 FlatBuffers wire format).
class MinimalFbBuilder {
 public:
  MinimalFbBuilder() { buf_.reserve(8192u); }

  uint32_t pos() const { return static_cast<uint32_t>(buf_.size()); }

  void pad(size_t n) { buf_.insert(buf_.end(), n, 0u); }

  void prep(size_t align, size_t additional_bytes = 0u) {
    if (align > minalign_) minalign_ = align;
    const size_t align_size = (~(buf_.size() + additional_bytes) + 1u) & (align - 1u);
    pad(align_size);
  }

  void push_bytes_rev(const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    buf_.reserve(buf_.size() + len);
    for (size_t i = len; i > 0u; --i) {
      buf_.push_back(p[i - 1u]);
    }
  }

  void push_u8(uint8_t v) {
    prep(1u);
    buf_.push_back(v);
  }

  void push_u32(uint32_t v) {
    prep(4u);
    push_bytes_rev(&v, sizeof(v));
  }

  void push_i32(int32_t v) {
    prep(4u);
    push_bytes_rev(&v, sizeof(v));
  }

  void push_u64(uint64_t v) {
    prep(8u);
    push_bytes_rev(&v, sizeof(v));
  }

  void push_uoffset(uint32_t target_off) {
    prep(4u);
    const uint32_t rel = pos() - target_off + 4u;
    push_bytes_rev(&rel, sizeof(rel));
  }

  uint32_t create_string(const std::string& s) {
    prep(4u, s.size() + 1u);
    push_u8(0u);
    if (!s.empty()) push_bytes_rev(s.data(), s.size());
    push_u32(static_cast<uint32_t>(s.size()));
    return pos();
  }

  uint32_t create_vector_bytes(const uint8_t* data, size_t len, size_t align) {
    const size_t eff_align = std::max<size_t>(4u, align);
    prep(eff_align, len);
    if (len > 0u && data) push_bytes_rev(data, len);
    push_u32(static_cast<uint32_t>(len));
    return pos();
  }

  uint32_t create_vector_uoffsets(const uint32_t* offs, size_t count) {
    prep(4u, count * 4u);
    for (size_t i = count; i > 0u; --i) push_uoffset(offs[i - 1u]);
    push_u32(static_cast<uint32_t>(count));
    return pos();
  }

  void start_table() {
    cur_fields_.clear();
    table_start_ = pos();
  }

  void add_u32_force(uint16_t slot, uint32_t v) {
    push_u32(v);
    cur_fields_.push_back({slot, pos()});
  }

  void add_u64_force(uint16_t slot, uint64_t v) {
    push_u64(v);
    cur_fields_.push_back({slot, pos()});
  }

  void add_uoffset(uint16_t slot, uint32_t off) {
    if (off != 0u) {
      push_uoffset(off);
      cur_fields_.push_back({slot, pos()});
    }
  }

  uint32_t end_table() {
    push_i32(0);
    const uint32_t table_off = pos();
    int32_t max_slot = -1;
    for (const auto& f : cur_fields_) {
      if (static_cast<int32_t>(f.first) > max_slot) {
        max_slot = static_cast<int32_t>(f.first);
      }
    }
    const size_t nslots = (max_slot >= 0) ? static_cast<size_t>(max_slot + 1) : 0u;
    const uint16_t obj_size = static_cast<uint16_t>(table_off - table_start_);
    const uint16_t vt_size = static_cast<uint16_t>(4u + 2u * nslots);
    std::vector<uint8_t> vt_bytes(vt_size, 0u);
    std::memcpy(vt_bytes.data(), &vt_size, sizeof(vt_size));
    std::memcpy(vt_bytes.data() + 2u, &obj_size, sizeof(obj_size));
    for (const auto& f : cur_fields_) {
      const uint16_t rel = static_cast<uint16_t>(table_off - f.second);
      std::memcpy(vt_bytes.data() + 4u + static_cast<size_t>(f.first) * 2u, &rel, sizeof(rel));
    }

    int32_t soff = 0;
    bool found = false;
    for (const auto& vt : vtables_) {
      if (vt.second == vt_bytes) {
        soff = static_cast<int32_t>(vt.first) - static_cast<int32_t>(table_off);
        found = true;
        break;
      }
    }
    if (!found) {
      prep(2u, vt_bytes.size());
      push_bytes_rev(vt_bytes.data(), vt_bytes.size());
      const uint32_t vt_off = pos();
      vtables_.push_back({vt_off, std::move(vt_bytes)});
      soff = static_cast<int32_t>(vt_off) - static_cast<int32_t>(table_off);
    }
    const auto* sp = reinterpret_cast<const uint8_t*>(&soff);
    buf_[table_off - 4u] = sp[3];
    buf_[table_off - 3u] = sp[2];
    buf_[table_off - 2u] = sp[1];
    buf_[table_off - 1u] = sp[0];
    return table_off;
  }

  std::vector<uint8_t> finish(uint32_t root_off, const char file_id_4[4]) {
    prep(minalign_, 8u);
    push_bytes_rev(file_id_4, 4u);
    push_uoffset(root_off);
    std::vector<uint8_t> out(buf_.size());
    for (size_t i = 0u; i < buf_.size(); ++i) {
      out[i] = buf_[buf_.size() - 1u - i];
    }
    return out;
  }

 private:
  std::vector<uint8_t> buf_;
  size_t minalign_ = 1u;
  std::vector<std::pair<uint32_t, std::vector<uint8_t>>> vtables_;
  std::vector<std::pair<uint16_t, uint32_t>> cur_fields_;
  uint32_t table_start_ = 0u;
};

// Bounds-checked FlatBuffer reader for DMG0 inspection and DGC0 hash refresh.
struct CheckedFbView {
  const uint8_t* data = nullptr;
  size_t size = 0u;

  struct Table {
    size_t pos = 0u;
    size_t vtable = 0u;
    uint16_t vsz = 0u;
    uint16_t osz = 0u;
  };

  struct Vec {
    size_t base = 0u;
    uint32_t len = 0u;
  };

  enum class FieldStatus { Absent, Present, Corrupt };

  bool in_bounds(size_t off, size_t n) const { return off <= size && n <= size - off; }

  template <typename T>
  bool read(size_t off, T* out) const {
    if (!in_bounds(off, sizeof(T))) return false;
    std::memcpy(out, data + off, sizeof(T));
    return true;
  }

  bool follow_uoffset(size_t field_pos, size_t* target) const {
    uint32_t rel = 0u;
    if (!read(field_pos, &rel) || rel < 4u || rel > size - field_pos) return false;
    *target = field_pos + rel;
    return *target <= size;
  }

  bool read_table(size_t table_pos, Table* out) const {
    int32_t vtoff_rel = 0;
    if (!read(table_pos, &vtoff_rel)) return false;
    size_t vtable = 0u;
    if (vtoff_rel >= 0) {
      const size_t u = static_cast<size_t>(vtoff_rel);
      if (u > table_pos) return false;
      vtable = table_pos - u;
    } else {
      const size_t u = static_cast<size_t>(-static_cast<int64_t>(vtoff_rel));
      if (u > size - table_pos) return false;
      vtable = table_pos + u;
    }
    uint16_t vsz = 0u;
    uint16_t osz = 0u;
    if (!read(vtable, &vsz) || !read(vtable + 2u, &osz) || vsz < 4u || osz < 4u ||
        (vsz & 1u) != 0u || !in_bounds(vtable, vsz) || !in_bounds(table_pos, osz)) {
      return false;
    }
    out->pos = table_pos;
    out->vtable = vtable;
    out->vsz = vsz;
    out->osz = osz;
    return true;
  }

  FieldStatus field_pos(const Table& tbl, uint16_t slot, size_t field_bytes,
                        size_t* out_pos) const {
    const size_t slot_off = 4u + static_cast<size_t>(slot) * 2u;
    if (slot_off + 2u > tbl.vsz) return FieldStatus::Absent;
    uint16_t foff = 0u;
    std::memcpy(&foff, data + tbl.vtable + slot_off, sizeof(foff));
    if (foff == 0u) return FieldStatus::Absent;
    if (foff < 4u || field_bytes > tbl.osz || foff > tbl.osz - field_bytes) {
      return FieldStatus::Corrupt;
    }
    if (out_pos) *out_pos = tbl.pos + foff;
    return FieldStatus::Present;
  }

  template <typename T>
  bool read_scalar(const Table& tbl, uint16_t slot, T def, T* out) const {
    size_t fp = 0u;
    const FieldStatus st = field_pos(tbl, slot, sizeof(T), &fp);
    if (st == FieldStatus::Corrupt) return false;
    if (st == FieldStatus::Absent) {
      *out = def;
      return true;
    }
    std::memcpy(out, data + fp, sizeof(T));
    return true;
  }

  FieldStatus byte_vec(const Table& tbl, uint16_t slot, size_t* out_off, size_t* out_len) const {
    size_t fp = 0u;
    const FieldStatus st = field_pos(tbl, slot, 4u, &fp);
    if (st != FieldStatus::Present) return st;
    size_t vp = 0u;
    uint32_t len = 0u;
    if (!follow_uoffset(fp, &vp) || !read(vp, &len) || !in_bounds(vp + 4u, len)) {
      return FieldStatus::Corrupt;
    }
    *out_off = vp + 4u;
    *out_len = len;
    return FieldStatus::Present;
  }

  FieldStatus string_field(const Table& tbl, uint16_t slot, std::string* out) const {
    out->clear();
    size_t off = 0u;
    size_t len = 0u;
    const FieldStatus st = byte_vec(tbl, slot, &off, &len);
    if (st != FieldStatus::Present) return st;
    // FlatBuffer strings must be NUL-terminated within buffer bounds.
    if (!in_bounds(off + len, 1u) || data[off + len] != 0u) return FieldStatus::Corrupt;
    out->assign(reinterpret_cast<const char*>(data + off), len);
    return FieldStatus::Present;
  }

  FieldStatus uoffset_vec(const Table& tbl, uint16_t slot, Vec* out) const {
    out->base = 0u;
    out->len = 0u;
    size_t fp = 0u;
    const FieldStatus st = field_pos(tbl, slot, 4u, &fp);
    if (st != FieldStatus::Present) return st;
    size_t vp = 0u;
    uint32_t len = 0u;
    if (!follow_uoffset(fp, &vp) || !read(vp, &len) || len > 1000000u ||
        !in_bounds(vp + 4u, static_cast<size_t>(len) * 4u)) {
      return FieldStatus::Corrupt;
    }
    out->base = vp + 4u;
    out->len = len;
    return FieldStatus::Present;
  }

  bool uoffset_elem(const Vec& vec, uint32_t idx, size_t* target) const {
    return follow_uoffset(vec.base + static_cast<size_t>(idx) * 4u, target);
  }
};

// Best-effort refresh of DGC0 model_hash (root slot 4) and MultiExecutable
// executable_hash (Executable[0] slot 22) after splicing static ext[2] weights,
// preventing service-side hash collisions across containers with different weights.
void refresh_dgc0_hashes_after_weight_splice(std::vector<uint8_t>* dgc0) {
  if (!dgc0 || dgc0->size() < 16u) return;
  uint8_t digest[32]{};
  sha256_compute(dgc0->data(), dgc0->size(), digest);
  uint64_t exec_hash = 0u;
  uint64_t model_hash = 0u;
  std::memcpy(&exec_hash, digest, sizeof(exec_hash));
  std::memcpy(&model_hash, digest + 8u, sizeof(model_hash));

  CheckedFbView dgc{dgc0->data(), dgc0->size()};
  uint32_t root_pos = 0u;
  CheckedFbView::Table root{};
  if (!dgc.read(0u, &root_pos) || !dgc.read_table(root_pos, &root)) return;

  size_t model_hash_pos = 0u;
  if (dgc.field_pos(root, 4u, sizeof(uint64_t), &model_hash_pos) ==
      CheckedFbView::FieldStatus::Present) {
    std::memcpy(dgc0->data() + model_hash_pos, &model_hash, sizeof(model_hash));
  }

  size_t dws_off = 0u;
  size_t dws_len = 0u;
  if (dgc.byte_vec(root, 0u, &dws_off, &dws_len) != CheckedFbView::FieldStatus::Present ||
      dws_len < 16u) {
    return;
  }
  CheckedFbView dws{dgc0->data() + dws_off, dws_len};
  uint32_t pkg_pos = 0u;
  CheckedFbView::Table pkg{};
  CheckedFbView::Vec sgs{};
  size_t sg_pos = 0u;
  CheckedFbView::Table sg{};
  CheckedFbView::Vec ops{};
  if (!dws.read(0u, &pkg_pos) || !dws.read_table(pkg_pos, &pkg) ||
      dws.uoffset_vec(pkg, 3u, &sgs) != CheckedFbView::FieldStatus::Present || sgs.len == 0u ||
      !dws.uoffset_elem(sgs, 0u, &sg_pos) || !dws.read_table(sg_pos, &sg) ||
      dws.uoffset_vec(sg, 3u, &ops) != CheckedFbView::FieldStatus::Present) {
    return;
  }

  for (uint32_t oi = 0u; oi < ops.len; ++oi) {
    size_t op_pos = 0u;
    CheckedFbView::Table op{};
    uint8_t detail_type = 0u;
    if (!dws.uoffset_elem(ops, oi, &op_pos) || !dws.read_table(op_pos, &op) ||
        !dws.read_scalar(op, 0u, uint8_t{0}, &detail_type) || detail_type != 2u) {
      continue;
    }
    size_t det_fp = 0u;
    size_t det_pos = 0u;
    CheckedFbView::Table det{};
    size_t me_off = 0u;
    size_t me_len = 0u;
    if (dws.field_pos(op, 1u, 4u, &det_fp) != CheckedFbView::FieldStatus::Present ||
        !dws.follow_uoffset(det_fp, &det_pos) || !dws.read_table(det_pos, &det) ||
        dws.byte_vec(det, 0u, &me_off, &me_len) != CheckedFbView::FieldStatus::Present ||
        me_len < 8u) {
      return;
    }
    CheckedFbView me{dgc0->data() + dws_off + me_off, me_len};
    uint32_t me_root_pos = 0u;
    CheckedFbView::Table me_root{};
    CheckedFbView::Vec execs{};
    size_t ex_pos = 0u;
    CheckedFbView::Table ex{};
    size_t ex_hash_pos = 0u;
    if (me.read(0u, &me_root_pos) && me.read_table(me_root_pos, &me_root) &&
        me.uoffset_vec(me_root, 1u, &execs) == CheckedFbView::FieldStatus::Present &&
        execs.len > 0u && me.uoffset_elem(execs, 0u, &ex_pos) && me.read_table(ex_pos, &ex) &&
        me.field_pos(ex, 22u, sizeof(uint64_t), &ex_hash_pos) ==
            CheckedFbView::FieldStatus::Present) {
      std::memcpy(dgc0->data() + dws_off + me_off + ex_hash_pos, &exec_hash, sizeof(exec_hash));
    }
    return;
  }
}

bool validate_function_name(const std::string& name, std::string* error) {
  if (name.empty()) {
    if (error) *error = "function name must not be empty";
    return false;
  }
  if (name.size() > kMaxFunctionNameBytes) {
    if (error) *error = "function name exceeds maximum length";
    return false;
  }
  if (name.find('\0') != std::string::npos) {
    if (error) *error = "function name must not contain embedded NUL bytes";
    return false;
  }
  return true;
}

freetpu_status_t convert_io_sizes(const std::vector<uint64_t>& parsed_sizes,
                                  const std::vector<size_t>& expected_sizes,
                                  const char* label,
                                  bool require_non_empty,
                                  std::vector<size_t>* out_sizes,
                                  std::string* error) {
  out_sizes->clear();
  if (require_non_empty && parsed_sizes.empty()) {
    return fail_err(error, FREETPU_ERR_BAD_DGC0, std::string("DGC0 has no ") + label);
  }
  out_sizes->reserve(parsed_sizes.size());
  for (uint64_t sz : parsed_sizes) {
    if (sz == 0u) {
      return fail_err(error, FREETPU_ERR_INVALID_ARG,
                      std::string("DGC0 ") + label + " size must be non-zero");
    }
    if (sz > static_cast<uint64_t>(SIZE_MAX)) {
      return fail_err(error, FREETPU_ERR_OVERFLOW,
                      std::string("DGC0 ") + label + " size overflows size_t");
    }
    out_sizes->push_back(static_cast<size_t>(sz));
  }
  if (!expected_sizes.empty()) {
    for (size_t sz : expected_sizes) {
      if (sz == 0u) {
        return fail_err(error, FREETPU_ERR_INVALID_ARG,
                        std::string("expected ") + label + " size must be non-zero");
      }
    }
    if (expected_sizes.size() != out_sizes->size()) {
      return fail_err(error, FREETPU_ERR_INVALID_ARG,
                      std::string("expected ") + label + " count does not match DGC0");
    }
    for (size_t i = 0u; i < expected_sizes.size(); ++i) {
      if (expected_sizes[i] != (*out_sizes)[i]) {
        return fail_err(error, FREETPU_ERR_INVALID_ARG,
                        std::string("expected ") + label + " byte size does not match DGC0");
      }
    }
  }
  return FREETPU_OK;
}

struct PreparedGraph {
  std::string          function;
  const uint8_t*       bytes = nullptr;
  size_t               size = 0u;
  std::vector<uint8_t> owned_bytes;  // populated only when weights are spliced in
  std::vector<size_t>  input_bytes;
  std::vector<size_t>  output_bytes;
};

freetpu_status_t validate_and_prepare_graph(const SouthboundGraphSpec& spec,
                                            PreparedGraph* out,
                                            std::string* error) {
  if (!validate_function_name(spec.function, error)) {
    return FREETPU_ERR_INVALID_ARG;
  }
  if (!spec.dgc0_bytes || spec.dgc0_size == 0u) {
    return fail_err(error, FREETPU_ERR_INVALID_ARG, "DGC0 program buffer is empty");
  }
  if (spec.dgc0_size > kMaxSouthboundContainerBytes) {
    return fail_err(error, FREETPU_ERR_OVERFLOW,
                    "DGC0 program exceeds maximum SouthBound container size");
  }
  if ((spec.weights == nullptr) != (spec.weights_size == 0u)) {
    return fail_err(error, FREETPU_ERR_INVALID_ARG,
                    "weights pointer and weights_size must both be null/0 or both be non-zero");
  }

  ParsedDgc0 parsed{};
  std::string parse_err;
  const freetpu_status_t pst =
      parse_dgc0_buffer(spec.dgc0_bytes, spec.dgc0_size, &parsed, &parse_err);
  if (pst != FREETPU_OK) {
    return fail_err(error, pst, parse_err.empty() ? "invalid DGC0 container" : parse_err);
  }

  if ((parsed.ext_dive_vm_ir.offset % kDgc0ExternalAlign) != 0u ||
      (parsed.ext_dive_image.offset % kDgc0ExternalAlign) != 0u ||
      (parsed.has_params && (parsed.ext_params.offset % kDgc0ExternalAlign) != 0u)) {
    return fail_err(error, FREETPU_ERR_BAD_DGC0,
                    "DGC0 external buffer offset is not 64-byte aligned");
  }

  freetpu_status_t st = convert_io_sizes(parsed.input_sizes, spec.input_bytes, "input",
                                         /*require_non_empty=*/false, &out->input_bytes, error);
  if (st != FREETPU_OK) return st;
  st = convert_io_sizes(parsed.output_sizes, spec.output_bytes, "output",
                        /*require_non_empty=*/true, &out->output_bytes, error);
  if (st != FREETPU_OK) return st;

  out->function = spec.function;
  if (spec.weights != nullptr) {
    if (!parsed.has_params) {
      return fail_err(error, FREETPU_ERR_INVALID_ARG,
                      "DGC0 program is weightless (no ext[2]); pass dynamic weights as an input "
                      "buffer or pass weights=nullptr/0");
    }
    if (static_cast<uint64_t>(spec.weights_size) != parsed.ext_params.size) {
      return fail_err(error, FREETPU_ERR_INVALID_ARG,
                      "static weights_size does not match DGC0 ext[2] size");
    }
    out->owned_bytes.assign(spec.dgc0_bytes, spec.dgc0_bytes + spec.dgc0_size);
    std::memcpy(out->owned_bytes.data() + static_cast<size_t>(parsed.ext_params.offset),
                spec.weights, spec.weights_size);
    refresh_dgc0_hashes_after_weight_splice(&out->owned_bytes);
    out->bytes = out->owned_bytes.data();
    out->size = out->owned_bytes.size();
  } else {
    out->bytes = spec.dgc0_bytes;
    out->size = spec.dgc0_size;
  }
  return FREETPU_OK;
}

}  // namespace

freetpu_status_t build_southbound_multigraph_container(
    const std::vector<SouthboundGraphSpec>& specs,
    std::vector<uint8_t>* out_container,
    std::vector<std::vector<size_t>>* out_input_bytes,
    std::vector<std::vector<size_t>>* out_output_bytes,
    std::string* error) {
  if (!out_container) {
    return fail_err(error, FREETPU_ERR_INVALID_ARG, "no output container pointer");
  }
  out_container->clear();
  if (out_input_bytes) out_input_bytes->clear();
  if (out_output_bytes) out_output_bytes->clear();

  if (specs.empty()) {
    return fail_err(error, FREETPU_ERR_INVALID_ARG, "at least one graph is required");
  }
  if (specs.size() > kMaxGraphsPerContainer) {
    return fail_err(error, FREETPU_ERR_OVERFLOW, "too many graphs for one DMG0 container");
  }

  std::vector<PreparedGraph> prepared;
  prepared.reserve(specs.size());
  std::set<std::string> seen_names;
  size_t estimated_total = kDmg0HeaderOverheadReserve;

  for (const SouthboundGraphSpec& spec : specs) {
    PreparedGraph pg{};
    const freetpu_status_t st = validate_and_prepare_graph(spec, &pg, error);
    if (st != FREETPU_OK) return st;
    if (!seen_names.insert(pg.function).second) {
      return fail_err(error, FREETPU_ERR_INVALID_ARG,
                      "duplicate function name in DMG0 container: " + pg.function);
    }

    size_t aligned_graph_bytes = 0u;
    if (!align_up_checked(pg.size, kDmg0GraphAlign, &aligned_graph_bytes) ||
        !add_checked(aligned_graph_bytes, kDmg0GraphAlign, &aligned_graph_bytes) ||
        !add_checked(estimated_total, aligned_graph_bytes, &estimated_total) ||
        estimated_total > kMaxSouthboundContainerBytes) {
      return fail_err(error, FREETPU_ERR_OVERFLOW,
                      "DMG0 container size exceeds safe FlatBuffer limit");
    }
    prepared.push_back(std::move(pg));
  }

  MinimalFbBuilder fb;
  std::vector<uint32_t> graph_tables;
  graph_tables.reserve(prepared.size());
  for (const PreparedGraph& pg : prepared) {
    const uint32_t name_off = fb.create_string(pg.function);
    const uint32_t bytes_off = fb.create_vector_bytes(pg.bytes, pg.size, kDmg0GraphAlign);
    fb.start_table();
    fb.add_uoffset(1u, bytes_off);
    fb.add_uoffset(0u, name_off);
    graph_tables.push_back(fb.end_table());
  }
  const uint32_t graphs_vec = fb.create_vector_uoffsets(graph_tables.data(), graph_tables.size());
  const uint32_t empty_exts = fb.create_vector_uoffsets(nullptr, 0u);

  fb.start_table();
  fb.add_u32_force(3u, kDmg0Flags);
  fb.add_uoffset(2u, graphs_vec);
  fb.add_uoffset(1u, empty_exts);
  fb.add_u64_force(0u, kDmg0Version);
  const uint32_t root = fb.end_table();

  std::vector<uint8_t> container = fb.finish(root, "DMG0");
  if (container.size() > kMaxSouthboundContainerBytes) {
    return fail_err(error, FREETPU_ERR_OVERFLOW, "built DMG0 container exceeds size limit");
  }

  *out_container = std::move(container);
  if (out_input_bytes) {
    out_input_bytes->reserve(prepared.size());
    for (auto& pg : prepared) out_input_bytes->push_back(std::move(pg.input_bytes));
  }
  if (out_output_bytes) {
    out_output_bytes->reserve(prepared.size());
    for (auto& pg : prepared) out_output_bytes->push_back(std::move(pg.output_bytes));
  }
  return FREETPU_OK;
}

freetpu_status_t build_southbound_program(const SouthboundGraphSpec& spec,
                                          SouthboundProgram* out,
                                          std::string* error) {
  if (!out) {
    return fail_err(error, FREETPU_ERR_INVALID_ARG, "no output SouthboundProgram pointer");
  }
  *out = SouthboundProgram{};

  std::vector<uint8_t> container;
  std::vector<std::vector<size_t>> in_lists;
  std::vector<std::vector<size_t>> out_lists;
  const freetpu_status_t st = build_southbound_multigraph_container(
      {spec}, &container, &in_lists, &out_lists, error);
  if (st != FREETPU_OK) return st;

  out->container = std::move(container);
  out->function = spec.function;
  out->input_bytes = std::move(in_lists[0]);
  out->output_bytes = std::move(out_lists[0]);
  return FREETPU_OK;
}

freetpu_status_t build_southbound_gemm_program(const freetpu_gemm_desc_t& desc,
                                               const uint8_t* dive_interp,
                                               size_t dive_interp_size,
                                               freetpu_target_t target,
                                               const char* function_name,
                                               bool dynamic_weights,
                                               SouthboundProgram* out,
                                               std::string* error) {
  if (!out) {
    return fail_err(error, FREETPU_ERR_INVALID_ARG, "no output SouthboundProgram pointer");
  }
  *out = SouthboundProgram{};
  if (!function_name || !function_name[0]) {
    return fail_err(error, FREETPU_ERR_INVALID_ARG, "function name must not be empty");
  }
  if (!dive_interp || dive_interp_size == 0u) {
    return fail_err(error, FREETPU_ERR_INVALID_ARG,
                    "missing external RV64 DIVE interpreter image (ext[1])");
  }

  std::vector<uint8_t> dgc0;
  std::string emit_err;
  freetpu_status_t st = FREETPU_OK;
  if (dynamic_weights) {
    uint32_t ext2_bytes = 0u;
    st = build_dgc0_dyn_weights(desc, dive_interp, dive_interp_size, &dgc0, &ext2_bytes, &emit_err,
                                target);
  } else {
    GemmSynthResult parts{};
    st = synthesize_gemm_parts(desc, &parts, &emit_err, target);
    if (st == FREETPU_OK) {
      st = build_dgc0_from_parts(desc, parts, dive_interp, dive_interp_size, &dgc0, &emit_err,
                                 target);
    }
  }
  if (st != FREETPU_OK) {
    return fail_err(error, st, emit_err.empty() ? "failed to emit GEMM DGC0 program" : emit_err);
  }

  SouthboundGraphSpec spec{};
  spec.function = function_name;
  spec.dgc0_bytes = dgc0.data();
  spec.dgc0_size = dgc0.size();
  return build_southbound_program(spec, out, error);
}

freetpu_status_t inspect_southbound_container(const uint8_t* data,
                                              size_t size,
                                              SouthboundContainerInfo* out,
                                              std::string* error) {
  if (!out) {
    return fail_err(error, FREETPU_ERR_INVALID_ARG, "no output SouthboundContainerInfo pointer");
  }
  *out = SouthboundContainerInfo{};
  if (!data || size < 16u || std::memcmp(data + 4u, "DMG0", 4u) != 0) {
    return fail_err(error, FREETPU_ERR_BAD_DGC0, "buffer is not a valid DMG0 container");
  }
  if (size > kMaxSouthboundContainerBytes) {
    return fail_err(error, FREETPU_ERR_OVERFLOW, "DMG0 container exceeds maximum size");
  }

  CheckedFbView view{data, size};
  uint32_t root_pos = 0u;
  CheckedFbView::Table root{};
  if (!view.read(0u, &root_pos) || !view.read_table(root_pos, &root)) {
    return fail_err(error, FREETPU_ERR_BAD_DGC0, "invalid DMG0 root table");
  }

  uint64_t version = 0u;
  uint32_t flags = 0u;
  if (!view.read_scalar(root, 0u, uint64_t{0}, &version) ||
      !view.read_scalar(root, 3u, uint32_t{0}, &flags)) {
    return fail_err(error, FREETPU_ERR_BAD_DGC0, "corrupt DMG0 header scalars");
  }

  CheckedFbView::Vec ext_vec{};
  const CheckedFbView::FieldStatus ext_st = view.uoffset_vec(root, 1u, &ext_vec);
  if (ext_st == CheckedFbView::FieldStatus::Corrupt) {
    return fail_err(error, FREETPU_ERR_BAD_DGC0, "corrupt DMG0 external_buffers vector");
  }
  if (ext_st == CheckedFbView::FieldStatus::Present) {
    for (uint32_t i = 0u; i < ext_vec.len; ++i) {
      size_t tp = 0u;
      CheckedFbView::Table ext_tbl{};
      uint64_t off = 0u;
      uint64_t sz = 0u;
      if (!view.uoffset_elem(ext_vec, i, &tp) || !view.read_table(tp, &ext_tbl) ||
          !view.read_scalar(ext_tbl, 0u, uint64_t{0}, &off) ||
          !view.read_scalar(ext_tbl, 1u, uint64_t{0}, &sz) ||
          sz == 0u || off > size || sz > size - off || (off % kDgc0ExternalAlign) != 0u) {
        return fail_err(error, FREETPU_ERR_BAD_DGC0, "invalid DMG0 external buffer entry");
      }
    }
  }

  CheckedFbView::Vec graphs_vec{};
  if (view.uoffset_vec(root, 2u, &graphs_vec) != CheckedFbView::FieldStatus::Present ||
      graphs_vec.len == 0u) {
    return fail_err(error, FREETPU_ERR_BAD_DGC0, "DMG0 container has no graphs");
  }
  if (graphs_vec.len > kMaxGraphsPerContainer) {
    return fail_err(error, FREETPU_ERR_OVERFLOW, "DMG0 graph count exceeds limit");
  }

  std::set<std::string> seen_names;
  out->version = version;
  out->flags = flags;
  out->size_bytes = size;
  out->graphs.reserve(graphs_vec.len);

  for (uint32_t gi = 0u; gi < graphs_vec.len; ++gi) {
    size_t gp = 0u;
    CheckedFbView::Table gtbl{};
    if (!view.uoffset_elem(graphs_vec, gi, &gp) || !view.read_table(gp, &gtbl)) {
      return fail_err(error, FREETPU_ERR_BAD_DGC0, "corrupt DMG0 graph table");
    }
    SouthboundGraphInfo info{};
    if (view.string_field(gtbl, 0u, &info.function) != CheckedFbView::FieldStatus::Present ||
        !validate_function_name(info.function, error)) {
      return fail_err(error, FREETPU_ERR_BAD_DGC0, "missing or invalid DMG0 graph function name");
    }
    if (!seen_names.insert(info.function).second) {
      return fail_err(error, FREETPU_ERR_BAD_DGC0,
                      "duplicate function name in DMG0 container: " + info.function);
    }
    if (view.byte_vec(gtbl, 1u, &info.dgc0_offset, &info.dgc0_size) !=
            CheckedFbView::FieldStatus::Present ||
        info.dgc0_size < 16u) {
      return fail_err(error, FREETPU_ERR_BAD_DGC0, "missing or corrupt DMG0 graph payload");
    }
    if ((info.dgc0_offset % kDgc0ExternalAlign) != 0u) {
      return fail_err(error, FREETPU_ERR_BAD_DGC0, "DMG0 embedded DGC0 is not 64-byte aligned");
    }

    ParsedDgc0 parsed{};
    std::string parse_err;
    const freetpu_status_t pst =
        parse_dgc0_buffer(data + info.dgc0_offset, info.dgc0_size, &parsed, &parse_err);
    if (pst != FREETPU_OK) {
      return fail_err(error, pst,
                      parse_err.empty() ? "corrupt embedded DGC0 in DMG0" : parse_err);
    }
    const freetpu_status_t ist = convert_io_sizes(
        parsed.input_sizes, {}, "input", /*require_non_empty=*/false, &info.input_bytes, error);
    if (ist != FREETPU_OK) return ist;
    const freetpu_status_t ost = convert_io_sizes(
        parsed.output_sizes, {}, "output", /*require_non_empty=*/true, &info.output_bytes, error);
    if (ost != FREETPU_OK) return ost;

    info.has_static_params = parsed.has_params;
    info.static_params_bytes = parsed.has_params ? parsed.ext_params.size : 0u;
    out->graphs.push_back(std::move(info));
  }

  return FREETPU_OK;
}

}  // namespace ob
