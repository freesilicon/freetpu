// SPDX-License-Identifier: Apache-2.0
// Clean-room bottom-up FlatBuffer wire encoder shared by the DGC0/DIVE/DWS0
// emitter and the optional SouthBound DMG0 container builder.

#ifndef FREETPU_FB_BUILDER_H_
#define FREETPU_FB_BUILDER_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace ob {

class FbBuilder {
 public:
  explicit FbBuilder(size_t reserve_bytes = 16384u) { buf_.reserve(reserve_bytes); }

  uint32_t pos() const { return static_cast<uint32_t>(buf_.size()); }

  void pad(size_t n) { buf_.insert(buf_.end(), n, 0u); }

  void prep(size_t align, size_t additional_bytes = 0u) {
    if (align > minalign_) minalign_ = align;
    const size_t align_size = (~(buf_.size() + additional_bytes) + 1u) & (align - 1u);
    pad(align_size);
  }

  void push_bytes_rev(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    buf_.reserve(buf_.size() + len);
    for (size_t i = len; i > 0u; --i) {
      buf_.push_back(p[i - 1u]);
    }
  }

  void push_u8(uint8_t v) {
    prep(1u);
    buf_.push_back(v);
  }

  void push_u16(uint16_t v) {
    prep(2u);
    push_bytes_rev(&v, sizeof(v));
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

  void push_i64(int64_t v) {
    prep(8u);
    push_bytes_rev(&v, sizeof(v));
  }

  void push_uoffset(uint32_t target_off) {
    prep(4u);
    const uint32_t rel = pos() - target_off + 4u;
    push_bytes_rev(&rel, sizeof(rel));
  }

  uint32_t create_string(const char* s, size_t len) {
    prep(4u, len + 1u);
    push_u8(0u);
    if (len > 0u && s) push_bytes_rev(s, len);
    push_u32(static_cast<uint32_t>(len));
    return pos();
  }

  uint32_t create_string(const char* s) {
    return create_string(s, s ? std::strlen(s) : 0u);
  }

  uint32_t create_string(const std::string& s) {
    return create_string(s.data(), s.size());
  }

  uint32_t create_vector_bytes(const uint8_t* data, size_t len, size_t align = 1u) {
    const size_t eff_align = std::max<size_t>(4u, align);
    prep(eff_align, len);
    if (len > 0u && data) push_bytes_rev(data, len);
    push_u32(static_cast<uint32_t>(len));
    return pos();
  }

  uint32_t create_vector_i32(const int32_t* vals, size_t count) {
    prep(4u, count * 4u);
    for (size_t i = count; i > 0u; --i) push_i32(vals[i - 1u]);
    push_u32(static_cast<uint32_t>(count));
    return pos();
  }

  uint32_t create_vector_u32(const uint32_t* vals, size_t count) {
    prep(4u, count * 4u);
    for (size_t i = count; i > 0u; --i) push_u32(vals[i - 1u]);
    push_u32(static_cast<uint32_t>(count));
    return pos();
  }

  uint32_t create_vector_i64(const int64_t* vals, size_t count) {
    prep(4u, count * 8u);
    if (count > 0u) prep(8u, count * 8u);
    for (size_t i = count; i > 0u; --i) push_i64(vals[i - 1u]);
    push_u32(static_cast<uint32_t>(count));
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

  void add_u8(uint16_t slot, uint8_t v, uint8_t def = 0u, bool force = false) {
    if (v != def || force) {
      push_u8(v);
      cur_fields_.push_back({slot, pos()});
    }
  }

  void add_u32(uint16_t slot, uint32_t v, uint32_t def = 0u, bool force = false) {
    if (v != def || force) {
      push_u32(v);
      cur_fields_.push_back({slot, pos()});
    }
  }

  void add_i32(uint16_t slot, int32_t v, int32_t def = 0, bool force = false) {
    if (v != def || force) {
      push_i32(v);
      cur_fields_.push_back({slot, pos()});
    }
  }

  void add_u64(uint16_t slot, uint64_t v, uint64_t def = 0ULL, bool force = false,
               uint32_t* out_from_end = nullptr) {
    if (v != def || force) {
      push_u64(v);
      const uint32_t p = pos();
      cur_fields_.push_back({slot, p});
      if (out_from_end) *out_from_end = p;
    }
  }

  void add_uoffset(uint16_t slot, uint32_t off) {
    if (off != 0u) {
      push_uoffset(off);
      cur_fields_.push_back({slot, pos()});
    }
  }

  uint32_t end_table() {
    push_i32(0);  // placeholder for soffset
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
    std::memcpy(vt_bytes.data(), &vt_size, 2u);
    std::memcpy(vt_bytes.data() + 2u, &obj_size, 2u);
    for (const auto& f : cur_fields_) {
      const uint16_t rel = static_cast<uint16_t>(table_off - f.second);
      std::memcpy(vt_bytes.data() + 4u + static_cast<size_t>(f.first) * 2u, &rel, 2u);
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
    const uint8_t* sp = reinterpret_cast<const uint8_t*>(&soff);
    buf_[table_off - 4u] = sp[3];
    buf_[table_off - 3u] = sp[2];
    buf_[table_off - 2u] = sp[1];
    buf_[table_off - 1u] = sp[0];
    return table_off;
  }

  std::vector<uint8_t> finish(uint32_t root_off, const char* file_id_4 = nullptr) {
    if (file_id_4) {
      prep(minalign_, 8u);
      push_bytes_rev(file_id_4, 4u);
      push_uoffset(root_off);
    } else {
      prep(minalign_, 4u);
      push_uoffset(root_off);
    }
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

}  // namespace ob

#endif  // FREETPU_FB_BUILDER_H_
