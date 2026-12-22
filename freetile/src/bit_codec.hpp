// SPDX-License-Identifier: Apache-2.0
// Little-endian bit-stream writer and reader shared by the EdgeTPU packet codecs (internal).

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace freetile {
namespace detail {

constexpr uint32_t kFlitBytes = 16u;
constexpr uint32_t kSeqBits = 20u;

inline bool set_err(std::string* err, const char* msg) {
    if (err != nullptr) {
        *err = msg;
    }
    return false;
}

constexpr uint32_t log2_u32(uint32_t v) {
    uint32_t n = 0u;
    while (v > 1u) {
        v >>= 1u;
        ++n;
    }
    return n;
}

constexpr uint64_t ceil_div(uint64_t a, uint64_t b) {
    return a / b + ((a % b != 0u) ? 1u : 0u);
}

// Appends fields LSB-first in wire order and latches any value that does not fit.
class BitWriter {
public:
    void put(uint32_t width, uint64_t value) {
        if (width < 64u && (value >> width) != 0u) {
            ok_ = false;
        }
        for (uint32_t i = 0u; i < width; ++i, ++bits_) {
            if ((bits_ & 7u) == 0u) {
                bytes_.push_back(0u);
            }
            if (i < 64u && ((value >> i) & 1u) != 0u) {
                bytes_.back() = static_cast<uint8_t>(bytes_.back() | (1u << (bits_ & 7u)));
            }
        }
    }

    void put_signed(uint32_t width, int64_t value) {
        const int64_t bound = int64_t{1} << (width - 1u);
        if (value < -bound || value >= bound) {
            ok_ = false;
        }
        put(width, static_cast<uint64_t>(value) & ((uint64_t{1} << width) - 1u));
    }

    void reserved(uint32_t width) { put(width, 0u); }

    // predicate [4:0] and flag [5] are zero; opcode [11:6]; sequence ID [31:12].
    void scalar_header(uint32_t tag, uint32_t seq) {
        put(12u, tag);
        put(kSeqBits, seq);
    }

    void fail() { ok_ = false; }

    bool finish(size_t packet_bytes,
                std::vector<uint8_t>* out,
                size_t* out_bits,
                std::string* err) {
        if (!ok_) {
            return set_err(err, "packet field value out of range");
        }
        if (out_bits != nullptr) {
            *out_bits = bits_;
        }
        bytes_.resize(std::max<size_t>(packet_bytes, ceil_div(bytes_.size(), kFlitBytes) * kFlitBytes),
                      0u);
        *out = std::move(bytes_);
        return true;
    }

private:
    std::vector<uint8_t> bytes_;
    size_t bits_ = 0u;
    bool ok_ = true;
};

// Reads fields LSB-first. Reading past the end yields zeros and latches a failure.
class BitReader {
public:
    BitReader(const uint8_t* data, size_t size) : data_(data), bits_total_(size * 8u) {}

    uint64_t get(uint32_t width) {
        uint64_t v = 0u;
        for (uint32_t i = 0u; i < width; ++i, ++pos_) {
            if (pos_ >= bits_total_) {
                ok_ = false;
                continue;
            }
            v |= static_cast<uint64_t>((data_[pos_ / 8u] >> (pos_ % 8u)) & 1u) << i;
        }
        return v;
    }

    int64_t get_signed(uint32_t width) {
        const uint64_t v = get(width);
        const uint64_t sign = uint64_t{1} << (width - 1u);
        return static_cast<int64_t>(v & (sign - 1u)) - static_cast<int64_t>(v & sign);
    }

    void fail() { ok_ = false; }
    bool ok() const { return ok_; }
    size_t position() const { return pos_; }

private:
    const uint8_t* data_;
    size_t bits_total_;
    size_t pos_ = 0u;
    bool ok_ = true;
};

}  // namespace detail
}  // namespace freetile
