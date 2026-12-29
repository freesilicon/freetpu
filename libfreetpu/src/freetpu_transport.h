// SPDX-License-Identifier: Apache-2.0
// Internal transport-neutral seam for libfreetpu.
//
// Direct /dev/edgetpu-soc (and mock_mode) is the strict default. When built
// with -DFREETPU_ENABLE_SOUTHBOUND=ON (FREETPU_WITH_SOUTHBOUND=1), callers can
// opt into the SouthBound transport via FREETPU_TRANSPORT=southbound.
// When FREETPU_WITH_SOUTHBOUND == 0, all SouthBound hooks compile to inline
// stubs with zero references to dlopen, dlsym, or SouthboundDevice.

#ifndef FREETPU_TRANSPORT_H_
#define FREETPU_TRANSPORT_H_

#include "freetpu.h"

#include <cstddef>
#include <cstdint>

struct freetpu_context;

namespace ob {

struct ParsedDgc0;

enum class TransportKind : uint8_t {
  Direct = 0u,
  Southbound = 1u,
};

struct TransportOps {
  freetpu_status_t (*open)(freetpu_context* ctx) = nullptr;
  void             (*close)(freetpu_context* ctx) = nullptr;
  freetpu_status_t (*set_perf_mode)(freetpu_context* ctx, uint32_t perf_mode) = nullptr;
  freetpu_status_t (*register_buffer)(freetpu_context* ctx, int fd, size_t offset,
                                      size_t size, uint64_t* out_handle) = nullptr;
  freetpu_status_t (*unregister_buffer)(freetpu_context* ctx, uint64_t handle) = nullptr;
  freetpu_status_t (*load_graph)(freetpu_context* ctx,
                                 const uint8_t* dgc0_bytes, size_t dgc0_size,
                                 const ParsedDgc0& parsed,
                                 void** out_model) = nullptr;
  void             (*unload_graph)(freetpu_context* ctx, void* model) = nullptr;
  freetpu_status_t (*run_graph)(freetpu_context* ctx, void* model,
                                const uint64_t* inputs, size_t input_count,
                                const uint64_t* outputs, size_t output_count,
                                bool* out_uncertain) = nullptr;
};

#if defined(FREETPU_WITH_SOUTHBOUND) && FREETPU_WITH_SOUTHBOUND

inline bool southbound_is_compiled_in() { return true; }
const TransportOps* southbound_transport_ops();
const char* context_southbound_service_version(const freetpu_context* ctx);
bool context_southbound_perf_mode_applied(const freetpu_context* ctx);

#else

inline bool southbound_is_compiled_in() { return false; }
inline const TransportOps* southbound_transport_ops() { return nullptr; }
inline const char* context_southbound_service_version(const freetpu_context*) { return nullptr; }
inline bool context_southbound_perf_mode_applied(const freetpu_context*) { return false; }

#endif

}  // namespace ob

#endif  // FREETPU_TRANSPORT_H_
