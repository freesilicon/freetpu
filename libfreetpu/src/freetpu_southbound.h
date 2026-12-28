#ifndef FREETPU_SOUTHBOUND_H_
#define FREETPU_SOUTHBOUND_H_

// Optional transport for phones where the app cannot open /dev/edgetpu-soc.
//
// It loads the phone's own libedgetpu_litert.so with dlopen and runs programs
// through the system's TPU service. The functions it calls are the SouthBound
// API that Google publishes in LiteRT (Apache-2.0):
// https://github.com/google-ai-edge/LiteRT/blob/952c8115a6ab63a17691d113a2001ad9412807ce/litert/vendors/google_tensor/dispatch/sb_api.h
//
// Built only with -DFREETPU_ENABLE_SOUTHBOUND=ON. The direct path does not use it.

#include "freetpu.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ob {

// What the container builder hands over for one program.
struct SouthboundProgram {
  std::vector<uint8_t> container;    // model container, with or without weights
  std::string          function;     // function inside the container
  std::vector<size_t>  input_bytes;  // one entry per input, in the program's order, none 0
  std::vector<size_t>  output_bytes; // one entry per output, in the program's order, none 0
};

struct SouthboundOptions {
  // nullptr: the phone's libedgetpu_litert.so. Any other path is loaded as it
  // is, without the southbound_library_path_ok() check.
  const char* library_path = nullptr;
  // edgetpu_performance_mode, 0..5 (5 = burst). -1 leaves the service default.
  int performance_mode = 5;
};

struct SouthboundModel;

// Runs are synchronous. The SouthBound API is not thread-safe, so one lock per
// process serializes the calls made here. It does not cover other code in the
// process that uses the same library.
class SouthboundDevice {
 public:
  static freetpu_status_t open(const SouthboundOptions& options,
                               std::unique_ptr<SouthboundDevice>* out,
                               std::string* error);
  // Releases every model and buffer that is still held.
  ~SouthboundDevice();

  SouthboundDevice(const SouthboundDevice&) = delete;
  SouthboundDevice& operator=(const SouthboundDevice&) = delete;

  // Takes over the container bytes and keeps them until unload(). The service
  // makes its own copy of weights inside the container, so changing those needs
  // a new container. Weights that change between runs belong in an input.
  // Models with identical container bytes share one loaded container.
  // If the service refuses to release a model or buffer, unload() and
  // unregister_buffer() return an error and can be called again. A model cannot
  // run anymore once unload() was called, even if that failed.
  // If a failed load() cannot be undone, the next one tries that again first and
  // fails if the service still refuses.
  freetpu_status_t load(SouthboundProgram program, SouthboundModel** out);
  freetpu_status_t unload(SouthboundModel* model);

  // Makes [offset, offset + size) of a dma-buf usable for inputs and outputs.
  // The fd must stay open until unregister_buffer(). Any handle value is
  // valid, including 0. CPU cache syncs stay with the caller.
  freetpu_status_t register_dmabuf(int fd, size_t offset, size_t size, uint64_t* out_handle);
  freetpu_status_t unregister_buffer(uint64_t handle);

  // Runs the model once and waits for it. The service has no timeout.
  // After FREETPU_ERR_DEVICE it is unknown whether the TPU has stopped: treat the
  // outputs as undefined and do not reuse the buffers for anything else.
  // Repeating a call with the same buffers skips attach and prepare. To update
  // a buffer in place, pass the same handle as input and output.
  freetpu_status_t run(SouthboundModel* model,
                       const uint64_t* inputs, size_t input_count,
                       const uint64_t* outputs, size_t output_count);

  const char* service_version() const;
  // About the last successful load(): false if the library is too old for
  // performance modes, or refused the value.
  bool performance_mode_applied() const;
  std::string last_error() const;

 private:
  struct Impl;
  explicit SouthboundDevice(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// The client library aborts the process if LD_LIBRARY_PATH lists /vendor/lib64
// without /system/lib64 before it. Returns false for such a value. Only whole
// entries count, with or without a slash at the end.
bool southbound_library_path_ok(const char* ld_library_path);

}  // namespace ob

#endif  // FREETPU_SOUTHBOUND_H_
