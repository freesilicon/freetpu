#include "freetpu_southbound.h"

#if defined(FREETPU_WITH_SOUTHBOUND) && FREETPU_WITH_SOUTHBOUND
#include "freetpu_internal.h"
#endif

#include <dlfcn.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <new>
#include <string_view>
#include <unordered_map>
#include <utility>

// Only the part of the SouthBound API that is used here. Declarations, constants
// and attribute keys come from LiteRT (Copyright Google LLC, Apache-2.0), commit
// 952c8115a6ab63a17691d113a2001ad9412807ce, litert/vendors/google_tensor/dispatch/:
//   functions, kThr* values      sb_api.h
//   first version per feature    sb_api_features.h
//   edgetpu_use_tpu_tachyon      litert_dispatch_device_context.cc
//   edgetpu_performance_mode     litert_dispatch_graph.cc
struct ThrContext;
struct ThrGraph;
struct ThrInvocationContext;

namespace ob {
namespace {

using ThrStatus = int;  // 0 = success
using ThrHandle = uint64_t;

constexpr int kEdgeTypeTensor = 1;
constexpr int kNodeTypeNpu = 2;
constexpr int kContainerTypeMlModel = 2;
constexpr int kBufferTypeDmaBuf = 3;

// First SouthBound 0.x version with each feature.
constexpr int kMinorDmaBuf = 15;
constexpr int kMinorNamedFunctions = 17;
constexpr int kMinorPerformanceMode = 18;

constexpr const char* kDefaultLibrary = "libedgetpu_litert.so";
constexpr const char* kDefaultLibraryPath = "/vendor/lib64/libedgetpu_litert.so";
constexpr const char* kNode = "npu";

struct Api {
  ThrStatus (*initialize)() = nullptr;
  const char* (*version)() = nullptr;  // optional
  ThrContext* (*context_create)() = nullptr;
  ThrStatus (*context_delete)(ThrContext*) = nullptr;
  ThrStatus (*set_attribute)(ThrContext*, const char*, const char*) = nullptr;
  ThrStatus (*load_container)(ThrContext*, int, const void*, size_t, ThrHandle*) = nullptr;
  ThrStatus (*unload_container)(ThrContext*, ThrHandle) = nullptr;
  ThrGraph* (*graph_create)(ThrContext*) = nullptr;
  ThrStatus (*graph_delete)(ThrGraph*) = nullptr;
  ThrStatus (*add_edge)(ThrGraph*, const char*, int) = nullptr;
  ThrStatus (*add_node)(ThrGraph*, const char*, int) = nullptr;
  ThrStatus (*connect_input)(ThrGraph*, const char*, const char*) = nullptr;
  ThrStatus (*connect_output)(ThrGraph*, const char*, const char*) = nullptr;
  ThrStatus (*set_input_edge)(ThrGraph*, const char*) = nullptr;
  ThrStatus (*set_output_edge)(ThrGraph*, const char*) = nullptr;
  ThrStatus (*assign)(ThrGraph*, const char*, ThrHandle, const char*) = nullptr;
  ThrStatus (*annotate_graph)(ThrGraph*, const char*, const char*) = nullptr;  // optional
  ThrStatus (*register_buffer)(ThrContext*, int, void*, size_t, size_t, ThrHandle*) = nullptr;
  ThrStatus (*unregister_buffer)(ThrContext*, ThrHandle) = nullptr;
  ThrInvocationContext* (*invocation_get)(ThrGraph*, ThrContext*) = nullptr;
  ThrStatus (*invocation_delete)(ThrGraph*, ThrInvocationContext*) = nullptr;
  ThrStatus (*attach)(ThrInvocationContext*, ThrContext*, const char*, ThrHandle) = nullptr;
  ThrStatus (*detach)(ThrInvocationContext*, ThrContext*, const char*, ThrHandle) = nullptr;
  ThrStatus (*prepare)(ThrInvocationContext*, bool) = nullptr;
  ThrStatus (*invoke)(ThrInvocationContext*) = nullptr;
  ThrStatus (*wait)(ThrInvocationContext*) = nullptr;
};

template <typename Fn>
bool resolve(void* library, const char* name, Fn* out) {
  void* symbol = ::dlsym(library, name);
  static_assert(sizeof(symbol) == sizeof(*out), "function pointer size");
  std::memcpy(out, &symbol, sizeof(symbol));
  return symbol != nullptr;
}

// Returns the first missing function, or nullptr if all are there.
const char* load_api(void* library, Api* api) {
  (void)resolve(library, "thrGetVendorApiVersion", &api->version);
  (void)resolve(library, "thrGraphAnnotateGraph", &api->annotate_graph);
#define FREETPU_SB_LOAD(field, name) \
  if (!resolve(library, name, &api->field)) return name
  FREETPU_SB_LOAD(initialize, "thrInitialize");
  FREETPU_SB_LOAD(context_create, "thrContextCreate");
  FREETPU_SB_LOAD(context_delete, "thrContextDelete");
  FREETPU_SB_LOAD(set_attribute, "thrVendorSetSystemAttributeStr");
  FREETPU_SB_LOAD(load_container, "thrLoadSqContainer");
  FREETPU_SB_LOAD(unload_container, "thrUnloadSqContainer");
  FREETPU_SB_LOAD(graph_create, "thrGraphCreate");
  FREETPU_SB_LOAD(graph_delete, "thrGraphDelete");
  FREETPU_SB_LOAD(add_edge, "thrGraphAddEdge");
  FREETPU_SB_LOAD(add_node, "thrGraphAddSqNode");
  FREETPU_SB_LOAD(connect_input, "thrGraphConnectNodeInput");
  FREETPU_SB_LOAD(connect_output, "thrGraphConnectNodeOutput");
  FREETPU_SB_LOAD(set_input_edge, "thrGraphSetInputEdge");
  FREETPU_SB_LOAD(set_output_edge, "thrGraphSetOutputEdge");
  FREETPU_SB_LOAD(assign, "thrGraphAssignSq");
  FREETPU_SB_LOAD(register_buffer, "thrRegisterBufferWithOffset");
  FREETPU_SB_LOAD(unregister_buffer, "thrUnregisterBuffer");
  FREETPU_SB_LOAD(invocation_get, "thrInvocationContextGet");
  FREETPU_SB_LOAD(invocation_delete, "thrInvocationContextDelete");
  FREETPU_SB_LOAD(attach, "thrInvocationContextAttachBuffer");
  FREETPU_SB_LOAD(detach, "thrInvocationContextDetachBuffer");
  FREETPU_SB_LOAD(prepare, "thrInvocationContextPrepareForInvoke");
  FREETPU_SB_LOAD(invoke, "thrInvocationContextInvokeOnce");
  FREETPU_SB_LOAD(wait, "thrInvocationContextWait");
#undef FREETPU_SB_LOAD
  return nullptr;
}

// One lock for the process, not per device: two devices share the client library.
std::mutex& service_mutex() {
  static std::mutex mu;
  return mu;
}

struct Port {
  std::string name;
  size_t      bytes = 0u;
  ThrHandle   handle = 0u;
  bool        attached = false;
};

// A loaded container and the models that use it. The service may keep identical
// bytes only once per context, and then one unload hits every one of them.
struct Container {
  std::vector<uint8_t> bytes;
  ThrHandle            handle = 0u;
  size_t               users = 0u;
};

}  // namespace

struct SouthboundModel {
  Container*            container = nullptr;
  ThrGraph*             graph = nullptr;
  ThrInvocationContext* invocation = nullptr;
  std::vector<Port>     ports;  // inputs, then outputs
  size_t                input_count = 0u;
  bool                  prepared = false;
  bool                  unloading = false;  // unload() has started, so no more runs
};

struct SouthboundDevice::Impl {
  Api         api;
  ThrContext* context = nullptr;
  std::string version;
  int         major = -1;  // -1: the library does not say
  int         minor = -1;
  int         performance_mode = -1;
  bool        performance_mode_applied = false;
  bool        last_run_uncertain = false;
  std::string error;
  std::list<Container>                          containers;
  std::vector<std::unique_ptr<SouthboundModel>> models;
  // A failed load() that the service did not let us undo. At most one: load()
  // finishes this cleanup first.
  std::unique_ptr<SouthboundModel>              pending;
  std::unordered_map<ThrHandle, size_t>         buffers;  // handle -> bytes

  bool known_older_than(int minor_needed) const { return major == 0 && minor < minor_needed; }
  bool known_at_least(int minor_needed) const {
    return major > 0 || (major == 0 && minor >= minor_needed);
  }

  freetpu_status_t fail(freetpu_status_t status, std::string message) {
    error = std::move(message);
    return status;
  }
  freetpu_status_t service_fail(const char* call) {
    return fail(FREETPU_ERR_DEVICE, std::string(call) + " failed");
  }

  // If the service refuses, the port stays marked as attached.
  bool detach(SouthboundModel* model, Port* port) {
    if (!port->attached) return true;
    model->prepared = false;
    if (api.detach(model->invocation, context, port->name.c_str(), port->handle) != 0) return false;
    port->attached = false;
    return true;
  }

  // Comparing the bytes needs no hash: other sizes and other bytes end it early.
  bool acquire_container(SouthboundModel* model, std::vector<uint8_t> bytes) {
    auto it = std::find_if(containers.begin(), containers.end(),
                           [&bytes](const Container& c) { return c.bytes == bytes; });
    if (it == containers.end()) {
      it = containers.emplace(containers.end());
      it->bytes = std::move(bytes);
      if (api.load_container(context, kContainerTypeMlModel, it->bytes.data(), it->bytes.size(),
                             &it->handle) != 0) {
        containers.erase(it);
        return false;
      }
    }
    ++it->users;
    model->container = &*it;
    return true;
  }

  // The last user unloads it. If the service refuses, that user keeps it.
  bool release_container(SouthboundModel* model) {
    Container* const container = model->container;
    if (container && container->users == 1u) {
      if (api.unload_container(context, container->handle) != 0) return false;
      containers.remove_if([container](const Container& c) { return &c == container; });
    } else if (container) {
      --container->users;
    }
    model->container = nullptr;
    return true;
  }

  // Releases in reverse order of creation. Works on half-built models too.
  // Stops when the service refuses and keeps the rest, so it can be called again.
  bool release(SouthboundModel* model) {
    for (Port& port : model->ports) {
      if (!detach(model, &port)) return false;
    }
    if (model->invocation && api.invocation_delete(model->graph, model->invocation) != 0) {
      return false;
    }
    model->invocation = nullptr;
    if (model->graph && api.graph_delete(model->graph) != 0) return false;
    model->graph = nullptr;
    return release_container(model);
  }

  freetpu_status_t build(SouthboundModel* model, SouthboundProgram program) {
    if (!acquire_container(model, std::move(program.container))) {
      return service_fail("thrLoadSqContainer");
    }

    model->graph = api.graph_create(context);
    if (!model->graph) return service_fail("thrGraphCreate");
    if (api.add_node(model->graph, kNode, kNodeTypeNpu) != 0) {
      return service_fail("thrGraphAddSqNode");
    }
    for (size_t i = 0u; i < model->ports.size(); ++i) {
      const bool  is_input = i < model->input_count;
      const char* edge = model->ports[i].name.c_str();
      if (api.add_edge(model->graph, edge, kEdgeTypeTensor) != 0) {
        return service_fail("thrGraphAddEdge");
      }
      if ((is_input ? api.connect_input : api.connect_output)(model->graph, kNode, edge) != 0) {
        return service_fail(is_input ? "thrGraphConnectNodeInput" : "thrGraphConnectNodeOutput");
      }
      if ((is_input ? api.set_input_edge : api.set_output_edge)(model->graph, edge) != 0) {
        return service_fail(is_input ? "thrGraphSetInputEdge" : "thrGraphSetOutputEdge");
      }
    }

    // Older services take no function name and run the container's only function.
    const char* name =
        program.function.empty() || known_older_than(kMinorNamedFunctions)
            ? nullptr
            : program.function.c_str();
    if (api.assign(model->graph, kNode, model->container->handle, name) != 0) {
      return service_fail("thrGraphAssignSq");
    }

    // Only affects speed, so a refusal is not an error.
    const bool mode_applied =
        api.annotate_graph && performance_mode >= 0 && known_at_least(kMinorPerformanceMode) &&
        api.annotate_graph(model->graph, "edgetpu_performance_mode",
                           std::to_string(performance_mode).c_str()) == 0;

    model->invocation = api.invocation_get(model->graph, context);
    if (!model->invocation) return service_fail("thrInvocationContextGet");
    performance_mode_applied = mode_applied;
    return FREETPU_OK;
  }

  bool can_run(const SouthboundModel* model) const {
    return std::any_of(models.begin(), models.end(),
                       [model](const auto& m) { return m.get() == model && !m->unloading; });
  }
};

bool southbound_library_path_ok(const char* ld_library_path) {
  std::string_view rest(ld_library_path ? ld_library_path : "");
  while (!rest.empty()) {
    const size_t     colon = rest.find(':');
    std::string_view entry = rest.substr(0u, colon);
    rest.remove_prefix(colon == std::string_view::npos ? rest.size() : colon + 1u);
    while (!entry.empty() && entry.back() == '/') entry.remove_suffix(1u);
    if (entry == "/system/lib64") return true;
    if (entry == "/vendor/lib64") return false;
  }
  return true;
}

SouthboundDevice::SouthboundDevice(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

freetpu_status_t SouthboundDevice::open(const SouthboundOptions& options,
                                        std::unique_ptr<SouthboundDevice>* out,
                                        std::string* error) {
  const auto fail = [error](freetpu_status_t status, const std::string& message) {
    if (error) *error = message;
    return status;
  };
  if (!out) return fail(FREETPU_ERR_INVALID_ARG, "no output pointer");
  out->reset();
  if (options.performance_mode < -1 || options.performance_mode > 5) {
    return fail(FREETPU_ERR_INVALID_ARG, "performance_mode must be -1..5");
  }

  std::lock_guard<std::mutex> lock(service_mutex());
  void* library = nullptr;
  if (options.library_path) {
    library = ::dlopen(options.library_path, RTLD_NOW | RTLD_LOCAL);
  } else {
    if (!southbound_library_path_ok(std::getenv("LD_LIBRARY_PATH"))) {
      return fail(FREETPU_ERR_UNSUPPORTED,
                  "LD_LIBRARY_PATH must list /system/lib64 before /vendor/lib64");
    }
    library = ::dlopen(kDefaultLibrary, RTLD_NOW | RTLD_LOCAL);
    if (!library) library = ::dlopen(kDefaultLibraryPath, RTLD_NOW | RTLD_LOCAL);
  }
  if (!library) {
    const char* reason = ::dlerror();
    return fail(FREETPU_ERR_NOT_FOUND, reason ? reason : "dlopen failed");
  }
  // No dlclose, on purpose: the library may keep its own threads after the
  // context is gone.

  std::unique_ptr<Impl> impl(new (std::nothrow) Impl);
  if (!impl) return fail(FREETPU_ERR_NO_MEMORY, "out of memory");
  if (const char* missing = load_api(library, &impl->api)) {
    return fail(FREETPU_ERR_UNSUPPORTED, std::string("missing function ") + missing);
  }
  if (impl->api.initialize() != 0) return fail(FREETPU_ERR_DEVICE, "thrInitialize failed");
  if (impl->api.version) {
    const char* version = impl->api.version();
    impl->version = version ? version : "";
    if (std::sscanf(impl->version.c_str(), "%d.%d", &impl->major, &impl->minor) != 2) {
      impl->major = impl->minor = -1;
    }
  }
  if (impl->known_older_than(kMinorDmaBuf)) {
    return fail(FREETPU_ERR_UNSUPPORTED,
                "SouthBound " + impl->version + " cannot register dma-bufs (needs 0.15)");
  }
  impl->performance_mode = options.performance_mode;
  impl->context = impl->api.context_create();
  if (!impl->context) return fail(FREETPU_ERR_DEVICE, "thrContextCreate failed");
  if (impl->api.set_attribute(impl->context, "edgetpu_use_tpu_tachyon", "1") != 0) {
    (void)impl->api.context_delete(impl->context);
    return fail(FREETPU_ERR_DEVICE, "the TPU service refused edgetpu_use_tpu_tachyon");
  }

  SouthboundDevice* device = new (std::nothrow) SouthboundDevice(nullptr);
  if (!device) {
    (void)impl->api.context_delete(impl->context);
    return fail(FREETPU_ERR_NO_MEMORY, "out of memory");
  }
  device->impl_ = std::move(impl);
  out->reset(device);
  return FREETPU_OK;
}

SouthboundDevice::~SouthboundDevice() {
  if (!impl_) return;
  std::lock_guard<std::mutex> lock(service_mutex());
  if (impl_->pending) (void)impl_->release(impl_->pending.get());
  for (auto& model : impl_->models) (void)impl_->release(model.get());
  for (const auto& buffer : impl_->buffers) {
    (void)impl_->api.unregister_buffer(impl_->context, buffer.first);
  }
  (void)impl_->api.context_delete(impl_->context);
}

freetpu_status_t SouthboundDevice::load(SouthboundProgram program, SouthboundModel** out) {
  std::lock_guard<std::mutex> lock(service_mutex());
  if (!out) return impl_->fail(FREETPU_ERR_INVALID_ARG, "no output pointer");
  *out = nullptr;
  if (program.container.empty() || program.output_bytes.empty()) {
    return impl_->fail(FREETPU_ERR_INVALID_ARG, "a program needs a container and an output");
  }
  for (const auto* sizes : {&program.input_bytes, &program.output_bytes}) {
    if (std::find(sizes->begin(), sizes->end(), 0u) != sizes->end()) {
      return impl_->fail(FREETPU_ERR_INVALID_ARG, "an input or output has no bytes");
    }
  }
  if (impl_->pending) {
    if (!impl_->release(impl_->pending.get())) {
      return impl_->fail(FREETPU_ERR_DEVICE,
                         "the service still refuses to release an earlier failed load");
    }
    impl_->pending.reset();
  }

  std::unique_ptr<SouthboundModel> model(new (std::nothrow) SouthboundModel);
  if (!model) return impl_->fail(FREETPU_ERR_NO_MEMORY, "out of memory");
  model->input_count = program.input_bytes.size();
  const auto add_ports = [&model](const std::vector<size_t>& sizes, const char* prefix) {
    for (size_t i = 0u; i < sizes.size(); ++i) {
      Port port;
      port.name = prefix + std::to_string(i);
      port.bytes = sizes[i];
      model->ports.push_back(std::move(port));
    }
  };
  add_ports(program.input_bytes, "in");
  add_ports(program.output_bytes, "out");

  const freetpu_status_t status = impl_->build(model.get(), std::move(program));
  if (status != FREETPU_OK) {
    // The service may still read the container, so its bytes have to stay.
    if (!impl_->release(model.get())) impl_->pending = std::move(model);
    return status;
  }
  *out = model.get();
  impl_->models.push_back(std::move(model));
  return FREETPU_OK;
}

freetpu_status_t SouthboundDevice::unload(SouthboundModel* model) {
  std::lock_guard<std::mutex> lock(service_mutex());
  const auto it = std::find_if(impl_->models.begin(), impl_->models.end(),
                               [model](const auto& m) { return m.get() == model; });
  if (it == impl_->models.end()) return impl_->fail(FREETPU_ERR_INVALID_ARG, "unknown model");
  model->unloading = true;
  if (!impl_->release(model)) {
    return impl_->fail(FREETPU_ERR_DEVICE, "the service failed to release a model");
  }
  impl_->models.erase(it);
  return FREETPU_OK;
}

freetpu_status_t SouthboundDevice::register_dmabuf(int fd, size_t offset, size_t size,
                                                   uint64_t* out_handle) {
  std::lock_guard<std::mutex> lock(service_mutex());
  if (fd < 0 || size == 0u || offset > SIZE_MAX - size || !out_handle) {
    return impl_->fail(FREETPU_ERR_INVALID_ARG, "bad dma-buf arguments");
  }
  ThrHandle handle = 0u;
  if (impl_->api.register_buffer(impl_->context, kBufferTypeDmaBuf, &fd, offset, size,
                                 &handle) != 0) {
    return impl_->service_fail("thrRegisterBufferWithOffset");
  }
  impl_->buffers[handle] = size;
  *out_handle = handle;
  return FREETPU_OK;
}

freetpu_status_t SouthboundDevice::unregister_buffer(uint64_t handle) {
  std::lock_guard<std::mutex> lock(service_mutex());
  const auto it = impl_->buffers.find(handle);
  if (it == impl_->buffers.end()) return impl_->fail(FREETPU_ERR_INVALID_ARG, "unknown buffer");
  for (auto& model : impl_->models) {
    for (Port& port : model->ports) {
      if (!port.attached || port.handle != handle) continue;
      if (!impl_->detach(model.get(), &port)) {
        return impl_->service_fail("thrInvocationContextDetachBuffer");
      }
    }
  }
  if (impl_->api.unregister_buffer(impl_->context, handle) != 0) {
    return impl_->service_fail("thrUnregisterBuffer");
  }
  impl_->buffers.erase(it);
  return FREETPU_OK;
}

freetpu_status_t SouthboundDevice::run(SouthboundModel* model,
                                       const uint64_t* inputs, size_t input_count,
                                       const uint64_t* outputs, size_t output_count) {
  std::lock_guard<std::mutex> lock(service_mutex());
  impl_->last_run_uncertain = false;
  if (!impl_->can_run(model)) return impl_->fail(FREETPU_ERR_INVALID_ARG, "unknown model");
  if (input_count != model->input_count || input_count + output_count != model->ports.size() ||
      (input_count > 0u && !inputs) || !outputs) {
    return impl_->fail(FREETPU_ERR_INVALID_ARG, "wrong number of inputs or outputs");
  }
  const auto wanted = [&](size_t i) {
    return i < input_count ? inputs[i] : outputs[i - input_count];
  };
  // Check everything first, so that a bad call leaves the attached buffers alone.
  for (size_t i = 0u; i < model->ports.size(); ++i) {
    const auto it = impl_->buffers.find(wanted(i));
    if (it == impl_->buffers.end() || it->second < model->ports[i].bytes) {
      return impl_->fail(FREETPU_ERR_INVALID_ARG,
                         "buffer for " + model->ports[i].name + " is unknown or too small");
    }
  }

  for (size_t i = 0u; i < model->ports.size(); ++i) {
    Port& port = model->ports[i];
    if (port.attached && port.handle == wanted(i)) continue;
    model->prepared = false;
    if (!impl_->detach(model, &port)) {
      return impl_->service_fail("thrInvocationContextDetachBuffer");
    }
    if (impl_->api.attach(model->invocation, impl_->context, port.name.c_str(), wanted(i)) != 0) {
      return impl_->service_fail("thrInvocationContextAttachBuffer");
    }
    port.handle = wanted(i);
    port.attached = true;
  }
  if (!model->prepared) {
    if (impl_->api.prepare(model->invocation, false) != 0) {
      return impl_->service_fail("thrInvocationContextPrepareForInvoke");
    }
    model->prepared = true;
  }
  if (impl_->api.invoke(model->invocation) != 0) {
    model->prepared = false;
    impl_->last_run_uncertain = true;
    return impl_->service_fail("thrInvocationContextInvokeOnce");
  }
  if (impl_->api.wait(model->invocation) != 0) {
    model->prepared = false;
    impl_->last_run_uncertain = true;
    return impl_->service_fail("thrInvocationContextWait");
  }
  return FREETPU_OK;
}

freetpu_status_t SouthboundDevice::set_performance_mode(int performance_mode) {
  std::lock_guard<std::mutex> lock(service_mutex());
  if (performance_mode < -1 || performance_mode > 5) {
    return impl_->fail(FREETPU_ERR_INVALID_ARG, "performance_mode must be -1..5");
  }
  impl_->performance_mode = performance_mode;
  return FREETPU_OK;
}

const char* SouthboundDevice::service_version() const { return impl_->version.c_str(); }

bool SouthboundDevice::performance_mode_applied() const {
  std::lock_guard<std::mutex> lock(service_mutex());
  return impl_->performance_mode_applied;
}

bool SouthboundDevice::last_run_uncertain() const {
  std::lock_guard<std::mutex> lock(service_mutex());
  return impl_->last_run_uncertain;
}

std::string SouthboundDevice::last_error() const {
  std::lock_guard<std::mutex> lock(service_mutex());
  return impl_->error;
}

#if defined(FREETPU_WITH_SOUTHBOUND) && FREETPU_WITH_SOUTHBOUND

namespace {

SouthboundDevice* sb_dev(freetpu_context* ctx) {
  return ctx ? static_cast<SouthboundDevice*>(ctx->transport_state) : nullptr;
}

const SouthboundDevice* sb_dev_const(const freetpu_context* ctx) {
  return ctx ? static_cast<const SouthboundDevice*>(ctx->transport_state) : nullptr;
}

freetpu_status_t sb_transport_open(freetpu_context* ctx) {
  if (!ctx) return FREETPU_ERR_INVALID_ARG;
  SouthboundOptions opts{};
  opts.library_path =
      ctx->southbound_library_path.empty() ? nullptr : ctx->southbound_library_path.c_str();
  opts.performance_mode = static_cast<int>(ctx->cfg.perf_mode);
  std::unique_ptr<SouthboundDevice> dev;
  std::string err;
  const freetpu_status_t st = SouthboundDevice::open(opts, &dev, &err);
  if (st != FREETPU_OK) {
    set_last_error(ctx, err.empty() ? "SouthboundDevice::open failed" : err);
    return st;
  }
  ctx->transport_state = dev.release();
  return FREETPU_OK;
}

void sb_transport_close(freetpu_context* ctx) {
  if (!ctx) return;
  delete sb_dev(ctx);
  ctx->transport_state = nullptr;
}

freetpu_status_t sb_transport_set_perf_mode(freetpu_context* ctx, uint32_t perf_mode) {
  SouthboundDevice* dev = sb_dev(ctx);
  if (!dev) return FREETPU_ERR_DEVICE;
  const freetpu_status_t st = dev->set_performance_mode(static_cast<int>(perf_mode));
  if (st != FREETPU_OK) set_last_error(ctx, dev->last_error());
  return st;
}

freetpu_status_t sb_transport_register_buffer(freetpu_context* ctx, int fd, size_t offset,
                                              size_t size, uint64_t* out_handle) {
  SouthboundDevice* dev = sb_dev(ctx);
  if (!dev) return FREETPU_ERR_DEVICE;
  const freetpu_status_t st = dev->register_dmabuf(fd, offset, size, out_handle);
  if (st != FREETPU_OK) set_last_error(ctx, dev->last_error());
  return st;
}

freetpu_status_t sb_transport_unregister_buffer(freetpu_context* ctx, uint64_t handle) {
  SouthboundDevice* dev = sb_dev(ctx);
  if (!dev) return FREETPU_ERR_DEVICE;
  const freetpu_status_t st = dev->unregister_buffer(handle);
  if (st != FREETPU_OK) set_last_error(ctx, dev->last_error());
  return st;
}

freetpu_status_t sb_transport_load_graph(freetpu_context* ctx,
                                         const uint8_t* dgc0_bytes, size_t dgc0_size,
                                         const ParsedDgc0& /*parsed*/,
                                         void** out_model) {
  if (!out_model) return FREETPU_ERR_INVALID_ARG;
  *out_model = nullptr;
  SouthboundDevice* dev = sb_dev(ctx);
  if (!dev) return FREETPU_ERR_DEVICE;

  SouthboundGraphSpec spec{};
  spec.function = "main";
  spec.dgc0_bytes = dgc0_bytes;
  spec.dgc0_size = dgc0_size;

  SouthboundProgram prog{};
  std::string err;
  freetpu_status_t st = build_southbound_program(spec, &prog, &err);
  if (st != FREETPU_OK) {
    set_last_error(ctx, err.empty() ? "build_southbound_program failed" : err);
    return st;
  }

  SouthboundModel* model = nullptr;
  st = dev->load(std::move(prog), &model);
  if (st != FREETPU_OK) {
    set_last_error(ctx, dev->last_error());
    return st;
  }
  *out_model = model;
  return FREETPU_OK;
}

void sb_transport_unload_graph(freetpu_context* ctx, void* model) {
  SouthboundDevice* dev = sb_dev(ctx);
  if (!dev || !model) return;
  (void)dev->unload(static_cast<SouthboundModel*>(model));
}

freetpu_status_t sb_transport_run_graph(freetpu_context* ctx, void* model,
                                        const uint64_t* inputs, size_t input_count,
                                        const uint64_t* outputs, size_t output_count,
                                        bool* out_uncertain) {
  if (out_uncertain) *out_uncertain = false;
  SouthboundDevice* dev = sb_dev(ctx);
  if (!dev || !model) return FREETPU_ERR_DEVICE;
  const freetpu_status_t st = dev->run(static_cast<SouthboundModel*>(model),
                                       inputs, input_count, outputs, output_count);
  if (st != FREETPU_OK) {
    if (out_uncertain) *out_uncertain = dev->last_run_uncertain();
    set_last_error(ctx, dev->last_error());
  }
  return st;
}

const TransportOps kSouthboundTransportOps = {
    &sb_transport_open,
    &sb_transport_close,
    &sb_transport_set_perf_mode,
    &sb_transport_register_buffer,
    &sb_transport_unregister_buffer,
    &sb_transport_load_graph,
    &sb_transport_unload_graph,
    &sb_transport_run_graph,
};

}  // namespace

const TransportOps* southbound_transport_ops() { return &kSouthboundTransportOps; }

const char* context_southbound_service_version(const freetpu_context* ctx) {
  const SouthboundDevice* dev = sb_dev_const(ctx);
  return dev ? dev->service_version() : nullptr;
}

bool context_southbound_perf_mode_applied(const freetpu_context* ctx) {
  const SouthboundDevice* dev = sb_dev_const(ctx);
  return dev ? dev->performance_mode_applied() : false;
}

#endif  // FREETPU_WITH_SOUTHBOUND

}  // namespace ob
