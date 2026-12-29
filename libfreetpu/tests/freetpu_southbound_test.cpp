// Offline test of the SouthBound transport against fake_southbound.cpp.
// Usage: freetpu_southbound_test <fake library> <fake library without thrGraphAnnotateGraph>

#include "freetpu_internal.h"
#include "freetpu_southbound.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_fails = 0;

void check(bool cond, const char* expr, int line) {
  if (!cond) {
    std::fprintf(stderr, "FAIL freetpu_southbound_test.cpp:%d %s\n", line, expr);
    ++g_fails;
  }
}

#define CHECK(cond) check(static_cast<bool>(cond), #cond, __LINE__)

constexpr size_t kBytes = 256u;
const char* g_library = nullptr;
const char* g_library_without_annotate = nullptr;

void (*fake_reset)(const char*, const char*) = nullptr;
void (*fake_dedup)(int) = nullptr;
int (*fake_violations)() = nullptr;
int (*fake_live)() = nullptr;
int (*fake_calls)(const char*) = nullptr;
const char* (*fake_function)() = nullptr;
const char* (*fake_mode)() = nullptr;

template <typename Fn>
bool find(void* library, const char* name, Fn* out) {
  void* symbol = ::dlsym(library, name);
  std::memcpy(out, &symbol, sizeof(symbol));
  return symbol != nullptr;
}

using Device = std::unique_ptr<ob::SouthboundDevice>;

freetpu_status_t open_fake(Device* out, int performance_mode = 5) {
  ob::SouthboundOptions options;
  options.library_path = g_library;
  options.performance_mode = performance_mode;
  return ob::SouthboundDevice::open(options, out, nullptr);
}

ob::SouthboundProgram program(size_t inputs = 1u, uint8_t last_byte = 0x5a) {
  ob::SouthboundProgram p;
  p.container.assign(1000u, 0x5a);
  p.container.back() = last_byte;
  p.function = "main";
  p.input_bytes.assign(inputs, kBytes);
  p.output_bytes = {kBytes};
  return p;
}

// A plain file stands in for a dma-buf.
struct File {
  std::FILE* file = std::tmpfile();
  ~File() { if (file) std::fclose(file); }
  int fd() const { return ::fileno(file); }
  void fill(uint8_t value, size_t offset = 0u) {
    const std::vector<uint8_t> data(kBytes, value);
    CHECK(::pwrite(fd(), data.data(), kBytes, static_cast<off_t>(offset)) ==
          static_cast<ssize_t>(kBytes));
  }
  bool holds(uint8_t value, size_t offset = 0u) const {
    std::vector<uint8_t> data(kBytes, 0u);
    return ::pread(fd(), data.data(), kBytes, static_cast<off_t>(offset)) ==
               static_cast<ssize_t>(kBytes) &&
           data == std::vector<uint8_t>(kBytes, value);
  }
};

void test_open_errors() {
  Device device;
  std::string error;
  ob::SouthboundOptions options;
  options.library_path = "libfreetpu_no_such_library.so";
  CHECK(ob::SouthboundDevice::open(options, &device, &error) == FREETPU_ERR_NOT_FOUND);
  CHECK(!device && !error.empty());

#if defined(__ANDROID__)
  options.library_path = "libm.so";
#elif defined(__APPLE__)
  options.library_path = "libm.dylib";
#else
  options.library_path = "libm.so.6";
#endif
  CHECK(ob::SouthboundDevice::open(options, &device, &error) == FREETPU_ERR_UNSUPPORTED);
  CHECK(error == "missing function thrInitialize");

  CHECK(open_fake(&device, 6) == FREETPU_ERR_INVALID_ARG);
  CHECK(open_fake(&device, -2) == FREETPU_ERR_INVALID_ARG);

  for (const char* ok : {"", ":", "/", "/data/lib", "/system/lib64", "/system/lib64:/vendor/lib64",
                         "/system/lib64/:/vendor/lib64//", ":/data/lib::/system/lib64:/vendor/lib64",
                         "/vendor/lib64x", "/vendor/lib64/egl", "/data/vendor/lib64", "vendor/lib64"}) {
    CHECK(ob::southbound_library_path_ok(ok));
  }
  CHECK(ob::southbound_library_path_ok(nullptr));
  for (const char* bad : {"/vendor/lib64", "/vendor/lib64/", "::/vendor/lib64:",
                          "/vendor/lib64:/system/lib64", "/system/lib64x:/vendor/lib64",
                          "/system/lib64/egl:/vendor/lib64", "/data/system/lib64:/vendor/lib64"}) {
    CHECK(!ob::southbound_library_path_ok(bad));
  }
}

void test_versions() {
  struct Case { const char* version; int mode; bool opens; const char* function; const char* sent; };
  const Case cases[] = {
      {"0.14.9", 5, false, "", ""},
      {"0.15.0", 5, true, "<null>", "<none>"},
      {"0.17.0", 5, true, "main", "<none>"},
      {"0.18.0", 5, true, "main", "5"},
      {"0.21.0", 0, true, "main", "0"},
      {"0.21.0", -1, true, "main", "<none>"},
      {"1.0.0", 3, true, "main", "3"},
      {"unknown", 5, true, "main", "<none>"},
  };
  for (const Case& c : cases) {
    fake_reset(c.version, "");
    Device device;
    CHECK(open_fake(&device, c.mode) == (c.opens ? FREETPU_OK : FREETPU_ERR_UNSUPPORTED));
    if (!device) continue;
    CHECK(std::string(device->service_version()) == c.version);
    ob::SouthboundModel* model = nullptr;
    CHECK(device->load(program(), &model) == FREETPU_OK);
    CHECK(std::string(fake_function()) == c.function);
    CHECK(std::string(fake_mode()) == c.sent);
    CHECK(device->performance_mode_applied() == (std::string(c.sent) != "<none>"));
  }
  CHECK(fake_live() == 0);
}

void test_run() {
  fake_reset("0.21.0", "");
  Device device;
  CHECK(open_fake(&device) == FREETPU_OK);
  if (!device) return;
  ob::SouthboundModel* model = nullptr;
  CHECK(device->load(program(), &model) == FREETPU_OK);

  File in, out;
  in.fill(1u);
  in.fill(40u, 4096u);
  uint64_t a = 0u, b = 0u, c = 0u, small = 0u;
  CHECK(device->register_dmabuf(in.fd(), 0u, kBytes, &a) == FREETPU_OK);
  CHECK(device->register_dmabuf(in.fd(), 4096u, kBytes, &b) == FREETPU_OK);
  CHECK(device->register_dmabuf(out.fd(), 8192u, kBytes, &c) == FREETPU_OK);
  CHECK(device->register_dmabuf(out.fd(), 0u, kBytes - 1u, &small) == FREETPU_OK);
  CHECK(device->register_dmabuf(-1, 0u, kBytes, &small) == FREETPU_ERR_INVALID_ARG);

  CHECK(device->run(model, &a, 1u, &c, 1u) == FREETPU_OK);
  CHECK(out.holds(2u, 8192u));

  // Same buffers again: new data, no second prepare.
  in.fill(9u);
  CHECK(device->run(model, &a, 1u, &c, 1u) == FREETPU_OK);
  CHECK(out.holds(10u, 8192u));
  CHECK(fake_calls("thrInvocationContextPrepareForInvoke") == 1);
  CHECK(fake_calls("thrInvocationContextAttachBuffer") == 2);

  // Another input: only that one is attached again.
  CHECK(device->run(model, &b, 1u, &c, 1u) == FREETPU_OK);
  CHECK(out.holds(41u, 8192u));
  CHECK(fake_calls("thrInvocationContextPrepareForInvoke") == 2);
  CHECK(fake_calls("thrInvocationContextAttachBuffer") == 3);

  // In place: one handle on both sides.
  CHECK(device->run(model, &b, 1u, &b, 1u) == FREETPU_OK);
  CHECK(in.holds(41u, 4096u));

  // Bad calls are refused before anything reaches the service.
  const int runs = fake_calls("thrInvocationContextInvokeOnce");
  const uint64_t unknown = 12345u;
  CHECK(device->run(model, &a, 0u, &c, 1u) == FREETPU_ERR_INVALID_ARG);
  CHECK(device->run(model, &a, 1u, &c, 0u) == FREETPU_ERR_INVALID_ARG);
  CHECK(device->run(model, nullptr, 1u, &c, 1u) == FREETPU_ERR_INVALID_ARG);
  CHECK(device->run(model, &a, 1u, &small, 1u) == FREETPU_ERR_INVALID_ARG);
  CHECK(device->run(model, &unknown, 1u, &c, 1u) == FREETPU_ERR_INVALID_ARG);
  CHECK(device->run(nullptr, &a, 1u, &c, 1u) == FREETPU_ERR_INVALID_ARG);
  CHECK(fake_calls("thrInvocationContextInvokeOnce") == runs);
  CHECK(device->run(model, &a, 1u, &c, 1u) == FREETPU_OK);

  // A buffer can go away while it is attached.
  CHECK(device->unregister_buffer(a) == FREETPU_OK);
  CHECK(device->unregister_buffer(a) == FREETPU_ERR_INVALID_ARG);
  CHECK(device->run(model, &a, 1u, &c, 1u) == FREETPU_ERR_INVALID_ARG);
  CHECK(device->run(model, &b, 1u, &c, 1u) == FREETPU_OK);
  CHECK(out.holds(42u, 8192u));

  CHECK(device->unload(model) == FREETPU_OK);
  CHECK(device->unload(model) == FREETPU_ERR_INVALID_ARG);
  CHECK(device->load(ob::SouthboundProgram{}, &model) == FREETPU_ERR_INVALID_ARG);
  CHECK(model == nullptr);

  // A program without inputs; released together with the device.
  CHECK(device->load(program(0u), &model) == FREETPU_OK);
  CHECK(device->run(model, nullptr, 0u, &c, 1u) == FREETPU_OK);
  device.reset();
  CHECK(fake_live() == 0);
  CHECK(fake_violations() == 0);

  // The same process can open the service again.
  CHECK(open_fake(&device) == FREETPU_OK);
}

// One failure at a time, in every call that sets something up or runs it.
void test_service_failures() {
  const char* const in_open[] = {"thrInitialize", "thrContextCreate",
                                 "thrVendorSetSystemAttributeStr"};
  for (const char* call : in_open) {
    fake_reset("0.21.0", call);
    Device device;
    CHECK(open_fake(&device) == FREETPU_ERR_DEVICE);
    CHECK(!device && fake_calls(call) == 1 && fake_live() == 0);
  }

  const char* const in_load[] = {
      "thrLoadSqContainer",       "thrGraphCreate",           "thrGraphAddSqNode",
      "thrGraphAddEdge",          "thrGraphConnectNodeInput", "thrGraphConnectNodeOutput",
      "thrGraphSetInputEdge",     "thrGraphSetOutputEdge",    "thrGraphAssignSq",
      "thrInvocationContextGet"};
  for (const char* call : in_load) {
    fake_reset("0.21.0", call);
    Device device;
    CHECK(open_fake(&device) == FREETPU_OK);
    if (!device) continue;
    ob::SouthboundModel* model = nullptr;
    CHECK(device->load(program(), &model) == FREETPU_ERR_DEVICE);
    CHECK(model == nullptr && device->last_error() == std::string(call) + " failed");
    fake_reset("0.21.0", "");
    CHECK(device->load(program(), &model) == FREETPU_OK);
    device.reset();
    CHECK(fake_live() == 0 && fake_violations() == 0);
  }

  const char* const in_run[] = {
      "thrInvocationContextAttachBuffer", "thrInvocationContextPrepareForInvoke",
      "thrInvocationContextInvokeOnce", "thrInvocationContextWait"};
  for (const char* call : in_run) {
    fake_reset("0.21.0", call);
    Device device;
    CHECK(open_fake(&device) == FREETPU_OK);
    if (!device) continue;
    File in, out;
    in.fill(6u);
    uint64_t a = 0u, b = 0u;
    ob::SouthboundModel* model = nullptr;
    CHECK(device->load(program(), &model) == FREETPU_OK);
    CHECK(device->register_dmabuf(in.fd(), 0u, kBytes, &a) == FREETPU_OK);
    CHECK(device->register_dmabuf(out.fd(), 0u, kBytes, &b) == FREETPU_OK);
    CHECK(device->run(model, &a, 1u, &b, 1u) == FREETPU_ERR_DEVICE);
    CHECK(device->last_error() == std::string(call) + " failed");
    fake_reset("0.21.0", "");
    CHECK(device->run(model, &a, 1u, &b, 1u) == FREETPU_OK);
    CHECK(out.holds(7u));
    device.reset();
    CHECK(fake_live() == 0 && fake_violations() == 0);
  }

  // The performance mode only affects speed.
  fake_reset("0.21.0", "thrGraphAnnotateGraph");
  Device device;
  CHECK(open_fake(&device) == FREETPU_OK);
  if (!device) return;
  ob::SouthboundModel* model = nullptr;
  CHECK(device->load(program(), &model) == FREETPU_OK);
  CHECK(!device->performance_mode_applied());

  // Neither does a library that does not have the call.
  ob::SouthboundOptions options;
  options.library_path = g_library_without_annotate;
  CHECK(ob::SouthboundDevice::open(options, &device, nullptr) == FREETPU_OK);
  if (!device) return;
  CHECK(device->load(program(), &model) == FREETPU_OK);
  CHECK(!device->performance_mode_applied());
}

// A refused release loses nothing: the same call works later, and so does the destructor.
void test_release_failures() {
  File in, out;
  uint64_t a = 0u, b = 0u, c = 0u;
  ob::SouthboundModel* model = nullptr;
  const auto start = [&](Device* device) {
    fake_reset("0.21.0", "");
    in.fill(1u);
    in.fill(20u, 4096u);
    CHECK(open_fake(device) == FREETPU_OK);
    if (!*device) return false;
    CHECK((*device)->load(program(), &model) == FREETPU_OK);
    CHECK((*device)->register_dmabuf(in.fd(), 0u, kBytes, &a) == FREETPU_OK);
    CHECK((*device)->register_dmabuf(in.fd(), 4096u, kBytes, &b) == FREETPU_OK);
    CHECK((*device)->register_dmabuf(out.fd(), 0u, kBytes, &c) == FREETPU_OK);
    CHECK((*device)->run(model, &a, 1u, &c, 1u) == FREETPU_OK);
    return true;
  };
  const auto finish = [](Device* device) {
    fake_reset("0.21.0", "");
    device->reset();
    CHECK(fake_live() == 0 && fake_violations() == 0);
  };

  // Switching to another input, then back to the old one or on to the new one.
  for (const bool back : {true, false}) {
    Device device;
    if (!start(&device)) return;
    fake_reset("0.21.0", "thrInvocationContextDetachBuffer");
    CHECK(device->run(model, &b, 1u, &c, 1u) == FREETPU_ERR_DEVICE);
    CHECK(device->last_error() == "thrInvocationContextDetachBuffer failed");
    fake_reset("0.21.0", "");
    CHECK(device->run(model, back ? &a : &b, 1u, &c, 1u) == FREETPU_OK);
    CHECK(out.holds(back ? 2u : 21u));
    CHECK(fake_violations() == 0);
    finish(&device);
  }

  for (const char* call : {"thrInvocationContextDetachBuffer", "thrUnregisterBuffer"}) {
    for (const bool retry : {true, false}) {
      Device device;
      if (!start(&device)) return;
      fake_reset("0.21.0", call);
      CHECK(device->unregister_buffer(a) == FREETPU_ERR_DEVICE);
      CHECK(device->last_error() == std::string(call) + " failed");
      fake_reset("0.21.0", "");
      if (retry) {
        CHECK(device->run(model, &a, 1u, &c, 1u) == FREETPU_OK);
        CHECK(fake_calls("thrInvocationContextPrepareForInvoke") == 1);
        CHECK(device->unregister_buffer(a) == FREETPU_OK);
        CHECK(device->unregister_buffer(a) == FREETPU_ERR_INVALID_ARG);
      }
      CHECK(fake_violations() == 0);
      finish(&device);
    }
  }

  for (const char* call : {"thrInvocationContextDetachBuffer", "thrInvocationContextDelete",
                           "thrGraphDelete", "thrUnloadSqContainer"}) {
    for (const bool retry : {true, false}) {
      Device device;
      if (!start(&device)) return;
      fake_reset("0.21.0", call);
      CHECK(device->unload(model) == FREETPU_ERR_DEVICE);
      fake_reset("0.21.0", "");
      CHECK(device->run(model, &a, 1u, &c, 1u) == FREETPU_ERR_INVALID_ARG);
      CHECK(fake_calls("thrInvocationContextAttachBuffer") == 0);
      if (retry) {
        CHECK(device->unload(model) == FREETPU_OK);
        CHECK(device->unload(model) == FREETPU_ERR_INVALID_ARG);
      }
      CHECK(fake_violations() == 0);
      finish(&device);
    }
  }

  // A load that fails, and then cannot be undone either. Only one of these is kept: until the
  // service lets go of it, nothing new is loaded.
  for (const std::string refused : {"thrGraphDelete", "thrUnloadSqContainer"}) {
    for (const bool retry : {true, false}) {
      Device device;
      if (!start(&device)) return;
      const int live = fake_live();
      ob::SouthboundModel* second = nullptr;
      fake_reset("0.21.0", ("thrInvocationContextGet," + refused).c_str());
      CHECK(device->load(program(1u, 0x5b), &second) == FREETPU_ERR_DEVICE && second == nullptr);
      CHECK(device->last_error() == "thrInvocationContextGet failed");
      const int left = fake_live();
      CHECK(left > live);

      fake_reset("0.21.0", refused.c_str());
      for (int i = 1; i <= 3; ++i) {
        CHECK(device->load(program(1u, 0x5c), &second) == FREETPU_ERR_DEVICE && second == nullptr);
        CHECK(fake_calls(refused.c_str()) == i);
      }
      CHECK(fake_calls("thrLoadSqContainer") == 0 && fake_calls("thrGraphCreate") == 0);
      CHECK(fake_live() == left);
      CHECK(device->run(model, &a, 1u, &c, 1u) == FREETPU_OK);  // the good model does not care

      fake_reset("0.21.0", "");
      ob::SouthboundProgram empty_input = program();
      empty_input.input_bytes[0] = 0u;
      CHECK(device->load(empty_input, &second) == FREETPU_ERR_INVALID_ARG);
      CHECK(fake_calls(refused.c_str()) == 0);  // a bad call does not start the cleanup
      if (retry) {
        CHECK(device->load(program(1u, 0x5c), &second) == FREETPU_OK);
        CHECK(fake_calls("thrUnloadSqContainer") == 1 && fake_calls("thrLoadSqContainer") == 1);
        CHECK(device->run(second, &a, 1u, &c, 1u) == FREETPU_OK);
      }
      finish(&device);
    }
  }
}

void test_guards() {
  fake_reset("0.21.0", "");
  Device device;
  CHECK(open_fake(&device) == FREETPU_OK);
  if (!device) return;

  // Sizes: none of these reach the service.
  ob::SouthboundModel* model = nullptr;
  ob::SouthboundProgram p = program(2u);
  p.input_bytes[1] = 0u;
  CHECK(device->load(p, &model) == FREETPU_ERR_INVALID_ARG && model == nullptr);
  p = program();
  p.output_bytes.push_back(0u);
  CHECK(device->load(p, &model) == FREETPU_ERR_INVALID_ARG && model == nullptr);
  CHECK(fake_calls("thrLoadSqContainer") == 0);
  File file;
  uint64_t handle = 0u;
  CHECK(device->register_dmabuf(file.fd(), SIZE_MAX, 1u, &handle) == FREETPU_ERR_INVALID_ARG);
  CHECK(device->register_dmabuf(file.fd(), 4096u, SIZE_MAX - 4095u, &handle) ==
        FREETPU_ERR_INVALID_ARG);
  CHECK(fake_calls("thrRegisterBufferWithOffset") == 0);
  CHECK(device->register_dmabuf(file.fd(), 4096u, SIZE_MAX - 4096u, &handle) == FREETPU_OK);

  // performance_mode_applied() is about the last load that worked.
  for (const bool applied : {true, false}) {
    fake_reset("0.21.0", applied ? "" : "thrGraphAnnotateGraph");
    CHECK(device->load(program(), &model) == FREETPU_OK);
    CHECK(device->performance_mode_applied() == applied);
    fake_reset("0.21.0", applied ? "thrGraphAnnotateGraph,thrInvocationContextGet"
                                 : "thrInvocationContextGet");
    CHECK(device->load(program(), &model) == FREETPU_ERR_DEVICE);
    CHECK(fake_calls("thrGraphAnnotateGraph") == 1);
    CHECK(device->performance_mode_applied() == applied);
  }
  fake_reset("0.21.0", "");
  device.reset();
  CHECK(fake_live() == 0 && fake_violations() == 0);
}

// Two models from the same bytes. The service may give both the same container, so one of them
// going away must not end the other.
void test_shared_container() {
  Device device;
  CHECK(open_fake(&device) == FREETPU_OK);
  if (!device) return;
  File in, out;
  in.fill(3u);
  uint64_t a = 0u, b = 0u;
  CHECK(device->register_dmabuf(in.fd(), 0u, kBytes, &a) == FREETPU_OK);
  CHECK(device->register_dmabuf(out.fd(), 0u, kBytes, &b) == FREETPU_OK);
  const auto runs = [&](ob::SouthboundModel* model) {
    out.fill(0u);
    return device->run(model, &a, 1u, &b, 1u) == FREETPU_OK && out.holds(4u);
  };
  const auto loads = [] { return fake_calls("thrLoadSqContainer"); };
  const auto unloads = [] { return fake_calls("thrUnloadSqContainer"); };

  fake_reset("0.21.0", "");
  ob::SouthboundModel *first = nullptr, *second = nullptr, *other = nullptr;
  CHECK(device->load(program(), &first) == FREETPU_OK);
  CHECK(device->load(program(), &second) == FREETPU_OK && second != first);
  CHECK(loads() == 1);
  CHECK(device->load(program(1u, 0x5b), &other) == FREETPU_OK);  // same size, other bytes
  CHECK(loads() == 2);
  CHECK(runs(first) && runs(second) && runs(other));

  // The first one leaves, the second one stays usable.
  CHECK(device->unload(first) == FREETPU_OK);
  CHECK(unloads() == 0);
  CHECK(runs(second));

  // So does a load of the same bytes that fails half-way.
  fake_reset("0.21.0", "thrInvocationContextGet");
  CHECK(device->load(program(), &first) == FREETPU_ERR_DEVICE && first == nullptr);
  CHECK(loads() == 0 && unloads() == 0);
  fake_reset("0.21.0", "");
  CHECK(runs(second));

  // The last one unloads it. If the service refuses, the bytes stay and the call can be repeated.
  fake_reset("0.21.0", "thrUnloadSqContainer");
  CHECK(device->unload(second) == FREETPU_ERR_DEVICE);
  CHECK(unloads() == 1);
  fake_reset("0.21.0", "");
  CHECK(device->load(program(), &first) == FREETPU_OK);  // meanwhile somebody else uses it again
  CHECK(loads() == 0);
  CHECK(device->unload(second) == FREETPU_OK);
  CHECK(unloads() == 0);
  CHECK(runs(first) && runs(other));
  CHECK(device->unload(first) == FREETPU_OK);
  CHECK(unloads() == 1);
  CHECK(runs(other));
  CHECK(device->load(program(), &first) == FREETPU_OK);
  CHECK(loads() == 1);
  CHECK(runs(first));
  device.reset();
  CHECK(fake_live() == 0 && fake_violations() == 0);
}

void test_threads() {
  fake_reset("0.21.0", "");
  Device devices[2];
  CHECK(open_fake(&devices[0]) == FREETPU_OK && open_fake(&devices[1]) == FREETPU_OK);
  if (!devices[0] || !devices[1]) return;
  std::atomic<int> bad{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&bad, device = devices[t % 2].get()] {
      File in, out;
      uint64_t a = 0u, b = 0u;
      ob::SouthboundModel* model = nullptr;
      if (device->load(program(), &model) != FREETPU_OK ||
          device->register_dmabuf(in.fd(), 0u, kBytes, &a) != FREETPU_OK ||
          device->register_dmabuf(out.fd(), 0u, kBytes, &b) != FREETPU_OK) {
        ++bad;
        return;
      }
      for (int i = 0; i < 200; ++i) {
        const auto value = static_cast<uint8_t>(i);
        in.fill(value);
        if (device->run(model, &a, 1u, &b, 1u) != FREETPU_OK ||
            !out.holds(static_cast<uint8_t>(value + 1u))) ++bad;
      }
    });
  }
  for (std::thread& thread : threads) thread.join();
  CHECK(bad == 0);
  devices[0].reset();
  devices[1].reset();
  CHECK(fake_live() == 0 && fake_violations() == 0);
}

struct ScopedEnv {
  std::string name;
  bool had = false;
  std::string prev;
  ScopedEnv(const char* k, const char* v) : name(k) {
    if (const char* cur = std::getenv(k)) {
      had = true;
      prev = cur;
    }
    if (v) {
      ::setenv(k, v, 1);
    } else {
      ::unsetenv(k);
    }
  }
  ~ScopedEnv() {
    if (had) {
      ::setenv(name.c_str(), prev.c_str(), 1);
    } else {
      ::unsetenv(name.c_str());
    }
  }
};

std::vector<uint8_t> make_fake_dive_interp() {
  std::vector<uint8_t> interp(4096u, 0x13u);
  const uint8_t hdr[8] = {0x6fu, 0x00u, 0x40u, 0x03u, 0x6fu, 0x00u, 0xc0u, 0x01u};
  std::memcpy(interp.data(), hdr, sizeof(hdr));
  return interp;
}

freetpu_gemm_desc_t make_gemm_desc(uint32_t m, uint32_t k, uint32_t n,
                                   const std::vector<int8_t>* weights = nullptr) {
  freetpu_gemm_desc_t d{};
  d.m_dim = m;
  d.k_dim = k;
  d.n_dim = n;
  d.s_in = 0.05f;
  d.zp_in = 0;
  d.s_w = 0.05f;
  d.zp_w = 0;
  d.s_out = 0.1f;
  d.zp_out = 0;
  d.activation = FREETPU_ACT_NONE;
  d.weights_nk = weights ? weights->data() : nullptr;
  return d;
}

void test_container_builder_and_inspect() {
  const std::vector<uint8_t> interp = make_fake_dive_interp();
  std::vector<int8_t> weights(16u * 16u, 3);
  const freetpu_gemm_desc_t desc = make_gemm_desc(1u, 16u, 16u, &weights);

  // 1. Static-weight GEMM SouthBound program (Buenos 1x16x16 and Malibu 1x64x64).
  struct TargetCase { freetpu_target_t target; uint32_t k; uint32_t n; };
  const TargetCase target_cases[] = {
      {FREETPU_TARGET_BUENOS_A0, 16u, 16u},
      {FREETPU_TARGET_MALIBU, 64u, 64u},
  };
  for (const TargetCase& tc : target_cases) {
    std::vector<int8_t> tw(tc.k * tc.n, 3);
    const freetpu_gemm_desc_t tdesc = make_gemm_desc(1u, tc.k, tc.n, &tw);
    ob::SouthboundProgram prog{};
    std::string err;
    CHECK(ob::build_southbound_gemm_program(tdesc, interp.data(), interp.size(), tc.target, "main",
                                            /*dynamic_weights=*/false, &prog, &err) == FREETPU_OK);
    CHECK(prog.function == "main");
    CHECK(prog.container.size() >= 4096u && (prog.container.size() % 4096u) == 0u);
    if (prog.container.size() < 16u) continue;
    CHECK(std::memcmp(prog.container.data() + 4u, "DMG0", 4u) == 0);
    CHECK(prog.input_bytes == std::vector<size_t>({tc.k}));
    CHECK(prog.output_bytes == std::vector<size_t>({tc.n}));

    ob::SouthboundContainerInfo info{};
    CHECK(ob::inspect_southbound_container(prog.container.data(), prog.container.size(), &info,
                                           &err) == FREETPU_OK);
    CHECK(info.version == 1u && info.flags == 7u && info.size_bytes == prog.container.size());
    CHECK(info.graphs.size() == 1u);
    if (info.graphs.size() == 1u) {
      const ob::SouthboundGraphInfo& g = info.graphs[0];
      CHECK(g.function == "main");
      CHECK((g.dgc0_offset % 4096u) == 0u);
      CHECK(g.dgc0_size >= 64u && (g.dgc0_size % 64u) == 0u);
      CHECK(std::memcmp(prog.container.data() + g.dgc0_offset + 4u, "DGC0", 4u) == 0);
      CHECK(g.input_bytes == std::vector<size_t>({tc.k}));
      CHECK(g.output_bytes == std::vector<size_t>({tc.n}));
      CHECK(g.has_static_params && g.static_params_bytes > 0u);
    }

    // Load & run built container through SouthboundDevice against fake_southbound.
    fake_reset("0.21.0", "");
    Device device;
    CHECK(open_fake(&device) == FREETPU_OK);
    if (device) {
      ob::SouthboundModel* model = nullptr;
      CHECK(device->load(std::move(prog), &model) == FREETPU_OK);
      CHECK(std::string(fake_function()) == "main");
      File in, out;
      in.fill(11u);
      uint64_t a = 0u, b = 0u;
      CHECK(device->register_dmabuf(in.fd(), 0u, kBytes, &a) == FREETPU_OK);
      CHECK(device->register_dmabuf(out.fd(), 0u, kBytes, &b) == FREETPU_OK);
      CHECK(device->run(model, &a, 1u, &b, 1u) == FREETPU_OK);
      CHECK(out.holds(12u));
      device.reset();
      CHECK(fake_live() == 0 && fake_violations() == 0);
    }
  }

  // 2. Weightless / dynamic-weight mode (nullptr/0 weights, weights passed as input_1).
  ob::SouthboundProgram dyn_prog{};
  std::string err;
  CHECK(ob::build_southbound_gemm_program(desc, interp.data(), interp.size(),
                                          FREETPU_TARGET_BUENOS_A0, "gemm_dyn",
                                          /*dynamic_weights=*/true, &dyn_prog, &err) == FREETPU_OK);
  CHECK(dyn_prog.function == "gemm_dyn");
  CHECK(dyn_prog.input_bytes.size() == 2u);
  CHECK(dyn_prog.input_bytes[0] == 16u && dyn_prog.input_bytes[1] > 0u);
  CHECK(dyn_prog.output_bytes == std::vector<size_t>({16u}));
  {
    ob::SouthboundContainerInfo info{};
    CHECK(ob::inspect_southbound_container(dyn_prog.container.data(), dyn_prog.container.size(),
                                           &info, &err) == FREETPU_OK);
    CHECK(info.graphs.size() == 1u && !info.graphs[0].has_static_params &&
          info.graphs[0].static_params_bytes == 0u);
    CHECK((info.graphs[0].dgc0_offset % 4096u) == 0u);
  }

  // 3. Static weight splice into an existing static DGC0 changes ext[2] and container hashes.
  ob::GemmSynthResult parts{};
  CHECK(ob::synthesize_gemm_parts(desc, &parts, &err, FREETPU_TARGET_BUENOS_A0) == FREETPU_OK);
  std::vector<uint8_t> base_dgc0;
  CHECK(ob::build_dgc0_from_parts(desc, parts, interp.data(), interp.size(), &base_dgc0, &err,
                                  FREETPU_TARGET_BUENOS_A0) == FREETPU_OK);
  ob::ParsedDgc0 base_parsed{};
  CHECK(ob::parse_dgc0_buffer(base_dgc0.data(), base_dgc0.size(), &base_parsed, &err) == FREETPU_OK);
  CHECK(base_parsed.has_params && base_parsed.ext_params.size > 0u);

  ob::SouthboundGraphSpec base_spec{};
  base_spec.function = "fc";
  base_spec.dgc0_bytes = base_dgc0.data();
  base_spec.dgc0_size = base_dgc0.size();
  base_spec.input_bytes = {16u};
  base_spec.output_bytes = {16u};

  ob::SouthboundProgram p_orig{}, p_spliced{};
  CHECK(ob::build_southbound_program(base_spec, &p_orig, &err) == FREETPU_OK);

  std::vector<uint8_t> alt_weights(static_cast<size_t>(base_parsed.ext_params.size), 0x7au);
  ob::SouthboundGraphSpec splice_spec = base_spec;
  splice_spec.weights = alt_weights.data();
  splice_spec.weights_size = alt_weights.size();
  CHECK(ob::build_southbound_program(splice_spec, &p_spliced, &err) == FREETPU_OK);
  CHECK(p_spliced.container.size() == p_orig.container.size());
  CHECK(p_spliced.container != p_orig.container);

  ob::SouthboundContainerInfo spliced_info{};
  CHECK(ob::inspect_southbound_container(p_spliced.container.data(), p_spliced.container.size(),
                                         &spliced_info, &err) == FREETPU_OK);
  CHECK(spliced_info.graphs.size() == 1u);
  const size_t spliced_ext2_off =
      spliced_info.graphs[0].dgc0_offset + static_cast<size_t>(base_parsed.ext_params.offset);
  CHECK(std::memcmp(p_spliced.container.data() + spliced_ext2_off, alt_weights.data(),
                    alt_weights.size()) == 0);

  // 4. Multi-function DMG0 combining static + weightless DGC0s in one shared container.
  std::vector<uint8_t> dyn_dgc0;
  uint32_t dyn_ext2_bytes = 0u;
  CHECK(ob::build_dgc0_dyn_weights(desc, interp.data(), interp.size(), &dyn_dgc0, &dyn_ext2_bytes,
                                   &err, FREETPU_TARGET_BUENOS_A0) == FREETPU_OK);
  ob::SouthboundGraphSpec mg_static{};
  mg_static.function = "fn_static";
  mg_static.dgc0_bytes = base_dgc0.data();
  mg_static.dgc0_size = base_dgc0.size();
  ob::SouthboundGraphSpec mg_dyn{};
  mg_dyn.function = "fn_dynamic";
  mg_dyn.dgc0_bytes = dyn_dgc0.data();
  mg_dyn.dgc0_size = dyn_dgc0.size();

  std::vector<uint8_t> mg_container;
  std::vector<std::vector<size_t>> mg_ins, mg_outs;
  CHECK(ob::build_southbound_multigraph_container({mg_static, mg_dyn}, &mg_container, &mg_ins,
                                                  &mg_outs, &err) == FREETPU_OK);
  CHECK(mg_ins.size() == 2u && mg_outs.size() == 2u);
  CHECK(mg_ins[0] == std::vector<size_t>({16u}));
  CHECK(mg_ins[1] == std::vector<size_t>({16u, static_cast<size_t>(dyn_ext2_bytes)}));
  ob::SouthboundContainerInfo mg_info{};
  CHECK(ob::inspect_southbound_container(mg_container.data(), mg_container.size(), &mg_info,
                                         &err) == FREETPU_OK);
  CHECK(mg_info.graphs.size() == 2u);
  CHECK(mg_info.graphs[0].function == "fn_static" && (mg_info.graphs[0].dgc0_offset % 4096u) == 0u);
  CHECK(mg_info.graphs[1].function == "fn_dynamic" && (mg_info.graphs[1].dgc0_offset % 4096u) == 0u);

  // Load both named functions from the same DMG0 container (hits shared-container dedup).
  fake_reset("0.21.0", "");
  Device device;
  CHECK(open_fake(&device) == FREETPU_OK);
  if (device) {
    ob::SouthboundProgram p0{mg_container, "fn_static", mg_ins[0], mg_outs[0]};
    ob::SouthboundProgram p1{mg_container, "fn_dynamic", mg_ins[1], mg_outs[1]};
    ob::SouthboundModel *m0 = nullptr, *m1 = nullptr;
    CHECK(device->load(std::move(p0), &m0) == FREETPU_OK);
    CHECK(std::string(fake_function()) == "fn_static");
    CHECK(device->load(std::move(p1), &m1) == FREETPU_OK);
    CHECK(std::string(fake_function()) == "fn_dynamic");
    CHECK(fake_calls("thrLoadSqContainer") == 1);  // shared container bytes!

    File act, wbuf, out;
    act.fill(20u);
    wbuf.fill(0x55u);
    const size_t w_reg_bytes = std::max<size_t>(kBytes, dyn_ext2_bytes);
    CHECK(::ftruncate(wbuf.fd(), static_cast<off_t>(w_reg_bytes)) == 0);
    uint64_t h_act = 0u, h_w = 0u, h_out = 0u;
    CHECK(device->register_dmabuf(act.fd(), 0u, kBytes, &h_act) == FREETPU_OK);
    CHECK(device->register_dmabuf(wbuf.fd(), 0u, w_reg_bytes, &h_w) == FREETPU_OK);
    CHECK(device->register_dmabuf(out.fd(), 0u, kBytes, &h_out) == FREETPU_OK);
    const uint64_t dyn_inputs[2] = {h_act, h_w};
    CHECK(device->run(m0, &h_act, 1u, &h_out, 1u) == FREETPU_OK);
    CHECK(out.holds(21u));
    act.fill(30u);
    CHECK(device->run(m1, dyn_inputs, 2u, &h_out, 1u) == FREETPU_OK);
    CHECK(out.holds(31u));
    device.reset();
    CHECK(fake_live() == 0 && fake_violations() == 0);
  }
}

void test_container_builder_guards() {
  const std::vector<uint8_t> interp = make_fake_dive_interp();
  std::vector<int8_t> weights(16u * 16u, 1);
  const freetpu_gemm_desc_t desc = make_gemm_desc(1u, 16u, 16u, &weights);

  ob::GemmSynthResult parts{};
  std::string err;
  CHECK(ob::synthesize_gemm_parts(desc, &parts, &err, FREETPU_TARGET_BUENOS_A0) == FREETPU_OK);
  std::vector<uint8_t> static_dgc0;
  CHECK(ob::build_dgc0_from_parts(desc, parts, interp.data(), interp.size(), &static_dgc0, &err,
                                  FREETPU_TARGET_BUENOS_A0) == FREETPU_OK);
  std::vector<uint8_t> dyn_dgc0;
  CHECK(ob::build_dgc0_dyn_weights(desc, interp.data(), interp.size(), &dyn_dgc0, nullptr, &err,
                                   FREETPU_TARGET_BUENOS_A0) == FREETPU_OK);

  ob::SouthboundProgram prog{};
  ob::SouthboundGraphSpec base{};
  base.function = "main";
  base.dgc0_bytes = static_dgc0.data();
  base.dgc0_size = static_dgc0.size();

  // Null out / empty function / embedded NUL / overlong function name.
  CHECK(ob::build_southbound_program(base, nullptr, &err) == FREETPU_ERR_INVALID_ARG);
  {
    ob::SouthboundGraphSpec s = base;
    s.function.clear();
    CHECK(ob::build_southbound_program(s, &prog, &err) == FREETPU_ERR_INVALID_ARG);
    s.function = std::string("a\0b", 3u);
    CHECK(ob::build_southbound_program(s, &prog, &err) == FREETPU_ERR_INVALID_ARG);
    s.function.assign(257u, 'x');
    CHECK(ob::build_southbound_program(s, &prog, &err) == FREETPU_ERR_INVALID_ARG);
  }

  // Empty / malformed / truncated / oversized DGC0.
  {
    ob::SouthboundGraphSpec s = base;
    s.dgc0_bytes = nullptr;
    s.dgc0_size = 0u;
    CHECK(ob::build_southbound_program(s, &prog, &err) == FREETPU_ERR_INVALID_ARG);
    const uint8_t junk[32] = {'B', 'A', 'D', '0'};
    s.dgc0_bytes = junk;
    s.dgc0_size = sizeof(junk);
    CHECK(ob::build_southbound_program(s, &prog, &err) == FREETPU_ERR_BAD_DGC0);
    s.dgc0_bytes = static_dgc0.data();
    s.dgc0_size = ob::kMaxSouthboundContainerBytes + 1u;
    CHECK(ob::build_southbound_program(s, &prog, &err) == FREETPU_ERR_OVERFLOW);
  }

  // Unaligned external buffer offset inside DGC0.
  {
    std::vector<uint8_t> bad_align = static_dgc0;
    ob::ParsedDgc0 parsed{};
    CHECK(ob::parse_dgc0_buffer(bad_align.data(), bad_align.size(), &parsed, &err) == FREETPU_OK);
    // Find ext_dive_vm_ir offset inside the DGC0 header and bump it by +8 (unaligned, still in bounds).
    const uint64_t orig_off = parsed.ext_dive_vm_ir.offset;
    const uint64_t unaligned_off = orig_off + 8u;
    bool patched = false;
    for (size_t i = 0u; i + 8u <= orig_off; ++i) {
      uint64_t v = 0u;
      std::memcpy(&v, bad_align.data() + i, 8u);
      if (v == orig_off) {
        std::memcpy(bad_align.data() + i, &unaligned_off, 8u);
        patched = true;
        break;
      }
    }
    CHECK(patched);
    bad_align.resize(bad_align.size() + 64u, 0u);  // keep offset+size in bounds
    ob::SouthboundGraphSpec s = base;
    s.dgc0_bytes = bad_align.data();
    s.dgc0_size = bad_align.size();
    CHECK(ob::build_southbound_program(s, &prog, &err) == FREETPU_ERR_BAD_DGC0);
  }

  // Partial weights args, weights on weightless DGC0, and mismatched weights size.
  {
    const uint8_t dummy = 0u;
    ob::SouthboundGraphSpec s = base;
    s.weights = &dummy;
    s.weights_size = 0u;
    CHECK(ob::build_southbound_program(s, &prog, &err) == FREETPU_ERR_INVALID_ARG);
    s.weights = nullptr;
    s.weights_size = 16u;
    CHECK(ob::build_southbound_program(s, &prog, &err) == FREETPU_ERR_INVALID_ARG);
    s.weights = &dummy;
    s.weights_size = 1u;  // wrong size for static_dgc0 ext[2]
    CHECK(ob::build_southbound_program(s, &prog, &err) == FREETPU_ERR_INVALID_ARG);

    ob::SouthboundGraphSpec dyn = base;
    dyn.dgc0_bytes = dyn_dgc0.data();
    dyn.dgc0_size = dyn_dgc0.size();
    dyn.weights = &dummy;
    dyn.weights_size = 1u;  // weightless DGC0 rejects static weights override
    CHECK(ob::build_southbound_program(dyn, &prog, &err) == FREETPU_ERR_INVALID_ARG);
  }

  // Zero-byte / mismatched caller I/O expectations.
  {
    ob::SouthboundGraphSpec s = base;
    s.input_bytes = {0u};
    CHECK(ob::build_southbound_program(s, &prog, &err) == FREETPU_ERR_INVALID_ARG);
    s.input_bytes = {16u, 16u};  // wrong count
    CHECK(ob::build_southbound_program(s, &prog, &err) == FREETPU_ERR_INVALID_ARG);
    s.input_bytes = {32u};  // wrong byte count
    CHECK(ob::build_southbound_program(s, &prog, &err) == FREETPU_ERR_INVALID_ARG);
    s.input_bytes = {16u};
    s.output_bytes = {0u};
    CHECK(ob::build_southbound_program(s, &prog, &err) == FREETPU_ERR_INVALID_ARG);
    s.output_bytes = {8u};
    CHECK(ob::build_southbound_program(s, &prog, &err) == FREETPU_ERR_INVALID_ARG);
  }

  // Multi-graph errors: empty list, duplicate names, >1024 graphs.
  {
    std::vector<uint8_t> out_c;
    CHECK(ob::build_southbound_multigraph_container({}, &out_c, nullptr, nullptr, &err) ==
          FREETPU_ERR_INVALID_ARG);
    CHECK(ob::build_southbound_multigraph_container({base, base}, &out_c, nullptr, nullptr, &err) ==
          FREETPU_ERR_INVALID_ARG);
    std::vector<ob::SouthboundGraphSpec> too_many(1025u, base);
    CHECK(ob::build_southbound_multigraph_container(too_many, &out_c, nullptr, nullptr, &err) ==
          FREETPU_ERR_OVERFLOW);
  }

  // inspect_southbound_container error paths.
  {
    ob::SouthboundContainerInfo info{};
    CHECK(ob::inspect_southbound_container(nullptr, 0u, &info, &err) == FREETPU_ERR_BAD_DGC0);
    CHECK(ob::inspect_southbound_container(static_dgc0.data(), static_dgc0.size(), &info, &err) ==
          FREETPU_ERR_BAD_DGC0);
    CHECK(ob::inspect_southbound_container(static_dgc0.data(), static_dgc0.size(), nullptr, &err) ==
          FREETPU_ERR_INVALID_ARG);
    CHECK(ob::build_southbound_program(base, &prog, &err) == FREETPU_OK);
    // Truncated DMG0 fails inspection.
    CHECK(ob::inspect_southbound_container(prog.container.data(), 32u, &info, &err) ==
          FREETPU_ERR_BAD_DGC0);
  }
}

void test_context_wiring() {
  // 1. Unrecognized FREETPU_TRANSPORT fails closed with FREETPU_ERR_INVALID_ARG.
  {
    ScopedEnv env_t("FREETPU_TRANSPORT", "unknown_transport");
    freetpu_config_t cfg = freetpu_config_default();
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_ERR_INVALID_ARG);
    CHECK(ctx == nullptr);
  }

  // 2. Default direct path (unset or "direct") never touches SouthBound.
  {
    fake_reset("0.21.0", "");
    ScopedEnv env_t("FREETPU_TRANSPORT", nullptr);
    ScopedEnv env_l("FREETPU_SOUTHBOUND_LIB", g_library);
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 0;
    freetpu_context_t* ctx = nullptr;
    const freetpu_status_t st = freetpu_context_create(&cfg, &ctx);
    CHECK(fake_calls("thrInitialize") == 0);
    if (ctx) {
      CHECK(freetpu_context_is_mock(ctx) == 0);
      freetpu_context_destroy(ctx);
    } else {
      CHECK(st == FREETPU_ERR_DEVICE || st == FREETPU_ERR_UNSUPPORTED);
    }
  }

  // 3. mock_mode=1 stays offline mock even if FREETPU_TRANSPORT=southbound is set.
  {
    fake_reset("0.21.0", "");
    ScopedEnv env_t("FREETPU_TRANSPORT", "southbound");
    ScopedEnv env_l("FREETPU_SOUTHBOUND_LIB", g_library);
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 1;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(ctx != nullptr && freetpu_context_is_mock(ctx) == 1);
    CHECK(fake_calls("thrInitialize") == 0);
    freetpu_context_destroy(ctx);
  }

#if !defined(FREETPU_TEST_WITH_SOUTHBOUND_CTX) || !FREETPU_TEST_WITH_SOUTHBOUND_CTX
  // When built with -DFREETPU_ENABLE_SOUTHBOUND=OFF, opting into southbound returns UNSUPPORTED.
  {
    ScopedEnv env_t("FREETPU_TRANSPORT", "southbound");
    ScopedEnv env_l("FREETPU_SOUTHBOUND_LIB", g_library);
    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 0;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_ERR_UNSUPPORTED);
    CHECK(ctx == nullptr);
  }
#else
  // End-to-end freetpu_context_create -> buffer -> graph -> invoke -> perf_mode -> destroy.
  const std::vector<uint8_t> interp = make_fake_dive_interp();
  std::vector<int8_t> weights(16u * 16u, 2);
  const freetpu_gemm_desc_t desc = make_gemm_desc(1u, 16u, 16u, &weights);
  ob::GemmSynthResult parts{};
  std::string err;
  CHECK(ob::synthesize_gemm_parts(desc, &parts, &err, FREETPU_TARGET_BUENOS_A0) == FREETPU_OK);
  std::vector<uint8_t> static_dgc0;
  CHECK(ob::build_dgc0_from_parts(desc, parts, interp.data(), interp.size(), &static_dgc0, &err,
                                  FREETPU_TARGET_BUENOS_A0) == FREETPU_OK);
  std::vector<uint8_t> dyn_dgc0;
  uint32_t dyn_ext2_bytes = 0u;
  CHECK(ob::build_dgc0_dyn_weights(desc, interp.data(), interp.size(), &dyn_dgc0, &dyn_ext2_bytes,
                                   &err, FREETPU_TARGET_BUENOS_A0) == FREETPU_OK);

  {
    fake_reset("0.21.0", "");
    ScopedEnv env_t("FREETPU_TRANSPORT", "southbound");
    ScopedEnv env_l("FREETPU_SOUTHBOUND_LIB", g_library);
    ScopedEnv env_p("FREETPU_PERF_MODE", nullptr);

    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 0;
    cfg.perf_mode = 4u;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
    CHECK(ctx != nullptr);
    if (!ctx) return;

    CHECK(freetpu_context_is_mock(ctx) == 0);
    CHECK(freetpu_context_credit_size(ctx) == 1u);
    const char* sb_ver = ob::context_southbound_service_version(ctx);
    CHECK(sb_ver != nullptr && std::string(sb_ver) == "0.21.0");

    // Register static DGC0 graph (cold load + warm cache hit).
    freetpu_graph_t* g_static = nullptr;
    CHECK(freetpu_graph_register_dgc0(ctx, static_dgc0.data(), static_dgc0.size(), 0u, &g_static) ==
          FREETPU_OK);
    CHECK(g_static != nullptr);
    CHECK(std::string(fake_function()) == "main");
    CHECK(std::string(fake_mode()) == "4");
    CHECK(ob::context_southbound_perf_mode_applied(ctx));
    CHECK(fake_calls("thrLoadSqContainer") == 1);

    freetpu_graph_t* g_cached = nullptr;
    CHECK(freetpu_graph_register_dgc0(ctx, static_dgc0.data(), static_dgc0.size(), 0u, &g_cached) ==
          FREETPU_OK);
    CHECK(fake_calls("thrLoadSqContainer") == 1);
    freetpu_dgc0_info_t ginfo{};
    CHECK(freetpu_graph_get_info(g_cached, &ginfo) == FREETPU_OK);
    CHECK(ginfo.cache_hit == 1u && ginfo.num_inputs == 1u && ginfo.num_outputs == 1u);
    freetpu_graph_release(g_cached);

    // Allocate buffers, write input, invoke synchronously, verify byte+1 output.
    freetpu_buffer_t *in_buf = nullptr, *out_buf = nullptr;
    CHECK(freetpu_buffer_alloc(ctx, 16u, FREETPU_BUF_BIDIRECTIONAL, &in_buf) == FREETPU_OK);
    CHECK(freetpu_buffer_alloc(ctx, 16u, FREETPU_BUF_BIDIRECTIONAL, &out_buf) == FREETPU_OK);
    const std::vector<uint8_t> in_bytes(16u, 0x20u);
    std::vector<uint8_t> out_bytes(16u, 0u);
    CHECK(freetpu_buffer_write(in_buf, in_bytes.data(), in_bytes.size(), 0u) == FREETPU_OK);
    freetpu_invoke_stats_t stats{};
    CHECK(freetpu_graph_invoke(g_static, &in_buf, 1u, &out_buf, 1u, &stats) == FREETPU_OK);
    CHECK((stats.flags & FREETPU_STAT_FLAG_MOCK) == 0u);
    CHECK(stats.tiles_dispatched == 1u);
    CHECK(freetpu_buffer_read(out_buf, out_bytes.data(), out_bytes.size(), 0u) == FREETPU_OK);
    CHECK(out_bytes == std::vector<uint8_t>(16u, 0x21u));

    // Async submit + busy guard (credit_size == 1) + wait.
    freetpu_exec_handle_t h1 = 0u, h2 = 0u;
    const std::vector<uint8_t> in_bytes2(16u, 0x30u);
    CHECK(freetpu_buffer_write(in_buf, in_bytes2.data(), in_bytes2.size(), 0u) == FREETPU_OK);
    CHECK(freetpu_graph_submit_async(g_static, &in_buf, 1u, &out_buf, 1u, &h1) == FREETPU_OK);
    CHECK(freetpu_graph_submit_async(g_static, &in_buf, 1u, &out_buf, 1u, &h2) == FREETPU_ERR_BUSY);
    CHECK(freetpu_graph_wait(ctx, h1, 0u, &stats) == FREETPU_OK);
    CHECK(freetpu_buffer_read(out_buf, out_bytes.data(), out_bytes.size(), 0u) == FREETPU_OK);
    CHECK(out_bytes == std::vector<uint8_t>(16u, 0x31u));

    // VII override_params is cleanly rejected on SouthBound.
    CHECK(ob::graph_submit_async_with_params(g_static, &in_buf, 1u, &out_buf, 1u, in_buf, &h2) ==
          FREETPU_ERR_UNSUPPORTED);

    // Update perf_mode at runtime and register weightless 2-input dynamic DGC0.
    CHECK(freetpu_context_set_perf_mode(ctx, 2u) == FREETPU_OK);
    freetpu_graph_t* g_dyn = nullptr;
    CHECK(freetpu_graph_register_dgc0(ctx, dyn_dgc0.data(), dyn_dgc0.size(), 0u, &g_dyn) ==
          FREETPU_OK);
    CHECK(std::string(fake_mode()) == "2");
    freetpu_buffer_t* w_buf = nullptr;
    CHECK(freetpu_buffer_alloc(ctx, dyn_ext2_bytes, FREETPU_BUF_BIDIRECTIONAL, &w_buf) ==
          FREETPU_OK);
    const std::vector<uint8_t> in_bytes3(16u, 0x40u);
    CHECK(freetpu_buffer_write(in_buf, in_bytes3.data(), in_bytes3.size(), 0u) == FREETPU_OK);
    freetpu_buffer_t* dyn_in[2] = {in_buf, w_buf};
    CHECK(freetpu_graph_invoke(g_dyn, dyn_in, 2u, &out_buf, 1u, &stats) == FREETPU_OK);
    CHECK(freetpu_buffer_read(out_buf, out_bytes.data(), out_bytes.size(), 0u) == FREETPU_OK);
    CHECK(out_bytes == std::vector<uint8_t>(16u, 0x41u));

    // External dma-buf map/unmap through SouthBound (handles 0-valued ThrBufferHandle cleanly).
    File ext_f;
    uint64_t ext_token = 0u;
    CHECK(freetpu_dmabuf_map(ctx, ext_f.fd(), 0u, 4096u, FREETPU_BUF_BIDIRECTIONAL, &ext_token) ==
          FREETPU_OK);
    CHECK(ext_token != 0u);
    CHECK(freetpu_dmabuf_unmap(ctx, ext_token) == FREETPU_OK);

    freetpu_buffer_free(w_buf);
    freetpu_buffer_free(in_buf);
    freetpu_buffer_free(out_buf);
    freetpu_graph_release(g_dyn);
    freetpu_graph_release(g_static);
    freetpu_context_destroy(ctx);
    CHECK(fake_live() == 0 && fake_violations() == 0);
  }

  // High-level freetpu_gemm_matmul_{int8,f32_q8_0,f32_w8a16_tile} through SouthBound
  // static-weight path (no Probe-A override_params rejection, warm cache hits).
  {
    std::string interp_path = "/tmp/freetpu_sb_test_interp_" + std::to_string(::getpid()) + ".bin";
    {
      std::vector<uint8_t> dummy_interp(65536u, 0x13u);
      std::FILE* fp = std::fopen(interp_path.c_str(), "wb");
      CHECK(fp != nullptr);
      if (fp) {
        CHECK(std::fwrite(dummy_interp.data(), 1u, dummy_interp.size(), fp) == dummy_interp.size());
        std::fclose(fp);
      }
    }
    fake_reset("0.21.0", "");
    ScopedEnv env_t("FREETPU_TRANSPORT", "southbound");
    ScopedEnv env_l("FREETPU_SOUTHBOUND_LIB", g_library);
    ScopedEnv env_tgt("FREETPU_TARGET", "malibu");
    ScopedEnv env_p("FREETPU_PERF_MODE", nullptr);
    ScopedEnv env_w("FREETPU_W8A16", nullptr);

    freetpu_config_t cfg = freetpu_config_default();
    cfg.mock_mode = 0;
    cfg.perf_mode = 5u;
    freetpu_context_t* ctx = nullptr;
    CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK && ctx != nullptr);
    if (ctx) {
      CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_path.c_str()) == FREETPU_OK);

      constexpr uint32_t kK = 512u;
      constexpr uint32_t kN = 512u;
      std::vector<int8_t> a_i8(kK, 2);
      std::vector<int8_t> b_i8(static_cast<size_t>(kN) * kK, 1);
      std::vector<int32_t> c_i32(kN, 0);
      freetpu_invoke_stats_t s1{}, s2{};
      CHECK(freetpu_gemm_matmul_int8(ctx, a_i8.data(), b_i8.data(), nullptr, c_i32.data(),
                                     1u, kK, kN, 0, 0, &s1) == FREETPU_OK);
      const int loads_after_i8 = fake_calls("thrLoadSqContainer");
      CHECK(s1.tiles_dispatched >= 1u && (s1.flags & FREETPU_STAT_FLAG_CPU_FALLBACK) == 0u &&
            (s1.flags & FREETPU_STAT_FLAG_MOCK) == 0u && loads_after_i8 >= 1);
      CHECK(freetpu_gemm_matmul_int8(ctx, a_i8.data(), b_i8.data(), nullptr, c_i32.data(),
                                     1u, kK, kN, 0, 0, &s2) == FREETPU_OK);
      CHECK((s2.flags & FREETPU_STAT_FLAG_CACHE_HIT) != 0u &&
            fake_calls("thrLoadSqContainer") == loads_after_i8);

      // freetpu_gemm_matmul_f32_q8_0 (native W8A16 on malibu target, cold + warm cache hit)
      std::vector<float> a_f32(kK, 0.25f);
      std::vector<uint8_t> b_q8(static_cast<size_t>(kN) * (kK / 32u) * 34u, 0u);
      for (size_t blk = 0u; blk < static_cast<size_t>(kN) * (kK / 32u); ++blk) {
        // fp16 1.0 = 0x3C00
        b_q8[blk * 34u + 0u] = 0x00u;
        b_q8[blk * 34u + 1u] = 0x3Cu;
        std::memset(&b_q8[blk * 34u + 2u], 1, 32u);
      }
      std::vector<float> c_f32(kN, 0.0f);
      freetpu_invoke_stats_t q1{}, q2{};
      CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, a_f32.data(), b_q8.data(), c_f32.data(),
                                         1u, kK, kN, &q1) == FREETPU_OK);
      const int loads_after_q8 = fake_calls("thrLoadSqContainer");
      CHECK(q1.tiles_dispatched >= 1u && (q1.flags & FREETPU_STAT_FLAG_CPU_FALLBACK) == 0u &&
            loads_after_q8 > loads_after_i8);
      CHECK(freetpu_gemm_matmul_f32_q8_0(ctx, a_f32.data(), b_q8.data(), c_f32.data(),
                                         1u, kK, kN, &q2) == FREETPU_OK);
      CHECK((q2.flags & FREETPU_STAT_FLAG_CACHE_HIT) != 0u &&
            fake_calls("thrLoadSqContainer") == loads_after_q8);

      // freetpu_gemm_matmul_f32_w8a16_tile (cold + warm cache hit)
      std::vector<float> sb_n(kN, 1.0f / 256.0f);
      freetpu_invoke_stats_t w1{}, w2{};
      CHECK(freetpu_gemm_matmul_f32_w8a16_tile(ctx, a_f32.data(), b_i8.data(), sb_n.data(),
                                               kK, kN, c_f32.data(), &w1) == FREETPU_OK);
      const int loads_after_w8 = fake_calls("thrLoadSqContainer");
      CHECK(w1.tiles_dispatched == 1u && (w1.flags & FREETPU_STAT_FLAG_CPU_FALLBACK) == 0u);
      CHECK(freetpu_gemm_matmul_f32_w8a16_tile(ctx, a_f32.data(), b_i8.data(), sb_n.data(),
                                               kK, kN, c_f32.data(), &w2) == FREETPU_OK);
      CHECK((w2.flags & FREETPU_STAT_FLAG_CACHE_HIT) != 0u &&
            fake_calls("thrLoadSqContainer") == loads_after_w8);

      freetpu_context_destroy(ctx);
    }
    ::unlink(interp_path.c_str());
    CHECK(fake_live() == 0 && fake_violations() == 0);
  }

  // P1 lifetime regression tests:
  // (a) Uncertain execution failure (invoke / wait) quarantines graph & buffers
  //     until teardown, blocks reuse/overwrite, and forces fresh pipeline buffers.
  // (b) Pre-execution failure (prepare) does NOT taint graph or buffers.
  // (c) Refused thrUnregisterBuffer retains NO_POOL backing fd and ext token for retry.
  {
    std::string interp_path = "/tmp/freetpu_sb_test_p1_" + std::to_string(::getpid()) + ".bin";
    {
      std::vector<uint8_t> dummy_interp(65536u, 0x13u);
      std::FILE* fp = std::fopen(interp_path.c_str(), "wb");
      CHECK(fp != nullptr);
      if (fp) {
        CHECK(std::fwrite(dummy_interp.data(), 1u, dummy_interp.size(), fp) == dummy_interp.size());
        std::fclose(fp);
      }
    }
    ScopedEnv env_t("FREETPU_TRANSPORT", "southbound");
    ScopedEnv env_l("FREETPU_SOUTHBOUND_LIB", g_library);
    ScopedEnv env_tgt("FREETPU_TARGET", "malibu");
    ScopedEnv env_p("FREETPU_PERF_MODE", nullptr);

    // (a) + (b): pre-execution prepare failure vs uncertain invoke/wait failure
    for (const char* fail_fn : {"thrInvocationContextInvokeOnce", "thrInvocationContextWait"}) {
      fake_reset("0.21.0", "");
      freetpu_config_t cfg = freetpu_config_default();
      cfg.mock_mode = 0;
      freetpu_context_t* ctx = nullptr;
      CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK && ctx != nullptr);
      if (!ctx) continue;

      freetpu_graph_t* g = nullptr;
      freetpu_buffer_t *in_b = nullptr, *out_b = nullptr;
      CHECK(freetpu_graph_register_dgc0(ctx, static_dgc0.data(), static_dgc0.size(), 0u, &g) ==
            FREETPU_OK);
      CHECK(freetpu_buffer_alloc(ctx, 16u, FREETPU_BUF_BIDIRECTIONAL, &in_b) == FREETPU_OK);
      CHECK(freetpu_buffer_alloc(ctx, 16u, FREETPU_BUF_BIDIRECTIONAL, &out_b) == FREETPU_OK);
      const std::vector<uint8_t> payload(16u, 0x11u);
      CHECK(freetpu_buffer_write(in_b, payload.data(), payload.size(), 0u) == FREETPU_OK);

      // First verify pre-execution prepare failure does NOT taint graph or buffers.
      fake_reset("0.21.0", "thrInvocationContextPrepareForInvoke");
      freetpu_invoke_stats_t st_prep{};
      CHECK(freetpu_graph_invoke(g, &in_b, 1u, &out_b, 1u, &st_prep) == FREETPU_ERR_DEVICE);
      CHECK(!in_b->slab.southbound_tainted && !out_b->slab.southbound_tainted &&
            !g->entry->southbound_tainted);
      fake_reset("0.21.0", "");
      CHECK(freetpu_buffer_write(in_b, payload.data(), payload.size(), 0u) == FREETPU_OK);
      CHECK(freetpu_graph_invoke(g, &in_b, 1u, &out_b, 1u, &st_prep) == FREETPU_OK);

      // Now inject uncertain execution failure (invoke or wait).
      const int in_fd = in_b->slab.dmabuf_fd;
      const int out_fd = out_b->slab.dmabuf_fd;
      fake_reset("0.21.0", fail_fn);
      CHECK(freetpu_graph_invoke(g, &in_b, 1u, &out_b, 1u, &st_prep) == FREETPU_ERR_DEVICE);
      CHECK(in_b->slab.southbound_tainted && out_b->slab.southbound_tainted &&
            g->entry->southbound_tainted);

      // Clear failure: tainted buffers & graph must still be rejected!
      fake_reset("0.21.0", "");
      CHECK(freetpu_buffer_write(in_b, payload.data(), payload.size(), 0u) == FREETPU_ERR_DEVICE);
      CHECK(freetpu_graph_invoke(g, &in_b, 1u, &out_b, 1u, &st_prep) == FREETPU_ERR_DEVICE);

      freetpu_buffer_t *fresh_in = nullptr, *fresh_out = nullptr;
      CHECK(freetpu_buffer_alloc(ctx, 16u, FREETPU_BUF_BIDIRECTIONAL, &fresh_in) == FREETPU_OK);
      CHECK(freetpu_buffer_alloc(ctx, 16u, FREETPU_BUF_BIDIRECTIONAL, &fresh_out) == FREETPU_OK);
      CHECK(freetpu_graph_invoke(g, &fresh_in, 1u, &fresh_out, 1u, &st_prep) == FREETPU_ERR_DEVICE);

      // Even after caller frees tainted buffers & graph, backing fds remain open until close.
      freetpu_buffer_free(in_b);
      freetpu_buffer_free(out_b);
      freetpu_graph_release(g);
      CHECK(::fcntl(in_fd, F_GETFD) != -1 && ::fcntl(out_fd, F_GETFD) != -1);

      // High-level W8A16 matmul retry after uncertain wait failure must use fresh pipeline buffers.
      CHECK(freetpu_gemm_register_builtin_emitter(ctx, interp_path.c_str()) == FREETPU_OK);
      constexpr uint32_t kK = 512u, kN = 512u;
      std::vector<float> a_f32(kK, 0.25f), sb_n(kN, 1.0f / 256.0f), c_f32(kN, 0.0f);
      std::vector<int8_t> b_i8(static_cast<size_t>(kN) * kK, 1);
      fake_reset("0.21.0", fail_fn);
      freetpu_invoke_stats_t ws{};
      CHECK(freetpu_gemm_matmul_f32_w8a16_tile(ctx, a_f32.data(), b_i8.data(), sb_n.data(),
                                               kK, kN, c_f32.data(), &ws) == FREETPU_ERR_DEVICE);
      freetpu_buffer* tainted_pipe_in = ctx->gemm_in_bufs_4k[0];
      freetpu_buffer* tainted_pipe_out = ctx->gemm_out_bufs_4k[0];
      CHECK(tainted_pipe_in != nullptr && tainted_pipe_in->slab.southbound_tainted);
      CHECK(tainted_pipe_out != nullptr && tainted_pipe_out->slab.southbound_tainted);

      fake_reset("0.21.0", "");
      CHECK(freetpu_gemm_matmul_f32_w8a16_tile(ctx, a_f32.data(), b_i8.data(), sb_n.data(),
                                               kK, kN, c_f32.data(), &ws) == FREETPU_OK);
      CHECK(ctx->gemm_in_bufs_4k[0] != tainted_pipe_in &&
            ctx->gemm_out_bufs_4k[0] != tainted_pipe_out);

      freetpu_buffer_free(fresh_in);
      freetpu_buffer_free(fresh_out);
      freetpu_context_destroy(ctx);
      CHECK(fake_live() == 0 && fake_violations() == 0);
    }

    // (c) Refused thrUnregisterBuffer keeps NO_POOL backing fd & external map token intact for retry.
    {
      fake_reset("0.21.0", "");
      freetpu_config_t cfg = freetpu_config_default();
      cfg.mock_mode = 0;
      freetpu_context_t* ctx = nullptr;
      CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK && ctx != nullptr);
      if (ctx) {
        freetpu_buffer_t* np_buf = nullptr;
        CHECK(freetpu_buffer_alloc(ctx, 4096u, FREETPU_BUF_BIDIRECTIONAL | FREETPU_BUF_NO_POOL,
                                   &np_buf) == FREETPU_OK);
        const int np_fd = np_buf->slab.dmabuf_fd;
        File ext_f;
        uint64_t ext_tok = 0u;
        CHECK(freetpu_dmabuf_map(ctx, ext_f.fd(), 0u, 4096u, FREETPU_BUF_BIDIRECTIONAL, &ext_tok) ==
              FREETPU_OK);

        // Inject unregister failure: freeing NO_POOL buffer must keep fd open & deferred,
        // and freetpu_dmabuf_unmap must fail while keeping ext_tok retryable.
        fake_reset("0.21.0", "thrUnregisterBuffer");
        freetpu_buffer_free(np_buf);
        CHECK(::fcntl(np_fd, F_GETFD) != -1);
        CHECK(freetpu_dmabuf_unmap(ctx, ext_tok) == FREETPU_ERR_DEVICE);

        // Clear failure: retry deferred slabs and retry external unmap — both must succeed!
        fake_reset("0.21.0", "");
        ob::southbound_retry_deferred_slabs(ctx);
        CHECK(::fcntl(np_fd, F_GETFD) == -1);
        CHECK(freetpu_dmabuf_unmap(ctx, ext_tok) == FREETPU_OK);
        CHECK(freetpu_dmabuf_unmap(ctx, ext_tok) == FREETPU_ERR_NOT_FOUND);

        freetpu_context_destroy(ctx);
      }
      CHECK(fake_live() == 0 && fake_violations() == 0);
    }

    ::unlink(interp_path.c_str());
  }

  // Perf mode 0..5 mapping (including explicit 0, env override, and graceful skip on <0.18 / no_annotate).
  {
    ScopedEnv env_t("FREETPU_TRANSPORT", "southbound");
    ScopedEnv env_l("FREETPU_SOUTHBOUND_LIB", g_library);
    {
      fake_reset("0.21.0", "");
      ScopedEnv env_p("FREETPU_PERF_MODE", nullptr);
      freetpu_config_t cfg = freetpu_config_default();
      cfg.perf_mode = 0u;
      freetpu_context_t* ctx = nullptr;
      CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
      freetpu_graph_t* g = nullptr;
      CHECK(freetpu_graph_register_dgc0(ctx, static_dgc0.data(), static_dgc0.size(), 0u, &g) ==
            FREETPU_OK);
      CHECK(std::string(fake_mode()) == "0" && ob::context_southbound_perf_mode_applied(ctx));
      freetpu_graph_release(g);
      freetpu_context_destroy(ctx);
    }
    {
      fake_reset("0.21.0", "");
      ScopedEnv env_p("FREETPU_PERF_MODE", "3");
      freetpu_config_t cfg = freetpu_config_default();
      freetpu_context_t* ctx = nullptr;
      CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
      freetpu_graph_t* g = nullptr;
      CHECK(freetpu_graph_register_dgc0(ctx, static_dgc0.data(), static_dgc0.size(), 0u, &g) ==
            FREETPU_OK);
      CHECK(std::string(fake_mode()) == "3" && ob::context_southbound_perf_mode_applied(ctx));
      freetpu_graph_release(g);
      freetpu_context_destroy(ctx);
    }
    {
      fake_reset("0.17.0", "");
      ScopedEnv env_p("FREETPU_PERF_MODE", "5");
      freetpu_config_t cfg = freetpu_config_default();
      freetpu_context_t* ctx = nullptr;
      CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
      freetpu_graph_t* g = nullptr;
      CHECK(freetpu_graph_register_dgc0(ctx, static_dgc0.data(), static_dgc0.size(), 0u, &g) ==
            FREETPU_OK);
      CHECK(std::string(fake_mode()) == "<none>" && !ob::context_southbound_perf_mode_applied(ctx));
      freetpu_graph_release(g);
      freetpu_context_destroy(ctx);
    }
    {
      ScopedEnv env_no_ann("FREETPU_SOUTHBOUND_LIB", g_library_without_annotate);
      ScopedEnv env_p("FREETPU_PERF_MODE", "5");
      freetpu_config_t cfg = freetpu_config_default();
      freetpu_context_t* ctx = nullptr;
      CHECK(freetpu_context_create(&cfg, &ctx) == FREETPU_OK);
      freetpu_graph_t* g = nullptr;
      CHECK(freetpu_graph_register_dgc0(ctx, static_dgc0.data(), static_dgc0.size(), 0u, &g) ==
            FREETPU_OK);
      CHECK(!ob::context_southbound_perf_mode_applied(ctx));
      freetpu_graph_release(g);
      freetpu_context_destroy(ctx);
    }
    CHECK(fake_live() == 0 && fake_violations() == 0);
  }
#endif
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s <fake library> <fake library without annotate>\n", argv[0]);
    return 2;
  }
  g_library = argv[1];
  g_library_without_annotate = argv[2];
  void* fake = ::dlopen(g_library, RTLD_NOW | RTLD_LOCAL);
  if (!fake || !find(fake, "fake_reset", &fake_reset) ||
      !find(fake, "fake_dedup", &fake_dedup) ||
      !find(fake, "fake_violations", &fake_violations) || !find(fake, "fake_live", &fake_live) ||
      !find(fake, "fake_calls", &fake_calls) || !find(fake, "fake_function", &fake_function) ||
      !find(fake, "fake_mode", &fake_mode)) {
    std::fprintf(stderr, "cannot load the fake library %s\n", g_library);
    return 2;
  }
  test_open_errors();
  for (const int dedup : {0, 1}) {
    fake_dedup(dedup);
    test_versions();
    test_run();
    test_service_failures();
    test_release_failures();
    test_guards();
    test_shared_container();
    test_threads();
    test_container_builder_and_inspect();
    test_container_builder_guards();
    test_context_wiring();
  }
  if (g_fails != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_fails);
    return 1;
  }
  std::printf("freetpu_southbound_test: ok\n");
  return 0;
}
