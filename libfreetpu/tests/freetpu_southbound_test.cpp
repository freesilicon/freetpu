// Offline test of the SouthBound transport against fake_southbound.cpp.
// Usage: freetpu_southbound_test <fake library> <fake library without thrGraphAnnotateGraph>

#include "freetpu_southbound.h"

#include <dlfcn.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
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
  }
  if (g_fails != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_fails);
    return 1;
  }
  std::printf("freetpu_southbound_test: ok\n");
  return 0;
}
