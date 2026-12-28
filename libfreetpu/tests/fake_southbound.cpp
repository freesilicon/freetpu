// Stand-in for the phone's libedgetpu_litert.so, so that the SouthBound
// transport can be tested without hardware. It enforces the call rules written
// in Google's public sb_api.h and counts every violation. Its "program" adds 1
// to each byte of input 0 and writes the result to output 0.

#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>

struct ThrContext {
  int graphs = 0;
  int containers = 0;
  int buffers = 0;
  bool tachyon = false;
};
struct ThrGraph {
  ThrContext* context = nullptr;
  std::set<std::string> edges;
  std::vector<std::string> inputs, outputs, input_edges, output_edges;
  bool node = false, frozen = false;
  uint64_t container = 0;
  bool assigned = false;
};
struct ThrInvocationContext {
  ThrGraph* graph = nullptr;
  std::map<std::string, uint64_t> attached;
  bool prepared = false, running = false;
};

namespace {

struct Container { ThrContext* context; const uint8_t* data; size_t size; uint64_t sum; };
struct Buffer { ThrContext* context; int fd; size_t offset, size; int attached; };

std::map<uint64_t, Container> g_containers;
std::map<uint64_t, Buffer> g_buffers;
uint64_t g_next_container = 0, g_next_buffer = 0;  // 0 is a valid handle
std::map<std::string, int> g_calls;
std::string g_version = "0.21.0", g_fail, g_function = "<none>", g_mode = "<none>";
int g_violations = 0, g_live = 0;
bool g_dedup = false;
std::atomic<int> g_inside{0};

// Counts the call, notices overlapping calls, and applies an injected failure.
struct Call {
  explicit Call(const char* name)
      : failing(("," + g_fail + ",").find("," + std::string(name) + ",") != std::string::npos) {
    if (g_inside.fetch_add(1) != 0) ++g_violations;
    ++g_calls[name];
  }
  ~Call() { g_inside.fetch_sub(1); }
  bool failing;
};

int rule(bool ok) {
  if (!ok) ++g_violations;
  return ok ? 0 : -1;
}

uint64_t checksum(const uint8_t* data, size_t size) {
  uint64_t sum = 1469598103934665603ull;
  for (size_t i = 0; i < size; ++i) sum = (sum ^ data[i]) * 1099511628211ull;
  return sum;
}

bool intact(uint64_t handle) {
  const auto it = g_containers.find(handle);
  return it != g_containers.end() && checksum(it->second.data, it->second.size) == it->second.sum;
}

}  // namespace

#define ENTER(name) Call call(name); if (call.failing) return -1
#define ENTER_PTR(name) Call call(name); if (call.failing) return nullptr

extern "C" {

// fail: names of the calls that fail, separated by commas.
void fake_reset(const char* version, const char* fail) {
  g_version = version;
  g_fail = fail;
  g_calls.clear();
  g_function = g_mode = "<none>";
  g_violations = 0;
}
// on: identical bytes get the handle they already have in this context, and one unload ends it for
// everybody. Seen with the 0.21.0 service, but not with every container.
void fake_dedup(int on) { g_dedup = on != 0; }
int fake_violations() { return g_violations; }
int fake_live() { return g_live + static_cast<int>(g_containers.size() + g_buffers.size()); }
int fake_calls(const char* name) { return g_calls[name]; }
const char* fake_function() { return g_function.c_str(); }
const char* fake_mode() { return g_mode.c_str(); }

const char* thrGetVendorApiVersion() { return g_version.c_str(); }
int thrInitialize() { ENTER("thrInitialize"); return 0; }

ThrContext* thrContextCreate() { ENTER_PTR("thrContextCreate"); ++g_live; return new ThrContext; }
int thrContextDelete(ThrContext* c) {
  ENTER("thrContextDelete");
  const int status = rule(c->graphs == 0 && c->containers == 0 && c->buffers == 0);
  --g_live;
  delete c;
  return status;
}
int thrVendorSetSystemAttributeStr(ThrContext* c, const char* key, const char* value) {
  ENTER("thrVendorSetSystemAttributeStr");
  c->tachyon = !std::strcmp(key, "edgetpu_use_tpu_tachyon") && !std::strcmp(value, "1");
  return rule(c->tachyon && c->containers == 0);
}

int thrLoadSqContainer(ThrContext* c, int type, const void* data, size_t size, uint64_t* handle) {
  ENTER("thrLoadSqContainer");
  if (rule(type == 2 && data && size && c->tachyon)) return -1;
  const auto* bytes = static_cast<const uint8_t*>(data);
  if (g_dedup) {
    for (const auto& [known, container] : g_containers) {
      if (container.context == c && container.size == size &&
          std::memcmp(container.data, bytes, size) == 0) {
        *handle = known;
        return 0;
      }
    }
  }
  *handle = g_next_container++;
  g_containers[*handle] = {c, bytes, size, checksum(bytes, size)};
  ++c->containers;
  return 0;
}
int thrUnloadSqContainer(ThrContext* c, uint64_t handle) {
  ENTER("thrUnloadSqContainer");
  if (rule(intact(handle))) return -1;  // bytes must stay valid until here
  g_containers.erase(handle);
  --c->containers;
  return 0;
}

ThrGraph* thrGraphCreate(ThrContext* c) {
  ENTER_PTR("thrGraphCreate");
  auto* g = new ThrGraph;
  g->context = c;
  ++c->graphs;
  ++g_live;
  return g;
}
int thrGraphDelete(ThrGraph* g) {
  ENTER("thrGraphDelete");
  const int status = rule(!g->frozen);
  --g->context->graphs;
  --g_live;
  delete g;
  return status;
}
int thrGraphAddEdge(ThrGraph* g, const char* edge, int type) {
  ENTER("thrGraphAddEdge");
  return rule(!g->frozen && type == 1 && g->edges.insert(edge).second);
}
int thrGraphAddSqNode(ThrGraph* g, const char*, int type) {
  ENTER("thrGraphAddSqNode");
  if (rule(!g->frozen && type == 2 && !g->node)) return -1;
  g->node = true;
  return 0;
}
int thrGraphConnectNodeInput(ThrGraph* g, const char*, const char* edge) {
  ENTER("thrGraphConnectNodeInput");
  g->inputs.push_back(edge);
  return rule(!g->frozen && g->node && g->edges.count(edge));
}
int thrGraphConnectNodeOutput(ThrGraph* g, const char*, const char* edge) {
  ENTER("thrGraphConnectNodeOutput");
  g->outputs.push_back(edge);
  return rule(!g->frozen && g->node && g->edges.count(edge));
}
int thrGraphSetInputEdge(ThrGraph* g, const char* edge) {
  ENTER("thrGraphSetInputEdge");
  g->input_edges.push_back(edge);
  return rule(!g->frozen && g->edges.count(edge));
}
int thrGraphSetOutputEdge(ThrGraph* g, const char* edge) {
  ENTER("thrGraphSetOutputEdge");
  g->output_edges.push_back(edge);
  return rule(!g->frozen && g->edges.count(edge));
}
int thrGraphAssignSq(ThrGraph* g, const char*, uint64_t container, const char* function) {
  ENTER("thrGraphAssignSq");
  g_function = function ? function : "<null>";
  g->container = container;
  g->assigned = true;
  return rule(!g->frozen && g->node && g_containers.count(container));
}
#ifndef FAKE_WITHOUT_ANNOTATE
int thrGraphAnnotateGraph(ThrGraph* g, const char* key, const char* value) {
  ENTER("thrGraphAnnotateGraph");
  if (!std::strcmp(key, "edgetpu_performance_mode")) g_mode = value;
  return rule(!g->frozen);
}
#endif

int thrRegisterBufferWithOffset(ThrContext* c, int type, void* buffer, size_t offset, size_t size,
                                uint64_t* handle) {
  ENTER("thrRegisterBufferWithOffset");
  if (rule(type == 3 && buffer && size)) return -1;
  *handle = g_next_buffer++;
  g_buffers[*handle] = {c, *static_cast<int*>(buffer), offset, size, 0};
  ++c->buffers;
  return 0;
}
int thrUnregisterBuffer(ThrContext* c, uint64_t handle) {
  ENTER("thrUnregisterBuffer");
  const auto it = g_buffers.find(handle);
  if (rule(it != g_buffers.end() && it->second.context == c && it->second.attached == 0)) return -1;
  g_buffers.erase(it);
  --c->buffers;
  return 0;
}

ThrInvocationContext* thrInvocationContextGet(ThrGraph* g, ThrContext*) {
  ENTER_PTR("thrInvocationContextGet");
  if (rule(g->assigned && intact(g->container) && g->inputs == g->input_edges &&
           g->outputs == g->output_edges)) return nullptr;
  g->frozen = true;
  ++g_live;
  auto* ic = new ThrInvocationContext;
  ic->graph = g;
  return ic;
}
int thrInvocationContextDelete(ThrGraph* g, ThrInvocationContext* ic) {
  ENTER("thrInvocationContextDelete");
  const int status = rule(ic->graph == g && ic->attached.empty() && !ic->running);
  g->frozen = false;
  --g_live;
  delete ic;
  return status;
}
int thrInvocationContextAttachBuffer(ThrInvocationContext* ic, ThrContext*, const char* edge,
                                     uint64_t handle) {
  ENTER("thrInvocationContextAttachBuffer");
  if (rule(ic->graph->edges.count(edge) && g_buffers.count(handle) && !ic->attached.count(edge) &&
           !ic->running)) return -1;
  ic->attached[edge] = handle;
  ++g_buffers[handle].attached;
  ic->prepared = false;
  return 0;
}
int thrInvocationContextDetachBuffer(ThrInvocationContext* ic, ThrContext*, const char* edge,
                                     uint64_t handle) {
  ENTER("thrInvocationContextDetachBuffer");
  const auto it = ic->attached.find(edge);
  if (rule(it != ic->attached.end() && it->second == handle && !ic->running)) return -1;
  ic->attached.erase(it);
  --g_buffers[handle].attached;
  ic->prepared = false;
  return 0;
}
int thrInvocationContextPrepareForInvoke(ThrInvocationContext* ic, bool fence) {
  ENTER("thrInvocationContextPrepareForInvoke");
  if (rule(!fence && ic->attached.size() == ic->graph->edges.size())) return -1;
  ic->prepared = true;
  return 0;
}
int thrInvocationContextInvokeOnce(ThrInvocationContext* ic) {
  ENTER("thrInvocationContextInvokeOnce");
  if (rule(ic->prepared && !ic->running && intact(ic->graph->container))) return -1;
  ic->running = true;
  std::this_thread::yield();  // gives an unserialized caller a chance to show
  if (ic->graph->inputs.empty()) return 0;
  const Buffer& in = g_buffers[ic->attached[ic->graph->inputs[0]]];
  const Buffer& out = g_buffers[ic->attached[ic->graph->outputs[0]]];
  std::vector<uint8_t> bytes(in.size < out.size ? in.size : out.size);
  const auto n = static_cast<ssize_t>(bytes.size());
  if (::pread(in.fd, bytes.data(), bytes.size(), static_cast<off_t>(in.offset)) != n) return -1;
  for (uint8_t& b : bytes) b = static_cast<uint8_t>(b + 1u);
  if (::pwrite(out.fd, bytes.data(), bytes.size(), static_cast<off_t>(out.offset)) != n) return -1;
  return 0;
}
int thrInvocationContextWait(ThrInvocationContext* ic) {
  ic->running = false;
  ENTER("thrInvocationContextWait");
  return 0;
}

}  // extern "C"
