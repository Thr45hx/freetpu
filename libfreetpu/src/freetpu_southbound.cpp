#include "freetpu_southbound.h"

#include <dlfcn.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <unordered_map>
#include <utility>

// Only the part of the SouthBound API that is used here, declared from
// Google's public sb_api.h.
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

// First SouthBound 0.x version with each feature (LiteRT, sb_api_features.h).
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

}  // namespace

struct SouthboundModel {
  std::vector<uint8_t>  container;
  ThrHandle             container_handle = 0u;
  bool                  container_loaded = false;
  ThrGraph*             graph = nullptr;
  ThrInvocationContext* invocation = nullptr;
  std::vector<Port>     ports;  // inputs, then outputs
  size_t                input_count = 0u;
  bool                  prepared = false;
};

struct SouthboundDevice::Impl {
  Api         api;
  ThrContext* context = nullptr;
  std::string version;
  int         major = -1;  // -1: the library does not say
  int         minor = -1;
  int         performance_mode = -1;
  bool        performance_mode_applied = false;
  std::string error;
  std::vector<std::unique_ptr<SouthboundModel>> models;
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
    if (model->container_loaded && api.unload_container(context, model->container_handle) != 0) {
      return false;
    }
    model->container_loaded = false;
    return true;
  }

  freetpu_status_t build(SouthboundModel* model, const std::string& function) {
    if (api.load_container(context, kContainerTypeMlModel, model->container.data(),
                           model->container.size(), &model->container_handle) != 0) {
      return service_fail("thrLoadSqContainer");
    }
    model->container_loaded = true;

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
        function.empty() || known_older_than(kMinorNamedFunctions) ? nullptr : function.c_str();
    if (api.assign(model->graph, kNode, model->container_handle, name) != 0) {
      return service_fail("thrGraphAssignSq");
    }

    // Only affects speed, so a refusal is not an error.
    performance_mode_applied = false;
    if (api.annotate_graph && performance_mode >= 0 && known_at_least(kMinorPerformanceMode)) {
      performance_mode_applied =
          api.annotate_graph(model->graph, "edgetpu_performance_mode",
                             std::to_string(performance_mode).c_str()) == 0;
    }

    model->invocation = api.invocation_get(model->graph, context);
    if (!model->invocation) return service_fail("thrInvocationContextGet");
    return FREETPU_OK;
  }

  // False for a model that is only kept because its release failed half-way.
  bool can_run(const SouthboundModel* model) const {
    return std::any_of(models.begin(), models.end(),
                       [model](const auto& m) { return m.get() == model && m->invocation; });
  }
};

bool southbound_library_path_ok(const char* ld_library_path) {
  if (!ld_library_path) return true;
  const char* vendor = std::strstr(ld_library_path, "/vendor/lib64");
  const char* system = std::strstr(ld_library_path, "/system/lib64");
  return !vendor || (system && system < vendor);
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
  // The library stays loaded for the life of the process: it may keep its own
  // threads after the context is gone.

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

  std::unique_ptr<SouthboundModel> model(new (std::nothrow) SouthboundModel);
  if (!model) return impl_->fail(FREETPU_ERR_NO_MEMORY, "out of memory");
  model->container = std::move(program.container);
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

  const freetpu_status_t status = impl_->build(model.get(), program.function);
  if (status != FREETPU_OK) {
    // The service may still read the container, so its bytes have to stay.
    if (!impl_->release(model.get())) impl_->models.push_back(std::move(model));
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
  if (!impl_->release(model)) {
    return impl_->fail(FREETPU_ERR_DEVICE, "the service failed to release a model");
  }
  impl_->models.erase(it);
  return FREETPU_OK;
}

freetpu_status_t SouthboundDevice::register_dmabuf(int fd, size_t offset, size_t size,
                                                   uint64_t* out_handle) {
  std::lock_guard<std::mutex> lock(service_mutex());
  if (fd < 0 || size == 0u || !out_handle) {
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
    return impl_->service_fail("thrInvocationContextInvokeOnce");
  }
  if (impl_->api.wait(model->invocation) != 0) {
    model->prepared = false;
    return impl_->service_fail("thrInvocationContextWait");
  }
  return FREETPU_OK;
}

const char* SouthboundDevice::service_version() const { return impl_->version.c_str(); }

bool SouthboundDevice::performance_mode_applied() const {
  std::lock_guard<std::mutex> lock(service_mutex());
  return impl_->performance_mode_applied;
}

std::string SouthboundDevice::last_error() const {
  std::lock_guard<std::mutex> lock(service_mutex());
  return impl_->error;
}

}  // namespace ob
