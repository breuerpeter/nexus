#include "nexus_policy/onnx_policy.hpp"
#include <onnxruntime_c_api.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace nexus_policy {
namespace {
void chk(const OrtApi* a, OrtStatus* st, const char* ctx) {
  if (!st) return;
  std::string msg = std::string(ctx) + ": " + a->GetErrorMessage(st); a->ReleaseStatus(st); throw std::runtime_error(msg);
}
bool ok_free(const OrtApi* a, OrtStatus* st) noexcept { if (!st) return true; a->ReleaseStatus(st); return false; }
struct Spec { ONNXTensorElementDataType dt = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED; std::vector<int64_t> dims; };
Spec read_spec(const OrtApi* a, OrtTypeInfo* ti, const char* lbl) {
  struct G { const OrtApi* a; OrtTypeInfo* p; ~G() { if (p) a->ReleaseTypeInfo(p); } } g{a, ti};
  const OrtTensorTypeAndShapeInfo* info = nullptr; Spec s; std::size_t rank = 0;
  chk(a, a->CastTypeInfoToTensorInfo(ti, &info), lbl);
  if (!info) throw std::runtime_error(std::string(lbl) + ": non-tensor");
  chk(a, a->GetTensorElementType(info, &s.dt), lbl); chk(a, a->GetDimensionsCount(info, &rank), lbl);
  s.dims.resize(rank); if (rank > 0) chk(a, a->GetDimensions(info, s.dims.data(), rank), lbl);
  return s;
}
std::string take_str(const OrtApi* a, OrtAllocator* al, char* raw) {
  struct G { const OrtApi* a; OrtAllocator* al; char* p; ~G() { if (p) ok_free(a, a->AllocatorFree(al, p)); } } g{a, al, raw};
  return raw ? std::string(raw) : std::string();
}
}  // namespace

struct OnnxPolicy::Impl {
  const OrtApi* api = nullptr; OrtEnv* env = nullptr; OrtSessionOptions* opts = nullptr;
  OrtSession* sess = nullptr; OrtMemoryInfo* mem = nullptr;
  std::string in_name, out_name; std::size_t in_rank = 2, obs_dim = kPolicyObsDim;
  ~Impl() {
    if (!api) return;
    if (mem) { api->ReleaseMemoryInfo(mem); } if (sess) { api->ReleaseSession(sess); }
    if (opts) { api->ReleaseSessionOptions(opts); } if (env) { api->ReleaseEnv(env); }
  }
  bool run(const float* obs, std::size_t len, Action4& out) noexcept {
    if (!obs || len != obs_dim) return false;
    for (std::size_t i = 0; i < len; ++i) { if (!std::isfinite(obs[i])) return false; }
    const std::array<int64_t, 2> sh = in_rank == 2 ? std::array<int64_t, 2>{1, static_cast<int64_t>(len)}
                                                   : std::array<int64_t, 2>{static_cast<int64_t>(len), 0};
    OrtValue *in_v = nullptr, *out_v = nullptr;
    if (!ok_free(api, api->CreateTensorWithDataAsOrtValue(mem, const_cast<float*>(obs), len * sizeof(float),
        sh.data(), in_rank, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_v)) || !in_v) return false;
    const char *in_n[1] = {in_name.c_str()}, *out_n[1] = {out_name.c_str()};
    const bool ran = ok_free(api, api->Run(sess, nullptr, in_n, &in_v, 1, out_n, 1, &out_v));
    api->ReleaseValue(in_v);
    if (!ran || !out_v) return false;
    bool ok = false; OrtTensorTypeAndShapeInfo* oi = nullptr;
    if (ok_free(api, api->GetTensorTypeAndShape(out_v, &oi)) && oi) {
      ONNXTensorElementDataType dt = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
      std::size_t rank = 0; std::array<int64_t, 2> od{0, 0}; float* data = nullptr;
      if (ok_free(api, api->GetTensorElementType(oi, &dt)) && dt == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
          ok_free(api, api->GetDimensionsCount(oi, &rank)) && (rank == 1 || rank == 2) &&
          ok_free(api, api->GetDimensions(oi, od.data(), rank)) &&
          ((rank == 1 && od[0] == 4) || (rank == 2 && od[0] == 1 && od[1] == 4)) &&
          ok_free(api, api->GetTensorMutableData(out_v, reinterpret_cast<void**>(&data))) && data) {
        ok = true;
        for (std::size_t i = 0; i < kActionDim; ++i) { if (!std::isfinite(data[i])) ok = false; out[i] = data[i]; }
      }
      api->ReleaseTensorTypeAndShapeInfo(oi);
    }
    api->ReleaseValue(out_v);
    return ok;
  }
};

OnnxPolicy::OnnxPolicy(const std::string& path) : impl_(std::make_unique<Impl>()) {
  const OrtApi* a = impl_->api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  if (!a) throw std::runtime_error("failed to acquire ONNX Runtime C API");
  chk(a, a->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "nexus_policy", &impl_->env), "CreateEnv");
  chk(a, a->CreateSessionOptions(&impl_->opts), "CreateSessionOptions");
  chk(a, a->SetIntraOpNumThreads(impl_->opts, 1), "SetThreads");
  chk(a, a->SetSessionGraphOptimizationLevel(impl_->opts, ORT_ENABLE_ALL), "SetGraphOpt");
  chk(a, a->CreateSession(impl_->env, path.c_str(), impl_->opts, &impl_->sess), "CreateSession");
  chk(a, a->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &impl_->mem), "CpuMemInfo");
  std::size_t ni = 0, no = 0; OrtAllocator* alloc = nullptr; char *ri = nullptr, *ro = nullptr; OrtTypeInfo *iti = nullptr, *oti = nullptr;
  chk(a, a->SessionGetInputCount(impl_->sess, &ni), "InCount"); chk(a, a->SessionGetOutputCount(impl_->sess, &no), "OutCount");
  if (ni != 1 || no != 1) throw std::runtime_error("ONNX policy must have 1 input and 1 output");
  chk(a, a->GetAllocatorWithDefaultOptions(&alloc), "Alloc");
  chk(a, a->SessionGetInputName(impl_->sess, 0, alloc, &ri), "InName"); impl_->in_name = take_str(a, alloc, ri);
  chk(a, a->SessionGetOutputName(impl_->sess, 0, alloc, &ro), "OutName"); impl_->out_name = take_str(a, alloc, ro);
  chk(a, a->SessionGetInputTypeInfo(impl_->sess, 0, &iti), "InInfo"); const Spec ins = read_spec(a, iti, "input");
  chk(a, a->SessionGetOutputTypeInfo(impl_->sess, 0, &oti), "OutInfo"); const Spec outs = read_spec(a, oti, "output");
  if (ins.dt != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || outs.dt != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      (ins.dims.size() != 1 && ins.dims.size() != 2) || (ins.dims.size() == 2 && ins.dims[0] > 0 && ins.dims[0] != 1) ||
      (!outs.dims.empty() && ((outs.dims.size() != 1 && outs.dims.size() != 2) ||
       (outs.dims.size() == 2 && outs.dims[0] > 0 && outs.dims[0] != 1) || (outs.dims.back() > 0 && outs.dims.back() != 4))))
    throw std::runtime_error("unsupported ONNX tensor type or shape");
  impl_->in_rank = ins.dims.size(); const int64_t feat = ins.dims.back();
  if (feat > 0 && feat != 12 && feat != 16) throw std::runtime_error("ONNX input width must be 12 or 16");
  for (std::size_t dim : (feat > 0 ? std::vector<std::size_t>{static_cast<std::size_t>(feat)} : std::vector<std::size_t>{kPolicyObsDim, kObsDim})) {
    impl_->obs_dim = dim; std::vector<float> probe(dim, 0.0f); Action4 out{};
    if (impl_->run(probe.data(), probe.size(), out)) { obs_dim_ = dim; return; }
  }
  throw std::runtime_error("ONNX policy failed 16-D / 12-D finite 4-D probe");
}
OnnxPolicy::~OnnxPolicy() = default;
OnnxPolicy::OnnxPolicy(OnnxPolicy&&) noexcept = default;
OnnxPolicy& OnnxPolicy::operator=(OnnxPolicy&&) noexcept = default;
bool OnnxPolicy::infer(const float* obs, std::size_t len, Action4& out) noexcept { return impl_ && impl_->run(obs, len, out); }
}  // namespace nexus_policy
