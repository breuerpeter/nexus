#pragma once
#include <cstddef>
#include <memory>
#include <string>
#include "nexus_policy/safety_guard.hpp"

namespace nexus_policy {
class OnnxPolicy {
 public:
  explicit OnnxPolicy(const std::string& model_path);
  ~OnnxPolicy();
  OnnxPolicy(const OnnxPolicy&) = delete;
  OnnxPolicy& operator=(const OnnxPolicy&) = delete;
  OnnxPolicy(OnnxPolicy&&) noexcept;
  OnnxPolicy& operator=(OnnxPolicy&&) noexcept;
  std::size_t obs_dim() const noexcept { return obs_dim_; }
  bool include_prev_action() const noexcept { return obs_dim_ == kPolicyObsDim; }
  bool infer(const float* obs, std::size_t obs_len, Action4& out_action) noexcept;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::size_t obs_dim_ = 0;
};
}  // namespace nexus_policy
