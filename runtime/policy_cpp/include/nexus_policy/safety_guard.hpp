#pragma once
#include <array>
#include <cstddef>
#include <string>
#include <vector>
namespace nexus_policy {
inline constexpr std::size_t kObsDim = 12, kPolicyObsDim = 16, kActionDim = 4;
inline constexpr double kDefaultOmegaMax = 6.0, kDefaultThrustToWeight = 1.9, kDefaultHoverThrust = 0.5, kDefaultWatchdogTimeoutS = 0.05;
using Vec3 = std::array<double, 3>; using QuatXYZW = std::array<double, 4>; using Action4 = std::array<float, kActionDim>;
struct StateEstimate {  // world FLU (Z-up) and body-FRD-to-world-FLU xyzw quaternion
  Vec3 position{0, 0, 0}, lin_vel_w{0, 0, 0}, ang_vel_w{0, 0, 0}; QuatXYZW quat_xyzw{1, 0, 0, 0}; double time_s = 0.0;
};
struct CtbrCommand { double roll_rate = 0.0, pitch_rate = 0.0, yaw_rate = 0.0, thrust = 0.0; };
struct SafetyConfig {
  Vec3 min_xyz{-10.0, -10.0, 0.2}, max_xyz{10.0, 10.0, 15.0};
  double max_tilt_deg = 45.0, max_speed_m_s = 10.0, max_braking_accel_m_s2 = 4.0, watchdog_timeout_s = kDefaultWatchdogTimeoutS;
  double omega_max = kDefaultOmegaMax, thrust_to_weight = kDefaultThrustToWeight, hover_thrust = kDefaultHoverThrust, action_clip = 1.0;
  double max_rate_slew_rad_s2 = 0.0, max_thrust_slew_per_s = 0.0;
};
enum class BreachReason { None, NonFinite, InvalidAttitude, WatchdogTimeout, Geofence, StoppingPathVeto, MaxTilt, MaxSpeed, PolicyFailure };
struct SafetyVerdict {
  bool safe = false, fallback_hold = true, slew_clamped = false; BreachReason reason = BreachReason::None;
  CtbrCommand command{}; Action4 applied_action{0, 0, 0, 0}; std::string detail;
};
const char* breach_reason_name(BreachReason reason) noexcept;
std::vector<float> build_ctbr_observation(const StateEstimate& est, const Vec3& goal_w, const Action4* prev = nullptr);
CtbrCommand ctbr_to_px4_rates(const Action4& action, double omega_max = kDefaultOmegaMax,
                              double thrust_to_weight = kDefaultThrustToWeight, double hover_thrust = kDefaultHoverThrust);
class PositionGuard {
 public:
  explicit PositionGuard(const SafetyConfig& config = SafetyConfig{});
  void reset() noexcept;
  bool breached() const noexcept { return breached_; }
  BreachReason breach_reason() const noexcept { return breach_reason_; }
  const std::string& breach_detail() const noexcept { return detail_; }
  std::size_t slew_clamps() const noexcept { return slew_clamps_; }
  const SafetyConfig& config() const noexcept { return cfg_; }
  SafetyVerdict latch_fault(BreachReason reason, std::string detail);
  SafetyVerdict check_watchdog(double now_s);
  SafetyVerdict check_position(const Vec3& pos, const Vec3& vel);
  SafetyVerdict check_attitude(const QuatXYZW& quat, const Vec3& ang_vel = {0, 0, 0});
  SafetyVerdict check_state(const StateEstimate& est, double now_s);
  SafetyVerdict filter_action(const Action4& raw_action, double now_s, bool commit = true);
  void commit_command(const CtbrCommand& cmd, double now_s, bool slew_clamped = false) noexcept;
  SafetyVerdict evaluate(const StateEstimate& est, const Action4& raw_action, double now_s);
 private:
  SafetyVerdict latched() const { return {false, true, false, breach_reason_, {}, {0, 0, 0, 0}, detail_}; }
  SafetyConfig cfg_;
  bool breached_ = false, has_est_ = false, has_now_ = false, has_cmd_ = false;
  BreachReason breach_reason_ = BreachReason::None; std::string detail_; std::size_t slew_clamps_ = 0;
  double last_est_t_ = 0.0, last_adv_t_ = 0.0, first_now_ = 0.0, last_now_ = 0.0, last_cmd_t_ = 0.0; CtbrCommand last_cmd_{};
};
}  // namespace nexus_policy
