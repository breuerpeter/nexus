#include "nexus_policy/safety_guard.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace nexus_policy {
namespace {
constexpr double kEps = 1e-9, kRadToDeg = 180.0 / 3.14159265358979323846;
template <typename A> bool finite_all(const A& a) noexcept { for (auto v : a) { if (!std::isfinite(v)) return false; } return true; }
void check_rates(double w, double ttw, double h) {
  const double fmax = static_cast<double>(std::numeric_limits<float>::max());
  if (!std::isfinite(w) || w <= 0.0 || w > fmax || static_cast<float>(w) <= 0.0f || !std::isfinite(ttw) || ttw <= 1.0 || !std::isfinite(h) || h <= 0.0 || h >= 1.0)
    throw std::invalid_argument("invalid CTBR rate scaling parameters");
}
void check_cfg(const SafetyConfig& c) {
  if (!finite_all(c.min_xyz) || !finite_all(c.max_xyz)) throw std::invalid_argument("non-finite fence");
  for (std::size_t i = 0; i < 3; ++i) { if (c.min_xyz[i] >= c.max_xyz[i]) throw std::invalid_argument("min_xyz >= max_xyz"); }
  if (!std::isfinite(c.max_tilt_deg) || c.max_tilt_deg <= 0.0 || c.max_tilt_deg >= 180.0 || !std::isfinite(c.max_speed_m_s) ||
      c.max_speed_m_s <= 0.0 || !std::isfinite(c.max_braking_accel_m_s2) || c.max_braking_accel_m_s2 <= 0.0 ||
      !std::isfinite(c.watchdog_timeout_s) || c.watchdog_timeout_s <= 0.0 || !std::isfinite(c.action_clip) ||
      c.action_clip <= 0.0 || c.action_clip > 1.0 || !std::isfinite(c.max_rate_slew_rad_s2) || c.max_rate_slew_rad_s2 < 0.0 ||
      !std::isfinite(c.max_thrust_slew_per_s) || c.max_thrust_slew_per_s < 0.0) throw std::invalid_argument("invalid SafetyConfig");
  check_rates(c.omega_max, c.thrust_to_weight, c.hover_thrust);
}
}  // namespace
const char* breach_reason_name(BreachReason r) noexcept {
  static constexpr const char* kN[] = {"none", "non_finite", "invalid_attitude", "watchdog_timeout", "geofence", "stopping_path_veto", "max_tilt", "max_speed", "policy_failure"};
  return static_cast<std::size_t>(r) < 9 ? kN[static_cast<std::size_t>(r)] : "unknown";
}
std::vector<float> build_ctbr_observation(const StateEstimate& e, const Vec3& goal_w, const Action4* prev) {
  if (!finite_all(e.position) || !finite_all(e.quat_xyzw) || !finite_all(e.lin_vel_w) ||
      !finite_all(e.ang_vel_w) || !finite_all(goal_w) || (prev && !finite_all(*prev)))
    throw std::invalid_argument("observation inputs must be finite");
  const float qx = static_cast<float>(e.quat_xyzw[0]), qy = static_cast<float>(e.quat_xyzw[1]),
              qz = static_cast<float>(e.quat_xyzw[2]), qw = static_cast<float>(e.quat_xyzw[3]);
  const float qn = std::max(std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw), 1e-12f);
  const float x = qx / qn, y = qy / qn, z = qz / qn, w = qw / qn;
  const float rt[3][3] = {{1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y + z * w), 2.0f * (x * z - y * w)},
                          {2.0f * (x * y - z * w), 1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z + x * w)},
                          {2.0f * (x * z + y * w), 2.0f * (y * z - x * w), 1.0f - 2.0f * (x * x + y * y)}};
  auto rot = [&rt](float a, float b, float c, float* d) { for (int r = 0; r < 3; ++r) { d[r] = rt[r][0] * a + rt[r][1] * b + rt[r][2] * c; } };
  std::vector<float> obs(prev ? kPolicyObsDim : kObsDim, 0.0f);
  rot(static_cast<float>(e.lin_vel_w[0]), static_cast<float>(e.lin_vel_w[1]), static_cast<float>(e.lin_vel_w[2]), &obs[0]);
  rot(static_cast<float>(e.ang_vel_w[0]), static_cast<float>(e.ang_vel_w[1]), static_cast<float>(e.ang_vel_w[2]), &obs[3]);
  rot(0.0f, 0.0f, -1.0f, &obs[6]);
  rot(static_cast<float>(goal_w[0]) - static_cast<float>(e.position[0]), static_cast<float>(goal_w[1]) - static_cast<float>(e.position[1]),
      static_cast<float>(goal_w[2]) - static_cast<float>(e.position[2]), &obs[9]);
  if (prev) std::copy(prev->begin(), prev->end(), obs.begin() + kObsDim);
  return obs;
}
CtbrCommand ctbr_to_px4_rates(const Action4& a, double omega_max, double ttw, double hover) {
  check_rates(omega_max, ttw, hover);
  if (!finite_all(a)) throw std::invalid_argument("CTBR action must be finite");
  auto c1 = [](float v) { return std::clamp(static_cast<double>(v), -1.0, 1.0); };
  return {c1(a[1]) * omega_max, c1(a[2]) * omega_max, c1(a[3]) * omega_max, std::clamp(((c1(a[0]) + 1.0) * 0.5) * ttw * hover, 0.0, 1.0)};
}
PositionGuard::PositionGuard(const SafetyConfig& cfg) : cfg_(cfg) { check_cfg(cfg_); }
void PositionGuard::reset() noexcept {
  breached_ = has_est_ = has_now_ = has_cmd_ = false; breach_reason_ = BreachReason::None;
  detail_.clear(); slew_clamps_ = 0; last_est_t_ = last_adv_t_ = first_now_ = last_now_ = last_cmd_t_ = 0.0; last_cmd_ = {};
}
SafetyVerdict PositionGuard::latch_fault(BreachReason r, std::string d) {
  if (!breached_) { breached_ = true; breach_reason_ = r; detail_ = std::move(d); } return latched();
}
SafetyVerdict PositionGuard::check_watchdog(double now_s) {
  if (breached_) return latched();
  if (!std::isfinite(now_s)) return latch_fault(BreachReason::NonFinite, "non-finite clock");
  if (has_now_ && now_s + kEps < last_now_) return latch_fault(BreachReason::WatchdogTimeout, "clock moved backwards");
  if (!has_est_ && has_now_ && now_s - first_now_ > cfg_.watchdog_timeout_s + kEps)
    return latch_fault(BreachReason::WatchdogTimeout, "startup observation watchdog exceeded");
  if (has_est_ && std::max(now_s - last_est_t_, now_s - last_adv_t_) > cfg_.watchdog_timeout_s + kEps)
    return latch_fault(BreachReason::WatchdogTimeout, "observation watchdog exceeded");
  if (!has_now_) first_now_ = now_s;
  has_now_ = true; last_now_ = now_s; return {true, false, false, BreachReason::None, {}, {}, ""};
}
SafetyVerdict PositionGuard::check_position(const Vec3& pos, const Vec3& vel) {
  if (breached_) return latched();
  if (!finite_all(pos) || !finite_all(vel)) return latch_fault(BreachReason::NonFinite, "non-finite position or velocity");
  const double spd = std::hypot(vel[0], vel[1], vel[2]), sc = spd / (2.0 * cfg_.max_braking_accel_m_s2);
  for (std::size_t i = 0; i < 3; ++i) {
    if (pos[i] < cfg_.min_xyz[i] || pos[i] > cfg_.max_xyz[i]) return latch_fault(BreachReason::Geofence, "position outside fence");
    const double sp = pos[i] + vel[i] * sc;
    if (spd > kEps && (sp < cfg_.min_xyz[i] || sp > cfg_.max_xyz[i])) return latch_fault(BreachReason::StoppingPathVeto, "stopping path breaches fence");
  }
  return spd > cfg_.max_speed_m_s ? latch_fault(BreachReason::MaxSpeed, "speed exceeded limit") : SafetyVerdict{true, false, false, BreachReason::None, {}, {}, ""};
}
SafetyVerdict PositionGuard::check_attitude(const QuatXYZW& q, const Vec3& ang_vel) {
  if (breached_) return latched();
  if (!finite_all(q) || !finite_all(ang_vel)) return latch_fault(BreachReason::NonFinite, "non-finite attitude");
  const double qn = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (qn <= 1e-6) return latch_fault(BreachReason::InvalidAttitude, "zero-norm quaternion");
  const double qx = q[0] / qn, qy = q[1] / qn;
  return std::acos(std::clamp(2.0 * (qx * qx + qy * qy) - 1.0, -1.0, 1.0)) * kRadToDeg > cfg_.max_tilt_deg
             ? latch_fault(BreachReason::MaxTilt, "tilt exceeded limit")
             : SafetyVerdict{true, false, false, BreachReason::None, {}, {}, ""};
}
SafetyVerdict PositionGuard::check_state(const StateEstimate& e, double now_s) {
  if (breached_) return latched();
  if (!std::isfinite(now_s) || !std::isfinite(e.time_s) || !finite_all(e.position) || !finite_all(e.quat_xyzw) || !finite_all(e.lin_vel_w) || !finite_all(e.ang_vel_w))
    return latch_fault(BreachReason::NonFinite, "non-finite state or clock");
  if (const auto wd = check_watchdog(now_s); !wd.safe) return wd;
  const double qn = std::sqrt(e.quat_xyzw[0] * e.quat_xyzw[0] + e.quat_xyzw[1] * e.quat_xyzw[1] + e.quat_xyzw[2] * e.quat_xyzw[2] + e.quat_xyzw[3] * e.quat_xyzw[3]);
  if (qn <= 1e-6) return latch_fault(BreachReason::InvalidAttitude, "zero-norm quaternion");
  if (std::abs(now_s - e.time_s) > cfg_.watchdog_timeout_s + kEps) return latch_fault(BreachReason::WatchdogTimeout, "stale or future estimate");
  if (!has_est_ || e.time_s > last_est_t_) { has_est_ = true; last_est_t_ = e.time_s; last_adv_t_ = now_s; }
  else if (e.time_s + kEps < last_est_t_) return latch_fault(BreachReason::WatchdogTimeout, "non-monotonic estimate");
  else if (now_s - last_adv_t_ > cfg_.watchdog_timeout_s + kEps) return latch_fault(BreachReason::WatchdogTimeout, "stalled estimate");
  has_now_ = true; last_now_ = now_s;
  const double spd = std::hypot(e.lin_vel_w[0], e.lin_vel_w[1], e.lin_vel_w[2]), sc = spd / (2.0 * cfg_.max_braking_accel_m_s2);
  for (std::size_t i = 0; i < 3; ++i) {
    if (e.position[i] < cfg_.min_xyz[i] || e.position[i] > cfg_.max_xyz[i]) return latch_fault(BreachReason::Geofence, "position outside fence");
    const double sp = e.position[i] + e.lin_vel_w[i] * sc;
    if (spd > kEps && (sp < cfg_.min_xyz[i] || sp > cfg_.max_xyz[i])) return latch_fault(BreachReason::StoppingPathVeto, "stopping path breaches fence");
  }
  if (const auto av = check_attitude(e.quat_xyzw, e.ang_vel_w); !av.safe) return av;
  return spd > cfg_.max_speed_m_s ? latch_fault(BreachReason::MaxSpeed, "speed exceeded limit") : SafetyVerdict{true, false, false, BreachReason::None, {}, {}, ""};
}
void PositionGuard::commit_command(const CtbrCommand& cmd, double now_s, bool slew_clamped) noexcept {
  has_cmd_ = true; last_cmd_ = cmd; last_cmd_t_ = now_s; if (slew_clamped) ++slew_clamps_;
}
SafetyVerdict PositionGuard::filter_action(const Action4& raw, double now_s, bool commit) {
  if (breached_) return latched();
  if (!std::isfinite(now_s) || !finite_all(raw)) return latch_fault(BreachReason::NonFinite, "non-finite action");
  if (!has_est_) return latch_fault(BreachReason::WatchdogTimeout, "no validated estimate");
  if (const auto wd = check_watchdog(now_s); !wd.safe) return wd;
  has_now_ = true; last_now_ = now_s; Action4 clipped{};
  for (std::size_t i = 0; i < kActionDim; ++i) { clipped[i] = static_cast<float>(std::clamp(static_cast<double>(raw[i]), -cfg_.action_clip, cfg_.action_clip)); }
  const CtbrCommand prop = ctbr_to_px4_rates(clipped, cfg_.omega_max, cfg_.thrust_to_weight, cfg_.hover_thrust); CtbrCommand safe = prop;
  bool clamped = false;
  if (has_cmd_) {
    const double dt = std::max(0.0, now_s - last_cmd_t_), rl = cfg_.max_rate_slew_rad_s2 * dt, tl = cfg_.max_thrust_slew_per_s * dt;
    auto cl = [](double v, double p, double l, bool en) { return en ? std::clamp(v, p - l, p + l) : v; };
    const bool er = cfg_.max_rate_slew_rad_s2 > 0.0, et = cfg_.max_thrust_slew_per_s > 0.0;
    safe = {cl(safe.roll_rate, last_cmd_.roll_rate, rl, er), cl(safe.pitch_rate, last_cmd_.pitch_rate, rl, er),
            cl(safe.yaw_rate, last_cmd_.yaw_rate, rl, er), std::clamp(cl(safe.thrust, last_cmd_.thrust, tl, et), 0.0, 1.0)};
    if (safe.roll_rate != prop.roll_rate || safe.pitch_rate != prop.pitch_rate || safe.yaw_rate != prop.yaw_rate || safe.thrust != prop.thrust) {
      clamped = true; auto ca = [c = cfg_.action_clip](double v) { return static_cast<float>(std::clamp(v, -c, c)); };
      if (safe.thrust != prop.thrust) { clipped[0] = ca(2.0 * safe.thrust / (cfg_.thrust_to_weight * cfg_.hover_thrust) - 1.0); }
      if (safe.roll_rate != prop.roll_rate) { clipped[1] = ca(safe.roll_rate / cfg_.omega_max); }
      if (safe.pitch_rate != prop.pitch_rate) { clipped[2] = ca(safe.pitch_rate / cfg_.omega_max); }
      if (safe.yaw_rate != prop.yaw_rate) { clipped[3] = ca(safe.yaw_rate / cfg_.omega_max); }
    }
  }
  if (commit) commit_command(safe, now_s, clamped);
  return {true, false, clamped, BreachReason::None, safe, clipped, ""};
}
SafetyVerdict PositionGuard::evaluate(const StateEstimate& e, const Action4& raw, double now_s) { const auto sv = check_state(e, now_s); return sv.safe ? filter_action(raw, now_s) : sv; }
}  // namespace nexus_policy
