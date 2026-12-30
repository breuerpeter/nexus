#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
#include "nexus_policy/mavlink2.hpp"
#include "nexus_policy/safety_guard.hpp"
#ifdef NEXUS_POLICY_WITH_ONNX
#include "nexus_policy/onnx_policy.hpp"
#endif

namespace {
using namespace nexus_policy;
int g_fail = 0;
void check(bool c, const char* m) { if (!c) { std::cerr << "FAIL: " << m << "\n"; ++g_fail; } }
bool near(double a, double b, double tol = 1e-4) { return std::abs(a - b) <= tol; }
StateEstimate hover(double t = 1.0) { return {{0, 0, 2.5}, {0, 0, 0}, {0, 0, 0}, {1, 0, 0, 0}, t}; }

void test_parity() {
  StateEstimate s{{1.0, -2.0, 3.0}, {1.5, 0.5, -0.25}, {0.1, -0.2, 0.3}, {1, 0, 0, 0}, 1.0};
  const auto o12 = build_ctbr_observation(s, {4.0, 2.0, 5.0});
  const float e12[12] = {1.5f, -0.5f, 0.25f, 0.1f, 0.2f, -0.3f, 0.0f, 0.0f, 1.0f, 3.0f, -4.0f, -2.0f};
  check(o12.size() == 12, "obs12 size");
  for (std::size_t i = 0; i < 12; ++i) { check(near(o12[i], e12[i], 1e-5), "obs12 level"); }
  s = {{1.2, -0.8, 2.5}, {2.0, -1.0, 0.5}, {0.2, -0.3, 0.4}, {0.95154852, -0.23929834, 0.18930786, -0.03813458}, 1.0};
  const Action4 prev{0.25f, -0.5f, 0.1f, -0.2f};
  const auto o16 = build_ctbr_observation(s, {3.0, 1.5, 4.0}, &prev);
  const float e16[16] = {2.268452f, -0.080963f, 0.312365f, 0.440521f, 0.111305f, -0.289054f, -0.342020f, 0.163176f,
                         0.925416f, 0.897220f, -3.068406f, -0.748250f, 0.25f, -0.5f, 0.1f, -0.2f};
  check(o16.size() == 16, "obs16 size");
  for (std::size_t i = 0; i < 16; ++i) { check(near(o16[i], e16[i], 1e-4), "obs16 tilted"); }
  const auto c0 = ctbr_to_px4_rates({-1, 0, 0, 0}), c1 = ctbr_to_px4_rates({0, 0.5f, -0.25f, 1}), c2 = ctbr_to_px4_rates({1, -1.5f, 0.2f, 2});
  check(near(c0.thrust, 0.0) && near(c1.roll_rate, 3.0) && near(c1.pitch_rate, -1.5) && near(c1.thrust, 0.475) &&
        near(c2.roll_rate, -6.0) && near(c2.yaw_rate, 6.0) && near(c2.thrust, 0.95), "ctbr scale & clamp");
}

void test_guard_envelope() {
  SafetyConfig cfg; cfg.min_xyz = {-10, -10, 0.5}; cfg.max_xyz = {10, 10, 15}; cfg.max_braking_accel_m_s2 = 4.0;
  cfg.max_tilt_deg = 30.0; cfg.max_speed_m_s = 5.0; cfg.max_rate_slew_rad_s2 = 20.0; cfg.max_thrust_slew_per_s = 2.0;
  PositionGuard g(cfg); auto s = hover(1.0); s.position = {9.0, 0.0, 2.5}; s.lin_vel_w = {2.0, 0.0, 0.0};
  check(g.evaluate(s, {0, 0, 0, 0}, 1.01).safe, "d_stop within margin");
  s.time_s = 1.03; s.lin_vel_w = {-3.0, 0.0, 0.0}; auto v = g.evaluate(s, {1, 1, 0, 0}, 1.03);
  check(v.safe && g.slew_clamps() == 1 && near(v.command.roll_rate, 0.4, 1e-6) && near(v.command.thrust, 0.515, 1e-6), "slew clamp");
  check(g.check_watchdog(1.07).safe, "watchdog ok <50ms");
  v = g.check_watchdog(1.085); check(!v.safe && v.fallback_hold && v.reason == BreachReason::WatchdogTimeout, "watchdog >50ms");
  s.time_s = 1.09; check(!g.evaluate(s, {0, 0, 0, 0}, 1.09).safe, "breach latched");
  g.reset(); s = hover(2.0); s.position = {9.0, 0.0, 2.5}; s.lin_vel_w = {3.0, 0.0, 0.0};
  check(g.evaluate(s, {0, 0, 0, 0}, 2.01).reason == BreachReason::StoppingPathVeto, "stopping-path veto");
  g.reset(); s = hover(3.0); s.position[2] = 0.2; check(g.evaluate(s, {0, 0, 0, 0}, 3.01).reason == BreachReason::Geofence, "fence breach");
  g.reset(); s = hover(4.0); const double h = 45.0 * 3.14159265358979323846 / 360.0; s.quat_xyzw = {std::cos(h), 0, std::sin(h), 0};
  check(g.evaluate(s, {0, 0, 0, 0}, 4.01).reason == BreachReason::MaxTilt, "max tilt");
  cfg.min_xyz = {-50, -50, 0.2}; cfg.max_xyz = {50, 50, 50}; PositionGuard g2(cfg);
  s = hover(5.0); s.lin_vel_w = {4.0, 4.0, 0.0}; check(g2.evaluate(s, {0, 0, 0, 0}, 5.01).reason == BreachReason::MaxSpeed, "max speed");
  g2.reset(); s = hover(6.0); check(g2.evaluate(s, {std::numeric_limits<float>::quiet_NaN(), 0, 0, 0}, 6.01).reason == BreachReason::NonFinite, "NaN reject");
  g2.reset(); s = hover(7.0); s.quat_xyzw = {0, 0, 0, 0}; check(g2.evaluate(s, {0, 0, 0, 0}, 7.01).reason == BreachReason::InvalidAttitude, "zero quat");
}

void test_mavlink2() {
  const auto att = mavlink2::encode_set_attitude_target(0, 1234, 1, 1, {0.1, -0.2, 0.3, 0.55});
  const auto hold = mavlink2::encode_hold_command(0, 1, 1, 0), hb = mavlink2::encode_gcs_heartbeat(0);
  check(att.size() == 51 && att[49] == 0x99 && att[50] == 0x8F && hold.size() == 44 && hold[42] == 0xC5 && hold[43] == 0x64 && hb.size() == 21 && hb[19] == 0x3D && hb[20] == 0x89, "MAVLink2 golden CRCs");
  uint8_t lp[28] = {}, aq[32] = {};
  mavlink2::put_le<uint32_t>(lp, 100); mavlink2::put_le<float>(lp + 4, 1.0f); mavlink2::put_le<float>(lp + 8, 2.0f);
  mavlink2::put_le<float>(lp + 12, -3.0f); mavlink2::put_le<float>(lp + 16, 0.5f); mavlink2::put_le<float>(lp + 20, -0.5f); mavlink2::put_le<float>(lp + 24, -0.25f);
  const auto lpp = mavlink2::encode_frame(mavlink2::kMsgLocPos, mavlink2::kCrcLocPos, 0, 1, 1, lp, sizeof(lp));
  mavlink2::ParsedMessage pm{};
  check(mavlink2::parse_frame(lpp.data(), lpp.size(), pm) == lpp.size() && near(pm.pos_flu[1], -2.0) && near(pm.pos_flu[2], 3.0), "NED->FLU");
  mavlink2::put_le<uint32_t>(aq, 100); mavlink2::put_le<float>(aq + 4, 1.0f); mavlink2::put_le<float>(aq + 20, 0.1f); mavlink2::put_le<float>(aq + 24, 0.2f); mavlink2::put_le<float>(aq + 28, -0.3f);
  const auto aqp = mavlink2::encode_frame(mavlink2::kMsgAttQ, mavlink2::kCrcAttQ, 0, 1, 1, aq, sizeof(aq));
  check(mavlink2::parse_frame(aqp.data(), aqp.size(), pm) == aqp.size() && near(pm.quat_flu_frd[0], 1.0) && near(pm.ang_vel_flu[1], -0.2) && near(pm.ang_vel_flu[2], 0.3), "ATTQ->FLU");
}

#ifdef NEXUS_POLICY_WITH_ONNX
void pvi(std::vector<uint8_t>& b, uint64_t n) { while (n > 127) { b.push_back(static_cast<uint8_t>((n & 127) | 128)); n >>= 7; } b.push_back(static_cast<uint8_t>(n)); }
std::vector<uint8_t> ld(uint32_t f, const std::vector<uint8_t>& p) { std::vector<uint8_t> o; pvi(o, (f << 3) | 2); pvi(o, p.size()); o.insert(o.end(), p.begin(), p.end()); return o; }
std::vector<uint8_t> lds(uint32_t f, const std::string& s) { return ld(f, {s.begin(), s.end()}); }
std::vector<uint8_t> vf(uint32_t f, uint64_t v) { std::vector<uint8_t> o; pvi(o, f << 3); pvi(o, v); return o; }
void cat(std::vector<uint8_t>& d, const std::vector<uint8_t>& s) { d.insert(d.end(), s.begin(), s.end()); }
void write_onnx(const std::string& path, std::size_t in_dim, const std::vector<float>& w, const std::vector<float>& b) {
  auto vi = [](const std::string& nm, std::size_t d) {
    std::vector<uint8_t> sh, tp, v; cat(sh, ld(1, vf(1, 1))); cat(sh, ld(1, vf(1, d)));
    cat(tp, vf(1, 1)); cat(tp, ld(2, sh)); cat(v, lds(1, nm)); cat(v, ld(2, ld(1, tp))); return v;
  };
  auto ten = [](const std::string& nm, const std::vector<uint64_t>& ds, const std::vector<float>& xs) {
    std::vector<uint8_t> t, raw(xs.size() * 4); std::memcpy(raw.data(), xs.data(), raw.size());
    for (auto d : ds) { cat(t, vf(1, d)); }
    cat(t, vf(2, 1)); cat(t, lds(8, nm)); cat(t, ld(9, raw)); return t;
  };
  std::vector<uint8_t> n1, n2, g, op, m;
  cat(n1, lds(1, "obs")); cat(n1, lds(1, "W")); cat(n1, lds(2, "mm")); cat(n1, lds(4, "MatMul"));
  cat(n2, lds(1, "mm")); cat(n2, lds(1, "B")); cat(n2, lds(2, "action")); cat(n2, lds(4, "Add"));
  cat(g, ld(1, n1)); cat(g, ld(1, n2)); cat(g, lds(2, "lin")); cat(g, ld(5, ten("W", {in_dim, 4}, w)));
  cat(g, ld(5, ten("B", {4}, b))); cat(g, ld(11, vi("obs", in_dim))); cat(g, ld(12, vi("action", 4)));
  cat(op, lds(1, "")); cat(op, vf(2, 13)); cat(m, vf(1, 7)); cat(m, ld(8, op)); cat(m, ld(7, g));
  std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(m.data()), static_cast<std::streamsize>(m.size()));
}
void test_onnx() {
  const std::string p16 = "/tmp/nx16.onnx", p12 = "/tmp/nx12.onnx", pb = "/tmp/nxbad.onnx";
  std::vector<float> w16(64, 0.0f); w16[0] = 0.2f; w16[12 * 4 + 1] = 0.5f;
  write_onnx(p16, 16, w16, {0.1f, -0.2f, 0.3f, -0.4f});
  OnnxPolicy pol16(p16); std::vector<float> obs(16, 0.0f); obs[0] = 2.0f; obs[12] = 0.6f; Action4 out{};
  check(pol16.obs_dim() == 16 && pol16.infer(obs.data(), obs.size(), out) && near(out[0], 0.5f) && near(out[1], 0.1f) && near(out[2], 0.3f) && near(out[3], -0.4f), "ONNX 16-D parity");
  obs[0] = std::numeric_limits<float>::quiet_NaN(); check(!pol16.infer(obs.data(), obs.size(), out), "ONNX NaN reject");
  write_onnx(p12, 12, std::vector<float>(48, 0.0f), {0, 0.1f, -0.1f, 0.2f}); check(OnnxPolicy(p12).obs_dim() == 12, "ONNX 12-D detect");
  write_onnx(pb, 10, std::vector<float>(40, 0.0f), {0, 0, 0, 0});
  bool threw = false; try { OnnxPolicy bad(pb); } catch (...) { threw = true; } check(threw, "ONNX bad shape reject");
  std::remove(p16.c_str()); std::remove(p12.c_str()); std::remove(pb.c_str());
}
#endif
}  // namespace

int main() {
  test_parity(); test_guard_envelope(); test_mavlink2();
#ifdef NEXUS_POLICY_WITH_ONNX
  test_onnx();
#endif
  if (g_fail == 0) std::cout << "ALL CTEST CHECKS PASSED\n";
  return g_fail == 0 ? 0 : 1;
}
