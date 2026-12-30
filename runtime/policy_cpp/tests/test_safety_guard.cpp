#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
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
  check(o12.size() == 12, "obs12 size"); for (std::size_t i = 0; i < 12; ++i) { check(near(o12[i], e12[i], 1e-5), "obs12 level"); }
  s = {{1.2, -0.8, 2.5}, {2.0, -1.0, 0.5}, {0.2, -0.3, 0.4}, {0.95154852, -0.23929834, 0.18930786, -0.03813458}, 1.0};
  const Action4 prev{0.25f, -0.5f, 0.1f, -0.2f}; const auto o16 = build_ctbr_observation(s, {3.0, 1.5, 4.0}, &prev);
  const float e16[16] = {2.268452f, -0.080963f, 0.312365f, 0.440521f, 0.111305f, -0.289054f, -0.342020f, 0.163176f,
                         0.925416f, 0.897220f, -3.068406f, -0.748250f, 0.25f, -0.5f, 0.1f, -0.2f};
  check(o16.size() == 16, "obs16 size"); for (std::size_t i = 0; i < 16; ++i) { check(near(o16[i], e16[i], 1e-4), "obs16 tilted"); }
  const auto c0 = ctbr_to_px4_rates({-1, 0, 0, 0}), c1 = ctbr_to_px4_rates({0, 0.5f, -0.25f, 1}), c2 = ctbr_to_px4_rates({1, -1.5f, 0.2f, 2});
  check(near(c0.thrust, 0.0) && near(c1.roll_rate, 3.0) && near(c1.pitch_rate, -1.5) && near(c1.thrust, 0.475) &&
        near(c2.roll_rate, -6.0) && near(c2.yaw_rate, 6.0) && near(c2.thrust, 0.95), "ctbr scale & clamp");
}
void test_guard_envelope() {
  SafetyConfig cfg; cfg.min_xyz = {-10, -10, 0.5}; cfg.max_xyz = {10, 10, 15}; cfg.max_braking_accel_m_s2 = 4.0;
  cfg.max_tilt_deg = 30.0; cfg.max_speed_m_s = 6.0; cfg.max_rate_slew_rad_s2 = 20.0; cfg.max_thrust_slew_per_s = 2.0;
  PositionGuard g(cfg); check(g.filter_action({0, 0, 0, 0}, 1.0).reason == BreachReason::WatchdogTimeout, "filter requires state");
  g.reset(); auto s = hover(1.0); s.position = {9.0, 0.0, 2.5}; s.lin_vel_w = {2.0, 0.0, 0.0};
  check(g.evaluate(s, {0, 0, 0, 0}, 1.01).safe, "d_stop within margin");
  auto v = g.filter_action({1, 1, 0, 0}, 1.01); check(v.safe && g.slew_clamps() == 1 && near(v.command.roll_rate, 0.0, 1e-6) && near(v.command.thrust, 0.475, 1e-6), "slew dt==0 holds");
  s.time_s = 1.03; s.lin_vel_w = {-3.0, 0.0, 0.0}; v = g.evaluate(s, {1, 1, 0, 0}, 1.03);
  check(v.safe && g.slew_clamps() == 2 && near(v.command.roll_rate, 0.4, 1e-6) && near(v.command.thrust, 0.515, 1e-6), "slew clamp");
  check(g.check_watchdog(1.07).safe && g.filter_action({0, 0, 0, 0}, 1.05).reason == BreachReason::WatchdogTimeout, "backward clock after check_watchdog");
  g.reset(); s = hover(1.0); check(g.evaluate(s, {0, 0, 0, 0}, 1.01).safe, "reset ok");
  v = g.check_watchdog(1.065); check(!v.safe && v.fallback_hold && v.reason == BreachReason::WatchdogTimeout, "watchdog >50ms");
  s.time_s = 1.07; check(!g.evaluate(s, {0, 0, 0, 0}, 1.07).safe, "breach latched");
  g.reset(); s = hover(2.0); check(g.check_state(s, 2.04).safe && g.filter_action({0, 0, 0, 0}, 2.06).reason == BreachReason::WatchdogTimeout, "post-infer stale");
  g.reset(); s = hover(2.5); s.position = {8.5, 0.0, 2.5}; s.lin_vel_w = {3.0, 4.0, 0.0};
  check(g.evaluate(s, {0, 0, 0, 0}, 2.51).reason == BreachReason::StoppingPathVeto, "diagonal stopping-path veto");
  g.reset(); s = hover(3.0); s.position[2] = 0.2; check(g.evaluate(s, {0, 0, 0, 0}, 3.01).reason == BreachReason::Geofence, "fence breach");
  g.reset(); s = hover(4.0); const double h = 45.0 * 3.14159265358979323846 / 360.0; s.quat_xyzw = {std::cos(h), 0, std::sin(h), 0};
  check(g.evaluate(s, {0, 0, 0, 0}, 4.01).reason == BreachReason::MaxTilt, "max tilt");
  cfg.min_xyz = {-50, -50, 0.2}; cfg.max_xyz = {50, 50, 50}; PositionGuard g2(cfg); s = hover(5.0); s.lin_vel_w = {5.0, 5.0, 0.0};
  check(g2.evaluate(s, {0, 0, 0, 0}, 5.01).reason == BreachReason::MaxSpeed, "max speed");
  g2.reset(); s = hover(6.0); check(g2.evaluate(s, {std::numeric_limits<float>::quiet_NaN(), 0, 0, 0}, 6.01).reason == BreachReason::NonFinite, "NaN reject");
  g2.reset(); s = hover(7.0); s.quat_xyzw = {0, 0, 0, 0}; check(g2.evaluate(s, {0, 0, 0, 0}, 7.01).reason == BreachReason::InvalidAttitude, "zero quat");
  g2.reset(); check(g2.evaluate(hover(1.0), {0, 0, 0, 0}, 1.0).safe && g2.evaluate(hover(1.1), {0, 0, 0, 0}, 1.1).reason == BreachReason::WatchdogTimeout, "100ms gap between fresh estimates");
  g2.reset(); check(g2.check_attitude({0, 0, 0, 0}).reason == BreachReason::InvalidAttitude && g2.breached(), "single-stream zero quat");
  g2.reset(); check(g2.check_position({55.0, 0.0, 2.5}, {0, 0, 0}).reason == BreachReason::Geofence && g2.breached(), "single-stream fence");
  g2.reset(); check(g2.evaluate(hover(1.0), {0, 0, 0, 0}, 1.0).safe, "preview base");
  auto pv = g2.filter_action({1, 1, 0, 0}, 1.02, false);
  check(pv.safe && pv.slew_clamped && g2.slew_clamps() == 0 && near(pv.command.roll_rate, 0.4, 1e-6), "preview leaves slew uncommitted");
  auto pv2 = g2.filter_action({1, 1, 0, 0}, 1.02, false);
  check(pv2.safe && g2.slew_clamps() == 0 && near(pv2.command.roll_rate, 0.4, 1e-6), "uncommitted retry uses original baseline");
  g2.commit_command(pv2.command, 1.02, pv2.slew_clamped); check(g2.slew_clamps() == 1, "commit records slew");
  g2.reset(); check(g2.check_watchdog(1.0).safe && g2.check_watchdog(1.1).reason == BreachReason::WatchdogTimeout && g2.evaluate(hover(1.1), {0, 0, 0, 0}, 1.1).reason == BreachReason::WatchdogTimeout, "startup watchdog timeout before first estimate");
  bool bad_hi = false, bad_lo = false;
  try { (void)ctbr_to_px4_rates({0, 0, 0, 0}, 1e40); } catch (...) { bad_hi = true; }
  try { (void)ctbr_to_px4_rates({0, 0, 0, 0}, 1e-50); } catch (...) { bad_lo = true; }
  check(bad_hi && bad_lo, "reject float32 overflow/underflow omega_max");
}
void test_mavlink2() {
  const auto att = mavlink2::encode_set_attitude_target(0, 1234, 1, 1, {0.1, -0.2, 0.3, 0.55}), hold = mavlink2::encode_hold_command(0, 1, 1, 0), hb = mavlink2::encode_onboard_heartbeat(0);
  check(att.size() == 51 && att[49] == 0x99 && att[50] == 0x8F && hold.size() == 44 && hold[42] == 0xC5 && hold[43] == 0x64 && hb.size() == 21 && hb[19] == 0x21 && hb[20] == 0xDB, "MAVLink2 golden CRCs");
  uint8_t lp[28] = {}, aq[32] = {}, unk[4] = {1, 2, 3, 4}, phb[9] = {}; mavlink2::ParsedMessage pm{};
  const auto up = mavlink2::encode_frame(1, 124, 0, 1, 1, unk, sizeof(unk)); check(mavlink2::parse_frame(up.data(), up.size(), pm) == up.size() && !pm.valid, "unknown msg never spoofs HB");
  mavlink2::put_le<uint32_t>(phb, (6u << 16)); phb[4] = 2; phb[5] = 12; phb[6] = 1;
  const auto hbp = mavlink2::encode_frame(mavlink2::kMsgHb, mavlink2::kCrcHb, 0, 2, 1, phb, sizeof(phb));
  check(mavlink2::parse_frame(hbp.data(), hbp.size(), pm) == hbp.size() && pm.valid && mavlink2::px4_is_offboard(pm.custom_mode) && !mavlink2::px4_is_armed(pm.base_mode) && !mavlink2::px4_is_recovery(pm.custom_mode), "HB offboard");
  check(mavlink2::px4_is_armed(0x81u) && mavlink2::px4_is_hold((4u << 16) | (3u << 24)) && mavlink2::px4_is_recovery((4u << 16) | (5u << 24)) && mavlink2::px4_is_recovery((4u << 16) | (6u << 24)), "PX4 modes");
  uint8_t es[2] = {0, 1}; const auto esp = mavlink2::encode_frame(mavlink2::kMsgExtSys, mavlink2::kCrcExtSys, 0, 1, 1, es, sizeof(es));
  check(mavlink2::parse_frame(esp.data(), esp.size(), pm) == esp.size() && pm.valid && pm.msgid == mavlink2::kMsgExtSys && pm.landed_state == 1u, "EXTENDED_SYS_STATE");
  mavlink2::put_le<uint32_t>(lp, 1234); mavlink2::put_le<float>(lp + 4, 1.0f); mavlink2::put_le<float>(lp + 8, 2.0f); mavlink2::put_le<float>(lp + 12, -3.0f);
  mavlink2::put_le<float>(lp + 16, 0.5f); mavlink2::put_le<float>(lp + 20, -0.5f); mavlink2::put_le<float>(lp + 24, -0.25f);
  const auto lpp = mavlink2::encode_frame(mavlink2::kMsgLocPos, mavlink2::kCrcLocPos, 0, 1, 1, lp, sizeof(lp));
  check(mavlink2::parse_frame(lpp.data(), lpp.size(), pm, {0.5, -1.0, 0.25}) == lpp.size() && pm.valid && pm.time_boot_ms == 1234 && near(pm.pos_flu[0], 1.5) && near(pm.pos_flu[1], -3.0) && near(pm.pos_flu[2], 3.25), "NED->FLU + origin");
  mavlink2::put_le<uint32_t>(aq, 5678); mavlink2::put_le<float>(aq + 4, 1.0f); mavlink2::put_le<float>(aq + 20, 0.1f); mavlink2::put_le<float>(aq + 24, 0.2f); mavlink2::put_le<float>(aq + 28, -0.3f);
  const auto aqp = mavlink2::encode_frame(mavlink2::kMsgAttQ, mavlink2::kCrcAttQ, 0, 1, 1, aq, sizeof(aq));
  check(mavlink2::parse_frame(aqp.data(), aqp.size(), pm) == aqp.size() && pm.valid && pm.time_boot_ms == 5678 && near(pm.quat_flu_frd[0], 1.0) && near(pm.ang_vel_flu[1], -0.2) && near(pm.ang_vel_flu[2], 0.3), "ATTQ->FLU");
  mavlink2::StreamClock sc{}, sc2{}; check(sc.update(0xFFFFFFF0u, 10.0) && !sc.update(0xFFFFFFF0u, 10.02) && sc.update(0x00000010u, 10.032) && near(sc.last_dms_s, 0.032, 1e-6), "StreamClock dup+wrap");
  for (uint32_t k = 1; k <= 100; ++k) { check(sc2.update(10000u + k * 33u, 10.0 + k * 0.040), "StreamClock sub-RTF no drift"); }
  check(!sc2.update(500u, 15.0, false) && sc2.update(500u, 15.0, true) && sc2.last_ms == 500u, "StreamClock reboot re-seed only when allowed");
  check(mavlink2::stream_skew_s(sc, sc2) > 0.05, "cross-stream skew detected");
}
#ifdef NEXUS_POLICY_WITH_ONNX
using Bytes = std::vector<uint8_t>;
void pvi(Bytes& b, uint64_t n) { while (n > 127) { b.push_back(static_cast<uint8_t>((n & 127) | 128)); n >>= 7; } b.push_back(static_cast<uint8_t>(n)); }
Bytes ld(uint32_t f, const Bytes& p) { Bytes o; pvi(o, (f << 3) | 2); pvi(o, p.size()); o.insert(o.end(), p.begin(), p.end()); return o; }
Bytes lds(uint32_t f, const std::string& s) { return ld(f, {s.begin(), s.end()}); }
Bytes vf(uint32_t f, uint64_t v) { Bytes o; pvi(o, f << 3); pvi(o, v); return o; }
Bytes join(std::initializer_list<Bytes> xs) { Bytes o; for (const auto& x : xs) { o.insert(o.end(), x.begin(), x.end()); } return o; }
bool write_onnx(const std::filesystem::path& path, std::size_t in_dim, const std::vector<float>& w, const std::vector<float>& b) {
  auto vi = [](const std::string& nm, std::size_t d) { return join({lds(1, nm), ld(2, ld(1, join({vf(1, 1), ld(2, join({ld(1, vf(1, 1)), ld(1, vf(1, d))}))})))}); };
  auto ten = [](const std::string& nm, std::initializer_list<uint64_t> ds, const std::vector<float>& xs) {
    Bytes t, raw(xs.size() * 4); std::memcpy(raw.data(), xs.data(), raw.size());
    for (auto d : ds) { auto v = vf(1, d); t.insert(t.end(), v.begin(), v.end()); }
    return join({t, vf(2, 1), lds(8, nm), ld(9, raw)});
  };
  const Bytes g = join({ld(1, join({lds(1, "obs"), lds(1, "W"), lds(2, "mm"), lds(4, "MatMul")})),
                        ld(1, join({lds(1, "mm"), lds(1, "B"), lds(2, "action"), lds(4, "Add")})), lds(2, "lin"),
                        ld(5, ten("W", {in_dim, 4}, w)), ld(5, ten("B", {4}, b)), ld(11, vi("obs", in_dim)), ld(12, vi("action", 4))});
  const Bytes m = join({vf(1, 7), ld(8, join({lds(1, ""), vf(2, 13)})), ld(7, g)});
  std::ofstream ofs(path, std::ios::binary); ofs.write(reinterpret_cast<const char*>(m.data()), static_cast<std::streamsize>(m.size())); return static_cast<bool>(ofs);
}
void test_onnx() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("nexus_policy_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  fs::create_directories(dir); const fs::path p16 = dir / "nx16.onnx", p12 = dir / "nx12.onnx", pb = dir / "nxbad.onnx";
  std::vector<float> w16(64, 0.0f); w16[0] = 0.2f; w16[12 * 4 + 1] = 0.5f;
  check(write_onnx(p16, 16, w16, {0.1f, -0.2f, 0.3f, -0.4f}), "write nx16");
  OnnxPolicy pol16(p16.string()); std::vector<float> obs(16, 0.0f); obs[0] = 2.0f; obs[12] = 0.6f; Action4 out{};
  check(pol16.obs_dim() == 16 && pol16.infer(obs.data(), obs.size(), out) && near(out[0], 0.5f) && near(out[1], 0.1f) && near(out[2], 0.3f) && near(out[3], -0.4f), "ONNX 16-D parity");
  obs[0] = std::numeric_limits<float>::quiet_NaN(); check(!pol16.infer(obs.data(), obs.size(), out), "ONNX NaN reject");
  check(write_onnx(p12, 12, std::vector<float>(48, 0.0f), {0, 0.1f, -0.1f, 0.2f}) && OnnxPolicy(p12.string()).obs_dim() == 12, "ONNX 12-D");
  bool threw = false; check(write_onnx(pb, 10, std::vector<float>(40, 0.0f), {0, 0, 0, 0}), "write nxbad");
  try { OnnxPolicy bad(pb.string()); } catch (...) { threw = true; } check(threw, "ONNX bad shape reject");
  std::error_code ec; fs::remove_all(dir, ec);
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
