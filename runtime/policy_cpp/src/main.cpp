#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include "nexus_policy/mavlink2.hpp"
#include "nexus_policy/onnx_policy.hpp"
#include "nexus_policy/safety_guard.hpp"
namespace {
volatile std::sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }
double mono_s() { timespec ts{}; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
double parse_f(const std::string& s) { std::size_t i = 0; const double v = std::stod(s, &i); if (i != s.size() || !std::isfinite(v)) { throw std::invalid_argument("bad float: " + s); } return v; }
bool parse_int(const char* s, long lo, long hi, long& out) {
  if (!s || !*s) return false;
  char* end = nullptr; const long v = std::strtol(s, &end, 10); if (!end || *end != '\0' || v < lo || v > hi) { return false; } out = v; return true;
}
uint8_t default_sysid() { long v = 0; return parse_int(std::getenv("NEXUS_INSTANCE"), 0, 254, v) ? static_cast<uint8_t>(v + 1) : 1; }
bool parse_ep(std::string s, std::string& host, uint16_t& port) {
  for (const char* p : {"udpin://", "udpin:", "udp://", "udp:"}) { if (s.rfind(p, 0) == 0) { s = s.substr(std::strlen(p)); break; } }
  const auto c = s.rfind(':'); if (c == std::string::npos || c + 1 >= s.size()) return false;
  host = s.substr(0, c); const std::string ps = s.substr(c + 1); long v = 0; if (!parse_int(ps.c_str(), 1, 65535, v)) { return false; } port = static_cast<uint16_t>(v); return true;
}
std::string default_bind() {
  if (const char* u = std::getenv("NEXUS_PX4_OFFBOARD_URL"); u && *u) return u;
  if (const char* p = std::getenv("NEXUS_PORT_OFFBOARD"); p && *p) return std::string("0.0.0.0:") + p;
  return "0.0.0.0:14540";
}
nexus_policy::Vec3 parse_v3(const std::string& s) {
  nexus_policy::Vec3 o{}; char c1 = 0, c2 = 0; std::istringstream is(s);
  if (!(is >> o[0] >> c1 >> o[1] >> c2 >> o[2]) || c1 != ',' || c2 != ',' || !is.eof()) throw std::invalid_argument("bad vec3: " + s);
  return o;
}
}  // namespace
int main(int argc, char** argv) {
  using namespace nexus_policy;
  try {
    std::string policy_path, bind_spec = default_bind(); uint8_t exp_sys = default_sysid();
    Vec3 goal_w{0.0, 0.0, 2.5}; SafetyConfig cfg; double hb_timeout_s = 2.0; bool smoke = false;
    std::pair<const char*, double*> fopts[] = {
        {"--max-tilt", &cfg.max_tilt_deg}, {"--max-speed", &cfg.max_speed_m_s}, {"--max-brake", &cfg.max_braking_accel_m_s2},
        {"--omega-max", &cfg.omega_max}, {"--thrust-to-weight", &cfg.thrust_to_weight}, {"--hover-thrust", &cfg.hover_thrust},
        {"--action-clip", &cfg.action_clip}, {"--max-rate-slew", &cfg.max_rate_slew_rad_s2}, {"--max-thrust-slew", &cfg.max_thrust_slew_per_s},
        {"--watchdog-s", &cfg.watchdog_timeout_s}, {"--hb-timeout-s", &hb_timeout_s}};
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i]; auto next = [&](const char* f) { if (i + 1 >= argc) throw std::invalid_argument(f); return std::string(argv[++i]); };
      bool matched = false;
      for (auto& [k, p] : fopts) { if (a == k) { *p = parse_f(next(k)); matched = true; break; } }
      if (matched) continue;
      if (a == "--policy") policy_path = next("--policy"); else if (a == "--bind") bind_spec = next("--bind");
      else if (a == "--sysid") { long v = 0; if (!parse_int(next("--sysid").c_str(), 1, 255, v)) throw std::invalid_argument("bad --sysid"); exp_sys = static_cast<uint8_t>(v); }
      else if (a == "--goal") goal_w = parse_v3(next("--goal")); else if (a == "--min-xyz") cfg.min_xyz = parse_v3(next("--min-xyz"));
      else if (a == "--max-xyz") cfg.max_xyz = parse_v3(next("--max-xyz")); else if (a == "--smoke-test") smoke = true;
      else if (a == "--help" || a == "-h") { std::cout << "Usage: nexus_policy_runner --policy <policy.onnx> [--bind host:port] [--sysid N] [--goal x,y,z] [--min-xyz x,y,z] [--max-xyz x,y,z] [--max-tilt deg] [--max-speed m_s] [--max-brake m_s2] [--omega-max r_s] [--thrust-to-weight r] [--hover-thrust f] [--action-clip f] [--max-rate-slew r_s2] [--max-thrust-slew f_s] [--watchdog-s s] [--hb-timeout-s s] [--smoke-test]\n"; return 0; }
      else throw std::invalid_argument("unknown argument: " + a);
    }
    if (policy_path.empty() || hb_timeout_s <= 0.0) throw std::invalid_argument("--policy and positive --hb-timeout-s required");
    OnnxPolicy policy(policy_path); PositionGuard guard(cfg), pre_guard(cfg);
    if (smoke) {
      StateEstimate est{{0, 0, 2.5}, {0, 0, 0}, {0, 0, 0}, {1, 0, 0, 0}, 1.0}; Action4 prev{0, 0, 0, 0}, act{};
      const auto obs = build_ctbr_observation(est, goal_w, policy.include_prev_action() ? &prev : nullptr);
      if (!policy.infer(obs.data(), obs.size(), act)) return 1;
      const auto v = guard.evaluate(est, act, 1.01); if (!v.safe) return 1;
      std::cout << "smoke_ok obs_dim=" << policy.obs_dim() << " thrust=" << v.command.thrust << "\n"; return 0;
    }
    std::string host; uint16_t port = 0; if (!parse_ep(bind_spec, host, port)) throw std::invalid_argument("invalid --bind: " + bind_spec);
    const int fd = ::socket(AF_INET, SOCK_DGRAM, 0); if (fd < 0) throw std::runtime_error("socket() failed");
    int reuse = 1; ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_port = htons(port);
    if (host.empty() || host == "0.0.0.0" || host == "*") addr.sin_addr.s_addr = INADDR_ANY;
    else if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) { ::close(fd); throw std::invalid_argument("bad bind IP"); }
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) { ::close(fd); throw std::runtime_error("bind() failed"); }
    std::signal(SIGINT, on_signal); std::signal(SIGTERM, on_signal);
    sockaddr_in peer{}; bool has_peer = false, in_offb = false, in_hold = false; uint8_t seq = 0, hold_conf = 0;
    StateEstimate est{}; Action4 prev{0, 0, 0, 0}; mavlink2::StreamClock pos_clk{}, att_clk{};
    double hb_rx = 0, hb_tx = 0, step_t = 0, hold_tx = 0, offb_t = 0; const double t0 = mono_s();
    auto same_peer = [&](const sockaddr_in& s) { return has_peer && s.sin_addr.s_addr == peer.sin_addr.s_addr && s.sin_port == peer.sin_port; };
    auto mode_offb_fresh = [&](double t) { return has_peer && in_offb && (t - hb_rx) <= hb_timeout_s; };
    auto tx = [&](const std::vector<uint8_t>& p) { if (has_peer) ::sendto(fd, p.data(), p.size(), 0, reinterpret_cast<const sockaddr*>(&peer), sizeof(peer)); };
    auto check_tel = [&](mavlink2::StreamClock& clk, uint32_t bms, double rx_t, const char* msg) -> bool {
      const bool po = in_offb && clk.fresh;
      if (po && rx_t - clk.last_rx_s > cfg.watchdog_timeout_s + 1e-9) guard.latch_fault(BreachReason::WatchdogTimeout, msg);
      if (!clk.update(bms, rx_t)) return false;
      if (po && clk.last_dms_s > cfg.watchdog_timeout_s + 1e-9) { guard.latch_fault(BreachReason::WatchdogTimeout, msg); } return true;
    };
    auto check_offb_sample = [&](double rx_t) {
      if (!in_offb || !pos_clk.fresh || !att_clk.fresh) return;
      if (mavlink2::stream_skew_s(pos_clk, att_clk) > cfg.watchdog_timeout_s + 1e-9) { guard.latch_fault(BreachReason::WatchdogTimeout, "cross-stream timestamp skew"); return; }
      est.time_s = std::min(pos_clk.last_rx_s, att_clk.last_rx_s); guard.check_state(est, rx_t);
    };
    auto drain_rx = [&]() {
      for (int pkts = 0; pkts < 64; ++pkts) {
        uint8_t buf[1024]; sockaddr_in src{}; socklen_t slen = sizeof(src);
        const ssize_t n = ::recvfrom(fd, buf, sizeof(buf), MSG_DONTWAIT, reinterpret_cast<sockaddr*>(&src), &slen); if (n <= 0) break;
        const double rx_t = mono_s();
        for (std::size_t off = 0; off < static_cast<std::size_t>(n);) {
          mavlink2::ParsedMessage m{}; const std::size_t used = mavlink2::parse_frame(buf + off, static_cast<std::size_t>(n) - off, m);
          if (used == 0) { ++off; continue; } off += used;
          if (!m.valid || m.sysid != exp_sys || m.compid != mavlink2::kCompAutopilot) continue;
          if (m.msgid == mavlink2::kMsgHb && m.mav_type != 6 && m.autopilot != 8) {
            if (!has_peer) { peer = src; has_peer = true; } if (!same_peer(src)) continue;
            hb_rx = rx_t; const bool was_offb = in_offb, was_hold = in_hold;
            in_offb = mavlink2::px4_is_offboard(m.custom_mode); in_hold = mavlink2::px4_is_hold(m.custom_mode);
            if (!was_offb && in_offb) {
              guard.reset(); if (!was_hold) { prev = {0, 0, 0, 0}; } offb_t = rx_t; hold_tx = 0.0;
              pos_clk.fresh = pos_clk.has && (rx_t - pos_clk.last_rx_s <= cfg.watchdog_timeout_s + 1e-9);
              att_clk.fresh = att_clk.has && (rx_t - att_clk.last_rx_s <= cfg.watchdog_timeout_s + 1e-9); check_offb_sample(rx_t);
            } else if (!in_hold) pre_guard.reset();
          } else if (same_peer(src) && m.msgid == mavlink2::kMsgLocPos && check_tel(pos_clk, m.time_boot_ms, rx_t, "position telemetry gap")) { est.position = m.pos_flu; est.lin_vel_w = m.vel_flu; check_offb_sample(rx_t); }
          else if (same_peer(src) && m.msgid == mavlink2::kMsgAttQ && check_tel(att_clk, m.time_boot_ms, rx_t, "attitude telemetry gap")) { est.quat_xyzw = m.quat_flu_frd; est.ang_vel_w = m.ang_vel_flu; check_offb_sample(rx_t); }
        }
      }
    };
    auto hold = [&](const char* r) {
      drain_rx(); const double t = mono_s();
      if (mode_offb_fresh(t) && t - hold_tx >= 0.5) { std::cerr << "[nexus_policy] HOLD: " << r << "\n"; tx(mavlink2::encode_hold_command(seq++, exp_sys, mavlink2::kCompAutopilot, hold_conf++)); hold_tx = t; }
    };
    auto emit_step = [&](PositionGuard& g, bool offb, double now, double oldest_t) {
      auto fail = [&](const char* r) { if (offb) { hold(r); } else { g.reset(); } };
      step_t = now; est.time_s = oldest_t; if (const auto sv = g.check_state(est, now); !sv.safe) { fail(sv.detail.c_str()); return; }
      Action4 act{}; const auto obs = build_ctbr_observation(est, goal_w, policy.include_prev_action() ? &prev : nullptr);
      if (!policy.infer(obs.data(), obs.size(), act)) { fail(g.latch_fault(BreachReason::PolicyFailure, "onnx_error").detail.c_str()); return; }
      drain_rx(); if (g_stop) return; const double np = mono_s();
      if (offb ? !in_offb : (!in_hold || np - hb_rx > hb_timeout_s)) return;
      if (offb && g.breached()) { hold(g.breach_detail().c_str()); return; }
      if (np - oldest_t > cfg.watchdog_timeout_s + 1e-9) { fail(g.latch_fault(BreachReason::WatchdogTimeout, "inference exceeded watchdog").detail.c_str()); return; }
      const auto v = g.filter_action(act, np); if (!v.safe || v.fallback_hold) { fail(v.detail.c_str()); return; }
      prev = v.applied_action; tx(mavlink2::encode_set_attitude_target(seq++, static_cast<uint32_t>(std::fmod((np - t0) * 1000.0, 4294967296.0)), exp_sys, mavlink2::kCompAutopilot, v.command));
    };
    while (!g_stop) {
      pollfd pfd{fd, POLLIN, 0}; if (::poll(&pfd, 1, 5) > 0 && (pfd.revents & POLLIN)) drain_rx();
      const double now = mono_s(); if (has_peer && now - hb_tx >= 1.0) { tx(mavlink2::encode_gcs_heartbeat(seq++)); hb_tx = now; }
      if (!has_peer) continue;
      if (in_offb) {
        if (now - hb_rx > hb_timeout_s) guard.latch_fault(BreachReason::WatchdogTimeout, "heartbeat_timeout");
        if (!pos_clk.fresh || !att_clk.fresh) { if (now - offb_t > cfg.watchdog_timeout_s + 1e-9) guard.latch_fault(BreachReason::WatchdogTimeout, "missing telemetry in offboard"); if (guard.breached()) { hold(guard.breach_detail().c_str()); } continue; }
        const double oldest_t = std::min(pos_clk.last_rx_s, att_clk.last_rx_s);
        if (now - oldest_t > cfg.watchdog_timeout_s + 1e-9) guard.latch_fault(BreachReason::WatchdogTimeout, "observation watchdog exceeded");
        if (mavlink2::stream_skew_s(pos_clk, att_clk) > cfg.watchdog_timeout_s + 1e-9) guard.latch_fault(BreachReason::WatchdogTimeout, "cross-stream timestamp skew");
        if (guard.breached()) { hold(guard.breach_detail().c_str()); continue; }
        if (now - step_t >= 0.02) emit_step(guard, true, now, oldest_t);
      } else if (in_hold && now - hb_rx <= hb_timeout_s && pos_clk.has && att_clk.has && now - step_t >= 0.02) {
        if (mavlink2::stream_skew_s(pos_clk, att_clk) > cfg.watchdog_timeout_s + 1e-9) { pre_guard.reset(); continue; }
        emit_step(pre_guard, false, now, std::min(pos_clk.last_rx_s, att_clk.last_rx_s));
      }
    }
    drain_rx(); if (mode_offb_fresh(mono_s())) tx(mavlink2::encode_hold_command(seq++, exp_sys, mavlink2::kCompAutopilot, hold_conf++));
    ::close(fd); return 0;
  } catch (const std::exception& e) { std::cerr << "[nexus_policy] error: " << e.what() << "\n"; return 2; }
}
