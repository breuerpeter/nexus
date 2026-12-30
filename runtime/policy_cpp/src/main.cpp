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
#include "nexus_policy/mavlink2.hpp"
#include "nexus_policy/onnx_policy.hpp"
#include "nexus_policy/safety_guard.hpp"
namespace {
volatile std::sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }
double mono_s() { timespec ts{}; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
double parse_f(const std::string& s) {
  std::size_t i = 0; const double v = std::stod(s, &i);
  if (i != s.size() || !std::isfinite(v)) { throw std::invalid_argument("bad float: " + s); } return v;
}
bool parse_int(const char* s, long lo, long hi, long& out) {
  if (!s || !*s) return false;
  char* end = nullptr; const long v = std::strtol(s, &end, 10);
  if (!end || *end != '\0' || v < lo || v > hi) { return false; } out = v; return true;
}
uint8_t default_sysid() { long v = 0; return parse_int(std::getenv("NEXUS_INSTANCE"), 0, 254, v) ? static_cast<uint8_t>(v + 1) : 1; }
bool parse_ep(std::string s, std::string& host, uint16_t& port) {
  for (const char* p : {"udpin://", "udpin:", "udp://", "udp:"}) { if (s.rfind(p, 0) == 0) { s = s.substr(std::strlen(p)); break; } }
  const auto c = s.rfind(':'); if (c == std::string::npos || c + 1 >= s.size()) return false;
  host = s.substr(0, c); const std::string ps = s.substr(c + 1); long v = 0;
  if (!parse_int(ps.c_str(), 1, 65535, v)) { return false; } port = static_cast<uint16_t>(v); return true;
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
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i]; auto next = [&](const char* f) { if (i + 1 >= argc) throw std::invalid_argument(f); return std::string(argv[++i]); };
      if (a == "--policy") policy_path = next("--policy"); else if (a == "--bind") bind_spec = next("--bind");
      else if (a == "--sysid") { long v = 0; if (!parse_int(next("--sysid").c_str(), 1, 255, v)) throw std::invalid_argument("bad --sysid"); exp_sys = static_cast<uint8_t>(v); }
      else if (a == "--goal") goal_w = parse_v3(next("--goal")); else if (a == "--min-xyz") cfg.min_xyz = parse_v3(next("--min-xyz"));
      else if (a == "--max-xyz") cfg.max_xyz = parse_v3(next("--max-xyz")); else if (a == "--max-tilt") cfg.max_tilt_deg = parse_f(next("--max-tilt"));
      else if (a == "--max-speed") cfg.max_speed_m_s = parse_f(next("--max-speed")); else if (a == "--max-brake") cfg.max_braking_accel_m_s2 = parse_f(next("--max-brake"));
      else if (a == "--hover-thrust") cfg.hover_thrust = parse_f(next("--hover-thrust")); else if (a == "--watchdog-s") cfg.watchdog_timeout_s = parse_f(next("--watchdog-s"));
      else if (a == "--hb-timeout-s") hb_timeout_s = parse_f(next("--hb-timeout-s")); else if (a == "--smoke-test") smoke = true;
      else if (a == "--help" || a == "-h") { std::cout << "Usage: nexus_policy_runner --policy <policy.onnx> [--bind host:port] [--sysid N] [--goal x,y,z] [--min-xyz x,y,z] [--max-xyz x,y,z] [--max-tilt deg] [--max-speed m_s] [--max-brake m_s2] [--watchdog-s s] [--smoke-test]\n"; return 0; }
      else throw std::invalid_argument("unknown argument: " + a);
    }
    if (policy_path.empty() || hb_timeout_s <= 0.0) throw std::invalid_argument("--policy and positive --hb-timeout-s required");
    OnnxPolicy policy(policy_path); PositionGuard guard(cfg);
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
    sockaddr_in peer{}; bool has_peer = false, in_offb = false, in_rec = false;
    uint8_t seq = 0, hold_conf = 0; StateEstimate est{}; Action4 prev{0, 0, 0, 0}; mavlink2::StreamClock pos_clk{}, att_clk{};
    double hb_rx = 0, hb_tx = 0, step_t = 0, hold_tx = 0, offb_t = 0; const double t0 = mono_s();
    auto same_peer = [&](const sockaddr_in& s) { return has_peer && s.sin_addr.s_addr == peer.sin_addr.s_addr && s.sin_port == peer.sin_port; };
    auto tx = [&](const std::vector<uint8_t>& p) { if (has_peer) ::sendto(fd, p.data(), p.size(), 0, reinterpret_cast<const sockaddr*>(&peer), sizeof(peer)); };
    auto check_gap = [&](const mavlink2::StreamClock& clk, double rx_t, const char* msg) {
      if (in_offb && clk.has && rx_t - clk.sample_t > cfg.watchdog_timeout_s + 1e-9) guard.latch_fault(BreachReason::WatchdogTimeout, msg);
    };
    while (!g_stop) {
      pollfd pfd{fd, POLLIN, 0};
      if (::poll(&pfd, 1, 5) > 0 && (pfd.revents & POLLIN)) {
        for (int pkts = 0; pkts < 64; ++pkts) {
          uint8_t buf[1024]; sockaddr_in src{}; socklen_t slen = sizeof(src);
          const ssize_t n = ::recvfrom(fd, buf, sizeof(buf), MSG_DONTWAIT, reinterpret_cast<sockaddr*>(&src), &slen);
          if (n <= 0) break;
          const double rx_t = mono_s();
          for (std::size_t off = 0; off < static_cast<std::size_t>(n);) {
            mavlink2::ParsedMessage m{}; const std::size_t used = mavlink2::parse_frame(buf + off, static_cast<std::size_t>(n) - off, m);
            if (used == 0) { ++off; continue; }
            off += used;
            if (!m.valid || m.sysid != exp_sys || m.compid != mavlink2::kCompAutopilot) continue;
            if (m.msgid == mavlink2::kMsgHb && m.mav_type != 6 && m.autopilot != 8) {
              if (!has_peer) { peer = src; has_peer = true; }
              if (!same_peer(src)) continue;
              hb_rx = rx_t; const bool was_offb = in_offb;
              in_offb = mavlink2::px4_is_offboard(m.custom_mode); in_rec = mavlink2::px4_is_recovery(m.custom_mode) || mavlink2::px4_is_hold(m.custom_mode);
              if (!was_offb && in_offb) { guard.reset(); pos_clk = {}; att_clk = {}; prev = {0, 0, 0, 0}; offb_t = rx_t; hold_tx = 0.0; }
            } else if (same_peer(src) && m.msgid == mavlink2::kMsgLocPos) {
              check_gap(pos_clk, rx_t, "position telemetry gap");
              if (pos_clk.update(m.time_boot_ms, rx_t)) { est.position = m.pos_flu; est.lin_vel_w = m.vel_flu; }
            } else if (same_peer(src) && m.msgid == mavlink2::kMsgAttQ) {
              check_gap(att_clk, rx_t, "attitude telemetry gap");
              if (att_clk.update(m.time_boot_ms, rx_t)) { est.quat_xyzw = m.quat_flu_frd; est.ang_vel_w = m.ang_vel_flu; }
            }
          }
        }
      }
      const double now = mono_s();
      if (has_peer && now - hb_tx >= 1.0) { tx(mavlink2::encode_gcs_heartbeat(seq++)); hb_tx = now; }
      if (!has_peer || !in_offb) continue;
      auto hold = [&](const char* r) { if (in_offb && !in_rec && now - hold_tx >= 0.5) { std::cerr << "[nexus_policy] HOLD: " << r << "\n"; tx(mavlink2::encode_hold_command(seq++, exp_sys, mavlink2::kCompAutopilot, hold_conf++)); hold_tx = now; } };
      if (now - hb_rx > hb_timeout_s) guard.latch_fault(BreachReason::WatchdogTimeout, "heartbeat_timeout");
      if (!pos_clk.has || !att_clk.has) {
        if (now - offb_t > cfg.watchdog_timeout_s + 1e-9) guard.latch_fault(BreachReason::WatchdogTimeout, "missing telemetry in offboard");
        if (guard.breached()) { hold(guard.breach_detail().c_str()); } continue;
      }
      const double oldest_t = std::min(pos_clk.sample_t, att_clk.sample_t);
      if (now - oldest_t > cfg.watchdog_timeout_s + 1e-9) guard.latch_fault(BreachReason::WatchdogTimeout, "observation watchdog exceeded");
      if (guard.breached()) { hold(guard.breach_detail().c_str()); continue; }
      if (now - step_t < 0.02) continue;
      step_t = now; est.time_s = oldest_t;
      if (const auto sv = guard.check_state(est, now); !sv.safe) { hold(sv.detail.c_str()); continue; }
      Action4 act{}; const auto obs = build_ctbr_observation(est, goal_w, policy.include_prev_action() ? &prev : nullptr);
      if (!policy.infer(obs.data(), obs.size(), act)) { hold(guard.latch_fault(BreachReason::PolicyFailure, "onnx_error").detail.c_str()); continue; }
      const double now_post = mono_s(); const auto v = guard.filter_action(act, now_post);
      if (!v.safe || v.fallback_hold) { hold(v.detail.c_str()); continue; }
      prev = v.applied_action; tx(mavlink2::encode_set_attitude_target(seq++, static_cast<uint32_t>(std::fmod((now_post - t0) * 1000.0, 4294967296.0)), exp_sys, mavlink2::kCompAutopilot, v.command));
    }
    if (has_peer && in_offb && !in_rec) tx(mavlink2::encode_hold_command(seq++, exp_sys, mavlink2::kCompAutopilot, hold_conf++));
    ::close(fd); return 0;
  } catch (const std::exception& e) { std::cerr << "[nexus_policy] error: " << e.what() << "\n"; return 2; }
}
