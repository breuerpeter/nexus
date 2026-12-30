#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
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
bool parse_ep(std::string s, std::string& host, uint16_t& port) {
  for (const char* p : {"udpin://", "udpin:", "udp://", "udp:"}) { if (s.rfind(p, 0) == 0) { s = s.substr(std::strlen(p)); break; } }
  const auto c = s.rfind(':'); if (c == std::string::npos || c + 1 >= s.size()) return false;
  host = s.substr(0, c); char* end = nullptr; const long v = std::strtol(s.substr(c + 1).c_str(), &end, 10);
  if (!end || *end != '\0' || v < 1 || v > 65535) { return false; } port = static_cast<uint16_t>(v); return true;
}
std::string default_bind() {
  if (const char* u = std::getenv("NEXUS_PX4_OFFBOARD_URL"); u && *u) return u;
  if (const char* p = std::getenv("NEXUS_PORT_OFFBOARD"); p && *p) return std::string("0.0.0.0:") + p;
  return "0.0.0.0:14540";
}
bool parse_v3(const std::string& s, nexus_policy::Vec3& o) {
  char c1 = 0, c2 = 0; std::istringstream is(s); return static_cast<bool>(is >> o[0] >> c1 >> o[1] >> c2 >> o[2]) && c1 == ',' && c2 == ',' && is.eof();
}
}  // namespace

int main(int argc, char** argv) {
  using namespace nexus_policy;
  try {
    std::string policy_path, bind_spec = default_bind();
    Vec3 goal_w{0.0, 0.0, 2.5}; SafetyConfig cfg; double hb_timeout_s = 2.0; bool smoke = false;
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto next = [&](const char* f) { if (i + 1 >= argc) throw std::invalid_argument(f); return std::string(argv[++i]); };
      if (a == "--policy") policy_path = next("--policy");
      else if (a == "--bind") bind_spec = next("--bind");
      else if (a == "--goal") { if (!parse_v3(next("--goal"), goal_w)) throw std::invalid_argument("bad --goal"); }
      else if (a == "--hover-thrust") cfg.hover_thrust = parse_f(next("--hover-thrust"));
      else if (a == "--watchdog-s") cfg.watchdog_timeout_s = parse_f(next("--watchdog-s"));
      else if (a == "--hb-timeout-s") hb_timeout_s = parse_f(next("--hb-timeout-s"));
      else if (a == "--smoke-test") smoke = true;
      else if (a == "--help" || a == "-h") { std::cout << "Usage: nexus_policy_runner --policy <policy.onnx> [--bind host:port] [--goal x,y,z] [--smoke-test]\n"; return 0; }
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
    sockaddr_in peer{}; bool has_peer = false, has_pos = false, has_att = false;
    uint8_t t_sys = 1, t_comp = 1, seq = 0, hold_conf = 0; StateEstimate est{}; Action4 prev{0, 0, 0, 0};
    double pos_t = 0, att_t = 0, hb_rx = 0, hb_tx = 0, step_t = 0, hold_tx = 0; const double t0 = mono_s();
    auto tx = [&](const std::vector<uint8_t>& p) { if (has_peer) ::sendto(fd, p.data(), p.size(), 0, reinterpret_cast<const sockaddr*>(&peer), sizeof(peer)); };
    while (!g_stop) {
      pollfd pfd{fd, POLLIN, 0};
      if (::poll(&pfd, 1, 5) > 0 && (pfd.revents & POLLIN)) {
        uint8_t buf[1024]; sockaddr_in src{}; socklen_t slen = sizeof(src);
        const ssize_t n = ::recvfrom(fd, buf, sizeof(buf), 0, reinterpret_cast<sockaddr*>(&src), &slen);
        const double rx_t = mono_s();
        for (std::size_t off = 0; n > 0 && off < static_cast<std::size_t>(n);) {
          mavlink2::ParsedMessage m{}; const std::size_t used = mavlink2::parse_frame(buf + off, static_cast<std::size_t>(n) - off, m);
          if (used == 0) { ++off; continue; }
          off += used;
          if (m.msgid == mavlink2::kMsgHb && m.mav_type != 6 && m.autopilot != 8) {
            if (!has_peer) { peer = src; has_peer = true; t_sys = m.sysid; t_comp = m.compid; }
            if (m.sysid == t_sys && m.compid == t_comp) { peer = src; hb_rx = rx_t; }
          } else if (has_peer && m.sysid == t_sys && m.msgid == mavlink2::kMsgLocPos) { est.position = m.pos_flu; est.lin_vel_w = m.vel_flu; has_pos = true; pos_t = rx_t; }
          else if (has_peer && m.sysid == t_sys && m.msgid == mavlink2::kMsgAttQ) { est.quat_xyzw = m.quat_flu_frd; est.ang_vel_w = m.ang_vel_flu; has_att = true; att_t = rx_t; }
        }
      }
      const double now = mono_s();
      if (has_peer && now - hb_tx >= 1.0) { tx(mavlink2::encode_gcs_heartbeat(seq++)); hb_tx = now; }
      if (!has_peer || !has_pos || !has_att || now - step_t < 0.02) continue;
      step_t = now;
      auto hold = [&](const char* r) { if (now - hold_tx >= 0.5) { std::cerr << "[nexus_policy] HOLD: " << r << "\n"; tx(mavlink2::encode_hold_command(seq++, t_sys, t_comp, hold_conf++)); hold_tx = now; } };
      if (now - hb_rx > hb_timeout_s) guard.latch_fault(BreachReason::WatchdogTimeout, "heartbeat_timeout");
      if (const auto wd = guard.check_watchdog(now); wd.fallback_hold) { hold(wd.detail.c_str()); continue; }
      est.time_s = std::min(pos_t, att_t);
      if (const auto sv = guard.check_state(est, now); !sv.safe) { hold(sv.detail.c_str()); continue; }
      Action4 act{}; const auto obs = build_ctbr_observation(est, goal_w, policy.include_prev_action() ? &prev : nullptr);
      if (!policy.infer(obs.data(), obs.size(), act)) { hold(guard.latch_fault(BreachReason::PolicyFailure, "onnx_error").detail.c_str()); continue; }
      const auto v = guard.filter_action(act, now);
      if (!v.safe || v.fallback_hold) { hold(v.detail.c_str()); continue; }
      prev = v.applied_action;
      tx(mavlink2::encode_set_attitude_target(seq++, static_cast<uint32_t>(std::fmod((now - t0) * 1000.0, 4294967296.0)), t_sys, t_comp, v.command));
    }
    if (has_peer) tx(mavlink2::encode_hold_command(seq++, t_sys, t_comp, hold_conf++));
    ::close(fd); return 0;
  } catch (const std::exception& e) { std::cerr << "[nexus_policy] error: " << e.what() << "\n"; return 2; }
}
