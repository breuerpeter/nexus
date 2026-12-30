#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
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
  if (!(is >> o[0] >> c1 >> o[1] >> c2 >> o[2]) || c1 != ',' || c2 != ',' || !is.eof() ||
      !std::isfinite(o[0]) || !std::isfinite(o[1]) || !std::isfinite(o[2])) throw std::invalid_argument("bad vec3: " + s);
  return o;
}
}  // namespace
int main(int argc, char** argv) {
  using namespace nexus_policy;
  try {
    std::string policy_path, bind_spec = default_bind(); uint8_t exp_sys = default_sysid();
    Vec3 goal_w{0.0, 0.0, 2.5}, origin_w{0.0, 0.0, 0.0}; SafetyConfig cfg; double hb_timeout_s = 2.0; bool smoke = false;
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
      else if (a == "--goal") goal_w = parse_v3(next("--goal")); else if (a == "--origin-xyz") origin_w = parse_v3(next("--origin-xyz"));
      else if (a == "--min-xyz") cfg.min_xyz = parse_v3(next("--min-xyz"));
      else if (a == "--max-xyz") cfg.max_xyz = parse_v3(next("--max-xyz")); else if (a == "--smoke-test") smoke = true;
      else if (a == "--help" || a == "-h") { std::cout << "Usage: nexus_policy_runner --policy <policy.onnx> [--bind host:port] [--sysid N] [--goal x,y,z] [--origin-xyz x,y,z] [--min-xyz x,y,z] [--max-xyz x,y,z] [--max-tilt deg] [--max-speed m_s] [--max-brake m_s2] [--omega-max r_s] [--thrust-to-weight r] [--hover-thrust f] [--action-clip f] [--max-rate-slew r_s2] [--max-thrust-slew f_s] [--watchdog-s s] [--hb-timeout-s s] [--smoke-test]\n"; return 0; }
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
#ifndef SO_TIMESTAMP
#error "SO_TIMESTAMP is required for kernel packet timestamps"
#endif
    int ts_on = 1;
    if (::setsockopt(fd, SOL_SOCKET, SO_TIMESTAMP, &ts_on, sizeof(ts_on)) < 0) { ::close(fd); throw std::runtime_error("setsockopt(SO_TIMESTAMP) failed"); }
    sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_port = htons(port);
    if (host.empty() || host == "0.0.0.0" || host == "*") addr.sin_addr.s_addr = INADDR_ANY;
    else if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) { ::close(fd); throw std::invalid_argument("bad bind IP"); }
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) { ::close(fd); throw std::runtime_error("bind() failed"); }
    std::signal(SIGINT, on_signal); std::signal(SIGTERM, on_signal);
    sockaddr_in peer{}; bool has_peer = false, has_hb = false, armed = false, in_offb = false, in_hold = false, armed_guard = false, has_landed = false, offb_wait_init = false;
    uint8_t seq = 0, hold_conf = 0, landed_state = 0;
    StateEstimate est{}; Action4 prev{0, 0, 0, 0}; mavlink2::StreamClock pos_clk{}, att_clk{};
    double hb_rx = 0, hb_tx = 0, step_t = 0, hold_tx = 0, offb_t = 0, breach_t = 0, landed_rx = 0; const double t0 = mono_s();
    auto same_peer = [&](const sockaddr_in& s) { return has_peer && s.sin_addr.s_addr == peer.sin_addr.s_addr && s.sin_port == peer.sin_port; };
    auto in_air = [&](double t) { return has_landed && landed_state == 2u && (t - landed_rx) <= hb_timeout_s; };
    auto mark_breach = [&](double t) { if (guard.breached() && breach_t == 0.0) breach_t = t; };
    auto mode_allow_hold = [&](double t) {
      return has_peer && has_hb && armed && (t - hb_rx) <= hb_timeout_s && (in_offb || (in_hold && armed_guard && hb_rx <= breach_t));
    };
    auto tx = [&](const std::vector<uint8_t>& p) -> bool {
      return has_peer && ::sendto(fd, p.data(), p.size(), 0, reinterpret_cast<const sockaddr*>(&peer), sizeof(peer)) == static_cast<ssize_t>(p.size());
    };
    auto check_tel = [&](mavlink2::StreamClock& clk, uint32_t bms, double rx_t, double now_m, const char* msg) -> bool {
      if (in_offb && offb_wait_init && (rx_t - offb_t > cfg.watchdog_timeout_s + 1e-9 || now_m - offb_t > cfg.watchdog_timeout_s + 1e-9)) {
        guard.latch_fault(BreachReason::WatchdogTimeout, "offboard startup telemetry timeout"); mark_breach(now_m);
      }
      const double crx = (clk.has && rx_t < clk.last_rx_s) ? clk.last_rx_s : rx_t;
      const bool act = armed_guard && clk.fresh;
      if (act && crx - clk.last_rx_s > cfg.watchdog_timeout_s + 1e-9) { guard.latch_fault(BreachReason::WatchdogTimeout, msg); mark_breach(now_m); }
      if (!clk.update(bms, crx, !armed)) return false;
      if (act && clk.last_dms_s > cfg.watchdog_timeout_s + 1e-9) { guard.latch_fault(BreachReason::WatchdogTimeout, msg); mark_breach(now_m); }
      return true;
    };
    auto check_active_sample = [&](double now_m) {
      if (!armed_guard || !pos_clk.fresh || !att_clk.fresh) return;
      if (in_offb && offb_wait_init) offb_wait_init = false;
      if (mavlink2::stream_skew_s(pos_clk, att_clk) > cfg.watchdog_timeout_s + 1e-9) {
        guard.latch_fault(BreachReason::WatchdogTimeout, "cross-stream timestamp skew"); mark_breach(now_m); return;
      }
      est.time_s = std::min(pos_clk.last_rx_s, att_clk.last_rx_s); guard.check_state(est, now_m); mark_breach(now_m);
    };
    auto drain_rx = [&]() -> bool {
      for (int pkts = 0; pkts < 512; ++pkts) {
        uint8_t buf[4096]; alignas(cmsghdr) char cbuf[128]; sockaddr_in src{};
        iovec iov{buf, sizeof(buf)}; msghdr msg{};
        msg.msg_name = &src; msg.msg_namelen = sizeof(src); msg.msg_iov = &iov; msg.msg_iovlen = 1;
        msg.msg_control = cbuf; msg.msg_controllen = sizeof(cbuf);
        const ssize_t n = ::recvmsg(fd, &msg, MSG_DONTWAIT);
        if (n < 0) { if (errno == EINTR) continue; return errno == EAGAIN || errno == EWOULDBLOCK; }
        if (n == 0 || (msg.msg_flags & MSG_TRUNC)) continue;
        const double now_m = mono_s();
        timespec rt{}; clock_gettime(CLOCK_REALTIME, &rt);
        bool have_ts = false; double rx_t = 0.0;
        for (cmsghdr* c = CMSG_FIRSTHDR(&msg); c; c = CMSG_NXTHDR(&msg, c)) {
          if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_TIMESTAMP && c->cmsg_len >= CMSG_LEN(sizeof(timeval))) {
            timeval ptv{}; std::memcpy(&ptv, CMSG_DATA(c), sizeof(ptv));
            const double age = (rt.tv_sec - ptv.tv_sec) + (rt.tv_nsec * 1e-9 - ptv.tv_usec * 1e-6);
            if (std::isfinite(age) && age >= 0.0 && age < 3600.0) { rx_t = now_m - age; have_ts = true; }
          }
        }
        if (!have_ts) { if (armed_guard) { guard.latch_fault(BreachReason::WatchdogTimeout, "untrusted packet timestamp"); mark_breach(now_m); } continue; }
        for (std::size_t off = 0; off < static_cast<std::size_t>(n);) {
          mavlink2::ParsedMessage m{}; const std::size_t used = mavlink2::parse_frame(buf + off, static_cast<std::size_t>(n) - off, m, origin_w);
          if (used == 0) { ++off; continue; } off += used;
          if (!m.valid || m.sysid != exp_sys || m.compid != mavlink2::kCompAutopilot) continue;
          if (m.msgid == mavlink2::kMsgHb && m.mav_type != 6 && m.mav_type != 18 && m.autopilot != 8) {
            if (!has_peer) { peer = src; has_peer = true; } if (!same_peer(src)) continue;
            hb_rx = has_hb ? std::max(hb_rx, rx_t) : rx_t; has_hb = true;
            const bool was_armed_offb = armed && in_offb;
            armed = mavlink2::px4_is_armed(m.base_mode);
            in_offb = armed && mavlink2::px4_is_offboard(m.custom_mode);
            in_hold = armed && mavlink2::px4_is_hold(m.custom_mode);
            if (!armed) { armed_guard = offb_wait_init = has_landed = false; landed_state = 0; landed_rx = 0.0; guard.reset(); breach_t = 0.0; prev = {0, 0, 0, 0}; }
            else if (!was_armed_offb && in_offb) {
              if (!armed_guard) { guard.reset(); breach_t = 0.0; armed_guard = true; }
              prev = {0, 0, 0, 0}; offb_t = rx_t; hold_tx = 0.0; step_t = 0.0;
              pos_clk.fresh = pos_clk.has && (now_m - pos_clk.last_rx_s <= cfg.watchdog_timeout_s + 1e-9);
              att_clk.fresh = att_clk.has && (now_m - att_clk.last_rx_s <= cfg.watchdog_timeout_s + 1e-9);
              offb_wait_init = !pos_clk.fresh || !att_clk.fresh;
              if (offb_wait_init && now_m - offb_t > cfg.watchdog_timeout_s + 1e-9) { guard.latch_fault(BreachReason::WatchdogTimeout, "offboard startup telemetry timeout"); mark_breach(now_m); }
              if (pos_clk.fresh) { guard.check_position(est.position, est.lin_vel_w); mark_breach(now_m); }
              if (att_clk.fresh) { guard.check_attitude(est.quat_xyzw, est.ang_vel_w); mark_breach(now_m); }
              check_active_sample(now_m);
            } else if (!in_offb && !in_hold) { offb_wait_init = false; }
          } else if (same_peer(src) && m.msgid == mavlink2::kMsgExtSys) { has_landed = true; landed_state = m.landed_state; landed_rx = std::max(landed_rx, rx_t); }
          else if (same_peer(src) && m.msgid == mavlink2::kMsgLocPos && check_tel(pos_clk, m.time_boot_ms, rx_t, now_m, "position telemetry gap")) {
            est.position = m.pos_flu; est.lin_vel_w = m.vel_flu;
            if (armed_guard) { guard.check_position(est.position, est.lin_vel_w); mark_breach(now_m); check_active_sample(now_m); }
          } else if (same_peer(src) && m.msgid == mavlink2::kMsgAttQ && check_tel(att_clk, m.time_boot_ms, rx_t, now_m, "attitude telemetry gap")) {
            est.quat_xyzw = m.quat_flu_frd; est.ang_vel_w = m.ang_vel_flu;
            if (armed_guard) { guard.check_attitude(est.quat_xyzw, est.ang_vel_w); mark_breach(now_m); check_active_sample(now_m); }
          }
        }
      }
      pollfd pf{fd, POLLIN, 0}; return ::poll(&pf, 1, 0) <= 0;
    };
    auto hold = [&](std::string r) {
      if (!drain_rx()) return;
      const double t = mono_s();
      if (mode_allow_hold(t) && t - hold_tx >= 0.5) {
        std::cerr << "[nexus_policy] HOLD: " << r << "\n";
        if (tx(mavlink2::encode_hold_command(seq++, exp_sys, mavlink2::kCompAutopilot, hold_conf++))) hold_tx = t;
      }
    };
    auto latch_hold = [&](BreachReason r, const char* d, double t) { guard.latch_fault(r, d); mark_breach(t); hold(guard.breach_detail()); };
    auto emit_step = [&](double now, double oldest_t) {
      const bool was_offb = in_offb; step_t = now; est.time_s = oldest_t;
      if (const auto sv = guard.check_state(est, now); !sv.safe) { mark_breach(mono_s()); hold(sv.detail); return; }
      Action4 act{}; const auto obs = build_ctbr_observation(est, goal_w, policy.include_prev_action() ? &prev : nullptr);
      if (!policy.infer(obs.data(), obs.size(), act)) { latch_hold(BreachReason::PolicyFailure, "onnx_error", mono_s()); return; }
      const bool drained = drain_rx(); if (g_stop) return; const double np = mono_s();
      if (!armed || !armed_guard || (!in_offb && (!in_hold || !in_air(np)))) return;
      if (!has_hb || np - hb_rx > hb_timeout_s) { guard.latch_fault(BreachReason::WatchdogTimeout, "heartbeat_timeout"); mark_breach(np); return; }
      if (!drained || (!was_offb && in_offb)) return;
      if (guard.breached()) { mark_breach(np); hold(guard.breach_detail()); return; }
      if (!pos_clk.fresh || !att_clk.fresh || mavlink2::stream_skew_s(pos_clk, att_clk) > cfg.watchdog_timeout_s + 1e-9) {
        latch_hold(BreachReason::WatchdogTimeout, "telemetry lost or skewed during inference", np); return;
      }
      const double cur_oldest = std::min(pos_clk.last_rx_s, att_clk.last_rx_s); est.time_s = cur_oldest;
      if (const auto sv2 = guard.check_state(est, np); !sv2.safe) { mark_breach(np); hold(sv2.detail); return; }
      if (np - oldest_t > cfg.watchdog_timeout_s + 1e-9) { latch_hold(BreachReason::WatchdogTimeout, "inference exceeded watchdog", np); return; }
      const auto v = guard.filter_action(act, np, false); if (!v.safe || v.fallback_hold) { mark_breach(np); hold(v.detail); return; }
      if (!tx(mavlink2::encode_set_attitude_target(seq++, static_cast<uint32_t>(std::fmod((np - t0) * 1000.0, 4294967296.0)), exp_sys, mavlink2::kCompAutopilot, v.command))) {
        latch_hold(BreachReason::PolicyFailure, "udp send failed", mono_s()); return;
      }
      guard.commit_command(v.command, np, v.slew_clamped); prev = v.applied_action;
    };
    while (!g_stop) {
      pollfd pfd{fd, POLLIN, 0}; if (::poll(&pfd, 1, 5) > 0 && (pfd.revents & POLLIN)) drain_rx();
      const double now = mono_s(); if (has_peer && now - hb_tx >= 1.0) { tx(mavlink2::encode_onboard_heartbeat(seq++)); hb_tx = now; }
      if (!has_peer || !armed) continue;
      if (armed_guard && (in_offb || in_hold)) {
        if (!has_hb || now - hb_rx > hb_timeout_s) { guard.latch_fault(BreachReason::WatchdogTimeout, "heartbeat_timeout"); mark_breach(now); }
        if (in_offb && offb_wait_init && now - offb_t > cfg.watchdog_timeout_s + 1e-9) { guard.latch_fault(BreachReason::WatchdogTimeout, "offboard startup telemetry timeout"); mark_breach(now); }
        if (!pos_clk.fresh || !att_clk.fresh) {
          if ((in_offb ? (now - offb_t) : cfg.watchdog_timeout_s + 1.0) > cfg.watchdog_timeout_s + 1e-9 || guard.check_watchdog(now).fallback_hold) {
            guard.latch_fault(BreachReason::WatchdogTimeout, "missing telemetry"); mark_breach(now);
          }
          if (guard.breached()) { hold(guard.breach_detail()); } continue;
        }
        const double oldest_t = std::min(pos_clk.last_rx_s, att_clk.last_rx_s);
        if (now - oldest_t > cfg.watchdog_timeout_s + 1e-9) { guard.latch_fault(BreachReason::WatchdogTimeout, "observation watchdog exceeded"); mark_breach(now); }
        if (mavlink2::stream_skew_s(pos_clk, att_clk) > cfg.watchdog_timeout_s + 1e-9) { guard.latch_fault(BreachReason::WatchdogTimeout, "cross-stream timestamp skew"); mark_breach(now); }
        if (guard.breached()) { hold(guard.breach_detail()); continue; }
        if (!in_offb && !in_air(now)) continue;
        if (now - step_t >= 0.02) emit_step(now, oldest_t);
      } else if (in_hold && !armed_guard && in_air(now) && has_hb && now - hb_rx <= hb_timeout_s && pos_clk.has && att_clk.has && now - step_t >= 0.02) {
        const double oldest_t = std::min(pos_clk.last_rx_s, att_clk.last_rx_s);
        if (now - oldest_t <= cfg.watchdog_timeout_s + 1e-9 && mavlink2::stream_skew_s(pos_clk, att_clk) <= cfg.watchdog_timeout_s + 1e-9) {
          PositionGuard probe(cfg); StateEstimate pe = est; pe.time_s = oldest_t;
          if (probe.check_state(pe, now).safe) { guard.reset(); breach_t = 0.0; armed_guard = true; pos_clk.fresh = att_clk.fresh = true; emit_step(now, oldest_t); }
        }
      }
    }
    if (drain_rx()) {
      const double t = mono_s();
      if (has_peer && has_hb && armed && (t - hb_rx) <= hb_timeout_s && (in_offb || (in_hold && armed_guard))) {
        tx(mavlink2::encode_hold_command(seq++, exp_sys, mavlink2::kCompAutopilot, hold_conf++));
      }
    }
    ::close(fd); return 0;
  } catch (const std::exception& e) { std::cerr << "[nexus_policy] error: " << e.what() << "\n"; return 2; }
}
