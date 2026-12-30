#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include "nexus_policy/safety_guard.hpp"
namespace nexus_policy::mavlink2 {
inline constexpr uint8_t kStxV2 = 0xFD, kCompAutopilot = 1, kCrcHb = 50, kCrcAttQ = 246, kCrcLocPos = 185, kCrcCmdLong = 152, kCrcSetAtt = 49, kCrcExtSys = 130;
inline constexpr uint32_t kMsgHb = 0, kMsgAttQ = 31, kMsgLocPos = 32, kMsgCmdLong = 76, kMsgSetAtt = 82, kMsgExtSys = 245;
inline void crc_accum(uint8_t b, uint16_t& crc) noexcept {
  uint8_t t = static_cast<uint8_t>(b ^ (crc & 0xFFu)); t ^= static_cast<uint8_t>(t << 4);
  crc = static_cast<uint16_t>((crc >> 8) ^ (static_cast<uint16_t>(t) << 8) ^ (static_cast<uint16_t>(t) << 3) ^ (t >> 4));
}
template <typename T> inline void put_le(uint8_t* d, T v) noexcept { std::memcpy(d, &v, sizeof(T)); }
template <typename T> inline T get_le(const uint8_t* s) noexcept { T v{}; std::memcpy(&v, s, sizeof(T)); return v; }
inline bool px4_is_armed(uint8_t bm) noexcept { return (bm & 0x80u) != 0u; }
inline bool px4_is_offboard(uint32_t cm) noexcept { return ((cm >> 16) & 0xFFu) == 6u; }
inline bool px4_is_hold(uint32_t cm) noexcept { return ((cm >> 16) & 0xFFu) == 4u && ((cm >> 24) & 0xFFu) == 3u; }
inline bool px4_is_recovery(uint32_t cm) noexcept { const uint32_t s = (cm >> 24) & 0xFFu; return ((cm >> 16) & 0xFFu) == 4u && (s == 5u || s == 6u); }
struct StreamClock {
  bool has = false, fresh = false; uint32_t last_ms = 0; double last_rx_s = 0.0, last_dms_s = 0.0;
  bool update(uint32_t boot_ms, double rx_s, bool allow_reboot = false) noexcept {
    if (!std::isfinite(rx_s)) return false;
    if (!has) { has = fresh = true; last_ms = boot_ms; last_rx_s = rx_s; last_dms_s = 0.0; return true; }
    const int32_t dms = static_cast<int32_t>(boot_ms - last_ms);
    if (dms <= 0) {
      if (allow_reboot && dms < -5000) { last_ms = boot_ms; last_rx_s = rx_s; last_dms_s = 0.0; fresh = true; return true; }
      return false;
    }
    last_ms = boot_ms; last_rx_s = rx_s; last_dms_s = static_cast<double>(dms) * 1e-3; fresh = true; return true;
  }
};
inline double stream_skew_s(const StreamClock& a, const StreamClock& b) noexcept { return std::abs(static_cast<double>(static_cast<int32_t>(a.last_ms - b.last_ms))) * 1e-3; }
inline std::vector<uint8_t> encode_frame(uint32_t id, uint8_t extra, uint8_t seq, uint8_t sys, uint8_t comp, const uint8_t* payload, std::size_t plen) {
  while (plen > 1 && payload[plen - 1] == 0) { --plen; }
  std::vector<uint8_t> out(12 + plen, 0);
  out[0] = kStxV2; out[1] = static_cast<uint8_t>(plen); out[4] = seq; out[5] = sys; out[6] = comp;
  out[7] = static_cast<uint8_t>(id); out[8] = static_cast<uint8_t>(id >> 8); out[9] = static_cast<uint8_t>(id >> 16);
  if (plen > 0) std::memcpy(&out[10], payload, plen);
  uint16_t crc = 0xFFFFu; for (std::size_t i = 1; i < 10 + plen; ++i) { crc_accum(out[i], crc); }
  crc_accum(extra, crc); out[10 + plen] = static_cast<uint8_t>(crc); out[11 + plen] = static_cast<uint8_t>(crc >> 8); return out;
}
inline std::vector<uint8_t> encode_onboard_heartbeat(uint8_t seq, uint8_t sys = 255, uint8_t comp = 240) {
  uint8_t p[9] = {}; p[4] = 18; p[5] = 8; p[8] = 3; return encode_frame(kMsgHb, kCrcHb, seq, sys, comp, p, sizeof(p));
}
inline std::vector<uint8_t> encode_set_attitude_target(uint8_t seq, uint32_t boot_ms, uint8_t ts, uint8_t tc, const CtbrCommand& c, uint8_t sys = 255, uint8_t comp = 240) {
  uint8_t p[39] = {}; put_le<uint32_t>(p, boot_ms); put_le<float>(p + 4, 1.0f);
  put_le<float>(p + 20, static_cast<float>(c.roll_rate)); put_le<float>(p + 24, static_cast<float>(c.pitch_rate));
  put_le<float>(p + 28, static_cast<float>(c.yaw_rate)); put_le<float>(p + 32, static_cast<float>(c.thrust));
  p[36] = ts; p[37] = tc; p[38] = 128; return encode_frame(kMsgSetAtt, kCrcSetAtt, seq, sys, comp, p, sizeof(p));
}
inline std::vector<uint8_t> encode_hold_command(uint8_t seq, uint8_t ts, uint8_t tc, uint8_t conf = 0, uint8_t sys = 255, uint8_t comp = 240) {
  uint8_t p[33] = {}; put_le<float>(p, 1.0f); put_le<float>(p + 4, 4.0f); put_le<float>(p + 8, 3.0f);
  put_le<uint16_t>(p + 28, 176); p[30] = ts; p[31] = tc; p[32] = conf; return encode_frame(kMsgCmdLong, kCrcCmdLong, seq, sys, comp, p, sizeof(p));
}
struct ParsedMessage {
  bool valid = false; uint32_t msgid = 0, time_boot_ms = 0, custom_mode = 0;
  uint8_t sysid = 0, compid = 0, mav_type = 0, autopilot = 0, base_mode = 0, landed_state = 0;
  Vec3 pos_flu{}, vel_flu{}, ang_vel_flu{}; QuatXYZW quat_flu_frd{1, 0, 0, 0};
};
inline std::size_t parse_frame(const uint8_t* buf, std::size_t len, ParsedMessage& out, const Vec3& origin_w = {0.0, 0.0, 0.0}) noexcept {
  out = {};
  if (!buf || len < 12 || buf[0] != kStxV2 || (buf[2] & ~0x01u) != 0) return 0;
  const std::size_t plen = buf[1], total = 12 + plen + ((buf[2] & 0x01u) ? 13 : 0);
  if (len < total) return 0;
  const uint32_t id = static_cast<uint32_t>(buf[7]) | (static_cast<uint32_t>(buf[8]) << 8) | (static_cast<uint32_t>(buf[9]) << 16);
  uint8_t extra = 0; std::size_t max_p = 0;
  if (id == kMsgHb) { extra = kCrcHb; max_p = 9; } else if (id == kMsgLocPos) { extra = kCrcLocPos; max_p = 28; }
  else if (id == kMsgAttQ) { extra = kCrcAttQ; max_p = 48; } else if (id == kMsgExtSys) { extra = kCrcExtSys; max_p = 2; } else return total;
  if (plen > max_p) return 0;
  uint16_t crc = 0xFFFFu; for (std::size_t i = 1; i < 10 + plen; ++i) { crc_accum(buf[i], crc); }
  crc_accum(extra, crc);
  if (crc != (static_cast<uint16_t>(buf[10 + plen]) | (static_cast<uint16_t>(buf[11 + plen]) << 8))) return 0;
  uint8_t p[48] = {}; if (plen > 0) std::memcpy(p, buf + 10, plen);
  out.valid = true; out.msgid = id; out.sysid = buf[5]; out.compid = buf[6];
  if (id == kMsgHb) { out.custom_mode = get_le<uint32_t>(p); out.mav_type = p[4]; out.autopilot = p[5]; out.base_mode = p[6]; }
  else if (id == kMsgExtSys) { out.landed_state = p[1]; }
  else if (id == kMsgLocPos) {
    out.time_boot_ms = get_le<uint32_t>(p);
    out.pos_flu = {origin_w[0] + get_le<float>(p + 4), origin_w[1] - static_cast<double>(get_le<float>(p + 8)), origin_w[2] - static_cast<double>(get_le<float>(p + 12))};
    out.vel_flu = {get_le<float>(p + 16), -static_cast<double>(get_le<float>(p + 20)), -static_cast<double>(get_le<float>(p + 24))};
  } else if (id == kMsgAttQ) {
    out.time_boot_ms = get_le<uint32_t>(p);
    const double q1 = get_le<float>(p + 4), q2 = get_le<float>(p + 8), q3 = get_le<float>(p + 12), q4 = get_le<float>(p + 16);
    const double wx = get_le<float>(p + 20), wy = get_le<float>(p + 24), wz = get_le<float>(p + 28);
    out.quat_flu_frd = {q1, -q4, q3, -q2};
    if (const double qn = std::sqrt(q1 * q1 + q2 * q2 + q3 * q3 + q4 * q4); qn > 1e-6) {
      const double x = q1 / qn, y = -q4 / qn, z = q3 / qn, w = -q2 / qn;
      out.ang_vel_flu = {(1.0 - 2.0 * (y * y + z * z)) * wx + 2.0 * (x * y - z * w) * wy + 2.0 * (x * z + y * w) * wz,
                         2.0 * (x * y + z * w) * wx + (1.0 - 2.0 * (x * x + z * z)) * wy + 2.0 * (y * z - x * w) * wz,
                         2.0 * (x * z - y * w) * wx + 2.0 * (y * z + x * w) * wy + (1.0 - 2.0 * (x * x + y * y)) * wz};
    }
  }
  return total;
}
}  // namespace nexus_policy::mavlink2
