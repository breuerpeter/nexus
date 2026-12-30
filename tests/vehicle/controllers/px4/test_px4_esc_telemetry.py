"""Wire-level and unit tests for PX4 ``ESC_INFO`` / ``ESC_STATUS`` telemetry and obstacle-distance polish."""

from __future__ import annotations

import math
import struct
import types

import numpy as np
import pytest

from nexus_uav._src.core import schema as sc
from nexus_uav._src.core.errors import RunError
from nexus_uav._src.vehicle.controllers.px4 import controller as ctrl
from tests.vehicle.controllers.px4.test_px4_avionics import _Producer, _run_wire, _wire_ctrl

pytestmark = [pytest.mark.usefixtures("warp_cpu"), pytest.mark.xdist_group("px4_ports")]
_INFO_S, _STAT_S = struct.Struct("<Q4IH4H4hBBBB"), struct.Struct("<Q4i4f4fB")


def _ep(sig: str, rows: list, name: str) -> _Producer:
    return _Producer(sig, sc.EscSample, rows, shape=(1,), name=name)


def _decode_esc(buf: bytes) -> list[tuple]:
    """Parse raw MAVLink v2 bytes and check Cyclic Redundancy Check (CRC) for ``ESC_INFO`` / ``ESC_STATUS``."""
    out, i = [], 0
    while i < len(buf):
        if buf[i] != 0xFD:
            i += 1
            continue
        if i + 10 > len(buf) or (end := i + 12 + buf[i + 1] + (13 if buf[i + 2] & 1 else 0)) > len(buf):
            break
        fr = buf[i:end]
        plen, msgid = fr[1], fr[7] | (fr[8] << 8) | (fr[9] << 16)
        if msgid in (290, 291):
            crc = ctrl.mavutil.mavlink.x25crc(fr[1 : 10 + plen])
            crc.accumulate(bytes([251 if msgid == 290 else 10]))
            assert struct.unpack_from("<H", fr, 10 + plen)[0] == crc.crc
            st = _INFO_S if msgid == 290 else _STAT_S
            u = st.unpack(fr[10 : 10 + plen].ljust(st.size, b"\x00"))
            rec = (
                ("I", u[14], u[15], u[16], u[17], u[5], list(u[6:10]), list(u[1:5]), list(u[10:14]))
                if msgid == 290
                else ("S", u[13], list(u[1:5]), list(u[5:9]), list(u[9:13]))
            )
            out.append(rec)
        i = end
    return out


def _run_esc(*producers, ticks: int, pre_attach: bool = True) -> list[tuple]:
    raw = bytearray()
    _run_wire(*producers, ticks=ticks, pre_attach=pre_attach, raw_out=raw)
    return _decode_esc(bytes(raw))


def test_esc_quad_octo_hexa_and_indexed_wire_packing() -> None:
    """Packs quadcopter, offline/fault, octocopter, hexacopter, sparse indexed, and unwired ESC telemetry."""
    assert _run_esc(ticks=3) == []
    rows = [
        [(0.0, 5000.0, 24.5, 8.2, 42.5, 1, 0, 0), None, (0.008, 5100.0, 24.2, 8.5, 43.0, 1, 0, 0)],
        [(0.0, -4900.0, 24.4, 8.0, 41.25, 1, 0, 0), None, (0.008, -4800.0, 24.1, 9.1, 55.0, 1, 0x04, 7)],
        [(0.0, 5050.0, 24.5, 8.1, 40.0, 1, 0, 0), None, (0.008, 5050.0, 24.3, 8.1, math.nan, 1, 0, 0)],
        [(0.0, 5020.0, 24.5, 8.3, 44.0, 1, 0, 0), None, (0.008, 0.0, 0.0, 0.0, 35.0, 0, 0x01, 2)],
    ]
    i0, s0, i1, s1 = _run_esc(*(_ep("esc", r, f"e{k}") for k, r in enumerate(rows)), ticks=3)
    assert i0 == ("I", 0, 4, 4, 0x0F, 1, [0, 0, 0, 0], [0, 0, 0, 0], [4250, 4125, 4000, 4400])
    assert s0[:3] == ("S", 0, [5000, -4900, 5050, 5020])
    assert s0[3] == pytest.approx([24.5, 24.4, 24.5, 24.5], abs=1e-4)
    assert s0[4] == pytest.approx([8.2, 8.0, 8.1, 8.3], abs=1e-4)
    assert i1 == ("I", 0, 4, 4, 0x07, 2, [0, 4, 0, 1], [0, 7, 0, 2], [4300, 5500, 32767, 32767])
    assert s1[:3] == ("S", 0, [5100, -4800, 5050, 0])

    pre = _run_esc(_ep("esc", [(0.0, 3000.0, 22.0, 4.0, 30.0, 1, 0, 0)], "e0"), ticks=1, pre_attach=False)
    assert [f[0] for f in pre] == ["I", "S"] and pre[0][4] == 0x01

    octo = []
    for k in range(8):
        r2 = (0.004, 0.0, 0.0, 0.0, 25.0, 0, 0, k) if k == 5 else None
        octo.append(_ep("esc", [(0.0, 4000.0 + k * 100.0, 48.0, 5.0 + k, 30.0 + k, 1, 0, k), r2], f"e{k}"))
    fr = _run_esc(*octo, ticks=2)
    assert [(f[0], f[1]) for f in fr] == [("I", 0), ("S", 0), ("I", 4), ("S", 4), ("I", 4), ("S", 4)]
    assert (fr[0][2], fr[0][4], fr[2][2], fr[2][4]) == (8, 0xFF, 8, 0xFF)
    assert fr[3][2] == [4400, 4500, 4600, 4700] and fr[4][4] == 0xDF and fr[4][8] == [3400, 32767, 3600, 3700]

    hf = _run_esc(*(_ep("esc", [(0.0, 3500.0, 24.0, 6.0, 32.0, 1, 0, 0)], f"e{k}") for k in range(6)), ticks=1)
    assert (hf[2][2], hf[2][4], hf[2][8], hf[3][2]) == (6, 0x3F, [3200, 3200, 32767, 32767], [3500, 3500, 0, 0])

    sp = (
        _ep("esc0", [(0.0, 5000.0, 24.0, 5.0, 31.0, 1, 0, 0)], "m0"),
        _ep("esc1", [(0.0, 5100.0, 24.0, 5.0, 32.0, 1, 0, 0)], "m1"),
        _ep("esc3", [(0.0, 5300.0, 24.0, 5.0, 34.0, 1, 0, 0)], "m3"),
    )
    sf = _run_esc(*sp, ticks=1)
    assert (sf[0][2], sf[0][4], sf[0][8], sf[1][2]) == (4, 0x0B, [3100, 3200, 32767, 3400], [5000, 5100, 0, 5300])


def test_esc_failures_wiring_checks_and_obstacle_round4_polish() -> None:
    """Atomic ESC validation, wiring rejections, and Round 4 obstacle-distance polish checks."""
    for bad_conn in (True, -1, 256):
        with pytest.raises(ValueError, match="esc_connection_type"):
            ctrl.Px4MavlinkController(esc_connection_type=bad_conn)
    sent: list[str] = []

    def _boom(**kw):
        raise AssertionError("must fail before recv")

    ns = types.SimpleNamespace(
        target_system=0,
        target_component=0,
        hil_sensor_send=lambda *a: sent.append("H"),
        send=lambda m: sent.append("E"),
    )
    ns.mav, ns.recv_match = ns, _boom
    bad_e, c, t0 = _ep("esc", [], "e0"), ctrl.Px4MavlinkController(), sc.SimTime(0, 0)
    _wire_ctrl(c, bad_e)
    c.mav = c.proto = ns
    for row, pat in (
        ((0.0, math.nan, 24.0, 5.0, 30.0, 1, 0, 0), r"esc\.rpm"),
        ((0.0, 5000.0, math.inf, 5.0, 30.0, 1, 0, 0), r"esc\.voltage"),
        ((0.0, 5000.0, 24.0, math.nan, 30.0, 1, 0, 0), r"esc\.current"),
        ((0.0, 5000.0, 24.0, 5.0, math.inf, 1, 0, 0), r"esc\.temperature"),
        ((math.inf, 5000.0, 24.0, 5.0, 30.0, 1, 0, 0), r"esc\.time"),
    ):
        bad_e.out.write([row])
        with pytest.raises(RunError, match=pat):
            c.exchange(t0, timeout=0.1)
    assert not (sent or c._esc_sent or c._esc_pending or c._esc_counter)
    for prods, pat in (
        ([_ep("esc", [], "a"), _ep("esc0", [], "b")], "not both"),
        ([_ep("esc", [], f"e{k}") for k in range(9)], "at most 8"),
    ):
        cx = ctrl.Px4MavlinkController()
        _wire_ctrl(cx, *prods)
        cx.mav = cx.proto = ns
        with pytest.raises(RunError, match=pat):
            cx.exchange(t0, timeout=0.1)

    proj, ts, az0 = sc.lidar_scan_to_obstacle_distance, np.zeros(1, np.int64), np.array([0.0], np.float32)
    s_unm = sc.LidarScan(np.array([[45.0], [0.0]], np.float32), np.array([0.0, 5.0], np.float32), az0, ts)
    s_sub = sc.LidarScan(np.array([[45.0], [0.15]], np.float32), np.array([0.0, 0.0], np.float32), az0, ts)
    s_hi = sc.LidarScan(np.array([[45.0], [0.2]], np.float32), np.array([0.0, 60.0], np.float32), az0, ts)
    assert proj(s_unm, max_distance_m=40.0).distances_cm[0] == 65535
    assert proj(s_sub, min_distance_m=0.3, max_distance_m=40.0).distances_cm[0] == 65535
    assert proj(s_hi, min_distance_m=0.3, max_distance_m=40.0, z_min_m=-0.1, z_max_m=0.1).distances_cm[0] == 4001
    assert proj(s_hi, min_distance_m=0.3, max_distance_m=40.0, frame=np.int32(12)).frame == 12

    o = sc.ObstacleDistance(0.0, np.full(72, 65535, np.uint16), np.int64(20), np.uint16(4000), frame=np.int32(12))
    p1 = _Producer("obstacle_distance", sc.ObstacleDistance, [o], name="o1")
    p2 = _Producer("obstacle_distance", sc.ObstacleDistance, [o], name="o2")
    c_obs = ctrl.Px4MavlinkController()
    _wire_ctrl(c_obs, p1, p2)
    p1.sample_wp(None, t0)
    p2.sample_wp(None, t0)
    armed = types.SimpleNamespace(controls=[0.5] * 16, mode=1 | 128)
    c_obs.mav = c_obs.proto = types.SimpleNamespace(hil_sensor_send=lambda *a: None, recv_match=lambda **kw: armed)
    c_obs._obs_mav, calls = ctrl.mavutil.mavlink.MAVLink(None), []
    c_obs._obs_sock = types.SimpleNamespace(
        sendto=lambda pkt, _d: (_ for _ in ()).throw(OSError("boom")) if len(calls) == 1 else calls.append(pkt)
    )
    with pytest.raises(OSError, match="boom"):
        c_obs.exchange(t0, timeout=0.1)
    assert c_obs._obs_sent == {("obs", 0): 0.0} and c_obs._obs_mav.seq == 1
