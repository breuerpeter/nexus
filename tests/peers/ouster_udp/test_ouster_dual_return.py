"""Unit and live loopback tests for Ouster Firmware 3.x ``RNG19_RFL8_SIG16_NIR16_DUAL`` dual-return packets.

Verifies User Datagram Protocol (UDP) packet sizes, near-infrared ambient fields, and server round-trips.
"""

from __future__ import annotations

import json
import socket
import struct
import urllib.error
import urllib.request

import numpy as np
import pytest

from nexus_uav._src.core.schema import LidarScan
from nexus_uav._src.peers.ouster_udp import protocol as proto
from nexus_uav._src.peers.ouster_udp.server import OusterConfigState, OusterUdpServer, handle_tcp_command


def _dual_scan(
    *, channels: int = 16, width: int = 32, clockwise: bool = True, with_second: bool = True, use_ambient: bool = True
) -> LidarScan:
    elev = np.linspace(15.0, -15.0, channels, dtype=np.float32)
    az = ((-1.0 if clockwise else 1.0) * np.linspace(0.0, 360.0, width, endpoint=False, dtype=np.float32)).astype(
        np.float32
    )
    r1, i1 = np.zeros((channels, width), dtype=np.float32), np.zeros((channels, width), dtype=np.float32)
    r1[0, 0], i1[0, 0] = 5.123, 180.0
    r1[2, width // 4], i1[2, width // 4] = 12.5, 95.0
    r1[channels - 1, width - 1], i1[channels - 1, width - 1] = 700.0, 300.0  # clamps range + reflectivity
    amb = np.zeros((channels, width), dtype=np.uint16)
    amb[0, 0], amb[2, width // 4] = 1234, 5678
    col_ts = (2_000_000_000 + np.arange(width, dtype=np.int64) * 5_000).astype(np.int64)
    if with_second:
        r2, i2 = np.zeros((channels, width), dtype=np.float32), np.zeros((channels, width), dtype=np.float32)
        s2 = np.zeros((channels, width), dtype=np.uint16)
        r2[0, 0], i2[0, 0], s2[0, 0] = 14.789, 64.0, 2345
        r2[2, width // 4], i2[2, width // 4], s2[2, width // 4] = 28.0, 210.0, 4321
        r2[1, 0], i2[1, 0], s2[1, 0] = 0.0, 99.0, 999  # zero range suppresses return-2 refl/signal
    else:
        r2 = i2 = s2 = None
    return LidarScan(
        r1, elev, az, col_ts, intensity=i1, near_ir=None if use_ambient else amb, ambient=amb if use_ambient else None,
        ranges2_m=r2, intensities2=i2, signals2=s2,
    )  # fmt: skip


def _unpack_dual_channel(pkt: bytes, col_in_pkt: int, ch: int, pixels_per_col: int) -> tuple[int, ...]:
    stride = proto.COLUMN_HEADER_BYTES + pixels_per_col * proto.CHANNEL_BLOCK_BYTES_DUAL
    off = proto.PACKET_HEADER_BYTES + col_in_pkt * stride + proto.COLUMN_HEADER_BYTES + ch * proto.CHANNEL_BLOCK_BYTES_DUAL  # fmt: skip
    w0, w1, sig1, sig2, nir, res = struct.unpack_from("<IIHHHH", pkt, off)
    return (w0 & 0x7FFFF, (w0 >> 19) & 0x1F, (w0 >> 24) & 0xFF, w1 & 0x7FFFF, (w1 >> 19) & 0x1F, (w1 >> 24) & 0xFF, sig1, sig2, nir, res)  # fmt: skip


def _http_json(port: int, path: str, *, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


def test_dual_packet_sizes_and_bit_level_layout() -> None:
    """Checks exact Firmware 3.x ``RNG19_RFL8_SIG16_NIR16_DUAL`` byte sizes and 16-byte channel bitfields."""
    assert proto.CHANNEL_BLOCK_BYTES_DUAL == 16
    for h in (16, 32, 64, 128):
        hdr, ftr, c_hdr, cpp = proto.PACKET_HEADER_BYTES, proto.PACKET_FOOTER_BYTES, proto.COLUMN_HEADER_BYTES, proto.COLUMNS_PER_PACKET  # fmt: skip
        assert proto.lidar_packet_size(h, udp_profile_lidar=proto.LIDAR_PROFILE_DUAL) == hdr + cpp * (c_hdr + h * 16) + ftr  # fmt: skip
        assert proto.lidar_packet_size(h) == hdr + cpp * (c_hdr + h * 12) + ftr
    with pytest.raises(ValueError, match="udp_profile_lidar"):
        proto.lidar_packet_size(64, udp_profile_lidar="LEGACY")

    scan, sn = _dual_scan(channels=16, width=32), proto.parse_prod_sn("992200000042")
    pkts = proto.pack_lidar_packets(scan, frame_id=7, init_id=0xABCDEF, prod_sn=sn, udp_profile_lidar=proto.LIDAR_PROFILE_DUAL)  # fmt: skip
    assert len(pkts) == 2 and all(len(p) == proto.lidar_packet_size(16, udp_profile_lidar=proto.LIDAR_PROFILE_DUAL) for p in pkts)  # fmt: skip
    assert _unpack_dual_channel(pkts[0], 0, 0, 16) == (5123, 0, 180, 14789, 0, 64, 180, 2345, 1234, 0)
    assert _unpack_dual_channel(pkts[0], 0, 1, 16) == (0,) * 10
    assert _unpack_dual_channel(pkts[0], 8, 2, 16) == (12500, 0, 95, 28000, 0, 210, 95, 4321, 5678, 0)
    assert _unpack_dual_channel(pkts[1], 15, 15, 16) == (proto.MAX_RANGE_MM, 0, 255, 0, 0, 0, 300, 0, 0, 0)
    ccw = _dual_scan(channels=16, width=32, clockwise=False)
    ccw_pkts = proto.pack_lidar_packets(ccw, frame_id=8, init_id=1, prod_sn=sn, udp_profile_lidar=proto.LIDAR_PROFILE_DUAL)  # fmt: skip
    assert _unpack_dual_channel(ccw_pkts[0], 8, 2, 16) == (0,) * 10
    assert _unpack_dual_channel(ccw_pkts[1], 8, 2, 16) == (12500, 0, 95, 28000, 0, 210, 95, 4321, 5678, 0)


def test_dual_fallback_when_ranges2_none_and_validation() -> None:
    """Encodes zero second return when ``ranges2_m`` is ``None`` and rejects shape or profile mismatches."""
    scan_no2 = _dual_scan(channels=16, width=16, with_second=False, use_ambient=False)
    (pkt,) = proto.pack_lidar_packets(scan_no2, frame_id=1, init_id=1, prod_sn=1, udp_profile_lidar=proto.LIDAR_PROFILE_DUAL)  # fmt: skip
    assert len(pkt) == proto.lidar_packet_size(16, udp_profile_lidar=proto.LIDAR_PROFILE_DUAL)
    assert _unpack_dual_channel(pkt, 0, 0, 16) == (5123, 0, 180, 0, 0, 0, 180, 0, 1234, 0)

    r, r2, az16 = np.zeros((16, 16), np.float32), np.zeros((16, 16), np.float32), -np.linspace(0, 360, 16, endpoint=False, dtype=np.float32)  # fmt: skip
    r[0, 0], r2[0, 0] = 3.0, 6.0
    bare = LidarScan(r, np.linspace(-10, 10, 16, dtype=np.float32), az16, np.arange(16, dtype=np.int64), ranges2_m=r2)
    (bpkt,) = proto.pack_lidar_packets(bare, frame_id=1, init_id=1, prod_sn=1, udp_profile_lidar=proto.LIDAR_PROFILE_DUAL)  # fmt: skip
    assert _unpack_dual_channel(bpkt, 0, 0, 16) == (3000, 0, 128, 6000, 0, 128, 1000, 1000, 0, 0)
    el, ts = np.zeros(4, np.float32), np.zeros(16, np.int64)
    for field in ("ranges2_m", "intensities2", "signals2", "ambient"):
        with pytest.raises(ValueError, match=field):
            LidarScan(np.zeros((4, 16), np.float32), el, az16, ts, **{field: np.zeros((2, 16), np.float32)})
    conflict = LidarScan(np.zeros((4, 16), np.float32), el, az16, ts, near_ir=np.ones((4, 16), np.uint16), ambient=np.zeros((4, 16), np.uint16))  # fmt: skip
    with pytest.raises(ValueError, match="differing values"):
        proto.pack_lidar_packets(conflict, frame_id=1, init_id=1, prod_sn=1, udp_profile_lidar=proto.LIDAR_PROFILE_DUAL)


def test_metadata_config_reconfig_and_live_loopback_udp_http_server() -> None:
    """Propagates profile/grouping across metadata, HTTP/TCP reconfig, payload limits, and live ``OusterUdpServer``."""
    meta = proto.build_sensor_metadata(pixels_per_column=64, columns_per_frame=1024, udp_profile_lidar=proto.LIDAR_PROFILE_DUAL)  # fmt: skip
    assert [meta[k]["udp_profile_lidar"] for k in ("sensor_info", "config_params", "lidar_data_format")] == [proto.LIDAR_PROFILE_DUAL] * 3  # fmt: skip
    st_default = OusterConfigState(udp_profile_lidar=proto.LIDAR_PROFILE)
    assert handle_tcp_command(f"set_config_param udp_profile_lidar {proto.LIDAR_PROFILE_DUAL}", st_default, "127.0.0.1").startswith("error:")  # fmt: skip
    assert handle_tcp_command("set_config_param columns_per_packet 8", st_default, "127.0.0.1").startswith("error:")
    with pytest.raises(ValueError, match="columns_per_packet"):
        st_default.update_geometry(pixels_per_column=64, columns_per_frame=1024, beam_altitude_angles=[0.0] * 64, beam_azimuth_angles=[0.0] * 64, columns_per_packet=8)  # fmt: skip
    assert st_default.udp_profile_lidar == proto.LIDAR_PROFILE
    st = OusterConfigState(udp_profile_lidar=proto.LIDAR_PROFILE, supported_profiles=proto.LIDAR_PROFILES, allow_columns_per_packet_reconfig=True)  # fmt: skip
    assert handle_tcp_command(f"set_config_param udp_profile_lidar {proto.LIDAR_PROFILE_DUAL}", st, "127.0.0.1") == "set_config_param"  # fmt: skip
    assert handle_tcp_command("set_config_param columns_per_packet 8", st, "127.0.0.1") == "set_config_param"
    assert st.active_config()["columns_per_packet"] == 16 and st.staged_config()["columns_per_packet"] == 8
    assert st.udp_profile_lidar == proto.LIDAR_PROFILE and st.staged_config()["udp_profile_lidar"] == proto.LIDAR_PROFILE_DUAL  # fmt: skip
    assert handle_tcp_command("reinitialize", st, "127.0.0.1") == "reinitialize"
    assert st.udp_profile_lidar == proto.LIDAR_PROFILE_DUAL and st.active_config()["columns_per_packet"] == 8
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as rx, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as rx2:  # fmt: skip
        rx.bind(("127.0.0.1", 0))
        rx2.bind(("127.0.0.1", 0))
        rx.settimeout(2.0)
        rx2.settimeout(0.2)
        p1, p2 = int(rx.getsockname()[1]), int(rx2.getsockname()[1])
        imu_p = max(1, (p1 + 1) if (p1 + 1) not in (p2, 65536) else (p1 - 1 if p1 - 1 != p2 else p1 + 2))
        with OusterUdpServer(
            udp_dest="127.0.0.1", udp_port_lidar=p1, udp_port_imu=imu_p, http_host="127.0.0.1", http_port=0,
            udp_profile_lidar=proto.LIDAR_PROFILE_DUAL, pixels_per_column=16, columns_per_frame=24, columns_per_packet=8,
        ) as srv:  # fmt: skip
            code, m = _http_json(srv.bound_http_port, "/api/v1/sensor/metadata")
            assert code == 200 and m["lidar_data_format"]["udp_profile_lidar"] == proto.LIDAR_PROFILE_DUAL and m["config_params"]["columns_per_packet"] == 8  # fmt: skip
            assert _http_json(srv.bound_http_port, "/api/v1/sensor/config", method="POST", payload={"udp_profile_lidar": "BAD"})[0] == 400  # fmt: skip
            scan24 = _dual_scan(channels=16, width=24)
            received = [rx.recvfrom(65535)[0] for _ in range(len(srv.send_scan(scan24)))]
            assert len(received) == 3 and all(len(p) == proto.lidar_packet_size(16, 8, udp_profile_lidar=proto.LIDAR_PROFILE_DUAL) for p in received)  # fmt: skip
            assert _unpack_dual_channel(received[0], 0, 0, 16) == (5123, 0, 180, 14789, 0, 64, 180, 2345, 1234, 0)
            assert _unpack_dual_channel(received[0], 6, 2, 16) == (12500, 0, 95, 28000, 0, 210, 95, 4321, 5678, 0)
            c2, cfg2 = _http_json(srv.bound_http_port, "/api/v1/sensor/config", method="POST", payload={"udp_profile_lidar": proto.LIDAR_PROFILE, "columns_per_packet": 12})  # fmt: skip
            assert c2 == 200 and cfg2["udp_profile_lidar"] == proto.LIDAR_PROFILE and cfg2["columns_per_packet"] == 12
            rx_s = [rx.recvfrom(65535)[0] for _ in range(len(srv.send_scan(scan24)))]
            assert len(rx_s) == 2 and all(len(p) == proto.lidar_packet_size(16, 12) for p in rx_s)
            import nexus_uav._src.peers.ouster_udp.server as srv_mod

            orig_pack, prev_fid, reconfigured = proto._pack_normalized_lidar_packets, srv._frame_id, False

            def _pack_then_reconfig(*a, **kw):
                nonlocal reconfigured
                out = orig_pack(*a, **kw)
                if not reconfigured:
                    reconfigured = True
                    assert _http_json(srv.bound_http_port, "/api/v1/sensor/config", method="POST", payload={"udp_port_lidar": p2})[0] == 200  # fmt: skip
                return out

            srv_mod._pack_normalized_lidar_packets = _pack_then_reconfig
            try:
                assert srv.send_scan(scan24) == [] and srv._frame_id == prev_fid
            finally:
                srv_mod._pack_normalized_lidar_packets = orig_pack
            with pytest.raises(socket.timeout):
                rx.recvfrom(65535)
            assert len([rx2.recvfrom(65535)[0] for _ in range(len(srv.send_scan(scan24)))]) == 2
        with OusterUdpServer(
            udp_dest="127.0.0.1", udp_port_lidar=p1, udp_port_imu=imu_p, http_host="127.0.0.1", http_port=0,
            udp_profile_lidar=proto.LIDAR_PROFILE, pixels_per_column=64, columns_per_frame=32, columns_per_packet=32,
        ) as srv_big:  # fmt: skip
            assert _http_json(srv_big.bound_http_port, "/api/v1/sensor/config?staging=true", method="POST", payload={"udp_profile_lidar": proto.LIDAR_PROFILE_DUAL})[0] == 200  # fmt: skip
            srv_big.send_scan(_dual_scan(channels=128, width=32))
            assert srv_big.state.staged_config()["udp_profile_lidar"] == proto.LIDAR_PROFILE_DUAL
            assert _http_json(srv_big.bound_http_port, "/api/v1/sensor/cmd/reinitialize", method="POST")[0] == 400
            assert srv_big.udp_profile_lidar == proto.LIDAR_PROFILE
            assert _http_json(srv_big.bound_http_port, "/api/v1/sensor/config", method="POST", payload={"udp_profile_lidar": proto.LIDAR_PROFILE_DUAL, "columns_per_packet": 16})[0] == 200  # fmt: skip
            fid_before = srv_big._frame_id
            with pytest.raises(ValueError, match="UDP payload limit"):
                srv_big.send_scan(_dual_scan(channels=128, width=32), columns_per_packet=32)
            assert srv_big._frame_id == fid_before and srv_big.state.active_config()["columns_per_packet"] == 16
            orig_sock, calls = srv_big._sock, [0]

            def _flaky_sendto(pkt, addr):
                calls[0] += 1
                if calls[0] == 2:
                    raise OSError("partial")
                return orig_sock.sendto(pkt, addr)

            srv_big._sock = type("_S", (), {"sendto": staticmethod(_flaky_sendto)})()  # type: ignore[assignment]
            try:
                with pytest.raises(OSError, match="partial"):
                    srv_big.send_scan(_dual_scan(channels=16, width=32))
                assert srv_big._frame_id == fid_before + 1
            finally:
                srv_big._sock = orig_sock
        bumped = [False]

        def _prep_then_grow(dest, lp, ip):
            if not bumped[0]:
                bumped[0] = True
                st_race.update_geometry(pixels_per_column=128, columns_per_frame=32, beam_altitude_angles=[0.0] * 128, beam_azimuth_angles=[0.0] * 128)  # fmt: skip
            return (dest, lp)

        st_race = OusterConfigState(
            udp_port_lidar=p1, udp_port_imu=imu_p, pixels_per_column=64, columns_per_frame=32, columns_per_packet=32,
            supported_profiles=proto.LIDAR_PROFILES, allow_columns_per_packet_reconfig=True, prepare_transport=_prep_then_grow,
        )  # fmt: skip
        with pytest.raises(ValueError, match="UDP payload limit"):
            st_race.update_config({"udp_port_lidar": p2, "udp_profile_lidar": proto.LIDAR_PROFILE_DUAL})
        assert st_race.udp_profile_lidar == proto.LIDAR_PROFILE and st_race.transport()[1] == p1
