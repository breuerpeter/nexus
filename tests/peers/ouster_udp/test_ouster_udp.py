"""Unit and integration tests for :class:`OusterUdpPeer`, :class:`OusterUdpFake`, and Ouster OS1 protocol packing.

Covers Firmware 3.x ``RNG19_RFL8_SIG16_NIR16`` User Datagram Protocol (UDP) lidar packet layout,
``LEGACY`` 48-byte Inertial Measurement Unit (IMU) packets with Forward Right Down (FRD) to Forward
Left Up (FLU) axis conversion and deduplication, seven-section metadata generation, live Hypertext
Transfer Protocol (HTTP) and legacy Transmission Control Protocol (TCP) servers, link fault
injection, and end-to-end two-pass Universal Scene Description (USD) sibling port discovery with
``WarpLidarSensor`` and ``AppContainerFake``.
"""

from __future__ import annotations

import json
import math
import socket
import struct
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from nexus_uav import LidarScan, PointCloud
from nexus_uav._src.peers.ouster_udp.protocol import (
    COLUMNS_PER_PACKET,
    IMU_PACKET_BYTES,
    MAX_RANGE_MM,
    STANDARD_GRAVITY,
    build_sensor_metadata,
    lidar_packet_size,
    normalize_scan_to_cw,
    pack_imu_packet,
    pack_lidar_packets,
    parse_prod_sn,
)
from nexus_uav._src.peers.ouster_udp.runner import OusterUdpPeer
from nexus_uav.ouster_udp import OusterUdpFake


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _free_udp_socket() -> tuple[socket.socket, int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(2.0)
    return sock, int(sock.getsockname()[1])


def _http_json(port: int, path: str, *, method: str = "GET", payload: Any = None) -> tuple[int, dict[str, Any]]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


def _tcp_cmd(port: int, command: str) -> str:
    with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
        sock.sendall((command + "\n").encode("utf-8"))
        chunks = bytearray()
        while b"\n" not in chunks:
            part = sock.recv(65536)
            if not part:
                break
            chunks.extend(part)
        return chunks.decode("utf-8").splitlines()[0]


def _synthetic_scan(
    *,
    channels: int = 64,
    width: int = 64,
    clockwise: bool = True,
    start_az_deg: float = 0.0,
) -> LidarScan:
    elev = np.linspace(22.5, -22.5, channels, dtype=np.float32)
    sign = -1.0 if clockwise else 1.0
    az = (start_az_deg + sign * np.linspace(0.0, 360.0, width, endpoint=False, dtype=np.float32)).astype(np.float32)
    ranges = np.zeros((channels, width), dtype=np.float32)
    ranges[0, 0] = 5.0  # +X target
    ranges[1, width // 4] = 12.345  # -Y if clockwise, +Y if counter-clockwise
    ranges[channels - 1, width - 1] = 600.0  # clamps to MAX_RANGE_MM (524,287 mm)
    col_ts = (1_000_000_000 + np.arange(width, dtype=np.int64) * 10_000).astype(np.int64)
    intensity = np.zeros((channels, width), dtype=np.float32)
    intensity[0, 0] = 180.0
    intensity[1, width // 4] = 95.0
    near_ir = np.zeros((channels, width), dtype=np.uint16)
    near_ir[0, 0] = 432
    return LidarScan(
        ranges_m=ranges,
        elevation_deg=elev,
        azimuth_deg=az,
        col_timestamps_ns=col_ts,
        intensity=intensity,
        near_ir=near_ir,
    )


def test_lidar_packet_sizes_and_wire_layout_fields() -> None:
    """``pack_lidar_packets`` matches exact OS1 Firmware 3.x ``RNG19_RFL8_SIG16_NIR16`` byte offsets."""
    assert lidar_packet_size(32) == 6400
    assert lidar_packet_size(64) == 12544
    assert lidar_packet_size(128) == 24832

    scan = _synthetic_scan(channels=64, width=64, clockwise=True)
    init_id = 0x123456
    prod_sn = parse_prod_sn("992200000001")
    packets = pack_lidar_packets(scan, frame_id=0x10005, init_id=init_id, prod_sn=prod_sn)
    assert len(packets) == 64 // COLUMNS_PER_PACKET == 4
    assert all(len(p) == 12544 for p in packets)

    # Verify 32-byte packet header on packet 0.
    p0 = packets[0]
    pkt_type, frame_id = struct.unpack_from("<HH", p0, 0)
    assert pkt_type == 1
    assert frame_id == 5  # wraps uint16
    assert int.from_bytes(p0[4:7], "little") == init_id
    assert int.from_bytes(p0[7:12], "little") == prod_sn
    assert p0[12:32] == bytes(20)

    # Verify column 0 header and channel 0 block.
    col_size = 12 + 12 * 64
    ts0, mid0, status0 = struct.unpack_from("<QHH", p0, 32)
    assert (ts0, mid0, status0) == (1_000_000_000, 0, 0x0001)
    rng_mm, rfl, res0, sig, nir, res1 = struct.unpack_from("<IBBHHH", p0, 32 + 12)
    assert (rng_mm, rfl, res0, sig, nir, res1) == (5000, 180, 0, 180, 432, 0)

    # Channel 2 of col 0 was a miss (0.0 m) -> exact 0 range, 0 reflectivity, 0 signal.
    miss = struct.unpack_from("<IBBHHH", p0, 32 + 12 + 2 * 12)
    assert miss == (0, 0, 0, 0, 0, 0)

    # Verify packet 1 col 0 (measurement_id=16 = width//4) channel 1 = 12345 mm.
    p1 = packets[1]
    ts16, mid16, status16 = struct.unpack_from("<QHH", p1, 32)
    assert (ts16, mid16, status16) == (1_000_160_000, 16, 0x0001)
    ch1 = struct.unpack_from("<IBBHHH", p1, 32 + 12 + 12)
    assert ch1 == (12345, 95, 0, 95, 0, 0)

    # Verify last column (measurement_id=63) channel 63 clamps 600 m to MAX_RANGE_MM (0x7FFFF).
    p3 = packets[3]
    col15_off = 32 + 15 * col_size
    _ts63, mid63, _st63 = struct.unpack_from("<QHH", p3, col15_off)
    assert mid63 == 63
    ch63 = struct.unpack_from("<IBBHHH", p3, col15_off + 12 + 63 * 12)
    assert ch63[0] == MAX_RANGE_MM

    # Verify 32-byte zero footer including u64 crc = 0.
    assert p0[-32:] == bytes(32)
    assert struct.unpack_from("<Q", p0, len(p0) - 8)[0] == 0


def test_ccw_scan_reorders_to_ouster_cw_measurement_ids_and_validates_bad_scans() -> None:
    """Counter-clockwise scans remap ``m -> (-m) % W`` so Ouster CW columns match sensor FLU azimuths."""
    # Counter-clockwise scan with width=16: col 0 is +X (0 deg), col 4 is +Y (+90 deg), col 12 is -Y (+270 deg).
    scan_ccw = _synthetic_scan(channels=4, width=16, clockwise=False, start_az_deg=5.0)
    ranges_cw, ts_cw, _inten, _nir, alt, beam_az = normalize_scan_to_cw(scan_ccw)
    # Col 0 stays at m=0; col 4 (+90 deg) moves to m = (-4) % 16 = 12 (Ouster -270 deg == +90 deg).
    assert ranges_cw[0, 0] == pytest.approx(5.0)
    assert ranges_cw[1, 12] == pytest.approx(12.345)
    assert ranges_cw[1, 4] == 0.0
    assert ts_cw[12] == scan_ccw.col_timestamps_ns[4]
    assert len(alt) == 4 and all(a == pytest.approx(-5.0) for a in beam_az)

    # Invalid width (not divisible by 16) and shape mismatches fail loudly.
    bad_w = LidarScan(
        ranges_m=np.zeros((4, 10), dtype=np.float32),
        elevation_deg=np.zeros(4, dtype=np.float32),
        azimuth_deg=np.zeros(10, dtype=np.float32),
        col_timestamps_ns=np.zeros(10, dtype=np.int64),
    )
    with pytest.raises(ValueError, match="multiple of columns_per_packet"):
        pack_lidar_packets(bad_w, frame_id=1, init_id=1, prod_sn=1)


def test_imu_packet_frd_to_flu_units_and_metadata_schema() -> None:
    """``pack_imu_packet`` encodes 48-byte ``LEGACY`` packets in FLU g and deg/s; metadata holds 7 sections."""
    pkt = pack_imu_packet(
        2_500_000_000,
        accel_frd_mps2=(STANDARD_GRAVITY * 0.5, STANDARD_GRAVITY * 0.25, -STANDARD_GRAVITY),
        gyro_frd_rads=(math.radians(10.0), math.radians(-20.0), math.radians(30.0)),
    )
    assert len(pkt) == IMU_PACKET_BYTES == 48
    sys_ts, acc_ts, gyro_ts, la_x, la_y, la_z, av_x, av_y, av_z = struct.unpack("<QQQffffff", pkt)
    assert (sys_ts, acc_ts, gyro_ts) == (2_500_000_000, 2_500_000_000, 2_500_000_000)
    assert (la_x, la_y, la_z) == pytest.approx((0.5, -0.25, 1.0), abs=1e-5)
    assert (av_x, av_y, av_z) == pytest.approx((10.0, 20.0, -30.0), abs=1e-4)

    meta = build_sensor_metadata(pixels_per_column=64, columns_per_frame=1024, fps=10)
    assert set(meta) == {
        "sensor_info",
        "calibration_status",
        "config_params",
        "lidar_data_format",
        "beam_intrinsics",
        "lidar_intrinsics",
        "imu_intrinsics",
    }
    assert meta["sensor_info"]["firmware_rev"] == "v3.1.0"
    assert meta["sensor_info"]["udp_profile_lidar"] == "RNG19_RFL8_SIG16_NIR16"
    assert meta["sensor_info"]["udp_profile_imu"] == "LEGACY"
    assert meta["config_params"]["lidar_mode"] == "1024x10"
    assert meta["lidar_data_format"]["columns_per_packet"] == 16
    assert meta["lidar_data_format"]["column_window"] == [0, 1023]
    assert len(meta["beam_intrinsics"]["beam_altitude_angles"]) == 64


def test_live_http_tcp_udp_reconfiguration_imu_dedup_and_clean_shutdown() -> None:
    """Live ``OusterUdpPeer`` serves HTTP + legacy TCP config, streams UDP lidar/IMU, and shuts down cleanly."""
    http_port = _free_tcp_port()
    tcp_port = _free_tcp_port()
    while tcp_port == http_port:
        tcp_port = _free_tcp_port()
    lidar_sock, lidar_port = _free_udp_socket()
    imu_sock, imu_port = _free_udp_socket()
    lidar_sock2, lidar_port2 = _free_udp_socket()
    baseline_threads = {t.ident for t in threading.enumerate()}

    try:
        peer = OusterUdpPeer(
            udp_dest="127.0.0.1",
            lidar_port=lidar_port,
            imu_port=imu_port,
            http_port=http_port,
            tcp_port=tcp_port,
            prod_line="OS-1-32",
            prod_sn="992200000042",
        )
        peer.start()
        assert peer.alive()
        assert set(peer.ports()) == {"ouster_http", "ouster_lidar", "ouster_imu", "ouster_tcp"}

        # 1. HTTP GET endpoints.
        status, fw = _http_json(http_port, "/api/v1/system/firmware")
        assert status == 200 and fw == {"fw": "v3.1.0"}

        status, full_meta = _http_json(http_port, "/api/v1/sensor/metadata")
        assert status == 200 and full_meta["sensor_info"]["prod_sn"] == "992200000042"
        for section in (
            "sensor_info",
            "calibration_status",
            "config_params",
            "lidar_data_format",
            "beam_intrinsics",
            "lidar_intrinsics",
            "imu_intrinsics",
        ):
            st, sec_obj = _http_json(http_port, f"/api/v1/sensor/metadata/{section}")
            assert st == 200 and sec_obj == full_meta[section]
        assert _http_json(http_port, "/api/v1/sensor/metadata/nonexistent")[0] == 404

        status, cfg = _http_json(http_port, "/api/v1/sensor/config")
        assert status == 200 and cfg["udp_port_lidar"] == lidar_port and cfg["udp_port_imu"] == imu_port
        assert _http_json(http_port, "/api/v1/sensor/config?staging=true")[0] == 200

        # 2. Stream a scan and verify UDP packets arrive on initial lidar_port.
        scan = _synthetic_scan(channels=32, width=32, clockwise=True)
        peer.take("lidar", "lidar", PointCloud(0.1, np.empty((0, 3), dtype=np.float32), scan=scan))
        got = [lidar_sock.recv(65536) for _ in range(2)]
        assert [len(p) for p in got] == [6400, 6400]
        assert struct.unpack_from("<HH", got[0], 0) == (1, 1)
        assert int.from_bytes(got[0][4:7], "little") == 1
        assert int.from_bytes(got[0][7:12], "little") == 992200000042

        # Metadata dynamically tracks the scan geometry (32x32).
        _, meta_after = _http_json(http_port, "/api/v1/sensor/metadata/lidar_data_format")
        assert meta_after["pixels_per_column"] == 32 and meta_after["columns_per_frame"] == 32

        # 3. IMU deduplication by sample.time.
        imu_sample = SimpleNamespace(time=0.25, accel=(0.0, 0.0, -STANDARD_GRAVITY), gyro=(0.1, -0.2, 0.3))
        peer.take("imu", "imu", imu_sample)
        peer.take("imu", "imu", imu_sample)  # duplicate timestamp -> suppressed
        pkt_imu = imu_sock.recv(1024)
        assert len(pkt_imu) == 48
        imu_sock.settimeout(0.1)
        with pytest.raises(TimeoutError):
            imu_sock.recv(1024)

        # 4. HTTP POST /api/v1/sensor/config validation + live retargeting + reinitialize + auto dest.
        assert (
            _http_json(http_port, "/api/v1/sensor/config", method="POST", payload={"udp_port_lidar": 70000})[0] == 400
        )
        assert (
            _http_json(http_port, "/api/v1/sensor/config", method="POST", payload={"udp_port_lidar": imu_port})[0]
            == 400
        )
        status, updated = _http_json(
            http_port,
            "/api/v1/sensor/config",
            method="POST",
            payload={"udp_dest": "127.0.0.1", "udp_port_lidar": lidar_port2},
        )
        assert status == 200 and updated["udp_port_lidar"] == lidar_port2
        status, reinit = _http_json(http_port, "/api/v1/sensor/cmd/reinitialize", method="POST")
        assert status == 200 and reinit["initialization_id"] == 2
        status, auto_cfg = _http_json(http_port, "/api/v1/sensor/cmd/set_udp_dest_auto", method="POST")
        assert status == 200 and auto_cfg["udp_dest"] == "127.0.0.1"

        peer.take("lidar", "lidar", PointCloud(0.2, np.empty((0, 3), dtype=np.float32), scan=scan))
        got2 = [lidar_sock2.recv(65536) for _ in range(2)]
        assert struct.unpack_from("<HH", got2[0], 0) == (1, 2)
        assert int.from_bytes(got2[0][4:7], "little") == 2

        # 5. Legacy TCP command server.
        assert json.loads(_tcp_cmd(tcp_port, "get_sensor_info"))["initialization_id"] == 2
        assert json.loads(_tcp_cmd(tcp_port, "get_lidar_data_format"))["pixels_per_column"] == 32
        assert len(json.loads(_tcp_cmd(tcp_port, "get_beam_intrinsics"))["beam_altitude_angles"]) == 32
        assert len(json.loads(_tcp_cmd(tcp_port, "get_lidar_intrinsics"))["lidar_to_sensor_transform"]) == 16
        assert len(json.loads(_tcp_cmd(tcp_port, "get_imu_intrinsics"))["imu_to_sensor_transform"]) == 16
        assert json.loads(_tcp_cmd(tcp_port, "get_config_param active"))["udp_port_lidar"] == lidar_port2
        assert "sensor_info" in json.loads(_tcp_cmd(tcp_port, "get_metadata"))
        assert _tcp_cmd(tcp_port, "set_udp_dest_auto") == "set_udp_dest_auto"
        assert _tcp_cmd(tcp_port, "reinitialize") == "reinitialize"
        assert json.loads(_tcp_cmd(tcp_port, "get_sensor_info"))["initialization_id"] == 3
        assert _tcp_cmd(tcp_port, "bogus_cmd").startswith("error:")

        peer.close()
        peer.close()  # idempotent
        assert not peer.alive()
        # Give daemon threads a brief tick to disappear from active threads.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            leaked = [
                t for t in threading.enumerate() if t.ident not in baseline_threads and t.name.startswith("ouster-")
            ]
            if not leaked:
                break
            time.sleep(0.02)
        assert [
            t for t in threading.enumerate() if t.ident not in baseline_threads and t.name.startswith("ouster-")
        ] == []
    finally:
        lidar_sock.close()
        imu_sock.close()
        lidar_sock2.close()


def test_validation_tcp_disabled_and_instance_free_for() -> None:
    """Rejects malformed config and supports ``tcp_port=0`` and ``instance_free_for`` port probing."""
    http_port = _free_tcp_port()
    with OusterUdpPeer(http_port=http_port, tcp_port=0) as peer:
        assert "ouster_tcp" not in peer.ports()
        assert peer.alive()
        # While peer holds http_port, instance_free_for reports instance 0 busy.
        probe = OusterUdpPeer.instance_free_for({"http_port": http_port, "tcp_port": 0})
        assert probe(0) is False

    with pytest.raises(ValueError, match="lidar_port and imu_port must differ"):
        OusterUdpPeer(lidar_port=7502, imu_port=7502)
    with pytest.raises(ValueError, match="http_port and tcp_port must differ"):
        OusterUdpPeer(http_port=7580, tcp_port=7580)
    with pytest.raises(ValueError, match="prod_sn"):
        OusterUdpPeer(prod_sn="not-a-number")
    with pytest.raises(ValueError, match="udp_dest"):
        OusterUdpPeer(udp_dest="bad host name")
    with pytest.raises(ValueError, match="nexus:inputs:lidar"):
        OusterUdpPeer(inputs={})
    with pytest.raises(ValueError, match="at most one wired imu"):
        OusterUdpPeer(inputs={"lidar": ("lidar",), "imu": ("imu0", "imu1")})


@pytest.mark.usefixtures("warp_cpu")
def test_e2e_warp_lidar_ouster_udp_app_container_and_fault_injection(tmp_path: Path, monkeypatch) -> None:
    """End-to-end ``WarpLidarSensor`` + ``ImuSensor`` -> ``OusterUdpPeer`` -> ``AppContainerFake`` + ``sim.inject``."""
    import nexus_uav as nx
    from nexus_uav import Sim, WarpLidarSensor
    from nexus_uav.app_container import AppContainerFake
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))
    http_port = _free_tcp_port()
    tcp_port = _free_tcp_port()
    while tcp_port == http_port:
        tcp_port = _free_tcp_port()
    lidar_sock, lidar_port = _free_udp_socket()
    lidar_sock_retarget, lidar_port_retarget = _free_udp_socket()
    imu_sock, imu_port = _free_udp_socket()

    try:
        elevs = ", ".join(f"{v:.2f}" for v in np.linspace(-15.0, 15.0, 16))
        lidar_attrs = (
            "float nexus:rate = 25.0\n"
            'token omni:sensor:Core:scanType = "ROTARY"\n'
            'token omni:sensor:Core:rotationDirection = "CW"\n'
            "uint omni:sensor:Core:numberOfChannels = 16\n"
            f"float[] omni:sensor:Core:emitterState:s001:elevationDeg = [{elevs}]\n"
            "uint omni:sensor:Core:reportRateBaseHz = 1600\n"
            "uint omni:sensor:Core:scanRateBaseHz = 25"
        )
        imu_prim = sv.prim("Imu", "NexusImuAPI", "float nexus:rate = 50.0")
        lidar_prim = sv.prim("Lidar", "NexusLidarAPI", lidar_attrs, kind="OmniLidar", translate=(0.0, 0.0, 0.2))
        ouster_scope = sv.prim(
            "OusterUdp",
            "NexusOusterUdpAPI",
            (
                'string nexus:udpDest = "127.0.0.1"\n'
                f"int nexus:lidarPort = {lidar_port}\n"
                f"int nexus:imuPort = {imu_port}\n"
                f"int nexus:httpPort = {http_port}\n"
                f"int nexus:tcpPort = {tcp_port}\n"
                'string nexus:prodLine = "OS-1-16"\n'
                'string nexus:prodSn = "992200000123"\n'
                "rel nexus:inputs:lidar = </vehicle/body/Lidar>\n"
                "rel nexus:inputs:imu = </vehicle/body/Imu>"
            ),
            kind="Scope",
        )
        app_scope = sv.prim(
            "AppContainer",
            "NexusAppContainerAPI",
            'string nexus:image = "ghcr.io/example/slam:v1"',
            kind="Scope",
        )
        vehicle = sv.vehicle(
            tmp_path,
            imu_prim + lidar_prim,
            root=ouster_scope + app_scope,
            px4=False,
        )
        reg = sv.components(
            NexusLidarAPI=WarpLidarSensor,
            NexusAppContainerAPI=AppContainerFake,
        )
        with Sim(
            vehicle,
            scene=sv.SCENE,
            device="cpu",
            log=False,
            registry=reg,
            run_dir=tmp_path / "run",
            max_steps=60,
        ) as sim:
            sim.start()
            # Two-pass AppContainerFake receives live Ouster ports via set_peer_ports.
            app_peer = next(p for p in sim._orch.peers if isinstance(p, AppContainerFake))
            assert app_peer.peer_ports["ouster_http"]["port"] == http_port
            assert app_peer.peer_ports["ouster_lidar"]["port"] == lidar_port
            assert app_peer.peer_ports["ouster_imu"]["port"] == imu_port
            assert app_peer.peer_ports["ouster_tcp"]["port"] == tcp_port
            assert sim.ports["ouster_http"]["port"] == http_port

            # HTTP metadata already matches the authored USD OmniLidar 16x64 geometry before stepping.
            status, meta = _http_json(http_port, "/api/v1/sensor/metadata")
            assert status == 200
            assert meta["lidar_data_format"]["pixels_per_column"] == 16
            assert meta["lidar_data_format"]["columns_per_frame"] == 64
            assert meta["sensor_info"]["prod_line"] == "OS-1-16"

            # Step 15 ticks (60 ms at 250 Hz -> at least 1 complete 25 Hz lidar scan and 3 IMU samples).
            for _ in range(15):
                sim.step()

            expected_pkt_len = lidar_packet_size(16)
            lidar_pkts = [lidar_sock.recv(65536) for _ in range(4)]
            assert all(len(p) == expected_pkt_len for p in lidar_pkts)
            assert struct.unpack_from("<HH", lidar_pkts[0], 0) == (1, 1)

            imu_pkt = imu_sock.recv(1024)
            assert len(imu_pkt) == 48

            # Drain extra packets, cut ouster_lidar via sim.inject, and confirm cut persists across HTTP retargeting.
            lidar_sock.settimeout(0.05)
            while True:
                try:
                    lidar_sock.recv(65536)
                except TimeoutError:
                    break

            sim.inject("ouster_lidar", "off")
            status, cfg = _http_json(
                http_port,
                "/api/v1/sensor/config",
                method="POST",
                payload={"udp_port_lidar": lidar_port_retarget},
            )
            assert status == 200 and cfg["udp_port_lidar"] == lidar_port_retarget
            lidar_sock_retarget.settimeout(0.05)
            for _ in range(11):  # 44 ms -> another full 25 Hz revolution completes while cut
                sim.step()
            with pytest.raises(TimeoutError):
                lidar_sock_retarget.recv(65536)

            # Degrade with 100% loss suppresses packets; delay_ms delivers them after restoring loss=0.
            sim.inject("ouster_lidar", "degrade", loss=1.0)
            for _ in range(11):
                sim.step()
            with pytest.raises(TimeoutError):
                lidar_sock_retarget.recv(65536)

            sim.inject("ouster_lidar", "degrade", delay_ms=20.0, loss=0.0)
            lidar_sock_retarget.settimeout(2.0)
            for _ in range(11):
                sim.step()
            delayed = lidar_sock_retarget.recv(65536)
            assert len(delayed) == expected_pkt_len

            # Restore clean forwarding on ouster_lidar and verify IMU cut/restore too.
            sim.inject("ouster_lidar", "ok")
            sim.inject("ouster_imu", "off")
            imu_sock.settimeout(0.05)
            while True:
                try:
                    imu_sock.recv(1024)
                except TimeoutError:
                    break
            for _ in range(6):
                sim.step()
            with pytest.raises(TimeoutError):
                imu_sock.recv(1024)
            sim.inject("ouster_imu", "ok")
            imu_sock.settimeout(2.0)
            for _ in range(6):
                if not sim.step():
                    break
            assert len(imu_sock.recv(1024)) == 48

        # Verify OusterUdpFake stand-in runs cleanly without binding sockets.
        fake_reg = sv.components(
            NexusLidarAPI=WarpLidarSensor,
            NexusOusterUdpAPI=OusterUdpFake,
            NexusAppContainerAPI=AppContainerFake,
        )
        with Sim(
            vehicle,
            scene=sv.SCENE,
            device="cpu",
            log=False,
            registry=fake_reg,
            run_dir=tmp_path / "run_fake",
            max_steps=15,
        ) as sim_fake:
            sim_fake.run()
            fake_peer = next(p for p in sim_fake._orch.peers if isinstance(p, OusterUdpFake))
            assert len(fake_peer.lidar_scans) >= 1
            assert len(fake_peer.imu_samples) >= 2
            with pytest.raises(KeyError, match="OusterUdpFake"):
                _ = sim_fake.ports["ouster_http"]
        assert isinstance(nx.LidarScan, type)
    finally:
        lidar_sock.close()
        lidar_sock_retarget.close()
        imu_sock.close()


def test_large_os1_64_frame_micro_pacing_and_missing_scan_error() -> None:
    """Full 64x1024 frames micro-pace cleanly on loopback with zero dropped packets, and missing scans fail loudly."""
    http_port = _free_tcp_port()
    lidar_sock, lidar_port = _free_udp_socket()
    received: list[bytes] = []
    stop_rx = threading.Event()

    def _rx() -> None:
        lidar_sock.settimeout(0.2)
        while not stop_rx.is_set() and len(received) < 64:
            try:
                received.append(lidar_sock.recv(65536))
            except TimeoutError:
                continue

    rx_thread = threading.Thread(target=_rx, daemon=True)
    rx_thread.start()
    try:
        with OusterUdpPeer(lidar_port=lidar_port, http_port=http_port, tcp_port=0) as peer:
            with pytest.raises(ValueError, match=r"PointCloud\.scan is None"):
                peer.take("lidar", "lidar", PointCloud(0.0, np.empty((0, 3), dtype=np.float32)))

            big_scan = _synthetic_scan(channels=64, width=1024, clockwise=True)
            t0 = time.monotonic()
            peer.take("lidar", "lidar", PointCloud(0.1, np.empty((0, 3), dtype=np.float32), scan=big_scan))
            elapsed = time.monotonic() - t0
            assert elapsed < 0.2  # non-blocking enqueue on the tick thread

            rx_thread.join(timeout=3.0)
            stop_rx.set()
            assert len(received) == 64
            assert all(len(pkt) == 12544 for pkt in received)
    finally:
        stop_rx.set()
        rx_thread.join(timeout=1.0)
        lidar_sock.close()
