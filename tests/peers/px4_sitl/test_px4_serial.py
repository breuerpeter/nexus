"""The serial link between the PX4 Software In The Loop (SITL) peer and a declared peer, from the far end: PX4
opens a MAVLink instance on its end of the link the run owns, and PX4's fake answers heartbeats on it as it answers
the Hardware In The Loop (HIL) link.

The real test, marked ``px4_sitl``, flies the fixture vehicle through ``nx.Sim``, which builds and launches PX4
from the tree on this machine, so it needs docker and a PX4 tree carrying the airframe the sim flies; it skips
without one. The fake's test builds the fixture vehicle on the Warp CPU backend with the stand-in docker daemon
of the pin tests and the network cut.
"""

import os
import select
import socket
import struct
import threading
import time
import tty
from pathlib import Path
from typing import ClassVar

import pytest

pytest.importorskip("pymavlink")
pytest.importorskip("newton")
pytest.importorskip("pxr")

# Pin the MAVLink dialect before importing mavutil, as the PX4 controller does.
os.environ.setdefault("MAVLINK20", "1")
os.environ.setdefault("MAVLINK_DIALECT", "common")

from pymavlink import mavutil

import nexus_uav as nx
import nexus_uav._src.build.launch as L
from nexus_uav._src.config import LaunchConfig
from nexus_uav._src.peers.px4_sitl import GCS_PORT, checkout
from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
from nexus_uav._src.peers.px4_sitl.runner import Px4Sitl
from nexus_uav.px4 import OffboardClient
from tests.peers import test_pins as pins
from tests.usd import sensor_vehicle as sv

# PX4's ports are the machine's, so the tests that bind or dial them run on one worker, one at a time.
pytestmark = pytest.mark.xdist_group("px4_ports")

# The tree the run would fly, with no fetch: $PX4_DIR, or the pinned tree once a run fetched it.
_TREE = checkout.tree(fetch_missing=False)
# A skip mark, not a skip at import, so a run that deselects `px4_sitl` lists none of these tests.
_NEEDS_TREE = pytest.mark.skipif(
    _TREE is None
    or not list((_TREE / "ROMFS" / "px4fmu_common" / "init.d-posix" / "airframes").glob("*_none_astro_max")),
    reason="needs docker and a PX4 tree on this machine, $PX4_DIR or the fetched pin, carrying the none_astro_max airframe",
)

# The stand-in docker daemon of the pin tests, with a home folder in the test's folder and the network cut.
daemon = pins.daemon


@pytest.fixture
def isolated_px4_store(tmp_path, monkeypatch):
    """Point PX4 at the pre-fetched tree while isolating its parameter store inside ``tmp_path``."""
    assert _TREE is not None
    monkeypatch.setenv("NEXUS_PX4_SITL_REF", str(_TREE))
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path / "cache"))


def _end(companion: type):
    """The path of the companion's end of its serial line `autopilot`, as the build handed it, or `None`."""
    return dict(companion.built[0].get("serial") or {}).get("autopilot") if companion.built else None


def _spy_px4_peer():
    """Return a thin :class:`Px4Sitl` subclass that records the raw ``serial`` links passed to it."""

    class _SpyPx4Sitl(Px4Sitl):
        seen: ClassVar[list[tuple[Px4Sitl, dict[str, str]]]] = []

        def __init__(self, **kwargs):
            raw_serial = dict(kwargs.get("serial") or {})
            super().__init__(**kwargs)
            self.seen.append((self, raw_serial))

    return _SpyPx4Sitl


def _expected_serial_devices(
    px4_peer: Px4Sitl, raw_serial: dict[str, str], names_by_slot: dict[int, str]
) -> dict[int, str]:
    """Return the serial device path PX4 logs per MAVLink slot directly from the raw ``serial`` mapping."""
    assert set(raw_serial) == set(names_by_slot.values())
    if px4_peer.backend == "native":
        devices = {slot: raw_serial[name] for slot, name in names_by_slot.items()}
        assert all(dev.startswith("/dev/") and not dev.startswith("/dev/serial/") for dev in devices.values()), devices
        return devices
    return {slot: f"/dev/serial/{name}" for slot, name in names_by_slot.items()}


def _sensors() -> str:
    """The analytic sensor suite the pinned PX4 airframe flies on."""
    return (
        sv.prim("Imu", "NexusImuAPI")
        + sv.prim("Mag", "NexusMagAPI", "float nexus:rate = 100")
        + sv.prim("Baro", "NexusBaroAPI", "float nexus:rate = 50")
        + sv.prim("Gps", "NexusGpsAPI", "float nexus:rate = 30")
    )


class _UdpSniffer:
    """A pre-bound User Datagram Protocol (UDP) listener on port 14550 that records every raw datagram received across
    boot and steady state and surfaces any listener or parser error instead of dying quietly.
    """

    def __init__(self, port: int = 14550):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._sock.bind(("0.0.0.0", port))
        except OSError:
            self._sock.close()
            raise
        self._sock.settimeout(0.05)
        self._raw: list[tuple[tuple[str, int], bytes]] = []
        self.error: Exception | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._pump, name="udp-14550-sniffer", daemon=True)
        self._thread.start()

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def raw_packets(self) -> list[tuple[tuple[str, int], bytes]]:
        with self._lock:
            return list(self._raw)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._sock.close()

    def _pump(self) -> None:
        parser = mavutil.mavlink.MAVLink(None)
        while not self._stop.is_set():
            try:
                data, addr = self._sock.recvfrom(4096)
            except TimeoutError:
                continue
            except OSError as exc:
                if not self._stop.is_set():
                    self.error = exc
                return
            with self._lock:
                self._raw.append((addr, data))
            try:
                parser.parse_buffer(data)
            except Exception as exc:
                self.error = exc
                return


class _Companion:
    """The far end of the serial link: a MAVLink peer on the companion's device, as its router would be.

    Pass ``system_id`` to filter heartbeats and parameters to ``(system_id, MAV_COMP_ID_AUTOPILOT1)`` so forwarded
    component messages never skew the autopilot heartbeat count.
    """

    def __init__(self, path: str, *, system_id: int | None = None, src_system: int = 1, src_component: int = 191):
        self.fd = os.open(path, os.O_RDWR | os.O_NOCTTY)
        tty.setraw(self.fd)
        self._system_id = system_id
        self.heartbeat = None
        self.heartbeats = 0
        self.seen_systems: set[int] = set()
        self.params: dict[str, int] = {}
        self._lock = threading.Lock()
        self._mav = mavutil.mavlink.MAVLink(
            os.fdopen(self.fd, "wb", buffering=0, closefd=False), srcSystem=src_system, srcComponent=src_component
        )
        self._parser = mavutil.mavlink.MAVLink(None)
        self._parser.robust_parsing = True
        self.error: Exception | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._pump, name="companion-end", daemon=True)
        self._thread.start()

    def send_heartbeat(self) -> None:
        """One heartbeat of an onboard controller, as a companion's router sends it."""
        with self._lock:
            self._mav.heartbeat_send(
                mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER, mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0
            )

    def request_param(self, name: str, *, target_system: int) -> None:
        """Send a ``PARAM_REQUEST_READ`` for ``name`` to PX4 over the serial link."""
        with self._lock:
            self._mav.param_request_read_send(target_system, mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1, name.encode(), -1)

    def wait(self, seconds: float) -> bool:
        """Whether a heartbeat came back within `seconds` of wall time."""
        deadline = time.monotonic() + seconds
        while self.heartbeat is None and time.monotonic() < deadline:
            time.sleep(0.05)
        return self.heartbeat is not None

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        os.close(self.fd)

    def _from_autopilot(self, msg) -> bool:
        if self._system_id is None:
            return True
        return (
            msg.get_srcSystem() == self._system_id and msg.get_srcComponent() == mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1
        )

    def _pump(self) -> None:
        while not self._stop.is_set():
            if not select.select([self.fd], [], [], 0.1)[0]:
                continue
            try:
                data = os.read(self.fd, 4096)
            except OSError as exc:
                if not self._stop.is_set():
                    self.error = exc
                return
            try:
                messages = self._parser.parse_buffer(data) or []
            except Exception as exc:
                self.error = exc
                return
            for msg in messages:
                kind = msg.get_type()
                with self._lock:
                    self.seen_systems.add(msg.get_srcSystem())
                if kind == "HEARTBEAT" and self._from_autopilot(msg):
                    if self.heartbeat is None:
                        self.heartbeat = msg
                    self.heartbeats += 1
                elif kind == "PARAM_VALUE" and msg.param_type == mavutil.mavlink.MAV_PARAM_TYPE_INT32:
                    if self._from_autopilot(msg):
                        param_id = (
                            msg.param_id.decode(errors="ignore") if isinstance(msg.param_id, bytes) else msg.param_id
                        ).rstrip("\x00")
                        self.params[param_id] = struct.unpack("<i", struct.pack("<f", msg.param_value))[0]


@pytest.mark.usefixtures("warp_cpu")
def test_px4s_fake_answers_heartbeats_on_the_serial_link_as_on_the_hil_link(daemon, tmp_path):
    """PX4's fake answers heartbeats on the serial link as on the HIL link.

    Given the PX4 fake and a stand-in declared peer whose prim wires its serial line to the fake's, when the stand-in
    writes a MAVLink heartbeat to its end, then a heartbeat from the fake comes back on it within 2 s.
    """
    companion = sv.radio()
    path = sv.vehicle(tmp_path, root=sv.companion(autopilot=sv.PX4_PRIM), px4=True)
    launch = LaunchConfig.from_dict({"vehicle": path, "scene": sv.SCENE, "runtime": {"device": "cpu"}})
    registry = sv.components(NexusPx4SitlAPI=Px4Fake, StandInPeerAPI=companion)

    loop = L.build_from_launch(launch, preroll_timeout=10.0, components=registry)
    try:
        answered = False
        if _end(companion):
            end = _Companion(_end(companion))
            try:
                end.send_heartbeat()
                answered = end.wait(2.0)
            finally:
                end.close()
    finally:
        loop.close()

    assert answered, companion.built


@pytest.mark.px4_sitl
@_NEEDS_TREE
def test_the_pinned_px4_opens_a_mavlink_instance_on_its_end_of_the_serial_link(tmp_path, isolated_px4_store):
    """The pinned PX4 opens a bidirectional MAVLink instance on its serial end and keeps the offboard link alive.

    Given the fixture vehicle wiring a serial line to PX4, when the pinned PX4 boots, then ``OffboardClient`` connects
    on ``sim.ports["offboard"]``, and after ``OffboardClient`` closes, a ``PARAM_REQUEST_READ`` for ``MAV_1_MODE`` sent
    over the serial link receives a matching ``PARAM_VALUE`` reply of 2 (onboard mode) over the same serial link.
    """
    companion = sv.radio()
    px4_spy = _spy_px4_peer()
    path = sv.vehicle(tmp_path, _sensors(), root=sv.companion(autopilot=sv.PX4_PRIM), px4=True)

    offboard_connected = False
    mav_1_mode = None
    console = ""
    registry = nx.Registry({"NexusPx4SitlAPI": px4_spy, "StandInPeerAPI": companion})
    with nx.Sim(path, scene=sv.SCENE, registry=registry, clean=True) as sim:
        sim.start(timeout=120.0)
        system_id = sim.ports["offboard"]["system_id"]
        with OffboardClient.connect(sim, 10.0) as client:
            offboard_connected = client.connected
        # OffboardClient is now closed: exercise bidirectional RX + TX over the serial link alone.
        end = _Companion(_end(companion), system_id=system_id)
        try:
            sim.wait_until(lambda: end.heartbeat is not None, sim_timeout=10.0)
            # Clear any unsolicited/cached value and send an explicit request first so the test verifies TX + RX.
            end.params.pop("MAV_1_MODE", None)
            end.request_param("MAV_1_MODE", target_system=system_id)
            last_req = sim.time

            def param_replied() -> bool:
                nonlocal last_req
                if "MAV_1_MODE" in end.params:
                    return True
                if sim.time - last_req >= 0.5:
                    last_req = sim.time
                    end.request_param("MAV_1_MODE", target_system=system_id)
                return False

            sim.wait_until(param_replied, sim_timeout=10.0)
            mav_1_mode = end.params.get("MAV_1_MODE")
        finally:
            end.close()
        console = Path(sim.artifacts()["px4_log"]).read_text(errors="replace")
        devices = _expected_serial_devices(*px4_spy.seen[0], {1: "Companion"})

    assert end.error is None
    assert offboard_connected
    assert mav_1_mode == 2
    assert "remote port 14550" not in console
    assert f"mode: Onboard, data rate: 150000 B/s on {devices[1]} @ 3000000B" in console


@pytest.mark.px4_sitl
@_NEEDS_TREE
def test_a_serial_line_omits_px4s_stock_udp_14550_ground_station_link(tmp_path, isolated_px4_store):
    """A vehicle wiring a serial line never opens PX4's stock UDP 14550 link, leaving zero packets from that PX4
    instance across both boot and steady state while serial heartbeats stream at ~1 Hz.
    """
    try:
        sniffer = _UdpSniffer(14550)
    except OSError:
        pytest.skip("UDP port 14550 is in use by another process")

    companion = sv.radio()
    path = sv.vehicle(tmp_path, _sensors(), root=sv.companion(autopilot=sv.PX4_PRIM), px4=True)

    gcs_port = GCS_PORT
    elapsed = 0.0
    console = ""
    try:
        with nx.Sim(path, scene=sv.SCENE, registry=nx.Registry({"StandInPeerAPI": companion}), clean=True) as sim:
            sim.start(timeout=120.0)
            system_id = sim.ports["offboard"]["system_id"]
            gcs_port = GCS_PORT + (system_id - 1)
            end = _Companion(_end(companion), system_id=system_id)
            try:
                sim.wait_until(lambda: end.heartbeat is not None, sim_timeout=10.0)
                start_count = end.heartbeats
                start_t = sim.time
                sim.wait_until(lambda: end.heartbeats >= start_count + 3, sim_timeout=4.0)
                elapsed = sim.time - start_t
            finally:
                end.close()
            console = Path(sim.artifacts()["px4_log"]).read_text(errors="replace")
        assert end.error is None
        assert sniffer.error is None, f"UDP 14550 sniffer raised: {sniffer.error!r}"
        assert sniffer.alive, "UDP 14550 sniffer thread died unexpectedly"
        from_this_px4 = [pkt for pkt in sniffer.raw_packets() if pkt[0][1] == gcs_port]
    finally:
        sniffer.close()

    assert "remote port 14550" not in console
    assert 2.0 <= elapsed <= 3.6, f"expected 3 heartbeats at ~1 Hz in [2.0, 3.6]s sim time, got {elapsed:.3f}s"
    assert from_this_px4 == [], f"unexpected UDP 14550 packets from port {gcs_port}: {from_this_px4}"


@pytest.mark.px4_sitl
@_NEEDS_TREE
def test_two_serial_lines_honor_serial_slots_and_custom_mav_mode_and_rate_params(tmp_path, isolated_px4_store):
    """Two concurrent serial lines honor explicit ``nexus:serialSlots`` and custom ``MAV_1`` and ``MAV_2`` boot
    parameters, and both stream autopilot heartbeats alongside ``OffboardClient``.
    """
    peers = sv.radio()
    px4_spy = _spy_px4_peer()
    px4_prim = sv.prim(
        "Px4Sitl",
        "NexusPx4SitlAPI",
        'string nexus:airframe = "astro_max"\n'
        'string[] nexus:serialSlots = ["Companion=1", "Radio=2"]\n'
        'string[] nexus:params = ["MAV_1_MODE=11", "MAV_1_RATE=50000", "MAV_2_MODE=7", "MAV_2_RATE=20000"]',
        kind="Scope",
    )
    root = (
        px4_prim
        + sv.companion(name="Radio", autopilot=sv.PX4_PRIM)
        + sv.companion(name="Companion", autopilot=sv.PX4_PRIM)
    )
    path = sv.vehicle(tmp_path, _sensors(), root=root, px4=False)

    offboard_connected = False
    heartbeats = []
    console = ""
    registry = nx.Registry({"NexusPx4SitlAPI": px4_spy, "StandInPeerAPI": peers})
    with nx.Sim(path, scene=sv.SCENE, registry=registry, clean=True) as sim:
        sim.start(timeout=120.0)
        system_id = sim.ports["offboard"]["system_id"]
        ends = [_Companion(built["serial"]["autopilot"], system_id=system_id) for built in peers.built]
        try:
            with OffboardClient.connect(sim, 10.0) as client:
                offboard_connected = client.connected
                sim.wait_until(lambda: all(end.heartbeat is not None for end in ends), sim_timeout=10.0)
            heartbeats = [end.heartbeat is not None for end in ends]
        finally:
            for end in ends:
                end.close()
        console = Path(sim.artifacts()["px4_log"]).read_text(errors="replace")
        devices = _expected_serial_devices(*px4_spy.seen[0], {1: "Companion", 2: "Radio"})

    assert [end.error for end in ends] == [None, None]
    assert offboard_connected
    assert heartbeats == [True, True], peers.built
    assert "remote port 14550" not in console
    assert f"mode: OnboardLowBandwidth, data rate: 50000 B/s on {devices[1]} @ 3000000B" in console
    assert f"mode: Minimal, data rate: 20000 B/s on {devices[2]} @ 3000000B" in console


@pytest.mark.px4_sitl
@_NEEDS_TREE
def test_serial_slot_zero_with_noforward_isolates_traffic_from_companion_slot_one(tmp_path, isolated_px4_store):
    """Slot 0 (`Radio=0:noforward`) runs on `MAV_0_MODE`/`MAV_0_RATE`, exchanges MAVLink directly with PX4, and
    keeps traffic isolated from `Companion=1` on real PX4 SITL.
    """
    peers = sv.radio()
    px4_spy = _spy_px4_peer()
    px4_prim = sv.prim(
        "Px4Sitl",
        "NexusPx4SitlAPI",
        'string nexus:airframe = "astro_max"\n'
        'string[] nexus:serialSlots = ["Radio=0:noforward", "Companion=1"]\n'
        'string[] nexus:params = ["MAV_0_MODE=0", "MAV_0_RATE=57600", "MAV_1_MODE=11", "MAV_1_RATE=50000"]',
        kind="Scope",
    )
    root = (
        px4_prim
        + sv.companion("Radio", name="Radio", autopilot=sv.PX4_PRIM)
        + sv.companion("Companion", name="Companion", autopilot=sv.PX4_PRIM)
    )
    path = sv.vehicle(tmp_path, _sensors(), root=root, px4=False)

    offboard_connected = False
    mav_0_rate = None
    radio_seen: set[int] = set()
    companion_seen: set[int] = set()
    console = ""
    registry = nx.Registry({"NexusPx4SitlAPI": px4_spy, "StandInPeerAPI": peers})
    with nx.Sim(path, scene=sv.SCENE, registry=registry, clean=True) as sim:
        sim.start(timeout=120.0)
        system_id = sim.ports["offboard"]["system_id"]
        by_name = {built["greeting"]: built["serial"]["autopilot"] for built in peers.built}
        radio = _Companion(by_name["Radio"], system_id=system_id, src_system=42, src_component=191)
        companion = _Companion(by_name["Companion"], system_id=system_id, src_system=43, src_component=191)
        try:
            with OffboardClient.connect(sim, 10.0) as client:
                offboard_connected = client.connected
                sim.wait_until(
                    lambda: radio.heartbeat is not None and companion.heartbeat is not None,
                    sim_timeout=10.0,
                )
            # Send distinct non-autopilot heartbeats on both links; :noforward blocks cross-link forwarding.
            radio.params.pop("MAV_0_RATE", None)
            radio.request_param("MAV_0_RATE", target_system=system_id)
            radio.send_heartbeat()
            companion.send_heartbeat()
            last_req = sim.time

            def param_replied() -> bool:
                nonlocal last_req
                if "MAV_0_RATE" in radio.params:
                    return True
                if sim.time - last_req >= 0.5:
                    last_req = sim.time
                    radio.request_param("MAV_0_RATE", target_system=system_id)
                    radio.send_heartbeat()
                    companion.send_heartbeat()
                return False

            sim.wait_until(param_replied, sim_timeout=10.0)
            # Run a brief sim window so any forwarded packet would arrive before sampling seen_systems.
            stop_t = sim.time + 1.0
            sim.wait_until(lambda: sim.time >= stop_t, sim_timeout=5.0)
            mav_0_rate = radio.params.get("MAV_0_RATE")
            with radio._lock:
                radio_seen = set(radio.seen_systems)
            with companion._lock:
                companion_seen = set(companion.seen_systems)
        finally:
            radio.close()
            companion.close()
        console = Path(sim.artifacts()["px4_log"]).read_text(errors="replace")
        devices = _expected_serial_devices(*px4_spy.seen[0], {0: "Radio", 1: "Companion"})

    assert (radio.error, companion.error) == (None, None)
    assert offboard_connected
    assert mav_0_rate == 57600
    assert 42 not in companion_seen and 43 not in radio_seen
    assert "remote port 14550" not in console
    assert f"mode: Normal, data rate: 57600 B/s on {devices[0]} @ 3000000B" in console
    assert f"mode: OnboardLowBandwidth, data rate: 50000 B/s on {devices[1]} @ 3000000B" in console
