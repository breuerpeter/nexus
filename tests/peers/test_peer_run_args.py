"""Contract tests for per-run peer arguments (``LaunchConfig.peers``, ``Sim(peers=...)``, ``--peer`` / ``--no-peer``).

Run arguments select what stands behind a vehicle's declared peer (a pinned commit, a local checkout, or an
external process via ``None``) without writing temporary Universal Scene Description (USD) layers or mutating
global environment variables.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import nexus_uav._src.build.launch as L
import nexus_uav._src.peers.containers as containers
from nexus_uav._src.api.args import parse_peer_args, sim_argparser
from nexus_uav._src.api.sim import Sim
from nexus_uav._src.config import LaunchConfig
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
from tests.peers.test_pins import Daemon, _checkout
from tests.usd import sensor_vehicle as sv

pytestmark = [pytest.mark.xdist_group("px4_ports"), pytest.mark.usefixtures("warp_cpu")]


@pytest.fixture
def isolated_daemon(monkeypatch, tmp_path, cut_network):
    """Stand-in docker daemon with isolated home, clean env, and cut network."""
    d = Daemon()
    monkeypatch.setattr(containers, "client", lambda: d)
    monkeypatch.setattr(containers, "_pump_logs", lambda container, log_path: None)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    for var in ("PX4_DIR", "NEXUS_PX4_SITL_REF", "NEXUS_XRCE_AGENT_REF"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    cut_network()
    return d


def _launch(
    tmp_path: Path,
    *,
    root: str = "",
    body: str = "",
    px4: bool = True,
    peers: dict[str, str | None] | None = None,
    rtf: float = 0.0,
):
    vehicle = sv.vehicle(tmp_path, body=body, root=root, px4=px4)
    cfg = LaunchConfig().set_vehicle(str(vehicle)).set_scene(sv.SCENE)
    cfg.runtime.device = "cpu"
    cfg.runtime.rtf = rtf
    if peers:
        for name, ref in peers.items():
            cfg.set_peer(name, ref)
    return cfg


def test_disabling_declared_px4_peer_skips_launch_without_temp_usd_layer(isolated_daemon, tmp_path):
    """``peers={"px4_sitl": None}`` skips PX4 Software In The Loop (SITL), leaves instance 0, and stamps receipt."""
    launch = _launch(tmp_path, peers={"px4_sitl": None})
    loop = L.build_from_launch(launch, run_dir=tmp_path / "run")
    try:
        assert isolated_daemon.runs == []
        assert loop.peers == []
        assert loop.settings["disabled_peers"] == ["px4_sitl"]
        assert "px4_sitl" not in loop.settings["peers"]
        assert all(d["schema"] != "NexusPx4SitlAPI" for d in loop.settings["declarations"])
    finally:
        loop.stop()


def test_run_arg_peer_pin_beats_env_var_and_records_launch_source_and_commit(isolated_daemon, tmp_path, monkeypatch):
    """``peers={"px4_sitl": checkout}`` beats ``NEXUS_PX4_SITL_REF`` and records ``source='launch'`` and HEAD commit."""
    env_checkout = tmp_path / "env-px4"
    _checkout(env_checkout)
    arg_checkout = tmp_path / "arg-px4"
    expected_sha = _checkout(arg_checkout)
    monkeypatch.setenv("NEXUS_PX4_SITL_REF", str(env_checkout))

    launch = _launch(tmp_path, peers={"px4_sitl": str(arg_checkout)})
    loop = L.build_from_launch(launch, run_dir=tmp_path / "run")
    try:
        started = isolated_daemon.started()
        assert len(started) == 1
        assert started[0]["working_dir"] == str(arg_checkout)
        pin = loop.settings["peers"]["px4_sitl"]
        assert (pin["ref"], pin["source"], pin["commit"]) == (str(arg_checkout), "launch", expected_sha)
        assert loop.settings["disabled_peers"] == []
    finally:
        loop.stop()


def test_invalid_run_arg_pin_fails_check_pin_before_starting_peers(isolated_daemon, tmp_path):
    """A malformed run-argument pin fails ``check_pin`` before any peer container starts."""
    launch = _launch(tmp_path, peers={"px4_sitl": "not-a-valid-pin"})
    with pytest.raises(ValueError, match="launch"):
        L.build_from_launch(launch, run_dir=tmp_path / "run")
    assert isolated_daemon.runs == []


def test_unknown_peer_override_fails_before_starting_peers(isolated_daemon, tmp_path):
    """Naming a peer the vehicle doesn't declare or require raises ``ValueError`` before any peer starts."""
    launch = _launch(tmp_path, peers={"nosuch": None})
    with pytest.raises(ValueError, match=r"unknown peer 'nosuch'.*px4_sitl"):
        L.build_from_launch(launch, run_dir=tmp_path / "run")
    assert isolated_daemon.runs == []


def test_disabling_required_peer_raises_value_error(isolated_daemon, tmp_path):
    """Turning off a peer that a component requires raises ``ValueError``."""

    class _SensorNeedingRenderer(Component):
        requires = ("stub_render",)

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls()

        def stages(self) -> list[Stage]:
            return [Stage("sense", "host", lambda tick: None)]

    class _StubRender:
        name = "stub_render"
        clock = "in-process"

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls()

        def start(self):
            pass

        def stop(self):
            pass

        def alive(self):
            return True

        def artifacts(self):
            return {}

    registry = sv.components(
        NexusPx4SitlAPI=Px4Fake,
        StandInSensorAPI=_SensorNeedingRenderer,
        stub_render=_StubRender,
    )
    launch = _launch(tmp_path, body=sv.prim("Eye", "StandInSensorAPI"), peers={"stub_render": None})

    with pytest.raises(ValueError, match="cannot disable required peer 'stub_render'"):
        L.build_from_launch(launch, components=registry, run_dir=tmp_path / "run")

    # Even if a peer is both declared on a prim and required by a component, disabling it fails.
    both_registry = sv.components(
        NexusPx4SitlAPI=Px4Fake,
        StandInSensorAPI=_SensorNeedingRenderer,
        StandInPeerAPI=_StubRender,
        stub_render=_StubRender,
    )
    both_dir = tmp_path / "both"
    both_dir.mkdir()
    both_launch = _launch(
        both_dir,
        body=sv.prim("Eye", "StandInSensorAPI"),
        root=sv.prim("StubPeer", "StandInPeerAPI"),
        peers={"stub_render": None},
    )
    with pytest.raises(ValueError, match="cannot disable required peer 'stub_render'"):
        L.build_from_launch(both_launch, components=both_registry, run_dir=tmp_path / "run_both")


def test_disabling_wired_companion_peer_drops_its_connections_and_serial_requirement(isolated_daemon, tmp_path):
    """Disabling a companion peer with serial and input connections lets PX4 run unthrottled without error."""
    radio = sv.radio()
    radio.clock = "free"  # skipping it must drop the rtf == 1 check

    class _DummySensor(Component):
        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls()

        def stages(self) -> list[Stage]:
            return [Stage("sense", "host", lambda tick: None)]

    registry = sv.components(NexusPx4SitlAPI=Px4Fake, StandInPeerAPI=radio, StandInSensorAPI=_DummySensor)
    root = sv.companion(autopilot=sv.PX4_PRIM, inputs={"camera": f"{sv.BODY}/Eye"})
    launch = _launch(tmp_path, body=sv.prim("Eye", "StandInSensorAPI"), root=root, peers={"radio": None}, rtf=0.0)

    loop = L.build_from_launch(launch, components=registry, run_dir=tmp_path / "run")
    try:
        assert radio.events == []
        assert loop.settings["disabled_peers"] == ["radio"]
    finally:
        loop.stop()


def test_disabling_serial_target_while_caller_peer_enabled_raises(isolated_daemon, tmp_path):
    """Disabling PX4 while a companion peer still wires a serial line to it raises ``ValueError`` before launch."""
    radio = sv.radio()
    registry = sv.components(NexusPx4SitlAPI=Px4Fake, StandInPeerAPI=radio)
    launch = _launch(tmp_path, root=sv.companion(autopilot=sv.PX4_PRIM), peers={"px4_sitl": None}, rtf=1.0)

    with pytest.raises(ValueError, match="declares no other peer this run starts"):
        L.build_from_launch(launch, components=registry, run_dir=tmp_path / "run")
    assert radio.events == []


def test_cli_peer_and_no_peer_flags_flow_through_sim_from_args():
    """``sim_argparser`` and ``Sim.from_args`` map ``--peer`` and ``--no-peer`` cleanly and reject bad input."""
    args = sim_argparser().parse_args(
        [
            "--vehicle",
            "astro_max_base",
            "--scene",
            "empty",
            "--peer",
            "px4_sitl=/tmp/my-px4",
            "--no-peer",
            "companion",
        ]
    )
    sim = Sim.from_args(args)
    assert sim._launch is not None
    assert sim._launch.peers == {"px4_sitl": "/tmp/my-px4", "companion": None}

    with pytest.raises(ValueError, match="expected NAME=REF"):
        parse_peer_args(peers=["missing-equals"])
    with pytest.raises(ValueError, match="expected NAME=REF"):
        parse_peer_args(peers=["px4_sitl="])
    with pytest.raises(ValueError, match="expected NAME=REF"):
        parse_peer_args(peers=["px4_sitl=line1\nline2"])
    with pytest.raises(ValueError, match="conflicting or duplicate"):
        parse_peer_args(peers=["px4_sitl=/x"], no_peers=["px4_sitl"])
    with pytest.raises(ValueError, match="duplicate"):
        parse_peer_args(peers=["px4_sitl=a", "px4_sitl=b"])
    with pytest.raises(ValueError, match="expected a peer name"):
        parse_peer_args(no_peers=["  "])

    # LaunchConfig validates blank names, blank refs, and duplicate stripped keys directly and through Sim(peers=).
    with pytest.raises(ValueError, match="non-empty"):
        LaunchConfig(peers={"  ": None})
    with pytest.raises(ValueError, match="non-empty single line"):
        LaunchConfig().set_peer("px4_sitl", "   ")
    with pytest.raises(ValueError, match="duplicate peer entry"):
        LaunchConfig(peers={"px4_sitl": "a", " px4_sitl ": "b"})
    direct = Sim("astro_max_base", scene="empty", peers={" px4_sitl ": " /tmp/alt "})
    assert direct._launch is not None and direct._launch.peers == {"px4_sitl": "/tmp/alt"}
