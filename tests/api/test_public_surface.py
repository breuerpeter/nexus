"""The public surface: what a script imports from nexus_uav, pinned as one list.

The shipped guidance and estimator classes are *internal*: a flight holds the guidance it built, the
vehicle's Universal Scene Description (USD) file declares the rest, and a PX4 script imports its client
from ``nexus_uav.px4``.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest


def test_top_level_exports_exist():
    import nexus_uav as nx

    for name in ("Sim", "logger"):
        assert hasattr(nx, name), f"nexus_uav.{name} should be a public export"
        assert name in nx.__all__, f"nexus_uav.{name} should be listed in __all__"


def test_dropped_pilot_exports_are_gone():
    import nexus_uav as nx

    for name in ("Pilot", "Px4Pilot", "wait_until"):
        assert name not in nx.__all__, f"nexus_uav.{name} should no longer be a public export"


def test_a_script_imports_the_px4_client_and_the_mission_plan_types_from_nexus_px4():
    """A script imports the PX4 client and the mission plan types from `nexus_uav.px4`, and the top level
    names nothing of PX4.

    Given the package, when a script runs `from nexus_uav.px4 import OffboardClient, MissionItem, Plan,
    read_plan` and imports the mission item constants the PX4 scripts use, then each name resolves to
    its definition in the PX4 Software In The Loop (SITL) peer's folder, and `nexus_uav.__all__` holds no
    PX4 name.
    """
    import nexus_uav as nx
    from nexus_uav.px4 import (
        FRAME_GLOBAL,
        FRAME_GLOBAL_RELATIVE_ALT,
        NAV_FENCE_CIRCLE_EXCLUSION,
        NAV_FENCE_CIRCLE_INCLUSION,
        NAV_FENCE_POLYGON_VERTEX_EXCLUSION,
        NAV_FENCE_POLYGON_VERTEX_INCLUSION,
        NAV_RALLY_POINT,
        NAV_TAKEOFF,
        NAV_WAYPOINT,
        CommandAck,
        CommandError,
        MissionItem,
        OffboardClient,
        Plan,
        StatusText,
        geofence_circle,
        geofence_polygon,
        rally_point,
        read_plan,
    )

    in_peer_folder = all(
        obj.__module__.startswith("nexus_uav._src.peers.px4_sitl.")
        for obj in (
            OffboardClient,
            StatusText,
            CommandAck,
            CommandError,
            MissionItem,
            Plan,
            read_plan,
            geofence_polygon,
            geofence_circle,
            rally_point,
        )
    )
    # The MAVLink values of the exported mission, geofence, and rally constants.
    constants = (
        NAV_WAYPOINT,
        NAV_TAKEOFF,
        FRAME_GLOBAL,
        FRAME_GLOBAL_RELATIVE_ALT,
        NAV_FENCE_POLYGON_VERTEX_INCLUSION,
        NAV_FENCE_POLYGON_VERTEX_EXCLUSION,
        NAV_FENCE_CIRCLE_INCLUSION,
        NAV_FENCE_CIRCLE_EXCLUSION,
        NAV_RALLY_POINT,
    )
    px4_names = [
        n
        for n in nx.__all__
        if "px4" in n.lower()
        or n
        in (
            "MissionItem",
            "Plan",
            "read_plan",
            "StatusText",
            "CommandAck",
            "CommandError",
            "geofence_polygon",
            "geofence_circle",
            "rally_point",
        )
    ]
    assert (in_peer_folder, constants, px4_names) == (
        True,
        (16, 22, 0, 3, 5001, 5002, 5003, 5004, 5100),
        [],
    )
    px4_doc = (_API_REFERENCE / "px4.md").read_text()
    for name in ("StatusText", "CommandAck", "CommandError", "geofence_polygon", "geofence_circle", "rally_point"):
        assert f"::: nexus_uav.px4.{name}" in px4_doc


# The API reference pages: a `::: nexus.<Name>` directive with one dotted segment documents a
# public export; the `_src` directives in guidance.md have more segments and stay out.
_API_REFERENCE = Path(__file__).resolve().parents[2] / "docs" / "reference" / "api"
_DIRECTIVE = re.compile(r"^::: nexus_uav\.(\w+)$", re.MULTILINE)
_IMPORT_LINE = re.compile(r"^from nexus_uav import (.+)$", re.MULTILINE)

# The public surface, pinned: every name `import nexus_uav` exports, sorted. A removed name needs no test of its
# absence: it leaves this list. The run's entry and its helpers, the component contract with its stage, tick,
# signal and sensor-run types, the registry and its registration call, the peer contract, the container peer a
# project's container peer subclasses and the image a peer builds from a folder, the catalog and the launch
# config, the signal value types a component reads or writes, the error a run with no verdict raises, and the
# logger.
PINNED = [
    "BaroSample",
    "BuildContext",
    "Catalog",
    "Component",
    "ContainerPeer",
    "GpsSample",
    "Image",
    "ImuSample",
    "LaunchConfig",
    "LayerSpec",
    "LidarScan",
    "MagSample",
    "NexusPlugin",
    "OptixCameraSensor",
    "OptixLidarSensor",
    "Peer",
    "PointCloud",
    "PoseTwist",
    "PositionGoal",
    "PresetSpec",
    "RecordingSink",
    "ReferenceTrajectory",
    "Registry",
    "RerunRecordingSink",
    "RolloutResult",
    "RolloutState",
    "RotorPropulsion",
    "RunError",
    "Signal",
    "Sim",
    "SimTime",
    "Stage",
    "TestCameraSensor",
    "Tick",
    "WarpCameraSensor",
    "WarpLidarSensor",
    "Waypoints",
    "ensure_image",
    "logger",
    "register",
    "rollout_open_loop",
    "save_run_artifacts",
    "sim_argparser",
]


def test_the_public_surface_is_the_pinned_list_and_the_reference_documents_each_name():
    """`import nexus_uav` exports exactly the pinned list, and the API reference documents each name.

    Given a fresh interpreter, when it imports `nexus_uav`, then `__all__` equals the pinned literal, each name
    resolves, and the API reference holds a `::: nexus_uav.<Name>` directive for each.
    """
    code = (
        "import json, nexus_uav as nx\n"
        "print('>', json.dumps([sorted(nx.__all__), [n for n in nx.__all__ if not hasattr(nx, n)]]))"
    )
    out = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    marked = [line[2:] for line in out.stdout.splitlines() if line.startswith("> ")]
    exported, unresolved = json.loads(marked[0]) if marked else ([], ["no output"])
    documented = set()
    for page in sorted(_API_REFERENCE.glob("*.md")):
        documented |= set(_DIRECTIVE.findall(page.read_text()))

    assert (exported, unresolved, [n for n in PINNED if n not in documented]) == (PINNED, [], []), out.stderr


def test_state_is_no_longer_a_public_export():
    """`nexus_uav.State` is no longer a public export."""
    import nexus_uav as nx

    assert "State" not in nx.__all__
    with pytest.raises(ImportError):
        from nexus_uav import State  # noqa: F401


def test_api_reference_documents_no_state():
    """The API reference documents no `State`."""
    import nexus_uav as nx

    names = []
    for page in sorted(_API_REFERENCE.glob("*.md")):
        names += _DIRECTIVE.findall(page.read_text())
    for line in _IMPORT_LINE.findall((_API_REFERENCE / "core.md").read_text()):
        names += [name.strip() for name in line.split(",")]
    assert names, "no reference directive found"
    assert [name for name in names if name not in nx.__all__] == []
    assert "State" not in names


def test_nexus_catalog_loads_the_bundled_catalog():
    """`nexus_uav.Catalog` names the vehicle and scene catalog.

    Given a fresh interpreter, when it imports `nexus_uav`, then `nexus_uav.Catalog` loads the bundled catalog
    with its three vehicles.
    """
    code = "import nexus_uav as nx; print(sorted(nx.Catalog.from_yaml().vehicles))"
    out = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert out.stdout.strip() == "['astro_max_base', 'astro_max_fpv', 'quad']", out.stderr


def test_importing_core_loads_no_newton():
    """Importing core loads no `newton`: core runs on Warp, never on a physics backend."""
    code = "import sys, nexus_uav._src.core; print('newton' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert out.stdout.split() == ["False"]


def test_envsample_and_environment_are_no_longer_public_exports():
    """`EnvSample` and `Environment` leave the public surface and the API reference."""
    import nexus_uav as nx

    assert "EnvSample" not in nx.__all__ and "Environment" not in nx.__all__
    with pytest.raises(ImportError):
        from nexus_uav import EnvSample  # noqa: F401


def test_api_reference_documents_no_envsample():
    """`EnvSample` and `Environment` leave the public surface and the API reference."""
    names = []
    for page in sorted(_API_REFERENCE.glob("*.md")):
        names += _DIRECTIVE.findall(page.read_text())
    for line in _IMPORT_LINE.findall((_API_REFERENCE / "core.md").read_text()):
        names += [name.strip() for name in line.split(",")]
    assert "EnvSample" not in names and "Environment" not in names


def test_the_public_surface_names_no_measurement():
    """The public surface names no `Measurement`.

    Given a fresh interpreter, when it imports `nexus_uav`, then `Measurement` isn't in `nexus_uav.__all__`, and
    `nexus_uav.Measurement` raises `AttributeError`.
    """
    code = (
        "import nexus_uav as nx\n"
        "try:\n"
        "    nx.Measurement\n"
        "    raised = False\n"
        "except AttributeError:\n"
        "    raised = True\n"
        "print('Measurement' in nx.__all__, raised)"
    )
    out = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert out.stdout.strip() == "False True", out.stderr


def test_bodystate_and_jointstate_leave_the_public_surface():
    """`BodyState` and `JointState` leave the public surface.

    Given a fresh interpreter, when it imports `nexus_uav`, then neither name is in `nexus_uav.__all__` and
    `nexus_uav.BodyState` raises `AttributeError`.
    """
    code = (
        "import nexus_uav as nx\n"
        "print('>', [n for n in ('BodyState', 'JointState') if n in nx.__all__], end=' ')\n"
        "try:\n    nx.BodyState\nexcept AttributeError:\n    print('raises')\nelse:\n    print('resolves')"
    )
    out = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)

    assert out.stdout.strip() == "> [] raises", out.stdout + out.stderr


def test_public_companion_and_px4_fake_exports_and_sdk_isolation():
    """``nexus_uav.companion``, ``nexus_uav.serial_bridge``, and ``nexus_uav.px4`` export peers and test fakes while ``nexus_uav.sdk`` stays isolated."""
    import nexus_uav as nx
    import nexus_uav.companion as companion_mod
    import nexus_uav.sdk as sdk
    import nexus_uav.serial_bridge as serial_bridge_mod
    from nexus_uav.companion import Companion, CompanionFake, QemuArm64Fake, QemuArm64Peer
    from nexus_uav.px4 import Px4Fake
    from nexus_uav.serial_bridge import SerialBridge, SerialBridgeFake

    assert Companion.__module__ == "nexus_uav._src.peers.companion.runner"
    assert CompanionFake.__module__ == "nexus_uav._src.peers.companion.fake"
    assert QemuArm64Peer.__module__ == "nexus_uav._src.peers.qemu_arm64.runner"
    assert QemuArm64Fake.__module__ == "nexus_uav._src.peers.qemu_arm64.fake"
    assert dir(companion_mod) == ["Companion", "CompanionFake", "QemuArm64Fake", "QemuArm64Peer"]
    assert SerialBridge.__module__ == "nexus_uav._src.peers.serial_bridge.runner"
    assert SerialBridgeFake.__module__ == "nexus_uav._src.peers.serial_bridge.fake"
    assert Px4Fake.__module__ == "nexus_uav._src.peers.px4_sitl.fake"
    assert dir(serial_bridge_mod) == ["SerialBridge", "SerialBridgeFake"]
    with pytest.raises(AttributeError, match="no attribute 'Missing'"):
        _ = serial_bridge_mod.Missing
    assert not (
        {"Companion", "CompanionFake", "QemuArm64Peer", "QemuArm64Fake", "Px4Fake", "SerialBridge", "SerialBridgeFake"}
        & set(nx.__all__)
    )
    assert not ({"SerialBridge", "SerialBridgeFake", "QemuArm64Peer", "QemuArm64Fake"} & set(sdk.__all__))
    assert sorted(
        re.findall(r"^::: nexus_uav\.companion\.(\w+)$", (_API_REFERENCE / "companion.md").read_text(), re.M)
    ) == ["Companion", "CompanionFake", "QemuArm64Fake", "QemuArm64Peer"]
    assert sorted(
        re.findall(r"^::: nexus_uav\.serial_bridge\.(\w+)$", (_API_REFERENCE / "serial_bridge.md").read_text(), re.M)
    ) == ["SerialBridge", "SerialBridgeFake"]
    assert "::: nexus_uav.px4.Px4Fake" in (_API_REFERENCE / "px4.md").read_text()
    from nexus_uav.px4 import px4_command

    assert callable(px4_command) and "px4_command" not in nx.__all__
    assert "::: nexus_uav.px4.px4_command" in (_API_REFERENCE / "px4.md").read_text()

    code = (
        "import json, sys, nexus_uav.sdk as sdk\n"
        "for n in sdk.__all__: getattr(sdk, n)\n"
        "print('>', json.dumps([m for m in sys.modules if 'companion' in m or 'qemu_arm64' in m or 'px4' in m or 'serial_bridge' in m]))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert json.loads(next(ln[2:] for ln in out.stdout.splitlines() if ln.startswith("> "))) == []

    no_mav = (
        "import sys\n"
        "for m in ('pymavlink', 'docker', 'boto3', 'rerun', 'ovrtx', 'torch', 'warp_optix'): sys.modules[m] = None\n"
        "from nexus_uav.companion import CompanionFake, QemuArm64Peer, QemuArm64Fake\n"
        "print(CompanionFake.name, QemuArm64Peer.name, QemuArm64Fake.name)"
    )
    assert (
        subprocess.run([sys.executable, "-c", no_mav], check=True, capture_output=True, text=True).stdout.strip()
        == "companion qemu_arm64 qemu_arm64"
    )
    no_mav_sb = (
        "import sys; sys.modules['pymavlink'] = None; "
        "from nexus_uav.serial_bridge import SerialBridge, SerialBridgeFake; "
        "print(SerialBridge.name, SerialBridgeFake.name)"
    )
    assert (
        subprocess.run([sys.executable, "-c", no_mav_sb], check=True, capture_output=True, text=True).stdout.strip()
        == "serial_bridge serial_bridge"
    )

    import nexus_uav.ouster_udp as ouster_udp_mod
    from nexus_uav.ouster_udp import OusterUdpFake, OusterUdpPeer

    assert OusterUdpPeer.__module__ == "nexus_uav._src.peers.ouster_udp.runner"
    assert OusterUdpFake.__module__ == "nexus_uav._src.peers.ouster_udp.fake"
    assert dir(ouster_udp_mod) == ["OusterUdpFake", "OusterUdpPeer"]
    with pytest.raises(AttributeError, match="no attribute 'Missing'"):
        _ = ouster_udp_mod.Missing
    assert not ({"OusterUdpPeer", "OusterUdpFake"} & set(nx.__all__))
    assert not ({"OusterUdpPeer", "OusterUdpFake"} & set(sdk.__all__))
    assert sorted(
        re.findall(r"^::: nexus_uav\.ouster_udp\.(\w+)$", (_API_REFERENCE / "ouster_udp.md").read_text(), re.M)
    ) == ["OusterUdpFake", "OusterUdpPeer"]
    no_opt_ouster = (
        "import sys\n"
        "for m in ('ouster', 'docker', 'pymavlink', 'ovrtx', 'torch', 'rerun'): sys.modules[m] = None\n"
        "from nexus_uav.ouster_udp import OusterUdpPeer, OusterUdpFake\n"
        "print(OusterUdpPeer.name, OusterUdpFake.name)"
    )
    assert (
        subprocess.run([sys.executable, "-c", no_opt_ouster], check=True, capture_output=True, text=True).stdout.strip()
        == "ouster_udp ouster_udp"
    )

    import nexus_uav.sim2real as sim2real_mod

    assert not (set(sim2real_mod.__all__) & set(nx.__all__))
    assert not (set(sim2real_mod.__all__) & set(sdk.__all__))
    assert dir(sim2real_mod) == sorted(sim2real_mod.__all__)
    with pytest.raises(AttributeError, match="no attribute 'Missing'"):
        _ = sim2real_mod.Missing
    sim2real_doc = (_API_REFERENCE / "sim2real.md").read_text()
    for name in (
        "RotorSpec",
        "VehicleSpec",
        "FlightConfig",
        "load_vehicle_spec",
        "recover_flight_config",
        "estimate_hover",
        "slice_flying_windows",
        "score_windows",
        "evaluate_flight",
        "build_nuisance_layer_usda",
        "CalibrationParams",
        "CalibrationBounds",
        "CalibrationConfig",
        "CalibrationResult",
        "build_calibration_layer_usda",
        "warm_start_analytical_params",
        "fit_analytical_parameters",
        "BenchmarkReport",
        "build_benchmark_report",
        "format_markdown_report",
        "write_json_report",
        "write_comparison_rrd",
    ):
        assert f"::: nexus_uav.sim2real.{name}" in sim2real_doc
    no_opt_s2r = (
        "import sys\n"
        "for m in ('pyulog', 'scipy', 'rerun', 'docker', 'pymavlink'): sys.modules[m] = None\n"
        "import nexus_uav.sim2real as s2r\n"
        "print(len(s2r.__all__))\n"
    )
    assert int(
        subprocess.run([sys.executable, "-c", no_opt_s2r], check=True, capture_output=True, text=True).stdout.strip()
    ) == len(sim2real_mod.__all__)
