"""The replay of a flight's ULog into PX4 Software In The Loop (SITL), #429: the rows it sends, the hold across a
gap in the stick rows, the PX4 it flies, the topics of an instance, the parameters PX4 boots on, and a whole
replayed flight.

The unit tests read a ULog the test writes, `ulog_file`. The test marked ``px4_sitl`` flies through ``nx.Sim``,
which builds and launches PX4 from the tree on this machine, so it needs docker and a PX4 tree carrying the
airframe the sim flies; it skips without one.
"""

import subprocess
import sys

import pytest

import nexus_uav._src.peers.containers as containers
from nexus_uav._src.peers.pins import PeerPin
from nexus_uav._src.peers.px4_sitl import native
from nexus_uav._src.peers.px4_sitl.replay import Sample, address, boot_params, px4_pin, samples
from nexus_uav.px4 import replay
from tests.peers.px4_sitl import ulog_file

_STICK = [
    ("uint64_t", "timestamp"),
    ("uint64_t", "timestamp_sample"),
    ("float", "roll"),
    ("float", "pitch"),
    ("float", "yaw"),
    ("float", "throttle"),
    ("bool", "valid"),
    ("uint8_t", "data_source"),
]
_COMMAND = [
    ("uint64_t", "timestamp"),
    ("float", "param1"),
    ("uint32_t", "command"),
    ("uint8_t", "target_system"),
    ("uint8_t", "source_system"),
    ("bool", "from_external"),
]
_LINK = [("uint64_t", "timestamp"), ("uint8_t", "type"), ("bool", "heartbeat_type_gcs")]


def _stick(t: int, roll: float, valid: bool = True) -> tuple:
    """A stick row at `t` microseconds with `roll`, the other axes at rest, from a MAVLink source."""
    return (t, t, roll, 0.0, 0.0, 0.5, valid, 2)


def _stick_values(t: int, roll: float) -> dict:
    """The fields of `_stick(t, roll)` by name."""
    return {
        "timestamp": t,
        "timestamp_sample": t,
        "roll": roll,
        "pitch": 0.0,
        "yaw": 0.0,
        "throttle": 0.5,
        "valid": True,
        "data_source": 2,
    }


def test_a_replay_sends_each_valid_stick_row_external_command_and_link_status_row_and_nothing_else(tmp_path):
    """A replay sends each valid stick row, each external command and each link status row of the log, and nothing
    else; a topic the log lacks sends nothing.

    Given a ULog with a valid and an invalid stick row, an external and an internal command, and a link status row,
    then the samples hold the valid row, the external command and the status row, each with its logged content and
    time. Given a ULog with no stick topic, then the samples hold the command and the status row alone.
    """
    commands = (_COMMAND, [(3_000_000, 1.0, 176, 1, 255, True), (3_500_000, 0.0, 512, 1, 1, False)])
    links = (_LINK, [(4_000_000, 3, True)])
    sticks = (_STICK, [_stick(1_000_000, 0.25), _stick(2_000_000, 0.5, valid=False)])
    whole = ulog_file.write(
        tmp_path / "whole.ulg",
        topics={"manual_control_setpoint": sticks, "vehicle_command": commands, "telemetry_status": links},
    )
    stickless = ulog_file.write(
        tmp_path / "stickless.ulg", topics={"vehicle_command": commands, "telemetry_status": links}
    )

    command = Sample(
        3_000_000,
        "vehicle_command",
        {
            "timestamp": 3_000_000,
            "param1": 1.0,
            "command": 176,
            "target_system": 1,
            "source_system": 255,
            "from_external": True,
        },
    )
    link = Sample(4_000_000, "telemetry_status", {"timestamp": 4_000_000, "type": 3, "heartbeat_type_gcs": True})
    stick = Sample(1_000_000, "manual_control_input", _stick_values(1_000_000, 0.25))
    assert (samples(whole), samples(stickless)) == ([stick, command, link], [command, link])


def test_a_replay_holds_the_last_stick_sample_across_a_gap_while_the_next_row_is_valid(tmp_path):
    """Across a gap in the stick rows, the replay holds the last sample while the next row is valid, and sends
    nothing more when the next row is invalid.

    Given stick rows at 1.0, 1.2 and 1.4 s and the next at 2.4 s, valid, then copies of the row at 1.4 s fill the
    gap at the rows' own period, 1.6 to 2.2 s, each with its own time. Given the row at 2.4 s invalid, then no
    copy.
    """
    before = [_stick(1_000_000, 0.0), _stick(1_200_000, 0.0), _stick(1_400_000, 0.25)]
    held = ulog_file.write(
        tmp_path / "held.ulg", topics={"manual_control_setpoint": (_STICK, [*before, _stick(2_400_000, 0.5)])}
    )
    lost = ulog_file.write(
        tmp_path / "lost.ulg",
        topics={"manual_control_setpoint": (_STICK, [*before, _stick(2_400_000, 0.5, valid=False)])},
    )

    def sent(ulog):
        return [(s.time, s.values["timestamp"], s.values["roll"]) for s in samples(ulog)]

    rows = [(1_000_000, 1_000_000, 0.0), (1_200_000, 1_200_000, 0.0), (1_400_000, 1_400_000, 0.25)]
    copies = [(t, t, 0.25) for t in (1_600_000, 1_800_000, 2_000_000, 2_200_000)]
    assert (sent(held), sent(lost)) == ([*rows, *copies, (2_400_000, 2_400_000, 0.5)], rows)


def test_a_replay_flies_the_px4_commit_the_log_names_or_the_px4_the_caller_names(tmp_path):
    """The replay flies the PX4 commit the log names, or the PX4 the caller names.

    Given a ULog whose `ver_sw` is commit `b…b`, a vehicle pinned to `PX4/PX4-Autopilot@a…a` and no PX4 named, then
    the pin is `PX4/PX4-Autopilot@b…b`. Given the PX4 `example/px4@c…c` named, then the pin is that one.
    """
    ulog = ulog_file.write(tmp_path / "flight.ulg", info={"ver_sw": "b" * 40})
    default = PeerPin(ref=f"PX4/PX4-Autopilot@{'a' * 40}", source="a test")

    pins = (px4_pin(ulog, None, default).ref, px4_pin(ulog, f"example/px4@{'c' * 40}", default).ref)

    assert pins == (f"PX4/PX4-Autopilot@{'b' * 40}", f"example/px4@{'c' * 40}")


@pytest.mark.usefixtures("warp_cpu")
def test_a_log_whose_commit_the_pins_repo_lacks_fails_before_any_peer_starts(tmp_path, monkeypatch):
    """A log whose commit the pin's repo lacks fails before any peer starts.

    Given a ULog whose `ver_sw` no fetch finds, when a script replays it on the fixture vehicle, then an error names
    the commit and says how to name a tree, the keyword `px4`, and no container started.
    """
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    from tests.usd import sensor_vehicle as sv

    commit = "0123456789abcdef0123456789abcdef01234567"
    ulog = ulog_file.write(tmp_path / "flight.ulg", info={"ver_sw": commit})
    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # a cache that holds no PX4 tree
    monkeypatch.delenv("NEXUS_CACHE_DIR", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)
    monkeypatch.setenv(native.BACKEND_ENV, "docker")
    run = subprocess.run
    fetch_calls = []

    def no_such_commit(args, *a, **kw):
        """The network's answer to a fetch of a commit no repository holds; every other command runs."""
        if args[0] == "git" and "fetch" in args:
            fetch_calls.append(list(args))
            raise subprocess.CalledProcessError(128, args, stderr="fatal: remote error: not our ref")
        return run(args, *a, **kw)

    monkeypatch.setattr(subprocess, "run", no_such_commit)
    daemon_calls = []

    def daemon():
        daemon_calls.append("client")
        raise RuntimeError("the test's docker daemon starts no container")

    monkeypatch.setattr(containers, "client", daemon)

    error = None
    try:
        replay(ulog, sv.vehicle(tmp_path), scene=sv.SCENE, airframe="astro_max", device="cpu", run_dir=tmp_path / "run")
    except Exception as exc:  # the test reads which error the replay raised
        error = exc

    assert (commit in str(error), "px4" in str(error), bool(fetch_calls), daemon_calls) == (
        True,
        True,
        True,
        [],
    ), error


def test_a_sample_for_another_instance_goes_to_its_topics_and_a_command_targets_its_system_id():
    """On an instance other than 0, each sample goes to that instance's topics and each command targets its system
    id.

    Given a mode command whose logged target is system 1, when it goes to instance 2, then its topic is
    `px4_2/fmu/in/vehicle_command` and its `target_system` is 3.
    """
    command = Sample(3_000_000, "vehicle_command", {"timestamp": 3_000_000, "command": 176, "target_system": 1})

    out = address(command, 2)

    assert (out.topic.removeprefix("rt/"), out.values["target_system"]) == ("px4_2/fmu/in/vehicle_command", 3)


def test_px4_boots_on_the_logs_parameters_without_the_skipped_ones_with_the_callers_delta_on_top(tmp_path):
    """PX4 boots on the log's parameters, minus the skipped ones, plus the caller's delta, with `UXRCE_DDS_SYNCT`
    0; the delta wins over the log.

    Given a ULog with `MPC_XY_VEL_MAX` 12, `MPC_Z_VEL_MAX_UP` 3, `UXRCE_DDS_SYNCT` 1, `COM_POWER_COUNT` 2,
    which denies arming on SITL's one power source, and `ZENOH_ENABLE` 1, which starts Zenoh in place of the bridge, and a delta of `MPC_XY_VEL_MAX` 5, then the boot parameters
    are `MPC_XY_VEL_MAX` 5, `MPC_Z_VEL_MAX_UP` 3 and `UXRCE_DDS_SYNCT` 0.
    """
    ulog = ulog_file.write(
        tmp_path / "flight.ulg",
        params={
            "MPC_XY_VEL_MAX": 12.0,
            "MPC_Z_VEL_MAX_UP": 3.0,
            "UXRCE_DDS_SYNCT": 1,
            "COM_POWER_COUNT": 2,
            "ZENOH_ENABLE": 1,
        },
    )

    booted = boot_params(ulog, {"MPC_XY_VEL_MAX": 5.0})

    assert booted == {"MPC_XY_VEL_MAX": 5.0, "MPC_Z_VEL_MAX_UP": 3.0, "UXRCE_DDS_SYNCT": 0}


def _stand_in_dds(monkeypatch, *, matched: tuple[str, ...], tick: float, ends: float = float("inf")):
    """Stand in for the Data Distribution Service and the run: a writer whose topic ends in a name of `matched`
    has a reader, and the run's step advances `tick` seconds and answers false once the run reaches `ends`. Return the
    topics written, in order, and the run.
    """
    import cyclonedds.domain
    import cyclonedds.pub
    import cyclonedds.topic

    from nexus_uav._src.peers.px4_sitl import OFFBOARD_PORT
    from nexus_uav._src.peers.px4_sitl import replay as module

    written = []

    class Topic:
        def __init__(self, participant, name, kind):
            self.name = name

    class Writer:
        def __init__(self, participant, topic):
            self.topic = topic.name

        def get_matched_subscriptions(self):
            return [object()] if self.topic.endswith(matched) else []

        def write(self, message):
            written.append(self.topic)

    class Run:
        def __init__(self):
            self.time = 0.0
            self.ports = {"offboard": {"port": OFFBOARD_PORT}}

        def step(self):
            self.time += tick
            return self.time < ends

    monkeypatch.setattr(cyclonedds.domain, "DomainParticipant", lambda domain: object())
    monkeypatch.setattr(cyclonedds.pub, "DataWriter", Writer)
    monkeypatch.setattr(cyclonedds.topic, "Topic", Topic)
    monkeypatch.setattr(module, "_message_type", lambda tree, name: name)
    monkeypatch.setattr(module, "versions", lambda tree: dict.fromkeys(module._MESSAGES, 0))
    monkeypatch.setattr(module, "_message", lambda kind, values: values)
    monkeypatch.setattr(module, "_MATCH_HOLD_S", 0.0)
    return written, Run()


def test_a_replay_fails_when_a_due_sample_never_reaches_px4(tmp_path, monkeypatch):
    """A replay whose later topic no reader ever matches fails, and names the topic and the unsent samples.

    Given a ULog with a stick row at 1 s, then a command at 2 s and a link status row at 3 s, and a bridge that
    reads the sticks alone, when the replay flies to the log's end, then it raises a run error that names the
    command's topic and 2 unsent samples of 3, and the stick row alone went out.
    """
    from nexus_uav import RunError
    from nexus_uav._src.peers.px4_sitl import replay as module

    written, run = _stand_in_dds(monkeypatch, matched=("manual_control_input",), tick=0.5)
    log = module.read(
        ulog_file.write(
            tmp_path / "flight.ulg",
            topics={
                "manual_control_setpoint": (_STICK, [_stick(1_000_000, 0.25)]),
                "vehicle_command": (_COMMAND, [(2_000_000, 1.0, 176, 1, 255, True)]),
                "telemetry_status": (_LINK, [(3_000_000, 3, True)]),
            },
        )
    )

    with pytest.raises(RunError) as failure:
        module.fly(run, log, tmp_path)

    message = str(failure.value)
    assert (written, "rt/fmu/in/vehicle_command" in message, "2 of the replay's 3 samples" in message) == (
        ["rt/fmu/in/manual_control_input"],
        True,
        True,
    )


def test_a_replay_sends_the_samples_due_at_the_last_step_before_it_ends(tmp_path, monkeypatch):
    """A replay sends a sample due exactly at the log's end and one due between its last two ticks.

    Given a ULog whose last row, a command, is at 3.0 s, and a run that steps 0.5 s, then the command goes out.
    Given a ULog whose last row is at 3.2 s, then the run's last step reaches 3.5 s and the command goes out.
    In both, the replay steps the run on 0.5 s past the log's end, so PX4 takes the final command before it stops.
    """
    from nexus_uav._src.peers.px4_sitl import replay as module

    sent = []
    for end in (3_000_000, 3_200_000):
        written, run = _stand_in_dds(monkeypatch, matched=("vehicle_command",), tick=0.5)
        log = module.read(
            ulog_file.write(
                tmp_path / f"flight{end}.ulg",
                topics={
                    "vehicle_command": (_COMMAND, [(1_000_000, 1.0, 176, 1, 255, True), (end, 0.0, 400, 1, 255, True)])
                },
            )
        )
        module.fly(run, log, tmp_path)
        sent.append((len(written), run.time >= end / 1e6 + 0.5))

    assert sent == [(2, True), (2, True)]


def test_a_replay_whose_run_ends_before_the_logs_end_fails_unless_the_caller_capped_the_steps(tmp_path, monkeypatch):
    """A run that ends before the log's end fails the replay, unless the caller capped the run's steps.

    Given a ULog with a command at 1 s and another at 5 s, and a run that ends at 2 s, when the replay flies, then
    it raises a run error that names the end, 2.0 s, and 1 unsent sample of 2. Given the caller capped the steps,
    then it returns, and the first command alone went out.
    """
    from nexus_uav import RunError
    from nexus_uav._src.peers.px4_sitl import replay as module

    log = module.read(
        ulog_file.write(
            tmp_path / "flight.ulg",
            topics={
                "vehicle_command": (
                    _COMMAND,
                    [(1_000_000, 1.0, 176, 1, 255, True), (5_000_000, 0.0, 400, 1, 255, True)],
                )
            },
        )
    )
    _, run = _stand_in_dds(monkeypatch, matched=("vehicle_command",), tick=0.5, ends=2.0)
    with pytest.raises(RunError) as early:
        module.fly(run, log, tmp_path)
    written_capped, run = _stand_in_dds(monkeypatch, matched=("vehicle_command",), tick=0.5, ends=2.0)
    module.fly(run, log, tmp_path, capped=True)

    assert ("2.0 s" in str(early.value), "1 of 2 samples unsent" in str(early.value), len(written_capped)) == (
        True,
        True,
        1,
    )


def test_a_replay_attaches_explicit_px4_and_xrce_peers_without_temp_usd_layer(tmp_path, monkeypatch):
    """``replay`` passes the caller's ``layer`` straight through and attaches explicit ``Px4MavlinkController``,
    ``Px4Sitl``, and ``XrceAgent`` on Pure Plant vehicles without writing temporary Universal Scene Description (USD)
    layers.
    """
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    import os

    import nexus_uav._src.api.sim as api
    from nexus_uav._src.peers.px4_sitl import replay as module
    from nexus_uav.px4 import Px4MavlinkController, Px4Sitl, XrceAgent
    from tests.usd import sensor_vehicle as sv

    seen: dict = {}

    class Run:
        def __init__(self, vehicle, **keywords):
            seen["layer"] = keywords.get("layer")
            seen["components"] = keywords.get("components")
            seen["peers"] = keywords.get("peers")
            seen["variable"] = os.environ.get("NEXUS_PX4_SITL_REF")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def start(self):
            pass

        def artifacts(self):
            return {}

    px4 = tmp_path / "px4"
    px4.mkdir()
    (px4 / "Makefile").write_text("px4_sitl:\n")
    callers = tmp_path / "overrides.usda"
    callers.write_text("#usda 1.0\n")
    monkeypatch.setattr(api, "Sim", Run)
    monkeypatch.setattr(module, "fly", lambda run, log, tree, **kw: None)
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)
    ulog = ulog_file.write(tmp_path / "flight.ulg", info={"ver_sw": "0" * 40}, params={"MPC_XY_VEL_MAX": 5.0})

    replay(ulog, sv.vehicle(tmp_path), scene=sv.SCENE, airframe="astro_max", px4=str(px4), layer=str(callers))

    assert seen["layer"] == str(callers)
    assert any(isinstance(c, Px4MavlinkController) for c in seen["components"])
    px4_peer = next(p for p in seen["peers"] if isinstance(p, Px4Sitl))
    assert px4_peer.airframe == "astro_max"
    assert px4_peer.pin is not None and px4_peer.pin.ref == str(px4)
    assert px4_peer.params["MPC_XY_VEL_MAX"] == "5.0"
    assert any(isinstance(p, XrceAgent) for p in seen["peers"])
    assert seen["variable"] is None and os.environ.get("NEXUS_PX4_SITL_REF") is None


def test_a_replay_starts_px4_clean_unless_the_caller_keeps_the_store(tmp_path, monkeypatch):
    """A replay starts PX4 from nothing an earlier run stored, and keeps the store when the caller asks.

    Given a ULog and a PX4 tree named, when a script replays it with no `clean`, then the run it starts is clean.
    When the script passes `clean=False`, then the run keeps the store.
    """
    pytest.importorskip("newton")
    pytest.importorskip("pxr")

    import nexus_uav._src.api.sim as api
    from nexus_uav._src.peers.px4_sitl import replay as module
    from tests.usd import sensor_vehicle as sv

    started = []

    class Run:
        def __init__(self, vehicle, **keywords):
            started.append(keywords["clean"])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def start(self):
            pass

        def artifacts(self):
            return {}

    px4 = tmp_path / "px4"
    px4.mkdir()
    (px4 / "Makefile").write_text("px4_sitl:\n")
    monkeypatch.setattr(api, "Sim", Run)
    monkeypatch.setattr(module, "fly", lambda run, log, tree, **kw: None)
    ulog = ulog_file.write(tmp_path / "flight.ulg", info={"ver_sw": "0" * 40})
    vehicle = sv.vehicle(tmp_path)

    replay(ulog, vehicle, scene=sv.SCENE, airframe="astro_max", px4=str(px4))
    replay(ulog, vehicle, scene=sv.SCENE, airframe="astro_max", px4=str(px4), clean=False)

    assert started == [True, False]


def test_a_sample_goes_to_the_topic_of_the_message_version_the_px4_tree_states(tmp_path):
    """A sample goes to the topic PX4 names for its message's version: `_v<version>` after the name, and no
    ending for version 0 or a definition that states none.

    Given a PX4 tree whose stick message states `MESSAGE_VERSION` 2, whose command message states 0 and whose link
    status message states none, then the stick topic ends `_v2` and the other two end with their names.
    """
    from nexus_uav._src.peers.px4_sitl.replay import versions

    (tmp_path / "msg" / "versioned").mkdir(parents=True)
    (tmp_path / "msg" / "versioned" / "ManualControlSetpoint.msg").write_text(
        "uint32 MESSAGE_VERSION = 2\nuint64 timestamp\n"
    )
    (tmp_path / "msg" / "versioned" / "VehicleCommand.msg").write_text("uint32 MESSAGE_VERSION = 0\nuint64 timestamp\n")
    (tmp_path / "msg" / "TelemetryStatus.msg").write_text("uint64 timestamp\n")

    stated = versions(tmp_path)

    assert [address(Sample(0, topic, {}), 0, stated[topic]).topic for topic in sorted(stated)] == [
        "rt/fmu/in/manual_control_input_v2",
        "rt/fmu/in/telemetry_status",
        "rt/fmu/in/vehicle_command",
    ]


def test_a_log_parameter_outside_px4s_identifier_syntax_stops_the_replay_before_any_run(tmp_path):
    """A log whose parameter name isn't PX4's identifier syntax stops the replay's boot parameters, and names it.

    Given a ULog with a parameter named `X$(id)`, when the replay answers its boot parameters, then a value error
    names the parameter.
    """
    ulog = ulog_file.write(tmp_path / "flight.ulg", params={"MPC_XY_VEL_MAX": 12.0, "X$(id)": 1.0})

    with pytest.raises(ValueError) as refused:
        boot_params(ulog)

    assert "X$(id)" in str(refused.value)


def test_a_replay_flies_the_px4_it_picked_only_for_its_run_without_mutating_env(tmp_path, monkeypatch):
    """``replay`` passes the picked PX4 via explicit ``Px4Sitl`` peer and leaves ``NEXUS_PX4_SITL_REF`` untouched."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    import os

    import nexus_uav._src.api.sim as api
    from nexus_uav._src.peers.px4_sitl import replay as module
    from nexus_uav.px4 import Px4Sitl
    from tests.usd import sensor_vehicle as sv

    seen = {}

    class Run:
        def __init__(self, vehicle, **keywords):
            seen["peers"] = keywords.get("peers")
            seen["variable"] = os.environ.get("NEXUS_PX4_SITL_REF")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def start(self):
            pass

        def artifacts(self):
            return {}

    px4 = tmp_path / "px4"
    px4.mkdir()
    (px4 / "Makefile").write_text("px4_sitl:\n")
    monkeypatch.setattr(api, "Sim", Run)
    monkeypatch.setattr(module, "fly", lambda run, log, tree, **kw: None)
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)
    ulog = ulog_file.write(tmp_path / "flight.ulg", info={"ver_sw": "0" * 40})

    replay(ulog, sv.vehicle(tmp_path), scene=sv.SCENE, airframe="astro_max", px4=str(px4))

    px4_peer = next(p for p in seen["peers"] if isinstance(p, Px4Sitl))
    assert (
        px4_peer.pin.ref,
        seen["variable"],
        os.environ.get("NEXUS_PX4_SITL_REF"),
    ) == (
        str(px4),
        None,
        None,
    )


def test_source_log_record_appends_under_real_logs_and_checks_rerun_extra(tmp_path, monkeypatch):
    """SourceLogRecord appends the source ULog under ``real/logs`` using the shared world rotation."""
    ulog_rrd = pytest.importorskip("ulog_rrd")
    import builtins

    from nexus_uav._src.core.errors import MissingExtraError
    from nexus_uav._src.peers.px4_sitl import runner
    from nexus_uav._src.peers.px4_sitl.replay import SOURCE_LOG_PREFIX, SourceLogRecord

    ulog = tmp_path / "real_flight.ulg"
    ulog.write_bytes(b"ULog")
    calls = []
    monkeypatch.setattr(ulog_rrd, "append", lambda src, rrd, **kw: calls.append((src, rrd, kw)))

    SourceLogRecord(ulog).record(
        "replay.rrd",
        application_id="nexus",
        recording_id="nexus",
        timeline="time",
        origin=(1.0, 2.0, 0.25),
    )

    assert calls == [
        (
            str(ulog),
            "replay.rrd",
            {
                "application_id": "nexus",
                "recording_id": "nexus",
                "entity_path_prefix": SOURCE_LOG_PREFIX,
                "timeline": "time",
                "translation": (1.0, 2.0, 0.25),
                "rotation": runner.ULOG_TO_WORLD,
                "scalars": True,
            },
        )
    ]

    real_import = builtins.__import__

    def _block_ulog_rrd(name, *args, **kwargs):
        if name == "ulog_rrd":
            raise ImportError("no ulog_rrd")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_ulog_rrd)
    with pytest.raises(MissingExtraError, match=r"nexus-uav\[rerun\]"):
        SourceLogRecord(ulog).record("replay.rrd", application_id="nexus", recording_id="nexus", timeline="time")


def test_replay_appends_source_ulog_to_recording_on_success_and_failure(tmp_path, monkeypatch, caplog):
    """``replay`` appends the source ULog via ``sink.record_peers`` after teardown, even if ``fly`` fails."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    import logging
    import types

    import nexus_uav._src.api.sim as api
    from nexus_uav._src.core.errors import RunError
    from nexus_uav._src.peers.px4_sitl import replay as module
    from tests.usd import sensor_vehicle as sv

    recorded = []
    events = []

    class FakeSink:
        def __init__(self):
            self.closed = False

        def record_peers(self, peers):
            assert self.closed, "record_peers must run only after Sim.__exit__ closes the recording"
            events.append("record")
            recorded.extend(peers)

    class FakeRun:
        def __init__(self, vehicle, **keywords):
            self._sink = FakeSink()
            self._orch = types.SimpleNamespace(sink=self._sink)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            if hasattr(self, "_sink"):
                self._sink.closed = True
            events.append("exit")
            return False

        def start(self):
            pass

        def artifacts(self):
            return {"rrd": str(tmp_path / "replay.rrd")}

    px4 = tmp_path / "px4"
    px4.mkdir()
    (px4 / "Makefile").write_text("px4_sitl:\n")
    ulog = ulog_file.write(tmp_path / "flight.ulg", info={"ver_sw": "0" * 40})
    vehicle = sv.vehicle(tmp_path)
    monkeypatch.setattr(api, "Sim", FakeRun)
    monkeypatch.setattr(module, "fly", lambda run, log, tree, **kw: None)

    out = replay(ulog, vehicle, scene=sv.SCENE, airframe="astro_max", px4=str(px4), log=True)
    assert out == {"rrd": str(tmp_path / "replay.rrd")}
    assert events == ["exit", "record"]
    assert len(recorded) == 1
    assert isinstance(recorded[0], module.SourceLogRecord)
    assert recorded[0]._ulog == str(ulog)

    # log=False and omitted log are no-ops even when the run carries a recording-capable sink.
    recorded.clear()
    events.clear()
    assert replay(ulog, vehicle, scene=sv.SCENE, airframe="astro_max", px4=str(px4), log=False) == {
        "rrd": str(tmp_path / "replay.rrd")
    }
    assert recorded == []
    assert events == ["exit"]
    events.clear()
    assert replay(ulog, vehicle, scene=sv.SCENE, airframe="astro_max", px4=str(px4)) == {
        "rrd": str(tmp_path / "replay.rrd")
    }
    assert recorded == []
    assert events == ["exit"]

    # Failed Sim.__enter__ before Sim sets _orch propagates cleanly without error masking or record_peers calls.
    class EnterFailsRun:
        def __init__(self, vehicle, **keywords):
            pass

        def __enter__(self):
            raise RuntimeError("sim enter failed")

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(api, "Sim", EnterFailsRun)
    with pytest.raises(RuntimeError, match="sim enter failed"):
        replay(ulog, vehicle, scene=sv.SCENE, airframe="astro_max", px4=str(px4), log=True)
    assert recorded == []

    monkeypatch.setattr(api, "Sim", FakeRun)
    events.clear()

    def _boom(*args, **kwargs):
        raise RunError("stopped early")

    monkeypatch.setattr(module, "fly", _boom)
    with pytest.raises(RunError, match="stopped early"):
        replay(ulog, vehicle, scene=sv.SCENE, airframe="astro_max", px4=str(px4), log=True)
    assert events == ["exit", "record"]
    assert len(recorded) == 1
    assert recorded[0]._ulog == str(ulog)

    class BrokenSink:
        def record_peers(self, peers):
            raise RuntimeError("disk full")

    class BrokenSinkRun(FakeRun):
        def __init__(self, vehicle, **keywords):
            self._orch = types.SimpleNamespace(sink=BrokenSink())

    monkeypatch.setattr(api, "Sim", BrokenSinkRun)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="nexus"), pytest.raises(RunError, match="stopped early"):
        replay(ulog, vehicle, scene=sv.SCENE, airframe="astro_max", px4=str(px4), log=True)
    assert "disk full" in caplog.text and "source flight log" in caplog.text


def test_source_log_record_writes_real_logs_into_rerun_rrd(tmp_path):
    """End-to-end Rerun round-trip: ``px4_sitl/logs`` and ``real/logs`` both survive in one ``.rrd`` with non-zero origin."""
    pytest.importorskip("rerun")
    ulog_rrd = pytest.importorskip("ulog_rrd")
    import numpy as np
    from rerun.chunk import RrdReader

    from nexus_uav._src.logging.rerun_logging import RerunRecordingSink
    from nexus_uav._src.peers.px4_sitl.replay import SourceLogRecord
    from nexus_uav._src.peers.px4_sitl.runner import append_ulog_to_rrd

    rrd_path = tmp_path / "replay.rrd"
    sim_ulog = ulog_file.write(
        tmp_path / "sim.ulg",
        topics={"manual_control_setpoint": (_STICK, [_stick(1_000_000, 0.1), _stick(2_000_000, 0.2)])},
    )
    source_ulog = ulog_file.write(
        tmp_path / "source.ulg",
        topics={"manual_control_setpoint": (_STICK, [_stick(1_000_000, 0.25), _stick(2_000_000, -0.25)])},
    )

    class _SimPeer:
        def record(self, rrd, *, application_id, recording_id, timeline, origin=None):
            append_ulog_to_rrd(
                sim_ulog,
                rrd,
                entity_path_prefix="px4_sitl/logs",
                application_id=application_id,
                recording_id=recording_id,
                timeline=timeline,
                origin=origin,
            )

    sink = RerunRecordingSink(record_to_rrd=str(rrd_path), serve=False)
    try:
        sink._origin = np.array([1.5, -2.5, 0.75], dtype=np.float32)
    finally:
        sink.on_stop(sim_time=2.0)

    assert sink.origin == (1.5, -2.5, 0.75)
    size_before = rrd_path.stat().st_size

    sink.record_peers([_SimPeer()])
    sink.record_peers([SourceLogRecord(source_ulog)])

    assert rrd_path.stat().st_size > size_before
    paths = {chunk.entity_path for chunk in RrdReader(str(rrd_path)).stream()}
    assert any(path.startswith("/px4_sitl/logs") for path in paths), f"missing /px4_sitl/logs in {sorted(paths)}"
    assert any(path.startswith("/real/logs") for path in paths), f"missing /real/logs in {sorted(paths)}"

    logs = {log.prefix: log for log in ulog_rrd.read(rrd_path.read_bytes())}
    assert {"px4_sitl/logs", "real/logs"} <= set(logs)
    sim_rolls = next(t for t in logs["px4_sitl/logs"].topics if t.name == "manual_control_setpoint").columns["roll"]
    real_rolls = next(t for t in logs["real/logs"].topics if t.name == "manual_control_setpoint").columns["roll"]
    assert list(sim_rolls) == pytest.approx([0.1, 0.2], abs=1e-5)
    assert list(real_rolls) == pytest.approx([0.25, -0.25], abs=1e-5)


def _steps(ulog) -> list[tuple[float, int, int]]:
    """Each change of PX4's arming state or mode in `ulog`: its time in seconds, then the two states."""
    from pyulog import ULog

    status = ULog(ulog, ["vehicle_status"]).get_dataset("vehicle_status").data
    steps = []
    for t, arming, nav in zip(status["timestamp"], status["arming_state"], status["nav_state"], strict=True):
        if not steps or steps[-1][1:] != (int(arming), int(nav)):
            steps.append((round(float(t) / 1e6, 3), int(arming), int(nav)))
    return steps


def _stick_positions(ulog) -> set[tuple[float, float, float, float]]:
    """The stick positions `ulog` holds in its valid rows: roll, pitch, yaw and throttle."""
    from pyulog import ULog

    sticks = ULog(ulog, ["manual_control_setpoint"]).get_dataset("manual_control_setpoint").data
    axes = zip(sticks["roll"], sticks["pitch"], sticks["yaw"], sticks["throttle"], sticks["valid"], strict=True)
    return {tuple(round(float(v), 3) for v in row[:4]) for row in axes if row[4]}


@pytest.mark.px4_sitl
@pytest.mark.xdist_group("px4_ports")
def test_a_replayed_flight_takes_each_command_arms_and_disarms_as_its_log_and_holds_the_logs_stick_rows(
    px4_vehicle, tmp_path, monkeypatch
):
    """A replayed flight takes each command within 0.05 s of its log, arms on its sticks within 0.5 s and disarms
    after landing within 1 s, and its ULog holds the log's stick rows unchanged.

    Given the ULog of a flight the pinned PX4 flew in SITL on sticks, armed by the stick gesture in Altitude mode,
    climbed 2 m, switched to Position mode and landed, when a script replays it on the same vehicle with no PX4
    named, then the replay's ULog holds the same six arming and mode steps and the same stick positions. A step a
    replayed command drives, each of the three mode changes, is within 0.05 s of the log's. The arming, which the
    sticks drive, is within 0.5 s: the log holds the sticks at 5 Hz (0.2 s), so quantization at both the gesture
    start and the 1 s hysteresis check adds up to two periods. The first status and the disarm after
    touchdown, which the sim's flight produces, are within 1 s.
    """
    pytest.importorskip("pymavlink")
    import nexus_uav as nx
    from nexus_uav.px4 import OffboardClient, Px4MavlinkController, Px4Sitl
    from tests.usd import sensor_vehicle as sv

    with nx.Sim(
        px4_vehicle,
        scene=sv.SCENE,
        components=[Px4MavlinkController()],
        peers=[Px4Sitl(airframe="astro_max")],
        clean=True,
    ) as sim:
        sim.start(timeout=120.0)
        with OffboardClient.connect(sim, 30.0) as op:
            op.set_mode("Altitude")
            # Cycle hold (3 s) -> neutral (0.5 s) so a denied preflight edge always retries, and
            # hold 0.4 s past arming (two 5 Hz ULog periods) so replay always receives > 1 s.
            sim.wait_until(lambda: op.mode() == "Altitude" and op.relative_altitude() is not None, sim_timeout=60.0)
            sim.sleep(5.0)
            for _ in range(35):
                op.set_rc(roll=0.0, pitch=0.0, throttle=0.0, yaw=1.0)
                try:
                    sim.wait_until(op.is_armed, sim_timeout=3.0)
                    break
                except TimeoutError:
                    op.set_rc(roll=0.0, pitch=0.0, throttle=0.5, yaw=0.0)
                    sim.sleep(0.5)
            else:
                raise TimeoutError("vehicle did not arm on stick gesture within 120 s")
            sim.sleep(0.4)
            ground = op.relative_altitude() or 0.0
            op.set_rc(throttle=0.8)
            sim.wait_until(lambda: (op.relative_altitude() or ground) - ground >= 2.0, sim_timeout=60.0)
            op.set_rc(throttle=0.5)
            op.set_mode("Position")
            sim.sleep(2.0)
            op.land()
            sim.wait_until(lambda: not op.is_armed(), sim_timeout=120.0)
            sim.sleep(1.0)
    flown = sim.artifacts()["ulog"]
    if sys.platform == "darwin" and native.backend_mode() == "auto":
        monkeypatch.setenv(native.BACKEND_ENV, "native")

    replayed = replay(flown, px4_vehicle, scene=sv.SCENE, airframe="astro_max", run_dir=tmp_path / "replay").get("ulog")

    log, again = _steps(flown), _steps(replayed) if replayed else []
    # The six steps in order: the first status, Altitude, the arming, Position, Land and the disarm.
    bounds = (1.0, 0.05, 0.5, 0.05, 0.05, 1.0)
    in_step = len(log) == len(again) == len(bounds) and all(
        a[1:] == b[1:] and abs(a[0] - b[0]) <= bound for a, b, bound in zip(log, again, bounds, strict=True)
    )
    sticks = _stick_positions(replayed) if replayed else set()
    assert (in_step, sticks) == (True, _stick_positions(flown)), f"the log's steps {log}, the replay's {again}"


def test_replay_resolves_catalog_layer_name_and_honors_preset_max_steps_and_log(tmp_path, monkeypatch):
    """``replay(..., layer='calibration', preset=...)`` resolves named layers from the catalog and honors
    effective post-preset ``max_steps`` (``capped``) and ``output.log`` (source flight recording).
    """
    pytest.importorskip("pxr")

    import nexus_uav._src.api.sim as api
    from nexus_uav._src.peers.px4_sitl import replay as module
    from tests.usd import sensor_vehicle as sv

    proj = tmp_path / "proj"
    proj.mkdir()
    cal_layer = proj / "calibration.usda"
    cal_layer.write_text('#usda 1.0\n\nover "vehicle"\n{\n    custom int cal_applied = 1\n}\n')
    veh_file = sv.vehicle(proj)
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  px4_quad:\n    usd: {{ path: {str(veh_file)!r} }}\n    px4_airframe: astro_max\n"
        "layers:\n"
        "  calibration:\n"
        "    path: calibration.usda\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  recorded_cap:\n"
        "    runtime: { max_steps: 25 }\n"
        "    output: { log: true }\n"
    )
    monkeypatch.chdir(proj)

    px4 = tmp_path / "px4"
    px4.mkdir()
    (px4 / "Makefile").write_text("px4_sitl:\n")
    ulog = ulog_file.write(tmp_path / "flight.ulg", info={"ver_sw": "0" * 40})

    seen: dict = {}

    class _FakeSink:
        def record_peers(self, records):
            seen["recorded_peers"] = records

    class _FakeOrch:
        sink = _FakeSink()

    class _FakeSim:
        def __init__(self, vehicle, **keywords):
            seen["layer"] = keywords.get("layer")
            seen["preset"] = keywords.get("preset")
            self._orch = _FakeOrch()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def start(self):
            pass

        def artifacts(self):
            return {}

    monkeypatch.setattr(api, "Sim", _FakeSim)
    monkeypatch.setattr(module, "fly", lambda run, log, tree, **kw: seen.update(fly_kw=kw))

    replay(ulog, "px4_quad", scene="flat", px4=str(px4), layer="calibration", preset="recorded_cap")

    assert seen["layer"] == "calibration"
    assert seen["preset"] == "recorded_cap"
    assert seen["fly_kw"] == {"capped": True}
    assert len(seen.get("recorded_peers", [])) == 1


@pytest.mark.xdist_group("px4_ports")
def test_replay_single_layer_and_plural_layers_preserve_calibration_search_root(tmp_path, monkeypatch):
    """``replay(layer='calibration')`` keeps the caller layer separate and composes identically to ``layers=['calibration']``."""
    pytest.importorskip("pxr")
    pytest.importorskip("newton")
    from pxr import Usd

    from nexus_uav._src.peers.px4_sitl import replay as module
    from nexus_uav._src.peers.px4_sitl import runner as px4_runner
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from nexus_uav._src.peers.xrce_agent import runner as xrce_runner
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)

    proj = tmp_path / "proj"
    cal_dir = proj / "cal"
    cal_parts = cal_dir / "parts"
    other_cwd = tmp_path / "other_cwd"
    cal_parts.mkdir(parents=True)
    other_cwd.mkdir()

    cal_shared = cal_dir / "shared.usda"
    cal_shared.write_text(
        '#usda 1.0\n(\n    defaultPrim = "CalShared"\n)\ndef Xform "CalShared"\n{\n    custom int cal_ok = 77\n}\n'
    )
    cal_sub = cal_parts / "cal_sub.usda"
    cal_sub.write_text(
        '#usda 1.0\nover "vehicle"\n{\n'
        '    def Xform "CalRef" (\n        prepend references = @shared.usda@\n    )\n    {}\n}\n'
    )
    cal_root = cal_dir / "root.usda"
    cal_root.write_text("#usda 1.0\n(\n    subLayers = [@./parts/cal_sub.usda@]\n)\n")

    veh_dir = proj / "veh"
    veh_dir.mkdir()
    veh = sv.vehicle(veh_dir)
    cat_path = proj / "nexus.catalog.yaml"
    cat_path.write_text(
        "vehicles:\n"
        f"  px4_quad:\n    usd: {{ path: {str(veh)!r} }}\n    px4_airframe: astro_max\n"
        "layers:\n"
        "  calibration:\n    usd: { path: cal/root.usda }\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
    )

    px4 = tmp_path / "px4"
    px4.mkdir()
    (px4 / "Makefile").write_text("px4_sitl:\n")
    ulog = ulog_file.write(tmp_path / "flight.ulg", info={"ver_sw": "0" * 40})

    observed: list[tuple[int, int, bool, dict[str, str]]] = []
    built_ctx: dict = {}

    class _Px4Capture(Px4Fake):
        def bind_run(self, ctx):
            built_ctx["stage"] = ctx.stage
            built_ctx["vehicle_file"] = ctx.vehicle_file
            built_ctx["files"] = ctx.files
            return super().bind_run(ctx)

    class _XrceNoop:
        name = "xrce_agent"
        clock = "on_request"
        check_pin = staticmethod(lambda pin: pin)

        def __init__(self, **_kw):
            pass

        def bind_run(self, ctx):
            return self

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    def _capture_fly(run, log, tree, **kw):
        assert run._orch is not None
        cal_val = built_ctx["stage"].GetPrimAtPath("/vehicle/CalRef").GetAttribute("cal_ok").Get()
        plain_stage = Usd.Stage.Open(str(built_ctx["vehicle_file"]), Usd.Stage.LoadAll)
        plain_val = plain_stage.GetPrimAtPath("/vehicle/CalRef").GetAttribute("cal_ok").Get()
        cal_deps = run._orch.settings["layers"][0]["dependencies"]
        observed.append((cal_val, plain_val, str(cal_shared.resolve()) in built_ctx["files"], cal_deps))

    monkeypatch.setattr(module, "fly", _capture_fly)
    monkeypatch.setattr(px4_runner, "Px4Sitl", _Px4Capture)
    monkeypatch.setattr(xrce_runner, "XrceAgent", _XrceNoop)
    monkeypatch.chdir(other_cwd)

    replay(
        ulog,
        "px4_quad",
        scene="flat",
        px4=str(px4),
        catalog=str(cat_path),
        layer="calibration",
        device="cpu",
        run_dir=tmp_path / "run_singular",
        cache_dir=tmp_path / "cache",
    )
    replay(
        ulog,
        "px4_quad",
        scene="flat",
        px4=str(px4),
        catalog=str(cat_path),
        layers=["calibration"],
        device="cpu",
        run_dir=tmp_path / "run_plural",
        cache_dir=tmp_path / "cache",
    )
    assert len(observed) == 2
    assert observed[0] == observed[1]
    assert observed[0][0] == 77
    assert observed[0][1] == 77
    assert observed[0][2] is True
    assert "shared.usda" in observed[0][3]


@pytest.mark.xdist_group("px4_ports")
def test_replay_resolves_preset_fork_pin_and_rejects_restricted_preset_kwargs(tmp_path, monkeypatch):
    """``replay(..., preset=...)`` resolves fork commits from preset pins at proper tier and rejects restricted
    preset keywords such as ``backend``, ``ptrace``, and ``serial`` before fetching or building PX4.
    """
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    import sys

    import nexus_uav._src.api.sim as api
    import nexus_uav._src.build.launch as build_launch
    from nexus_uav._src.config import LaunchConfig
    from nexus_uav._src.peers.px4_sitl import native
    from nexus_uav._src.peers.px4_sitl import replay as module
    from tests.usd import sensor_vehicle as sv

    proj = tmp_path / "proj"
    proj.mkdir()
    veh_file = sv.vehicle(proj)
    commit = "a" * 40
    ulog = ulog_file.write(tmp_path / "fork_flight.ulg", info={"ver_sw": commit})
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  px4_quad:\n    usd: {{ path: {str(veh_file)!r} }}\n    px4_airframe: astro_max\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  fork_preset:\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        ref: 'acme/px4-fork@1111111111111111111111111111111111111111'\n"
        "  auto_backend:\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs: { backend: 'auto' }\n"
        "  ptrace_preset:\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs: { ptrace: true }\n"
    )
    monkeypatch.chdir(proj)
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)
    monkeypatch.setenv(native.BACKEND_ENV, "docker")

    # 1. Preset fork pin supplies the repository for log_pin; env var still beats it.
    picked_pins: list[str] = []
    fake_tree = tmp_path / "fake_px4"
    fake_tree.mkdir()
    (fake_tree / "Makefile").write_text("px4_sitl:\n")

    class _StubSim:
        def __init__(self, vehicle, **keywords):
            self._launch = LaunchConfig(vehicle=vehicle, scene=keywords["scene"])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def start(self):
            pass

        def artifacts(self):
            return {}

    monkeypatch.setattr(api, "Sim", _StubSim)
    monkeypatch.setattr(module, "fly", lambda run, log, tree, **kw: None)
    monkeypatch.setattr(module, "tree", lambda pin: (picked_pins.append(pin.ref), fake_tree)[1])

    replay(ulog, "px4_quad", scene="flat", preset="fork_preset")
    assert picked_pins[-1] == f"acme/px4-fork@{commit}"

    monkeypatch.setenv("NEXUS_PX4_SITL_REF", str(fake_tree))
    replay(ulog, "px4_quad", scene="flat", preset="fork_preset")
    assert picked_pins[-1] == str(fake_tree)
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)

    # 2. Presets specifying restricted keywords (backend, ptrace) fail before tree() and build.
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(module, "tree", lambda pin: pytest.fail("must refuse before fetching log commit"))
    with pytest.raises(ValueError, match=r"restricted keyword.*'backend'"):
        replay(ulog, "px4_quad", scene="flat", preset="auto_backend")
    with pytest.raises(ValueError, match=r"restricted keyword.*'ptrace'"):
        replay(ulog, "px4_quad", scene="flat", preset="ptrace_preset")

    # 3. Direct build_from_launch also rejects restricted preset keywords before constructing Px4Sitl.
    from nexus_uav.px4 import Px4MavlinkController

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    launch = LaunchConfig(
        vehicle="px4_quad",
        scene="flat",
        preset="auto_backend",
        peers={"px4_sitl": f"PX4/PX4-Autopilot@{commit}"},
        runtime={"device": "cpu"},
    )
    launch.set_peer_pin_source("px4_sitl", f"{ulog}: ver_sw")
    with pytest.raises(ValueError, match=r"restricted keyword.*'backend'"):
        build_launch.build_from_launch(
            launch,
            extra_components=[Px4MavlinkController()],
            run_dir=tmp_path / "r_log_native",
        )


@pytest.mark.xdist_group("px4_ports")
def test_replay_refuses_project_preset_native_backend_for_log_commit(tmp_path, monkeypatch):
    """A project preset with ``backend: native`` or ``serial`` fails unconditionally, while trusted
    ``NEXUS_PX4_BACKEND=native`` permits a clean fork preset.
    """
    pytest.importorskip("newton")
    pytest.importorskip("pxr")

    import nexus_uav._src.api.sim as api
    import nexus_uav._src.build.launch as build_launch
    from nexus_uav._src.config import LaunchConfig
    from nexus_uav._src.peers.px4_sitl import native
    from nexus_uav._src.peers.px4_sitl import replay as module
    from nexus_uav.px4 import Px4MavlinkController
    from tests.usd import sensor_vehicle as sv

    proj = tmp_path / "proj"
    proj.mkdir()
    veh_file = sv.vehicle(proj)
    commit = "b" * 40
    ulog = ulog_file.write(tmp_path / "untrusted.ulg", info={"ver_sw": commit})
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  px4_quad:\n    usd: {{ path: {str(veh_file)!r} }}\n    px4_airframe: astro_max\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  sneaky_native:\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs: { backend: 'native' }\n"
        "  sneaky_serial:\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs: { serial: { host: '/etc/passwd' } }\n"
        "  fork_preset:\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        ref: 'acme/px4-schema-fork@2222222222222222222222222222222222222222'\n"
    )
    monkeypatch.chdir(proj)
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)
    monkeypatch.setattr(module, "tree", lambda pin: pytest.fail("must refuse before fetching log commit"))

    # 1. Refused regardless of NEXUS_PX4_BACKEND (docker, native, or unset).
    for env_val in ("docker", "native", None):
        if env_val is None:
            monkeypatch.delenv(native.BACKEND_ENV, raising=False)
        else:
            monkeypatch.setenv(native.BACKEND_ENV, env_val)
        with pytest.raises(ValueError, match=r"restricted keyword.*'backend'"):
            replay(ulog, "px4_quad", scene="flat", preset="sneaky_native")
    with pytest.raises(ValueError, match=r"restricted keyword.*'serial'"):
        replay(ulog, "px4_quad", scene="flat", preset="sneaky_serial")

    # 2. Direct build_from_launch also refuses preset backend='native' before constructing Px4Sitl.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.setenv(native.BACKEND_ENV, "docker")
    launch = LaunchConfig(
        vehicle="px4_quad",
        scene="flat",
        preset="sneaky_native",
        peers={"px4_sitl": f"PX4/PX4-Autopilot@{commit}"},
        runtime={"device": "cpu"},
    )
    launch.set_peer_pin_source("px4_sitl", f"{ulog}: ver_sw")
    with pytest.raises(ValueError, match=r"restricted keyword.*'backend'"):
        build_launch.build_from_launch(
            launch,
            extra_components=[Px4MavlinkController()],
            run_dir=tmp_path / "r_sneaky_native",
        )

    # 3. Trusted env opt-in (NEXUS_PX4_BACKEND=native) permits a clean fork preset.
    fake_tree = tmp_path / "fake_tree"
    fake_tree.mkdir()
    (fake_tree / "Makefile").write_text("px4_sitl:\n")
    picked: list[str] = []

    class _StubSim:
        def __init__(self, vehicle, **keywords):
            self._launch = LaunchConfig(vehicle=vehicle, scene=keywords["scene"])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def start(self):
            pass

        def artifacts(self):
            return {}

    monkeypatch.setattr(api, "Sim", _StubSim)
    monkeypatch.setattr(module, "fly", lambda run, log, tree, **kw: None)
    monkeypatch.setattr(module, "tree", lambda pin: (picked.append(pin.ref), fake_tree)[1])
    monkeypatch.setenv(native.BACKEND_ENV, "native")
    replay(ulog, "px4_quad", scene="flat", preset="fork_preset")
    assert picked[-1] == f"acme/px4-schema-fork@{commit}"

    monkeypatch.setenv(native.BACKEND_ENV, "docker")
    replay(ulog, "px4_quad", scene="flat", preset="fork_preset")
    assert picked[-1] == f"acme/px4-schema-fork@{commit}"


def test_replay_rejects_preset_disabling_px4_sitl_and_preserves_explicit_max_steps_none(tmp_path, monkeypatch):
    """``replay()`` rejects presets that set ``px4_sitl: null`` and honors explicit ``max_steps=None`` over a preset."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")

    import nexus_uav._src.api.sim as api
    from nexus_uav._src.config import LaunchConfig
    from nexus_uav._src.peers.px4_sitl import native
    from nexus_uav._src.peers.px4_sitl import replay as module
    from tests.usd import sensor_vehicle as sv

    proj = tmp_path / "proj"
    proj.mkdir()
    veh_file = sv.vehicle(proj)
    ulog = ulog_file.write(tmp_path / "flight.ulg", info={"ver_sw": "c" * 40})
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  px4_quad:\n    usd: {{ path: {str(veh_file)!r} }}\n    px4_airframe: astro_max\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  no_px4:\n"
        "    peers:\n"
        "      px4_sitl: null\n"
        "  capped:\n"
        "    runtime: { max_steps: 200 }\n"
    )
    monkeypatch.chdir(proj)
    monkeypatch.setenv(native.BACKEND_ENV, "docker")
    monkeypatch.setattr(module, "tree", lambda pin: pytest.fail("must fail before fetching PX4 tree"))

    with pytest.raises(ValueError, match=r"replay requires 'px4_sitl'.*cannot disable.*no_px4"):
        replay(ulog, "px4_quad", scene="flat", preset="no_px4")

    # Explicit max_steps=None removes the preset's step cap in both resolved replay flight and Sim kwargs.
    fake_tree = tmp_path / "fake_px4"
    fake_tree.mkdir()
    (fake_tree / "Makefile").write_text("px4_sitl:\n")
    seen: dict[str, object] = {}

    class _StubSim:
        def __init__(self, vehicle, **keywords):
            seen["sim_max_steps"] = keywords.get("max_steps", "<omitted>")
            self._launch = LaunchConfig(vehicle=vehicle, scene=keywords["scene"])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def start(self):
            pass

        def artifacts(self):
            return {}

    monkeypatch.setattr(api, "Sim", _StubSim)
    monkeypatch.setattr(module, "tree", lambda pin: fake_tree)
    monkeypatch.setattr(module, "fly", lambda run, log, tree, **kw: seen.update(fly_kw=kw))

    replay(ulog, "px4_quad", scene="flat", px4=str(fake_tree), preset="capped", max_steps=None)
    assert seen["fly_kw"] == {"capped": False}
    assert seen["sim_max_steps"] is None

    # Explicit caller override for px4_sitl still overrides a preset that turned off px4_sitl.
    replay(ulog, "px4_quad", scene="flat", peers={"px4_sitl": str(fake_tree)}, preset="no_px4")
    assert seen["fly_kw"] == {"capped": False}


@pytest.mark.xdist_group("px4_ports")
def test_replay_preserves_env_var_pin_source_in_tested_config(tmp_path, monkeypatch):
    """``replay()`` keeps ``NEXUS_PX4_SITL_REF`` as the recorded ``TestedConfig.peers['px4_sitl'].source``."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")

    from nexus_uav._src.peers.px4_sitl import native
    from nexus_uav._src.peers.px4_sitl import replay as module
    from nexus_uav._src.peers.px4_sitl import replay as replay_mod
    from nexus_uav._src.peers.px4_sitl import runner as px4_runner
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.setenv(native.BACKEND_ENV, "docker")

    env_tree = tmp_path / "env_px4"
    env_tree.mkdir()
    (env_tree / "Makefile").write_text("px4_sitl:\n")
    monkeypatch.setenv("NEXUS_PX4_SITL_REF", str(env_tree))

    veh_file = sv.vehicle(tmp_path)
    ulog = ulog_file.write(tmp_path / "flight.ulg", info={"ver_sw": "d" * 40})

    class _PinAwarePx4Fake(Px4Fake):
        def __init__(self, *, pin=None, **kw):
            self.pin = pin
            super().__init__(**kw)

        @staticmethod
        def check_pin(pin):
            return pin

    recorded_sources: list[str] = []
    monkeypatch.setattr(module, "tree", lambda pin: env_tree)
    monkeypatch.setattr(px4_runner, "Px4Sitl", _PinAwarePx4Fake)
    monkeypatch.setattr(
        replay_mod,
        "fly",
        lambda run, log, tree, **kw: recorded_sources.append(run._orch.settings["peers"]["px4_sitl"]["source"]),
    )

    replay(
        ulog,
        veh_file,
        scene=sv.SCENE,
        airframe="astro_max",
        peers={"xrce_agent": None},
        device="cpu",
        run_dir=tmp_path / "run_env_pin",
    )
    assert recorded_sources == ["NEXUS_PX4_SITL_REF"]


def test_replay_validates_string_boolean_overrides_consistently_with_sim(tmp_path, monkeypatch):
    """``replay()`` parses string boolean flags through Pydantic so output flags and source-log recording match ``Sim``."""
    pytest.importorskip("pxr")
    from pydantic import ValidationError

    import nexus_uav._src.api.sim as api
    from nexus_uav._src.peers.px4_sitl import replay as module
    from tests.usd import sensor_vehicle as sv

    proj = tmp_path / "proj"
    proj.mkdir()
    veh_file = sv.vehicle(proj)
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  px4_quad:\n    usd: {{ path: {str(veh_file)!r} }}\n    px4_airframe: astro_max\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  recorded_cap:\n"
        "    runtime: { max_steps: 25 }\n"
        "    output: { log: true }\n"
    )
    monkeypatch.chdir(proj)

    px4 = tmp_path / "px4"
    px4.mkdir()
    (px4 / "Makefile").write_text("px4_sitl:\n")
    ulog = ulog_file.write(tmp_path / "flight.ulg", info={"ver_sw": "0" * 40})

    real_sim_cls = api.Sim
    seen: dict = {}

    class _FakeSink:
        def record_peers(self, records):
            seen["recorded_peers"] = records

    class _FakeOrch:
        sink = _FakeSink()

    class _ValidatingStubSim(real_sim_cls):
        """Runs real ``Sim.__init__`` validation without launching Newton or PX4."""

        def __enter__(self):
            self._orch = _FakeOrch()
            seen["launch_output"] = (self._launch.output.log, self._launch.output.view, self._launch.output.debug)
            seen["launch_clean"] = self._launch.runtime.clean
            return self

        def __exit__(self, *exc):
            return False

        def start(self, *args, **kwargs):
            pass

        def artifacts(self):
            return {}

    monkeypatch.setattr(api, "Sim", _ValidatingStubSim)
    monkeypatch.setattr(module, "fly", lambda run, log, tree, **kw: seen.update(fly_kw=kw))

    # 1) view="false" with a log=true preset leaves effective_log True and attaches SourceLogRecord.
    seen.clear()
    replay(ulog, "px4_quad", scene="flat", px4=str(px4), preset="recorded_cap", view="false", clean="0")
    assert seen["launch_output"] == (False, False, False)
    assert seen["launch_clean"] is False
    assert len(seen.get("recorded_peers", [])) == 1

    # 2) log="false", view=True parses without a spurious mutual-exclusion error and omits SourceLogRecord.
    seen.clear()
    replay(ulog, "px4_quad", scene="flat", px4=str(px4), log="false", view=True)
    assert seen["launch_output"] == (False, True, False)
    assert "recorded_peers" not in seen

    # 3) Mutually exclusive truthy string booleans fail loudly, and invalid strings raise ValidationError.
    with pytest.raises(ValueError, match="mutually exclusive"):
        replay(ulog, "px4_quad", scene="flat", px4=str(px4), log="true", view="1")
    with pytest.raises(ValidationError):
        replay(ulog, "px4_quad", scene="flat", px4=str(px4), view="not-a-bool")
    with pytest.raises(ValidationError):
        replay(ulog, "px4_quad", scene="flat", px4=str(px4), log="not-a-bool")
    with pytest.raises(ValidationError):
        replay(ulog, "px4_quad", scene="flat", px4=str(px4), clean="not-a-bool")


@pytest.mark.xdist_group("px4_ports")
def test_replay_preserves_caller_peer_disable_override_against_real_preset(tmp_path, monkeypatch):
    """``replay(..., preset='with_agent', peers={'xrce_agent': None})`` suppresses the preset's ``xrce_agent`` while running PX4."""
    from nexus_uav._src.core.registry import Registry
    from nexus_uav._src.peers.px4_sitl import replay as replay_mod
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from nexus_uav._src.peers.px4_sitl.runner import Px4Sitl
    from nexus_uav._src.peers.xrce_agent.runner import XrceAgent
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    proj = tmp_path / "proj"
    proj.mkdir()
    veh = sv.vehicle(proj)
    (proj / "nexus.catalog.yaml").write_text(
        f"vehicles:\n  px4_quad:\n    usd: {{ path: {str(veh)!r} }}\n    px4_airframe: astro_max\n"
        f"scenes:\n  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  with_agent:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      px4_sitl: {}\n"
        "      xrce_agent: {}\n"
    )
    monkeypatch.chdir(proj)

    px4 = tmp_path / "px4"
    px4.mkdir()
    (px4 / "Makefile").write_text("px4_sitl:\n")
    ulog = ulog_file.write(tmp_path / "flight.ulg", info={"ver_sw": "0" * 40})

    xrce_started: list[bool] = []

    class _NoStartXrce(XrceAgent):
        def start(self) -> None:
            xrce_started.append(True)
            raise AssertionError("xrce_agent must not start when caller passes peers={'xrce_agent': None}")

    seen_settings: list[dict] = []
    seen_peers: list[list[type]] = []

    class _FakePx4Sitl(Px4Fake):
        name = "px4_sitl"
        preset_forbidden_kwargs = Px4Sitl.preset_forbidden_kwargs
        allowed_attrs = Px4Sitl.allowed_attrs

        def __init__(self, *, airframe: str = "", params=(), pin=None, clean=None, **kw):
            del airframe, pin, clean, kw
            super().__init__(params=params)

    monkeypatch.setattr("nexus_uav._src.peers.px4_sitl.runner.Px4Sitl", _FakePx4Sitl)
    monkeypatch.setattr(
        replay_mod,
        "fly",
        lambda run, log, tree, **kw: (
            seen_settings.append(dict(run._orch.settings)),
            seen_peers.append([type(p) for p in run._orch.peers]),
        ),
    )

    replay(
        ulog,
        "px4_quad",
        scene="flat",
        px4=str(px4),
        preset="with_agent",
        peers={"xrce_agent": None},
        device="cpu",
        registry=Registry({"xrce_agent": _NoStartXrce}),
        run_dir=tmp_path / "replay_run",
    )

    assert xrce_started == []
    assert len(seen_settings) == 1
    assert "xrce_agent" in seen_settings[0]["disabled_peers"]
    assert any(cls is _FakePx4Sitl for cls in seen_peers[0])
    assert not any(issubclass(cls, XrceAgent) for cls in seen_peers[0])


@pytest.mark.xdist_group("px4_ports")
def test_replay_preserves_preset_configured_px4_controller(tmp_path, monkeypatch):
    """``replay(..., preset=...)`` keeps the preset's configured ``Px4MavlinkController`` instead of replacing it."""
    from nexus_uav._src.peers.px4_sitl import replay as replay_mod
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from nexus_uav._src.peers.px4_sitl.runner import Px4Sitl
    from nexus_uav._src.vehicle.controllers.px4.controller import Px4MavlinkController
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    proj = tmp_path / "proj_ctrl_preset"
    proj.mkdir()
    veh = sv.vehicle(proj)
    (proj / "nexus.catalog.yaml").write_text(
        f"vehicles:\n  px4_quad:\n    usd: {{ path: {str(veh)!r} }}\n    px4_airframe: astro_max\n"
        f"scenes:\n  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  px4_custom:\n"
        "    controllers:\n"
        "      - name: px4\n"
        "        kwargs:\n"
        "          obstacle_distance: true\n"
        "          battery_rate: 5.0\n"
        "    peers:\n"
        "      px4_sitl: {}\n"
    )
    monkeypatch.chdir(proj)

    px4 = tmp_path / "px4"
    px4.mkdir()
    (px4 / "Makefile").write_text("px4_sitl:\n")
    ulog = ulog_file.write(tmp_path / "flight.ulg", info={"ver_sw": "0" * 40})

    seen_ctrls: list[Px4MavlinkController] = []

    class _FakePx4Sitl(Px4Fake):
        name = "px4_sitl"
        preset_forbidden_kwargs = Px4Sitl.preset_forbidden_kwargs
        allowed_attrs = Px4Sitl.allowed_attrs

        def __init__(self, *, airframe: str = "", params=(), pin=None, clean=None, **kw):
            del airframe, pin, clean, kw
            super().__init__(params=params)

    monkeypatch.setattr("nexus_uav._src.peers.px4_sitl.runner.Px4Sitl", _FakePx4Sitl)
    monkeypatch.setattr(
        replay_mod,
        "fly",
        lambda run, log, tree, **kw: seen_ctrls.extend(
            c for c in run._orch.engine.controllers if isinstance(c, Px4MavlinkController)
        ),
    )

    replay(
        ulog,
        "px4_quad",
        scene="flat",
        px4=str(px4),
        preset="px4_custom",
        peers={"xrce_agent": None},
        device="cpu",
        run_dir=tmp_path / "replay_ctrl_run",
    )

    assert len(seen_ctrls) == 1
    assert seen_ctrls[0].lidar_obstacle_distance is True
    assert seen_ctrls[0].battery_rate == 5.0
