"""The PX4 Software In The Loop (SITL) peer: the container it starts, field by field, that the
runner clears a same-name leftover first, that a start removes a leftover of its instance whose
process has exited and fails while a live one holds it, that a missing tree names its fix, that the
container runs as the tree's owner, that a serial peer suppresses the stock User Datagram Protocol (UDP)
ground-station link, and that the peer's stop removes only what it started.
"""

import logging
import os
import pathlib
import subprocess

import pytest
from docker.errors import ImageNotFound, NotFound
from docker.types import Mount

import nexus_uav._src.peers.containers as containers
from nexus_uav._src.peers.pins import PeerPin
from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
from nexus_uav._src.peers.px4_sitl.runner import IMAGE, Px4Sitl, build


class _Calls(list):
    """What the peer asked of the stand-in daemon, in order; ``held`` seeds the containers it runs already, and
    ``console`` is what a container the peer starts has printed.
    """

    def __init__(self):
        super().__init__()
        self.held: list[_Held] = []
        self.console = b""


class _Started:
    """A container the peer started on the stand-in daemon, which has printed its daemon's ``console``."""

    def __init__(self, calls):
        self._calls = calls

    def logs(self, **kwargs):
        return self._calls.console


class _Held:
    """A container the daemon runs before the test starts: a leftover, or another run's."""

    def __init__(self, calls, name, *, instance, owner):
        self._calls = calls
        self.name = name
        self.labels = {"nexus.peer": "px4_sitl", "nexus.px4.instance": str(instance), "nexus.owner": str(owner)}

    def remove(self, force=False):
        self._calls.append(("remove", self.name))


def _dead_pid() -> int:
    """The pid of a process that has exited."""
    process = subprocess.Popen(["true"])
    process.wait()
    return process.pid


@pytest.fixture
def daemon(monkeypatch, tmp_path):
    """A stand-in docker daemon that already holds the px4-sitl image: it records what the peer asks
    of it, and touches nothing real. Home is a test folder too, so a start empties no real instance's
    working folder, which a live run can hold.
    """
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.setenv("NEXUS_PX4_LOCK_DIR", str(tmp_path / "px4_locks"))
    monkeypatch.setenv("NEXUS_PX4_BACKEND", "docker")
    monkeypatch.delenv("NEXUS_PX4_PTRACE", raising=False)
    calls = _Calls()

    class Images:
        def get(self, tag):
            if tag.startswith(f"{IMAGE}:"):
                return object()
            raise ImageNotFound(tag)

    class _Foreground:
        def start(self):
            pass

        def wait(self, **kwargs):
            return {"StatusCode": 0}

        def logs(self, **kwargs):
            return b""

        def remove(self, force=False):
            pass

    class Containers:
        def create(self, image, **kwargs):
            calls.append(("create", {"image": image, **kwargs}))
            return _Foreground()

        def run(self, image, **kwargs):
            calls.append(("run", {"image": image, **kwargs}))
            return b"" if not kwargs.get("detach", True) else _Started(calls)

        def get(self, name):
            calls.append(("get", name))
            raise NotFound(name)  # no leftover of the same name in a test

        def list(self, **kwargs):
            wanted = dict(f.split("=", 1) for f in (kwargs.get("filters") or {}).get("label", []))
            return [c for c in calls.held if wanted.items() <= c.labels.items()]

    class Client:
        images = Images()
        containers = Containers()

    c = Client()
    monkeypatch.setattr(containers, "client", lambda: c)
    monkeypatch.setattr(containers, "_pump_logs", lambda container, log_path: None)
    return calls


@pytest.fixture
def tree(tmp_path):
    """A stand-in PX4 tree, a folder with a Makefile, that the peer's pin names so its start finds it."""
    px4 = tmp_path / "px4"
    px4.mkdir()
    (px4 / "Makefile").write_text("px4_sitl:\n")
    return px4


@pytest.fixture
def open_pty():
    """Open a pseudo-terminal of the test's own and return its slave path; closed after the test."""
    opened = []

    def make() -> str:
        master, slave = os.openpty()
        opened.append((master, slave))
        return os.ttyname(slave)

    yield make
    for master, slave in opened:
        os.close(master)
        os.close(slave)


@pytest.fixture
def pty(open_pty):
    """A pseudo-terminal of the test's own, as the run makes a serial link's end: the path of its slave, which this
    process owns, closed after the test.
    """
    return open_pty()


def _owned_by(monkeypatch, tree, uid: int, gid: int) -> None:
    """Make `tree` read as owned by `uid:gid`, as a tree another user built does, with the rest of its stat real."""
    real_stat = pathlib.Path.stat

    class _Stat:
        st_uid, st_gid = uid, gid

        def __init__(self, real):
            self._real = real

        def __getattr__(self, name):
            return getattr(self._real, name)

    monkeypatch.setattr(
        pathlib.Path, "stat", lambda self, **kw: _Stat(real_stat(self, **kw)) if self == tree else real_stat(self, **kw)
    )


_PX4_RC_MAVLINK = """\
#!/bin/sh
udp_offboard_port_local=$((14580+px4_instance))
udp_offboard_port_remote=$((14540+px4_instance))
udp_onboard_payload_port_local=$((14280+px4_instance))
udp_onboard_payload_port_remote=$((14030+px4_instance))
udp_onboard_gimbal_port_local=$((13030+px4_instance))
udp_onboard_gimbal_port_remote=$((13280+px4_instance))
udp_gcs_port_local=$((18570+px4_instance))

mavlink_network_interface_arg=""
if [ -n "$PX4_NET_INTERFACE" ]; then
\tmavlink_network_interface_arg="-n $PX4_NET_INTERFACE -p"
fi
mavlink start -x -u $udp_gcs_port_local -r 4000000 -f $mavlink_network_interface_arg
mavlink stream -r 50 -s POSITION_TARGET_LOCAL_NED -u $udp_gcs_port_local
mavlink stream -r 20 -s RC_CHANNELS -u $udp_gcs_port_local

# API/Offboard link
mavlink start -x -u $udp_offboard_port_local -r 4000000 -f -m onboard -o $udp_offboard_port_remote $mavlink_network_interface_arg

# Onboard link to camera
mavlink start -x -u $udp_onboard_payload_port_local -r 4000 -f -m onboard -o $udp_onboard_payload_port_remote $mavlink_network_interface_arg

# Onboard link to gimbal
mavlink start -x -u $udp_onboard_gimbal_port_local -r 400000 -f -m gimbal -o $udp_onboard_gimbal_port_remote $mavlink_network_interface_arg

if [ "$PX4_SIMULATOR" = "sihsim" ]; then
\tudp_sihsim_port_local=$((19450+px4_instance))
\tudp_sihsim_port_remote=$((19410+px4_instance))
\tmavlink start -x -u $udp_sihsim_port_local -r 400000 -m custom -o $udp_sihsim_port_remote $mavlink_network_interface_arg
fi
"""


def _mavlink_rc(tree, text: str = _PX4_RC_MAVLINK) -> pathlib.Path:
    """Write PX4's built `px4-rc.mavlink` in `tree` and return its path."""
    rc = tree / "build" / "px4_sitl_default" / "etc" / "init.d-posix" / "px4-rc.mavlink"
    rc.parent.mkdir(parents=True, exist_ok=True)
    rc.write_text(text)
    return rc


def _post(tree, tmp_path, instance: int = 0) -> pathlib.Path:
    """Build `tree`'s airframe file and `px4-rc.mavlink`, and return where a run writes `serial.post`."""
    _mavlink_rc(tree)
    airframes = tree / "build" / "px4_sitl_default" / "etc" / "init.d-posix" / "airframes"
    airframes.mkdir(parents=True, exist_ok=True)
    (airframes / "80000_none_astro_max").write_text("# the airframe\n")
    return tmp_path / "home" / ".cache" / "nexus" / "px4_sitl" / "store" / "astro_max" / str(instance) / "serial.post"


def _peer(tree, tmp_path, **kw):
    args = {
        "pin": PeerPin(ref=str(tree), source="a test"),
        "airframe": "astro_max",
        "instance": 0,
        "log_dir": tmp_path / "run",
    }
    return Px4Sitl(**{**args, **kw})


def test_start_runs_px4_with_the_runs_instance_and_airframe(daemon, tree, tmp_path):
    """The container definition is a contract, field by field. The peer runs PX4's binary itself,
    the way PX4's multi-instance script does, since ``make px4_sitl none_<airframe>`` can't take an
    instance; ``-d`` runs with no pxh shell, which at the end of an unattended stdin spin-loops
    printing its prompt and starves PX4. The store of the airframe and the instance mounts over the
    instance's folder of the tree, so the tree keeps no state of the run's, and the run's folder mounts over
    PX4's log root inside it, so PX4 writes the run's ULog there and leaves none in the tree. PX4's bridge client
    dials the agent's port of the run's instance, 8888 plus 2, and names its topic prefix `px4_2`. The container
    doesn't remove itself, so a PX4 that exits at once leaves its console for the log.
    """
    _peer(tree, tmp_path, instance=2).start()

    launch = next(kw for kind, kw in daemon if kind == "run" and kw.get("detach", True))
    assert launch == {
        "image": launch["image"],
        "command": ["build/px4_sitl_default/bin/px4", "-i", "2", "-d"],
        "name": f"nexus-px4_sitl-{os.getpid()}-2",
        "detach": True,
        "user": f"{os.getuid()}:{os.getgid()}",
        "environment": {
            "HOME": "/tmp",
            "PX4_SIM_MODEL": "none_astro_max",
            "PX4_UXRCE_DDS_PORT": "8890",
            "PX4_UXRCE_DDS_NS": "px4_2",
        },
        "working_dir": str(tree),
        "mounts": [
            Mount(str(tree), str(tree), type="bind", read_only=False),
            Mount(
                str(tree / "build/px4_sitl_default/rootfs/2"),
                str(tmp_path / "home" / ".cache" / "nexus" / "px4_sitl" / "store" / "astro_max" / "2"),
                type="bind",
                read_only=False,
            ),
            Mount(
                str(tree / "build/px4_sitl_default/rootfs/2/log"),
                str(tmp_path / "run" / "px4_sitl"),
                type="bind",
                read_only=False,
            ),
        ],
        "network_mode": "host",
        "labels": {"nexus.peer": "px4_sitl", "nexus.px4.instance": "2", "nexus.owner": str(os.getpid())},
    } and launch["image"].startswith(f"{IMAGE}:")


def test_start_mounts_the_runs_folder_at_the_log_folder_of_the_storage_root_the_built_tree_states(
    daemon, tree, tmp_path
):
    """PX4 writes its ULog under its storage root, which a built tree states, so the run's folder mounts there.

    Given a tree whose built `boardconfig` holds `CONFIG_BOARD_ROOT_PATH="./fs"`, when the peer starts, then the
    container binds the run's `px4_sitl` folder at `rootfs/0/fs/log` and at no other place, and the store holds
    that mount point, `fs/log`.
    """
    built = tree / "build" / "px4_sitl_default"
    built.mkdir(parents=True)
    (built / "boardconfig").write_text('CONFIG_BOARD_ROOT_PATH="./fs"\nCONFIG_BOARD_FS_ROOT_PATH="."\n')
    store = tmp_path / "home" / ".cache" / "nexus" / "px4_sitl" / "store" / "astro_max" / "0"

    _peer(tree, tmp_path).start()

    launch = next(kw for kind, kw in daemon if kind == "run" and kw.get("detach", True))
    targets = [m["Target"] for m in launch["mounts"] if m["Source"] == str(tmp_path / "run" / "px4_sitl")]
    assert (targets, (store / "fs" / "log").is_dir()) == ([str(built / "rootfs" / "0" / "fs" / "log")], True)


def test_start_mounts_each_serial_lines_device_and_starts_a_mavlink_instance_on_it_from_px4s_post_hook(
    daemon, tree, tmp_path, pty
):
    """A peer with a serial line mounts its end into the container as `/dev/serial/<prim>`, mounts a filtered
    `px4-rc.mavlink` without the stock UDP ground-station link, and starts a MAVLink instance on the serial device
    from `<airframe>.post`.

    Given a peer whose end of the line from `Companion` is a pseudo-terminal of the test's, over a tree whose built
    startup folder holds `px4-rc.mavlink` and the airframe `80000_none_astro_max`, when it starts, then the container
    binds the filtered `px4-rc.mavlink` and `serial.post` read-only and the terminal at `/dev/serial/Companion`
    read-write.
    """
    rc = _mavlink_rc(tree)
    airframes = tree / "build" / "px4_sitl_default" / "etc" / "init.d-posix" / "airframes"
    airframes.mkdir(parents=True, exist_ok=True)
    (airframes / "80000_none_astro_max").write_text("# the airframe\n")
    store = tmp_path / "home" / ".cache" / "nexus" / "px4_sitl" / "store" / "astro_max" / "0"
    post = store / "serial.post"
    filtered = store / "px4-rc.mavlink"

    _peer(tree, tmp_path, serial={"Companion": pty}).start()

    launch = next(kw for kind, kw in daemon if kind == "run" and kw.get("detach", True))
    added = [m for m in launch["mounts"] if m["Source"] in (pty, str(post), str(filtered))]
    expected = [
        Mount(str(rc), str(filtered), type="bind", read_only=True),
        Mount(f"{airframes}/80000_none_astro_max.post", str(post), type="bind", read_only=True),
        Mount("/dev/serial/Companion", pty, type="bind", read_only=False),
    ]
    assert added == expected


def test_start_starts_each_serial_line_with_forwarding(daemon, tree, tmp_path, pty):
    """The PX4 peer starts each serial line with forwarding, so a ground station on the line gets the messages of
    each device behind PX4.

    Given a peer with the serial line `Companion`, when it starts, then the line's `mavlink start` in the run's
    `serial.post` ends with `-f`.
    """
    post = _post(tree, tmp_path)

    _peer(tree, tmp_path, serial={"Companion": pty}).start()

    assert post.read_text().splitlines() == [
        "mavlink start -d /dev/serial/Companion -b 3000000 -m p:MAV_1_MODE -r p:MAV_1_RATE -x -f"
    ]


def test_start_starts_each_serial_line_in_the_mode_and_at_the_rate_of_px4s_own_parameters(
    daemon, tree, tmp_path, open_pty
):
    """A flight controller starts each serial line in the mode and at the data rate its slot's parameters state.

    Given a peer with two distinct pseudo-terminals for `Radio` and `Companion` and explicit `serial_slots` binding
    `Companion=1` and `Radio=2`, when it starts, then `serial.post` starts `/dev/serial/Companion` with
    `-m p:MAV_1_MODE -r p:MAV_1_RATE` and `/dev/serial/Radio` with `-m p:MAV_2_MODE -r p:MAV_2_RATE`, each at 3 Mbaud
    with file transfer, and the container binds both devices read-write.
    """
    post = _post(tree, tmp_path)
    companion_pty, radio_pty = open_pty(), open_pty()

    _peer(
        tree,
        tmp_path,
        serial={"Radio": radio_pty, "Companion": companion_pty},
        serial_slots=["Companion=1", "Radio=2"],
    ).start()

    launch = next(kw for kind, kw in daemon if kind == "run" and kw.get("detach", True))
    serial_mounts = [m for m in launch["mounts"] if m["Target"].startswith("/dev/serial/")]
    assert post.read_text().splitlines() == [
        "mavlink start -d /dev/serial/Companion -b 3000000 -m p:MAV_1_MODE -r p:MAV_1_RATE -x -f",
        "mavlink start -d /dev/serial/Radio -b 3000000 -m p:MAV_2_MODE -r p:MAV_2_RATE -x -f",
    ]
    assert serial_mounts == [
        Mount("/dev/serial/Companion", companion_pty, type="bind", read_only=False),
        Mount("/dev/serial/Radio", radio_pty, type="bind", read_only=False),
    ]


@pytest.mark.xdist_group("px4_ports")
@pytest.mark.usefixtures("warp_cpu")
def test_serial_slots_stay_stable_across_layer_stacking_and_peer_deactivation(daemon, tree, tmp_path, monkeypatch):
    """Explicit `nexus:serialSlots` keeps each peer on its assigned slot when layers stack or deactivate a peer.

    Given a base vehicle declaring `Companion` and `Radio` with `nexus:serialSlots = ["Companion=1", "Radio=2"]`,
    when an override layer deactivates `Companion` with `active = false`, then `build_from_launch` keeps `Radio` on
    `MAV_2` rather than shifting it to `MAV_1`; and when a stronger layer adds `Radio` with `Radio=1` and
    `Companion=2`, then `Radio` gets `MAV_1` and `Companion` gets `MAV_2`.
    """
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    import nexus_uav._src.build.launch as L
    from nexus_uav._src.config import LaunchConfig
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("NEXUS_PX4_SITL_REF", str(tree))
    _post(tree, tmp_path)

    def build_case(case: str, root: str, layer_text: str) -> tuple[list[str], list[Mount]]:
        daemon.clear()
        folder = tmp_path / case
        folder.mkdir()
        vehicle_path = sv.vehicle(folder, root=root, px4=False)
        layer_path = folder / "override.usda"
        layer_path.write_text(layer_text)
        launch = LaunchConfig.from_dict(
            {
                "vehicle": vehicle_path,
                "scene": sv.SCENE,
                "layer": str(layer_path),
                "runtime": {"device": "cpu"},
            }
        )
        loop = L.build_from_launch(launch, preroll_timeout=10.0, components=sv.components(StandInPeerAPI=sv.radio()))
        try:
            launch_kw = next(kw for kind, kw in daemon if kind == "run" and kw.get("detach", True))
            post_mount = next(m for m in launch_kw["mounts"] if m["Target"].endswith(".post"))
            lines = pathlib.Path(post_mount["Source"]).read_text().splitlines()
            mounts = [m for m in launch_kw["mounts"] if m["Target"].startswith("/dev/serial/")]
            return lines, mounts
        finally:
            loop.close()

    px4_with_slots = sv.prim(
        "Px4Sitl",
        "NexusPx4SitlAPI",
        'string nexus:airframe = "astro_max"\nstring[] nexus:serialSlots = ["Companion=1", "Radio=2"]',
        kind="Scope",
    )
    deactivated_lines, deactivated_mounts = build_case(
        "deactivate_slot1",
        px4_with_slots
        + sv.companion(name="Companion", autopilot=sv.PX4_PRIM)
        + sv.companion(name="Radio", autopilot=sv.PX4_PRIM),
        '#usda 1.0\n\nover "vehicle"\n{\n    over "Companion" (\n        active = false\n    )\n    {\n    }\n}\n',
    )
    assert deactivated_lines == [
        "mavlink start -d /dev/serial/Radio -b 3000000 -m p:MAV_2_MODE -r p:MAV_2_RATE -x -f",
    ]
    assert [m["Target"] for m in deactivated_mounts] == ["/dev/serial/Radio"]

    px4_swapped = sv.prim(
        "Px4Sitl",
        "NexusPx4SitlAPI",
        'string nexus:airframe = "astro_max"\nstring[] nexus:serialSlots = ["Radio=1", "Companion=2"]',
        kind="Scope",
    )
    stacked_lines, stacked_mounts = build_case(
        "stack_radio_slot1",
        px4_swapped + sv.companion(name="Companion", autopilot=sv.PX4_PRIM),
        '#usda 1.0\n\nover "vehicle"\n{\n' + sv.companion(name="Radio", autopilot=sv.PX4_PRIM) + "}\n",
    )
    assert stacked_lines == [
        "mavlink start -d /dev/serial/Radio -b 3000000 -m p:MAV_1_MODE -r p:MAV_1_RATE -x -f",
        "mavlink start -d /dev/serial/Companion -b 3000000 -m p:MAV_2_MODE -r p:MAV_2_RATE -x -f",
    ]
    assert [m["Target"] for m in stacked_mounts] == ["/dev/serial/Radio", "/dev/serial/Companion"]
    assert len({m["Source"] for m in stacked_mounts}) == 2


def test_two_or_three_serial_lines_without_serial_slots_fail_on_both_px4_sitl_and_px4_fake(tree, tmp_path, open_pty):
    """Two or three serial lines require explicit `nexus:serialSlots` on both `Px4Sitl` and `Px4Fake`."""
    p1, p2, p3 = open_pty(), open_pty(), open_pty()
    cases = (
        ({"Companion": p1, "Radio": p2}, r'\["Companion=1", "Radio=2"\].*MAV_1 and MAV_2'),
        ({"Aux": p3, "Companion": p1, "Radio": p2}, r'\["Aux=0", "Companion=1", "Radio=2"\].*MAV_0, MAV_1, and MAV_2'),
    )
    for serial, pattern in cases:
        with pytest.raises(ValueError, match=pattern):
            _peer(tree, tmp_path, serial=serial)
        with pytest.raises(ValueError, match=pattern):
            Px4Fake(instance=0, serial=serial)


@pytest.mark.parametrize(
    ("serial_names", "slots", "pattern"),
    [
        (("Companion",), ["Companion"], r"NAME=SLOT"),
        (("Companion",), ["=1"], r"NAME=SLOT"),
        (("Companion",), ["Companion=-1"], r"0, 1, or 2"),
        (("Companion",), ["Companion=3"], r"0, 1, or 2"),
        (("Radio",), ["Radio=-1:noforward"], r"0, 1, or 2"),
        (("Radio",), ["Radio=3:noforward"], r"0, 1, or 2"),
        (("Radio",), ["Radio=2:bad"], r"noforward"),
        (("Radio",), ["Radio=2:"], r"noforward"),
        (("Radio",), ["Radio=2:noforward:extra"], r"noforward"),
        (("Companion",), ["Companion=1", "Companion=2"], r"duplicate"),
        (("Companion", "Radio"), ["Companion=0", "Radio=0"], r"slot 0"),
        (("Companion", "Radio"), ["Companion=0", "Radio=0:noforward"], r"slot 0"),
        (("Companion", "Radio"), ["Companion=1", "Radio=1"], r"slot 1"),
        (("Companion", "Radio"), ["Companion=1", "Radio=1:noforward"], r"slot 1"),
        (("Companion", "Radio"), ["Companion=1"], r"Radio"),
        ((), ["Companion=3"], r"0, 1, or 2"),
        ((), ["Companion=-1"], r"0, 1, or 2"),
        ((), ["Radio=2:bogus"], r"noforward"),
    ],
)
def test_invalid_serial_slots_fail_on_both_px4_sitl_and_px4_fake(
    tree, tmp_path, open_pty, serial_names, slots, pattern
):
    """Invalid `nexus:serialSlots` entries fail at build time on both `Px4Sitl` and `Px4Fake`."""
    serial = {name: open_pty() for name in serial_names}
    with pytest.raises(ValueError, match=pattern):
        _peer(tree, tmp_path, serial=serial, serial_slots=slots)
    with pytest.raises(ValueError, match=pattern):
        Px4Fake(instance=0, serial=serial, serial_slots=slots)


def test_serial_slot_zero_and_three_wired_peers_on_docker_and_native(daemon, tree, tmp_path, open_pty):
    """Slot 0 (`MAV_0`) binds cleanly with or without `:noforward`, supports up to three wired peers, and preserves
    the single-peer default of slot 1.
    """
    from nexus_uav._src.peers.px4_sitl import SERIAL_SLOTS, SerialSlot, bind_serial_slots

    assert SERIAL_SLOTS == (0, 1, 2)
    post = _post(tree, tmp_path)
    filtered = post.with_name("px4-rc.mavlink")
    build_dir = tree / "build" / "px4_sitl_default"
    radio_pty, companion_pty, aux_pty = open_pty(), open_pty(), open_pty()

    # Single wired peer with empty serial_slots still defaults to slot 1 with forwarding on.
    assert bind_serial_slots({"Companion": companion_pty}) == {1: SerialSlot("Companion", companion_pty, True)}
    assert bind_serial_slots({"Radio": radio_pty}, ["Radio=0"]) == {0: SerialSlot("Radio", radio_pty, True)}
    assert bind_serial_slots({"Radio": radio_pty}, ["Radio=0:noforward"]) == {0: SerialSlot("Radio", radio_pty, False)}
    assert bind_serial_slots(
        {"Companion": companion_pty, "Radio": radio_pty}, ["Radio=0:noforward", "Companion=1"]
    ) == {
        0: SerialSlot("Radio", radio_pty, False),
        1: SerialSlot("Companion", companion_pty, True),
    }
    assert bind_serial_slots(
        {"Aux": aux_pty, "Companion": companion_pty, "Radio": radio_pty},
        ["Aux=2", "Companion=1", "Radio=0:noforward"],
    ) == {
        0: SerialSlot("Radio", radio_pty, False),
        1: SerialSlot("Companion", companion_pty, True),
        2: SerialSlot("Aux", aux_pty, True),
    }
    # The helper skips inactive or unwired entries (including slot 0) while wired peers keep their slots.
    assert bind_serial_slots({"Companion": companion_pty}, ["Radio=0:noforward", "Companion=1"]) == {
        1: SerialSlot("Companion", companion_pty, True)
    }

    # Slot 0 with :noforward renders MAV_0_MODE/MAV_0_RATE without -f and strips UDP 14550 on both backends.
    _peer(tree, tmp_path, serial={"Radio": radio_pty}, serial_slots=["Radio=0:noforward"]).start()
    assert post.read_text().splitlines() == [
        "mavlink start -d /dev/serial/Radio -b 3000000 -m p:MAV_0_MODE -r p:MAV_0_RATE -x",
    ]
    assert "mavlink start -x -u $udp_gcs_port_local" not in filtered.read_text()
    _, native_slot0, _ = _peer(
        tree, tmp_path / "nat_slot0", serial={"Radio": radio_pty}, serial_slots=["Radio=0:noforward"], backend="native"
    )._stage_native(build_dir)
    assert (native_slot0 / "init.d-posix/airframes/80000_none_astro_max.post").read_text().splitlines() == [
        f"mavlink start -d {radio_pty} -b 3000000 -m p:MAV_0_MODE -r p:MAV_0_RATE -x",
    ]

    # Radio on slot 0 (:noforward) plus Companion on slot 1 on both Docker and native backends.
    _peer(
        tree,
        tmp_path,
        serial={"Companion": companion_pty, "Radio": radio_pty},
        serial_slots=["Radio=0:noforward", "Companion=1"],
    ).start()
    assert post.read_text().splitlines() == [
        "mavlink start -d /dev/serial/Radio -b 3000000 -m p:MAV_0_MODE -r p:MAV_0_RATE -x",
        "mavlink start -d /dev/serial/Companion -b 3000000 -m p:MAV_1_MODE -r p:MAV_1_RATE -x -f",
    ]
    _, native_pair, _ = _peer(
        tree,
        tmp_path / "nat_slot01",
        serial={"Companion": companion_pty, "Radio": radio_pty},
        serial_slots=["Radio=0:noforward", "Companion=1"],
        backend="native",
    )._stage_native(build_dir)
    assert (native_pair / "init.d-posix/airframes/80000_none_astro_max.post").read_text().splitlines() == [
        f"mavlink start -d {radio_pty} -b 3000000 -m p:MAV_0_MODE -r p:MAV_0_RATE -x",
        f"mavlink start -d {companion_pty} -b 3000000 -m p:MAV_1_MODE -r p:MAV_1_RATE -x -f",
    ]

    # Three wired peers across slots 0, 1, and 2 on Docker, native, and Px4Fake.
    three_serial = {"Aux": aux_pty, "Companion": companion_pty, "Radio": radio_pty}
    three_slots = ["Radio=0:noforward", "Companion=1", "Aux=2"]
    _peer(tree, tmp_path, serial=three_serial, serial_slots=three_slots).start()
    assert post.read_text().splitlines() == [
        "mavlink start -d /dev/serial/Radio -b 3000000 -m p:MAV_0_MODE -r p:MAV_0_RATE -x",
        "mavlink start -d /dev/serial/Companion -b 3000000 -m p:MAV_1_MODE -r p:MAV_1_RATE -x -f",
        "mavlink start -d /dev/serial/Aux -b 3000000 -m p:MAV_2_MODE -r p:MAV_2_RATE -x -f",
    ]
    _, native_three, _ = _peer(
        tree, tmp_path / "nat_three", serial=three_serial, serial_slots=three_slots, backend="native"
    )._stage_native(build_dir)
    assert (native_three / "init.d-posix/airframes/80000_none_astro_max.post").read_text().splitlines() == [
        f"mavlink start -d {radio_pty} -b 3000000 -m p:MAV_0_MODE -r p:MAV_0_RATE -x",
        f"mavlink start -d {companion_pty} -b 3000000 -m p:MAV_1_MODE -r p:MAV_1_RATE -x -f",
        f"mavlink start -d {aux_pty} -b 3000000 -m p:MAV_2_MODE -r p:MAV_2_RATE -x -f",
    ]
    fake = Px4Fake(
        instance=0,
        serial=three_serial,
        serial_slots=three_slots,
        params=["MAV_0_MODE=0", "MAV_0_RATE=57600"],
    )
    assert list(fake.serial_slots) == [0, 1, 2]
    assert fake.params == {"MAV_0_MODE": "0", "MAV_0_RATE": "57600"}


def test_serial_slots_noforward_omits_forwarding_flag_on_docker_and_native(daemon, tree, tmp_path, open_pty):
    """The optional ``:noforward`` suffix omits ``-f`` on that slot for both Docker and native startup scripts."""
    post = _post(tree, tmp_path)
    build_dir = tree / "build" / "px4_sitl_default"
    companion_pty, radio_pty = open_pty(), open_pty()

    # Single slot with default forwarding emits -x -f on both backends.
    _peer(tree, tmp_path, serial={"Companion": companion_pty}, serial_slots=["Companion=1"]).start()
    assert post.read_text().splitlines() == [
        "mavlink start -d /dev/serial/Companion -b 3000000 -m p:MAV_1_MODE -r p:MAV_1_RATE -x -f",
    ]
    _, native_default, _ = _peer(
        tree,
        tmp_path / "nat_default",
        serial={"Companion": companion_pty},
        serial_slots=["Companion=1"],
        backend="native",
    )._stage_native(build_dir)
    assert (native_default / "init.d-posix/airframes/80000_none_astro_max.post").read_text().splitlines() == [
        f"mavlink start -d {companion_pty} -b 3000000 -m p:MAV_1_MODE -r p:MAV_1_RATE -x -f",
    ]

    # Single slot with :noforward omits -f on both backends.
    _peer(tree, tmp_path, serial={"Radio": radio_pty}, serial_slots=["Radio=2:noforward"]).start()
    assert post.read_text().splitlines() == [
        "mavlink start -d /dev/serial/Radio -b 3000000 -m p:MAV_2_MODE -r p:MAV_2_RATE -x",
    ]
    _, native_single, _ = _peer(
        tree, tmp_path / "nat_single", serial={"Radio": radio_pty}, serial_slots=["Radio=2:noforward"], backend="native"
    )._stage_native(build_dir)
    assert (native_single / "init.d-posix/airframes/80000_none_astro_max.post").read_text().splitlines() == [
        f"mavlink start -d {radio_pty} -b 3000000 -m p:MAV_2_MODE -r p:MAV_2_RATE -x",
    ]

    # Mixed slots keep -f on slot 1 and omit -f on slot 2 on both Docker and native backends.
    _peer(
        tree,
        tmp_path,
        serial={"Companion": companion_pty, "Radio": radio_pty},
        serial_slots=["Companion=1", "Radio=2:noforward"],
    ).start()
    assert post.read_text().splitlines() == [
        "mavlink start -d /dev/serial/Companion -b 3000000 -m p:MAV_1_MODE -r p:MAV_1_RATE -x -f",
        "mavlink start -d /dev/serial/Radio -b 3000000 -m p:MAV_2_MODE -r p:MAV_2_RATE -x",
    ]
    _, native_mixed, _ = _peer(
        tree,
        tmp_path / "nat_mixed",
        serial={"Companion": companion_pty, "Radio": radio_pty},
        serial_slots=["Companion=1", "Radio=2:noforward"],
        backend="native",
    )._stage_native(build_dir)
    assert (native_mixed / "init.d-posix/airframes/80000_none_astro_max.post").read_text().splitlines() == [
        f"mavlink start -d {companion_pty} -b 3000000 -m p:MAV_1_MODE -r p:MAV_1_RATE -x -f",
        f"mavlink start -d {radio_pty} -b 3000000 -m p:MAV_2_MODE -r p:MAV_2_RATE -x",
    ]


def test_a_fourth_serial_line_fails_the_peer_naming_the_lines(tree, tmp_path, pty):
    """PX4 has a mode and a rate parameter for three serial lines, so a fourth fails as the build makes the peer.

    Given the serial lines `A`, `B`, `C`, and `D`, when the build makes `Px4Sitl` or `Px4Fake`, then each raises a
    `ValueError` that names the four lines and `MAV_0, MAV_1, and MAV_2`.
    """
    four = {"A": pty, "B": pty, "C": pty, "D": pty}
    with pytest.raises(ValueError, match=r"A, B, C, D.*MAV_0, MAV_1, and MAV_2"):
        _peer(tree, tmp_path, serial=four)
    with pytest.raises(ValueError, match=r"A, B, C, D.*MAV_0, MAV_1, and MAV_2"):
        Px4Fake(instance=0, serial=four)


@pytest.mark.parametrize(
    "entry",
    [
        "MAV_0_MODE=99",
        "MAV_0_MODE=-1",
        "MAV_0_MODE=2.5",
        "MAV_0_RATE=-5",
        "MAV_0_RATE=10000001",
        "MAV_0_RATE=100.5",
        "MAV_1_MODE=99",
        "MAV_2_MODE=-1",
        "MAV_1_MODE=2.5",
        "MAV_1_RATE=-5",
        "MAV_2_RATE=10000001",
        "MAV_2_RATE=100.5",
    ],
)
def test_invalid_mav_mode_or_rate_params_fail_on_both_px4_sitl_and_px4_fake(tree, tmp_path, entry):
    """Out-of-range or non-integer `MAV_0`, `MAV_1`, and `MAV_2` mode and rate parameters fail at build time on both
    `Px4Sitl` and `Px4Fake`.
    """
    with pytest.raises(ValueError, match=entry.split("=")[0]):
        _peer(tree, tmp_path, params=[entry])
    with pytest.raises(ValueError, match=entry.split("=")[0]):
        Px4Fake(instance=0, params=[entry])


def test_a_peer_with_a_serial_line_mounts_filtered_px4_rc_mavlink_without_the_stock_gcs_link(
    daemon, tree, tmp_path, pty
):
    """With a serial line, the peer mounts a filtered `px4-rc.mavlink` that omits PX4's stock UDP ground-station
    link and streams while keeping the offboard, payload, gimbal and `sihsim` links intact, and writes no
    `mavlink stop` line into `serial.post`.
    """
    post = _post(tree, tmp_path, instance=3)
    filtered = post.with_name("px4-rc.mavlink")

    _peer(tree, tmp_path, instance=3, serial={"Companion": pty}).start()

    launch = next(kw for kind, kw in daemon if kind == "run" and kw.get("detach", True))
    rc_mounts = [m for m in launch["mounts"] if m["Target"].endswith("/px4-rc.mavlink")]
    text = filtered.read_text()
    assert rc_mounts == [
        Mount(
            str(tree / "build" / "px4_sitl_default" / "etc" / "init.d-posix" / "px4-rc.mavlink"),
            str(filtered),
            type="bind",
            read_only=True,
        )
    ]
    assert "mavlink start -x -u $udp_gcs_port_local" not in text
    assert "mavlink stream" not in text
    assert "mavlink start -x -u $udp_offboard_port_local" in text
    assert "mavlink start -x -u $udp_onboard_payload_port_local" in text
    assert "mavlink start -x -u $udp_onboard_gimbal_port_local" in text
    assert "mavlink start -x -u $udp_sihsim_port_local" in text
    assert "PX4_NET_INTERFACE" in text
    assert "mavlink stop" not in post.read_text()


def test_a_peer_with_a_serial_line_fails_loudly_when_px4_rc_mavlink_is_missing_or_unmatched(
    daemon, tree, tmp_path, pty
):
    """Missing or unrecognized `px4-rc.mavlink` fails loudly instead of silently leaking UDP 14550 traffic."""
    with pytest.raises(RuntimeError, match=r"px4-rc\.mavlink"):
        _peer(tree, tmp_path, serial={"Companion": pty}).start()

    _mavlink_rc(tree, "#!/bin/sh\necho no gcs link here\n")
    with pytest.raises(RuntimeError, match=r"udp_gcs_port_local"):
        _peer(tree, tmp_path, serial={"Companion": pty}).start()


def test_a_peer_with_no_serial_line_leaves_px4s_ground_station_link_alone(daemon, tree, tmp_path):
    """With no companion, PX4's own link is the one path to a ground station, so the peer mounts no hook over it.

    Given a peer with no serial line, when it starts, then the run writes neither `serial.post` nor a filtered
    `px4-rc.mavlink`, and the container mounts neither.
    """
    post = _post(tree, tmp_path)
    filtered = post.with_name("px4-rc.mavlink")

    _peer(tree, tmp_path).start()

    launch = next(kw for kind, kw in daemon if kind == "run" and kw.get("detach", True))
    assert not post.exists()
    assert not filtered.exists()
    assert not [m for m in launch["mounts"] if m["Target"].endswith((".post", "/px4-rc.mavlink"))]


def test_start_makes_the_post_hooks_mount_point_so_docker_makes_no_root_file_in_the_tree(daemon, tree, tmp_path, pty):
    """The tree has no `<airframe>.post` of its own, and docker makes a missing mount point as root, so the start
    makes it first.

    Given a tree whose built startup folder holds `px4-rc.mavlink` and `80000_none_astro_max` with no `.post` beside
    it, when a peer with a serial line starts, then `80000_none_astro_max.post` is there in the tree, empty and owned
    by this process.
    """
    _mavlink_rc(tree)
    airframes = tree / "build" / "px4_sitl_default" / "etc" / "init.d-posix" / "airframes"
    airframes.mkdir(parents=True, exist_ok=True)
    (airframes / "80000_none_astro_max").write_text("# the airframe\n")
    hook = airframes / "80000_none_astro_max.post"

    _peer(tree, tmp_path, serial={"Companion": pty}).start()

    assert (hook.read_text(), hook.stat().st_uid) == ("", os.getuid())


def test_start_gives_px4s_user_each_serial_end_this_process_owns(daemon, tree, tmp_path, pty, monkeypatch):
    """The run makes each serial end as this process, and PX4 runs as the tree's owner, so when the two differ PX4
    couldn't open its end: the start gives the end to PX4's user first.

    Given a tree owned by `4242:4343` and an end this process owns, when the peer starts, then it made `4242` the
    end's owner, its group untouched, and the container runs as `4242:4343`.
    """
    _mavlink_rc(tree)
    _owned_by(monkeypatch, tree, 4242, 4343)
    given = []
    monkeypatch.setattr(os, "chown", lambda path, uid, gid: given.append((path, uid, gid)))

    _peer(tree, tmp_path, serial={"Companion": pty}).start()

    users = [kw["user"] for kind, kw in daemon if kind == "run" and kw.get("detach", True)]
    assert (given, users) == ([(pty, 4242, -1)], ["4242:4343"])


def test_start_fails_naming_the_serial_end_and_the_user_when_it_cannot_give_it(
    daemon, tree, tmp_path, pty, monkeypatch
):
    """A process that can't give an end away fails the start, before PX4 runs, naming the device and the user.

    Given a tree owned by `4242:4343`, an end this process owns and a kernel that refuses the change of owner, when
    the peer starts, then it fails naming the end's path and `4242`, and the daemon ran the build alone.
    """
    _mavlink_rc(tree)
    _owned_by(monkeypatch, tree, 4242, 4343)

    def refuse(path, uid, gid):
        raise PermissionError(1, "Operation not permitted", path)

    monkeypatch.setattr(os, "chown", refuse)

    with pytest.raises(RuntimeError) as e:
        _peer(tree, tmp_path, serial={"Companion": pty}).start()

    commands = [kw["command"] for kind, kw in daemon if kind in ("create", "run")]
    assert (pty in str(e.value), "4242" in str(e.value), commands) == (True, True, [["make", "px4_sitl"]]), str(e.value)


def test_a_run_asked_to_start_clean_empties_the_store_even_after_a_run_killed_before_its_teardown(
    daemon, tree, tmp_path
):
    """A run asked to start clean empties the store even after a run killed before its teardown.

    Given the store of airframe `astro_max` on instance 0 holding the `parameters.bson` and `dataman` a run filled
    and then died in with `SIGKILL`, when a peer of a run asked to start clean starts on that airframe and instance,
    then the store holds only the empty `log` the run's folder mounts over when PX4 boots.
    """
    store = tmp_path / "home" / ".cache" / "nexus" / "px4_sitl" / "store" / "astro_max" / "0"
    store.mkdir(parents=True)
    (store / "parameters.bson").write_bytes(b"left by a killed run")
    (store / "dataman").write_bytes(b"left by a killed run")

    _peer(tree, tmp_path, clean=True).start()

    assert sorted(p.name for p in store.iterdir()) == ["log"]


def test_a_boot_parameter_outside_px4s_identifier_syntax_or_a_non_number_never_reaches_the_boot_hook(
    daemon, tree, tmp_path
):
    """The peer refuses a boot parameter whose name isn't PX4's identifier syntax or whose value isn't a number.

    Given a tree that sources `px4-rc.params` and a peer whose entry names `X$(id)`, or whose value is
    `1; id`, when it starts, then it raises a value error that names the entry, and no container started.
    """
    startup = tree / "build/px4_sitl_default/etc/init.d-posix"
    startup.mkdir(parents=True)
    (startup / "px4-rc.params").write_text("#!/bin/sh\n")

    errors = []
    for entry in ("X$(id)=1", "MPC_XY_VEL_MAX=1; id"):
        try:
            _peer(tree, tmp_path, params=[entry]).start()
        except ValueError as exc:
            errors.append(str(exc))

    launched = [kw for kind, kw in daemon if kind == "run" and kw.get("detach", True)]
    assert (len(errors), "X$(id)" in errors[0], "1; id" in errors[1], launched) == (2, True, True, [])


def _hook_values(launch: dict, tree) -> dict[str, float]:
    """The parameters a launch hands PX4's boot hook: each `PX4_PARAM_<name>` of its environment, or each
    `param set` line of the file it mounts over the tree's `px4-rc.params`.
    """
    prefix = "PX4_PARAM_"
    values = {k.removeprefix(prefix): float(v) for k, v in launch["environment"].items() if k.startswith(prefix)}
    for mount in launch["mounts"]:
        if mount["Target"].endswith("/px4-rc.params"):
            lines = [line.split() for line in open(mount["Source"]).read().splitlines()]
            values.update({words[2]: float(words[3]) for words in lines if words[:2] == ["param", "set"]})
    return values


def test_start_hands_the_boot_parameters_the_peers_prim_authors_to_px4s_boot_hook(daemon, tree, tmp_path):
    """The PX4 peer hands the boot parameters its prim authors to PX4's boot hook.

    The values a vehicle layer authors on the peer's prim, `nexus:params`, reach the peer as the keyword `params`,
    each as `name=value`. Given a peer with `MPC_XY_VEL_MAX=5.5` and `UXRCE_DDS_SYNCT=0`, when it starts, then the
    container's environment holds `PX4_PARAM_MPC_XY_VEL_MAX` and `PX4_PARAM_UXRCE_DDS_SYNCT` with those values.
    Given a tree that sources `px4-rc.params`, then the container mounts a file over it that sets both.
    """
    params = {"MPC_XY_VEL_MAX": 5.5, "UXRCE_DDS_SYNCT": 0}
    authored = ["MPC_XY_VEL_MAX=5.5", "UXRCE_DDS_SYNCT=0"]
    _peer(tree, tmp_path, params=authored).start()
    by_environment = next(kw for kind, kw in daemon if kind == "run" and kw.get("detach", True))
    daemon.clear()
    for startup in ("ROMFS/px4fmu_common/init.d-posix", "build/px4_sitl_default/etc/init.d-posix"):
        (tree / startup).mkdir(parents=True)
        (tree / startup / "px4-rc.params").write_text("#!/bin/sh\n")

    _peer(tree, tmp_path, params=authored).start()

    by_file = next(kw for kind, kw in daemon if kind == "run" and kw.get("detach", True))
    in_environment = {k for k in by_environment["environment"] if k.startswith("PX4_PARAM_")}
    assert (in_environment, _hook_values(by_environment, tree), _hook_values(by_file, tree)) == (
        {"PX4_PARAM_MPC_XY_VEL_MAX", "PX4_PARAM_UXRCE_DDS_SYNCT"},
        params,
        params,
    )


def test_a_peer_with_no_boot_parameter_starts_px4_alone_and_hands_it_none(daemon, tree, tmp_path):
    """A run whose vehicle authors no boot parameter starts PX4 as it does today, and starts no agent.

    Given a peer of `astro_max` with no boot parameter, when it starts, then the one container it starts runs PX4's
    binary, and its environment holds no `PX4_PARAM_` entry.
    """
    _peer(tree, tmp_path).start()

    launches = [kw for kind, kw in daemon if kind == "run" and kw.get("detach", True)]
    commands = [kw["command"] for kw in launches]
    handed = [k for kw in launches for k in kw["environment"] if k.startswith("PX4_PARAM_")]
    assert (commands, handed) == ([["build/px4_sitl_default/bin/px4", "-i", "0", "-d"]], [])


def test_start_builds_the_tree_before_it_launches(daemon, tree, tmp_path):
    """A launch must reach the sim inside its preroll window, which an incremental build fits and a
    cold build never does, so the build comes first, in the foreground.
    """
    _peer(tree, tmp_path).start()

    commands = [kw["command"] for kind, kw in daemon if kind in ("create", "run")]
    assert commands == [["make", "px4_sitl"], ["build/px4_sitl_default/bin/px4", "-i", "0", "-d"]]


def test_start_clears_a_stale_container_of_its_name(daemon, tree, tmp_path):
    """A leftover from a killed process blocks the name, so the runner clears it before creating the new one."""
    _peer(tree, tmp_path).start()

    kinds = [kind for kind, _ in daemon]
    assert kinds.index("get") < len(kinds) - 1 and kinds[-1] == "run"


def test_start_removes_a_leftover_of_its_instance_whose_process_has_exited(daemon, tree, tmp_path):
    """PX4 SITL outlives a run killed without its teardown and keeps dialing the sim's port, and no
    later run shares its container's name, so the next start on that instance removes it first.
    """
    daemon.held.append(_Held(daemon, "nexus-px4_sitl-1-0", instance=0, owner=_dead_pid()))

    _peer(tree, tmp_path).start()

    kinds = [kind for kind, _ in daemon]
    assert (kinds[0], kinds[-1]) == ("remove", "run")


def test_start_fails_naming_the_live_process_that_holds_its_instance(daemon, tree, tmp_path):
    """Two live PX4s on one instance would share every port, so the start fails and names the holder,
    and neither removes the live run's autopilot nor starts a second one.
    """
    holder = os.getppid()
    daemon.held.append(_Held(daemon, "nexus-px4_sitl-7-0", instance=0, owner=holder))

    with pytest.raises(RuntimeError, match=f"instance 0 is in use by process {holder}"):
        _peer(tree, tmp_path).start()

    assert list(daemon) == []


def test_start_leaves_a_container_of_another_instance_alone(daemon, tree, tmp_path):
    """Runs on two instances fly at once, so a start touches only its own instance's containers."""
    daemon.held.append(_Held(daemon, "nexus-px4_sitl-7-1", instance=1, owner=os.getppid()))

    _peer(tree, tmp_path).start()

    assert [kind for kind, _ in daemon if kind in ("remove", "create", "run")] == ["create", "run"]


def test_build_names_the_fix_when_the_tree_is_missing(monkeypatch, tmp_path):
    """Without the check, docker creates the empty mount and make reports "No rule to make target
    'px4_sitl'", which reads as a broken image rather than a missing tree.
    """
    missing = tmp_path / "nope"

    def never(*a, **kw):
        raise AssertionError("the daemon must not be touched when there is no tree")

    monkeypatch.setattr(containers, "client", never)

    with pytest.raises(RuntimeError, match=str(missing)):
        build(missing)


def test_container_user_is_the_trees_owner(daemon, tree, tmp_path, monkeypatch):
    """Inside a container running as root, `os.getuid()` would build the bind-mounted
    host tree as uid 0 and leave its build/ folder root-owned. The tree's own owner is right in both places.
    """
    _owned_by(monkeypatch, tree, 4242, 4343)

    _peer(tree, tmp_path).start()

    assert [(kind, kw["user"]) for kind, kw in daemon if kind in ("create", "run")] == [
        ("create", "4242:4343"),
        ("run", "4242:4343"),
    ]


def test_stop_leaves_a_container_this_peer_never_started(daemon, tree, tmp_path):
    """Another run's container of the same name is that run's live flight."""
    _peer(tree, tmp_path).stop()

    assert daemon == [], "teardown touched the daemon without ever having started"


def test_stop_removes_the_container_this_peer_did_start(daemon, tree, tmp_path):
    peer = _peer(tree, tmp_path)
    peer.start()
    daemon.clear()

    peer.stop()

    assert ("get", f"nexus-px4_sitl-{os.getpid()}-0") in daemon  # the force-remove by name, its process and instance


def test_px4s_error_lines_come_whole_from_its_console_before_the_log_holds_them(daemon, tree, tmp_path):
    """PX4's error lines come whole from its container's console, before its log file holds them, #321.

    A PX4 that exits at once can fail the run before the log pump has written its console to `console.log`, and the
    run's error must still quote PX4's own line. Given a started PX4 whose container has printed its instance and
    then the unknown model line, and whose log file is still empty, when the run reads PX4's error lines, then it
    reads the unknown model line alone.
    """
    daemon.console = b"INFO  [px4] instance: 0\nERROR [init] Unknown model none_astro_max\n"
    peer = _peer(tree, tmp_path)
    peer.start()

    assert peer.errors() == ["ERROR [init] Unknown model none_astro_max"]


def _fork(tmp_path, monkeypatch) -> str:
    """A stand-in for the fork ``example/px4`` on GitHub: a PX4 tree with one commit in the test's folder, which
    git fetches from in the fork's place. Returns that commit's sha.
    """
    repo = tmp_path / "fork"
    repo.mkdir()
    (repo / "Makefile").write_text("px4_sitl:\n")

    def git(*args):
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    git("init", "-q")
    git("add", "-A")
    git("commit", "-q", "-m", "a PX4 tree")
    git("config", "uploadpack.allowAnySHA1InWant", "true")  # a fetch by sha, as from GitHub
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.{repo}.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "https://github.com/example/px4.git")
    return git("rev-parse", "HEAD")


def _store(daemon) -> str:
    """The host folder the PX4 container mounts as its instance's store."""
    launch = next(kw for kind, kw in daemon if kind == "run" and kw.get("detach", True))
    return next(m["Source"] for m in launch["mounts"] if m["Target"].endswith("/rootfs/0"))


def test_with_nexus_cache_dir_set_the_px4_container_mounts_its_tree_and_store_from_under_that_root(
    daemon, tmp_path, monkeypatch
):
    """With `NEXUS_CACHE_DIR` set, the PX4 container's store and tree mount from folders under that root.

    Given `NEXUS_CACHE_DIR` at a folder of the test's, away from the home folder, and a pin that names a commit of a fork,
    when the peer starts, then the container mounts the fetched tree from `<root>/px4_sitl/<sha>` and the store
    from `<root>/px4_sitl/store/astro_max/0`, beside the run's own folder.
    """
    root = tmp_path / "root"
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(root))
    sha = _fork(tmp_path, monkeypatch)

    _peer(None, tmp_path, pin=PeerPin(ref=f"example/px4@{sha}", source="a test")).start()

    launch = next(kw for kind, kw in daemon if kind == "run" and kw.get("detach", True))
    assert sorted(m["Source"] for m in launch["mounts"]) == sorted(
        [
            str(root / "px4_sitl" / sha),
            str(root / "px4_sitl" / "store" / "astro_max" / "0"),
            str(tmp_path / "run" / "px4_sitl"),
        ]
    )


def test_with_only_xdg_cache_home_set_the_px4_store_mounts_from_its_nexus_folder(daemon, tree, tmp_path, monkeypatch):
    """With only `XDG_CACHE_HOME` set, the root is `$XDG_CACHE_HOME/nexus`.

    Given `XDG_CACHE_HOME` at a folder of the test's and no `NEXUS_CACHE_DIR`, when the peer starts, then the
    container mounts its store from `<xdg>/nexus/px4_sitl/store/astro_max/0`.
    """
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))

    _peer(tree, tmp_path).start()

    assert _store(daemon) == str(xdg / "nexus" / "px4_sitl" / "store" / "astro_max" / "0")


def test_with_both_set_nexus_cache_dir_wins_over_xdg_cache_home(daemon, tree, tmp_path, monkeypatch):
    """With both set, `NEXUS_CACHE_DIR` wins.

    Given `NEXUS_CACHE_DIR` and `XDG_CACHE_HOME` at two folders of the test's, when the peer starts, then the
    container mounts its store from under `NEXUS_CACHE_DIR`, and no folder exists where `XDG_CACHE_HOME` points.
    """
    root, xdg = tmp_path / "root", tmp_path / "xdg"
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(root))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))

    _peer(tree, tmp_path).start()

    assert (_store(daemon), xdg.exists()) == (str(root / "px4_sitl" / "store" / "astro_max" / "0"), False)


def test_a_relative_nexus_cache_dir_mounts_the_px4_store_from_an_absolute_path(daemon, tree, tmp_path, monkeypatch):
    """A relative `NEXUS_CACHE_DIR` names a folder under the working folder, and the container mounts from its
    absolute path, since the daemon refuses a relative bind source.

    Given the working folder at a folder of the test's and `NEXUS_CACHE_DIR=cache`, when the peer starts, then the
    container mounts its store from `<work>/cache/px4_sitl/store/astro_max/0`.
    """
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("NEXUS_CACHE_DIR", "cache")

    _peer(tree, tmp_path).start()

    assert _store(daemon) == str(work / "cache" / "px4_sitl" / "store" / "astro_max" / "0")


def test_strip_gcs_mavlink_handles_multiline_commands_and_rejects_remaining_gcs_refs(tmp_path):
    """Multi-line ground-station `mavlink start` commands drop cleanly, and unhandled `$udp_gcs_port_local` commands fail."""
    from nexus_uav._src.peers.px4_sitl.runner import _strip_gcs_mavlink

    multiline = tmp_path / "px4-rc.mavlink"
    multiline.write_text(
        "udp_gcs_port_local=$((18570+px4_instance))\n"
        'if [ -n "$iface" ]; then\n'
        "    mavlink start -x -u $udp_gcs_port_local -r 4000000 -m onboard\n"
        "else\n"
        "    mavlink start -x \\\n"
        "        -u $udp_gcs_\\\n"
        "port_local -r 4000000 -f\n"
        "fi\n"
        "mavlink start -x -u $udp_offboard_port_local -r 4000000 -m onboard -o $udp_offboard_port_remote\n"
    )
    filtered = _strip_gcs_mavlink(multiline)
    assert "udp_gcs_port_local=$((18570+px4_instance))" in filtered
    assert "$udp_gcs_" not in filtered
    assert "4000000 -f" not in filtered
    assert "$udp_offboard_port_local" in filtered
    filtered_path = tmp_path / "px4-rc.filtered"
    filtered_path.write_text(filtered)
    subprocess.run(["sh", "-n", str(filtered_path)], check=True)

    inline_comment = tmp_path / "px4-rc.inline"
    inline_comment.write_text(
        "udp_gcs_port_local=$((18570+px4_instance))\n"
        "mavlink start -x -u $udp_gcs_port_local -r 4000000 -f\n"
        "mavlink start -u $udp_offboard_port_local -o $udp_offboard_port_remote # formerly -u $udp_gcs_port_local\n"
    )
    with pytest.raises(RuntimeError, match="unhandled"):
        _strip_gcs_mavlink(inline_comment)

    unhandled = tmp_path / "px4-rc.unhandled"
    unhandled.write_text(
        "udp_gcs_port_local=$((18570+px4_instance))\n"
        "mavlink start -x -u $udp_gcs_port_local -r 4000000\n"
        "custom_bridge --port $udp_gcs_port_local\n"
    )
    with pytest.raises(RuntimeError, match="unhandled"):
        _strip_gcs_mavlink(unhandled)

    quoted_hash = tmp_path / "px4-rc.quoted"
    quoted_hash.write_text(
        "udp_gcs_port_local=$((18570+px4_instance))\n"
        "echo 'GCS #1' && mavlink start -x -u $udp_gcs_port_local -r 4000000\n"
        "mavlink start -x -u $udp_gcs_port_local -r 4000000 -f\n"
    )
    with pytest.raises(RuntimeError, match="unhandled"):
        _strip_gcs_mavlink(quoted_hash)

    compound = tmp_path / "px4-rc.compound"
    compound.write_text(
        "udp_gcs_port_local=$((18570+px4_instance))\n"
        "mavlink start -u $udp_offboard_port_local -o $udp_offboard_port_remote && "
        "mavlink start -u $udp_gcs_port_local -f\n"
    )
    with pytest.raises(RuntimeError, match="unhandled"):
        _strip_gcs_mavlink(compound)


def test_replay_and_parse_params_normalize_integral_floats_and_reject_fractions():
    """Integral float overrides such as `2.0` normalize to integers for Universal Scene Description (USD) and PX4 while fractional values still fail."""
    import types

    from nexus_uav._src.peers.px4_sitl import parse_params
    from nexus_uav._src.peers.px4_sitl.replay import log_params

    assert parse_params(["MAV_0_MODE=0.0", "MAV_0_RATE=57600.0", "MAV_1_MODE=2.0", "MAV_1_RATE=150000.0"]) == {
        "MAV_0_MODE": "0",
        "MAV_0_RATE": "57600",
        "MAV_1_MODE": "2",
        "MAV_1_RATE": "150000",
    }
    assert parse_params(["MAV_0_MODE=14", "MAV_0_RATE=0"]) == {"MAV_0_MODE": "14", "MAV_0_RATE": "0"}
    assert parse_params(["MAV_0_RATE=10000000"]) == {"MAV_0_RATE": "10000000"}
    fake_log = types.SimpleNamespace(initial_parameters={"MPC_XY_VEL_MAX": 5.0})
    resolved = log_params(
        fake_log, {"MAV_0_MODE": 0.0, "MAV_0_RATE": 57600.0, "MAV_1_MODE": 2.0, "MAV_1_RATE": 150000.0}
    )
    assert resolved["MAV_0_MODE"] == 0 and type(resolved["MAV_0_MODE"]) is int
    assert resolved["MAV_0_RATE"] == 57600 and type(resolved["MAV_0_RATE"]) is int
    assert resolved["MAV_1_MODE"] == 2 and type(resolved["MAV_1_MODE"]) is int
    assert resolved["MAV_1_RATE"] == 150000 and type(resolved["MAV_1_RATE"]) is int
    assert resolved["MPC_XY_VEL_MAX"] == 5.0

    with pytest.raises(ValueError, match="MAV_0_MODE"):
        log_params(fake_log, {"MAV_0_MODE": 0.5})
    with pytest.raises(ValueError, match="MAV_0_MODE"):
        parse_params(["MAV_0_MODE=0.5"])
    with pytest.raises(ValueError, match="MAV_0_RATE"):
        parse_params(["MAV_0_RATE=1e10000000000"])
    with pytest.raises(ValueError, match="MAV_1_MODE"):
        log_params(fake_log, {"MAV_1_MODE": 2.5})
    with pytest.raises(ValueError, match="MAV_1_MODE"):
        parse_params(["MAV_1_MODE=2.5"])
    with pytest.raises(ValueError, match="MAV_1_RATE"):
        parse_params(["MAV_1_RATE=1e10000000000"])


_RCS_SAMPLE = """#!/bin/sh
# stock startup script excerpt
if param greater SIM_BAT_DRAIN 0
then
\tbattery_simulator start
fi
system_power_simulator start
"""


def _rcs_file(tree: pathlib.Path, text: str = _RCS_SAMPLE) -> pathlib.Path:
    """Create a stand-in built ``rcS`` inside ``tree`` for battery-simulator suppression tests."""
    rc_s = tree / "build" / "px4_sitl_default" / "etc" / "init.d-posix" / "rcS"
    rc_s.parent.mkdir(parents=True, exist_ok=True)
    rc_s.write_text(text)
    return rc_s


def _rcs_mount(launch: dict, tree: pathlib.Path) -> pathlib.Path | None:
    """Return the host file bind-mounted over ``rcS`` in ``launch``, or ``None`` if stock ``rcS`` runs."""
    target = str(tree / "build" / "px4_sitl_default" / "etc" / "init.d-posix" / "rcS")
    for mount in launch.get("mounts") or ():
        if mount.get("Target") == target:
            return pathlib.Path(mount["Source"])
    return None


def test_has_battery_suppresses_battery_simulator_per_run_without_persisting_param(daemon, tree, tmp_path):
    """``has_battery=True`` mounts a filtered ``rcS`` for that run alone and leaves ``SIM_BAT_DRAIN`` unpersisted across ``clean=False`` runs."""
    _rcs_file(tree)

    # Run 1: battery-equipped run mounts filtered rcS without touching SIM_BAT_DRAIN in params or env.
    _peer(tree, tmp_path, has_battery=True, clean=False).start()
    run1 = next(kw for kind, kw in daemon if kind == "run" and kw.get("detach", True))
    mounted1 = _rcs_mount(run1, tree)
    assert mounted1 is not None and mounted1.is_file()
    filtered_text = mounted1.read_text()
    assert "battery_simulator" not in filtered_text
    assert "\t:\n" in filtered_text
    assert "system_power_simulator start" in filtered_text
    assert _hook_values(run1, tree) == {}
    assert "PX4_PARAM_SIM_BAT_DRAIN" not in run1["environment"]
    daemon.clear()

    # Run 2 on the same retained store (clean=False) without a battery restores stock rcS and unlinks stale filtered rcS.
    _peer(tree, tmp_path, has_battery=False, clean=False).start()
    run2 = next(kw for kind, kw in daemon if kind == "run" and kw.get("detach", True))
    assert _rcs_mount(run2, tree) is None
    assert not mounted1.exists()
    assert _hook_values(run2, tree) == {}
    assert "PX4_PARAM_SIM_BAT_DRAIN" not in run2["environment"]
    daemon.clear()

    # Explicit SIM_BAT_DRAIN override keeps stock rcS so the user's explicit parameter governs battery_simulator.
    _peer(tree, tmp_path, has_battery=True, params=["SIM_BAT_DRAIN=120", "MPC_XY_VEL_MAX=5"]).start()
    overridden = next(kw for kind, kw in daemon if kind == "run" and kw.get("detach", True))
    assert _rcs_mount(overridden, tree) is None
    assert _hook_values(overridden, tree) == {"SIM_BAT_DRAIN": 120.0, "MPC_XY_VEL_MAX": 5.0}

    assert (Px4Fake(instance=0, has_battery=True).has_battery, Px4Fake(instance=0, has_battery=True).params) == (
        True,
        {},
    )
    assert Px4Fake(instance=0, has_battery=True, params=["SIM_BAT_DRAIN=90"]).params == {"SIM_BAT_DRAIN": "90"}
    assert Px4Fake(instance=0, has_battery=False).has_battery is False


def test_strip_battery_simulator_fails_closed_on_missing_or_unhandled_rcs(tmp_path):
    """``_strip_battery_simulator`` fails closed on missing ``rcS``, missing start line, or compound commands."""
    from nexus_uav._src.peers.px4_sitl.runner import _strip_battery_simulator

    with pytest.raises(RuntimeError, match="lacks"):
        _strip_battery_simulator(tmp_path / "missing_rcS")

    no_start = tmp_path / "no_start"
    no_start.write_text("#!/bin/sh\nsystem_power_simulator start\n")
    with pytest.raises(RuntimeError, match="no `battery_simulator start`"):
        _strip_battery_simulator(no_start)

    compound = tmp_path / "compound"
    compound.write_text("#!/bin/sh\nbattery_simulator start && echo done\n")
    with pytest.raises(RuntimeError, match="unhandled"):
        _strip_battery_simulator(compound)


@pytest.mark.xdist_group("px4_ports")
@pytest.mark.usefixtures("warp_cpu")
def test_build_from_launch_suppresses_battery_simulator_only_when_battery_schema_is_active(
    daemon, tree, tmp_path, monkeypatch
):
    """``Px4Sitl.from_usd`` mounts filtered ``rcS`` for active ``NexusBatteryAPI`` packs and leaves battery-less or
    deactivated-battery runs on stock ``rcS`` across a retained store.
    """
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    import nexus_uav._src.build.launch as L
    from nexus_uav._src.config import LaunchConfig
    from tests.usd import sensor_vehicle as sv

    _rcs_file(tree)
    monkeypatch.setenv("NEXUS_PX4_SITL_REF", str(tree))
    bat_prim = sv.prim(
        "Battery",
        "NexusBatteryAPI",
        "float nexus:capacity = 5.0\n"
        "float nexus:internalResistance = 0.03\n"
        "float2[] nexus:ocvCurve = [(0.0, 20.0), (1.0, 25.2)]\n",
        kind="Scope",
    )

    def _run_case(case: str, *, root: str = "", layer_text: str | None = None) -> bool:
        daemon.clear()
        folder = tmp_path / case
        folder.mkdir()
        veh = sv.vehicle(folder, root=root, px4=True)
        spec: dict = {"vehicle": veh, "scene": sv.SCENE, "runtime": {"device": "cpu"}}
        if layer_text is not None:
            layer_path = folder / "override.usda"
            layer_path.write_text(layer_text)
            spec["layer"] = str(layer_path)
        loop = L.build_from_launch(LaunchConfig.from_dict(spec), preroll_timeout=10.0)
        try:
            launch_kw = next(kw for kind, kw in daemon if kind == "run" and kw.get("detach", True))
            assert _hook_values(launch_kw, tree) == {}
            return _rcs_mount(launch_kw, tree) is not None
        finally:
            loop.close()

    assert _run_case("with_battery", root=bat_prim) is True
    # Later battery-less and deactivated-battery runs reuse the same store without suppressing battery_simulator.
    assert _run_case("no_battery") is False
    assert (
        _run_case(
            "deactivated_battery",
            root=bat_prim,
            layer_text='#usda 1.0\n\nover "vehicle"\n{\n    over "Battery" (\n        active = false\n    )\n    {\n    }\n}\n',
        )
        is False
    )


def test_build_surfaces_stdout_cause_and_stderr_when_docker_make_fails(monkeypatch, tree, tmp_path):
    """A failed Docker PX4 build raises ``ContainerError`` with Ninja's stdout cause alongside make's stderr."""
    from docker.errors import ContainerError

    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path / "cache"))

    removed: list[bool] = []

    class _FailingMake:
        def start(self):
            pass

        def wait(self, **kwargs):
            return {"StatusCode": 2}

        def logs(self, *, stdout: bool = True, stderr: bool = True, **kwargs):
            chunks = []
            if stdout:
                chunks.append(
                    b"FAILED: msg/topics_sources/uORBTopics.cpp\nModuleNotFoundError: No module named 'lark'\n"
                )
            if stderr:
                chunks.append(b"make: *** [Makefile:250: px4_sitl] Error 1\n")
            return b"".join(chunks)

        def remove(self, force: bool = False):
            removed.append(force)

    class _Images:
        def get(self, tag):
            return object()

    class _Containers:
        def create(self, image, **kwargs):
            return _FailingMake()

    class _Client:
        images = _Images()
        containers = _Containers()

    monkeypatch.setattr(containers, "client", lambda: _Client())

    with pytest.raises(ContainerError) as failed:
        build(tree, backend="docker")

    message = str(failed.value)
    assert (
        "FAILED: msg/topics_sources/uORBTopics.cpp" in message,
        "ModuleNotFoundError: No module named 'lark'" in message,
        "make: *** [Makefile:250: px4_sitl] Error 1" in message,
        removed,
    ) == (True, True, True, [True]), message


def test_docker_run_options_migrates_legacy_store_into_fs_when_not_clean_and_warns_on_fallback(
    daemon, tree, tmp_path, caplog
):
    """Docker ``run_options`` migrates legacy store files into ``fs/`` when ``clean=False`` and warns on fallback."""
    built = tree / "build/px4_sitl_default"
    built.mkdir(parents=True)
    boardconfig = built / "boardconfig"
    boardconfig.write_text('CONFIG_BOARD_ROOT_PATH="./fs"\n')
    store = tmp_path / "home/.cache/nexus/px4_sitl/store/astro_max/0"
    store.mkdir(parents=True)
    (store / "parameters.bson").write_bytes(b"legacy-p")
    (store / "dataman").write_bytes(b"legacy-m")
    (store / "px4-rc.params").write_text("#!/bin/sh\n")
    with caplog.at_level(logging.INFO, logger="nexus"):
        _peer(tree, tmp_path, clean=False).start()
    assert not (store / "parameters.bson").exists() and (store / "fs/parameters.bson").read_bytes() == b"legacy-p"
    assert not (store / "dataman").exists() and (store / "fs/dataman").read_bytes() == b"legacy-m"
    assert (store / "px4-rc.params").read_text() == "#!/bin/sh\n" and not (store / "fs/px4-rc.params").exists()
    assert any("parameters.bson" in r.getMessage() for r in caplog.records if r.levelno == logging.INFO)

    # Falling back to "." warns without moving files back; clean=True wipes the store and skips migration.
    boardconfig.write_text('CONFIG_BOARD_ROOT_PATH="."\n')
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="nexus"):
        _peer(tree, tmp_path, clean=False).start()
    assert not (store / "parameters.bson").exists() and (store / "fs/parameters.bson").read_bytes() == b"legacy-p"
    assert any("parameters.bson" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)

    boardconfig.write_text('CONFIG_BOARD_ROOT_PATH="./fs"\n')
    (store / "parameters.bson").write_bytes(b"stale")
    _peer(tree, tmp_path, clean=True).start()
    assert not (store / "parameters.bson").exists() and not (store / "fs/parameters.bson").exists()


def test_docker_build_mounts_persistent_ccache_honors_opt_out_and_uid_checks_without_changing_run_options(
    daemon, tree, tmp_path, monkeypatch, caplog
):
    """Docker ``build`` mounts a writable host ``ccache`` folder at ``/ccache`` and isolates untrusted or bad paths."""
    import stat as stat_mod

    from docker.errors import APIError

    from nexus_uav._src.peers.px4_sitl.runner import _container_kwargs, _dir_writable_by, prepare

    def _has_ccache(kw: dict) -> bool:
        return "CCACHE_DIR" in kw["environment"] or any(m["Target"] == "/ccache" for m in kw["mounts"])

    monkeypatch.delenv("NEXUS_PX4_CCACHE", raising=False)
    cache_dir = tmp_path / "home/.cache/nexus/px4_sitl/ccache"
    base_before = _container_kwargs(tree)
    _peer(tree, tmp_path).start()
    build_call = next(kw for kind, kw in daemon if kind == "create")
    launch_call = next(kw for kind, kw in daemon if kind == "run" and kw.get("detach", True))
    assert cache_dir.is_dir() and build_call["environment"] == {"HOME": "/tmp", "CCACHE_DIR": "/ccache"}
    assert Mount("/ccache", str(cache_dir), type="bind", read_only=False) in build_call["mounts"]
    assert not _has_ccache(launch_call) and _container_kwargs(tree) == base_before

    # NEXUS_PX4_CCACHE=0 skips ccache; log-selected replay pins stay isolated from shared ccache.
    opt_out_root = tmp_path / "opt_out_cache"
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(opt_out_root))
    monkeypatch.setenv("NEXUS_PX4_CCACHE", "0")
    daemon.clear()
    build(tree, backend="docker")
    assert not _has_ccache(next(kw for kind, kw in daemon if kind == "create"))
    assert not (opt_out_root / "px4_sitl/ccache").exists()

    monkeypatch.delenv("NEXUS_PX4_CCACHE", raising=False)
    log_pin = PeerPin(ref=str(tree), source="flight.ulg: ver_sw")
    for trigger in (lambda: prepare(log_pin, backend="docker"), lambda: _peer(tree, tmp_path, pin=log_pin).start()):
        daemon.clear()
        trigger()
        assert not _has_ccache(next(kw for kind, kw in daemon if kind == "create"))
    assert not (opt_out_root / "px4_sitl/ccache").exists()

    # Permission checks use container primary user and group IDs only (never host supplementary groups).
    supp_dir = tmp_path / "supp_ccache"
    supp_dir.mkdir()
    real_stat = pathlib.Path.stat

    class _SuppStat:
        st_uid, st_gid, st_mode = os.getuid() + 1001, os.getgid() + 2000, stat_mod.S_IFDIR | 0o770

    with monkeypatch.context() as mp:
        mp.setattr(pathlib.Path, "stat", lambda self, **kw: _SuppStat() if self == supp_dir else real_stat(self, **kw))
        mp.setattr(os, "access", lambda *_a: True)
        assert _dir_writable_by(supp_dir, os.getuid(), os.getgid()) is False

    # Unsearchable cache parents and user ID mismatches degrade to warnings without aborting Docker builds.
    unsearchable = tmp_path / "unsearchable_cache"
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(unsearchable))
    real_is_symlink = pathlib.Path.is_symlink

    def _deny_probe(self):
        if self == unsearchable / "px4_sitl/ccache":
            raise PermissionError("parent unsearchable")
        return real_is_symlink(self)

    with monkeypatch.context() as mp, caplog.at_level(logging.WARNING, logger="nexus"):
        mp.setattr(pathlib.Path, "is_symlink", _deny_probe)
        daemon.clear()
        caplog.clear()
        build(tree, backend="docker")
    assert not _has_ccache(next(kw for kind, kw in daemon if kind == "create"))
    assert any("ccache" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)

    mismatch_root = tmp_path / "mismatch_cache"
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(mismatch_root))
    with monkeypatch.context() as mp:
        _owned_by(mp, tree, 4242, 4343)
        daemon.clear()
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="nexus"):
            build(tree, backend="docker")
        assert not _has_ccache(next(kw for kind, kw in daemon if kind == "create"))
        assert not (mismatch_root / "px4_sitl/ccache").exists()
        assert any("ccache" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
        shared_ccache = mismatch_root / "px4_sitl/ccache"
        shared_ccache.mkdir(parents=True)
        shared_ccache.chmod(0o777)
        daemon.clear()
        build(tree, backend="docker")
        writable_call = next(kw for kind, kw in daemon if kind == "create")
        assert writable_call["environment"] == {"HOME": "/tmp", "CCACHE_DIR": "/ccache"}
        assert Mount("/ccache", str(shared_ccache), type="bind", read_only=False) in writable_call["mounts"]

    # Daemon bind rejections and nested /ccache permission errors retry cleanly without ccache; other errors propagate.
    from docker.errors import ContainerError

    retry_root = tmp_path / "retry_cache"
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(retry_root))
    retry_ccache, real_create = retry_root / "px4_sitl/ccache", containers.client().containers.create

    def _reject_ccache(image, **kwargs):
        if any(m["Target"] == "/ccache" for m in kwargs.get("mounts") or ()):
            raise APIError(f"bind source path does not exist: {retry_ccache}")
        return real_create(image, **kwargs)

    with monkeypatch.context() as mp, caplog.at_level(logging.WARNING, logger="nexus"):
        mp.setattr(containers.client().containers, "create", _reject_ccache)
        daemon.clear()
        caplog.clear()
        build(tree, backend="docker")
    assert len(daemon) == 1 and not _has_ccache(daemon[0][1])
    assert any("without persistent Docker ccache" in r.getMessage() for r in caplog.records)

    def _ccache_perm_container(image, **kwargs):
        if any(m["Target"] == "/ccache" for m in kwargs.get("mounts") or ()):
            raise ContainerError(
                object(),
                2,
                ["make", "px4_sitl"],
                image,
                b"ccache: error: Failed to create /ccache/tmp: Permission denied\n",
            )
        return real_create(image, **kwargs)

    with monkeypatch.context() as mp, caplog.at_level(logging.WARNING, logger="nexus"):
        mp.setattr(containers.client().containers, "create", _ccache_perm_container)
        daemon.clear()
        caplog.clear()
        build(tree, backend="docker")
    assert len(daemon) == 1 and not _has_ccache(daemon[0][1])
    assert any("without persistent Docker ccache" in r.getMessage() for r in caplog.records)

    with monkeypatch.context() as mp:
        mp.setattr(
            containers.client().containers,
            "create",
            lambda *_a, **_kw: (_ for _ in ()).throw(APIError(f"bind source path does not exist: {tree}")),
        )
        with pytest.raises(APIError, match=str(tree)):
            build(tree, backend="docker")

    with monkeypatch.context() as mp:
        mp.setattr(
            containers.client().containers,
            "create",
            lambda image, **_kw: (_ for _ in ()).throw(
                ContainerError(object(), 2, ["make", "px4_sitl"], image, b"g++: error: syntax error\n")
            ),
        )
        with pytest.raises(ContainerError, match="syntax error"):
            build(tree, backend="docker")


@pytest.mark.usefixtures("warp_cpu")
def test_public_replay_isolates_log_selected_commit_from_shared_ccache(daemon, tree, tmp_path, monkeypatch):
    """Public ``replay()`` isolates log-selected commits from shared ``ccache`` while keeping explicit ``px4=`` cached."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    import nexus_uav._src.api.sim as api
    from nexus_uav._src.peers import pins
    from nexus_uav._src.peers.px4_sitl import replay as replay_mod
    from nexus_uav._src.peers.px4_sitl.runner import _ISOLATED_BUILD_TREES
    from nexus_uav.px4 import replay as run_replay
    from tests.peers.px4_sitl import ulog_file
    from tests.usd import sensor_vehicle as sv

    cache_dir = tmp_path / "replay_cache"
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("NEXUS_PX4_CCACHE", raising=False)
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)
    sha = _fork(tmp_path, monkeypatch)
    ulog = ulog_file.write(tmp_path / "flight.ulg", info={"ver_sw": sha})
    vehicle = sv.vehicle(tmp_path, px4=True)
    monkeypatch.setattr(pins, "resolve", lambda name, layers=(): PeerPin(ref=f"example/px4@{sha}", source="pin.ref"))
    monkeypatch.setattr(api.Sim, "start", lambda self, *a, **kw: None)
    monkeypatch.setattr(replay_mod, "fly", lambda *a, **kw: None)

    daemon.clear()
    run_replay(ulog, vehicle, scene=sv.SCENE, device="cpu", peers={"xrce_agent": None})
    log_build = next(kw for kind, kw in daemon if kind == "create")
    assert log_build["environment"] == {"HOME": "/tmp"}
    assert not any(m["Target"] == "/ccache" for m in log_build["mounts"])
    assert not (cache_dir / "px4_sitl/ccache").exists() and not _ISOLATED_BUILD_TREES

    daemon.clear()
    run_replay(ulog, vehicle, scene=sv.SCENE, px4=str(tree), device="cpu", peers={"xrce_agent": None})
    trusted_build = next(kw for kind, kw in daemon if kind == "create")
    assert trusted_build["environment"] == {"HOME": "/tmp", "CCACHE_DIR": "/ccache"}
    assert Mount("/ccache", str(cache_dir / "px4_sitl/ccache"), type="bind", read_only=False) in trusted_build["mounts"]


def test_project_px4_pin_disables_shared_ccache_in_prepare_and_start_until_trusted(daemon, tree, tmp_path, monkeypatch):
    """Untrusted project catalog/preset PX4 pins skip shared host ``ccache`` in both ``prepare`` and ``start``."""
    from nexus_uav._src.config.catalog import CatalogSource
    from nexus_uav._src.peers import pins
    from nexus_uav._src.peers.px4_sitl import checkout
    from nexus_uav._src.peers.px4_sitl.runner import prepare

    cache_dir = tmp_path / "proj_ccache_root"
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("NEXUS_PX4_CCACHE", raising=False)
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)
    monkeypatch.delenv(pins.TRUST_PROJECT_PINS_ENV, raising=False)

    cat_file = tmp_path / "nexus.catalog.yaml"
    cat_file.write_text(f"pins:\n  px4_sitl: {tree}\n")
    project_src = CatalogSource(kind="project", name="project", path=cat_file)
    cat_pin = checkout.check(pins.resolve(checkout.NAME, [project_src]))
    preset_pin = checkout.check(
        pins.resolve(
            checkout.NAME,
            [],
            preset_pin=(str(tree), "preset custom (project)", "project", "project"),
        )
    )

    def _has_ccache(kw: dict) -> bool:
        return "CCACHE_DIR" in kw["environment"] or any(m["Target"] == "/ccache" for m in kw["mounts"])

    for idx, pin in enumerate((cat_pin, preset_pin)):
        assert pin.from_project is True

        # Untrusted project pin omits /ccache in prepare() and creates no shared ccache directory.
        daemon.clear()
        prepare(pin, backend="docker")
        prep_call = next(kw for kind, kw in daemon if kind == "create")
        assert not _has_ccache(prep_call)
        assert not (cache_dir / "px4_sitl/ccache").exists()

        # Untrusted project pin also omits /ccache in Px4Sitl.start().
        daemon.clear()
        peer = Px4Sitl(
            airframe="astro_max", pin=pin, instance=idx, log_dir=tmp_path / f"run_untrusted_{idx}", backend="docker"
        )
        peer.start()
        try:
            start_build = next(kw for kind, kw in daemon if kind == "create")
            assert not _has_ccache(start_build)
            assert not (cache_dir / "px4_sitl/ccache").exists()
        finally:
            peer.stop()

    # Once explicitly trusted with NEXUS_TRUST_PROJECT_PINS=1, both prepare() and start() mount /ccache.
    monkeypatch.setenv(pins.TRUST_PROJECT_PINS_ENV, "1")
    daemon.clear()
    prepare(preset_pin, backend="docker")
    trusted_prep = next(kw for kind, kw in daemon if kind == "create")
    assert trusted_prep["environment"] == {"HOME": "/tmp", "CCACHE_DIR": "/ccache"}
    assert Mount("/ccache", str(cache_dir / "px4_sitl/ccache"), type="bind", read_only=False) in trusted_prep["mounts"]

    daemon.clear()
    trusted_peer = Px4Sitl(
        airframe="astro_max", pin=cat_pin, instance=0, log_dir=tmp_path / "run_trusted", backend="docker"
    )
    trusted_peer.start()
    try:
        trusted_start = next(kw for kind, kw in daemon if kind == "create")
        assert trusted_start["environment"] == {"HOME": "/tmp", "CCACHE_DIR": "/ccache"}
        assert (
            Mount("/ccache", str(cache_dir / "px4_sitl/ccache"), type="bind", read_only=False)
            in trusted_start["mounts"]
        )
    finally:
        trusted_peer.stop()


def test_ptrace_opt_in_adds_debug_caps_only_to_runtime_container(daemon, tree, tmp_path, monkeypatch):
    """``NEXUS_PX4_PTRACE`` and ``ptrace=True`` add ``SYS_PTRACE`` and ``seccomp=unconfined`` only on runtime containers."""
    for env_val, flag, want in (
        *((v, None, False) for v in (None, "0", "false")),
        *((v, None, True) for v in ("1", "true", "yes", "TRUE")),
        ("1", False, False),
        (None, True, True),
    ):
        daemon.clear()
        monkeypatch.delenv("NEXUS_PX4_PTRACE", raising=False) if env_val is None else monkeypatch.setenv("NEXUS_PX4_PTRACE", env_val)  # fmt: skip
        _peer(tree, tmp_path, **({} if flag is None else {"ptrace": flag})).start()
        build_kw = next(kw for kind, kw in daemon if kind == "create")
        launch = next(kw for kind, kw in daemon if kind == "run" and kw.get("detach", True))
        assert "cap_add" not in build_kw and "security_opt" not in build_kw
        if want:
            assert launch["cap_add"] == ["SYS_PTRACE"] and launch["security_opt"] == ["seccomp=unconfined"]
        else:
            assert "cap_add" not in launch and "security_opt" not in launch


def test_docker_exec_command_and_public_px4_command(daemon, tree, tmp_path, monkeypatch):
    """Docker ``Px4Sitl.exec_command`` and ``px4_command`` bound Docker API calls, demux output, and enforce deadlines."""
    import socket
    import struct
    import threading
    import time
    import types

    import nexus_uav._src.peers.px4_sitl.runner as runner_mod
    from nexus_uav.px4 import px4_command

    def _frame(stream_type: int, payload: bytes) -> bytes:
        return struct.pack(">BxxxI", stream_type, len(payload)) + payload

    peer = _peer(tree, tmp_path, instance=2)
    with pytest.raises(RuntimeError, match="not running"):
        peer.exec_command("listener vehicle_local_position -n 1")
    peer.start()
    peer._container.id = "cid-px4"  # type: ignore[union-attr]
    calls: list[tuple[list[str], str | None]] = []
    started_execs: list[str] = []
    closed_clients: list[bool] = []
    mode: dict[str, object] = {"code": 0, "out": b"x: 1.0\n", "err": b"warn: benign\n", "stall": None}

    class _FakeExecApi:
        def __init__(self, timeout: float):
            self.timeout = timeout

        def exec_create(self, cid, cmd, *, stdout=True, stderr=True, workdir=None):
            assert cid == "cid-px4" and stdout and stderr
            calls.append((list(cmd), workdir))
            if mode["stall"] == "create":
                raise TimeoutError("exec_create stalled")
            return {"Id": f"exec-{len(calls)}"}

        def exec_start(self, exec_id, *, socket: bool = False):
            assert socket is True
            started_execs.append(exec_id)
            s_client, s_server = __import__("socket").socketpair()
            if mode["stall"] == "stream":
                mode["held_server"] = s_server
                return s_client
            payload = _frame(1, mode["out"]) + _frame(2, mode["err"])  # type: ignore[arg-type]
            s_server.sendall(payload)
            s_server.close()
            return s_client

        def exec_inspect(self, exec_id):
            return {"Running": False, "ExitCode": mode["code"]}

    class _FakeExecClient:
        def __init__(self, timeout: float):
            self.api = _FakeExecApi(timeout)

        def close(self):
            closed_clients.append(True)

    monkeypatch.setattr(containers, "_exec_client", _FakeExecClient)
    bin_dir, workdir = tree / "build/px4_sitl_default/bin", str(tree / "build/px4_sitl_default/rootfs/2")
    assert peer.exec_command("listener vehicle_local_position -n 1") == "x: 1.0\n"
    assert calls[-1][0][:4] == ["sh", "-c", containers._EXEC_DEADLINE_SH, "_"]
    assert calls[-1][0][5:] == [str(bin_dir / "px4-listener"), "--instance", "2", "vehicle_local_position", "-n", "1"]
    assert calls[-1][1] == workdir
    sim = types.SimpleNamespace(_orch=types.SimpleNamespace(peers=[peer]))
    assert px4_command(sim, ["px4-param", "show", "MPC_XY_VEL_MAX"], timeout=2.5) == "x: 1.0\n"
    assert calls[-1][0][5:] == [str(bin_dir / "px4-param"), "--instance", "2", "show", "MPC_XY_VEL_MAX"]
    for bad in ("", "   ", [], "px4-", "../sh", "/bin/sh", "a/b", "bad..name"):
        with pytest.raises(ValueError):
            peer.exec_command(bad)
    for bad_timeout in (0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="timeout"):
            peer.exec_command("ver all", timeout=bad_timeout)  # type: ignore[arg-type]
    mode.update(code=1, out=b"", err=b"ERROR [param] unknown parameter\n")
    with pytest.raises(RuntimeError, match=r"exit code 1.*unknown parameter"):
        peer.exec_command("param show NO_SUCH")
    mode.update(code=124, out=b"", err=b"")
    with pytest.raises(TimeoutError, match="timed out"):
        peer.exec_command("uorb top", timeout=0.5)
    # Stalled exec_create never calls exec_start and leaves zero extra threads behind.
    threads_before, starts_before = threading.active_count(), len(started_execs)
    mode["stall"] = "create"
    with pytest.raises(TimeoutError, match="timed out"):
        peer.exec_command("param set MPC_XY_VEL_MAX 5", timeout=0.05)
    assert len(started_execs) == starts_before and threading.active_count() == threads_before
    # Timeout wrapped during client initialization translates to TimeoutError too.
    with monkeypatch.context() as mp:

        class _WrappedTimeout(Exception):
            pass

        mp.setattr(
            containers,
            "_exec_client",
            lambda _t: (_ for _ in ()).throw(_WrappedTimeout(TimeoutError("api version timeout"))),
        )
        with pytest.raises(TimeoutError, match="timed out"):
            peer.exec_command("ver all", timeout=0.05)
    # Stalled exec stream socket closes cleanly on timeout with zero extra threads behind.
    monkeypatch.setattr(runner_mod, "_EXEC_DOCKER_GRACE_S", 0.05)
    mode["stall"] = "stream"
    with pytest.raises(TimeoutError, match="timed out"):
        peer.exec_command("listener vehicle_local_position", timeout=0.05)
    held = mode.pop("held_server")
    assert isinstance(held, socket.socket)
    held.close()
    assert threading.active_count() == threads_before and len(closed_clients) >= 4
    # Expired container-side deadline exits 124 without running the target command.
    marker = tmp_path / "should_not_exist"
    late = subprocess.run(
        ["sh", "-c", containers._EXEC_DEADLINE_SH, "_", f"{time.time() - 1.0:.6f}", "touch", str(marker)],
        check=False,
    )
    assert late.returncode == 124 and not marker.exists()
    with pytest.raises(RuntimeError, match="Sim context"):
        px4_command(types.SimpleNamespace(_orch=None), "ver all")
    with pytest.raises(RuntimeError, match="PX4 SITL"):
        px4_command(types.SimpleNamespace(_orch=types.SimpleNamespace(peers=[Px4Fake(instance=0)])), "ver all")


@pytest.mark.px4_sitl
@pytest.mark.xdist_group("px4_ports")
@pytest.mark.usefixtures("warp_cpu")
def test_px4_command_runs_real_applets_and_stops_timed_out_exec(tmp_path, monkeypatch):
    """Live SITL: ``px4_command`` queries real PX4 applets and kills timed-out commands with isolated cache."""
    import nexus_uav as nx
    from nexus_uav._src.peers.px4_sitl import checkout
    from nexus_uav.px4 import px4_command

    if (prepared := checkout.tree(fetch_missing=False)) is not None:
        monkeypatch.setenv("NEXUS_PX4_SITL_REF", str(prepared))
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path / "cache"))
    with nx.Sim("astro_max_base", scene="empty", device="cpu", clean=True, run_dir=tmp_path / "run") as sim:
        sim.start()
        assert "HW arch" in px4_command(sim, "ver all")
        assert "SYS_AUTOSTART" in px4_command(sim, ["param", "show", "SYS_AUTOSTART"])
        with pytest.raises(TimeoutError, match="timed out"):
            px4_command(sim, "uorb top", timeout=0.5)
        peer = next(p for p in sim._orch.peers if isinstance(p, Px4Sitl))
        if peer.backend == "docker":
            code, leftover = peer._container.exec_run(
                ["sh", "-c", "grep -al '[p]x4-uorb' /proc/[0-9]*/cmdline 2>/dev/null || true"]
            )  # type: ignore[union-attr]
            assert code == 0 and leftover.strip() == b""
        else:
            probe = subprocess.run(
                ["sh", "-c", f"ps -eo args | grep '[p]x4-uorb.*--instance {peer.instance}' || true"],
                capture_output=True,
                text=True,
                check=False,
            )
            assert probe.returncode == 0 and probe.stdout.strip() == ""
