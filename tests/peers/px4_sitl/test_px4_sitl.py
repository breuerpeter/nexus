"""The PX4 Software In The Loop (SITL) peer: the container it starts, field by field, that the
runner clears a same-name leftover first, that a start removes a leftover of its instance whose
process has exited and fails while a live one holds it, that a missing tree names its fix, that the
container runs as the tree's owner, and that the peer's stop removes only what it started.
"""

import os
import pathlib
import subprocess

import pytest
from docker.errors import ImageNotFound, NotFound
from docker.types import Mount

import nexus_uav._src.peers.containers as containers
from nexus_uav._src.peers.pins import PeerPin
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
    calls = _Calls()

    class Images:
        def get(self, tag):
            if tag.startswith(f"{IMAGE}:"):
                return object()
            raise ImageNotFound(tag)

    class Containers:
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
def pty():
    """A pseudo-terminal of the test's own, as the run makes a serial link's end: the path of its slave, which this
    process owns, closed after the test.
    """
    master, slave = os.openpty()
    yield os.ttyname(slave)
    os.close(master)
    os.close(slave)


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


def _post(tree, tmp_path, instance: int = 0) -> pathlib.Path:
    """Build `tree`'s airframe file for `astro_max`, and return where a run on `instance` writes its `serial.post`."""
    airframes = tree / "build" / "px4_sitl_default" / "etc" / "init.d-posix" / "airframes"
    airframes.mkdir(parents=True)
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
    """A peer with a serial line mounts its end into the container as `/dev/serial/<prim>`, named for the prim that
    wires the line, and PX4 starts a MAVLink instance on it from its own `<airframe>.post` hook, a file of this run's
    mounted over the tree's copy.

    Given a peer whose end of the line from `Companion` is a pseudo-terminal of the test's, over a tree whose built
    startup folder holds the airframe `80000_none_astro_max`, when it starts, then the container binds that terminal
    at `/dev/serial/Companion` read-write, and the run's `serial.post` read-only at `80000_none_astro_max.post`
    beside the airframe.
    """
    airframes = tree / "build" / "px4_sitl_default" / "etc" / "init.d-posix" / "airframes"
    airframes.mkdir(parents=True)
    (airframes / "80000_none_astro_max").write_text("# the airframe\n")
    post = tmp_path / "home" / ".cache" / "nexus" / "px4_sitl" / "store" / "astro_max" / "0" / "serial.post"

    _peer(tree, tmp_path, serial={"Companion": pty}).start()

    launch = next(kw for kind, kw in daemon if kind == "run" and kw.get("detach", True))
    added = [m for m in launch["mounts"] if m["Source"] in (pty, str(post))]
    expected = [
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

    assert post.read_text().splitlines()[-1].endswith(" -f")


def test_start_starts_each_serial_line_in_the_mode_and_at_the_rate_of_px4s_own_parameters(daemon, tree, tmp_path, pty):
    """A flight controller starts its companion line in the mode and at the data rate its parameters state, so the
    peer starts each line as PX4's own serial startup does, and a vehicle sets the parameters to match its own.

    Given a peer with the serial lines `Companion` and `Radio`, when it starts, then the run's `serial.post` starts
    `/dev/serial/Companion` with `-m p:MAV_1_MODE -r p:MAV_1_RATE` and `/dev/serial/Radio` with
    `-m p:MAV_2_MODE -r p:MAV_2_RATE`, each at 3 Mbaud with file transfer.
    """
    post = _post(tree, tmp_path)

    _peer(tree, tmp_path, serial={"Companion": pty, "Radio": pty}).start()

    assert post.read_text().splitlines()[1:] == [
        "mavlink start -d /dev/serial/Companion -b 3000000 -m p:MAV_1_MODE -r p:MAV_1_RATE -x -f",
        "mavlink start -d /dev/serial/Radio -b 3000000 -m p:MAV_2_MODE -r p:MAV_2_RATE -x -f",
    ]


def test_a_third_serial_line_fails_the_peer_naming_the_lines(tree, tmp_path, pty):
    """PX4 has a mode and a rate parameter for two serial lines, so a third fails as the build makes the peer.

    Given the serial lines `A`, `B` and `C`, when the build makes the peer, then it raises a `ValueError` that names the
    three lines and `MAV_1 and MAV_2`.
    """
    with pytest.raises(ValueError, match=r"A, B, C.*MAV_1 and MAV_2"):
        _peer(tree, tmp_path, serial={"A": pty, "B": pty, "C": pty})


def test_a_peer_with_a_serial_line_stops_px4s_own_ground_station_link_before_it_starts_the_line(
    daemon, tree, tmp_path, pty
):
    """A flight controller behind a companion's line has no link of its own to a ground station, so PX4 stops the
    one its network startup starts, and the line's router is the one feed on port 14550.

    Given a peer on instance 3 with the serial line `Companion`, when it starts, then the first line of the run's
    `serial.post` is `mavlink stop -u 18573`, the port PX4 sends that link from, and no line stops another link.
    """
    post = _post(tree, tmp_path, instance=3)

    _peer(tree, tmp_path, instance=3, serial={"Companion": pty}).start()

    lines = post.read_text().splitlines()
    assert lines[0] == "mavlink stop -u 18573"
    assert [line for line in lines if "stop" in line] == lines[:1]


def test_a_peer_with_no_serial_line_leaves_px4s_ground_station_link_alone(daemon, tree, tmp_path):
    """With no companion, PX4's own link is the one path to a ground station, so the peer mounts no hook over it.

    Given a peer with no serial line, when it starts, then the run writes no `serial.post` and the container mounts
    nothing at `80000_none_astro_max.post`.
    """
    post = _post(tree, tmp_path)

    _peer(tree, tmp_path).start()

    launch = next(kw for kind, kw in daemon if kind == "run" and kw.get("detach", True))
    assert not post.exists()
    assert not [m for m in launch["mounts"] if m["Target"].endswith(".post")]


def test_start_makes_the_post_hooks_mount_point_so_docker_makes_no_root_file_in_the_tree(daemon, tree, tmp_path, pty):
    """The tree has no `<airframe>.post` of its own, and docker makes a missing mount point as root, so the start
    makes it first.

    Given a tree whose built startup folder holds `80000_none_astro_max` and no `.post` beside it, when a peer with a
    serial line starts, then `80000_none_astro_max.post` is there in the tree, empty and owned by this process.
    """
    airframes = tree / "build" / "px4_sitl_default" / "etc" / "init.d-posix" / "airframes"
    airframes.mkdir(parents=True)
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
    _owned_by(monkeypatch, tree, 4242, 4343)

    def refuse(path, uid, gid):
        raise PermissionError(1, "Operation not permitted", path)

    monkeypatch.setattr(os, "chown", refuse)

    with pytest.raises(RuntimeError) as e:
        _peer(tree, tmp_path, serial={"Companion": pty}).start()

    commands = [kw["command"] for kind, kw in daemon if kind == "run"]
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

    commands = [kw["command"] for kind, kw in daemon if kind == "run"]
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

    assert [kind for kind, _ in daemon if kind in ("remove", "run")] == ["run", "run"]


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
    """Inside the Kit container this process is root, so `os.getuid()` would build the bind-mounted
    host tree as uid 0 and leave its build/ folder root-owned. The tree's own owner is right in both places.
    """
    _owned_by(monkeypatch, tree, 4242, 4343)

    _peer(tree, tmp_path).start()

    assert {kw["user"] for kind, kw in daemon if kind == "run"} == {"4242:4343"}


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
