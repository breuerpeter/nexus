"""The public container peer: a project's own container peer subclasses it and starts, stops and reads alive
through it alone, and builds its image from a folder of its own through the public image builder.

The docker daemon is the system boundary: a stand-in daemon records each container the peer runs, each removal
and each image build, and gives each live container a console. The run tests build the fixture vehicle in
``tests/usd/sensor_vehicle.py`` on the Warp CPU backend through ``Sim``, with a stand-in controller that waits
where a row needs a run that waits on the peer. Skipped without newton or pxr.
"""

import threading
import time
from pathlib import Path
from typing import ClassVar

import pytest
from docker.errors import APIError, DockerException, ImageNotFound, NotFound
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import ReadTimeout
from urllib3.exceptions import ReadTimeoutError

import nexus_uav._src.peers.containers as containers
from nexus_uav import ContainerPeer, RunError, Sim, ensure_image
from nexus_uav._src.core.interfaces import Component, Stage

pytest.importorskip("newton")
pytest.importorskip("pxr")

from tests.usd import sensor_vehicle as sv

pytestmark = pytest.mark.usefixtures("warp_cpu")

CONSOLE = b"radio up\n"


class _Container:
    def __init__(self, daemon, name, labels=None):
        self._daemon = daemon
        self.name = name
        self.labels = dict(labels or {})
        self._exited = threading.Event()
        self._status = "running"

    @property
    def status(self) -> str:
        return self._status

    @status.setter
    def status(self, value: str) -> None:
        self._status = value
        if value not in ("created", "running"):
            self._exited.set()

    def reload(self):
        pass

    def wait(self, condition: str = "not-running", timeout: float | None = None):
        if self._exited.wait(timeout=timeout):
            return {"StatusCode": 0}
        raise TimeoutError("still running")

    def logs(self, stream=False, **kwargs):
        return iter([CONSOLE]) if stream else CONSOLE

    def remove(self, force=False):
        self.status = "removed"
        self._daemon.live.pop(self.name, None)
        self._daemon.removed.append(self.name)


class _Daemon:
    """Records every container run, every removal and every image build, and holds the live containers.

    No image exists until a build makes it. Each live container prints ``CONSOLE`` once.
    """

    def __init__(self):
        self.runs: list[dict] = []
        self.removed: list[str] = []
        self.builds: list[str] = []
        self.live: dict[str, _Container] = {}
        daemon = self

        class Images:
            def get(self, tag):
                if tag in daemon.builds:
                    return object()
                raise ImageNotFound(f"no image {tag}")

        class Api:
            def build(self, tag=None, **kwargs):
                daemon.builds.append(tag)
                yield {"stream": f"built {tag}\n"}

        class Containers:
            def run(self, image, **kwargs):
                daemon.runs.append({"image": image, **kwargs})
                container = _Container(daemon, kwargs.get("name"), kwargs.get("labels"))
                if container.name is not None:
                    daemon.live[container.name] = container
                return container

            def get(self, name):
                if name in daemon.live:
                    return daemon.live[name]
                raise NotFound(f"no container {name}")

        self.images = Images()
        self.api = Api()
        self.containers = Containers()

    def seed(self, name: str) -> _Container:
        """A live container called `name`, as a run killed without its teardown leaves one."""
        self.live[name] = _Container(self, name)
        return self.live[name]


@pytest.fixture
def daemon(monkeypatch, tmp_path):
    """The stand-in daemon, with the home folder in the test's folder."""
    d = _Daemon()
    monkeypatch.setattr(containers, "client", lambda: d)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return d


def _radio(image_dir: Path | None = None) -> type:
    """A project's container peer, `radio`, on the public container peer and nothing under `nexus_uav._src`.

    It runs the image `image_dir` builds, else a fixed one, with the command `radio --serve`. The class keeps
    each instance the build made in `made`. Each call makes a class of its own, for one run.
    """

    class Radio(ContainerPeer):
        name = "radio"
        clock = "stepped"
        made: ClassVar[list] = []

        def __init__(self, *, instance: int = 0, log_dir=None, **run):
            self._made = False
            if log_dir is not None:
                super().__init__(instance=instance, log_dir=log_dir)
                type(self).made.append(self)
                self._made = True

        def bind_run(self, ctx):
            super().__init__(instance=ctx.run_instance, log_dir=ctx.run_dir)
            if not self._made:
                type(self).made.append(self)
                self._made = True
            return self

        def run_options(self) -> dict:
            image = "example.invalid/radio:1" if image_dir is None else ensure_image(image_dir, "radio")
            return {"image": image, "command": ["radio", "--serve"]}

    return Radio


class _Waiting(sv.Controller):
    """A stand-in controller that never attaches: the run waits on its peer, and a dead peer fails the wait."""

    attached = False


def _console(path: Path, timeout: float = 5.0) -> str:
    """The text at `path` once the log pump has written the console, else what the file holds at the timeout."""
    end = time.monotonic() + timeout
    while time.monotonic() < end and not (path.exists() and path.read_bytes() == CONSOLE):
        time.sleep(0.01)
    return path.read_text() if path.exists() else ""


def _run(tmp_path: Path, radio: type, controller: type = sv.Controller) -> Sim:
    """A run of the Pure Plant fixture vehicle with explicit ``radio`` peer and stand-in controller."""
    vehicle = sv.vehicle(tmp_path)
    return Sim(
        vehicle,
        scene=sv.SCENE,
        device="cpu",
        components=[controller()],
        peers=[radio()],
        run_dir=tmp_path / "run",
    )


def test_a_projects_container_peer_subclasses_the_public_container_peer_and_starts_through_it_alone(daemon, tmp_path):
    """A project's container peer subclasses the public container peer and starts through it alone.

    Given a package whose peer class subclasses the public container peer, imports nothing under
    `nexus_uav._src`, states its image, command, name and label, and a `Registry` row for its schema, on the
    stand-in docker daemon, when a run that declares it builds, then the daemon ran the container under that
    name and label and the peer's console streams into `radio/console.log` in the run's folder.
    """
    radio = _radio()

    with _run(tmp_path, radio) as sim:
        sim.start(timeout=5.0)
        run = daemon.runs[0] if daemon.runs else {}
        console = _console(tmp_path / "run" / "radio" / "console.log")

    seen = (run.get("image"), run.get("command"), "radio" in str(run.get("name")), run.get("labels"), console)
    assert seen == ("example.invalid/radio:1", ["radio", "--serve"], True, {"nexus.peer": "radio"}, "radio up\n")


def test_a_projects_peer_stops_its_container_at_the_runs_end_and_a_second_stop_raises_nothing(daemon, tmp_path):
    """A project's peer stops its container at the run's end, and a second stop raises nothing.

    Given that peer on the stand-in daemon, when the run closes, then the daemon removed the container by
    name; when the peer stops again, nothing raises.
    """
    radio = _radio()

    with _run(tmp_path, radio) as sim:
        sim.start(timeout=5.0)
    removed_at_close = list(daemon.removed)
    again = [peer.stop() for peer in radio.made]

    names = [peer.container for peer in radio.made]
    assert (removed_at_close, again, daemon.removed) == (names, [None], names)


def test_a_projects_peer_reads_alive_from_the_daemon(daemon, tmp_path):
    """A project's peer watches container exit via the background watcher and fails the run when it exits.

    Given that peer, when its container runs, then `alive` is true and the real watcher is active; when the
    daemon reports it exited, then `alive` flips to false and the run fails naming the peer.
    """
    radio = _radio()

    with pytest.raises(RunError) as failed, _run(tmp_path, radio, controller=_Waiting) as sim:
        peer = radio.made[0]
        watching = peer._watcher is not None
        while_running = peer.alive()
        for container in daemon.live.values():
            container.status = "exited"
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and peer.alive():
            time.sleep(0.005)
        once_exited = peer.alive()
        sim.start(timeout=5.0)

    assert (watching, while_running, once_exited, "radio exited" in str(failed.value)) == (True, True, False, True)


def test_a_leftover_container_of_the_peers_name_clears_before_its_new_one_starts(daemon, tmp_path):
    """A leftover container of the peer's name clears before its new one starts.

    Given the stand-in daemon seeded with a container under the project peer's name, when a run starts the
    peer, then the daemon removed the leftover and ran the new container.
    """
    peer = _radio()(instance=3, log_dir=tmp_path)
    daemon.seed(peer.container)

    peer.start()
    try:
        assert (daemon.removed, [run.get("name") for run in daemon.runs]) == ([peer.container], [peer.container])
    finally:
        peer.stop()


def test_a_projects_image_builds_from_its_own_folder_once_per_machine_and_again_when_the_folder_changes(
    daemon, tmp_path
):
    """A project's image builds from its own folder once per machine and again when the folder changes.

    Given a project's peer that states a build folder, on the stand-in daemon lacking its image, when two runs
    start the peer, then the daemon built once; when a file in the folder changes and a third run starts, the
    daemon built again under a new tag.
    """
    image_dir = tmp_path / "image"
    image_dir.mkdir()
    (image_dir / "Dockerfile").write_text("FROM scratch\n")
    radio = _radio(image_dir)
    started = []
    try:
        for instance in (1, 2):
            peer = radio(instance=instance, log_dir=tmp_path)
            peer.start()
            started.append(peer)
        after_two = list(daemon.builds)
        (image_dir / "Dockerfile").write_text("FROM scratch\nLABEL changed=1\n")
        peer = radio(instance=3, log_dir=tmp_path)
        peer.start()
        started.append(peer)

        tags = daemon.builds
        assert (len(after_two), len(tags), len(set(tags)), all(t.startswith("radio:") for t in tags)) == (1, 2, 2, True)
    finally:
        for peer in started:
            peer.stop()


def test_a_projects_peer_start_with_no_reachable_daemon_fails_naming_the_daemons_address(monkeypatch, tmp_path):
    """A project's peer start with no reachable daemon fails naming the daemon's address.

    Given a daemon client that raises on ping, when the peer starts, then the run raises naming the daemon's
    address and no container ran.
    """
    import docker

    pinged: list[str] = []

    class Unreachable:
        def ping(self):
            pinged.append("ping")
            raise DockerException("no daemon")

    monkeypatch.setattr(docker, "from_env", lambda: Unreachable())
    monkeypatch.setattr(containers, "_client", None)  # no client this process reached earlier
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    radio = _radio()

    with pytest.raises(RunError) as failed, _run(tmp_path, radio) as sim:
        sim.start(timeout=5.0)

    message = str(failed.value)
    assert ("radio" in message, "unix:///var/run/docker.sock" in message, pinged) == (True, True, ["ping"])


def test_the_peer_label_holds_over_a_subclasss_own_labels(daemon, tmp_path):
    """The container carries `nexus.peer=<name>` whatever labels the subclass's run options add.

    Given a project's peer whose run options set `nexus.peer` to another value and a label of its own, when it
    starts, then the daemon ran the container with `nexus.peer=radio` and the peer's own label.
    """

    class Labelled(_radio()):
        def run_options(self) -> dict:
            return {**super().run_options(), "labels": {"nexus.peer": "other", "radio.band": "uhf"}}

    peer = Labelled(instance=1, log_dir=tmp_path)
    peer.start()
    try:
        assert daemon.runs[0].get("labels") == {"nexus.peer": "radio", "radio.band": "uhf"}
    finally:
        peer.stop()


def test_container_peer_watcher_tracks_exit_without_reload(tmp_path):
    """The peer duck-types `wait(condition=..., timeout=...)` so steady-state `alive()` avoids daemon round-trips
    and flips to `False` when `wait()` returns.
    """

    class _Watched:
        def __init__(self):
            self.status = "running"
            self.reloads = 0
            self.wait_calls: list[tuple[str | None, float | None]] = []
            self.gate = threading.Event()

        def wait(self, *, condition=None, timeout=None):
            self.wait_calls.append((condition, timeout))
            if self.gate.wait(timeout=timeout):
                return {"StatusCode": 1}
            raise ReadTimeout("still running")

        def reload(self):
            self.reloads += 1

    peer = _radio()(instance=0, log_dir=tmp_path)
    watched = _Watched()
    peer._container = watched
    peer._watch(watched)
    watcher = peer._watcher

    assert (peer.alive(), watched.reloads) == (True, 0)
    watched.gate.set()
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and peer.alive():
        time.sleep(0.005)
    watcher.thread.join(timeout=2.0)
    assert (
        peer.alive(),
        watched.reloads,
        bool(watched.wait_calls),
        all(cond == "not-running" and t is not None and t > 0 for cond, t in watched.wait_calls),
    ) == (False, 0, True, True)


def test_container_peer_stop_terminates_waiting_watcher_thread_cleanly(daemon, tmp_path, monkeypatch):
    """`stop()` terminates a watcher blocked in bounded `wait()` promptly without leaking sockets or threads."""
    monkeypatch.setattr(containers, "_WATCH_WAIT_TIMEOUT", 0.05)

    class _SlowWait:
        def __init__(self):
            self.status = "running"
            self.calls = 0
            self.timeouts: list[float | None] = []
            self.two_polls = threading.Event()

        def wait(self, *, condition=None, timeout=None):
            self.calls += 1
            self.timeouts.append(timeout)
            if self.calls >= 2:
                self.two_polls.set()
            time.sleep(timeout if timeout is not None else 5.0)
            raise ReadTimeout("read timed out")

        def reload(self):
            pass

    peer = _radio()(instance=0, log_dir=tmp_path)
    watched = _SlowWait()
    peer._container = watched
    peer._watch(watched)
    watcher = peer._watcher

    assert watched.two_polls.wait(timeout=2.0)
    assert peer.alive() is True
    assert all(t == pytest.approx(0.05) for t in watched.timeouts)

    t0 = time.monotonic()
    peer.stop()
    elapsed = time.monotonic() - t0

    assert (watcher.stop.is_set(), watcher.thread.is_alive(), peer.alive(), elapsed < 1.0) == (
        True,
        False,
        False,
        True,
    )


def test_container_peer_alive_stays_non_blocking_on_background_poll_after_wait_raises(daemon, tmp_path):
    """When `wait()` raises, recovery polling stays on the background watcher thread so `alive()` never calls
    `reload()` synchronously on the caller thread, detects exit and `NotFound`, and stops cleanly on `stop()`.
    """
    caller_tid = threading.get_ident()

    class _FailingWait:
        def __init__(self, *, vanish_after: int | None = None, transient_errors: int = 0):
            self.status = "running"
            self.reload_threads: list[int] = []
            self.wait_gate = threading.Event()
            self.reload_entered = threading.Event()
            self.reload_gate = threading.Event()
            self.reload_gate.set()
            self.vanish_after = vanish_after
            self.transient_errors = transient_errors

        def wait(self, **kwargs):
            self.wait_gate.wait(timeout=5.0)
            raise DockerException("socket closed")

        def reload(self):
            self.reload_threads.append(threading.get_ident())
            self.reload_entered.set()
            self.reload_gate.wait(timeout=5.0)
            if self.transient_errors > 0:
                self.transient_errors -= 1
                raise DockerException("daemon hiccup")
            if self.vanish_after is not None and len(self.reload_threads) >= self.vanish_after:
                raise NotFound("gone")

    # 1. Even while a slow reload() blocks on the background thread, alive() returns immediately on the caller
    # thread and never invokes reload() synchronously; once status flips to exited, background polling detects it.
    peer = _radio()(instance=0, log_dir=tmp_path)
    watched = _FailingWait(transient_errors=1)
    watched.reload_gate.clear()
    peer._container = watched
    peer._watch(watched)
    watched.wait_gate.set()
    assert watched.reload_entered.wait(timeout=2.0)

    t0 = time.monotonic()
    samples = [peer.alive() for _ in range(10)]
    elapsed = time.monotonic() - t0
    assert (all(samples), elapsed < 0.2, caller_tid in watched.reload_threads) == (True, True, False)

    watched.status = "exited"
    watched.reload_gate.set()
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and peer.alive():
        time.sleep(0.005)
    assert (peer.alive(), len(watched.reload_threads) >= 2, caller_tid in watched.reload_threads) == (
        False,
        True,
        False,
    )

    # 2. NotFound during background reload() also marks the peer exited without touching the caller thread.
    vanishing = _FailingWait(vanish_after=2)
    peer._container = vanishing
    peer._watch(vanishing)
    vanishing.wait_gate.set()
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and peer.alive():
        time.sleep(0.005)
    assert (peer.alive(), len(vanishing.reload_threads) >= 2, caller_tid in vanishing.reload_threads) == (
        False,
        True,
        False,
    )

    # 3. Stopping the peer signals the background watcher to stop polling and exits the watcher thread.
    running = _FailingWait()
    peer._container = running
    peer._watch(running)
    watcher = peer._watcher
    running.wait_gate.set()
    assert running.reload_entered.wait(timeout=2.0)
    peer.stop()
    assert (
        watcher.stop.is_set(),
        watcher.thread.is_alive(),
        peer.alive(),
        caller_tid in running.reload_threads,
    ) == (True, False, False, False)


def test_container_peer_fails_after_outage_timeout_and_survives_brief_hiccup(daemon, tmp_path, monkeypatch):
    """A brief daemon hiccup within `WATCH_ERROR_TIMEOUT` leaves a healthy peer alive; a persistent outage past
    `WATCH_ERROR_TIMEOUT` fails with a `monitoring lost:` error instead of falsely claiming the container exited.
    """
    monkeypatch.setattr(containers, "_WATCH_POLL_INITIAL", 0.01)
    monkeypatch.setattr(containers, "_WATCH_POLL_MAX", 0.02)

    class _FlakyDaemonContainer:
        def __init__(self, *, fail_count: int | None):
            self.status = "running"
            self.reloads = 0
            self.fail_count = fail_count
            self.recovered = threading.Event()

        def wait(self, **kwargs):
            raise DockerException("daemon socket broken")

        def reload(self):
            self.reloads += 1
            if self.fail_count is None or self.reloads <= self.fail_count:
                raise DockerException("daemon unreachable")
            self.recovered.set()

    # 1. Brief daemon restart (4 failed reloads over ~0.04 s, well under WATCH_ERROR_TIMEOUT) recovers cleanly.
    peer = _radio()(instance=0, log_dir=tmp_path)
    peer.WATCH_ERROR_TIMEOUT = 1.0
    hiccup = _FlakyDaemonContainer(fail_count=4)
    peer._container = hiccup
    peer._watch(hiccup)
    try:
        assert hiccup.recovered.wait(timeout=2.0)
        assert (peer.alive(), peer.errors(), hiccup.reloads >= 5) == (True, [], True)
    finally:
        peer.stop()

    # 2. Persistent daemon outage past WATCH_ERROR_TIMEOUT fails with "monitoring lost:" (not "exited").
    peer = _radio()(instance=1, log_dir=tmp_path)
    peer.WATCH_ERROR_TIMEOUT = 0.15
    broken = _FlakyDaemonContainer(fail_count=None)
    peer._container = broken
    peer._watch(broken)
    watcher = peer._watcher

    t0 = time.monotonic()
    deadline = t0 + 2.0
    while time.monotonic() < deadline and peer.alive():
        time.sleep(0.005)
    elapsed = time.monotonic() - t0
    watcher.thread.join(timeout=2.0)

    errors = peer.errors()
    assert (
        peer.alive(),
        elapsed >= 0.14,
        watcher.thread.is_alive(),
        peer.lost_reason == errors[0] if errors else False,
        len(errors) == 1
        and errors[0].startswith("monitoring lost:")
        and peer.container in errors[0]
        and "daemon unreachable" in errors[0],
    ) == (False, True, False, True, True), (elapsed, errors)

    # A loop running with that peer surfaces "monitoring lost for radio" and calls errors() once.
    error_calls = 0
    orig_errors = peer.errors

    def counted_errors():
        nonlocal error_calls
        error_calls += 1
        return orig_errors()

    peer.errors = counted_errors
    from nexus_uav._src.core.loop import Loop
    from nexus_uav._src.core.schema import SimTime

    class _Clock:
        dt = 0.004

        def now(self):
            return SimTime()

        def advance(self):
            return SimTime(4_000_000, 1)

        def throttle(self):
            pass

    class _Physics:
        def reset(self):
            return {}

        def stages(self):
            return [
                Stage("clear", "device", lambda tick: None),
                Stage("step", "device", lambda tick: None),
                Stage("state", "device", lambda tick: None),
            ]

    class _Ctrl(Component):
        def stages(self):
            return [Stage("exchange", "host", lambda tick: True)]

    loop = Loop(clock=_Clock(), physics=_Physics(), sensors=[], controllers=[_Ctrl()], peers=[peer], max_steps=1)
    with pytest.raises(RunError) as failed:
        loop.run()
    msg = str(failed.value)
    assert ("monitoring lost for radio" in msg, "radio exited" in msg, "daemon unreachable" in msg, error_calls) == (
        True,
        False,
        True,
        1,
    ), msg


def test_container_peer_stop_preserves_container_on_removal_error_for_retry(daemon, tmp_path, monkeypatch):
    """When `stop_container()` fails with a 500 error, `stop()` still stops and joins the watcher but preserves
    `self._container` so a second `stop()` retries container removal.
    """
    monkeypatch.setattr(containers, "_WATCH_WAIT_TIMEOUT", 0.05)

    peer = _radio()(instance=0, log_dir=tmp_path)
    peer.start()
    watcher = peer._watcher
    calls = 0
    orig_stop = containers.stop_container

    def flaky_stop(name, grace=None, **kw):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise APIError("daemon internal error")
        return orig_stop(name, grace=grace, **kw)

    monkeypatch.setattr(containers, "stop_container", flaky_stop)

    with pytest.raises(APIError, match="daemon internal error"):
        peer.stop()

    assert (
        calls,
        watcher.stop.is_set(),
        watcher.thread.is_alive(),
        peer._container is not None,
        peer.alive(),
    ) == (1, True, False, True, False)

    peer.stop()
    assert (calls, peer._container is None, peer.container in daemon.removed) == (2, True, True)


def test_container_peer_without_wait_uses_background_polling_and_non_blocking_alive(daemon, tmp_path, monkeypatch):
    """A container lacking `wait()` still starts the background polling watcher so `alive()` stays non-blocking."""
    monkeypatch.setattr(containers, "_WATCH_POLL_INITIAL", 0.01)
    monkeypatch.setattr(containers, "_WATCH_POLL_MAX", 0.02)
    caller_tid = threading.get_ident()

    class _NoWaitContainer:
        def __init__(self):
            self.status = "running"
            self.reload_threads: list[int] = []
            self.entered = threading.Event()
            self.gate = threading.Event()

        def reload(self):
            self.reload_threads.append(threading.get_ident())
            self.entered.set()
            self.gate.wait(timeout=5.0)

    peer = _radio()(instance=0, log_dir=tmp_path)
    container = _NoWaitContainer()
    peer._container = container
    peer._watch(container)
    try:
        assert peer._watcher is not None and container.entered.wait(timeout=2.0)
        t0 = time.monotonic()
        samples = [peer.alive() for _ in range(10)]
        elapsed = time.monotonic() - t0
        assert (all(samples), elapsed < 0.2, caller_tid in container.reload_threads) == (True, True, False)

        container.status = "exited"
        container.gate.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and peer.alive():
            time.sleep(0.005)
        assert (peer.alive(), caller_tid in container.reload_threads) == (False, False)
    finally:
        container.gate.set()
        peer.stop()


def test_container_peer_handles_connection_error_read_timeout_and_periodic_health_check(daemon, tmp_path, monkeypatch):
    """`ConnectionError(ReadTimeoutError)` stays on the `wait()` path and triggers periodic `reload()` health checks;
    if the daemon stops answering those health checks past `WATCH_ERROR_TIMEOUT`, monitoring fails cleanly.
    """
    monkeypatch.setattr(containers, "_WATCH_WAIT_TIMEOUT", 0.01)
    monkeypatch.setattr(containers, "_WATCH_POLL_INITIAL", 0.01)
    monkeypatch.setattr(containers, "_WATCH_POLL_MAX", 0.02)

    class _UnixSocketTimeoutContainer:
        def __init__(self):
            self.status = "running"
            self.reloads = 0
            self.fail_reloads = False
            self.two_health_checks = threading.Event()

        def wait(self, *, condition=None, timeout=None):
            time.sleep(timeout if timeout is not None else 0.01)
            raise RequestsConnectionError(ReadTimeoutError(None, "/wait", "Unix socket read timed out"))

        def reload(self):
            self.reloads += 1
            if self.reloads >= 2:
                self.two_health_checks.set()
            if self.fail_reloads:
                raise ReadTimeout("daemon wedged")

    peer = _radio()(instance=0, log_dir=tmp_path)
    peer.WATCH_HEALTH_INTERVAL = 0.03
    peer.WATCH_ERROR_TIMEOUT = 0.12
    watched = _UnixSocketTimeoutContainer()
    peer._container = watched
    peer._watch(watched)
    watcher = peer._watcher
    try:
        assert watched.two_health_checks.wait(timeout=2.0)
        assert (peer.alive(), watcher.degraded, watched.reloads >= 2) == (True, False, True)

        # Now wedge the daemon so periodic health checks fail and outage exceeds WATCH_ERROR_TIMEOUT.
        watched.fail_reloads = True
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and peer.alive():
            time.sleep(0.005)
        watcher.thread.join(timeout=2.0)
        errors = peer.errors()
        assert (
            peer.alive(),
            watcher.degraded,
            len(errors) == 1 and errors[0].startswith("monitoring lost:") and "daemon wedged" in errors[0],
        ) == (False, True, True), errors
    finally:
        peer.stop()


def test_container_peer_confirm_alive_is_conclusive_and_catches_delayed_wait(daemon, tmp_path, monkeypatch):
    """On the normal `wait()` path, `confirm_alive()` catches a terminal-tick crash with delayed `wait()` delivery,
    retries brief daemon errors within its deadline, and fails conclusively as monitoring lost if it can't confirm
    running by the deadline (even when `WATCH_ERROR_TIMEOUT` is much longer).
    """
    from nexus_uav._src.core.loop import Loop
    from nexus_uav._src.core.schema import SimTime

    monkeypatch.setattr(containers, "_WATCH_WAIT_TIMEOUT", 0.05)
    monkeypatch.setattr(containers, "_WATCH_POLL_INITIAL", 0.01)

    class _DelayedWaitContainer:
        def __init__(self, *, reload_gate: threading.Event | None = None, fail_once: bool = False):
            self.status = "running"
            self.reloads = 0
            self.reload_gate = reload_gate
            self.fail_once = fail_once

        def wait(self, *, condition=None, timeout=None):
            time.sleep(timeout if timeout is not None else 0.05)
            raise ReadTimeout("still running")

        def reload(self):
            self.reloads += 1
            if self.fail_once and self.reloads == 1:
                raise DockerException("brief daemon blip")
            if self.reload_gate is not None:
                self.reload_gate.wait(timeout=5.0)

    # 1. Delayed wait() delivery on final tick: confirm_alive() runs fresh reload() and Loop raises RunError.
    peer = _radio()(instance=0, log_dir=tmp_path)
    delayed = _DelayedWaitContainer()
    peer._container = delayed
    peer._watch(delayed)

    class _Clock:
        dt = 0.004

        def __init__(self):
            self._t = SimTime()

        def now(self):
            return self._t

        def advance(self):
            self._t = SimTime(self._t.time_ns + round(self.dt * 1e9), self._t.step_index + 1)
            return self._t

        def throttle(self):
            pass

    class _Physics:
        def reset(self):
            return {}

        def stages(self):
            return [
                Stage("clear", "device", lambda tick: None),
                Stage("step", "device", lambda tick: None),
                Stage("state", "device", lambda tick: None),
            ]

    class _CrashOnFinalTick(Component):
        def stages(self):
            def run_tick(tick):
                if tick.t.step_index == 1:
                    delayed.status = "exited"
                return True

            return [Stage("exchange", "host", run_tick)]

    loop = Loop(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_CrashOnFinalTick()],
        peers=[peer],
        max_steps=1,
    )
    with pytest.raises(RunError, match="radio exited mid-run"):
        loop.run()
    assert (delayed.reloads >= 1, peer.alive()) == (True, False)

    # 2. A brief daemon error that recovers within confirm_alive's deadline succeeds conclusively.
    blip_peer = _radio()(instance=1, log_dir=tmp_path)
    blip = _DelayedWaitContainer(fail_once=True)
    blip_peer._container = blip
    blip_peer._watch(blip)
    try:
        assert (blip_peer.confirm_alive(timeout=0.5), blip.reloads >= 2, blip_peer.errors()) == (True, True, [])
    finally:
        blip_peer.stop()

    # 3. Unconfirmed reload past confirm_alive's deadline fails conclusively even if WATCH_ERROR_TIMEOUT is 15 s.
    hung_gate = threading.Event()
    hung_peer = _radio()(instance=2, log_dir=tmp_path)
    hung_peer.WATCH_ERROR_TIMEOUT = 15.0
    hung = _DelayedWaitContainer(reload_gate=hung_gate)
    hung_peer._container = hung
    hung_peer._watch(hung)
    try:
        ok = hung_peer.confirm_alive(timeout=0.06)
        errors = hung_peer.errors()
        assert (ok, hung_peer.alive(), len(errors) == 1 and errors[0].startswith("monitoring lost:")) == (
            False,
            False,
            True,
        ), errors
    finally:
        hung_gate.set()
        hung_peer.stop()


def test_container_peer_stop_during_blocked_reload_does_not_hang(daemon, tmp_path, monkeypatch):
    """Calling `stop()` while the watcher blocks inside `reload()` returns within the bounded join timeout
    and stops further polling once the blocked call finishes.
    """
    monkeypatch.setattr(containers, "_WATCH_WAIT_TIMEOUT", 0.05)
    monkeypatch.setattr(containers, "_WATCH_POLL_INITIAL", 0.01)

    class _BlockedReload:
        def __init__(self):
            self.status = "running"
            self.reloads = 0
            self.entered = threading.Event()
            self.gate = threading.Event()

        def reload(self):
            self.reloads += 1
            self.entered.set()
            self.gate.wait(timeout=5.0)

    peer = _radio()(instance=0, log_dir=tmp_path)
    blocked = _BlockedReload()
    peer._container = blocked
    peer._watch(blocked)
    watcher = peer._watcher
    try:
        assert blocked.entered.wait(timeout=2.0)
        t0 = time.monotonic()
        peer.stop()
        elapsed = time.monotonic() - t0
        assert (watcher.stop.is_set(), peer.alive(), elapsed < 1.5) == (True, False, True)
    finally:
        blocked.gate.set()
    watcher.thread.join(timeout=2.0)
    assert (watcher.thread.is_alive(), blocked.reloads) == (False, 1)


@pytest.mark.parametrize("end_by", ["max_steps", "done"])
def test_container_peer_final_tick_crash_during_backoff_fails_run_via_confirm_alive(
    daemon, tmp_path, monkeypatch, end_by
):
    """A container crash during degraded watcher backoff on the final tick still fails the run with `RunError`
    rather than declaring clean completion.
    """
    from nexus_uav._src.core.loop import Loop
    from nexus_uav._src.core.schema import SimTime

    # Long backoff ensures background polling alone would not fire before the 1-tick run ends.
    monkeypatch.setattr(containers, "_WATCH_POLL_INITIAL", 5.0)
    monkeypatch.setattr(containers, "_WATCH_POLL_MAX", 5.0)

    class _DegradedContainer:
        def __init__(self):
            self.status = "running"
            self.reloads = 0
            self.first_reload_done = threading.Event()

        def wait(self, **kwargs):
            raise DockerException("wait stream closed")

        def reload(self):
            self.reloads += 1
            if self.reloads == 1:
                self.first_reload_done.set()

    peer = _radio()(instance=0, log_dir=tmp_path)
    degraded = _DegradedContainer()
    peer._container = degraded
    peer._watch(degraded)
    assert degraded.first_reload_done.wait(timeout=2.0)
    # Wait briefly until the watcher enters its 5 s backoff wait after poll 1.
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and peer._watcher.completed < 1:
        time.sleep(0.005)
    assert peer._watcher.degraded and peer.alive()

    class _Clock:
        dt = 0.004

        def __init__(self):
            self._t = SimTime()

        def now(self):
            return self._t

        def advance(self):
            self._t = SimTime(self._t.time_ns + round(self.dt * 1e9), self._t.step_index + 1)
            return self._t

        def throttle(self):
            pass

    class _Physics:
        def reset(self):
            return {}

        def stages(self):
            return [
                Stage("clear", "device", lambda tick: None),
                Stage("step", "device", lambda tick: None),
                Stage("state", "device", lambda tick: None),
            ]

    class _CrashOnFinalTick(Component):
        def stages(self):
            def run_tick(tick):
                if tick.t.step_index == 1:
                    degraded.status = "exited"
                    if end_by == "done":
                        tick.done = True
                return True

            return [Stage("exchange", "host", run_tick)]

    loop = Loop(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_CrashOnFinalTick()],
        peers=[peer],
        max_steps=1 if end_by == "max_steps" else 10,
    )

    t0 = time.monotonic()
    with pytest.raises(RunError, match="radio exited mid-run"):
        loop.run()
    elapsed = time.monotonic() - t0

    assert (degraded.reloads >= 2, elapsed < 1.5, peer.alive()) == (True, True, False)


def test_container_peer_skips_watcher_thread_when_container_lacks_wait_and_reload(daemon, tmp_path):
    """Lightweight stand-in containers lacking both `wait()` and `reload()` start no background watcher thread."""

    class _MinimalContainer:
        pass

    peer = _radio()(instance=0, log_dir=tmp_path)
    minimal = _MinimalContainer()
    peer._container = minimal
    peer._watch(minimal)

    assert (peer._watcher is None, peer.alive(), peer.confirm_alive()) == (True, True, True)
    peer.stop()
    assert (peer.alive(), peer.confirm_alive()) == (False, False)


def test_container_peer_alive_enforces_outage_timeout_when_reload_hangs(daemon, tmp_path):
    """When `reload()` hangs (as with a SIGSTOPped dockerd), `alive()` enforces `WATCH_ERROR_TIMEOUT` without
    waiting for the blocked SDK socket call to return.
    """

    class _HungReloadContainer:
        def __init__(self):
            self.status = "running"
            self.entered = threading.Event()
            self.release = threading.Event()

        def reload(self):
            self.entered.set()
            self.release.wait(timeout=5.0)

    peer = _radio()(instance=0, log_dir=tmp_path)
    peer.WATCH_ERROR_TIMEOUT = 0.08
    hung = _HungReloadContainer()
    peer._container = hung
    peer._watch(hung)
    try:
        assert hung.entered.wait(timeout=2.0)
        t0 = time.monotonic()
        deadline = t0 + 1.0
        while time.monotonic() < deadline and peer.alive():
            time.sleep(0.01)
        elapsed = time.monotonic() - t0
        assert (
            peer.alive(),
            elapsed < 0.5,
            peer.lost_reason is not None and "reload hung" in peer.lost_reason,
        ) == (False, True, True), (elapsed, peer.lost_reason)
    finally:
        hung.release.set()
        peer.stop()


def test_container_peer_late_confirm_exit_published_and_stale_watcher_cannot_overwrite_restart(
    daemon, tmp_path, monkeypatch
):
    """A late exit from a timed-out `confirm_alive()` still flips the peer dead, and a stale stopped watcher's
    late error can't overwrite a restarted peer's state.
    """
    monkeypatch.setattr(containers, "_WATCH_WAIT_TIMEOUT", 0.05)

    # 1. confirm_alive() times out while reload() is slow; when reload() finishes as exited, alive() flips False.
    class _SlowExitContainer:
        def __init__(self):
            self.status = "exited"
            self.entered = threading.Event()
            self.release = threading.Event()

        def wait(self, *, condition=None, timeout=None):
            time.sleep(timeout if timeout is not None else 0.05)
            raise ReadTimeout("still running")

        def reload(self):
            self.entered.set()
            self.release.wait(timeout=5.0)

    peer = _radio()(instance=0, log_dir=tmp_path)
    peer.WATCH_ERROR_TIMEOUT = 15.0
    slow_exit = _SlowExitContainer()
    peer._container = slow_exit
    peer._watch(slow_exit)
    try:
        # confirm_alive() fails conclusively when reload() exceeds its deadline; releasing reload() still marks
        # watcher.exited cleanly without discarding the late probe.
        assert peer.confirm_alive(timeout=0.03) is False
        assert slow_exit.entered.wait(timeout=2.0)
        slow_exit.release.set()
        assert (peer.alive(), peer.lost_reason is not None) == (False, True)
    finally:
        slow_exit.release.set()
        peer.stop()

    # 2. Old watcher blocked in reload() raises after _watch() starts a new container: new state stays untouched.
    class _OldFailingContainer:
        def __init__(self):
            self.status = "running"
            self.entered = threading.Event()
            self.release = threading.Event()

        def reload(self):
            self.entered.set()
            self.release.wait(timeout=5.0)
            raise DockerException("old daemon dead")

    class _FreshContainer:
        def __init__(self):
            self.status = "running"
            self.stop_gate = threading.Event()

        def wait(self, *, condition=None, timeout=None):
            if self.stop_gate.wait(timeout=timeout):
                return {"StatusCode": 0}
            raise ReadTimeout("still running")

        def reload(self):
            pass

    restarted = _radio()(instance=1, log_dir=tmp_path)
    restarted.WATCH_ERROR_TIMEOUT = 0.01
    old = _OldFailingContainer()
    restarted._container = old
    restarted._watch(old)
    old_watcher = restarted._watcher
    assert old.entered.wait(timeout=2.0)

    fresh = _FreshContainer()
    restarted._container = fresh
    restarted._watch(fresh)
    old.release.set()
    old_watcher.thread.join(timeout=2.0)
    try:
        assert (restarted.alive(), restarted.lost_reason, restarted.errors()) == (True, None, [])
    finally:
        fresh.stop_gate.set()
        restarted.stop()


def test_loop_confirms_peer_once_on_terminal_tick_without_duplicate_post_loop_check(daemon, tmp_path):
    """A completed `max_steps=1` run calls `confirm_alive()` once on the terminal tick and doesn't re-check on the
    final `step()` that returns `False`.
    """
    from nexus_uav._src.core.loop import Loop
    from nexus_uav._src.core.schema import SimTime

    class _Clock:
        dt = 0.004

        def __init__(self):
            self._t = SimTime()

        def now(self):
            return self._t

        def advance(self):
            self._t = SimTime(self._t.time_ns + round(self.dt * 1e9), self._t.step_index + 1)
            return self._t

        def throttle(self):
            pass

    class _Physics:
        def reset(self):
            return {}

        def stages(self):
            return [
                Stage("clear", "device", lambda tick: None),
                Stage("step", "device", lambda tick: None),
                Stage("state", "device", lambda tick: None),
            ]

    class _Ctrl(Component):
        def stages(self):
            return [Stage("exchange", "host", lambda tick: True)]

    class _CountedPeer:
        name = "counted"
        clock = "stepped"

        def __init__(self):
            self.confirm_calls = 0

        def start(self):
            pass

        def stop(self):
            pass

        def alive(self):
            return True

        def confirm_alive(self):
            self.confirm_calls += 1
            return True

    peer = _CountedPeer()
    loop = Loop(clock=_Clock(), physics=_Physics(), sensors=[], controllers=[_Ctrl()], peers=[peer], max_steps=1)

    assert (loop.step(), peer.confirm_calls) == (True, 1)
    assert (loop.step(), peer.confirm_calls) == (False, 1)


def test_container_peer_handles_raw_urllib3_read_timeout_error(daemon, tmp_path, monkeypatch):
    """Raw `urllib3.exceptions.ReadTimeoutError` from `wait()` is a normal wait timeout, not a watcher crash."""
    monkeypatch.setattr(containers, "_WATCH_WAIT_TIMEOUT", 0.01)

    class _RawUrllib3TimeoutContainer:
        def __init__(self):
            self.status = "running"
            self.calls = 0
            self.two_timeouts = threading.Event()

        def wait(self, *, condition=None, timeout=None):
            self.calls += 1
            if self.calls >= 2:
                self.two_timeouts.set()
            time.sleep(timeout if timeout is not None else 0.01)
            raise ReadTimeoutError(None, "/wait", "raw urllib3 read timeout")

        def reload(self):
            pass

    peer = _radio()(instance=0, log_dir=tmp_path)
    watched = _RawUrllib3TimeoutContainer()
    peer._container = watched
    peer._watch(watched)
    try:
        assert watched.two_timeouts.wait(timeout=2.0)
        assert (peer.alive(), peer._watcher.degraded, peer._watcher.thread.is_alive(), peer.lost_reason) == (
            True,
            False,
            True,
            None,
        )
    finally:
        peer.stop()


def test_container_peer_watcher_crash_and_dead_thread_publish_monitoring_lost(daemon, tmp_path):
    """An unexpected exception inside the watcher thread publishes `lost_reason` immediately, and `alive()` also
    catches a watcher thread that died without setting `exited`.
    """

    class _CrashingWait:
        status = "running"

        def wait(self, **kwargs):
            raise ValueError("unexpected SDK bug")

        def reload(self):
            pass

    peer = _radio()(instance=0, log_dir=tmp_path)
    peer._container = _CrashingWait()
    peer._watch(peer._container)
    watcher = peer._watcher
    watcher.thread.join(timeout=2.0)
    assert (
        peer.alive(),
        peer.lost_reason is not None and "watcher crashed" in peer.lost_reason and "ValueError" in peer.lost_reason,
    ) == (False, True), peer.lost_reason

    # Even if a watcher thread exits without setting exited, alive() catches it and marks monitoring lost.
    peer2 = _radio()(instance=1, log_dir=tmp_path)
    peer2._container = object()
    dead_watcher = containers._ContainerWatch()
    t = threading.Thread(target=lambda: None, daemon=True)
    t.start()
    t.join(timeout=2.0)
    dead_watcher.thread = t
    peer2._watcher = dead_watcher
    assert (
        peer2.alive(),
        peer2.lost_reason is not None and "watcher thread exited unexpectedly" in peer2.lost_reason,
    ) == (False, True), peer2.lost_reason


def test_container_peer_auto_remove_exit_triggers_not_found(daemon, tmp_path):
    """An `auto_remove=True` container whose exit removes it raises `NotFound`, flipping `alive()` to `False`
    with `lost_reason is None` and an idempotent `stop()`.
    """

    class _AutoRemoveContainer:
        def __init__(self):
            self.gate = threading.Event()

        def wait(self, *, condition=None, timeout=None):
            if self.gate.wait(timeout=timeout):
                raise NotFound("auto-removed on exit")
            raise ReadTimeout("still running")

        def reload(self):
            raise NotFound("auto-removed on exit")

    peer = _radio()(instance=0, log_dir=tmp_path)
    c = _AutoRemoveContainer()
    peer._container = c
    peer._watch(c)
    assert peer.alive() is True
    c.gate.set()
    peer._watcher.thread.join(timeout=2.0)
    assert (peer.alive(), peer.lost_reason) == (False, None)
    peer.stop()  # idempotent even though the container already vanished


def test_sim_step_delivers_run_error_within_bound_when_daemon_hangs_on_stop(daemon, tmp_path):
    """When a frozen Docker daemon hangs both `reload()` and `containers.get()` / `remove()`, `Sim.step()` still
    delivers `RunError` within `WATCH_ERROR_TIMEOUT + STOP_TIMEOUT` rather than hanging forever.
    """
    freeze = threading.Event()
    release = threading.Event()

    class _FreezableContainer:
        status = "running"

        def logs(self, stream=False, **kwargs):
            return iter(()) if stream else b""

        def reload(self):
            if freeze.is_set():
                release.wait(timeout=10.0)

        def remove(self, force=False):
            if freeze.is_set():
                release.wait(timeout=10.0)

    def run_freezable(image, **kwargs):
        return _FreezableContainer()

    def get_freezable(name):
        if freeze.is_set():
            release.wait(timeout=10.0)
        raise NotFound(name)

    daemon.containers.run = run_freezable
    daemon.containers.get = get_freezable

    class _FrozenRadio(_radio()):
        WATCH_ERROR_TIMEOUT = 0.08
        STOP_TIMEOUT = 0.12

    try:
        with _run(tmp_path, _FrozenRadio) as sim:
            sim.start(timeout=5.0)
            freeze.set()
            t0 = time.monotonic()
            with pytest.raises(RunError, match="monitoring lost for radio mid-run"):
                deadline = t0 + 2.0
                while time.monotonic() < deadline:
                    sim.step()
                    time.sleep(0.01)
            elapsed = time.monotonic() - t0
    finally:
        release.set()

    assert elapsed < 1.0, f"Sim.step() + teardown took {elapsed:.2f}s"


def test_retry_stop_after_timeout_targets_original_container_not_reused_name(daemon, tmp_path):
    """Retrying `stop()` after a timeout removes only the original container handle, never a newer container
    that reused the same instance name.
    """
    removed_ids: list[str] = []
    first_release = threading.Event()
    first_removed = threading.Event()
    created: list[object] = []
    live_by_name: dict[str, object] = {}

    class _IdContainer:
        def __init__(self, cid: str, name: str, *, slow: bool = False):
            self.id = cid
            self.name = name
            self.status = "running"
            self._slow = slow

        def logs(self, stream=False, **kwargs):
            return iter(()) if stream else b""

        def reload(self):
            pass

        def wait(self, condition: str = "not-running", timeout: float | None = None):
            time.sleep(min(timeout or 0.05, 0.05))
            raise TimeoutError("still running")

        def remove(self, force=False):
            if self._slow:
                first_release.wait(timeout=5.0)
            self.status = "removed"
            if live_by_name.get(self.name) is self:
                live_by_name.pop(self.name, None)
            removed_ids.append(self.id)
            if self._slow:
                first_removed.set()

    def run_id(image, **kwargs):
        cid = f"cid-{len(created) + 1}"
        c = _IdContainer(cid, kwargs["name"], slow=(len(created) == 0))
        created.append(c)
        live_by_name[kwargs["name"]] = c
        return c

    def get_by_name(name):
        if name in live_by_name:
            return live_by_name[name]
        raise NotFound(name)

    daemon.containers.run = run_id
    daemon.containers.get = get_by_name

    class _FastTimeoutRadio(_radio()):
        STOP_TIMEOUT = 0.05

    peer_a = _FastTimeoutRadio(instance=0, log_dir=tmp_path / "a")
    peer_b = _FastTimeoutRadio(instance=0, log_dir=tmp_path / "b")
    peer_a.start()
    try:
        with pytest.raises(TimeoutError):
            peer_a.stop()
        # Original remove finishes in background, then a new run starts under the same reusable name.
        first_release.set()
        assert first_removed.wait(timeout=5.0)
        peer_b.start()
        removed_ids.clear()
        # Retrying peer_a.stop() targets cid-1 only (not live_by_name[name] == cid-2) and leaves cid-2 running.
        peer_a.stop()
        assert created[1].status == "running"
        assert removed_ids == ["cid-1"]
    finally:
        first_release.set()
        peer_b.stop()


def test_confirm_alive_wakes_on_wait_exit_and_preserves_clean_exit_without_lost_reason(daemon, tmp_path):
    """If background `wait()` reports an exit while `confirm_alive()` has a slow `reload()` in flight,
    `confirm_alive()` wakes promptly, returns `False`, and doesn't overwrite the exit with `lost_reason`.
    """
    reload_started = threading.Event()
    reload_release = threading.Event()
    exit_now = threading.Event()

    class _RaceContainer:
        status = "running"

        def logs(self, stream=False, **kwargs):
            return iter(()) if stream else b""

        def reload(self):
            reload_started.set()
            reload_release.wait(timeout=5.0)

        def wait(self, condition: str = "not-running", timeout: float | None = None):
            if exit_now.wait(timeout=timeout):
                self.status = "exited"
                return {"StatusCode": 1}
            raise TimeoutError("still running")

        def remove(self, force=False):
            pass

    daemon.containers.run = lambda image, **kwargs: _RaceContainer()

    peer = _radio()(instance=0, log_dir=tmp_path)
    peer.start()
    try:
        result: list[bool] = []

        def run_confirm():
            result.append(peer.confirm_alive(timeout=1.0))

        t0 = time.monotonic()
        t = threading.Thread(target=run_confirm, daemon=True)
        t.start()
        assert reload_started.wait(timeout=2.0)
        exit_now.set()
        t.join(timeout=0.5)
        elapsed = time.monotonic() - t0
        assert (t.is_alive(), result, peer.lost_reason, elapsed < 0.5) == (False, [False], None, True)
    finally:
        reload_release.set()
        peer.stop()


@pytest.mark.px4_sitl
def test_real_docker_container_kill_mid_run_detected_within_two_seconds(tmp_path, monkeypatch):
    """Against the real Docker daemon, killing a `ContainerPeer`'s container mid-run flips `alive()` to `False`
    within 2 s and fails a `Loop` run with `exited mid-run`.
    """
    from nexus_uav._src.core.loop import Loop
    from nexus_uav._src.core.schema import SimTime

    monkeypatch.setattr(containers, "_client", None)
    try:
        docker_client = containers.client()
    except RuntimeError as exc:
        pytest.skip(f"Docker daemon unavailable: {exc}")

    # Prefer an already-local small Linux image so the test needs no network pull.
    image = None
    preferred = ("busybox:", "alpine:", "ubuntu:", "debian:", "nexus-px4-sitl:")
    for prefix in preferred:
        for img in docker_client.images.list():
            match = next((tag for tag in img.tags if tag.startswith(prefix)), None)
            if match:
                image = match
                break
        if image:
            break
    if image is None:
        try:
            docker_client.images.pull("busybox:latest")
            image = "busybox:latest"
        except Exception as exc:
            pytest.skip(f"no suitable Docker image available locally or via pull: {exc}")

    class _Sleeper(ContainerPeer):
        name = "sleeper"
        clock = "stepped"

        def run_options(self) -> dict:
            return {"image": image, "entrypoint": [], "command": ["sleep", "60"]}

    peer = _Sleeper(instance=0, log_dir=tmp_path)
    peer.start()
    try:
        assert (peer.alive(), peer.confirm_alive(), peer._watcher is not None) == (True, True, True)
        docker_client.containers.get(peer.container).kill()
        t0 = time.monotonic()
        deadline = t0 + 2.0
        while time.monotonic() < deadline and peer.alive():
            time.sleep(0.01)
        took = time.monotonic() - t0
        assert (peer.alive(), peer.lost_reason, took < 2.0) == (False, None, True), (peer.lost_reason, took)

        class _Clock:
            dt = 0.004

            def now(self):
                return SimTime()

            def advance(self):
                return SimTime(4_000_000, 1)

            def throttle(self):
                pass

        class _Physics:
            def reset(self):
                return {}

            def stages(self):
                return [
                    Stage("clear", "device", lambda tick: None),
                    Stage("step", "device", lambda tick: None),
                    Stage("state", "device", lambda tick: None),
                ]

        class _Ctrl(Component):
            def stages(self):
                return [Stage("exchange", "host", lambda tick: True)]

        loop = Loop(clock=_Clock(), physics=_Physics(), sensors=[], controllers=[_Ctrl()], peers=[peer], max_steps=1)
        with pytest.raises(RunError, match="sleeper exited mid-run"):
            loop.run()
    finally:
        peer.stop()
