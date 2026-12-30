"""The serial link the run owns between a declared peer and the PX4 Software In The Loop (SITL) peer: the
vehicle wires it on the declared peer's prim, the run makes it before any peer starts, hands each peer a path, and
closes it at the run's end. A vehicle that wires no such line flies PX4 on its User Datagram Protocol (UDP) links
alone.

The docker daemon and the network are the system boundaries: the stand-in daemon of the pin tests records any
container a run starts, and every fetch fails at once on a cut network. Real builds on the Warp CPU backend of
the fixture vehicle in ``tests/usd/sensor_vehicle.py``, with PX4 on its fake. Skipped without newton or pxr.
"""

import pytest

pytest.importorskip("newton")
pytest.importorskip("pxr")

import os
import threading
from typing import ClassVar

import nexus_uav._src.build.launch as L
from nexus_uav._src.config import LaunchConfig
from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
from tests.peers import test_pins as pins
from tests.usd import sensor_vehicle as sv

# PX4's ports are the machine's, so the tests that bind or dial them run on one worker, one at a time.
pytestmark = [pytest.mark.xdist_group("px4_ports"), pytest.mark.usefixtures("warp_cpu")]

# The stand-in docker daemon of the pin tests, with a home folder in the test's folder and the network cut.
daemon = pins.daemon


def _open_tty(path) -> bool:
    """Whether `path` names a device this process can open as a terminal, as a peer opens its end of a serial link."""
    if not path:
        return False
    try:
        fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    except OSError:
        return False
    try:
        return os.isatty(fd)
    finally:
        os.close(fd)


def _companion(*, autopilot: str | None = "px4_sitl", label: str = "Companion") -> type:
    """A stand-in class of a project's companion peer wiring its serial line ``autopilot`` to ``autopilot``."""

    class Companion(sv.radio()):
        ttys: ClassVar[list] = []

        def __init__(self, **run) -> None:
            super().__init__(label=label, autopilot=autopilot, **run)

        def peer_serial_links(self) -> dict[str, str]:
            return {"autopilot": self._autopilot} if self._autopilot else {}

        def start(self) -> None:
            type(self).ttys.append(_open_tty(self.path()))
            super().start()

        def path(self):
            return dict(self.run.get("serial") or {}).get("autopilot")

    return Companion


def _fake() -> type:
    """A fake PX4 peer class keeping serial paths handed via ``bind_run(ctx)`` and checking tty readiness on start."""

    class Fake(Px4Fake):
        handed: ClassVar[list] = []
        ttys: ClassVar[list] = []

        def bind_run(self, ctx):
            out = super().bind_run(ctx)
            type(self).handed.append(dict(ctx.serial))
            return out

        def start(self) -> None:
            type(self).ttys.append(_open_tty(self.serial.get("Companion")))
            super().start()

    return Fake


def _built(path: str, *, peers=(), during=lambda loop: None) -> dict:
    """Build the Pure Plant vehicle at `path` with explicit ``peers``, call `during` on the built run, and close it."""
    launch = LaunchConfig.from_dict({"vehicle": path, "scene": sv.SCENE, "runtime": {"device": "cpu"}})
    try:
        loop = L.build_from_launch(
            launch,
            preroll_timeout=10.0,
            extra_components=[sv.Controller()],
            peer_instances=peers,
        )
    except Exception as exc:
        return {"during": None, "error": exc}
    try:
        return {"during": during(loop), "error": None}
    finally:
        loop.close()


def _steps(ticks: int):
    """A `during` that steps the run `ticks` ticks and returns how many it ran."""

    def step(loop) -> int:
        n = 0
        while n < ticks and loop.step():
            n += 1
        return n

    return step


def _survivors(before: set) -> list:
    """The names of the threads alive now that weren't in `before`."""
    return [t.name for t in threading.enumerate() if t not in before and t.is_alive()]


def test_both_ends_of_the_serial_link_exist_before_either_peer_starts(daemon, tmp_path):
    """Both ends of the serial link exist before either peer starts."""
    companion, fake = _companion(), _fake()
    path = sv.vehicle(tmp_path)

    outcome = _built(path, peers=[fake(), companion()])

    assert (companion.ttys, fake.ttys) == ([True], [True]), (outcome["error"], companion.built, fake.handed)


def test_a_runs_end_closes_the_serial_link(daemon, tmp_path):
    """A run's end closes the serial link."""
    companion, fake = _companion(), _fake()
    path = sv.vehicle(tmp_path)
    before = set(threading.enumerate())

    outcome = _built(path, peers=[fake(), companion()])

    ends = [companion.built[0].get("serial", {}).get("autopilot") if companion.built else None]
    ends.append(fake.handed[0].get("Companion") if fake.handed else None)
    seen = ([bool(end) for end in ends], [_open_tty(end) for end in ends], _survivors(before))
    assert seen == ([True, True], [False, False], []), (outcome["error"], ends)


def test_a_vehicle_that_wires_no_serial_line_flies_px4_on_its_udp_links_alone(daemon, tmp_path):
    """A run that wires no serial line flies PX4 on its UDP links alone."""
    fake = _fake()
    path = sv.vehicle(tmp_path)

    outcome = _built(path, peers=[fake()], during=_steps(5))

    assert (fake.handed, outcome["during"]) == ([{}], 5), outcome["error"]


def test_a_serial_line_to_an_inactive_peer_fails_the_build_before_any_link_or_peer_exists(daemon, tmp_path):
    """A serial line targeting an inactive peer fails the build before any link or peer exists."""
    first = _companion(autopilot="px4_sitl", label="Companion")
    second = _companion(autopilot="no_such_peer", label="Second")
    fake = _fake()
    path = sv.vehicle(tmp_path)
    before = set(threading.enumerate())

    outcome = _built(path, peers=[fake(), first(), second()])

    error = str(outcome["error"])
    seen = (type(outcome["error"]), "Second" in error, "autopilot" in error, "no_such_peer" in error)
    assert seen == (ValueError, True, True, True), error
    assert (first.ttys, second.ttys, fake.handed, _survivors(before)) == ([], [], [], [])
