"""A short recorded flight of a one-body vehicle on the Warp CPU backend, for the recording tests.

:func:`build` wires the run: the loop on real Newton physics, a Logger that writes an ``.rrd``,
and a Recorder whose staging buffer holds ``staging`` rows, so a test crosses a drain in a few ticks. A
stand-in controller commands nothing, so the body falls under gravity alone. :func:`rows` and
:func:`times` read one entity of a written ``.rrd`` through Rerun's reader.

Run as a script, ``python _flight.py <dir> <mode>``, it flies with no step cap in ``<dir>``, prints
``ready`` after 50 ticks, and steps on until a signal ends it, so a test sends it one and reads
what the ``.rrd`` kept. On a Ctrl-C it prints ``history <n>``, the rows the base body's history holds,
once the run has torn down. The ``staged`` mode gives the Recorder a staging buffer of 8 rows, and the
``run`` mode leaves the loop its own. In the ``slow-write`` mode the first write Rerun makes after
``ready`` takes two seconds and prints ``writing`` first, so a test can land a second Ctrl-C inside it.
"""

from __future__ import annotations

import os
import select
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path

from nexus_uav._src.core.interfaces import Component

DT = 0.004  # 250 Hz control ticks
READY_TICKS = 50  # the ticks the script flies before it prints ready
# The base body's recorded position series, one child of its history's key, and its pose.
POSITION = "/sim/vehicle/body/body/position"
POSE = "/sim/vehicle/body"


def author_usd(path: str) -> None:
    """Write a one-body vehicle, a box collider with a mass, to ``path``."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    body = UsdGeom.Cube.Define(stage, "/Vehicle/body")
    body.GetSizeAttr().Set(0.2)
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    UsdPhysics.CollisionAPI.Apply(body.GetPrim())
    UsdPhysics.MassAPI.Apply(body.GetPrim()).GetMassAttr().Set(1.5)
    stage.GetRootLayer().Save()


class Actuator(Component):
    """Writes no forces: the body flies under gravity alone."""

    def stages(self):
        from nexus_uav._src.core.interfaces import Stage

        return [Stage("forces", "device", lambda tick: None)]


class Controller(Component):
    """One device stage that commands nothing. ``act`` runs each tick, so a test can make it raise."""

    def __init__(self, act=None):
        self._act = act or (lambda tick: None)

    def connect(self, links) -> None:
        pass

    def stages(self):
        from nexus_uav._src.core.interfaces import Stage

        return [Stage("act", "device", self._act)]

    def close(self) -> None:
        pass


def build(
    tmp,
    *,
    staging: int | None = 8,
    max_steps: int | None = None,
    controller=None,
    peers=(),
    usd: str | None = None,
):
    """Build the run in ``tmp`` and return it with the path of its ``.rrd``.

    ``staging`` is the rows the Recorder's staging buffer holds; ``None`` leaves the loop its own
    Recorder. ``controller`` replaces the stand-in, ``peers`` are the peers the loop stops, and ``usd`` a
    vehicle in place of the one-body one.
    """
    import newton

    from nexus_uav._src.core.clock import Clock
    from nexus_uav._src.core.loop import Loop
    from nexus_uav._src.logging import RerunRecordingSink
    from nexus_uav._src.physics.physics import NewtonPhysics
    from nexus_uav._src.physics.vehicle import VehicleUsd
    from nexus_uav._src.recording import Recorder

    if usd is None:
        usd = str(Path(tmp) / "mini.usda")
        author_usd(usd)
    cfg = {"physics": {"dt": DT, "solver": "semi_implicit", "contacts": False, "spawn": {"pos": [0.0, 0.0, 5.0]}}}
    rrd = str(Path(tmp) / "flight.rrd")
    mb = newton.ModelBuilder()
    VehicleUsd({"usd_path": usd}).build(mb)
    model = mb.finalize()
    recorder = {} if staging is None else {"recorder": Recorder(staging=staging)}
    orch = Loop(
        clock=Clock(DT),
        physics=NewtonPhysics(model=model, cfg=cfg),
        actuators=[Actuator()],
        sensors=[],
        controllers=[controller or Controller()],
        sink=RerunRecordingSink(model, serve=False, record_to_rrd=rrd),
        peers=list(peers),
        max_steps=max_steps,
        **recorder,
    )
    return orch, rrd


_RRD_FOURCC = b"RRF2"
_RRD_FOOTER_MAGIC = b"RRF2FOOT"
_RRD_HEADER_SIZE = 12
_RRD_FOOTER_SIZE = 32
_RRD_FRAME_HEADER = struct.Struct("<QQ")  # (kind, payload length)
_RRD_DATA_KINDS = frozenset((1, 2, 3))  # 1: store info, 2: arrow chunk, 3: blueprint command
_RRD_MESSAGE_KINDS = _RRD_DATA_KINDS | {0}  # plus 0: end
_RRD_MAX_PAYLOAD = 16 * 1024 * 1024 * 1024  # per-message byte cap in Rerun's framing
_RRD_KIND_PADDING = b"\x00" * 7  # upper seven zero bytes of every valid little-endian kind


def _is_valid_partial_header(tail: bytes) -> bool:
    """Return True if ``tail`` is a valid prefix of a 16-byte message header."""
    kind, min_len = _RRD_FRAME_HEADER.unpack(tail.ljust(_RRD_FRAME_HEADER.size, b"\x00"))
    return kind in _RRD_MESSAGE_KINDS and min_len <= _RRD_MAX_PAYLOAD


def _has_later_frames(data: bytes, start: int) -> bool:
    """Return True if ``data[start:]`` holds intact later frames, proving the overlong frame is mid-file."""
    size = len(data)
    search = start + 1
    while search <= size - (_RRD_FRAME_HEADER.size - 1):
        idx = data.find(_RRD_KIND_PADDING, search)
        if idx == -1 or idx + (_RRD_FRAME_HEADER.size - 1) > size:
            break
        cand = idx - 1
        search = idx + 1
        if data[cand] not in _RRD_DATA_KINDS:
            continue
        pos = cand
        complete = 0
        while pos + _RRD_FRAME_HEADER.size <= size:
            kind, length = _RRD_FRAME_HEADER.unpack_from(data, pos)
            if kind not in _RRD_MESSAGE_KINDS or length == 0 or length > _RRD_MAX_PAYLOAD:
                break
            nxt = pos + _RRD_FRAME_HEADER.size + length
            if nxt > size:
                if complete >= 1:
                    return True
                break
            complete += 1
            if kind == 0:
                if complete >= 2:
                    return True
                break
            pos = nxt
            if pos == size:
                return True
        else:
            if complete >= 1 and _is_valid_partial_header(data[pos:]):
                return True
    return False


def _whole_frame_end(data: bytes) -> int | None:
    """Return the offset of the last complete frame if ``data`` ends mid-frame, else ``None``.

    Walks the 12-byte stream header and each 16-byte message header without decoding payloads.
    Returns ``None`` when the file is already complete, ends with a stream footer, has an invalid
    header before the cut, or still holds intact later frames after an overlong length, so Rerun's
    reader reports detectable corruption unchanged.
    """
    if len(data) < _RRD_HEADER_SIZE or data[:4] != _RRD_FOURCC:
        return None
    compression, serializer, reserved0, reserved1 = data[8:12]
    if compression not in (0, 1) or serializer != 2 or reserved0 != 0 or reserved1 != 0:
        return None
    if len(data) >= _RRD_HEADER_SIZE + _RRD_FOOTER_SIZE and data[-12:-4] == _RRD_FOOTER_MAGIC:
        return None

    pos = _RRD_HEADER_SIZE
    size = len(data)
    while pos + _RRD_FRAME_HEADER.size <= size:
        kind, length = _RRD_FRAME_HEADER.unpack_from(data, pos)
        if kind not in _RRD_MESSAGE_KINDS or length > _RRD_MAX_PAYLOAD:
            return None
        end = pos + _RRD_FRAME_HEADER.size + length
        if end > size:
            return None if _has_later_frames(data, pos + _RRD_FRAME_HEADER.size) else pos
        if kind == 0:
            return None
        pos = end
    if pos == size or not _is_valid_partial_header(data[pos:]):
        return None
    return pos


@contextmanager
def _readable_rrd(rrd: str, *, allow_partial_frame: bool) -> Generator[str]:
    """Yield a path Rerun's reader can open, trimming a partial trailing frame to a temp copy when asked."""
    if not allow_partial_frame:
        yield rrd
        return
    data = Path(rrd).read_bytes()
    end = _whole_frame_end(data)
    if end is None:
        yield rrd
        return
    with tempfile.TemporaryDirectory() as tmp:
        trimmed = Path(tmp) / Path(rrd).name
        trimmed.write_bytes(data[:end])
        yield str(trimmed)


def _chunks(rrd: str, entity: str, *, allow_partial_frame: bool = False):
    """The timed chunks of ``entity`` in the ``.rrd`` at ``rrd``, as record batches: a static row, such
    as a series' legend, isn't a row of the history.
    """
    from rerun.chunk import RrdReader

    with _readable_rrd(rrd, allow_partial_frame=allow_partial_frame) as path:
        for chunk in RrdReader(path).stream():
            if chunk.entity_path == entity and not chunk.is_static:
                yield chunk.to_record_batch()


def rows(rrd: str, entity: str, *, allow_partial_frame: bool = False) -> int:
    """The timed rows ``entity`` holds in the ``.rrd`` at ``rrd``, over every chunk.

    With ``allow_partial_frame=True``, trims a partial trailing frame to the last whole frame
    boundary before reading, as after a ``SIGKILL`` during a write.
    """
    return sum(batch.num_rows for batch in _chunks(rrd, entity, allow_partial_frame=allow_partial_frame))


def times(rrd: str, entity: str) -> list[float]:
    """The time of each row ``entity`` holds, in seconds, in file order."""
    import pyarrow as pa

    return [ns / 1e9 for batch in _chunks(rrd, entity) for ns in batch.column("time").cast(pa.int64()).to_pylist()]


class Flight:
    """What a flight run as a script left: its ``.rrd``, its exit code, and the rows the base body's
    history held at its Ctrl-C, ``None`` when none landed.
    """

    def __init__(self, rrd: str, returncode: int, history: int | None):
        self.rrd = rrd
        self.returncode = returncode
        self.history = history


_DIAG_TAIL = 2000
_DRAIN_TIMEOUT_S = 5.0


def _lines(proc: subprocess.Popen[str], timeout: float, pending: bytearray | None = None):
    """Yield stdout lines as they arrive, or stop once ``timeout`` seconds pass.

    Reads the pipe directly in chunks so Python's buffered text reader doesn't consume bytes past the
    matched line. Extra bytes read past a matched line stay in ``pending`` for later reads.
    """
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    buf = pending if pending is not None else bytearray()
    deadline = time.monotonic() + timeout
    while True:
        while (nl := buf.find(b"\n")) != -1:
            raw = bytes(buf[:nl])
            del buf[: nl + 1]
            yield raw.decode(errors="replace").strip()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        ready, _, _ = select.select([fd], [], [], remaining)
        if not ready:
            return
        chunk = os.read(fd, 4096)
        if not chunk:
            if buf:
                raw = bytes(buf)
                buf.clear()
                yield raw.decode(errors="replace").strip()
            return
        buf.extend(chunk)


def _until(
    proc: subprocess.Popen[str],
    line: str,
    timeout: float,
    pending: bytearray | None = None,
    *,
    collected: list[str] | None = None,
) -> list[str]:
    """Return the lines the script printed up to and including ``line``, within ``timeout`` seconds."""
    seen: list[str] = []
    for got in _lines(proc, timeout, pending):
        seen.append(got)
        if collected is not None:
            collected.append(got)
        if got == line:
            return seen
    raise AssertionError(f"the flight never printed {line!r}; it printed {seen}")


def _decode_output(data: str | bytes | None) -> str:
    """Decode text or bytes captured by ``subprocess.TimeoutExpired`` into a string."""
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode(errors="replace")
    return data


def _kill_and_drain(proc: subprocess.Popen[str], *, partial: str | bytes | None = None) -> str:
    """End ``proc`` if still running, wait for exit, and return any remaining stdout."""
    if proc.poll() is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    try:
        out, _ = proc.communicate(timeout=_DRAIN_TIMEOUT_S)
        return out or ""
    except subprocess.TimeoutExpired as exc:
        if proc.poll() is None:
            proc.wait(timeout=_DRAIN_TIMEOUT_S)
        if proc.stdout is not None and not proc.stdout.closed:
            proc.stdout.close()
        return _decode_output(exc.output if exc.output is not None else partial)


def _tail(text: str) -> str:
    """Return the trailing diagnostic slice of ``text``."""
    return text[-_DIAG_TAIL:] if len(text) > _DIAG_TAIL else text


def _format_diagnostics(lines: list[str], pending: bytearray, extra_stdout: str, stderr: Path) -> str:
    """Format captured stdout and stderr tails for subprocess failure messages."""
    stdout_chunks = list(lines)
    remainder = pending.decode(errors="replace") + extra_stdout
    if remainder:
        stdout_chunks.extend(remainder.splitlines())
    stdout_tail = _tail("\n".join(stdout_chunks))
    stderr_tail = _tail(stderr.read_text(errors="replace")) if stderr.exists() else ""
    return f"stdout tail: {stdout_tail!r}; stderr tail: {stderr_tail!r}"


def run_until_ready(
    tmp,
    sig: int,
    *,
    mode: str = "run",
    then: int | None = None,
    timeout: float = 30.0,
    cmd: Sequence[str] | None = None,
) -> Flight:
    """Fly the script in ``tmp`` and send it ``sig`` once it prints ``ready``.

    ``mode`` is ``run``, a Recorder of the loop's own, ``staged``, a staging buffer of 8 rows, or
    ``slow-write``. ``then`` is a second signal, sent once the script prints ``writing``, which it does
    in the ``slow-write`` mode. ``cmd`` overrides the subprocess command when testing this helper.
    The script must exit within ``timeout`` seconds of the last signal, or the helper ends it and
    fails with its captured stdout and stderr tails. Returns what it left.
    """
    stderr = Path(tmp) / "flight.err"
    argv = list(cmd) if cmd is not None else [sys.executable, __file__, str(tmp), mode]
    with stderr.open("w") as err:
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=err, text=True)
    lines: list[str] = []
    pending = bytearray()
    try:
        try:
            _until(proc, "ready", 120.0, pending, collected=lines)
        except AssertionError as exc:
            extra_stdout = _kill_and_drain(proc)
            diag = _format_diagnostics(lines, pending, extra_stdout, stderr)
            raise AssertionError(f"{exc}; {diag}") from None
        proc.send_signal(sig)
        if then is not None:
            try:
                _until(proc, "writing", timeout, pending, collected=lines)
            except AssertionError as exc:
                extra_stdout = _kill_and_drain(proc)
                diag = _format_diagnostics(lines, pending, extra_stdout, stderr)
                raise AssertionError(f"{exc}; {diag}") from None
            proc.send_signal(then)
        out, _ = proc.communicate(timeout=timeout)
        remainder = pending.decode(errors="replace") + (out or "")
        if remainder:
            lines += remainder.splitlines()
    except subprocess.TimeoutExpired as exc:
        extra_stdout = _kill_and_drain(proc, partial=exc.output)
        diag = _format_diagnostics(lines, pending, extra_stdout, stderr)
        raise AssertionError(f"the flight did not exit within {timeout} s of its signal; {diag}") from None
    finally:
        if proc.poll() is None:
            _kill_and_drain(proc)
        elif proc.stdout is not None and not proc.stdout.closed:
            proc.stdout.close()
    words = " ".join(lines).split()
    history = [int(words[i + 1]) for i, word in enumerate(words) if word == "history"]
    return Flight(str(Path(tmp) / "flight.rrd"), proc.returncode, history[0] if history else None)


def _slow_first_write_after(stopping: dict) -> None:
    """Make the first columnar write Rerun takes after ``stopping`` holds ``now`` print ``writing`` and take 2 s."""
    import rerun as rr

    send = rr.send_columns

    def slow(*args, **kwargs):
        if stopping.pop("now", False):
            print("writing", flush=True)
            time.sleep(2.0)
        return send(*args, **kwargs)

    rr.send_columns = slow


def _fly(tmp: str, mode: str) -> None:
    import warp as wp

    from tests.conftest import sim_from_loop

    stopping: dict = {}
    if mode == "slow-write":
        _slow_first_write_after(stopping)
    with wp.ScopedDevice("cpu"):
        orch, _ = build(tmp, staging=8 if mode == "staged" else None)
        try:
            with sim_from_loop(orch) as sim:
                try:
                    n = 0
                    while sim.step():
                        n += 1
                        if n == READY_TICKS:
                            stopping["now"] = True  # the next write Rerun takes is the teardown's
                            print("ready", flush=True)
                except KeyboardInterrupt:  # the run has torn down on its way here
                    print(f"history {len(sim[f'vehicle/body/{sim.base_body}'].history())}", flush=True)
                    raise
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    _fly(sys.argv[1], sys.argv[2])
