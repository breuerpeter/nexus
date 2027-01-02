"""The recording holds every row, written from the Recorder's histories, #111.

Real end-to-end on the Warp CPU backend: a short flight of ``tests/recording/_flight.py``, with a
Recorder whose staging buffer holds 8 rows, so 50 ticks cross six drains, then the ``.rrd`` it wrote.
Skipped if rerun, newton or pxr are missing.
"""

import bisect
import signal
import struct
from pathlib import Path

import pytest

pytest.importorskip("rerun")
pytest.importorskip("newton")
pytest.importorskip("pxr")

from tests.conftest import sim_from_loop
from tests.recording import _flight
from tests.recording._flight import DT, POSE, POSITION, rows, times
from tests.usd import sensor_vehicle as sv

pytestmark = pytest.mark.usefixtures("warp_cpu")

TICKS = 50


def _fly(orch, ticks: int) -> None:
    """Step the run ``ticks`` ticks through ``Sim``, then close it."""
    with sim_from_loop(orch) as sim:
        for _ in range(ticks):
            assert sim.step()


def test_a_history_holds_every_row_of_a_run_with_no_step_cap(tmp_path):
    """A history holds every row of a run with no step cap, past the staging buffer and past today's
    30,000-row ring.

    Given a run of the fixture vehicle with no `max_steps` and a staging buffer of 8 rows, when it steps
    50 ticks, then the base body's history holds the start row and the 50 ticks' rows, oldest first, with
    `t` equal to `k * dt` for `k` in 0..50, and the newest row is the last.
    """
    orch, _ = _flight.build(tmp_path, staging=8)
    with sim_from_loop(orch) as sim:
        for _ in range(TICKS):
            assert sim.step()
        history = sim[f"vehicle/body/{sim.base_body}"].history()
        latest = sim[f"vehicle/body/{sim.base_body}"].history()[-1]

    assert (history["t"].tolist(), latest["t"]) == (
        pytest.approx([k * DT for k in range(TICKS + 1)]),
        pytest.approx(TICKS * DT),
    )


def test_the_recording_holds_every_row_of_every_history_at_the_tick_rate(tmp_path):
    """The recording holds every row of every history, at the tick rate, not a decimated or capped subset.

    Given a recorded run of a fixture with one joint, a staging buffer of 8 rows, when it steps 50 ticks
    and ends, then each body and joint series in the `.rrd` holds the start row and the 50 ticks' rows,
    with `t` from `0` to `50 * dt`.
    """
    orch, rrd = _flight.build(tmp_path, staging=8, usd=sv.vehicle(tmp_path))
    _fly(orch, TICKS)

    expected = pytest.approx([k * DT for k in range(TICKS + 1)])
    assert (times(rrd, POSITION), times(rrd, "/sim/vehicle/joints/rotor_1_joint/q")) == (expected, expected)


def test_a_hard_kill_loses_at_most_one_block(tmp_path):
    """The recording gains each block as the staging buffer drains, so a `SIGKILL` loses at most one block.

    Given a recorded run in a subprocess with a staging buffer of 8 rows, when `SIGKILL` lands after 50
    ticks, then the `.rrd`'s complete frames hold at least 40 rows for each history's series.
    """
    flight = _flight.run_until_ready(tmp_path, signal.SIGKILL, mode="staged")

    assert rows(flight.rrd, POSITION, allow_partial_frame=True) >= 40


def _staged_recording(tmp_path: Path) -> tuple[bytes, list[tuple[int, int, int, int]]]:
    """Fly one staged run and return its ``.rrd`` bytes plus ``(start, kind, length, end)`` per frame."""
    orch, rrd = _flight.build(tmp_path, staging=8)
    _fly(orch, TICKS)
    raw = Path(rrd).read_bytes()
    frames: list[tuple[int, int, int, int]] = []
    pos = 12
    while pos + 16 <= len(raw):
        kind, length = struct.unpack_from("<QQ", raw, pos)
        end = pos + 16 + length
        frames.append((pos, kind, length, end))
        pos = end
        if kind == 0:
            break
    return raw, frames


def test_a_recording_cut_mid_frame_still_reads_every_whole_frame_before_the_cut(tmp_path):
    """A recording cut inside its final frame still reads every complete frame before the cut.

    Given one staged flight's `.rrd` cut across exact frame boundaries, partial headers, partial
    payloads, and 4096-byte page boundaries past the 40-row block, strict reading fails on mid-payload
    cuts with `exceeds file size`, while trimming a partial trailing frame reads at least 40 rows for
    every cut without modifying the file on disk.
    """
    raw, frames = _staged_recording(tmp_path)
    cut = tmp_path / "cut.rrd"
    data_frames = [f for f in frames if f[1] != 0]

    def _rows_at_end(frame: tuple[int, int, int, int]) -> int:
        cut.write_bytes(raw[: frame[3]])
        return rows(str(cut), POSITION)

    at_40_idx = bisect.bisect_left(data_frames, 40, key=_rows_at_end)
    at_40_end = data_frames[at_40_idx][3]
    end_frame = frames[-1]
    assert end_frame[1] == 0

    sample_frames = [
        data_frames[min(at_40_idx + 1, len(data_frames) - 1)],
        data_frames[min(at_40_idx + 9, len(data_frames) - 1)],
        data_frames[min(at_40_idx + 18, len(data_frames) - 1)],
        data_frames[-1],
        end_frame,
    ]
    cuts: set[int] = {at_40_end, len(raw) - 10, len(raw)}
    for start, kind, length, end in sample_frames:
        cuts.update({start, start + 1, start + 7, start + 8, start + 15, start + 16, end - 1})
        if length > 1:
            cuts.update({start + 17, start + 16 + length // 2})
        if kind != 0:
            cuts.add(end)
        if length > 280:
            cuts.add(end - 280)
    first_page = ((at_40_end + 4095) // 4096) * 4096
    cuts.update(range(first_page, min(end_frame[0] + 3 * 4096, len(raw)), 4096))

    ordered_cuts = sorted(c for c in cuts if at_40_end <= c <= len(raw))
    assert len(ordered_cuts) >= 50

    mid_payload_checked, prev_rows = 0, 40
    for offset in ordered_cuts:
        blob = raw[:offset]
        cut.write_bytes(blob)
        if any(start + 16 <= offset < end for start, _, _, end in frames):
            with pytest.raises(RuntimeError, match="exceeds file size"):
                rows(str(cut), POSITION)
            mid_payload_checked += 1
        got = rows(str(cut), POSITION, allow_partial_frame=True)
        assert prev_rows <= got <= TICKS + 1
        assert cut.read_bytes() == blob
        prev_rows = got

    assert (mid_payload_checked >= 20, prev_rows) == (True, TICKS + 1)


def test_a_corrupt_recording_still_fails_when_allowing_a_partial_trailing_frame(tmp_path):
    """Trimming a partial trailing frame rejects detectable header, footer, and mid-file corruption."""
    raw, frames = _staged_recording(tmp_path)
    no_footer = raw[: frames[-1][0]]
    mid_start, _, mid_len, _ = next(f for f in frames if f[1] == 2 and f[2] >= 40)
    after_40_start, _, after_40_len, _ = next(f for f in frames[-12:-2] if f[1] == 2)
    tail_start, _, tail_len, _ = frames[-2]
    tail_cut = tail_start + 16 + tail_len // 2
    flipped_mid = (
        no_footer[: mid_start + 20]
        + bytes(b ^ 0xFF for b in no_footer[mid_start + 20 : mid_start + 40])
        + no_footer[mid_start + 40 : tail_cut]
    )

    def _patch(buf: bytes, pos: int, kind: int, length: int) -> bytes:
        return buf[:pos] + struct.pack("<QQ", kind, length) + buf[pos + 16 :]

    bad_after_40 = _patch(no_footer, after_40_start, 2, after_40_len ^ (1 << 20))
    bad = tmp_path / "corrupt.rrd"
    bad.write_bytes(no_footer[:after_40_start])
    assert rows(str(bad), POSITION) >= 40
    assert _flight._whole_frame_end(_patch(raw, after_40_start, 2, after_40_len ^ (1 << 20))) is None

    corrupt_cases: list[tuple[str, bytes, type[Exception], str]] = [
        ("bad_magic", b"NOPE" + raw[4:], RuntimeError, "Not an RRD"),
        ("short_header", raw[:5], RuntimeError, "too small"),
        ("bad_options", raw[:10] + b"\x01\x00" + raw[12:], RuntimeError, "Reserved"),
        ("bad_mid_kind", _patch(no_footer, mid_start, 99, mid_len), RuntimeError, "unknown MessageHeader kind"),
        ("oversized_mid_len", _patch(no_footer, mid_start, 2, (16 << 30) + 1), RuntimeError, "maximum"),
        ("in_range_mid_len_after_40", bad_after_40, RuntimeError, "exceeds file size"),
        ("in_range_mid_len_partial_payload", bad_after_40[:tail_cut], RuntimeError, "exceeds file size"),
        ("in_range_mid_len_partial_header", bad_after_40[: tail_start + 5], RuntimeError, "exceeds file size"),
        ("bad_mid_payload_with_partial_tail", flipped_mid, RuntimeError, "Codec error|Protobuf"),
        ("bad_footer_checksum", raw[:-13] + bytes([raw[-13] ^ 0xFF]) + raw[-12:], RuntimeError, "CRC"),
        ("cut_before_first_store", raw[: frames[0][0] + 20], ValueError, "No recording store"),
    ]
    for name, blob, exc_type, pattern in corrupt_cases:
        bad.write_bytes(blob)
        with pytest.raises(exc_type, match=pattern):
            rows(str(bad), POSITION, allow_partial_frame=True)
        assert bad.read_bytes() == blob, name


def test_each_mesh_is_logged_once_and_each_bodys_pose_rides_the_histories_as_columns(tmp_path, rrd_rows):
    """The Logger logs each mesh once, and each body's pose rides the histories as columns.

    Given a recorded run of a fixture with a box shape, which scene extraction turns into a mesh,
    when it steps 50 ticks and ends, then the `.rrd` holds one static mesh row per shape, a transform
    row per history row at the base body's entity, the start and the 50 ticks, and no entity holds 51
    mesh rows.
    """
    orch, rrd = _flight.build(tmp_path, staging=8)
    _fly(orch, TICKS)

    meshes: dict[str, int] = {}
    for entity, _, columns in rrd_rows(rrd):
        if "Mesh3D:vertex_positions" in columns:
            meshes[entity] = meshes.get(entity, 0) + len(columns["Mesh3D:vertex_positions"])
    poses = sum(
        len(columns["Transform3D:translation"])
        for entity, _, columns in rrd_rows(rrd)
        if entity == POSE and "Transform3D:translation" in columns
    )

    assert (sorted(set(meshes.values())), poses) == ([1], TICKS + 1)
