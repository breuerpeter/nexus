"""Tests for plain and gzip-compressed :class:`TlogWriter` with checksum-verified ``exclude_sysids`` filtering."""

from __future__ import annotations

import gzip
import struct
import threading

import pytest
from pymavlink.dialects.v20 import common as mavlink

from nexus_uav._src.peers.companion.media import TlogWriter, decode_mavlink_frame_at, parse_mavlink_frame_at


def _hb(sysid: int, compid: int = 1, *, v1: bool = False, seq: int = 0) -> bytes:
    link = mavlink.MAVLink(None, srcSystem=sysid, srcComponent=compid)
    link.seq = seq
    return mavlink.MAVLink_heartbeat_message(mavlink.MAV_TYPE_QUADROTOR, mavlink.MAV_AUTOPILOT_PX4, 0, 0, 4, 3).pack(link, force_mavlink1=v1)  # fmt: skip


def _unknown_frame(msgid: int = 411, *, system: int = 1) -> bytes:
    payload = struct.pack("<HB", 0, 0)
    header = struct.pack(
        "<BBBBBBBBBB", 0xFD, len(payload), 0, 0, 0, system, 1, msgid & 0xFF, (msgid >> 8) & 0xFF, (msgid >> 16) & 0xFF
    )
    crc = mavlink.x25crc(header[1:] + payload)
    return header + payload + struct.pack("<H", crc.crc)


def _hb_with_incompat_flag(sysid: int, flag: int) -> bytes:
    raw = bytearray(_hb(sysid))
    raw[2] = flag
    crc = mavlink.x25crc(raw[1:-2])
    crc.accumulate(bytes([mavlink.MAVLink_heartbeat_message.crc_extra]))
    raw[-2:] = struct.pack("<H", crc.crc)
    return bytes(raw)


def _read_tlog(path, *, compressed: bool) -> list[tuple[int, bytes, int, int]]:
    raw, out, pos = (gzip.open(path, "rb").read() if compressed else path.read_bytes()), [], 0
    while pos < len(raw):
        ts = struct.unpack_from(">Q", raw, pos)[0]
        parsed = parse_mavlink_frame_at(raw, pos + 8)
        assert parsed is not None
        flen, sysid, mid = parsed
        out.append((ts, raw[pos + 8 : pos + 8 + flen], sysid, mid))
        pos += 8 + flen
    return out


def test_tlog_gzip_splitting_crc_verification_and_exclude_sysids(tmp_path):
    """``TlogWriter`` handles gzip, splits frames, keeps unfiltered tails, and blocks spoofed or corrupt frames when filtering."""
    gz_filt, gz_all, raw_tail = tmp_path / "filt.tlog.gz", tmp_path / "all.tlog.gz", tmp_path / "tail.tlog"
    corrupt = bytearray(_hb(1))
    corrupt[-1] ^= 0xFF
    assert decode_mavlink_frame_at(bytes(corrupt)) is None

    # A spoofed v1 header (0xFE 0x0F) wrapping an excluded sysid=255 v2 frame fails Cyclic Redundancy Check (CRC) and can't bypass filtering.
    spoof_excluded = b"\xfe\x0f" + _hb(255, 190)
    spoof_allowed = b"\xfe\x0f" + _hb(4)
    # Filtering rejects an unknown non-common dialect frame (msg ID 411) from an allowed system.
    unknown_411 = _unknown_frame(411, system=1)
    assert decode_mavlink_frame_at(unknown_411) is None
    # Unsupported MAVLink v2 incompatibility flags (bit 0x02) fail framing even with a recomputed valid CRC.
    bad_incompat = _hb_with_incompat_flag(1, 0x02)
    assert decode_mavlink_frame_at(bad_incompat) is None
    with TlogWriter(gz_filt, compress=True, exclude_sysids=frozenset({255})) as writer:
        for pkt, ts in (
            (_hb(1, v1=True), 100),
            (_hb(255, 190, v1=True), 200),
            (_hb(1), 300),
            (_hb(255, 190), 400),
            (bytes(corrupt), 420),
            (b"\x00" + _hb(255, 190), 450),
            (spoof_excluded, 455),
            (spoof_allowed, 458),
            (unknown_411 + _hb(5), 459),
            (bad_incompat + _hb(6), 460),
            (b"\x00" + _hb(2) + _hb(255, 190) + b"\xfd\x01", 465),
        ):
            writer.write(pkt, timestamp_us=ts)

    with TlogWriter(gz_all, compress=True) as gz_writer, TlogWriter(raw_tail, compress=False) as raw_writer:
        gz_writer.write(_hb(1) + _hb(2), timestamp_us=500)
        raw_writer.write(_hb(1) + b"\xfd\x01", timestamp_us=600)

    assert gz_filt.read_bytes()[:2] == b"\x1f\x8b"
    assert [(ts, sid, fr[0]) for ts, fr, sid, _ in _read_tlog(gz_filt, compressed=True)] == [
        (100, 1, 0xFE),
        (300, 1, 0xFD),
        (458, 4, 0xFD),
        (459, 5, 0xFD),
        (460, 6, 0xFD),
        (465, 2, 0xFD),
    ]
    assert [sid for _, _, sid, _ in _read_tlog(gz_all, compressed=True)] == [1, 2]
    assert raw_tail.read_bytes() == struct.pack(">Q", 600) + _hb(1) + struct.pack(">Q", 600) + b"\xfd\x01"
    with pytest.raises(ValueError):
        TlogWriter(tmp_path / "bad.tlog", exclude_sysids=frozenset({256}))
    with pytest.raises(ValueError):
        TlogWriter(tmp_path / "bad_flag.tlog", compress=1)  # type: ignore[arg-type]

    iter_log = tmp_path / "iter.tlog"
    with TlogWriter(iter_log, exclude_sysids=map(int, ["255"])) as iter_writer:
        iter_writer.write(_hb(255, 190), timestamp_us=1)
        iter_writer.write(_hb(3), timestamp_us=2)
    assert [sid for _, _, sid, _ in _read_tlog(iter_log, compressed=False)] == [3]


def test_tlog_concurrent_close_synchronizes_gzip_finalization(tmp_path):
    """A concurrent ``close()`` waits until gzip finalization finishes before returning."""
    gz_path = tmp_path / "sync.tlog.gz"
    writer = TlogWriter(gz_path, compress=True)
    writer.write(_hb(1), timestamp_us=100)
    entered, release = threading.Event(), threading.Event()
    orig_file = writer._file
    assert orig_file is not None

    class _SlowClose:
        def flush(self) -> None:
            orig_file.flush()

        def close(self) -> None:
            entered.set()
            release.wait(2.0)
            orig_file.close()

    writer._file = _SlowClose()  # type: ignore[assignment]
    t1 = threading.Thread(target=writer.close)
    t2_done = threading.Event()
    t2_seen: list[int] = []

    def _second_close() -> None:
        writer.close()
        t2_seen.extend(sid for _, _, sid, _ in _read_tlog(gz_path, compressed=True))
        t2_done.set()

    t2 = threading.Thread(target=_second_close)
    t1.start()
    assert entered.wait(1.0)
    t2.start()
    assert not t2_done.wait(0.08)
    release.set()
    t2.join(timeout=2.0)
    t1.join(timeout=2.0)
    assert t2_done.is_set() and t2_seen == [1]
