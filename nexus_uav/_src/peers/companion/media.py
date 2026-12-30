"""Media and telemetry helpers for the companion peer: clock overlay, still capture, and ``.tlog`` files.

Clock overlays, Portable Network Graphics (PNG) still captures, and unfiltered MAVLink telemetry logs rely
only on the Python standard library and NumPy so they work across minimal host ``ffmpeg`` builds without
extra image libraries. :func:`decode_mavlink_frame_at` and :class:`TlogWriter` with ``exclude_sysids``
verify frame checksums using ``pymavlink`` from the ``companion`` extra.
"""

from __future__ import annotations

import contextlib
import gzip
import os
import struct
import threading
import time
import zlib
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from nexus_uav._src.core import logger
from nexus_uav._src.core.errors import MissingExtraError

MAVLINK_V1_STX = 0xFE
MAVLINK_V2_STX = 0xFD
_MAVLINK_V2_IFLAG_SIGNED = 0x01
_MAVLINK_DIALECT: Any = None


def _mavlink_dialect() -> Any:
    global _MAVLINK_DIALECT
    if _MAVLINK_DIALECT is None:
        try:
            from pymavlink.dialects.v20 import common as mavlink
        except ImportError as exc:
            raise MissingExtraError(
                "Companion peer requires the companion extra; install nexus-uav[companion]"
            ) from exc
        _MAVLINK_DIALECT = mavlink
    return _MAVLINK_DIALECT


# 5x7 monochrome bitmap glyphs for Coordinated Universal Time (UTC) timestamps with millisecond precision.
_FONT_5X7: dict[str, tuple[int, ...]] = {
    "0": (0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110),
    "1": (0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "2": (0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111),
    "3": (0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110),
    "4": (0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010),
    "5": (0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110),
    "6": (0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110),
    "7": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000),
    "8": (0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110),
    "9": (0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110),
    "-": (0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000),
    ":": (0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000),
    ".": (0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100),
    " ": (0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000),
    "U": (0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "T": (0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100),
    "C": (0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110),
}

# Precomputed (7, 6) boolean arrays (5 glyph columns plus 1 blank spacer column) for fast frame stamping.
_GLYPHS: dict[str, np.ndarray] = {
    ch: np.array([[(row >> bit) & 1 for bit in (4, 3, 2, 1, 0)] + [0] for row in rows], dtype=bool)
    for ch, rows in _FONT_5X7.items()
}


def format_utc_timestamp(epoch: float | None = None) -> str:
    """Return a UTC wall-clock timestamp with millisecond precision for ``epoch`` seconds since the Unix epoch."""
    now = time.time() if epoch is None else epoch
    dt = datetime.fromtimestamp(now, tz=UTC)
    return f"{dt:%Y-%m-%d %H:%M:%S}.{dt.microsecond // 1000:03d} UTC"


def burn_clock(pixels: np.ndarray, *, timestamp: float | None = None) -> np.ndarray:
    """Return a copy of ``pixels`` with the UTC wall clock drawn at the top-left; never mutates ``pixels``."""
    out = np.array(pixels, dtype=np.uint8, copy=True, order="C")
    if out.ndim < 2 or out.shape[0] == 0 or out.shape[1] == 0:
        return out
    height, width = out.shape[:2]
    mask = np.concatenate([_GLYPHS[ch] for ch in format_utc_timestamp(timestamp)], axis=1)[:, :-1]
    scale = 2 if width >= 640 else 1
    if scale > 1:
        mask = mask.repeat(scale, axis=0).repeat(scale, axis=1)
    pad = 2 * scale
    th, tw = mask.shape
    out[: min(th + 2 * pad, height), : min(tw + 2 * pad, width)] = 0
    if height > pad and width > pad:
        ty1, tx1 = min(pad + th, height), min(pad + tw, width)
        out[pad:ty1, pad:tx1][mask[: ty1 - pad, : tx1 - pad]] = 255
    return out


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def write_png(path: Path, pixels: np.ndarray) -> None:
    """Atomically write an ``(H, W, 3)`` ``uint8`` Red Green Blue (RGB) image to ``path`` as a standard PNG file."""
    rgb = np.ascontiguousarray(pixels, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] == 0 or rgb.shape[1] == 0:
        raise ValueError(f"expected non-empty (H, W, 3) RGB image, got shape {rgb.shape}")
    height, width, _ = rgb.shape
    rows = np.empty((height, width * 3 + 1), dtype=np.uint8)
    rows[:, 0], rows[:, 1:] = 0, rgb.reshape(height, width * 3)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(rows.tobytes(), level=1)
    payload = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        tmp.write_bytes(payload)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def parse_mavlink_frame_at(buf: bytes | bytearray | memoryview, offset: int = 0) -> tuple[int, int, int] | None:
    """Return ``(frame_len, src_sys, msg_id)`` for one complete MAVLink v1 or v2 frame at ``offset``, or ``None``."""
    rem = len(buf) - offset
    if rem >= 8 and buf[offset] == MAVLINK_V1_STX:
        flen = 8 + buf[offset + 1]
        return (flen, buf[offset + 3], buf[offset + 5]) if rem >= flen else None
    if rem >= 12 and buf[offset] == MAVLINK_V2_STX:
        if buf[offset + 2] & ~_MAVLINK_V2_IFLAG_SIGNED:
            return None
        flen = 12 + buf[offset + 1] + (13 if buf[offset + 2] & _MAVLINK_V2_IFLAG_SIGNED else 0)
        return (flen, buf[offset + 5], buf[offset + 7] | (buf[offset + 8] << 8) | (buf[offset + 9] << 16)) if rem >= flen else None  # fmt: skip
    return None


def decode_mavlink_frame_at(buf: bytes | bytearray | memoryview, offset: int = 0) -> tuple[int, int, int] | None:
    """Return ``(frame_len, src_sys, msg_id)`` for one checksum-verified MAVLink v1 or v2 frame, or ``None``."""
    parsed = parse_mavlink_frame_at(buf, offset)
    if parsed is None:
        return None
    flen, src_sys, msg_id = parsed
    mavlink = _mavlink_dialect()
    try:
        msg = mavlink.MAVLink(None).decode(bytearray(buf[offset : offset + flen]))
    except Exception:
        return None
    if msg.get_type() == "BAD_DATA" or msg.get_msgId() == mavlink.MAVLINK_MSG_ID_UNKNOWN:
        return None
    return flen, src_sys, msg_id


class TlogWriter:
    """Append-only writer for QGroundControl ``.tlog`` and gzip-compressed ``.tlog.gz`` MAVLink recordings."""

    def __init__(self, path: Path, *, compress: bool = False, exclude_sysids: Iterable[int] = frozenset()) -> None:
        if not isinstance(compress, bool):
            raise ValueError(f"compress must be a bool, got {compress!r}")
        excluded = tuple(exclude_sysids)
        for sid in excluded:
            if isinstance(sid, bool) or not isinstance(sid, int) or not 0 <= sid <= 255:
                raise ValueError(f"exclude_sysids entries must be in 0..255, got {sid!r}")
        self.path, self.compress, self.exclude_sysids = path, compress, frozenset(excluded)
        if self.exclude_sysids:
            _mavlink_dialect()
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file: BinaryIO | gzip.GzipFile | None = gzip.open(path, "wb") if compress else open(path, "wb")

    def _filtered_frames(self, packet: bytes) -> list[bytes]:
        offset, total, kept = 0, len(packet), []
        if not self.exclude_sysids:
            while offset < total:
                if (parsed := parse_mavlink_frame_at(packet, offset)) is None:
                    kept.append(packet[offset:])
                    break
                kept.append(packet[offset : offset + parsed[0]])
                offset += parsed[0]
            return kept
        while offset < total:
            if (parsed := decode_mavlink_frame_at(packet, offset)) is None:
                offset += 1
                continue
            if parsed[1] not in self.exclude_sysids:
                kept.append(packet[offset : offset + parsed[0]])
            offset += parsed[0]
        return kept

    def write(self, packet: bytes, *, timestamp_us: int | None = None) -> None:
        """Append MAVLink frames with a 64-bit microsecond Unix timestamp; ``exclude_sysids`` validates ``common`` dialect checksums and drops excluded, unknown, or invalid bytes."""
        if not packet or not (frames := self._filtered_frames(packet)):
            return
        header = struct.pack(">Q", int(time.time() * 1e6) if timestamp_us is None else timestamp_us)
        payload = b"".join(header + frame for frame in frames)
        with self._lock:
            if self._file is None:
                return
            try:
                self._file.write(payload)
            except OSError as exc:
                logger.warning(f"companion: telemetry log write failed ({exc}); disabling {self.path}")
                fh, self._file = self._file, None
                with contextlib.suppress(OSError):
                    fh.close()

    def close(self) -> None:
        """Flush and close the recording file synchronously. Idempotent."""
        with self._lock:
            fh, self._file = self._file, None
            if fh is not None:
                try:
                    fh.flush()
                finally:
                    fh.close()

    def __enter__(self) -> TlogWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


__all__ = [
    "MAVLINK_V1_STX", "MAVLINK_V2_STX", "TlogWriter", "burn_clock",
    "decode_mavlink_frame_at", "format_utc_timestamp", "parse_mavlink_frame_at", "write_png",
]  # fmt: skip
