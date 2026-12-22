"""Pure-Python media and telemetry helpers for the companion peer: clock overlay, still capture, and ``.tlog`` files.

All helpers rely only on the Python standard library and NumPy so camera timestamp overlays, Portable Network
Graphics (PNG) still captures, and MAVLink telemetry logs work identically across minimal host ``ffmpeg`` builds
without extra image libraries.
"""

from __future__ import annotations

import os
import struct
import time
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

import numpy as np

from nexus_uav._src.core import logger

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


class TlogWriter:
    """Append-only writer for QGroundControl ``.tlog`` MAVLink telemetry recordings."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file: BinaryIO | None = open(path, "wb")

    def write(self, packet: bytes, *, timestamp_us: int | None = None) -> None:
        """Append one complete MAVLink packet prefixed with its big-endian 64-bit microsecond Unix timestamp."""
        if self._file is None or not packet:
            return
        stamp = int(time.time() * 1e6) if timestamp_us is None else timestamp_us
        try:
            self._file.write(struct.pack(">Q", stamp) + packet)
        except OSError as exc:
            logger.warning(f"companion: telemetry log write failed ({exc}); disabling {self.path}")
            fh, self._file = self._file, None
            try:
                fh.close()
            except OSError:
                pass

    def close(self) -> None:
        """Flush and close the recording file. Idempotent."""
        if self._file is not None:
            fh, self._file = self._file, None
            try:
                fh.flush()
            finally:
                fh.close()


__all__ = ["TlogWriter", "burn_clock", "format_utc_timestamp", "write_png"]
