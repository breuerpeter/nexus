"""Pure-Python Ouster OS1 Firmware 3.x User Datagram Protocol (UDP) packet and metadata builders.

Encodes structured :class:`~nexus_uav.LidarScan` grids into ``RNG19_RFL8_SIG16_NIR16`` or
dual-return ``RNG19_RFL8_SIG16_NIR16_DUAL`` ``STANDARD`` lidar packets, converts body Forward Right
Down (FRD) :class:`~nexus_uav.ImuSample` readings into 48-byte ``LEGACY`` Inertial Measurement
Unit (IMU) packets in sensor Forward Left Up (FLU) axes, and constructs sensor metadata
dictionaries compatible with Ouster clients using only the Python standard library and NumPy.
"""

from __future__ import annotations

import functools
import math
import struct
from collections.abc import Sequence
from typing import Any

import numpy as np

from nexus_uav._src.core.schema import LidarScan

COLUMNS_PER_PACKET = 16
"""Number of azimuth measurement columns packed into each lidar UDP packet."""
PACKET_HEADER_BYTES = 32
"""Length in bytes of the Firmware 3.x ``STANDARD`` lidar packet header."""
COLUMN_HEADER_BYTES = 12
"""Length in bytes of each measurement block header (``timestamp``, ``measurement_id``, ``status``)."""
CHANNEL_BLOCK_BYTES = 12
"""Length in bytes of one ``RNG19_RFL8_SIG16_NIR16`` pixel channel entry."""
CHANNEL_BLOCK_BYTES_DUAL = 16
"""Length in bytes of one ``RNG19_RFL8_SIG16_NIR16_DUAL`` dual-return pixel channel entry."""
PACKET_FOOTER_BYTES = 32
"""Length in bytes of the Firmware 3.x ``STANDARD`` packet footer including the 64-bit trailer."""
IMU_PACKET_BYTES = 48
"""Length in bytes of a ``LEGACY`` IMU UDP packet."""
MAX_RANGE_MM = 0x7FFFF
"""Maximum 19-bit range value in millimeters (524,287 mm)."""
STANDARD_GRAVITY = 9.80665
"""Standard gravity in m/s^2 used to express Ouster linear acceleration in g."""
LIDAR_PROFILE = "RNG19_RFL8_SIG16_NIR16"
"""Ouster single-return lidar UDP packet profile identifier."""
LIDAR_PROFILE_DUAL = "RNG19_RFL8_SIG16_NIR16_DUAL"
"""Ouster dual-return lidar UDP packet profile identifier."""
LIDAR_PROFILES: tuple[str, str] = (LIDAR_PROFILE, LIDAR_PROFILE_DUAL)
"""Supported Ouster Firmware 3.x lidar UDP packet profile identifiers."""
IMU_PROFILE = "LEGACY"
"""Ouster legacy 48-byte IMU UDP packet profile identifier."""
FIRMWARE_REV = "v3.1.0"
"""Simulated Ouster Firmware 3.x revision reported in metadata and Hypertext Transfer Protocol (HTTP) responses."""
DEFAULT_PROD_LINE = "OS-1-64"
"""Default product line reported in ``sensor_info``."""
DEFAULT_PROD_SN = "992200000001"
"""Default decimal serial number reported in ``sensor_info`` and packed into packet headers."""

_VALID_LIDAR_MODES: frozenset[tuple[int, int]] = frozenset(
    {
        (512, 10),
        (512, 20),
        (1024, 10),
        (1024, 20),
        (2048, 10),
        (4096, 5),
    }
)
_AZIMUTH_GRID_TOL_DEG = 0.05
_IDENTITY_4X4 = (
    1.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
)
_ZERO_FOOTER = bytes(PACKET_FOOTER_BYTES)
_CHANNEL_DTYPE = np.dtype(
    [
        ("range_mm", "<u4"),
        ("reflectivity", "<u1"),
        ("reserved0", "<u1"),
        ("signal", "<u2"),
        ("near_ir", "<u2"),
        ("reserved1", "<u2"),
    ]
)
assert _CHANNEL_DTYPE.itemsize == CHANNEL_BLOCK_BYTES
_CHANNEL_DTYPE_DUAL = np.dtype(
    [
        ("range_rfl1", "<u4"),
        ("range_rfl2", "<u4"),
        ("signal1", "<u2"),
        ("signal2", "<u2"),
        ("near_ir", "<u2"),
        ("reserved", "<u2"),
    ]
)
assert _CHANNEL_DTYPE_DUAL.itemsize == CHANNEL_BLOCK_BYTES_DUAL


def validate_lidar_profile(udp_profile_lidar: Any) -> str:
    """Check and return a supported Ouster Firmware 3.x ``udp_profile_lidar`` string."""
    if not isinstance(udp_profile_lidar, str) or udp_profile_lidar not in LIDAR_PROFILES:
        raise ValueError(f"udp_profile_lidar must be one of {LIDAR_PROFILES}, got {udp_profile_lidar!r}")
    return udp_profile_lidar


@functools.lru_cache(maxsize=32)
def _column_dtype(pixels_per_column: int, udp_profile_lidar: str = LIDAR_PROFILE) -> np.dtype[Any]:
    """Return the packed little-endian NumPy dtype for one column block of ``pixels_per_column`` channels."""
    ch_dtype = _CHANNEL_DTYPE_DUAL if udp_profile_lidar == LIDAR_PROFILE_DUAL else _CHANNEL_DTYPE
    return np.dtype(
        [
            ("timestamp", "<u8"),
            ("measurement_id", "<u2"),
            ("status", "<u2"),
            ("channels", ch_dtype, (pixels_per_column,)),
        ]
    )


def parse_prod_sn(prod_sn: str) -> int:
    """Check a decimal Ouster product serial number and return its 40-bit integer form.

    Raises:
        ValueError: ``prod_sn`` isn't a non-empty decimal integer fitting in 40 unsigned bits.
    """
    if not isinstance(prod_sn, str) or not prod_sn.strip() or not prod_sn.strip().isdigit():
        raise ValueError(f"prod_sn must be a decimal digit string, got {prod_sn!r}")
    value = int(prod_sn.strip())
    if value < 0 or value >= (1 << 40):
        raise ValueError(f"prod_sn integer value {value} exceeds 40-bit header field")
    return value


def lidar_packet_size(
    pixels_per_column: int,
    columns_per_packet: int = COLUMNS_PER_PACKET,
    *,
    udp_profile_lidar: str = LIDAR_PROFILE,
) -> int:
    """Return the exact byte size of one Firmware 3.x ``STANDARD`` lidar UDP packet for ``udp_profile_lidar``."""
    profile = validate_lidar_profile(udp_profile_lidar)
    if pixels_per_column < 1 or columns_per_packet < 1:
        raise ValueError(
            f"pixels_per_column and columns_per_packet must be positive, got {pixels_per_column}, {columns_per_packet}"
        )
    ch_bytes = CHANNEL_BLOCK_BYTES_DUAL if profile == LIDAR_PROFILE_DUAL else CHANNEL_BLOCK_BYTES
    col_size = COLUMN_HEADER_BYTES + pixels_per_column * ch_bytes
    return PACKET_HEADER_BYTES + columns_per_packet * col_size + PACKET_FOOTER_BYTES


def _lidar_mode_str(columns_per_frame: int, fps: int) -> str:
    """Format a standard Ouster ``lidar_mode`` string for known ``(width, fps)`` modes, or ``UNKNOWN``."""
    safe_fps = max(1, int(fps))
    if (columns_per_frame, safe_fps) in _VALID_LIDAR_MODES:
        return f"{columns_per_frame}x{safe_fps}"
    return "UNKNOWN"


def build_sensor_metadata(
    *,
    pixels_per_column: int = 64,
    columns_per_frame: int = 1024,
    fps: int = 10,
    beam_altitude_angles: Sequence[float] | None = None,
    beam_azimuth_angles: Sequence[float] | None = None,
    imu_to_sensor_transform: Sequence[float] | None = None,
    udp_dest: str = "127.0.0.1",
    udp_port_lidar: int = 7502,
    udp_port_imu: int = 7503,
    prod_line: str = DEFAULT_PROD_LINE,
    prod_sn: str = DEFAULT_PROD_SN,
    initialization_id: int = 1,
    columns_per_packet: int = COLUMNS_PER_PACKET,
    firmware_rev: str = FIRMWARE_REV,
    udp_profile_lidar: str = LIDAR_PROFILE,
) -> dict[str, Any]:
    """Build a Firmware 3.x Ouster metadata dictionary with all seven top-level sections.

    Uses identity ``beam_to_lidar_transform`` and ``lidar_to_sensor_transform`` with
    ``lidar_origin_to_beam_origin_mm = 0.0`` so sensor-frame points reconstruct directly in sensor
    FLU axes without offset distortion. Standard Ouster ``(W, fps)`` modes (``512x10``, ``512x20``,
    ``1024x10``, ``1024x20``, ``2048x10``, ``4096x5``) advertise ``<W>x<fps>`` in
    ``config_params.lidar_mode``; all other widths or rates advertise ``"UNKNOWN"``.

    Args:
        pixels_per_column: Number of vertical elevation channels ``H``.
        columns_per_frame: Number of azimuth columns ``W`` per full revolution.
        fps: Nominal scan frame rate in hertz.
        beam_altitude_angles: Optional sequence of ``H`` beam elevation angles in degrees.
        beam_azimuth_angles: Optional sequence of ``H`` per-channel azimuth offsets in degrees
            using Ouster's clockwise sign convention (``-azimuth_flu``).
        imu_to_sensor_transform: Optional 16-element row-major 4x4 transform (translation in
            millimeters) from the packed Ouster IMU FLU frame into the lidar sensor FLU frame.
        udp_dest: Destination host or IP address for lidar and IMU UDP packets.
        udp_port_lidar: Destination UDP port for lidar packets.
        udp_port_imu: Destination UDP port for IMU packets.
        prod_line: Ouster product line string such as ``OS-1-64``.
        prod_sn: Decimal serial number string.
        initialization_id: Current 24-bit initialization identifier incremented on reinitialize.
        columns_per_packet: Measurement columns per UDP packet (default 16).
        firmware_rev: Firmware version tag (default ``v3.1.0``).
        udp_profile_lidar: Lidar UDP profile name (``RNG19_RFL8_SIG16_NIR16`` or
            ``RNG19_RFL8_SIG16_NIR16_DUAL``).

    Returns:
        A JSON-serializable metadata dictionary with all seven top-level sections.

    Raises:
        ValueError: Channel count, column count, packet grouping, transform, or angle lengths are invalid.
    """
    h = int(pixels_per_column)
    w = int(columns_per_frame)
    cpp = int(columns_per_packet)
    if h < 1:
        raise ValueError(f"pixels_per_column must be >= 1, got {h}")
    if cpp < 1 or w < cpp or w % cpp != 0:
        raise ValueError(f"columns_per_frame ({w}) must be a positive multiple of columns_per_packet ({cpp})")
    safe_fps = max(1, int(fps))

    if beam_altitude_angles is None:
        alt_angles = [0.0] if h == 1 else [float(v) for v in np.linspace(-22.5, 22.5, h, dtype=np.float64)]
    else:
        alt_angles = [float(v) for v in beam_altitude_angles]
        if len(alt_angles) != h:
            raise ValueError(f"beam_altitude_angles length ({len(alt_angles)}) must equal pixels_per_column ({h})")

    if beam_azimuth_angles is None:
        az_angles = [0.0] * h
    else:
        az_angles = [float(v) for v in beam_azimuth_angles]
        if len(az_angles) != h:
            raise ValueError(f"beam_azimuth_angles length ({len(az_angles)}) must equal pixels_per_column ({h})")

    if imu_to_sensor_transform is None:
        imu_xform = list(_IDENTITY_4X4)
    else:
        imu_xform = [float(v) for v in imu_to_sensor_transform]
        if len(imu_xform) != 16 or not all(math.isfinite(v) for v in imu_xform):
            raise ValueError("imu_to_sensor_transform must contain 16 finite floats")

    init_id = int(initialization_id) & 0xFFFFFF
    profile = validate_lidar_profile(udp_profile_lidar)
    lidar_mode = _lidar_mode_str(w, safe_fps)
    return {
        "sensor_info": {
            "prod_line": str(prod_line),
            "prod_pn": "840-102145-C",
            "prod_sn": str(prod_sn),
            "base_pn": "840-102145-C",
            "base_sn": str(prod_sn),
            "image_rev": f"ousteros-image-prod-aries-{firmware_rev}",
            "build_rev": str(firmware_rev),
            "firmware_rev": str(firmware_rev),
            "proto_rev": "v1.1.1",
            "build_date": "2024-01-01T00:00:00Z",
            "status": "RUNNING",
            "initialization_id": init_id,
            "udp_profile_lidar": profile,
            "udp_profile_imu": IMU_PROFILE,
        },
        "calibration_status": {
            "reflectivity": {"valid": True, "timestamp": "2024-01-01T00:00:00Z"},
        },
        "config_params": {
            "udp_dest": str(udp_dest),
            "udp_port_lidar": int(udp_port_lidar),
            "udp_port_imu": int(udp_port_imu),
            "lidar_mode": lidar_mode,
            "udp_profile_lidar": profile,
            "udp_profile_imu": IMU_PROFILE,
            "columns_per_packet": cpp,
            "timestamp_mode": "TIME_FROM_INTERNAL_OSC",
            "operating_mode": "NORMAL",
            "azimuth_window": [0, 360000],
        },
        "lidar_data_format": {
            "pixels_per_column": h,
            "columns_per_frame": w,
            "columns_per_packet": cpp,
            "pixel_shift_by_row": [0] * h,
            "column_window": [0, w - 1],
            "udp_profile_lidar": profile,
            "udp_profile_imu": IMU_PROFILE,
            "fps": safe_fps,
        },
        "beam_intrinsics": {
            "beam_altitude_angles": alt_angles,
            "beam_azimuth_angles": az_angles,
            "lidar_origin_to_beam_origin_mm": 0.0,
            "beam_to_lidar_transform": list(_IDENTITY_4X4),
        },
        "lidar_intrinsics": {
            "lidar_to_sensor_transform": list(_IDENTITY_4X4),
        },
        "imu_intrinsics": {
            "imu_to_sensor_transform": imu_xform,
        },
    }


def normalize_scan_to_cw(
    scan: LidarScan, *, columns_per_packet: int = COLUMNS_PER_PACKET
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    tuple[float, ...],
    tuple[float, ...],
]:
    """Check ``scan`` and orient columns to Ouster's clockwise encoder convention.

    Ouster lookup tables assign measurement index ``m`` to sensor FLU azimuth
    ``-2*pi * m / W - deg2rad(beam_azimuth_angles[r])``. Scans authored clockwise already match
    this index order; counter-clockwise scans reorder columns by ``(-m) % W`` so every beam
    reconstructs at its exact 3D sensor-frame point without mirroring the Y axis.

    Returns:
        ``(ranges_m, col_timestamps_ns, intensity, near_ir, beam_altitude_angles, beam_azimuth_angles)``.

    Raises:
        ValueError: Array shapes disagree or ``W`` isn't evenly divisible by ``columns_per_packet``.
    """
    ranges = np.asarray(scan.ranges_m, dtype=np.float32)
    if ranges.ndim != 2:
        raise ValueError(f"LidarScan.ranges_m must be 2-D (H, W), got shape {ranges.shape}")
    h, w = ranges.shape
    if h < 1:
        raise ValueError(f"LidarScan must have at least 1 channel, got shape {ranges.shape}")
    if columns_per_packet < 1 or w < columns_per_packet or w % columns_per_packet != 0:
        raise ValueError(
            f"LidarScan width ({w}) must be a positive multiple of columns_per_packet ({columns_per_packet})"
        )

    elev = np.asarray(scan.elevation_deg, dtype=np.float64).reshape(-1)
    if elev.shape != (h,):
        raise ValueError(f"LidarScan.elevation_deg shape {elev.shape} disagrees with H={h}")
    if not np.all(np.isfinite(elev)):
        raise ValueError("LidarScan.elevation_deg must contain only finite angles")
    az = np.asarray(scan.azimuth_deg, dtype=np.float64).reshape(-1)
    if az.shape != (w,):
        raise ValueError(f"LidarScan.azimuth_deg shape {az.shape} disagrees with W={w}")
    if not np.all(np.isfinite(az)):
        raise ValueError("LidarScan.azimuth_deg must contain only finite angles")
    col_ts = np.asarray(scan.col_timestamps_ns, dtype=np.int64).reshape(-1)
    if col_ts.shape != (w,):
        raise ValueError(f"LidarScan.col_timestamps_ns shape {col_ts.shape} disagrees with W={w}")

    az_offset: np.ndarray | None = None
    if scan.azimuth_offset_deg is not None:
        az_offset = np.asarray(scan.azimuth_offset_deg, dtype=np.float64).reshape(-1)
        if az_offset.shape != (h,):
            raise ValueError(f"LidarScan.azimuth_offset_deg shape {az_offset.shape} disagrees with H={h}")
        if not np.all(np.isfinite(az_offset)):
            raise ValueError("LidarScan.azimuth_offset_deg must contain only finite angles")

    intensity: np.ndarray | None = None
    if scan.intensity is not None:
        intensity = np.asarray(scan.intensity)
        if intensity.shape != (h, w):
            raise ValueError(f"LidarScan.intensity shape {intensity.shape} disagrees with {(h, w)}")

    near_ir: np.ndarray | None = None
    if scan.near_ir is not None and scan.ambient is not None:
        nir_arr, amb_arr = np.asarray(scan.near_ir), np.asarray(scan.ambient)
        if nir_arr.shape != (h, w) or amb_arr.shape != (h, w):
            raise ValueError(f"LidarScan ambient/near_ir shape disagrees with {(h, w)}")
        if not np.array_equal(nir_arr, amb_arr, equal_nan=True):
            raise ValueError("LidarScan specifies both near_ir and ambient with differing values")
        near_ir = nir_arr
    elif scan.near_ir is not None:
        near_ir = np.asarray(scan.near_ir)
        if near_ir.shape != (h, w):
            raise ValueError(f"LidarScan.near_ir shape {near_ir.shape} disagrees with {(h, w)}")
    elif scan.ambient is not None:
        near_ir = np.asarray(scan.ambient)
        if near_ir.shape != (h, w):
            raise ValueError(f"LidarScan.ambient shape {near_ir.shape} disagrees with {(h, w)}")

    # Check that all column azimuths match a uniform 360-degree clockwise or counter-clockwise grid.
    step_deg = ((float(az[1]) - float(az[0]) + 180.0) % 360.0) - 180.0 if w >= 2 else -360.0
    if w >= 2:
        if step_deg == 0.0:
            raise ValueError("LidarScan.azimuth_deg must advance uniformly across a full 360-degree revolution")
        sign = 1.0 if step_deg > 0.0 else -1.0
        expected_az = float(az[0]) + sign * np.arange(w, dtype=np.float64) * (360.0 / w)
        az_err = ((az - expected_az + 180.0) % 360.0) - 180.0
        max_err = float(np.max(np.abs(az_err)))
        if max_err > _AZIMUTH_GRID_TOL_DEG:
            raise ValueError(
                "LidarScan.azimuth_deg must form a uniform 360-degree encoder grid "
                f"(max column deviation {max_err:.3f} deg > {_AZIMUTH_GRID_TOL_DEG} deg)"
            )
    if step_deg > 0.0:
        idx = (-np.arange(w, dtype=np.int64)) % w
        ranges = ranges[:, idx]
        col_ts = col_ts[idx]
        if intensity is not None:
            intensity = intensity[:, idx]
        if near_ir is not None:
            near_ir = near_ir[:, idx]

    start_az = float(az[0])
    # Ouster XYZLut evaluates azimuth = -2*pi*m/W - beam_azimuth_angles[r].
    if az_offset is not None:
        beam_az = tuple(-(start_az + float(off)) for off in az_offset)
    else:
        beam_az = tuple(-start_az for _ in range(h))
    beam_alt = tuple(float(v) for v in elev)
    return ranges, col_ts, intensity, near_ir, beam_alt, beam_az


def _encode_return(
    ranges_cw: np.ndarray,
    intensity_cw: np.ndarray | None,
    signals_cw: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode one return grid into ``(range_mm: uint32, reflectivity: uint8, signal: uint16)``."""
    finite_pos = np.isfinite(ranges_cw) & (ranges_cw > 0.0)
    mm_float = np.where(finite_pos, ranges_cw.astype(np.float64) * 1000.0, 0.0)
    range_mm = np.clip(np.rint(mm_float), 0.0, float(MAX_RANGE_MM)).astype(np.uint32) & np.uint32(MAX_RANGE_MM)
    has_hit = range_mm > 0
    if intensity_cw is None:
        reflectivity = np.where(has_hit, np.uint8(128), np.uint8(0))
        default_sig = np.where(has_hit, np.uint16(1000), np.uint16(0))
    else:
        vals = np.where(has_hit & np.isfinite(intensity_cw), np.maximum(intensity_cw.astype(np.float64), 0.0), 0.0)
        reflectivity = np.clip(np.rint(vals), 0.0, 255.0).astype(np.uint8)
        default_sig = np.clip(np.rint(vals), 0.0, 65535.0).astype(np.uint16)
    if signals_cw is None:
        signal = default_sig
    else:
        svals = np.where(has_hit & np.isfinite(signals_cw), np.maximum(signals_cw.astype(np.float64), 0.0), 0.0)
        signal = np.clip(np.rint(svals), 0.0, 65535.0).astype(np.uint16)
    return range_mm, reflectivity, signal


def _pack_normalized_lidar_packets(
    ranges_cw: np.ndarray,
    col_ts_cw: np.ndarray,
    intensity_cw: np.ndarray | None,
    near_ir_cw: np.ndarray | None,
    *,
    frame_id: int,
    init_id: int,
    prod_sn: int,
    columns_per_packet: int = COLUMNS_PER_PACKET,
    udp_profile_lidar: str = LIDAR_PROFILE,
    ranges2_cw: np.ndarray | None = None,
    intensities2_cw: np.ndarray | None = None,
    signals2_cw: np.ndarray | None = None,
) -> list[bytes]:
    """Pack already-checked clockwise scan arrays into Firmware 3.x UDP packet payloads."""
    profile = validate_lidar_profile(udp_profile_lidar)
    h, w = ranges_cw.shape
    range_mm, reflectivity, signal = _encode_return(ranges_cw, intensity_cw)
    if near_ir_cw is None:
        near_ir = np.zeros((h, w), dtype=np.uint16)
    else:
        nir_vals = np.where(np.isfinite(near_ir_cw), np.maximum(near_ir_cw.astype(np.float64), 0.0), 0.0)
        near_ir = np.clip(np.rint(nir_vals), 0.0, 65535.0).astype(np.uint16)

    cols = np.zeros(w, dtype=_column_dtype(h, profile))
    cols["timestamp"] = np.maximum(col_ts_cw, 0).astype(np.uint64)
    cols["measurement_id"] = np.arange(w, dtype=np.uint16)
    cols["status"] = np.uint16(0x0001)
    ch = cols["channels"]
    if profile == LIDAR_PROFILE_DUAL:
        ch["range_rfl1"] = (range_mm | (reflectivity.astype(np.uint32) << np.uint32(24))).T
        if ranges2_cw is not None:
            r2_mm, rfl2, sig2 = _encode_return(ranges2_cw, intensities2_cw, signals2_cw)
            ch["range_rfl2"] = (r2_mm | (rfl2.astype(np.uint32) << np.uint32(24))).T
            ch["signal2"] = sig2.T
        ch["signal1"] = signal.T
        ch["near_ir"] = near_ir.T
    else:
        ch["range_mm"] = range_mm.T
        ch["reflectivity"] = reflectivity.T
        ch["signal"] = signal.T
        ch["near_ir"] = near_ir.T

    header = bytearray(PACKET_HEADER_BYTES)
    struct.pack_into("<HH", header, 0, 1, int(frame_id) & 0xFFFF)
    header[4:7] = (int(init_id) & 0xFFFFFF).to_bytes(3, "little")
    header[7:12] = (int(prod_sn) & 0xFFFFFFFFFF).to_bytes(5, "little")
    header_bytes = bytes(header)

    packets: list[bytes] = []
    for start in range(0, w, columns_per_packet):
        body = cols[start : start + columns_per_packet].tobytes()
        packets.append(header_bytes + body + _ZERO_FOOTER)
    return packets


def _normalize_dual_cw(
    scan: LidarScan, h: int, w: int
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Check and orient optional second-return arrays to Ouster's clockwise column order."""
    az = np.asarray(scan.azimuth_deg, dtype=np.float64).reshape(-1)
    step_deg = ((float(az[1]) - float(az[0]) + 180.0) % 360.0) - 180.0 if w >= 2 else -360.0
    idx = ((-np.arange(w, dtype=np.int64)) % w) if step_deg > 0.0 else None

    def _orient(arr: np.ndarray | None, label: str, dtype: Any | None = None) -> np.ndarray | None:
        if arr is None:
            return None
        out = np.asarray(arr, dtype=dtype) if dtype is not None else np.asarray(arr)
        if out.shape != (h, w):
            raise ValueError(f"LidarScan.{label} shape {out.shape} disagrees with {(h, w)}")
        return out[:, idx] if idx is not None else out

    return (
        _orient(scan.ranges2_m, "ranges2_m", np.float32),
        _orient(scan.intensities2, "intensities2"),
        _orient(scan.signals2, "signals2"),
    )


def pack_lidar_packets(
    scan: LidarScan,
    *,
    frame_id: int,
    init_id: int,
    prod_sn: int,
    columns_per_packet: int = COLUMNS_PER_PACKET,
    udp_profile_lidar: str = LIDAR_PROFILE,
) -> list[bytes]:
    """Pack one :class:`~nexus_uav.LidarScan` into Firmware 3.x single- or dual-return UDP packets.

    Args:
        scan: Structured sensor-frame lidar scan whose width is divisible by ``columns_per_packet``.
        frame_id: Wrapping 16-bit scan frame counter.
        init_id: 24-bit initialization identifier matching metadata ``sensor_info.initialization_id``.
        prod_sn: 40-bit integer serial number matching metadata ``sensor_info.prod_sn``.
        columns_per_packet: Columns packed per packet (default 16).
        udp_profile_lidar: Ouster Firmware 3.x profile (``RNG19_RFL8_SIG16_NIR16`` or
            ``RNG19_RFL8_SIG16_NIR16_DUAL``).

    Returns:
        List of ``W // columns_per_packet`` little-endian UDP payload byte strings.

    Raises:
        ValueError: ``scan`` dimensions/shapes or ``udp_profile_lidar`` are invalid.
    """
    profile = validate_lidar_profile(udp_profile_lidar)
    ranges_cw, col_ts_cw, intensity_cw, near_ir_cw, _alt, _az = normalize_scan_to_cw(
        scan, columns_per_packet=columns_per_packet
    )
    h, w = ranges_cw.shape
    r2_cw, i2_cw, s2_cw = _normalize_dual_cw(scan, h, w) if profile == LIDAR_PROFILE_DUAL else (None, None, None)
    return _pack_normalized_lidar_packets(
        ranges_cw,
        col_ts_cw,
        intensity_cw,
        near_ir_cw,
        frame_id=frame_id,
        init_id=init_id,
        prod_sn=prod_sn,
        columns_per_packet=columns_per_packet,
        udp_profile_lidar=profile,
        ranges2_cw=r2_cw,
        intensities2_cw=i2_cw,
        signals2_cw=s2_cw,
    )


def pack_imu_packet(
    timestamp_ns: int,
    accel_frd_mps2: Sequence[float],
    gyro_frd_rads: Sequence[float],
) -> bytes:
    """Pack one body-FRD IMU sample into a 48-byte Ouster ``LEGACY`` UDP packet in FLU axes.

    Converts FRD ``(x, y, z)`` to Ouster FLU ``(x, -y, -z)``, expresses linear acceleration in
    standard gravity ``g = 9.80665 m/s^2``, and expresses angular velocity in degrees per second.

    Args:
        timestamp_ns: Sample timestamp in non-negative integer nanoseconds.
        accel_frd_mps2: Three-element specific force ``(ax, ay, az)`` in m/s^2 (body FRD).
        gyro_frd_rads: Three-element angular rate ``(gx, gy, gz)`` in rad/s (body FRD).

    Returns:
        A 48-byte little-endian ``LEGACY`` IMU UDP packet payload.
    """
    ts = max(0, int(timestamp_ns))
    la_x = float(accel_frd_mps2[0]) / STANDARD_GRAVITY
    la_y = -float(accel_frd_mps2[1]) / STANDARD_GRAVITY
    la_z = -float(accel_frd_mps2[2]) / STANDARD_GRAVITY
    av_x = math.degrees(float(gyro_frd_rads[0]))
    av_y = math.degrees(-float(gyro_frd_rads[1]))
    av_z = math.degrees(-float(gyro_frd_rads[2]))
    return struct.pack("<QQQffffff", ts, ts, ts, la_x, la_y, la_z, av_x, av_y, av_z)


__all__ = [
    "CHANNEL_BLOCK_BYTES",
    "CHANNEL_BLOCK_BYTES_DUAL",
    "COLUMNS_PER_PACKET",
    "COLUMN_HEADER_BYTES",
    "DEFAULT_PROD_LINE",
    "DEFAULT_PROD_SN",
    "FIRMWARE_REV",
    "IMU_PACKET_BYTES",
    "IMU_PROFILE",
    "LIDAR_PROFILE",
    "LIDAR_PROFILES",
    "LIDAR_PROFILE_DUAL",
    "MAX_RANGE_MM",
    "PACKET_FOOTER_BYTES",
    "PACKET_HEADER_BYTES",
    "STANDARD_GRAVITY",
    "build_sensor_metadata",
    "lidar_packet_size",
    "normalize_scan_to_cw",
    "pack_imu_packet",
    "pack_lidar_packets",
    "parse_prod_sn",
    "validate_lidar_profile",
]
