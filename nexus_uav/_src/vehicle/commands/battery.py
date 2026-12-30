"""Battery pack component wrapping Newton's ``PowerSupplyBattery`` for ``NexusBatteryAPI``.

Sums the bus currents every connected Electronic Speed Controller (ESC) draws, advances Newton's
circuit battery model (open-circuit voltage table, internal resistance, coulomb
counting, and undervoltage/empty cutoffs), and publishes the settled ``bus_voltage``,
``pack_current``, ``state_of_charge``, and ``discharged_mah`` signals on the device so CUDA graphs
replay the full propulsion-plus-battery loop with zero host sync.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import warp as wp
from newton.actuators import PowerSupplyBattery

from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.signals import Signal, as_env_ids


@wp.kernel
def _zero_1d(buf: wp.array(dtype=float)):  # ty: ignore[invalid-type-form]
    buf[wp.tid()] = 0.0


@wp.kernel
def _accum_1d(src: wp.array(dtype=float), dst: wp.array(dtype=float)):  # ty: ignore[invalid-type-form]
    e = wp.tid()
    dst[e] = dst[e] + wp.max(src[e], 0.0)


@wp.kernel
def _commit_battery_state(
    next_soc: wp.array(dtype=wp.float64),  # ty: ignore[invalid-type-form]
    next_cutoff: wp.array(dtype=wp.int32),  # ty: ignore[invalid-type-form]
    capacity_mah: wp.float64,
    cur_soc: wp.array(dtype=wp.float64),  # ty: ignore[invalid-type-form]
    cur_cutoff: wp.array(dtype=wp.int32),  # ty: ignore[invalid-type-form]
    bus_voltage: wp.array(dtype=wp.float32),  # ty: ignore[invalid-type-form]
    pack_current: wp.array(dtype=wp.float32),  # ty: ignore[invalid-type-form]
    soc_out: wp.array(dtype=wp.float32),  # ty: ignore[invalid-type-form]
    discharged_mah: wp.array(dtype=wp.float32),  # ty: ignore[invalid-type-form]
):
    """Commit double-buffered Newton battery state, enforce zero current on cutoff, and publish charge."""
    e = wp.tid()
    s = next_soc[e]
    disconnected = cur_cutoff[e] != 0 or next_cutoff[e] != 0
    cur_soc[e] = s
    cur_cutoff[e] = next_cutoff[e]
    if disconnected:
        bus_voltage[e] = 0.0
        pack_current[e] = 0.0
    else:
        bus_voltage[e] = wp.max(bus_voltage[e], 0.0)
    soc_out[e] = wp.float32(s)
    discharged_mah[e] = wp.float32(wp.max(wp.float64(1.0) - s, wp.float64(0.0)) * capacity_mah)


@wp.kernel
def _reset_pack_state(
    env_ids: wp.array(dtype=wp.int32),  # ty: ignore[invalid-type-form]
    initial_soc: wp.float64,
    initial_voltage: wp.float32,
    initial_cutoff: wp.int32,
    soc: wp.array(dtype=wp.float64),  # ty: ignore[invalid-type-form]
    cutoff: wp.array(dtype=wp.int32),  # ty: ignore[invalid-type-form]
    pol: wp.array2d(dtype=wp.float32),  # ty: ignore[invalid-type-form]
    voltage: wp.array(dtype=wp.float32),  # ty: ignore[invalid-type-form]
    current: wp.array(dtype=wp.float32),  # ty: ignore[invalid-type-form]
):
    e = env_ids[wp.tid()]
    soc[e] = initial_soc
    cutoff[e] = initial_cutoff
    voltage[e] = initial_voltage
    current[e] = 0.0
    for k in range(pol.shape[1]):
        pol[e, k] = 0.0


@wp.kernel
def _reset_battery_outputs(
    env_ids: wp.array(dtype=wp.int32),  # ty: ignore[invalid-type-form]
    initial_soc: wp.float32,
    initial_voltage: wp.float32,
    initial_discharged_mah: wp.float32,
    bus_voltage: wp.array(dtype=wp.float32),  # ty: ignore[invalid-type-form]
    pack_current: wp.array(dtype=wp.float32),  # ty: ignore[invalid-type-form]
    soc_out: wp.array(dtype=wp.float32),  # ty: ignore[invalid-type-form]
    discharged_mah: wp.array(dtype=wp.float32),  # ty: ignore[invalid-type-form]
):
    e = env_ids[wp.tid()]
    bus_voltage[e] = initial_voltage
    pack_current[e] = 0.0
    soc_out[e] = initial_soc
    discharged_mah[e] = initial_discharged_mah


def _as_float(path: str, name: str, value: Any) -> float:
    """Convert a pack parameter to ``float``, rejecting booleans."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{path}: {name} must be a number, got {value!r}")
    return float(value)


def _parse_ocv_curve(path: str, ocv_curve: Sequence[Any]) -> tuple[list[float], list[float]]:
    """Parse ``(charge_fraction, volts)`` pairs from ``nexus:ocvCurve`` into charge and voltage lists."""
    entries = list(ocv_curve)
    if len(entries) < 2:
        raise ValueError(f"{path}: ocv_curve must contain at least 2 (charge, voltage) pairs")
    charges: list[float] = []
    volts: list[float] = []
    for entry in entries:
        try:
            pair = list(entry)
        except TypeError as exc:
            raise ValueError(f"{path}: each ocv_curve entry must be a (charge, voltage) pair, got {entry!r}") from exc
        if len(pair) != 2:
            raise ValueError(f"{path}: each ocv_curve entry must have length 2, got {entry!r}")
        charges.append(_as_float(path, "ocv_curve charge", pair[0]))
        volts.append(_as_float(path, "ocv_curve voltage", pair[1]))
    if any(not (math.isfinite(v) and v > 0.0) for v in volts):
        raise ValueError(f"{path}: ocv_curve voltages must all be finite and positive, got {volts!r}")
    return charges, volts


class Battery(Component):
    """Circuit battery pack backed by Newton's ``PowerSupplyBattery``.

    Reads the ``bus_current`` list signal emitted by connected ESCs, integrates state of charge and
    terminal voltage ``V_bus = U_oc(soc) - R_int * I_bus`` per physics substep, and publishes
    ``bus_voltage``, ``pack_current``, ``state_of_charge``, and ``discharged_mah``.

    Args:
        model: Finalized Newton model used to infer Warp device and ``world_count``.
        path: Universal Scene Description (USD) prim path of the battery scope.
        capacity: Pack capacity in ampere-hours (``nexus:capacity``); must be positive.
        internal_resistance: Pack series resistance in ohms (``nexus:internalResistance``).
        ocv_curve: Sequence of ``(charge_fraction, volts)`` pairs (``nexus:ocvCurve``): charge
            fractions must be strictly ascending from ``0.0`` to ``1.0``, and voltages finite,
            positive, and non-decreasing.
        initial_charge: Initial state of charge in ``[0, 1]`` (``nexus:initialCharge``).
        min_voltage: Undervoltage cutoff in volts (``nexus:minVoltage``); ``0`` disables cutoff.
        num_envs: Number of parallel environments, or ``None`` to infer from ``model``.

    Raises:
        ValueError: Any pack parameter or open-circuit voltage curve entry is out of range.
    """

    role = "command"

    @classmethod
    def from_usd(cls, ctx, attrs):
        """Construct the battery component from its :class:`~nexus_uav.BuildContext` and schema attributes."""
        return cls(ctx.model, ctx.prim_path, num_envs=ctx.num_envs, **attrs)

    def __init__(
        self,
        model: Any,
        path: str,
        *,
        capacity: float = 0.0,
        internal_resistance: float = 0.0,
        ocv_curve: Sequence[Any] = ((0.0, 19.2), (1.0, 25.2)),
        initial_charge: float = 1.0,
        min_voltage: float = 0.0,
        num_envs: int | None = None,
    ) -> None:
        self.path = str(path)
        self.name = self.path.rsplit("/", 1)[-1].lower() or "battery"
        raw_worlds = getattr(model, "world_count", None) if model is not None else None
        world_count = None if raw_worlds is None else max(int(raw_worlds), 1)
        resolved = (1 if world_count is None else world_count) if num_envs is None else num_envs
        if isinstance(resolved, bool) or not isinstance(resolved, int) or resolved < 1:
            raise ValueError(f"num_envs must be an integer >= 1, got {resolved!r}")
        if world_count is not None and world_count > 1 and resolved != world_count:
            raise ValueError(f"{path}: num_envs={resolved} does not match model.world_count={world_count}")
        self.num_envs = resolved
        cap = _as_float(path, "capacity", capacity)
        charges, volts = _parse_ocv_curve(path, ocv_curve)
        r_int = _as_float(path, "internal_resistance", internal_resistance)
        if not (math.isfinite(r_int) and r_int >= 0.0):
            raise ValueError(f"{path}: internal_resistance must be finite and non-negative, got {r_int:g}")
        min_v = _as_float(path, "min_voltage", min_voltage)
        if not (math.isfinite(min_v) and min_v >= 0.0):
            raise ValueError(f"{path}: min_voltage must be finite and non-negative, got {min_v:g}")
        init_soc = _as_float(path, "initial_charge", initial_charge)

        spec = PowerSupplyBattery.resolve_arguments(
            {
                "capacity_ah": cap,
                "resistance": r_int,
                "ocv_state_of_charge": charges,
                "ocv_voltage": volts,
                "initial_state_of_charge": init_soc,
                "min_voltage": min_v,
            }
        )
        if min_v == 0.0:
            # Newton trips undervoltage cutoff whenever settled voltage falls below min_voltage;
            # -inf truly disables undervoltage cutoff while _commit_battery_state clamps output at 0 V.
            spec["min_voltage"] = -math.inf
        device = getattr(model, "device", None)
        stacked = PowerSupplyBattery.stack([spec] * self.num_envs, device=device)
        self._pack = PowerSupplyBattery(
            **stacked,
            load_start=wp.zeros(self.num_envs + 1, dtype=wp.int32, device=device),
            loads=wp.empty(0, dtype=wp.int32, device=device),
        )
        self._device = self._pack.device
        self._state_cur = self._pack.state()
        self._state_next = self._pack.state()
        self._zero_conductance = wp.zeros(self.num_envs, dtype=float, device=self._device)
        self._zero_load_v = wp.zeros(self.num_envs, dtype=float, device=self._device)
        self._all_env_ids = wp.array(np.arange(self.num_envs, dtype=np.int32), dtype=wp.int32, device=self._device)
        self.capacity = cap
        self.internal_resistance = r_int
        self._initial_soc = init_soc
        ocv_init = float(np.interp(self._initial_soc, charges, volts))
        if self._initial_soc <= 0.0:
            self._initial_cutoff = int(PowerSupplyBattery.Cutoff.EMPTY)
            self._initial_voltage = 0.0
        elif min_v > 0.0 and ocv_init < min_v:
            self._initial_cutoff = int(PowerSupplyBattery.Cutoff.UNDERVOLTAGE)
            self._initial_voltage = 0.0
        else:
            self._initial_cutoff = int(PowerSupplyBattery.Cutoff.NONE)
            self._initial_voltage = ocv_init
        self._capacity_mah = cap * 1000.0
        self._initial_discharged_mah = max(1.0 - self._initial_soc, 0.0) * self._capacity_mah

        self.bus_currents = Signal("bus_current", list[wp.float32], shape=(self.num_envs,), default=())
        self.bus_voltage = Signal(
            "bus_voltage",
            wp.float32,
            shape=(self.num_envs,),
            default=np.full((self.num_envs,), self._initial_voltage, dtype=np.float32),
        )
        self.pack_current = Signal("pack_current", wp.float32, shape=(self.num_envs,))
        self.state_of_charge = Signal(
            "state_of_charge",
            wp.float32,
            shape=(self.num_envs,),
            default=np.full((self.num_envs,), self._initial_soc, dtype=np.float32),
        )
        self.discharged_mah = Signal(
            "discharged_mah",
            wp.float32,
            shape=(self.num_envs,),
            default=np.full((self.num_envs,), self._initial_discharged_mah, dtype=np.float32),
        )
        if self._initial_cutoff != int(PowerSupplyBattery.Cutoff.NONE):
            self.on_reset()

    def _step(self, dt: float) -> None:
        wp.launch(_zero_1d, dim=self.num_envs, inputs=(self.pack_current.buffer,), device=self._device)
        for current_buf in self.bus_currents.buffer or ():
            wp.launch(
                _accum_1d,
                dim=self.num_envs,
                inputs=(current_buf, self.pack_current.buffer),
                device=self._device,
            )
        self._pack.advance(
            self.pack_current.buffer,
            self._zero_conductance,
            self._zero_load_v,
            self._state_cur,
            self._state_next,
            self.bus_voltage.buffer,
            float(dt),
        )
        wp.launch(
            _commit_battery_state,
            dim=self.num_envs,
            inputs=(
                self._state_next.state_of_charge,
                self._state_next.cutoff,
                wp.float64(self._capacity_mah),
                self._state_cur.state_of_charge,
                self._state_cur.cutoff,
                self.bus_voltage.buffer,
                self.pack_current.buffer,
                self.state_of_charge.buffer,
                self.discharged_mah.buffer,
            ),
            device=self._device,
        )

    def on_reset(self, env_ids=None) -> None:
        """Reset battery state of charge, cutoff latch, and published outputs for indexed environments."""
        ids = as_env_ids(env_ids, device=self._device, num_envs=self.num_envs)
        if ids is None:
            ids = self._all_env_ids
        if len(ids) == 0:
            return
        for st in (self._state_cur, self._state_next):
            wp.launch(
                _reset_pack_state,
                dim=len(ids),
                inputs=(
                    ids,
                    wp.float64(self._initial_soc),
                    wp.float32(self._initial_voltage),
                    wp.int32(self._initial_cutoff),
                    st.state_of_charge,
                    st.cutoff,
                    st.polarization_voltage,
                    st.voltage,
                    st.current,
                ),
                device=self._device,
            )
        if (
            self.bus_voltage.buffer is None
            or self.pack_current.buffer is None
            or self.state_of_charge.buffer is None
            or self.discharged_mah.buffer is None
        ):
            return
        out_device = self.bus_voltage.buffer.device
        out_ids = ids if out_device == ids.device else as_env_ids(ids, device=out_device)
        wp.launch(
            _reset_battery_outputs,
            dim=len(out_ids),
            inputs=(
                out_ids,
                wp.float32(self._initial_soc),
                wp.float32(self._initial_voltage),
                wp.float32(self._initial_discharged_mah),
                self.bus_voltage.buffer,
                self.pack_current.buffer,
                self.state_of_charge.buffer,
                self.discharged_mah.buffer,
            ),
            device=out_device,
        )

    def stages(self) -> list[Stage]:
        """One substep device stage, ``battery``, advancing Newton's ``PowerSupplyBattery`` and publishing ``bus_voltage``."""
        return [
            Stage(
                "battery",
                "device",
                lambda tick: self._step(tick.dt),
                reads=(self.bus_currents,),
                writes=(self.bus_voltage, self.pack_current, self.state_of_charge, self.discharged_mah),
            )
        ]


__all__ = ["Battery"]
