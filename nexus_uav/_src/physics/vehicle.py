import logging
from pathlib import Path
from typing import Any

import newton
import warp as wp

from nexus_uav._src.core import logger
from nexus_uav._src.usd.reader import StageData, open_stage


class VehicleUsd:
    """Generic Universal Scene Description (USD) articulated body asset loader for :class:`NewtonPhysics`.

    The resolved, content-addressed and sha-verified USD path arrives as ``cfg['usd_path']``. In
    production that path comes from :mod:`nexus_uav._src.config`'s resolver, so the *same* USD asset serves
    every consumer: the standalone runtime via ``ModelBuilder.add_usd``, the in-process render stage for
    RTX sensors, and the Isaac Lab RL app via ``UsdFileCfg``. ``add_usd`` reads geometry, mass, inertia
    and joints natively without assuming any specific vehicle archetype.

    Start pose: ``cfg['spawn_pos']``; the default is support-height placement, where the lowest point
    of the USD bounds in the start attitude lands 1 cm off the ground. Orientation defaults to the
    Forward-Right-Down (FRD) flip, 180° about X; override with ``cfg['spawn_att']``, a ``wp.quat``, when
    an asset uses another body frame.
    """

    def __init__(
        self,
        cfg: dict,
        *,
        stage: Any = None,
        stage_data: StageData | None = None,
        resolved: Any = None,
    ):
        self.cfg = cfg
        self.stage = stage_data.stage if (stage is None and stage_data is not None) else stage
        self.stage_data = stage_data
        self.rotors: tuple[Any, ...] | None = None
        self.resolved = resolved

    def stage_source(self) -> StageData | Any:
        """Return the strongest already-open USD source for single-pass readers, falling back to ``usd_path``."""
        return (
            self.stage_data
            if self.stage_data is not None
            else (self.stage if self.stage is not None else self.cfg["usd_path"])
        )

    @staticmethod
    def _ground_spawn(usd_path, att, *, stage: Any = None, cache_dir: str | Path | None = None) -> tuple:
        """Support-height placement: place the base so the model's lowest point, its USD bounds
        rotated into the start attitude, touches the ground plane. This is the conventional
        floating-base placement, a bounds-based snap to ground, for any vehicle USD. Replaces the old
        fixed 2 m drop; the contact settle then only seats the feet instead of breaking a fall.
        """
        from pxr import Gf, Usd, UsdGeom

        try:
            opened = stage if stage is not None else open_stage(usd_path, cache_dir=cache_dir)
            root = opened.GetDefaultPrim() or opened.GetPseudoRoot()
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
            rng = cache.ComputeWorldBound(root).ComputeAlignedRange()
            if rng.IsEmpty():  # no boundable prim of a rendered purpose: as unreadable bounds
                return (0.0, 0.0, 2.0)
            lo, hi = rng.GetMin(), rng.GetMax()
            rot = Gf.Rotation(Gf.Quatd(float(att[3]), float(att[0]), float(att[1]), float(att[2])))
            min_z = min(
                rot.TransformDir(Gf.Vec3d(x, y, z))[2]
                for x in (lo[0], hi[0])
                for y in (lo[1], hi[1])
                for z in (lo[2], hi[2])
            )
            return (0.0, 0.0, -min_z + 0.01)  # lowest point 1 cm off the ground; settle seats contact
        except Exception:
            return (0.0, 0.0, 2.0)  # unreadable bounds: the old conservative drop

    def spawn_pose(self):
        """The resolved start pose, position and attitude: *the* one source of the placement. :meth:`build`
        consumes it. The default
        attitude is the FRD flip; the default position is support-height placement, :meth:`_ground_spawn`.
        """
        usd_path = self.cfg.get("usd_path")
        if self.stage is None:
            if not usd_path:
                raise FileNotFoundError("VehicleUsd requires cfg['usd_path'] (a resolved local USD path)")
            if not Path(usd_path).exists():
                raise FileNotFoundError(f"USD asset not found: {usd_path}")
        # FRD body → Newton Z-up world: rotors up plus the FRD sensor frame. See the class docstring.
        att = self.cfg.get("spawn_att", wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi))
        pos = self.cfg.get("spawn_pos") or self._ground_spawn(
            usd_path, att, stage=self.stage, cache_dir=self.cfg.get("cache_dir")
        )
        return pos, att

    def build(self, builder: newton.ModelBuilder) -> None:
        pos, att = self.spawn_pose()
        usd_path = self.cfg.get("usd_path")
        source = self.stage if self.stage is not None else str(usd_path)
        xform = wp.transform(wp.vec3(*pos), att)

        n0 = builder.joint_count
        builder.add_usd(source, xform=xform, floating=True)

        # Guard: a free-flying drone needs a free base joint. `floating=True` only adds one for a
        # root body that isn't already joint-connected to the world, so a USD that authors a fixed
        # world->base joint, a common "fix base link" export, silently yields a vehicle with zero
        # degrees of freedom, pinned to the ground. Fail loudly instead of shipping a dead sim.
        added = [int(t) for t in builder.joint_type[n0:]]
        if int(newton.JointType.FREE) not in added:
            raise ValueError(
                f"USD {usd_path!r} did not yield a floating base: no FREE base joint was created "
                f"(joint types added: {added}). The vehicle would be pinned to the world and cannot "
                f"fly. Re-export the USD with a free/floating base (no fixed world->base joint)."
            )

    def model_debug_print(self, model: newton.Model) -> None:
        if not logger.isEnabledFor(logging.DEBUG):
            return
        masses = model.body_mass.numpy()
        inertias = model.body_inertia.numpy()
        for i, key in enumerate(model.body_label):
            logger.debug(f"Body {i} ({key}): mass = {masses[i]}, inertia =\n{inertias[i]}")
