"""The render stage: one ovstage, one ovnewton stage binding and one ovrtx renderer per run, in the loop's process,
which every RTX sensor of the run requires by the name ``ovrtx``.

The build makes it once for a vehicle that declares an RTX sensor, as it makes a required peer, and its start
populates the stage from the run's scene and vehicle files, the scene shifted by its start as the physics shifts it
and the vehicle referenced at its own root prim so its prim paths match the physics model's labels.
The loop hands it to each RTX sensor at ``connect``, where the first sensor binds the model through
``ovnewton.attach_ovstage`` and each sensor asks for a render product of its own. At a tick where any sensor is due,
the first sensor's host stage does the tick's work: ``StageBinding.update_to_ovstage`` writes the body poses and joint
states to ovstage on the device, the renderer steps every product once with the elapsed sim time, and each due sensor
takes its output. So a frame shows the poses of the tick that asked for it.

ovnewton, ovstage and ovrtx are the extra ``nexus-uav[rtx]``; this module imports them only when a run starts the
stage, so a run with no RTX sensor loads none of them.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import ClassVar

import numpy as np

from nexus_uav._src.core import logger
from nexus_uav._src.core.cache_root import cache_root
from nexus_uav._src.peers import check_peer_attrs
from nexus_uav._src.usd.snapshot import open_isolated_stage

NAME = "ovrtx"
RENDER_MODE = "RealTimePathTracing"
LIDAR_SCHEMA = "NexusLidarAPI"  # the schema that declares a lidar, on an `OmniLidar` prim
SCAN_SCHEMA = "OmniSensorGenericLidarCoreAPI"  # what the renderer needs on that prim to scan it
EXTRA = "nexus-uav[rtx]"
# The render vars each output reads, by the name a sensor's `output` gives.
_VARS = {
    "color": (("LdrColor", "LdrColor"),),
    "radiance_depth": (("PtSelfIllumination", "PtSelfIllumination"), ("Depth", "DistanceToImagePlaneSD")),
    "points": (("PointCloud", "PointCloud"),),
}
# Without an external coordinate-frame override, ovrtx maps a lidar's sensor axes (+X forward, +Y left, +Z up)
# onto a camera prim's (-Z, -X, +Y) axes, spinning rotary scans about the prim's Y axis. Left-multiplying the
# authored row-vector mount matrix by this inverse restores the prim's own (+X, +Y, +Z) axes while keeping its
# translation unchanged.
_LIDAR_LOCAL_ALIGN = np.array(
    [
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
_LIDAR_LOCAL_ALIGN_INV = _LIDAR_LOCAL_ALIGN.T


def _inheriting_xform_descendants(prim) -> list[tuple[str, np.ndarray]]:
    """Return ``(path, local_matrix)`` for each first ``Xformable`` descendant inheriting ``prim``'s transform."""
    from pxr import Usd, UsdGeom

    predicate = Usd.TraverseInstanceProxies()
    descendants: list[tuple[str, np.ndarray]] = []
    stack = list(reversed(prim.GetFilteredChildren(predicate)))
    while stack:
        child = stack.pop()
        if not child.IsActive():
            continue
        xformable = UsdGeom.Xformable(child)
        if xformable:
            if not xformable.GetResetXformStack():
                descendants.append(
                    (str(child.GetPath()), np.array(xformable.GetLocalTransformation(), dtype=np.float64))
                )
        else:
            stack.extend(reversed(child.GetFilteredChildren(predicate)))
    return descendants


def _unique_root(taken: set[str], base: str = "/NexusScene") -> str:
    """Return `base` if it doesn't collide with any top-level prim in `taken`, else `base_1`, `base_2`, ..."""
    if base not in taken:
        return base
    i = 1
    while f"{base}_{i}" in taken:
        i += 1
    return f"{base}_{i}"


def applied(prim) -> list[str]:
    """The API schemas `prim` applies, by name, those this process holds no definition of included."""
    ops = prim.GetMetadata("apiSchemas")
    return list(ops.GetAddedOrExplicitItems()) if ops is not None else []


def keep_driver_cache(install: Path, keep: Path) -> None:
    """Link the driver's shader cache in ovrtx's install folder `install` to `keep`, which outlasts the environment.

    ovrtx sets no other path for the cache: it always writes to ``bin/cache/nv_shadercache`` under its install
    folder. A cache already there moves to `keep` when `keep` doesn't exist yet; otherwise this deletes it. A link
    that fails, as in an install folder the run can't write, leaves the cache where ovrtx keeps it.
    """
    link = install / "bin" / "cache" / "nv_shadercache"
    spare = link.with_name(f".{link.name}.{os.getpid()}")
    try:
        if link.is_dir() and not link.is_symlink():
            if keep.exists():
                shutil.rmtree(link)
            else:
                keep.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(link, keep)
        keep.mkdir(parents=True, exist_ok=True)  # a link to a folder since deleted would leave the driver none
        if link.is_symlink() and link.resolve() == keep.resolve():
            return
        link.parent.mkdir(parents=True, exist_ok=True)
        spare.symlink_to(keep, target_is_directory=True)
        os.replace(spare, link)  # one rename, so a run beside this one opens the old link or the new one
    except OSError as exc:
        spare.unlink(missing_ok=True)
        logger.warning(f"the driver's shader cache stays in {link}: {exc}")


def _product(scope: str, sensor: str, output: str, width: int, height: int) -> str:
    """The text of a render product over the prim at `sensor`, with the render vars `output` reads, under `scope`."""
    vars_ = _VARS[output]
    defs = "\n".join(
        f'        def RenderVar "{name}"\n        {{\n            uniform string sourceName = "{source}"\n'
        + ('            token[] channels = ["Coordinates", "Counts"]\n' if output == "points" else "")
        + "        }"
        for name, source in vars_
    )
    ordered = ", ".join(f"</{scope}/Vars/{name}>" for name, _ in vars_)
    camera = (
        ""
        if output == "points"
        else f"""        uint[] deviceIds = [0]
        token omni:rtx:background:source:type = "domeLight"
        token omni:rtx:rendermode = "{RENDER_MODE}"
        bool omni:rtx:rt:ecoMode:enabled = false
        token[] omni:rtx:waitForEvents = ["AllLoadingFinished", "OnlyOnFirstRequest"]
        uniform int2 resolution = ({width}, {height})
"""
    )
    schemas = "" if output == "points" else ' (prepend apiSchemas = ["OmniRtxSettingsCommonAdvancedAPI_1"])'
    return f"""#usda 1.0
(defaultPrim = "{scope}")
def Scope "{scope}"
{{
    def RenderProduct "RenderProduct"{schemas}
    {{
        rel camera = [<{sensor}>]
{camera}        rel orderedVars = [{ordered}]
    }}
    def "Vars"
    {{
{defs}
    }}
}}
"""


def _inspect_scene_stage(
    scene_file: str,
    vehicle_root: str,
    vehicle_top: set[str],
    *,
    cache_dir: str | Path | None = None,
) -> tuple[str | None, str | None]:
    """Read *scene_file* from an isolated on-disk snapshot and return ``(scene_root, scene_mount)``."""
    from pxr import Usd

    scene_stage = open_isolated_stage(scene_file, load_set=Usd.Stage.LoadNone, cache_dir=cache_dir)
    top_predicate = Usd.PrimIsActive & Usd.PrimIsDefined & ~Usd.PrimIsAbstract
    scene_top = {str(prim.GetPath()) for prim in scene_stage.GetPseudoRoot().GetFilteredChildren(top_predicate)}
    scene_default = scene_stage.GetDefaultPrim()
    scene_root = str(scene_default.GetPath()) if scene_default and scene_default.IsValid() else None
    scene_mount = None
    if vehicle_root in scene_top:
        if scene_root is None:
            raise ValueError(
                f"{scene_file}: collides with vehicle defaultPrim {vehicle_root} and holds no defaultPrim to reference"
            )
        scene_mount = _unique_root(vehicle_top)
    return scene_root, scene_mount


class RenderStage:
    """One run's render stage: the stage the RTX sensors render on and the renderer that draws it.

    The build makes it with the run's values and starts it before configured peers launch. Each RTX sensor hands
    itself to :meth:`add` at ``connect``, the loop calls :meth:`warm_up` against the settled initial state
    before waiting components connect, and each sensor calls :meth:`tick` from its host stage.

    Args:
        files: The scene description files the run reads; the stage reads its two roots by name instead.
        vehicle_file: The vehicle's root file, mounted at its own default prim so prim paths match the physics
            model's labels.
        scene_file: The scene's root file; ``None`` renders the vehicle alone. When the vehicle's default prim
            collides with a top-level prim of the scene, the vehicle opens as the root layer and the scene mounts
            under ``/NexusScene`` (or a free numbered sibling) so vehicle paths stay aligned with Newton.
        scene_start: The scene-frame point the run places at the world origin, which shifts the scene; ``None``
            shifts nothing.
        log_dir: The run's folder: the renderer's console goes to ``ovrtx/console.log`` in it. ``None`` leaves it
            where ovrtx puts it, in its own install folder.
        **run: The run's other values, its pin and its asset cache, which the stage needs none of.
    """

    name = NAME
    clock = "on_request"
    uses_instance = False
    internal_service: ClassVar[bool] = True
    allowed_attrs: ClassVar[frozenset[str]] = frozenset()

    @classmethod
    def from_usd(cls, ctx, attrs):
        """Construct the render stage from its :class:`~nexus_uav.BuildContext` and schema attributes."""
        check_peer_attrs(cls, attrs)
        return cls(
            list(ctx.files),
            vehicle_file=ctx.vehicle_file,
            scene_file=ctx.scene_file,
            scene_start=ctx.scene_start,
            log_dir=ctx.run_dir,
            cache_dir=ctx.cache_dir,
            stage=ctx.stage,
            **attrs,
        )

    def __init__(
        self,
        files: list = (),
        *,
        vehicle_file: str,
        scene_file: str | None = None,
        scene_start=None,
        log_dir=None,
        cache_dir=None,
        stage=None,
        **run,
    ) -> None:
        self.vehicle_file = str(vehicle_file)
        self.log_path = Path(log_dir) / NAME / "console.log" if log_dir is not None else None
        self.scene_file = str(scene_file) if scene_file else None
        self.scene_start = tuple(float(v) for v in (scene_start or (0.0, 0.0, 0.0)))
        self._cache_dir = cache_dir
        self._stage_hint = stage
        self.vehicle_stage = None  # the vehicle's own stage, which a sensor reads its prim from at connect
        self._ovnewton = self._ovrtx = self._ovstage = None
        self._stage = self._renderer = self._paths = self._binding = None
        self._ordinal = 0
        self._sealed = 0
        self._sensors: list = []
        self._products: dict = {}  # a sensor's product path, by the sensor
        self._last_t: float | None = None
        self._last_step = 0.0
        self._warm = False
        self._scans: dict = {}  # each lidar's points since its last due tick, by the lidar

    # -- the lifecycle the build and the loop drive ---------------------------------------------
    def start(self) -> None:
        """Open the vehicle, check every lidar can scan, keep the driver's shader cache under ``ovrtx/`` in the cache root,
        create the stage and the renderer, and populate the files.

        Raises:
            ValueError: A lidar's prim lacks the schema the renderer scans with, the vehicle holds no
                ``defaultPrim``, or a colliding scene holds no ``defaultPrim`` to mount; the message names the prim
                or file.
            ImportError: ovnewton, ovrtx or ovstage doesn't import; the message names the extra that brings them.
        """
        hint = self._stage_hint
        self._stage_hint = None
        self.vehicle_stage = (
            hint if hint is not None else open_isolated_stage(self.vehicle_file, cache_dir=self._cache_dir)
        )
        for prim in self.vehicle_stage.Traverse():
            names = applied(prim)
            if LIDAR_SCHEMA in names and SCAN_SCHEMA not in names:
                raise ValueError(
                    f"{prim.GetPath()}: the lidar's prim lacks {SCAN_SCHEMA}, which the renderer needs to scan it; "
                    "apply it on the prim"
                )
        from pxr import Usd

        vehicle_default = self.vehicle_stage.GetDefaultPrim()
        if not vehicle_default or not vehicle_default.IsValid():
            raise ValueError(f"{self.vehicle_file}: the vehicle's stage holds no defaultPrim")
        vehicle_root = str(vehicle_default.GetPath())
        top_predicate = Usd.PrimIsActive & Usd.PrimIsDefined & ~Usd.PrimIsAbstract
        vehicle_top = {
            str(prim.GetPath()) for prim in self.vehicle_stage.GetPseudoRoot().GetFilteredChildren(top_predicate)
        }
        scene_root, scene_mount = (
            _inspect_scene_stage(self.scene_file, vehicle_root, vehicle_top, cache_dir=self._cache_dir)
            if self.scene_file
            else (None, None)
        )
        os.environ.setdefault("OVRTX_SKIP_USD_CHECK", "1")  # ovrtx links its own USD, and this process holds usd-core
        try:
            import ovnewton
            import ovrtx
            import ovstage
        except ImportError as exc:
            raise ImportError(
                f"the RTX sensors render with ovnewton, ovrtx and ovstage; install {EXTRA} ({exc})"
            ) from exc
        from ovstage import PopulationDomain, population

        self._ovnewton, self._ovrtx, self._ovstage = ovnewton, ovrtx, ovstage
        # Opt out of ovrtx's background startup telemetry before creating the first renderer: avoids an
        # unencrypted startup HTTP post and any resolver hang at interpreter exit when offline.
        ovrtx.library_telemetry_opt_out()
        # Keep ovrtx's caches under the shared nexus cache root so shader caches outlast ephemeral venvs.
        ovrtx_cache = cache_root() / NAME
        ovrtx_cache.mkdir(parents=True, exist_ok=True)
        keep_driver_cache(Path(ovrtx.__file__).parent, ovrtx_cache / "nv_shadercache")
        ovrtx.register_schema_paths()
        ovnewton.register_usd_schemas()
        self._stage = ovstage.Stage(
            f"nexus.{os.getpid()}",
            config=ovstage.StageConfig(
                runtime_default_hierarchy_computation_model=ovstage.HierarchyComputationModel.GPU_INCREMENTAL
            ),
        )
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._renderer = ovrtx.Renderer(
            ovrtx.RendererConfig(
                log_level="warn",
                log_file_path=str(self.log_path) if self.log_path is not None else None,
                cache_root_path=str(ovrtx_cache),
                enable_crash_reporter=False,
                keep_system_alive=True,
                read_gpu_transforms=True,  # halves the step, measured
                motion_bvh=ovrtx.MotionBvh.DISABLE,  # a frame costs 7 ms, not 17 ms, once the props spin, measured
                texture_streaming_mode=ovrtx.TextureStreamingMode.SYNCHRONOUS,
            )
        )
        self._ordinal = 1
        descs = (population.Desc(domains=PopulationDomain.RENDERING), ovnewton.population_desc())
        if self.scene_file and scene_mount is not None:
            population.open_usd_with_desc(
                self._stage, self.vehicle_file, ordinal=self._ordinal, time=population.DEFAULT_TIME, descs=descs
            )
            population.add_usd_reference(self._stage, self.scene_file, scene_mount)
            population.apply_usd_changes(self._stage, ordinal=self._ordinal)
            scene_shift = scene_mount
        elif self.scene_file:
            population.open_usd_with_desc(
                self._stage, self.scene_file, ordinal=self._ordinal, time=population.DEFAULT_TIME, descs=descs
            )
            population.add_usd_reference(self._stage, self.vehicle_file, vehicle_root)
            population.apply_usd_changes(self._stage, ordinal=self._ordinal)
            scene_shift = scene_root
        else:
            population.open_usd_with_desc(
                self._stage, self.vehicle_file, ordinal=self._ordinal, time=population.DEFAULT_TIME, descs=descs
            )
            scene_shift = None
        self._stage.advance_write_floor(self._ordinal).wait()
        self._renderer.attach_ovstage(self._stage)
        self._paths = ovstage.PathDictionary(self._stage)
        self._sealed = self._ordinal
        if scene_shift is not None and any(self.scene_start):
            self._ordinal += 1
            shift = np.eye(4)
            shift[3, :3] = [-v for v in self.scene_start]
            self._write([scene_shift], "omni:resetXformStack", np.ones(1, dtype=np.bool_))
            self._write(
                [scene_shift], "omni:xform", self._matrices(shift[None]), semantic=ovstage.AttributeSemantic.MATRIX
            )
            self._stage.advance_write_floor(self._ordinal).wait()
            self._sealed = self._ordinal
        self._ordinal += 1
        logger.info(f"render stage up: {self.scene_file} + {self.vehicle_file}")

    def warm_up(self, state=None) -> None:
        """Commit the stage, optionally sync ``state``, and step the renderer three times with no sim time
        passing so shaders, textures, and ovnewton kernels compile before lockstep starts. Idempotent once
        warmed and a no-op when no sensor has added a render product yet.
        """
        if self._warm or not self._products:
            return
        if state is not None and self._binding is not None:
            self._binding.update_to_ovstage(state, ordinal=self._ordinal)
        self._stage.advance_write_floor(self._ordinal).wait()
        for _ in range(3):
            self._renderer.step(render_products=set(self._products.values()), delta_time=0.0, ordinal=self._ordinal)
        self._warm = True

    def alive(self) -> bool:
        """Whether the renderer is up: from the start until the stop."""
        return self._renderer is not None

    def receipt_config(self) -> dict[str, object]:
        """Return non-sensitive render stage settings for ``TestedConfig`` receipts."""
        return {}

    def artifacts(self) -> dict:
        """The renderer's console, under ``ovrtx_log``, once the run has one."""
        return {"ovrtx_log": str(self.log_path)} if self.log_path is not None else {}

    def stop(self) -> None:
        """Release the stage binding, the stage and the renderer. Idempotent, and never raises: it runs in teardown."""
        self._stage_hint = None
        self.vehicle_stage = None
        if self._renderer is None:
            return
        try:
            self._binding = None
            if self._paths is not None:
                self._paths.destroy()
            self._renderer.detach_ovstage()
            self._stage.destroy()
        except Exception as exc:
            logger.warning(f"render stage teardown: {exc}")
        finally:
            self._renderer.destroy()
            self._renderer = None

    # -- the sensors' side ----------------------------------------------------------------------
    def add(self, sensor) -> None:
        """Author `sensor`'s render product, frame rate, and lidar frame alignment, and bind the model via ovnewton on
        the first sensor.

        `sensor` gives ``path``, its prim's path on both the vehicle and render stages, ``name``, ``output``,
        ``width``, ``height``, ``rate``, ``mount``, ``model``, ``due(now_ns)`` and ``emit(arrays, t_shown)``.
        """
        ovstage, population = self._ovstage, self._population()
        if self._binding is None:
            self._binding = self._ovnewton.attach_ovstage(self._stage, model=sensor.model, ordinal=self._sealed)
        scope = f"Render_{sensor.name}"
        population.add_usd_reference_from_string(
            self._stage, _product(scope, sensor.path, sensor.output, sensor.width, sensor.height), f"/{scope}"
        )
        population.apply_usd_changes(self._stage, ordinal=self._ordinal)
        product = f"/{scope}/RenderProduct"
        # A reference drops a relationship that targets a prim outside it, so the stage writes the camera's here.
        self._write(
            [product], "camera", np.array([self._paths.intern_path(sensor.path).raw_id], dtype=np.uint64),
            is_array=True, semantic=ovstage.AttributeSemantic.RELATIONSHIP_PATH_ID,
        )  # fmt: skip
        if sensor.output == "points":
            # The renderer completes a scan when its clock passes a period of this rate. A camera authors none: the
            # renderer would hold its frame until a whole period had passed, so the first due tick would get none.
            if sensor.rate > 0.0:
                self._write([sensor.path], "omni:sensor:frameRate", np.array([[float(sensor.rate), 1.0]]))
            # World-frame points, as the lidar has always logged them.
            for attr, value in (("outputFrameOfReference", "WORLD"), ("elementsCoordsType", "CARTESIAN")):
                token = np.array([self._paths.intern_token(value).raw_id], dtype=np.uint64)
                self._write(
                    [sensor.path], f"omni:sensor:Core:{attr}", token, semantic=ovstage.AttributeSemantic.TOKEN_ID
                )
            # Align ovrtx's camera-convention sensor frame with the prim's own Z-up axes while keeping its local xform.
            prim = self.vehicle_stage.GetPrimAtPath(sensor.path) if self.vehicle_stage is not None else None
            if prim and prim.IsValid():
                from pxr import UsdGeom

                local_xform = np.array(UsdGeom.Xformable(prim).GetLocalTransformation(), dtype=np.float64)
            else:
                local_xform = np.asarray(sensor.mount, dtype=np.float64)
            self._write(
                [sensor.path],
                "omni:xform",
                self._matrices((_LIDAR_LOCAL_ALIGN @ local_xform)[None]),
                semantic=ovstage.AttributeSemantic.MATRIX,
            )
            # Counter-rotate the first inheriting Xformable descendants (including through scopes/instances)
            # so child geometry keeps its authored world pose.
            if prim and prim.IsValid():
                for child_path, child_local in _inheriting_xform_descendants(prim):
                    self._write(
                        [child_path],
                        "omni:xform",
                        self._matrices((child_local @ _LIDAR_LOCAL_ALIGN_INV)[None]),
                        semantic=ovstage.AttributeSemantic.MATRIX,
                    )
            self._scans[sensor] = []
        self._products[sensor] = product
        self._sensors.append(sensor)

    def tick(self, t, state) -> None:
        """At a tick where any sensor is due: sync the state via ovnewton, step every product once, hand each due
        sensor its output, stamped with the tick's sim time. A later call at the same sim time returns at once.
        """
        now = float(t.sim_time)
        if now == self._last_t:
            return  # a sibling sensor did this tick's work
        self._last_t = now
        due = [s for s in self._sensors if s.due(t.time_ns)]
        if not due:
            return
        if not self._warm:
            self.warm_up()
        self._ordinal += 1
        self._binding.update_to_ovstage(state, ordinal=self._ordinal)
        self._stage.advance_write_floor(self._ordinal).wait()
        products = self._renderer.step(
            render_products=set(self._products.values()), delta_time=max(now - self._last_step, 0.0),
            ordinal=self._ordinal,
        )  # fmt: skip
        self._last_step = now
        for lidar, points in self._scans.items():
            if self._products[lidar] in products:
                points.extend(self._points(products[self._products[lidar]], lidar, state))
        for sensor in due:
            if sensor.output == "points":
                scan = self._scans[sensor]
                self._scans[sensor] = []
                # A lidar gives nothing before its first scan completes, a period after the run's start.
                arrays = {"points": np.concatenate(scan)} if scan else {}
            else:
                product = self._products[sensor]
                if product not in products:
                    continue
                arrays = self._images(products[product], sensor.output, product.rsplit("/", 1)[0])
            if arrays:
                sensor.emit(arrays, now)
        del products  # the step's outputs, which the renderer frees once nothing holds them

    # -- inside ----------------------------------------------------------------------------------
    def _population(self):
        from ovstage import population

        return population

    def _matrices(self, mats: np.ndarray):
        flat = np.ascontiguousarray(mats, dtype=np.float64).reshape(-1)
        return self._ovstage.make_dltensor(flat, dtype=_matrix_type(self._ovstage), shape=[mats.shape[0]], ndim=1)

    def _write(self, paths, attr, tensors, *, is_array=False, semantic=0) -> None:
        listed = self._paths.create_path_list_from_strings(list(paths))
        query = self._stage.query_from_path_list(listed)
        self._stage.write_attribute(
            query, attr, ordinal=self._ordinal, tensors=tensors, is_array=is_array, semantic=int(semantic)
        ).wait()
        query.release().wait()
        self._paths.destroy_path_list(listed)

    def _images(self, product, output: str, scope: str) -> dict:
        """A camera's or a thermal camera's arrays from its product's newest frame, on the host; `scope` is the
        product's parent, which holds its render vars.
        """
        if not product.frames:
            return {}
        frame = product.frames[-1]
        out = {}
        for name, _ in _VARS[output]:
            var = frame.render_vars.get(f"{scope}/Vars/{name}")
            if var is None:
                continue
            with var.map(device=self._ovrtx.Device.CPU) as mapped:
                out[name] = np.array(np.from_dlpack(mapped))
        if output == "color" and "LdrColor" in out:
            return {"color": np.ascontiguousarray(out["LdrColor"][..., :3])}
        if output == "radiance_depth" and "PtSelfIllumination" in out:
            depth = out.get("Depth")
            return {
                "radiance": out["PtSelfIllumination"][..., 0].astype(np.float32),
                "depth": depth.reshape(depth.shape[0], depth.shape[1]) if depth is not None else None,
            }
        return {}

    def _points(self, product, lidar, state) -> list[np.ndarray]:
        """A lidar's world-frame points from every frame of its product this step, less the rays that hit nothing,
        which the renderer returns at the lidar's own position.
        """
        origin = None
        out = []
        for frame in product.frames:
            for var in frame.render_vars.values():
                with var.map(device=self._ovrtx.Device.CPU) as cloud:
                    n = int(np.from_dlpack(cloud["Counts"])[0])
                    points = np.array(np.from_dlpack(cloud["Coordinates"])[:, :n].T, dtype=np.float32)
                if not n:
                    continue
                if origin is None:
                    origin = _origin(lidar, state)
                out.append(points[np.linalg.norm(points - origin, axis=1) > 1e-3])
        return out


def _origin(sensor, state) -> np.ndarray:
    """`sensor`'s world position at the tick `state` holds: its mount's translation, a row of its row-vector
    mount matrix, turned by its body's orientation and moved to its body's position.
    """
    px, py, pz, x, y, z, w = (float(v) for v in state.body_q.numpy()[sensor.body])
    v = np.asarray(sensor.mount, dtype=np.float64)[3, :3]
    q = np.array([x, y, z])
    turned = v + 2.0 * np.cross(q, np.cross(q, v) + w * v)  # the quaternion (x, y, z, w) turns v
    return (turned + np.array([px, py, pz])).astype(np.float32)


def _matrix_type(ovstage):
    """The ovstage data type that holds one row-vector matrix of doubles: sixteen lanes of 64 bits."""
    return ovstage.DLDataType(code=ovstage.DLDataTypeCode.kDLFloat, bits=64, lanes=16)


__all__ = ["NAME", "RenderStage"]
