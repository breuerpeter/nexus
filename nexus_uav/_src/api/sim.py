"""Sim: the one public entry to a run, the program-driving API.

Owns the sim: builds it from a ``LaunchConfig`` via ``build_from_launch`` and drives the ``Loop`` on the
*caller's* thread, one driving model for every controller. A script steps the sim, with ``step``, ``run``,
``wait_until`` or ``sleep``, whether the controller takes setpoints or is PX4: the loop's tick generator
yields once per control tick either way, so a PX4 run is something you drive, not something you watch.
Tears down cooperatively. Every run has a ``Recorder``, and a script reads any recorded history, a
component's or the plant's, by indexing the run with the history's path: ``sim["vehicle/sensors/imu/imu"]``.
"""

from __future__ import annotations

import argparse
import math
import numbers
import os
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from nexus_uav._src.api.args import (  # noqa: F401  # re-export; defs are import-light
    TRACKED_SIM_DEFAULTS,
    parse_peer_args,
    save_run_artifacts,
    sim_argparser,
)
from nexus_uav._src.build.launch import build_from_launch
from nexus_uav._src.config import LaunchConfig, Output
from nexus_uav._src.core import logger
from nexus_uav._src.core.outcome import log_run_exception, register_active_sim, unregister_active_sim
from nexus_uav._src.recording import History, Recorder

if TYPE_CHECKING:
    from collections.abc import Iterator

    from nexus_uav._src.core import Loop
    from nexus_uav._src.core.registry import Registry
    from nexus_uav._src.core.sink import RecordingSink


_DEFAULT_WAIT_TIMEOUT: float = 30.0


class _Unset:
    """Sentinel distinguishing omitted ``Sim`` keyword arguments from explicit defaults."""

    def __repr__(self) -> str:
        return "<unset>"


_UNSET: Any = _Unset()


def apply_output_overrides(
    output: Output,
    *,
    log: Any = _UNSET,
    view: Any = _UNSET,
    debug: Any = _UNSET,
    sink: Any = None,
    caller: str = "Sim",
) -> None:
    """Apply explicit recording flags onto ``output`` with Pydantic boolean validation."""
    if log is not _UNSET:
        output.log = log
    if view is not _UNSET:
        if output.log and Output.model_validate({"view": view}).view:
            raise ValueError(f"{caller}(log=, view=): write-.rrd and serve-viewer are mutually exclusive: pick one")
        output.view = view
    if debug is not _UNSET:
        output.debug = debug  # axes-only scene: coordinate triads, no meshes → a small .rrd
    if sink is not None and (output.log or output.view):
        raise ValueError(f"{caller}(sink=, log=, view=): pass a custom sink or log/view, not both")


def _check_timeout(value: float, name: str) -> float:
    """Return ``value`` as a finite positive ``float``, raising ``ValueError`` otherwise."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}") from exc
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return seconds


def _wait_label(predicate: Callable[[], bool], what: str | None) -> str | None:
    """Short label for a ``wait_until`` failure message, or ``None`` for the default wording."""
    if what is not None:
        text = what.strip()
        if text:
            return f'"{text}"'
    qualname = getattr(predicate, "__qualname__", None)
    if isinstance(qualname, str):
        # Drop any enclosing function's ``<locals>.`` prefix so nested helpers read cleanly,
        # while synthetic names such as ``<lambda>`` fall back to the default wording.
        name = qualname.rsplit("<locals>.", 1)[-1].strip()
        if name and "<" not in name and ">" not in name:
            return name
    return None


class Sim:
    """The one public entry to a Newton sim run.

    Builds an ``Loop`` from a ``LaunchConfig`` and drives its loop on the *caller's*
    thread, one control tick per :meth:`step`, the same for a controller that takes setpoints
    and for PX4 on its Hardware In The Loop (HIL) lockstep. :meth:`start` drives setup as far as lockstep;
    :meth:`run` drives the whole run; :meth:`wait_until` and :meth:`sleep` step until a
    predicate or a sim-time budget. Use it as a context manager: ``__enter__`` builds,
    ``__exit__`` calls :meth:`stop` to tear the run down cooperatively.

    Every run has a :class:`~nexus_uav._src.recording.Recorder`, so :attr:`physics` and
    :attr:`sensors` read sim ground truth, in the world frame, Z-up Forward-Left-Up (FLU), off the
    recorded histories.

    Args:
        vehicle: Catalog vehicle *name*, for example ``"astro_max_fpv"``, or a local .usd path.
        catalog: Path to a catalog that extends the bundled one and those of the installed
            packages. ``None`` takes the nearest ``nexus.catalog.yaml`` in the working directory or
            a directory over it, and only the bundled and installed catalogs when no directory holds one.
        scene: Catalog scene *name* to fly in, for example ``"empty"`` for flat ground or the
            ``"slalom"`` obstacle pillars, or a local scene .usd path.
        preset: Optional named run preset from the merged catalog bundling controllers, peers, layers,
            and runtime parameters orthogonally to the vehicle. Explicit ``Sim`` arguments always win
            over preset values.
        device: Compute device for the runtime: ``"auto"``, the default, which picks CUDA when
            present, or an explicit ``"cpu"``, for bit-exact determinism, or ``"cuda"``.
        log: Record the run to a ``.rrd``; ``False`` writes no recording, at max speed.
        view: Serve the Rerun recording live on ``:9876`` instead of writing a ``.rrd`` file.
        sink: Optional custom :class:`~nexus_uav.RecordingSink` receiving history blocks, sensor
            frames, and lifecycle events. Mutually exclusive with ``log`` and ``view``.
        cache_dir: Override the asset cache directory; ``None`` = the framework default.
        max_steps: Cap the run at this many control steps; ``None`` = the launch-config default.
        rtf: Real-time-factor throttle. ``0``, the default, runs unthrottled, as fast as the
            controller keeps up. ``1.0`` paces the loop to wall-clock for human-in-the-loop
            flying: 1:1 stick feel, and sim-time protocol timeouts align with wall-clock peers. A
            vehicle that declares a free-running peer, one on its own wall clock, needs ``1.0``, and
            the build fails at any other value before a peer starts.
        layer: Single override layer: a named layer from the catalog or a local Universal Scene
            Description (USD) path. Mutually exclusive with ``layers``.
        layers: Ordered override layers or mountable physical payloads (named layers from the catalog
            or local USD paths), strongest first. Mutually exclusive with ``layer``.
        peers: Per-run peer overrides keyed by peer name. Pass a string to override a peer's pin for
            this run (winning over environment variables and catalog pins), or ``None`` to skip launching
            that declared peer so an externally started process stands behind it.
        registry: The :class:`~nexus_uav.Registry` the build resolves each schema with, its own rows first
            and the install's for the rest, so a test maps a schema to a stand-in or a peer to its fake;
            ``None`` takes the install alone.
        run_dir: The folder the run writes its files to: the recording, ``nexus.rrd``, and each peer's
            files under a folder named for the peer, such as PX4's console, ``px4_sitl/console.log``, and
            its ULog beside it. The run creates it when missing and refuses it when it holds files. A
            relative path starts at the working folder.
            ``None`` takes a new folder under ``logs/`` in the cache root, ``$NEXUS_CACHE_DIR``, else
            ``$XDG_CACHE_HOME/nexus``, else ``~/.cache/nexus``. A peer's container mounts the
            folder at its own path, so a script inside a container that starts peers on the host's
            daemon binds it at the same path on the host.
        clean: Start every peer from nothing an earlier run stored. A peer with a store keeps it across runs,
            as a real vehicle does across a reboot: PX4 boots with the parameters and the mission an earlier
            run on the same airframe and instance stored. ``True`` empties each store first; ``None`` takes
            ``$NEXUS_CLEAN``, where ``1`` means clean, and else keeps the store.
        wait_timeout: Default sim-time budget in seconds for :meth:`wait_until` and for clients
            that wait on this run when a call omits its timeout. Must be a finite positive number;
            defaults to ``30.0``.
        exchange_timeout: Per-tick wall-clock timeout in seconds waiting for a lockstep controller's
            reply; ``None`` waits indefinitely (for debugger breakpoints) until stopped or a peer
            exits. Must be a finite positive number or ``None``; defaults to ``2.0``.

    Raises:
        ValueError: ``wait_timeout`` or ``exchange_timeout`` isn't valid, or ``sink``, ``log``, and
            ``view`` conflict.
        FileExistsError: On entry, ``run_dir`` holds files already; raised before any peer starts.

    Example:
        ```python
        with Sim("astro_max_base", scene="empty") as sim:
            sim.start()
            body = f"vehicle/body/{sim.base_body}"
            sim.wait_until(lambda: sim.read(body).position[2] > 1.0, sim_timeout=30.0)
        ```
    """

    def __init__(
        self,
        vehicle: str,
        *,
        scene: str,
        catalog: str | None = None,
        preset: str | None = None,
        device: str = _UNSET,
        sink: RecordingSink | None = None,
        log: bool = _UNSET,
        view: bool = _UNSET,
        debug: bool = _UNSET,
        cache_dir: str | None = None,
        solver: str | None = _UNSET,
        max_steps: int | None = _UNSET,
        rtf: float = _UNSET,
        layer: str | os.PathLike[str] | None = None,
        layers: Sequence[str | os.PathLike[str]] | None = None,
        peers: Mapping[str, str | None] | None = None,
        registry: Registry | None = None,
        run_dir: str | os.PathLike | None = None,
        clean: bool | None = _UNSET,
        wait_timeout: float = _DEFAULT_WAIT_TIMEOUT,
        exchange_timeout: float | None = _UNSET,
    ):
        self._wait_timeout = _check_timeout(wait_timeout, "wait_timeout")
        self._registry = registry  # the registry the build resolves each schema with, or None for the default
        self._sink = sink
        self._launch = LaunchConfig()
        self._launch.set_vehicle(vehicle)  # a catalog *name* or a local .usd path
        if layers is not None and isinstance(layers, (str, bytes, os.PathLike)):
            raise TypeError(
                "Sim(layers=): expected a sequence of layer names or paths, not a single string or path; "
                "use layer= for one layer"
            )
        if layer is not None and layers:
            raise ValueError("Sim(layer=, layers=): pass `layer` or `layers`, not both")
        if layer is not None:
            self._launch.layer = (
                os.path.abspath(os.path.expanduser(os.fspath(layer))) if isinstance(layer, os.PathLike) else layer
            )
        elif layers is not None:
            self._launch.layers = [
                os.path.abspath(os.path.expanduser(os.fspath(item))) if isinstance(item, os.PathLike) else item
                for item in layers
            ]
        if preset is not None:
            self._launch.set_preset(preset)
        if peers is not None:
            self._launch.peers = dict(peers)
        self._launch.catalog = catalog  # None: the run finds its own catalog, see load_catalog
        if solver is not _UNSET and solver is not None:
            self._launch.runtime.solver = solver
        self._launch.set_scene(scene)  # catalog scene, for example the 'slalom' obstacle pillars for sampling-mpc
        # 'gpu' is an alias of 'cuda'. The launch takes 'auto', 'cpu' or 'cuda', and the resolve picks the
        # device: CUDA when a CUDA device is present, else the CPU. The receipt records the pick.
        if device is not _UNSET:
            if device == "gpu":
                import warp as wp

                if not wp.is_cuda_available():
                    logger.warning("device=gpu requested but no CUDA device found, falling back to CPU")
                device = "cuda"
            self._launch.runtime.device = device
        if max_steps is not _UNSET:
            self._launch.runtime.max_steps = None if max_steps is None else int(max_steps)
        if rtf is not _UNSET:
            self._launch.runtime.rtf = float(rtf)  # 0 = unthrottled; 1.0 = wall-clock pacing
        if exchange_timeout is not _UNSET:
            self._launch.runtime.exchange_timeout = exchange_timeout
        if clean is not _UNSET:
            self._launch.runtime.clean = (os.environ.get("NEXUS_CLEAN") == "1") if clean is None else clean
        # Rerun, serve or file but not both: view serves live on :9876; log writes the .rrd. Omitting *both*
        # builds no recording sink at all: no recording, no rerun import, max headless speed.
        apply_output_overrides(self._launch.output, log=log, view=view, debug=debug, sink=sink, caller="Sim")
        self._cache_dir = cache_dir
        # Absolute now, so a relative folder is the working folder's at construction, and a container's mount
        # gets the absolute path docker requires.
        self._run_dir = None if run_dir is None else os.path.abspath(run_dir)
        self._orch = None
        self._guidance = None  # a launch-built run has none: a flight hands one to _from_loop
        self._ran = False
        self._stopped = False
        self._prebuilt_orch = None  # set by _from_loop, the self-assembled-example entry

    @classmethod
    def _from_loop(
        cls,
        orch: Loop,
        *,
        guidance: object | None = None,
        wait_timeout: float = _DEFAULT_WAIT_TIMEOUT,
    ) -> Sim:
        """Host a self-assembled :class:`~nexus_uav._src.core.Loop`: the examples' entry.

        An example builds its own loop, its controller plus actuator plus sensors around
        the core components, see ``nexus_uav/examples/controllers/*/assembly.py``, and hands it
        over; the ``Sim`` adds what a script reads and drives: the ``Recorder``, when the loop has
        none, the histories by path; the guidance the flight constructed, which joins the loop; and
        the run lifecycle, ``run``, ``step``, ``stop``, ``results`` and ``artifacts``. Internal: the
        examples' way in until they build through the one builder.

        Args:
            orch: The built loop; its components already carry the renderer and logger.
            guidance: The guidance the flight constructed, for example
                ``MissionGuidance(reached_m=0.3)``. Its stage runs each tick before the controller's
                and writes the setpoint the controller reads. ``None`` flies the controller to the
                setpoint's default. The flight keeps the object it built and sets the mission on it.
            wait_timeout: Default sim-time budget in seconds for :meth:`wait_until` and clients
                taking this run; defaults to ``30.0``.

        Returns:
            The ``Sim`` handle: use as a context manager, then ``sim.run()``.
        """
        timeout = _check_timeout(wait_timeout, "wait_timeout")
        sim = cls.__new__(cls)
        sim._wait_timeout = timeout
        sim._launch = None
        sim._sink = None
        sim._cache_dir = None
        sim._run_dir = None
        sim._orch = None
        sim._prebuilt_orch = orch
        sim._guidance = guidance
        sim._ran = False
        sim._stopped = False
        return sim

    @classmethod
    def from_args(cls, args: argparse.Namespace, **overrides) -> Sim:
        """Construct a ``Sim`` from a :func:`sim_argparser` namespace, ignoring script-specific extras.

        ``overrides`` win over the namespace, for the ``Sim`` kwargs the shared parser doesn't cover.
        So a script does ``Sim.from_args(args, max_steps=500)``.
        """
        from nexus_uav._src.diagnostics import diagnostics

        diagnostics.configure(args)  # the shared --profile and --trace flags, process-wide
        kw: dict[str, Any] = {
            "vehicle": args.vehicle,
            "catalog": getattr(args, "catalog", None),
            "scene": args.scene,
        }
        if (preset := getattr(args, "preset", None)) is not None:
            kw["preset"] = preset
        explicit = getattr(args, "_explicit_args", None)
        if explicit is not None:
            post_parse = getattr(args, "_tracked_post_parse", None)
            for key, default in TRACKED_SIM_DEFAULTS.items():
                changed_post_parse = (
                    isinstance(post_parse, dict)
                    and hasattr(args, key)
                    and (key not in post_parse or getattr(args, key) != post_parse[key])
                )
                if key in explicit or changed_post_parse or (hasattr(args, key) and getattr(args, key) != default):
                    kw[key] = getattr(args, key, default)
        else:
            # Hand-built argparse.Namespace without sim_argparser: forward every populated attribute,
            # mapping stock False on ``clean`` to ``None`` so ``$NEXUS_CLEAN=1`` still applies when
            # set while unset ``$NEXUS_CLEAN`` explicitly overrides presets with ``clean=False``.
            for key, default in TRACKED_SIM_DEFAULTS.items():
                if hasattr(args, key):
                    val = getattr(args, key, default)
                    kw[key] = None if (key == "clean" and val is False) else val
        raw_layer = getattr(args, "layer", None)
        if isinstance(raw_layer, str | os.PathLike):
            kw["layer"] = raw_layer
        elif raw_layer:
            kw["layers"] = list(raw_layer)
        parsed_peers = parse_peer_args(getattr(args, "peer", ()) or (), getattr(args, "no_peer", ()) or ())
        if parsed_peers:
            kw["peers"] = parsed_peers
        if "layer" in overrides and "layers" not in overrides:
            kw.pop("layers", None)
        elif "layers" in overrides and "layer" not in overrides:
            kw.pop("layer", None)
        kw.update(overrides)
        return cls(**kw)

    # -- context manager: build only; start()/step()/run() drive the run on the caller's thread --
    def __enter__(self) -> Sim:
        if self._prebuilt_orch is not None:
            self._orch = self._prebuilt_orch  # a self-assembled example's loop, via _from_loop
            if self._guidance is not None:
                # The flight's guidance joins the loop's ring: its stage runs before the controller's.
                # The loop builds its ring at the first step, so handing it over here is in time.
                if not any(g is self._guidance for g in self._orch.guidances):
                    self._orch.guidances.append(self._guidance)
        else:
            # A vehicle that authors RTX sensors makes its render stage here, in this process.
            self._orch = build_from_launch(
                self._launch,
                cache_dir=self._cache_dir,
                components=self._registry,
                run_dir=self._run_dir,
                sink=self._sink,
            )
        if self._orch.recorder is None:
            # A self-assembled loop that brought no Recorder gets one: the loop hands it the plant and
            # each sensor at its first step.
            self._orch.recorder = Recorder()
        # A run whose controller takes no setpoint, as PX4's does, wires nothing here: a script opens
        # its own client on the offboard link, from sim.ports, after start(), and the run is
        # step-driven the same way as any other.
        if getattr(self._orch, "sink", None) is not None:
            register_active_sim(self, self._orch)
        return self

    # -- the run's port map --
    @property
    def ports(self) -> Mapping[str, dict]:
        """The run's port map: each link that leaves the run, by name, to the address a script opens
        its client on. The run owns every address. The builder builds a link's end inside the run
        from them, and names here each link whose other end a script holds. An entry is a plain
        mapping of what that client takes, such as ``{"protocol": "udp", "port": <port>,
        "system_id": 1}`` for the ``"offboard"`` link of a PX4 run, which the PX4 page of the
        reference documents. After ``sim.start()``, faultable links publish the run's proxied client
        port (PX4 still pushes to ``14540 + instance``, which the run's fault proxy binds), so read
        ``sim.ports["offboard"]["port"]`` or use ``OffboardClient.connect(sim, ...)``. Open a client
        after ``sim.start()``, and step the sim while it waits
        for an autopilot that runs on the sim's clock. A link with nothing behind it stays out of
        the map, and its lookup raises with the reason.

        Returns:
            The port map, link name to entry.

        Raises:
            RuntimeError: Accessed before entering the ``Sim`` context.
        """
        if self._orch is None:
            raise RuntimeError("enter the Sim context first (`with nx.Sim(...) as sim:`)")
        return self._orch.ports

    def start(self, timeout: float | None = None) -> None:
        """Drive the run's setup, returning once the first control tick has completed.

        One step: the loop's first ``step()`` runs physics reset, the start, which records the
        row at sim time zero, graph capture, peer and link warm-up (such as compiling render-stage
        shaders and textures against the settled state), ``controller.connect()``, which binds the HIL port
        PX4 dials, the wait for the peer to dial in, and the preroll ticks while it boots, then flies one tick.
        So for a PX4 sim this is the "lockstep is up" verb, and it returns with a row recorded for every
        tick so far and the captured graph replayed.

        Idempotent: a second call is a no-op once the run has started. Optional for a run with
        a setpoint controller, where :meth:`run` and :meth:`step` drive the same setup.

        Args:
            timeout: Override the assembly's ``preroll_timeout``: seconds to wait for the peer
                to establish lockstep, 30 s by default. ``None`` keeps it. This bounds only the wait
                for the peer: physics reset and the render stage's start have bounds of their own,
                and peer or link warm-up runs before this wait with no bound (which can take minutes
                on a cold shader cache).

        Raises:
            RuntimeError: Called outside the ``Sim`` context manager, or the run ended during
                setup with no error, for example on ``stop()``.
            RunError: The run's setup failed, for example PX4 never dialed in, never answered within the
                preroll timeout or exited, or the render stage failed to start; the message names the
                peers' logs and quotes their error lines, and the run's teardown has run.
        """
        if self._orch is None:
            raise RuntimeError("Sim.start() called outside the context manager (use `with nx.Sim(...) as sim:`)")
        if self._ran:
            return
        if timeout is not None:
            self._orch.preroll_timeout = float(timeout)
        if not self.step():
            raise RuntimeError("the sim ended during setup, before its first tick")

    def run(self) -> None:
        """Run the sim **synchronously** to completion on the calling thread: exhaust the tick
        generator, setup, loop and teardown. Bounded by ``max_steps`` or the guidance's mission end;
        ``stop()`` ends it early, and a lost peer fails it.

        Read any history, ``sim[path]``, with ``.history()``, after it returns. A script
        that wants to observe or command mid-flight uses :meth:`step` or :meth:`wait_until` instead.

        Raises:
            RuntimeError: Called outside the ``Sim`` context manager.
            RunError: The run's setup failed, or the run lost a peer before
                it ended; the message names the peers' logs and quotes their error lines, and the run's
                teardown has run and closed the recording.
        """
        if self._orch is None:
            raise RuntimeError("Sim.run() called outside the context manager (use `with nx.Sim(...) as sim:`)")
        self._ran = True
        # Blocks: runs every stage, the guidance's among them, each step; closes the recorder plus controller in its finally.
        self._orch.run()

    def step(self) -> bool:
        """Advance the sim one control tick on the calling thread. Deterministic: the predicate or state
        you read between steps lands at exact tick boundaries, with no wall-clock.

        The one driving verb for every controller: one that takes setpoints and PX4 alike advance
        one tick per call. Step, then read ``sim[path]`` between steps. Returns ``False`` when the run
        has ended: mission complete, ``max_steps`` or stopped. A lost peer raises instead.

        Raises:
            RuntimeError: Called outside the ``Sim`` context manager.
            RunError: The run's setup failed, or the run lost a peer before
                it ended; the message names the peers' logs and quotes their error lines, and the run's
                teardown has run and closed the recording.
        """
        if self._orch is None:
            raise RuntimeError("sim.step() called outside the context manager (use `with nx.Sim(...) as sim:`)")
        self._ran = True
        return self._orch.step()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        del exc_tb
        try:
            sink = getattr(self._orch, "sink", None)
            if exc_val is not None and self._orch is not None and sink is not None:
                clock = getattr(self._orch, "clock", None)
                sim_time = float(clock.now().sim_time) if clock is not None else None
                log_run_exception(exc_val, run=self._orch, sink=sink, sim_time=sim_time)
        finally:
            try:
                self._stop_run(suppress_sink_errors=exc_type is not None)
            finally:
                unregister_active_sim(self, self._orch)

    # -- the recorded histories, by path: the run is a mapping --
    def _loop(self) -> Loop:
        if self._orch is None:
            raise RuntimeError("enter the Sim context first (`with nx.Sim(...) as sim:`)")
        return self._orch

    def _histories(self) -> dict[str, History]:
        return self._loop().recorder.histories

    def __getitem__(self, path: str) -> History:
        """The recorded history at ``path``, its path below the run's root, as the recording names it.

        ``sim["vehicle/sensors/imu/imu"]`` is the Inertial Measurement Unit (IMU)'s sample stream,
        ``sim["vehicle/controllers/controller/controls"]``
        the controls the controller on the scope ``Controller`` wrote, ``sim["vehicle/body/body_frd"]`` the base body's pose and twist and
        ``sim["vehicle/joints/rotor_1_joint"]`` a joint's, ground truth in the world frame, Z-up FLU. Each is a
        :class:`~nexus_uav._src.recording.History`, with ``.history()`` and ``.arrays()``.
        Every history reads one way: a row is a record of ``t``, the tick's sim time, then the fields the
        signal's type declares, ``row["accel"]`` for the IMU and ``row["position"]``, ``row["orientation"]``,
        ``row["linear_velocity"]`` and ``row["angular_velocity"]`` for a body, ``row["q"]`` and ``row["qd"]``
        for a joint; ``history()`` gives every row as one structured array, ``rows["position"][:, 2]``, and
        ``history()[-1]`` the newest row. :meth:`read` gives a signal's live value. Use :attr:`base_body` for the
        base body without hardcoding its name: ``sim[f"vehicle/body/{sim.base_body}"].history()``.

        Raises:
            RuntimeError: Accessed before entering the ``Sim`` context.
            KeyError: No history at ``path``; ``for path in sim`` lists them.
        """
        return self._histories()[path]

    def __iter__(self) -> Iterator[str]:
        """Each recorded history's path, in the order the run registered them."""
        return iter(self._histories())

    def __len__(self) -> int:
        return len(self._histories())

    def __contains__(self, path: object) -> bool:
        return path in self._histories()

    def inject(
        self,
        path: str,
        mode: str,
        *,
        bias: Any = None,
        rate: Any = None,
        value: Any = None,
        delay_ms: float | None = None,
        loss: float | None = None,
        rate_kbps: float | None = None,
    ) -> None:
        """Inject or clear a fault on any component signal or faultable link.

        Signal modes are ``"ok"`` (clear), ``"off"`` (freeze the last good sample, its time included),
        ``"stuck"`` (hold the last good values under each new sample time), ``"offset"`` (add a
        constant ``bias`` and per-second drift ``rate``), and ``"set"`` (force a numeric value
        signal to ``value``). Plant body and joint outputs and the clock stay unfaulted so the
        recording preserves ground truth.

        Link modes (for serial links, peer relays, and proxied ``sim.ports`` links) are ``"ok"``
        (clear), ``"off"`` (drop all traffic), and ``"degrade"`` (apply ``delay_ms``, datagram
        ``loss``, or ``rate_kbps``).

        Args:
            path: Signal path below the run root, as :meth:`read` takes it, or a faultable link name.
            mode: Fault mode: signal (``"ok"``, ``"off"``, ``"stuck"``, ``"offset"``, ``"set"``) or
                link (``"ok"``, ``"off"``, ``"degrade"``).
            bias: Constant offset for signal ``mode="offset"`` (field dict for structs, scalar/array for floats).
            rate: Per-second drift rate for signal ``mode="offset"`` (same shape as ``bias``).
            value: Forced value for signal ``mode="set"`` on plain numeric signals.
            delay_ms: One-way wall-clock delay in milliseconds for link ``mode="degrade"``.
            loss: Datagram drop probability in ``[0.0, 1.0]`` for datagram link ``mode="degrade"``.
            rate_kbps: Per-direction throughput cap in kilobits per second for link ``mode="degrade"``.

        Raises:
            RuntimeError: Called before entering the ``Sim`` context or before :meth:`start`.
            KeyError: No signal or link exists at ``path``.
            ValueError: ``path`` is a plant truth output or clock, or ``mode``/arguments are invalid.
            TypeError: The signal's type doesn't define ``mode``.
        """
        self._loop().inject(
            path,
            mode,
            bias=bias,
            rate=rate,
            value=value,
            delay_ms=delay_ms,
            loss=loss,
            rate_kbps=rate_kbps,
        )

    def read(self, path: str, env: int | None = None) -> Any:
        """The live value of the signal at ``path``, typed by the signal: what its writer wrote on the last tick.

        ``path`` is the writer's path below the run's root then the signal's name, as a history's key, and a
        signal that keeps no history, a camera's frame say, has one too. ``sim.read(f"vehicle/body/{sim.base_body}")``
        is the base body's :class:`~nexus_uav.PoseTwist`, so ``.position[2]`` is its height, and
        ``sim.read("vehicle/controllers/controller/controls")`` the 16 controls PX4 wrote, one array. A device signal
        reads without its leading axis of one, as an instance of its struct or an array of its other axes; for a
        batched signal pass ``env`` to slice one environment or ``None`` for all environments. A host signal reads
        as the object its writer wrote. The value is a copy, which later ticks leave alone.

        Args:
            path: Signal path below the run root, as recorded in ``sim``.
            env: Optional environment index to slice from a batched device signal.

        Raises:
            RuntimeError: Called before entering the ``Sim`` context.
            KeyError: No component writes a signal at ``path``.
            IndexError: ``env`` is out of range for the signal's leading batch axis.
        """
        return self._loop().signals[path].read(env=env)

    @property
    def time(self) -> float:
        """The sim time of the last tick, seconds: 0.0 before the first tick.

        Read off the loop's host clock, so it costs no device copy, and :meth:`wait_until` and :meth:`sleep`
        read it every tick. Every history's newest row carries the same time.

        Raises:
            RuntimeError: Read before entering the ``Sim`` context.
        """
        return self._loop().clock.now().sim_time

    @property
    def base_body(self) -> str:
        """The base body's label, discovered from the model, not hardcoded: the body under ``vehicle/body/``
        a script reads the vehicle's pose from, and the one the sim clock :meth:`wait_until` and :meth:`sleep` use.
        """
        return self._orch.physics.base_body

    @property
    def wait_timeout(self) -> float:
        """Default sim-time timeout in seconds for :meth:`wait_until` and clients taking this run."""
        return self._wait_timeout

    # -- sim-time waits, robust to the sim's real-time factor --
    def wait_until(
        self,
        predicate: Callable[[], bool],
        sim_timeout: float | None = None,
        what: str | None = None,
    ) -> None:
        """Step the sim until ``predicate()`` is true, or ``sim_timeout`` sim seconds elapse.

        Deterministic: this drives the sim itself, so it evaluates the predicate at exact tick
        boundaries and there is no wall-clock in the loop. Budgets in sim time, the lockstep clock,
        so a driver's timeouts are invariant to how fast the sim actually runs.

        Args:
            predicate: Zero-arg callable evaluated after each control tick.
            sim_timeout: Budget in sim seconds, measured by advance of the sim clock, the lockstep,
                before giving up. ``None`` uses :attr:`wait_timeout`.
            what: Optional short description of the condition for the ``TimeoutError`` message.
                When omitted or blank, the message names ``predicate`` by its qualified name when
                it has one (ignoring lambdas), or falls back to the default wording.

        Raises:
            ValueError: Explicit ``sim_timeout`` isn't a finite positive number.
            TimeoutError: ``sim_timeout`` sim seconds elapsed without the predicate becoming
                true, or the run ended first: mission complete or ``max_steps``. The message names
                ``what``, the predicate's qualified name, or the default condition wording.
            RunError: The run lost a peer before the predicate became true; the message names it.
        """
        budget = self._wait_timeout if sim_timeout is None else _check_timeout(sim_timeout, "sim_timeout")
        t0 = self.time
        while True:
            ran = self.step()
            if predicate():
                return
            if not ran:
                label = _wait_label(predicate, what)
                raise TimeoutError(f"the run ended before {label or 'the condition'} was met")
            if self.time - t0 >= budget:
                label = _wait_label(predicate, what)
                if label is not None:
                    raise TimeoutError(f"{label} not met within {budget} s of sim time")
                raise TimeoutError(f"condition not met within {budget}s sim-time")

    def sleep(self, sim_seconds: float) -> None:
        """Step the sim until ``sim_seconds`` of sim time elapse, not wall-clock.

        Measures elapsed time by the advance of the sim clock, the lockstep, so the wait is
        invariant to the sim's real-time factor. Returns early if the run ends: mission complete or
        ``max_steps``.

        Args:
            sim_seconds: Amount of sim time to wait, in seconds.

        Raises:
            RunError: The run lost a peer before the time elapsed; the message names it.
        """
        t0 = self.time
        while self.time - t0 < sim_seconds:
            if not self.step():
                break

    def results(self) -> dict:
        """Run stats from the last ``run()``: the loop's ``run_stats``, which are
        ``control_steps``, steady ``rtf`` and ``full_rtf``. Empty before a run completes.

        Returns:
            dict: The run-stats mapping, for example ``control_steps``, ``rtf`` and ``full_rtf``;
                empty if no run has completed.
        """
        return dict(self._orch.run_stats) if self._orch is not None else {}

    def artifacts(self) -> dict:
        """Return the artifacts produced by this run.

        The Rerun ``.rrd`` this run wrote, merged with what every component and every peer of the run
        contributes through its ``artifacts()``: the PX4 peer names its console log and its ``.ulg``. Stays
        generic: it names no artifact itself.

        Returns:
            dict: At least ``{"rrd": <path or None>}``, the ``.rrd`` path, or ``None``
                if no recorder ran, updated with the entries the components and the peers contribute.
        """
        if self._orch is None:
            return {"rrd": None}
        out: dict[str, Any] = {"rrd": None}
        if self._orch.sink is not None:
            out.update(self._orch.sink.artifacts())
        for source in self._orch.components():
            out.update(source.artifacts())
        for peer in self._orch.peers:  # a peer's artifacts are optional, see Peer
            out.update(getattr(peer, "artifacts", dict)())
        return out

    def stop(self) -> None:
        """Tear the run down cooperatively: one path for every controller.

        Signals the loop to stop, then closes the tick generator so its teardown runs:
        the Real-Time Factor (RTF) stamp, ``controller.close()``, the stop of every peer the build
        started, the PX4 container, and the logging flush. When called from another thread while
        ``step()`` is executing, this signals the active step to stop asynchronously and teardown
        completes before ``step()`` returns. Idempotent: repeat calls are no-ops. ``__exit__``
        calls it automatically.
        """
        self._stop_run(suppress_sink_errors=False)

    def _stop_run(self, *, suppress_sink_errors: bool) -> None:
        if self._stopped:
            return
        if self._orch is None:
            self._stopped = True
            return
        self._orch.stop()
        # Step/run-driven, this closes the tick generator so its teardown, the RTF stamp plus renderer,
        # controller, peers and logs close, runs; a no-op if run() drove to completion. Entered but
        # never driven, it stops the peers started at build, the renderer's and PX4, and closes the
        # recording sink built at construction, so the .rrd flushes or the :9876 server releases.
        try:
            self._orch.close(suppress_sink_errors=suppress_sink_errors)
        finally:
            if getattr(self._orch, "_ended", True):
                self._stopped = True
