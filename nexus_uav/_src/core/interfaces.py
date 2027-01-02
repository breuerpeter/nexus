"""The component contract, the stage contract, and the contracts of the fixed parts.

One contract, :class:`Component`, serves every role: a sensor, an estimator, a guidance, a controller, a
command element or a force element. A component states its per-tick work as a list of :class:`Stage`, each
declaring the signals it reads and writes, and the loop runs each stage over the shared :class:`Tick`. The
per-body wrench takes the form of the shared ``state.body_f`` device buffer the force elements add to in
place, so a force element's stage and ``Physics.step`` pass no wrench value: physics reads ``state.body_f``.
The fixed parts, the clock and the physics, keep contracts of their own, which no project implements.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, runtime_checkable

from .schema import SimTime

Role = Literal["sensor", "estimator", "guidance", "controller", "command", "actuator", "force", "link"]
COMPONENT_ROLES: frozenset[str] = frozenset(
    ("sensor", "estimator", "guidance", "controller", "command", "actuator", "force", "link")
)
TICK_ROLES: frozenset[str] = COMPONENT_ROLES - {"link"}


def component_role(obj: type | Any) -> Role:
    """Return and check the ``role`` declared on a :class:`Component` class or instance."""
    cls = obj if isinstance(obj, type) else type(obj)
    role = getattr(obj, "role", None)
    if not isinstance(role, str) or role not in COMPONENT_ROLES:
        valid = ", ".join(sorted(TICK_ROLES))
        raise ValueError(f"{cls.__name__} must declare `role: ClassVar[Role]` as one of {valid} (got {role!r})")
    return role  # type: ignore[return-value]


if TYPE_CHECKING:
    from typing import Self

    import newton

    from .context import BuildContext
    from .signals import Signal


@dataclass(slots=True)
class Tick:
    """The context one control tick hands every stage: the loop's own state, which a stage reads and
    writes in place. A value between two components is a signal the stages declare, not a field here, a
    sensor's sample among them. ``dt`` is one physics step, the control timestep over
    ``physics_substeps``, and ``period`` is the control timestep itself, what a stage that runs once per tick
    integrates over. ``timeout`` bounds a host stage's wait on its peer; ``None`` waits until ``should_stop``
    fires. ``base`` is the index of the
    vehicle's base body, its airframe, in ``state``: a stage that reads the vehicle's true state reads that
    row. ``control`` is Newton's control the physics steps with, whose inputs a command element writes.

    A stage sets ``done`` to end the run, a guidance's when its mission is over: the loop completes the
    tick and takes no further one.
    """

    state: Any
    t: SimTime
    dt: float
    timeout: float | None = None
    base: int = 0
    done: bool = False
    control: Any = None
    period: float = 0.0
    num_envs: int = 1
    should_stop: Callable[[], bool] | None = None


@dataclass(frozen=True, slots=True)
class Stage:
    """One unit of a component's per-tick work, the shape every loop component states in its
    ``stages()``. A ``device`` stage joins the CUDA graph; a ``host`` stage runs between graph replays.
    ``run(tick)`` does the work; a host stage returns ``False`` when it produced nothing because its
    peer didn't answer, which a peer's preroll ticks on through and the steady loop ends the run on. Every
    stage but the clock's, the physics substeps' and a sensor's host stage also runs once in the start, over
    the settled state at sim time zero, before any capture. ``reads`` and ``writes`` are the signals the stage
    reads and writes, which the loop wires before any stage runs.
    """

    name: str
    kind: Literal["device", "host"]
    run: Callable[[Tick], Any]
    reads: tuple[Signal, ...] = ()
    writes: tuple[Signal, ...] = ()


class Component:
    """The contract every component fills, whatever its role.

    A component states its per-tick work in :meth:`stages`, each stage declaring the signals it reads and
    writes, which the loop wires before any stage runs. The members below are the whole of what the loop,
    the builder and ``Sim`` read from a component, so they find none by name: a class overrides the ones it
    has and inherits the rest. The class declares its role via :attr:`role`, which
    fixes where its stages run in the tick; the contract is the same for every role.

    Attributes:
        role: Tick-ring role of the component (``"sensor"``, ``"estimator"``, ``"guidance"``,
            ``"controller"``, ``"command"``, ``"actuator"``, ``"force"``, or ``"link"``).
        name: The instance name, which ends the component's path, ``vehicle/sensors/<name>``, and keys its
            recorded histories. The builder sets it for a declared component from its prim; ``None`` reads
            as the class's name.
        requires: The names of what the class needs, a peer or the render stage, such as ``("ovrtx",)`` for an
            RTX sensor: the builder makes and starts each once, whatever the number of components that require
            it, and the loop hands the component each at :meth:`connect`.
        attached: Whether the component's peer has dialed in. ``True`` for a component with no peer, the
            default. A component that reads ``False`` before it connects waits on a peer: the loop connects
            it after the graph capture, so a peer that dials in early waits on no kernel load, holds the sim
            clock until it reads ``True``, then ticks until the peer first answers.
    """

    role: ClassVar[Role | None] = None
    auto_wire_controls: ClassVar[bool] = True
    name: str | None = None
    requires: tuple[str, ...] = ()
    attached: bool = True

    @classmethod
    def from_usd(cls, ctx: BuildContext, attrs: Mapping[str, Any]) -> Self:
        """Construct the component from a resolved Universal Scene Description (USD) declaration and its :class:`~nexus_uav.BuildContext`.

        The builder constructs every declared component through this single classmethod instead of
        branching on role-specific signatures or class flags. The default implementation forwards
        ``attrs`` as keyword arguments to ``cls(**attrs)`` and calls ``inst.bind(ctx)``. Subclasses
        needing custom construction from ``ctx.model``, ``ctx.prim_path``, ``ctx.seed``,
        ``ctx.run_instance``, or ``ctx.inputs`` override it.

        Args:
            ctx: Immutable build context for the declaring prim.
            attrs: Snake-case attribute values read from the prim's applied nexus schema.

        Returns:
            The constructed component instance.
        """
        inst = cls(**attrs)
        inst.bind(ctx)
        return inst

    def bind(self, ctx: BuildContext) -> None:
        """Bind a Python-constructed component to the finalized model, stage, and run context.

        Called once during assembly for components passed directly to ``Sim(..., components=[...])`` or
        ``rollout_open_loop(..., components=[...])``, before signal wiring and physics reset. No-op by
        default.
        """

    def receipt_config(self) -> Mapping[str, Any]:
        """Return explicit non-sensitive configuration fields for ``TestedConfig`` receipts."""
        return {}

    def peer_instance_requirement(self) -> tuple[str, int] | None:
        """Return ``(peer_name, instance)`` when this component requires a managed peer on a specific instance."""
        return None

    @classmethod
    def preset_peer_instance_requirement(cls, attrs: Mapping[str, Any]) -> tuple[str, int] | None:
        """Return ``(peer_name, instance)`` requested by preset ``attrs`` before instance claiming."""
        del attrs
        return None

    def stages(self) -> list[Stage]:
        """The component's per-tick work, in ring order: one or more stages, each declaring what it reads and
        writes. A device stage joins the captured graph; a host stage runs between replays. None by default,
        which fails the build: every component states at least one.
        """
        return []

    def connect(self, links: Mapping[str, Any]) -> None:
        """Open what the component needs for the run: bind a port, load a model. Nothing by default. The loop
        connects a component before the start, or after the graph capture when it waits on a peer.

        Args:
            links: The link of each peer the class requires, by the peer's name, as ``requires`` lists them:
                the run started the peer and holds its link. Empty for a class that requires none.
        """

    def close(self) -> None:
        """Release what :meth:`connect` opened, at the run's end. Nothing by default. Idempotent."""

    def on_reset(self, env_ids: Any = None) -> None:
        """Reset per-environment internal state for the indexed environments.

        Stateless components inherit this no-op default. Stateful components override it to clear
        only the indexed environment slots, or every environment when ``env_ids`` is ``None``.

        Args:
            env_ids: Optional 1-D integer sequence, NumPy array, PyTorch tensor, or Warp ``int32``
                array of environment indices to reset. ``None`` resets every environment.
        """

    def set_logger(self, logger) -> None:
        """Take the scoped overlay handle for the component's path, or ``None`` when none is active.
        Components that draw custom live overlays, such as a guidance's markers or a controller's
        horizon, keep it; fixed-width signals go through the Recorder and sensor frames go through
        :class:`~nexus_uav.RecordingSink`. Nothing by default.
        """

    def recording_metadata(self) -> Mapping[str, Any] | None:
        """Return static descriptor metadata for recording sinks once :meth:`connect` has run, or
        ``None`` when the component publishes no descriptor. Sensors such as cameras return their
        kind, mount transform, and pinhole optics so sinks can configure views before frames arrive.
        Components can also define optional ``recording_blueprint_tabs(base_body=...)``,
        ``recording_scene_exclusions()``, ``recording_series(origin=...)``, and ``recording_file_only``
        hooks to extend Rerun blueprints and append post-teardown scalar series; relative origins,
        rules, and series entity names resolve under the component's ``sim/<path>`` scope.
        """
        return None

    def artifacts(self) -> dict:
        """The files the component leaves for a reader after the run, by name, which ``Sim.artifacts`` collects
        beside the recording. Empty by default.
        """
        return {}

    def ports(self) -> Mapping[str, dict]:
        """The links the component knows of that leave the run, by name, each to the address a script opens its
        client on, which the run's port map, ``Sim.ports``, lists. Empty by default.

        Entries carry ``protocol`` (``"tcp"`` or ``"udp"``) and ``port``. Optional keys control fault proxying:
        ``faultable`` (defaults to ``True`` for TCP/UDP entries), ``direction`` (set ``"push"`` when the peer
        pushes User Datagram Protocol (UDP) datagrams to ``port`` and the client binds the published port),
        ``host`` (for regular TCP/UDP entries, the upstream server address, where the proxy binds ``0.0.0.0``
        for ``"0.0.0.0"``, ``::`` for ``"::"``, ``::1`` for other IPv6 hosts, and ``127.0.0.1`` for other IPv4
        hosts; for ``direction="push"`` UDP entries, the proxy bind address), and ``peer_host`` (expected peer
        IP address).
        """
        return {}


@runtime_checkable
class Clock(Protocol):
    dt: float

    def now(self) -> SimTime: ...
    def advance(self) -> SimTime: ...
    def throttle(self) -> None: ...


class Physics(Protocol):
    base_body: str
    """The base body's label, the leaf of its model label when unique: the body a reader of the vehicle's pose
    takes with no connection, and the key of its history under ``vehicle/body/``."""

    def reset(self) -> newton.State: ...
    def clear_forces(self, state: newton.State) -> None: ...
    def step(self, state: newton.State, dt: float) -> newton.State: ...
    def stages(self) -> list[Stage]:
        """The ``clear``, ``step`` and ``state`` stages; the loop runs ``clear``, the command elements, the
        actuators, the force elements and ``step`` once per physics substep, ``step`` steps the solver, and
        ``state`` runs once per tick after the last substep and writes the plant's outputs, one signal per body,
        ``body/<label>``, and per joint, ``joints/<label>``, from the stepped state; the start runs it once
        over the settled state.
        """
