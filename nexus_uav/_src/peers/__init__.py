"""The peer contract: a service or process the run starts and speaks to over a real protocol.

Most peers run outside the loop's process as a container, a virtual machine, or a bare process. Pure-Python
in-process peers, such as :mod:`.serial_bridge`, fill the same contract with no external binary or ``pin.ref``.
A component, a class in the loop's process, speaks to a peer over a link, so a run can hold the
component with no peer: an autopilot started elsewhere, or a real one on a bench. A launch selects
its peers explicitly through ``--preset``, ``--peer``, or ``Sim(peers=[...])`` (and turns a preset
peer off with ``--no-peer`` or ``peers={name: None}``); the build starts each active peer through
this contract, and the run stops it. The build makes the component the same way whether a managed
peer starts or an external process dials in.

The contract is narrow on purpose: start, stop, and whether it's alive. No restart policy, and two-pass
startup applies only when a peer opts into ``set_peer_ports``. The loop checks every started
peer's ``alive`` during setup and on each steady tick, so a peer that exits ends the run at once. The run owns every address a peer
uses and hands the peer its ports, so two runs on one machine don't collide. The builder builds a
link's end inside the run from those addresses. A link's end outside the run, such as the client a
script opens on PX4's offboard link, reads its address from the run's port map, ``sim.ports``.

Each peer lives in one folder, ``peers/<name>/``, with everything that belongs to its process.
Its host-side modules sit at the top of the folder, and its container build context, when it builds
an image, sits in ``image/``, which the image tag hashes. Peers with fixed external binaries, checkouts, or
images pin what they run in ``pin.ref`` at the top of their folder and offer ``prepare()`` for cold
setup outside a run's budget (CI before a flight or a test, or a machine's first setup). User-image
peers such as :mod:`.app_container` ship no default ``pin.ref`` and accept an explicit image or
``Dockerfile`` directory in ``prepare(ref)``, while pure-Python in-process peers such as
:mod:`.serial_bridge` need neither. Every peer's files live under a folder named for
the peer in the run's folder, its console as ``console.log`` there, and what a peer keeps across runs, a tree
it built, a shader cache or the store a real device keeps across a reboot, lives under ``<name>/`` in the cache root,
so CI caches a peer's box by that one rule. A peer with such a store starts from it, unless the run starts clean,
the keyword ``clean`` among the run's values: then the peer empties it first. This folder itself holds the contract,
:mod:`.containers`, the container peer every container peer subclasses and the image a peer builds from a
folder, both public, :mod:`.process`, the base class for host subprocess peers, :mod:`.pins`, which finds every
peer's pin the same way, :mod:`.instance`, which claims the instance a run numbers its peers' ports from,
:mod:`.files`, the files a run's peers read, :mod:`.relay`, the bidirectional fault relay, and :mod:`.serial`,
the serial link the run makes between two peers. The peers are the
PX4 Software In The Loop (SITL) peer, container or native host, :mod:`.px4_sitl`, the Micro XRCE-DDS agent, :mod:`.xrce_agent`,
the host companion, :mod:`.companion`, the generic ARM64 Quick Emulator (QEMU) peer, :mod:`.qemu_arm64`, the pure-Python serial bridge,
:mod:`.serial_bridge`, the generic app container peer, :mod:`.app_container`, and the pure-Python Ouster User Datagram
Protocol (UDP) peer, :mod:`.ouster_udp`.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from typing import Self

    from nexus_uav._src.core.context import BuildContext

LABEL = "nexus.peer"
"""The container label that marks a peer by its kind, its ``name``, such as ``px4_sitl`` or ``xrce_agent``, so
a start or a runner can find a leftover one."""


CLOCKS = ("stepped", "on_request", "free")
"""The three ways a peer keeps time, the values of a peer class's ``clock``."""


@runtime_checkable
class Peer(Protocol):
    """A process the run starts, stops and can ask after.

    ``start`` blocks until the process is running, or raises naming why it couldn't start. ``stop``
    is idempotent: a peer that never started, or stopped already, stays stopped. ``alive`` says
    whether the process still runs; the loop calls it on every steady tick, so it must be
    non-blocking. A peer that exited on its own reads dead, and the run fails at
    once, both during setup and mid-run. Optional ``confirm_alive()`` lets a peer run one bounded
    fresh liveness check during setup before warm-up, on terminal ticks, or when a host stage reports loss,
    and optional ``lost_reason`` reports lost monitoring separately from a clean process exit. A peer that writes
    files a reader wants after the run, a console log, names
    them in ``artifacts``, which is optional. A peer that can tell its own error lines from the rest
    of its console, such as the line PX4 prints for an airframe its tree lacks, returns them from
    ``errors``, which is optional too, and a run that fails quotes them in its ``RunError``. A peer that
    keeps rows of its own for the run's recording, an autopilot's flight log, appends them to the
    ``.rrd`` in ``record(rrd, *, application_id, recording_id, timeline, origin)``, under the name of
    its folder and from ``origin``, where the vehicle started, which the loop calls after the peer's
    stop, once its files are whole; also optional. Optional recording-layout hooks customize the Rerun
    blueprint and post-teardown series without importing Rerun: ``recording_blueprint_tabs(base_body=...)``
    returns prebuilt Rerun views or containers or declarative mappings with ``kind`` in ``"tabs"``,
    ``"vertical"``, ``"horizontal"``, ``"time_series"``, ``"spatial3d"``, ``"spatial2d"``, ``"text_log"``,
    or ``"text_document"``; ``recording_scene_exclusions()`` returns 3D ``Scene`` exclusion rules;
    ``recording_series(origin=...)`` returns mappings with ``entity``, ``times``, ``values``, and optional
    ``names`` and ``interpolation`` (``"linear"``, ``"step_after"``, ``"step_before"``, ``"step_mid"``);
    and ``recording_file_only = True`` skips layout hooks in live serve mode. Optional ``warm_up(state)`` lets a pass-one peer or a
    required link such as the render stage compile shaders and load textures against the settled
    initial physics state after non-waiting components connect and before waiting components connect.
    A peer can't define both ``warm_up(state)`` and ``set_peer_ports(ports)`` because ``warm_up(state)``
    runs before pass-two peers start.

    ``clock`` states how the peer keeps time, one of three ways. ``stepped``: a component steps it each
    tick, as PX4 SITL runs on the sim time the lockstep link carries. ``on_request``: it answers a request
    or forwards traffic on demand with no wall-clock timer of its own. ``free``: it runs on its own
    wall clock, as a companion computer under an emulator does. Sim time and a free-running peer's clock
    agree only while the run paces at a real-time factor of 1, so the build fails a run that declares one
    at any other factor, before any peer starts, and the loop warns when the live factor falls below 0.95.

    Optional ``check_launch_trust(pin, attrs)`` checks whether a resolved peer pin has explicit trust
    for host execution during build preflight, before any run folder creation, instance claim, or
    peer startup (so ``clean=True`` never wipes another peer's store before aborting). Optional
    ``instance_free_for(attrs)`` returns an instance-availability predicate honoring authored
    schema attributes such as a custom port, falling back to optional ``instance_free(instance)``. Optional
    ``requested_instance()`` returns an explicit run instance index (or ``None`` for automatic allocation) so
    Python peer instances such as ``Px4Sitl(instance=3)`` claim that exact instance before startup. Setting
    ``uses_instance = False`` marks an instance-independent service (such as the in-process render stage)
    so it doesn't claim a numbered run instance on its own. Setting
    ``static_ports = True`` marks ``ports()`` safe to call before ``start()``, and optional
    ``reserved_ports()`` declares internal or fake-mirrored listener ports so the builder rejects duplicate
    names or overlapping endpoints across configured peers, required peers, and components before any peer
    starts. Optional ``set_peer_ports(ports)`` opts a configured peer into second-pass startup: pass-one
    peers start at build, components connect, graph capture and pass-one ``warm_up(state)`` hooks finish,
    waiting components connect, and fault proxies bind. Unless the run received a stop request, pass-two
    peers then start sequentially in preset, command-line, and ``Sim(peers=[...])`` order before waiting components attach: each receives
    a frozen snapshot of live post-proxy and non-suppressed reserved ports from components, pass-one peers,
    and earlier pass-two peers via ``set_peer_ports(ports)``, runs ``start()``, and gets fault proxies for
    any new faultable ports it publishes. Pass-two peers can't override or suppress any port key owned by
    a component or another peer, and can't define ``warm_up(state)``. Setting ``unique_per_run = True`` rejects duplicate declarations of the
    same peer kind on one vehicle before any peer starts.

    A peer class constructs itself from USD via :meth:`from_usd`, which receives a frozen
    :class:`~nexus_uav.BuildContext` carrying ``pin``, ``run_instance``, ``run_dir``, ``files``,
    ``vehicle_file``, ``scene_file``, ``scene_start``, ``cache_dir``, ``clean``, ``serial``, and
    ``inputs`` / ``input_names``, alongside the snake-case schema attributes in ``attrs``.
    Optional ``vehicle_metadata_kwargs`` maps catalog vehicle metadata keys to fallback ``attrs``
    keyword names used whenever the Universal Scene Description (USD) declaration or preset leaves
    that keyword unset or empty. Optional ``preset_forbidden_kwargs`` lists keyword names that run
    presets can't supply for this peer, such as host-isolation or debugging controls. Optional
    ``allowed_attrs`` lists the configuration keyword names accepted by :meth:`from_usd`, letting the
    builder and :func:`check_peer_attrs` reject misspelled or unsupported preset keywords before
    startup. :meth:`receipt_config` returns explicit non-sensitive configuration fields for
    ``TestedConfig`` receipts when a caller passes a peer instance directly to ``Sim(peers=[...])`` (returning
    ``{}`` by default; omit secrets and environment values such as ``env``). :class:`~nexus_uav.ContainerPeer`
    implements :meth:`from_usd` by forwarding those fields
    as keyword arguments to ``__init__``.

    A peer can declare serial lines to sibling peers through ``default_serial_links(attrs)`` (for presets and
    ``--peer``) or ``peer_serial_links()`` (for ``Sim(peers=[...])`` instances), such as a companion computer's
    ``autopilot`` line to ``px4_sitl``. The run owns the link, :mod:`.serial`: it makes one per line before any
    peer starts and hands each of the two peers the path of its end in ``ctx.serial``, the declaring peer by the
    line's name and the target peer by the declaring peer's label. A peer with an end reads ``ctx.serial`` (or
    ``serial`` on :class:`~nexus_uav.ContainerPeer`) and opens the path it names.

    A peer can declare sensor inputs through ``default_sensor_inputs(attrs)`` (for presets and ``--peer``) or
    ``peer_sensor_inputs()`` (for ``Sim(peers=[...])`` instances), mapping each signal name to target sensor
    names or prim paths, such as a companion computer streaming ``FpvCam``. The loop end of that link is the
    run's: once per tick, after the writers, it hands the peer each writer's value through
    ``take(signal, writer, value)``, with the writer's instance name, which a peer with an input states. The
    build hands such a peer ``ctx.inputs`` and ``ctx.input_names`` (forwarded as ``inputs`` on
    :class:`~nexus_uav.ContainerPeer`), mapping each input's signal to the instance names of its writers in the
    requested order, so the peer knows each writer before it starts and before any writer writes, as a companion
    computer knows which camera plugs into which port. The peer decides what it makes of a value and how it
    carries it. The loop hands a host value once, on the write that produced it, so a frame reaches the peer at
    the camera's rate, and a device value every tick, since a kernel writes it every tick. A ``take`` that
    raises fails the run, and the error names the peer.
    """

    clock: ClassVar[Literal["stepped", "on_request", "free"]]

    @classmethod
    def from_usd(cls, ctx: BuildContext, attrs: Mapping[str, Any]) -> Self: ...
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def alive(self) -> bool: ...

    def receipt_config(self) -> Mapping[str, Any]:
        """Return explicit non-sensitive configuration fields for ``TestedConfig`` receipts."""
        return {}


def peer_allowed_attrs(cls: type) -> frozenset[str] | None:
    """Return ``cls``'s declared ``allowed_attrs`` unless a subclass changed ``name`` without redeclaring it."""
    cls_name = getattr(cls, "name", "")
    for base in cls.__mro__:
        if "allowed_attrs" in base.__dict__:
            allowed = base.__dict__["allowed_attrs"]
            if allowed is None:
                return None
            base_name = getattr(base, "name", "")
            if base is not cls and cls_name != base_name:
                return None
            return frozenset(allowed)
    return None


def check_peer_attrs(cls: type, attrs: Mapping[str, Any], allowed: Collection[str] | None = None) -> None:
    """Reject unsupported configuration keyword arguments in ``attrs`` for peer ``cls``."""
    effective = peer_allowed_attrs(cls) if allowed is None else frozenset(allowed)
    if effective is None:
        return
    unknown = sorted(set(attrs) - effective)
    if not unknown:
        return
    peer_label = getattr(cls, "name", "") or cls.__name__
    bad = ", ".join(repr(k) for k in unknown)
    if effective:
        supported = ", ".join(repr(k) for k in sorted(effective))
        raise ValueError(f"unsupported keyword(s) for peer {peer_label!r}: {bad}; supported keywords: {supported}")
    raise ValueError(f"peer {peer_label!r} accepts no configuration keywords, got {bad}")


__all__ = ["CLOCKS", "LABEL", "Peer", "check_peer_attrs", "peer_allowed_attrs"]
