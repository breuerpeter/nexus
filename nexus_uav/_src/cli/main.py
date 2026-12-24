"""`nexus run <vehicle>`: the thin command-line entry into a run.

``run`` builds a :class:`~nexus_uav._src.api.sim.Sim` from the shared ``sim_argparser`` flags and
drives it to completion. A vehicle whose Universal Scene Description (USD) file declares RTX sensors
renders them in the run's own process, through its render stage.
"""

from __future__ import annotations

from nexus_uav._src.api.args import parse_peer_args, sim_argparser  # import-light: parses before the run builds


def _step_count(sim, fallback: int) -> int:
    orch = getattr(sim, "_orch", None)
    clock = getattr(orch, "clock", None)
    if clock is not None and callable(getattr(clock, "now", None)):
        return int(clock.now().step_index)
    return fallback


def _run_with_control(sim, control) -> None:
    """Step ``sim`` while draining queued control requests between ticks until done or stopped."""
    orch = getattr(sim, "_orch", None)
    prev_on_tick = getattr(orch, "on_tick", None) if orch is not None else None
    track_tick = None
    if orch is not None:
        orch.on_teardown_start = control.mark_stopping
        control.set_stop_callback(orch.stop)

        def _track_tick(state, t, count) -> None:
            control.update_progress(sim_time=float(t.sim_time), steps=int(t.step_index))
            if prev_on_tick is not None:
                prev_on_tick(state, t, count)

        track_tick = _track_tick
        orch.on_tick = track_tick
    try:
        if not control.stop_requested and sim.step():
            steps = 1
            step_count = _step_count(sim, steps)
            control.update_progress(sim_time=sim.time, steps=step_count)
            if not getattr(orch, "_terminal", False):
                control.mark_running(ports=sim.ports, sim_time=sim.time, steps=step_count)
                while not control.stop_requested:
                    control.drain(sim)
                    if control.stop_requested or not sim.step():
                        break
                    steps += 1
                    control.update_progress(sim_time=sim.time, steps=_step_count(sim, steps))
                    if getattr(orch, "_terminal", False):
                        control.mark_stopping()
                        break
    finally:
        control.set_stop_callback(None)
        if orch is not None:
            if getattr(orch, "on_teardown_start", None) == control.mark_stopping:
                orch.on_teardown_start = None
            if getattr(orch, "on_tick", None) is track_tick:
                orch.on_tick = prev_on_tick
        control.mark_stopping()


def _run(args) -> None:
    """Build a ``Sim`` from the shared args and drive it to completion. A PX4 run feeds the peer
    until the run hits ``max_steps`` or Ctrl-C; a peer that stops answering ends it with a ``RunError``.
    """
    from nexus_uav._src.api.sim import Sim

    if (control_port := getattr(args, "control_port", None)) is None:
        with Sim.from_args(args) as sim:
            sim.run()  # drives setup, which binds the lockstep port PX4 dials, and then every tick, on this thread
        return

    from nexus_uav._src.cli.control import LOOPBACK_HOST, ControlServer
    from nexus_uav._src.core.errors import RunError
    from nexus_uav._src.core.interrupts import stop_signals

    try:
        control = ControlServer(port=control_port)
    except OSError as exc:
        raise RunError(f"cannot bind control server on {LOOPBACK_HOST}:{control_port}: {exc}") from exc
    with stop_signals(), control, Sim.from_args(args) as sim:
        _run_with_control(sim, control)


def main() -> None:
    parser = sim_argparser(description="Fly a vehicle against PX4 SITL over the HIL link.")
    parser.allow_abbrev = False
    parser.add_argument("command", nargs="?", default="run", choices=["run"], help="subcommand")
    parser.add_argument(
        "--control-port",
        type=int,
        default=None,
        metavar="PORT",
        help="bind a loopback HTTP control server on 127.0.0.1:PORT (0 picks a free port)",
    )
    args = parser.parse_args()

    if args.log and args.view:  # serve or file, never both: a live server and a complete .rrd can't coexist in-process
        parser.error("--log (write .rrd) and --view (serve viewer) are mutually exclusive, pick one")
    if args.control_port is not None and not (0 <= args.control_port <= 65535):
        parser.error(f"--control-port must be between 0 and 65535, got {args.control_port}")
    try:
        parse_peer_args(getattr(args, "peer", ()), getattr(args, "no_peer", ()))
    except ValueError as exc:
        parser.error(str(exc))

    from nexus_uav._src.core.errors import MissingExtraError, RunError

    try:
        _run(args)
    except (RunError, MissingExtraError) as exc:  # missing optional extra or lost peer: say why, no traceback
        raise SystemExit(f"nexus: {exc}") from None


if __name__ == "__main__":
    main()
