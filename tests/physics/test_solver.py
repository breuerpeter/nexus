"""Solver setup on CPU and CUDA and collision skipping for MuJoCo, #98.

Real builds on the Warp CPU and CUDA backends; skipped without newton.
"""

import types

import numpy as np
import pytest
import warp as wp

newton = pytest.importorskip("newton")

from nexus_uav._src.physics.physics import NewtonPhysics, make_solver  # noqa: E402


def _falling_box():
    """A single free box 0.5 m over a ground plane."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    body = builder.add_body(xform=(0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0))
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    return builder.finalize()


def test_mujoco_uses_cpu_backend_and_skips_newton_collide(warp_cpu, monkeypatch):
    """On CPU, ``SolverMuJoCo`` enables ``use_mujoco_cpu`` and skips Newton's collision pipeline.

    Given a free box over a ground plane on CPU, when ``NewtonPhysics`` builds, settles and steps with the
    ``mujoco`` solver, then ``solver.use_mujoco_cpu`` is ``True``, ``CollisionPipeline`` runs zero times, and the
    box still settles onto the ground plane.
    """
    model = _falling_box()
    calls = 0

    def fail_pipeline(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise AssertionError("SolverMuJoCo must not construct newton.CollisionPipeline")

    monkeypatch.setattr(newton, "CollisionPipeline", fail_pipeline)
    physics = NewtonPhysics(model=model, cfg={"physics": {"dt": 0.004, "solver": "mujoco"}})
    state = physics.reset()
    physics.step(state, 0.004)

    z = float(state.body_q.numpy()[0, 2])
    assert (physics.solver.use_mujoco_cpu, physics.collision_pipeline, physics.contacts, calls, 0.05 < z < 0.2) == (
        True,
        None,
        None,
        0,
        True,
    )


def test_make_solver_passes_use_mujoco_cpu_from_model_device(warp_cpu):
    """``make_solver`` enables ``use_mujoco_cpu`` on CPU with MuJoCo contacts and rejects incompatible combos."""
    model = _falling_box()
    default_solver, default_collide = make_solver("mujoco", model)
    warp_solver, warp_collide = make_solver("mujoco", model, use_mujoco_cpu=False)
    newton_contacts_solver, newton_collide = make_solver("mujoco", model, use_mujoco_contacts=False)

    with pytest.raises(ValueError, match="use_mujoco_cpu=True requires use_mujoco_contacts=True"):
        make_solver("mujoco", model, use_mujoco_cpu=True, use_mujoco_contacts=False)

    assert (
        isinstance(default_solver, newton.solvers.SolverMuJoCo),
        default_solver.use_mujoco_cpu,
        default_collide,
        isinstance(warp_solver, newton.solvers.SolverMuJoCo),
        warp_solver.use_mujoco_cpu,
        warp_collide,
        isinstance(newton_contacts_solver, newton.solvers.SolverMuJoCo),
        newton_contacts_solver.use_mujoco_cpu,
        newton_collide,
    ) == (True, True, False, True, False, False, True, False, True)


def test_mujoco_with_use_mujoco_contacts_false_consumes_newton_contacts(warp_cpu, monkeypatch):
    """When ``use_mujoco_contacts=False``, ``SolverMuJoCo`` uses ``mujoco-warp`` and consumes Newton contacts."""
    model_with = _falling_box()
    calls = 0
    orig_collide = newton.CollisionPipeline.collide

    def count_collide(self, state, contacts, *args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_collide(self, state, contacts, *args, **kwargs)

    monkeypatch.setattr(newton.CollisionPipeline, "collide", count_collide)
    physics_with = NewtonPhysics(
        model=model_with,
        cfg={"physics": {"dt": 0.004, "solver": "mujoco", "use_mujoco_contacts": False}},
    )
    state_with = physics_with.reset()
    physics_with.step(state_with, 0.004)
    z_with = float(state_with.body_q.numpy()[0, 2])

    # Suppressing Newton's reported contacts makes the box fall through the ground plane, proving the solver
    # consumes the contacts produced by CollisionPipeline.collide() rather than running internal MuJoCo collision.
    model_empty = _falling_box()

    def empty_collide(self, state, contacts, *args, **kwargs):
        orig_collide(self, state, contacts, *args, **kwargs)
        contacts.rigid_contact_count.zero_()

    monkeypatch.setattr(newton.CollisionPipeline, "collide", empty_collide)
    physics_empty = NewtonPhysics(
        model=model_empty,
        cfg={
            "physics": {
                "dt": 0.004,
                "solver": "mujoco",
                "use_mujoco_contacts": False,
                "spawn": {"pos": [0.0, 0.0, 0.5]},
            }
        },
    )
    state_empty = physics_empty.reset()
    for _ in range(150):
        physics_empty.step(state_empty, 0.004)
    z_empty = float(state_empty.body_q.numpy()[0, 2])

    assert (
        physics_with.solver.use_mujoco_cpu,
        physics_with._newton_collide,
        physics_with.contacts is not None,
        calls > 0,
        0.05 < z_with < 0.2,
        z_empty < 0.0,
    ) == (False, True, True, True, True, True)


def test_semi_implicit_still_calls_newton_collide(warp_cpu, monkeypatch):
    """Non-MuJoCo solvers still run Newton's ``CollisionPipeline.collide()`` when contacts are on."""
    model = _falling_box()
    calls = 0
    orig_collide = newton.CollisionPipeline.collide

    def count_collide(self, state, contacts, *args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_collide(self, state, contacts, *args, **kwargs)

    monkeypatch.setattr(newton.CollisionPipeline, "collide", count_collide)
    physics = NewtonPhysics(
        model=model,
        cfg={"physics": {"dt": 0.004, "solver": "semi_implicit", "contacts": True, "spawn": {"pos": [0.0, 0.0, 1.0]}}},
    )
    state = physics.reset()
    physics.step(state, 0.004)

    assert calls == 2  # once in __init__, once in step


@pytest.mark.parametrize("truthy", [True, 1, np.bool_(True)], ids=["bool-true", "int-1", "np-bool-true"])
def test_make_solver_rejects_use_mujoco_cpu_on_non_cpu_model(truthy):
    """``make_solver`` normalizes truthy ``use_mujoco_cpu`` values and rejects them on non-CPU models."""
    cuda_like = types.SimpleNamespace(device=types.SimpleNamespace(is_cpu=False))
    with pytest.raises(ValueError, match="use_mujoco_cpu=True requires a CPU model"):
        make_solver("mujoco", cuda_like, use_mujoco_cpu=truthy)


@pytest.mark.gpu
def test_make_solver_disables_mujoco_cpu_on_cuda():
    """On a CUDA model, ``make_solver`` leaves ``use_mujoco_cpu`` off and rejects truthy ``use_mujoco_cpu``."""
    with wp.ScopedDevice("cuda:0"):
        model = _falling_box()
        solver, needs_contacts = make_solver("mujoco", model)
        for truthy in (True, 1, np.bool_(True)):
            with pytest.raises(ValueError, match="use_mujoco_cpu=True requires a CPU model"):
                make_solver("mujoco", model, use_mujoco_cpu=truthy)

    assert (isinstance(solver, newton.solvers.SolverMuJoCo), solver.use_mujoco_cpu, needs_contacts) == (
        True,
        False,
        False,
    )


@pytest.mark.gpu
def test_mujoco_on_cuda_skips_newton_collide_and_settles_on_ground(monkeypatch):
    """On CUDA, ``mujoco-warp`` skips Newton's collision pipeline and still settles a falling box onto the ground."""
    with wp.ScopedDevice("cuda:0"):
        model = _falling_box()
        calls = 0

        def fail_pipeline(*args, **kwargs):
            nonlocal calls
            calls += 1
            raise AssertionError("SolverMuJoCo must not construct newton.CollisionPipeline")

        monkeypatch.setattr(newton, "CollisionPipeline", fail_pipeline)
        physics = NewtonPhysics(model=model, cfg={"physics": {"dt": 0.004, "solver": "mujoco"}})
        state = physics.reset()
        physics.step(state, 0.004)
        z = float(state.body_q.numpy()[0, 2])

    assert (physics.solver.use_mujoco_cpu, physics.collision_pipeline, physics.contacts, calls, 0.05 < z < 0.2) == (
        False,
        None,
        None,
        0,
        True,
    )


def test_make_solver_validates_deterministic_mode():
    """``make_solver`` rejects unknown deterministic mode strings."""
    cpu_like = types.SimpleNamespace(device=types.SimpleNamespace(is_cpu=True))
    with pytest.raises(ValueError, match="unknown deterministic mode"):
        make_solver("mujoco", cpu_like, deterministic="bogus")


@pytest.mark.gpu
def test_mujoco_on_cuda_honors_run_to_run_deterministic_mode():
    """On CUDA, ``deterministic=wp.DeterministicMode.RUN_TO_RUN`` enables MuJoCo-Warp determinism."""
    import mujoco_warp

    with wp.ScopedDevice("cuda:0"):
        model = _falling_box()
        solver, _ = make_solver("mujoco", model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        assert solver.mjw_model.opt.deterministic == int(mujoco_warp.DeterminismType.ALL)
