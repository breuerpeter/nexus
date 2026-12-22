"""Open ``quad`` generic quadrotor: the concrete vehicle config for the GoTo task in Isaac Lab.

Supplies the robot, the ``quad`` Universal Scene Description (USD) ArticulationCfg, and its frame,
the base link ``body_frd`` and the Forward Right Down (FRD) thrust sign, to the vehicle-agnostic
:class:`~nexus_rl.tasks.direct.goto.goto_env.GoToEnv`, and registers the task
``Nexus-Quad-GoTo-Direct-v0``.
"""

from __future__ import annotations

import gymnasium as gym
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim import schemas
from isaaclab.utils.configclass import configclass
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

from ..goto_env import GoToEnvCfg

_TASK = "nexus_rl.tasks.direct.goto"


def _resolve_quad_usd() -> str:
    """Resolve the openly licensed ``quad`` USD from the bundled catalog."""
    from nexus_uav import Catalog

    return str(Catalog.from_yaml().fetch_vehicle("quad"))


def _spawn_quad_freeflying(prim_path, cfg, translation=None, orientation=None):
    """Load the ``quad`` USD into the stage and turn off its baked world->base fixed joint."""
    from isaaclab.sim.spawners.from_files import spawn_from_usd
    from pxr import UsdPhysics

    if not cfg.usd_path:
        cfg.usd_path = _resolve_quad_usd()
    prim = spawn_from_usd(prim_path, cfg, translation, orientation)
    joint = prim.GetStage().GetPrimAtPath(f"{prim.GetPath()}/Physics/root_joint")
    if joint.IsValid():
        UsdPhysics.Joint(joint).GetJointEnabledAttr().Set(False)
    return prim


QUAD_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path="",
        func=_spawn_quad_freeflying,
        rigid_props=schemas.UsdPhysicsRigidBodyCfg(),
        articulation_props=NewtonArticulationCfg(self_collision_enabled=False),
        copy_from_source=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.5),
        rot=(0.0, 1.0, 0.0, 0.0),
        joint_pos={".*": 0.0},
        joint_vel={".*": 0.0},
    ),
    actuators={"dummy": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=0.0, damping=0.0)},
)
"""Open ``quad`` articulation (base ``body_frd`` + 4 rotors), spawned from the bundled catalog."""


@configclass
class QuadGoToEnvCfg(GoToEnvCfg):
    """The GoTo task on the openly licensed ``quad`` vehicle, tuned for stock PX4 rate-loop transfer."""

    # Match stock PX4 none_iris inner rate bandwidth (~20 1/s closed-loop on quad's 33 ms motors)
    # and the ~1-step (20 ms) Offboard transport lag, while regularizing action chatter and rates so
    # the policy emits smooth, sub-saturation body-rate commands without triggering PX4 limit cycles.
    rate_gain: float = 20.0
    action_delay_steps: int = 1
    ang_vel_reward_scale: float = -0.3
    action_rate_reward_scale: float = -2.5
    rate_action_reward_scale: float = -1.5
    yaw_rate_reward_scale: float = -1.0

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = QUAD_CFG
        self.base_body = "body_frd"
        self.thrust_sign = -1.0


gym.register(
    id="Nexus-Quad-GoTo-Direct-v0",
    entry_point=f"{_TASK}.goto_env:GoToEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_TASK}.config.quad:QuadGoToEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_TASK}.agents.rsl_rl_ppo_cfg:GoToPPORunnerCfg",
    },
)
