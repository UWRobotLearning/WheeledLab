from pxr import Sdf

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.sim.schemas import apply_namespaced
from isaaclab.utils import configclass
from isaaclab_isaacsim.physics import PhysxCfg
from isaaclab_isaacsim.sim.spawners.materials import PhysxMaterialCfg
from isaaclab_ov.physics import OvPhysxCfg

# PhysX scene settings with the values Isaac Lab 2.0.2 used. Isaac Lab 3.x changed some defaults, and OvPhysX takes any
# setting left unset from the USD stage. OvPhysX has no switch for `enable_stabilization`, which 2.0.2 turned on.
WHEELEDLAB_PHYSX_CFG = OvPhysxCfg(
    enable_external_forces_every_iteration=False,  # 3.x default: True
    solver_type=1,  # TGS
    bounce_threshold_velocity=0.5,
    friction_offset_threshold=0.04,
    friction_correlation_distance=0.025,
)

# The same settings for tasks that run on Isaac Sim (Kit), which has its own PhysX and does have the stabilization switch.
WHEELEDLAB_KIT_PHYSX_CFG = PhysxCfg(
    enable_external_forces_every_iteration=False,  # 3.x default: True
    enable_stabilization=True,  # 3.x default: False
    solver_type=1,  # TGS
    bounce_threshold_velocity=0.5,
    friction_offset_threshold=0.04,
    friction_correlation_distance=0.025,
)


def apply_combine_modes(cfg, prim_path, stage=None):
    """Write the material settings, storing the combine modes as USD tokens.

    Isaac Lab 3.1.0 stores them as strings. OvPhysX only reads tokens, so without this it ignores them silently and
    averages the friction of the wheels and the ground instead of multiplying it.
    """
    applied = apply_namespaced(cfg, prim_path, stage)
    prim = (stage or sim_utils.get_current_stage()).GetPrimAtPath(prim_path)
    for name in ("frictionCombineMode", "restitutionCombineMode", "dampingCombineMode"):
        attribute = prim.GetAttribute(f"physxMaterial:{name}")
        if attribute and attribute.GetTypeName() == Sdf.ValueTypeNames.String:
            value = attribute.Get()
            prim.RemoveProperty(attribute.GetName())
            prim.CreateAttribute(f"physxMaterial:{name}", Sdf.ValueTypeNames.Token).Set(value)
    return applied


@configclass
class CombineModeCfg(PhysxMaterialCfg):
    """PhysX material settings whose combine modes also take effect with OvPhysX"""

    func = apply_combine_modes


def set_default_joint_state(env, env_ids, asset_cfg: SceneEntityCfg):
    """Set all joints to their default positions and velocities."""
    asset: Articulation = env.scene[asset_cfg.name]
    asset.write_joint_position_to_sim_index(position=asset.data.default_joint_pos.torch)
    asset.write_joint_velocity_to_sim_index(velocity=asset.data.default_joint_vel.torch)


# OvPhysX warms up with a tiny simulation step, which leaves the stiff suspension joints moving at about 100 m/s. The
# reset events of these tasks do not touch the joints, so without this term every car is thrown into the air in its
# first episode.
SettleJointsOnStartup = EventTermCfg(
    func=set_default_joint_state,
    mode="startup",
    params={"asset_cfg": SceneEntityCfg("robot")},
)
