"""RPO blind locomotion: omni-directional walking on mixed terrain, blind stairs,
fixed 3 kg head, 0-6 kg backpack payload and strong push (kick) recovery.

Actor observations are identical to the stock RPO-Flat/Rough tasks
(ang_vel, gravity, cmd, dof_pos, dof_vel, last_action; 10 frames, frame_major),
so the exported policy drops into roboparty_inference robots/rpo/configs/default.yaml.
The critic additionally sees base lin vel, contacts, feet clearance and a height scan.
"""

import isaaclab.terrains as terrain_gen
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from isaaclab.utils import configclass

from robolab.assets import ISAAC_DATA_DIR
from robolab.assets.robots import RPO_CFG
from robolab.tasks.direct.base import mdp
from robolab.tasks.direct.base.rpo_env_cfg import RPORoughEnvCfg
from robolab.tasks.direct.base.scene_cfg import SceneCfg

# 3 kg head merged into torso_link (see ~/rp_ws/tools/add_head.py)
RPO_HEAD_CFG = RPO_CFG.copy()
RPO_HEAD_CFG.spawn = RPO_CFG.spawn.replace(asset_path=f"{ISAAC_DATA_DIR}/robots/roboparty/rpo/urdf/rpo_head.urdf")

BLIND_TERRAINS_CFG = TerrainGeneratorCfg(
    curriculum=True,
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    use_cache=False,
    sub_terrains={
        # hard floor
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.12),
        # mats / uneven floor / bumpy outdoor ground
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.14, noise_range=(-0.02, 0.05), noise_step=0.01, border_width=0.25
        ),
        "waves": terrain_gen.HfWaveTerrainCfg(proportion=0.06, amplitude_range=(0.01, 0.08), num_waves=4, border_width=0.25),
        "bumps": terrain_gen.HfDiscreteObstaclesTerrainCfg(
            proportion=0.06, obstacle_height_mode="choice", obstacle_width_range=(0.25, 0.8),
            obstacle_height_range=(0.02, 0.08), num_obstacles=30, platform_width=1.5, border_width=0.25,
        ),
        "grid": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.06, grid_width=0.45, grid_height_range=(0.01, 0.08), platform_width=2.0
        ),
        "slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.06, slope_range=(0.0, 0.3), platform_width=2.0, border_width=0.25
        ),
        "inv_slope": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.06, slope_range=(0.0, 0.3), platform_width=2.0, border_width=0.25
        ),
        # blind stairs, up and down, typical indoor tread depths
        "stairs_up_26": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.11, step_height_range=(0.03, 0.17), step_width=0.26, platform_width=2.0, border_width=1.0, holes=False
        ),
        "stairs_up_32": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.11, step_height_range=(0.03, 0.17), step_width=0.32, platform_width=2.0, border_width=1.0, holes=False
        ),
        "stairs_down_26": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.11, step_height_range=(0.03, 0.17), step_width=0.26, platform_width=2.0, border_width=1.0, holes=False
        ),
        "stairs_down_32": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.11, step_height_range=(0.03, 0.17), step_width=0.32, platform_width=2.0, border_width=1.0, holes=False
        ),
    },
)


@configclass
class RPOBlindEnvCfg(RPORoughEnvCfg):
    # push strength (m/s of base velocity change); raised in stage 2
    push_lin: float = 0.8
    push_ang: float = 0.8
    # fraction of moving envs whose yaw-rate command is exactly zero (anti-drift)
    straight_env_ratio: float = 0.3

    def __post_init__(self):
        super().__post_init__()
        self.scene_context.num_envs = 4096
        # actor keeps 10-frame history (deploy format); critic has privileged state, 3 frames is enough
        self.robot.critic_obs_history_length = 3
        self.scene_context.robot = RPO_HEAD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene_context.terrain_generator = BLIND_TERRAINS_CFG
        self.scene_context.max_init_terrain_level = 3
        self.scene_context.height_scanner.enable_height_scan = True          # critic only
        self.scene_context.height_scanner.enable_height_scan_actor = False   # blind actor
        self.scene = SceneCfg(config=self.scene_context, physics_dt=self.sim.dt, step_dt=self.decimation * self.sim.dt)

        # --- commands: forward/back/lateral/turn, heading-hold for half the envs ---
        self.commands.ranges.lin_vel_x = (-0.6, 1.0)
        self.commands.ranges.lin_vel_y = (-0.5, 0.5)
        self.commands.ranges.ang_vel_z = (-1.2, 1.2)
        self.commands.rel_heading_envs = 0.4
        self.commands.rel_standing_envs = 0.12
        self.commands.resampling_time_range = (4.0, 10.0)

        # --- head is in the model; torso payload 0..6 kg (5 kg backpack + margin), shifted COM ---
        self.events.add_base_mass.params["asset_cfg"].body_names = ["torso_link"]
        self.events.add_base_mass.params["mass_distribution_params"] = (-1.0, 6.5)
        self.events.randomize_rigid_body_com.params["asset_cfg"].body_names = ["torso_link"]
        self.events.randomize_rigid_body_com.params["com_range"] = {"x": (-0.08, 0.04), "y": (-0.03, 0.03), "z": (-0.04, 0.10)}
        self.events.randomize_base_com = EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=["base_link"]),
                "com_range": {"x": (-0.02, 0.02), "y": (-0.02, 0.02), "z": (-0.02, 0.02)},
            },
        )
        self.events.scale_link_mass.params["mass_distribution_params"] = (0.85, 1.15)
        self.events.scale_actuator_gains.params["stiffness_distribution_params"] = (0.85, 1.15)
        self.events.scale_actuator_gains.params["damping_distribution_params"] = (0.85, 1.15)
        self.events.scale_joint_parameters.params["friction_distribution_params"] = (0.8, 1.2)
        # hard floor vs mats vs slippery tiles
        self.events.physics_material.params["static_friction_range"] = (0.3, 1.5)
        self.events.physics_material.params["dynamic_friction_range"] = (0.25, 1.2)
        self.events.physics_material.params["restitution_range"] = (0.0, 0.2)

        # --- kicks: random base velocity impulses every 3-7 s ---
        self.events.push_robot.interval_range_s = (3.0, 7.0)
        self.events.push_robot.params["velocity_range"] = {
            "x": (-self.push_lin, self.push_lin),
            "y": (-self.push_lin, self.push_lin),
            "z": (-0.2, 0.2),
            "roll": (-self.push_ang, self.push_ang),
            "pitch": (-self.push_ang, self.push_ang),
            "yaw": (-self.push_ang, self.push_ang),
        }

        # --- rewards: tighter tracking (no drift), allow recovery steps on pushes/stairs ---
        r = self.reward
        r.track_lin_vel_xy_exp.weight = 1.5
        r.track_lin_vel_xy_exp.params["std"] = 0.35
        r.track_ang_vel_z_exp.weight = 1.2
        r.track_ang_vel_z_exp.params["std"] = 0.5
        r.feet_air_time.weight = 0.5
        r.feet_stumble.weight = -0.5
        r.feet_force.weight = -1e-3
        r.dof_pos_limits.weight = -2.0
        r.undesired_contacts.weight = -1.0
        r.flat_orientation_l2.weight = -1.0
        r.termination_penalty.weight = -200.0


def _stairs(cls, p, w):
    return cls(proportion=p, step_height_range=(0.05, 0.20), step_width=w, platform_width=2.0, border_width=1.0, holes=False)


# stage 2: 60% stairs up to 20 cm (real stairs are 15-17 cm), keeps some of every other terrain
BLIND_HARD_TERRAINS_CFG = BLIND_TERRAINS_CFG.replace(
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.08),
        "random_rough": BLIND_TERRAINS_CFG.sub_terrains["random_rough"].replace(proportion=0.10),
        "waves": BLIND_TERRAINS_CFG.sub_terrains["waves"].replace(proportion=0.04),
        "bumps": BLIND_TERRAINS_CFG.sub_terrains["bumps"].replace(proportion=0.04),
        "grid": BLIND_TERRAINS_CFG.sub_terrains["grid"].replace(proportion=0.04),
        "slope": BLIND_TERRAINS_CFG.sub_terrains["slope"].replace(proportion=0.05),
        "inv_slope": BLIND_TERRAINS_CFG.sub_terrains["inv_slope"].replace(proportion=0.05),
        "stairs_up_26": _stairs(terrain_gen.MeshPyramidStairsTerrainCfg, 0.15, 0.26),
        "stairs_up_30": _stairs(terrain_gen.MeshPyramidStairsTerrainCfg, 0.15, 0.30),
        "stairs_down_26": _stairs(terrain_gen.MeshInvertedPyramidStairsTerrainCfg, 0.15, 0.26),
        "stairs_down_30": _stairs(terrain_gen.MeshInvertedPyramidStairsTerrainCfg, 0.15, 0.30),
    }
)


@configclass
class RPOBlindKickEnvCfg(RPOBlindEnvCfg):
    """Stage 2: real-height stairs, full payload range, strong kicks."""

    push_lin: float = 1.2
    push_ang: float = 1.2

    def __post_init__(self):
        super().__post_init__()
        self.scene_context.terrain_generator = BLIND_HARD_TERRAINS_CFG
        self.scene_context.max_init_terrain_level = 4
        self.scene = SceneCfg(config=self.scene_context, physics_dt=self.sim.dt, step_dt=self.decimation * self.sim.dt)
        self.events.push_robot.interval_range_s = (2.0, 5.0)


@configclass
class RPOBlindPlayEnvCfg(RPOBlindEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene_context.num_envs = 50
        self.scene_context.max_init_terrain_level = 9
        self.scene = SceneCfg(config=self.scene_context, physics_dt=self.sim.dt, step_dt=self.decimation * self.sim.dt)


@configclass
class RPOBlindFinalEnvCfg(RPOBlindKickEnvCfg):
    """Stage 3: more standing-and-kicked samples, recovery steps allowed, push margin to 1.4 m/s."""

    push_lin: float = 1.4
    push_ang: float = 1.2

    def __post_init__(self):
        super().__post_init__()
        from .rewards import feet_contact_without_cmd_still

        self.commands.rel_standing_envs = 0.2
        self.reward.feet_contact_without_cmd.func = feet_contact_without_cmd_still


BLIND_POLISH_TERRAINS_CFG = BLIND_HARD_TERRAINS_CFG.replace(
    sub_terrains={
        **{k: v.replace(proportion=p) for k, p in (("flat", 0.15), ("random_rough", 0.15), ("waves", 0.05), ("bumps", 0.05),
                                                  ("grid", 0.05), ("slope", 0.05), ("inv_slope", 0.05))
           for v in [BLIND_HARD_TERRAINS_CFG.sub_terrains[k]]},
        **{k: BLIND_HARD_TERRAINS_CFG.sub_terrains[k].replace(proportion=0.1125)
           for k in ("stairs_up_26", "stairs_up_30", "stairs_down_26", "stairs_down_30")},
    }
)


@configclass
class RPOBlindPolishEnvCfg(RPOBlindFinalEnvCfg):
    """Stage 4: recover velocity tracking on flat ground while keeping stairs/kick skills."""

    push_lin: float = 1.2
    push_ang: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        self.scene_context.terrain_generator = BLIND_POLISH_TERRAINS_CFG
        self.scene = SceneCfg(config=self.scene_context, physics_dt=self.sim.dt, step_dt=self.decimation * self.sim.dt)
        self.events.push_robot.interval_range_s = (3.0, 6.0)
        self.commands.rel_standing_envs = 0.15
        self.reward.track_lin_vel_xy_exp.weight = 2.0


@configclass
class RPOBlindStillEnvCfg(RPOBlindFinalEnvCfg):
    """Stage 5 (6500 -> 7499): zero command -> stand fully still (no stepping in place).

    On its own this stage makes the policy ignore pure-yaw commands (no turning on the spot),
    see RPOBlindStillSpinEnvCfg for the fix.
    """

    spin_env_ratio: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        from .rewards import feet_still_without_cmd

        self.commands.rel_standing_envs = 0.3
        r = self.reward
        r.feet_contact_without_cmd.weight = 0.5
        r.stand_still.weight = -0.5
        r.feet_still_without_cmd = RewTerm(
            func=feet_still_without_cmd,
            weight=-1.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=[".*ankle_roll.*"]),
                "asset_cfg": SceneEntityCfg("robot", body_names=[".*_ankle_roll.*"]),
            },
        )


@configclass
class RPOBlindStillSpinEnvCfg(RPOBlindStillEnvCfg):
    """Stage 5b (7499 -> 8498, final): stand-still rewards + 15% spin-in-place commands."""

    spin_env_ratio: float = 0.15

    def __post_init__(self):
        super().__post_init__()
        self.commands.rel_standing_envs = 0.25
