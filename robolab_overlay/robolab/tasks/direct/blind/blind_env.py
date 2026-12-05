"""BaseEnv + command shaping for drift-free straight walking."""
from __future__ import annotations

import torch

from robolab.tasks.direct.base.base_env import BaseEnv


class BlindEnv(BaseEnv):
    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        gen = self.command_generator
        orig = gen._resample_command
        ratio = cfg.straight_env_ratio

        def _resample(env_ids):
            orig(env_ids)
            if len(env_ids) == 0:
                return
            cmd = gen.vel_command_b
            ids = torch.as_tensor(env_ids, device=cmd.device)
            # joystick-like deadband so "almost zero" is exactly zero
            sub = cmd[ids]
            sub[:, :2] = torch.where(sub[:, :2].abs() < 0.1, torch.zeros_like(sub[:, :2]), sub[:, :2])
            sub[:, 2] = torch.where(sub[:, 2].abs() < 0.1, torch.zeros_like(sub[:, 2]), sub[:, 2])
            # straight-line envs: pure translation with exactly zero yaw-rate command
            straight = torch.rand(len(ids), device=cmd.device) < ratio
            sub[straight, 2] = 0.0
            cmd[ids] = sub
            gen.is_heading_env[ids[straight]] = False
            # spin-in-place envs: zero translation, clear yaw command (keeps "turn on the spot" alive
            # when many envs are trained to stand perfectly still)
            spin_ratio = getattr(cfg, "spin_env_ratio", 0.0)
            if spin_ratio > 0:
                spin = (torch.rand(len(ids), device=cmd.device) < spin_ratio) & ~straight
                n = int(spin.sum())
                if n:
                    mag = torch.empty(n, device=cmd.device).uniform_(0.3, cfg.commands.ranges.ang_vel_z[1])
                    sgn = torch.where(torch.rand(n, device=cmd.device) < 0.5, -1.0, 1.0)
                    cmd[ids[spin], 0:2] = 0.0
                    cmd[ids[spin], 2] = mag * sgn
                    gen.is_heading_env[ids[spin]] = False
                    gen.is_standing_env[ids[spin]] = False

        gen._resample_command = _resample
        # resample once more so initial commands follow the same rules
        gen.reset(torch.arange(self.num_envs, device=self.device))

    def update_terrain_levels(self, env_ids):
        """Survival-based curriculum.

        The stock rule (promote only after walking > half a tile) stalls around level 4 because
        turning / slow / standing commands never cover 4 m. Here an env is promoted when it
        survived the episode and left the 2 m spawn platform (so it actually met the obstacle),
        and demoted only when it fell.
        """
        distance = torch.norm(self.robot.data.root_pos_w.torch[env_ids, :2] - self.scene.env_origins[env_ids, :2], dim=1)
        fell = self.reset_terminated[env_ids]
        move_up = (~fell & (distance > 2.0)) | (distance > self.cfg.scene_context.terrain_generator.size[0] / 2)
        move_down = fell & ~move_up
        self.scene.terrain.update_env_origins(env_ids, move_up, move_down)
        return {"Curriculum/terrain_levels": torch.mean(self.scene.terrain.terrain_levels.float())}
