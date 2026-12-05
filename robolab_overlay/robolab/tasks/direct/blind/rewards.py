import torch

from robolab.tasks.direct.base.mdp.rewards import feet_contact_without_cmd


def feet_contact_without_cmd_still(env, sensor_cfg, force_type="normal", max_body_vel=0.3):
    """Double-support reward for zero command, but only while the base is (nearly) still,
    so recovery steps after a kick are not discouraged."""
    asset = env.scene["robot"]
    body_vel = torch.linalg.norm(asset.data.root_lin_vel_b.torch[:, :2], dim=1) + torch.abs(asset.data.root_ang_vel_b.torch[:, 2])
    return feet_contact_without_cmd(env, sensor_cfg, force_type) * (body_vel < max_body_vel).float()


def feet_still_without_cmd(env, sensor_cfg, asset_cfg, max_body_vel=0.3, force_type="normal"):
    """Penalty for lifting or sliding feet when the command is zero and the base is calm.

    Stepping in place is what PPO converges to under frequent pushes; this makes the
    quiet-standing optimum "both feet planted, no foot motion". Gated off while the base
    moves faster than max_body_vel, so recovery steps after a kick are free.
    """
    from robolab.tasks.direct.base.mdp.rewards import _contact_forces

    asset = env.scene["robot"]
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    contacts = _contact_forces(contact_sensor, force_type, history=True)[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    foot_speed = asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :].norm(dim=-1)
    pen = (~contacts).float().sum(dim=1) + foot_speed.sum(dim=1)
    cmd = torch.norm(env.command_generator.command[:, :2], dim=1) + torch.abs(env.command_generator.command[:, 2])
    body_vel = torch.linalg.norm(asset.data.root_lin_vel_b.torch[:, :2], dim=1) + torch.abs(asset.data.root_ang_vel_b.torch[:, 2])
    pen *= ((cmd < 0.01) & (body_vel < max_body_vel)).float()
    pen *= torch.clamp(-asset.data.projected_gravity_b.torch[:, 2], 0, 0.7) / 0.7
    return pen
