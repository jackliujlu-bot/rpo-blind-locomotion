"""MuJoCo sim2sim acceptance tests for an RPO blind locomotion policy.

Replicates roboparty_inference robots/rpo/configs/default.yaml:
  obs frame = ang_vel(3) gravity_b(3) cmd(3) dof_pos-default(23) dof_vel(23) last_action(23)
  10 frames, frame_major (oldest first), 50 Hz policy, PD at 1 kHz, action_scale 0.25.

Usage: python sim2sim_eval.py <policy.pt|policy.onnx> [--only name ...] [--video out_dir]
"""
import argparse
import json
import os
import sys

import mujoco
import numpy as np

# MJCF folder of rpo_description that contains rpo_head.xml / rpo_terrain_head.xml / rpo_stairs_head.xml
# (written by tools/add_head.py). Override with RPO_MJCF_DIR.
D = os.environ.get("RPO_MJCF_DIR", os.path.expanduser("~/rp_ws/roboparty_train/robolab/data/robots/roboparty/rpo/mjcf"))
ISAAC_ORDER = [
    "left_thigh_yaw_joint", "right_thigh_yaw_joint", "torso_joint",
    "left_thigh_roll_joint", "right_thigh_roll_joint",
    "left_arm_pitch_joint", "right_arm_pitch_joint",
    "left_thigh_pitch_joint", "right_thigh_pitch_joint",
    "left_arm_roll_joint", "right_arm_roll_joint",
    "left_knee_joint", "right_knee_joint",
    "left_arm_yaw_joint", "right_arm_yaw_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_elbow_pitch_joint", "right_elbow_pitch_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
    "left_elbow_yaw_joint", "right_elbow_yaw_joint",
]
DEFAULT = {"left_thigh_pitch_joint": -0.1, "left_knee_joint": 0.3, "left_ankle_pitch_joint": -0.2,
           "left_arm_pitch_joint": 0.18, "left_arm_roll_joint": 0.06, "left_elbow_pitch_joint": 0.78,
           "right_thigh_pitch_joint": -0.1, "right_knee_joint": 0.3, "right_ankle_pitch_joint": -0.2,
           "right_arm_pitch_joint": 0.18, "right_arm_roll_joint": -0.06, "right_elbow_pitch_joint": 0.78}


def gains(name):
    if "ankle" in name:
        return 40.0, 2.0
    if "knee" in name or "torso" in name:
        return 150.0, 5.0
    if "thigh" in name:
        return 100.0, 3.3
    if "elbow_pitch" in name:
        return 30.0, 1.5
    if "elbow_yaw" in name:
        return 20.0, 1.0
    return 40.0, 2.0


class Policy:
    def __init__(self, path):
        self.onnx = path.endswith(".onnx")
        if self.onnx:
            import onnxruntime as ort
            self.s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            self.inp = self.s.get_inputs()[0].name
        else:
            import torch
            self.torch = torch
            self.m = torch.jit.load(path, map_location="cpu").eval()

    def __call__(self, obs):
        if self.onnx:
            return self.s.run(None, {self.inp: obs[None].astype(np.float32)})[0][0]
        with self.torch.no_grad():
            return self.m(self.torch.from_numpy(obs[None]).float()).numpy()[0]


class Sim:
    def __init__(self, xml, stairs=None, payload=0.0, payload_com=(-0.12, 0.0, 0.12), soft=False, friction=None, seed=0):
        spec = mujoco.MjSpec.from_file(xml)
        if soft:  # foam mat: soft, damped floor contact
            for g in spec.geoms:
                if g.name == "ground" or g.type == mujoco.mjtGeom.mjGEOM_HFIELD:
                    g.solref = [0.03, 0.6]
                    g.solimp = [0.5, 0.95, 0.03, 0.5, 2]
        if friction is not None:
            for g in spec.geoms:
                g.friction[0] = friction
        if stairs is not None:  # straight staircase: up N steps, 2 m landing, down N steps
            h, w, n = stairs
            x0 = 1.5
            for i in range(n):
                for (xc, top) in ((x0 + (i + 0.5) * w, (i + 1) * h), (x0 + n * w + 2.0 + (n - i - 0.5) * w, (i + 1) * h)):
                    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[xc, 0, top / 2], size=[w / 2, 1.5, top / 2],
                                            rgba=[0.7, 0.5, 0.35, 1], friction=[1.0, 0.005, 0.0001], contype=1, conaffinity=15, condim=3)
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[x0 + n * w + 1.0, 0, n * h / 2], size=[1.0, 1.5, n * h / 2],
                                    rgba=[0.6, 0.45, 0.3, 1], contype=1, conaffinity=15, condim=3)
        if payload > 0:
            torso = spec.body("torso_link")
            bag = torso.add_body(name="backpack", pos=list(payload_com))
            bag.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.08, 0.14, 0.12], mass=payload,
                         contype=0, conaffinity=0, rgba=[0.9, 0.4, 0.1, 1])
        self.m = spec.compile()
        self.m.opt.timestep = 0.001
        self.d = mujoco.MjData(self.m)
        self.rng = np.random.default_rng(seed)
        self.qadr = np.array([self.m.joint(n).qposadr[0] for n in ISAAC_ORDER])
        self.vadr = np.array([self.m.joint(n).dofadr[0] for n in ISAAC_ORDER])
        self.act = np.array([mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ISAAC_ORDER])
        self.kp = np.array([gains(n)[0] for n in ISAAC_ORDER])
        self.kd = np.array([gains(n)[1] for n in ISAAC_ORDER])
        self.lim = self.m.actuator_ctrlrange[self.act, 1]
        self.default = np.array([DEFAULT.get(n, 0.0) for n in ISAAC_ORDER])
        self.base = self.m.body("base_link").id
        self.torso = self.m.body("torso_link").id
        self.d.qpos[self.qadr] = self.default
        mujoco.mj_forward(self.m, self.d)

    def gravity_b(self):
        R = self.d.xmat[self.base].reshape(3, 3)
        return R.T @ np.array([0, 0, -1.0])

    def ang_vel_b(self):
        return self.d.qvel[3:6].copy()  # free joint angular velocity is in body frame

    def yaw(self):
        R = self.d.xmat[self.base].reshape(3, 3)
        return np.arctan2(R[1, 0], R[0, 0])

    def vel_yaw_frame(self):
        v = self.d.qvel[0:3]
        c, s = np.cos(self.yaw()), np.sin(self.yaw())
        return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])

    def fallen(self):
        return self.gravity_b()[2] > -0.5 or self.d.xpos[self.base][2] - self.ground_z() < 0.35

    def ground_z(self):
        return self.d.xpos[self.base][2] - 0.7 if not hasattr(self, "_gz") else self._gz


def run(policy, sim, schedule, T, kicks=(), noise=True, video=None, latency_ms=0, hold=False):
    """schedule(t)->cmd; kicks: list of (t, force_xyz, duration)."""
    hist = None
    last = np.zeros(23)
    target = sim.default.copy()
    log = dict(t=[], cmd=[], v=[], wz=[], yaw=[], pos=[], fell=False, fell_t=None)
    renderer = mujoco.Renderer(sim.m, 360, 480) if video else None
    frames = []
    cam = mujoco.MjvCamera()
    steps = int(T / 0.02)
    pending = []  # (apply_at_physics_step, target)
    yaw_ref = None
    phys = 0
    for k in range(steps):
        t = k * 0.02
        cmd = np.asarray(schedule(t), dtype=np.float64)
        user_cmd = cmd.copy()
        if hold:  # deploy-side heading hold: when no turn is commanded, close the loop on IMU yaw
            if abs(cmd[2]) < 1e-6 and np.abs(cmd[:2]).sum() > 0:
                if yaw_ref is None:
                    yaw_ref = sim.yaw()
                err = (yaw_ref - sim.yaw() + np.pi) % (2 * np.pi) - np.pi
                cmd[2] = np.clip(1.0 * err, -0.5, 0.5)
            else:
                yaw_ref = None
        jp = sim.d.qpos[sim.qadr] - sim.default
        jv = sim.d.qvel[sim.vadr]
        w = sim.ang_vel_b()
        g = sim.gravity_b()
        if noise:
            w = w + sim.rng.uniform(-0.1, 0.1, 3)
            g = g + sim.rng.uniform(-0.02, 0.02, 3)
            jp = jp + sim.rng.uniform(-0.01, 0.01, 23)
            jv = jv + sim.rng.uniform(-0.5, 0.5, 23)
        frame = np.concatenate([w, g, cmd, jp, jv, last]).astype(np.float32)
        hist = np.tile(frame, (10, 1)) if hist is None else np.vstack([hist[1:], frame])
        a = np.asarray(policy(hist.reshape(-1)), dtype=np.float64)
        last = a.copy()
        pending.append((phys + latency_ms, a * 0.25 + sim.default))
        for _ in range(20):
            while pending and pending[0][0] <= phys:
                target = pending.pop(0)[1]
            phys += 1
            tt = t + _ * 0.001
            sim.d.xfrc_applied[sim.torso] = 0
            for (kt, f, dur) in kicks:
                if kt <= tt < kt + dur:
                    sim.d.xfrc_applied[sim.torso, :3] = f
            tau = sim.kp * (target - sim.d.qpos[sim.qadr]) - sim.kd * sim.d.qvel[sim.vadr]
            sim.d.ctrl[sim.act] = np.clip(tau, -sim.lim, sim.lim)
            mujoco.mj_step(sim.m, sim.d)
        log["t"].append(t); log["cmd"].append(user_cmd.tolist()); log["v"].append(sim.vel_yaw_frame().tolist())
        log["wz"].append(float(sim.d.qvel[5] if False else (sim.d.xmat[sim.base].reshape(3, 3) @ sim.d.qvel[3:6])[2]))
        log["yaw"].append(sim.yaw()); log["pos"].append(sim.d.xpos[sim.base].tolist())
        if renderer and k % 2 == 0:
            cam.lookat[:] = sim.d.xpos[sim.base]; cam.distance = 3.0; cam.azimuth = 135; cam.elevation = -15
            renderer.update_scene(sim.d, cam); frames.append(renderer.render())
        if sim.gravity_b()[2] > -0.5 or sim.d.xpos[sim.base][2] < sim.z0 - 0.35:
            log["fell"] = True; log["fell_t"] = t
            break
    if video and frames:
        import cv2
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
        for f in frames:
            vw.write(f[:, :, ::-1])
        vw.release()
    return log


def summarize(log, settle=2.0):
    t = np.array(log["t"]); idx = t >= settle
    if idx.sum() < 5:
        return dict(fell=log["fell"], fell_t=log["fell_t"])
    cmd = np.array(log["cmd"])[idx]; v = np.array(log["v"])[idx]; wz = np.array(log["wz"])[idx]
    yaw = np.unwrap(np.array(log["yaw"])[idx]); pos = np.array(log["pos"])[idx]
    out = dict(
        fell=log["fell"], fell_t=log["fell_t"],
        vx_err=float(np.mean(np.abs(cmd[:, 0] - v[:, 0]))),
        vy_err=float(np.mean(np.abs(cmd[:, 1] - v[:, 1]))),
        wz_err=float(np.mean(np.abs(cmd[:, 2] - wz))),
        vx_mean=float(v[:, 0].mean()), vy_mean=float(v[:, 1].mean()), wz_mean=float(wz.mean()),
        dist=float(np.linalg.norm(pos[-1, :2] - pos[0, :2])),
        climb=float(pos[:, 2].max() - pos[0, 2]),
    )
    if np.allclose(cmd[:, 2], 0) and np.allclose(cmd[:, 1], 0) and np.abs(cmd[:, 0]).max() > 0:
        # straight-line test: heading drift and lateral deviation from the initial heading line
        out["yaw_drift_deg"] = float(np.degrees(yaw[-1] - yaw[0]))
        h = np.array([np.cos(yaw[0]), np.sin(yaw[0])]); n = np.array([-h[1], h[0]])
        d = pos[:, :2] - pos[0, :2]
        out["lateral_dev_m"] = float((d @ n)[-1]); out["forward_m"] = float((d @ h)[-1])
    return out


def settle(sim, T=0.3):
    # spawn 0.75 m above whatever ground is under the robot (plane, hfield or stairs)
    geomid = np.zeros(1, dtype=np.int32)
    sim.d.qpos[2] = 5.0; mujoco.mj_forward(sim.m, sim.d)
    dist = mujoco.mj_ray(sim.m, sim.d, np.array([0.0, 0.0, 4.0]), np.array([0, 0, -1.0]), None, 1, sim.base, geomid)
    # flg_static=1, exclude robot body tree via bodyexclude (only base excluded; robot is above 4 m anyway)
    sim.d.qpos[2] = 4.0 - dist + 0.75; sim.d.qvel[:] = 0; mujoco.mj_forward(sim.m, sim.d)
    for _ in range(int(T / 0.001)):
        tau = sim.kp * (sim.default - sim.d.qpos[sim.qadr]) - sim.kd * sim.d.qvel[sim.vadr]
        sim.d.ctrl[sim.act] = np.clip(tau, -sim.lim, sim.lim)
        mujoco.mj_step(sim.m, sim.d)
    sim.z0 = sim.d.xpos[sim.base][2]


def kicks_random(rng, T, every=3.0, impulse=30.0, dur=0.1, start=3.0):
    ks = []
    t = start
    while t < T - 1.0:
        ang = rng.uniform(0, 2 * np.pi)
        f = impulse / dur
        ks.append((t, np.array([f * np.cos(ang), f * np.sin(ang), 0.0]), dur))
        t += every
    return ks


def scenarios():
    c = lambda x, y, w: (lambda t: (x, y, w) if t >= 1.0 else (0, 0, 0))
    plain, rough, stairs = f"{D}/rpo_head.xml", f"{D}/rpo_terrain_head.xml", f"{D}/rpo_stairs_head.xml"
    S = {
        "stand": dict(xml=plain, cmd=c(0, 0, 0), T=10),
        "straight_0.5": dict(xml=plain, cmd=c(0.5, 0, 0), T=20),
        "straight_1.0": dict(xml=plain, cmd=c(1.0, 0, 0), T=15),
        "backward_0.4": dict(xml=plain, cmd=c(-0.4, 0, 0), T=12),
        "lateral_0.3": dict(xml=plain, cmd=c(0, 0.3, 0), T=12),
        "lateral_-0.3": dict(xml=plain, cmd=c(0, -0.3, 0), T=12),
        "turn_left": dict(xml=plain, cmd=c(0.4, 0, 0.6), T=12),
        "turn_right": dict(xml=plain, cmd=c(0.4, 0, -0.6), T=12),
        "spin_0.8": dict(xml=plain, cmd=c(0, 0, 0.8), T=10),
        "mat_straight": dict(xml=plain, soft=True, cmd=c(0.5, 0, 0), T=15),
        "slippery_0.4": dict(xml=plain, friction=0.4, cmd=c(0.5, 0, 0), T=15),
        "rough_straight": dict(xml=rough, cmd=c(0.5, 0, 0), T=15),
        "stairs_up_down": dict(xml=stairs, cmd=c(0.4, 0, 0), T=25),
        "stairs15": dict(xml=plain, stairs=(0.15, 0.28, 6), cmd=c(0.4, 0, 0), T=25),
        "stairs17": dict(xml=plain, stairs=(0.17, 0.26, 6), cmd=c(0.4, 0, 0), T=25),
        "payload5_stairs15": dict(xml=plain, stairs=(0.15, 0.28, 6), payload=5.0, cmd=c(0.4, 0, 0), T=25),
        "payload5_straight": dict(xml=plain, payload=5.0, cmd=c(0.5, 0, 0), T=20),
        "payload5_turn": dict(xml=plain, payload=5.0, cmd=c(0.3, 0, 0.5), T=12),
        "payload5_stairs": dict(xml=stairs, payload=5.0, cmd=c(0.4, 0, 0), T=25),
        "kick_stand_30Ns": dict(xml=plain, cmd=c(0, 0, 0), T=25, kick=30.0),
        "kick_walk_30Ns": dict(xml=plain, cmd=c(0.5, 0, 0), T=25, kick=30.0),
        "kick_payload5_30Ns": dict(xml=plain, payload=5.0, cmd=c(0.3, 0, 0), T=25, kick=30.0),
        "kick_stand_35Ns": dict(xml=plain, cmd=c(0, 0, 0), T=25, kick=35.0),
        "kick_stand_40Ns": dict(xml=plain, cmd=c(0, 0, 0), T=25, kick=40.0),
        "kick_walk_40Ns": dict(xml=plain, cmd=c(0.5, 0, 0), T=25, kick=40.0),
        "kick_payload5_40Ns": dict(xml=plain, payload=5.0, cmd=c(0, 0, 0), T=25, kick=40.0),
        "kick_stairs15_30Ns": dict(xml=plain, stairs=(0.15, 0.28, 6), cmd=c(0.4, 0, 0), T=25, kick=30.0),
        "lat20_straight": dict(xml=plain, cmd=c(0.5, 0, 0), T=20, latency=20),
        "lat20_stairs15": dict(xml=plain, stairs=(0.15, 0.28, 6), cmd=c(0.4, 0, 0), T=25, latency=20),
        "lat20_kick_stand_30Ns": dict(xml=plain, cmd=c(0, 0, 0), T=25, kick=30.0, latency=20),
        "kp085_stairs15": dict(xml=plain, stairs=(0.15, 0.28, 6), cmd=c(0.4, 0, 0), T=25, kp_scale=0.85),
        "kp115_kick_walk_30Ns": dict(xml=plain, cmd=c(0.5, 0, 0), T=25, kick=30.0, kp_scale=1.15),
        "ice_0.25_turn": dict(xml=plain, friction=0.25, cmd=c(0.3, 0, 0.5), T=15),
        "hold_straight_0.5": dict(xml=plain, cmd=c(0.5, 0, 0), T=20, hold=True),
        "hold_payload5_straight": dict(xml=plain, payload=5.0, cmd=c(0.5, 0, 0), T=20, hold=True),
        "hold_stairs15": dict(xml=plain, stairs=(0.15, 0.28, 6), cmd=c(0.4, 0, 0), T=25, hold=True),
        "hold_kick_walk_30Ns": dict(xml=plain, cmd=c(0.5, 0, 0), T=25, kick=30.0, hold=True),
        "kick_stand_45Ns": dict(xml=plain, cmd=c(0, 0, 0), T=25, kick=45.0),
        "kick_payload5_45Ns": dict(xml=plain, payload=5.0, cmd=c(0, 0, 0), T=25, kick=45.0),
    }
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy"); ap.add_argument("--only", nargs="*"); ap.add_argument("--video")
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--out")
    a = ap.parse_args()
    pol = Policy(a.policy)
    res = {}
    for name, s in scenarios().items():
        if a.only and name not in a.only:
            continue
        runs = []
        for seed in range(a.seeds):
            sim = Sim(s["xml"], stairs=s.get("stairs"), payload=s.get("payload", 0.0), soft=s.get("soft", False),
                      friction=s.get("friction"), seed=seed)
            # settle on the ground, record nominal base height
            settle(sim)
            ks = kicks_random(sim.rng, s["T"], impulse=s["kick"]) if "kick" in s else ()
            vid = os.path.join(a.video, f"{name}.mp4") if (a.video and seed == 0) else None
            if "kp_scale" in s:
                sim.kp *= s["kp_scale"]; sim.kd *= s["kp_scale"]
            runs.append(summarize(run(pol, sim, s["cmd"], s["T"], kicks=ks, video=vid, latency_ms=s.get("latency", 0), hold=s.get("hold", False))))
        agg = {"fall_rate": float(np.mean([r["fell"] for r in runs]))}
        for k in runs[0]:
            if k not in ("fell", "fell_t"):
                vals = [r[k] for r in runs if k in r]
                if vals:
                    agg[k] = round(float(np.mean(vals)), 3)
        res[name] = agg
        print(f"{name:22s} " + " ".join(f"{k}={v}" for k, v in agg.items()), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
