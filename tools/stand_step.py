"""Measure whether a policy steps in place at zero command (MuJoCo)."""
import sys, numpy as np, mujoco
sys.path.insert(0, __import__("os").path.dirname(__file__))
import sim2sim_eval as E

def measure(path, T=12.0, seed=0, noise=True):
    pol = E.Policy(path)
    sim = E.Sim(f"{E.D}/rpo_head.xml", seed=seed); E.settle(sim)
    fl = [mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    zs = []; orig = E.mujoco.mj_step; cnt = [0]
    def step(m, d):
        orig(m, d); cnt[0] += 1
        if cnt[0] % 20 == 0: zs.append([d.xpos[fl[0]][2], d.xpos[fl[1]][2], d.xpos[sim.base][0], d.xpos[sim.base][1]])
    E.mujoco.mj_step = step
    try: log = E.run(pol, sim, lambda t: (0, 0, 0), T, noise=noise)
    finally: E.mujoco.mj_step = orig
    z = np.array(zs)[int(2 / 0.02):]           # skip first 2 s
    lifts = []
    for i in range(2):
        up = z[:, i] > z[:, i].min() + 0.015     # foot >1.5 cm above its lowest point
        lifts.append(int(np.sum(up[1:] & ~up[:-1])))
    drift = np.hypot(z[-1, 2] - z[0, 2], z[-1, 3] - z[0, 3])
    return lifts, float(np.ptp(z[:, 0]) * 100), float(np.ptp(z[:, 1]) * 100), float(drift), log["fell"]

for p in sys.argv[1:]:
    for noise in (True, False):
        r = [measure(p, seed=s, noise=noise) for s in range(2)]
        print(p.split("/")[-1], "noise" if noise else "clean",
              " | ".join(f"lifts L/R={a[0]}  footZrange={a[1]:.1f}/{a[2]:.1f}cm  drift={a[3]:.2f}m fell={a[4]}" for a in r))
