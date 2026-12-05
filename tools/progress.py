import re, sys
s = open(sys.argv[1], errors="ignore").read()
blocks = s.split("Learning iteration")[1:]
keys = ["Mean reward", "Mean episode length", "Curriculum/terrain_levels", "Episode_Reward/track_lin_vel_xy_exp",
        "Episode_Reward/track_ang_vel_z_exp", "Metrics/error_vel_xy", "Metrics/error_vel_yaw", "Episode_Reward/termination_penalty", "Iteration time"]
step = max(1, len(blocks) // int(sys.argv[2]) if len(sys.argv) > 2 else 1)
for b in blocks[::step] + blocks[-1:]:
    it = b.split("/")[0].strip()
    vals = []
    for k in keys:
        m = re.search(re.escape(k) + r":\s*(-?[\d.]+)", b)
        vals.append(m.group(1) if m else "-")
    print(it, " | ".join(f"{k.split('/')[-1][:14]}={v}" for k, v in zip(keys, vals)))
