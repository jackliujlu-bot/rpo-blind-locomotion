"""Rank evaluated checkpoints. Core = must-pass for real robot; stretch = nice to have."""
import json, sys, glob, os
CORE = ["stand", "straight_0.5", "straight_1.0", "backward_0.4", "lateral_0.3", "lateral_-0.3", "turn_left", "turn_right",
        "spin_0.8", "mat_straight", "slippery_0.4", "rough_straight", "stairs_up_down", "stairs15", "payload5_stairs15",
        "payload5_straight", "payload5_turn", "payload5_stairs", "kick_stand_30Ns", "kick_walk_30Ns", "kick_payload5_30Ns",
        "kick_stand_35Ns", "kick_stairs15_30Ns", "lat20_straight", "lat20_stairs15", "lat20_kick_stand_30Ns",
        "kp085_stairs15", "kp115_kick_walk_30Ns", "ice_0.25_turn"]
STRETCH = ["stairs17", "kick_stand_40Ns", "kick_walk_40Ns", "kick_payload5_40Ns", "kick_stand_45Ns", "kick_payload5_45Ns"]
for d in sys.argv[1:]:
    r = json.load(open(os.path.join(d, "results.json")))
    core_f = sum(r[k]["fall_rate"] for k in CORE if k in r); miss = [k for k in CORE if k not in r]
    st_f = sum(r[k]["fall_rate"] for k in STRETCH if k in r)
    flat = ["straight_0.5", "straight_1.0", "backward_0.4", "lateral_0.3", "lateral_-0.3", "turn_left", "turn_right", "spin_0.8"]
    vx = sum(r[k]["vx_err"] + r[k]["vy_err"] for k in flat) / len(flat); wz = sum(r[k]["wz_err"] for k in flat) / len(flat)
    drift = max(abs(r[k]["yaw_drift_deg"]) for k in ["straight_0.5", "straight_1.0", "payload5_straight"])
    failing = [k for k in CORE if k in r and r[k]["fall_rate"] > 0]
    print(f"{os.path.basename(d):10s} core_falls={core_f:.2f} stretch_falls={st_f:.2f} lin_err={vx:.3f} yaw_err={wz:.3f} max_drift={drift:.1f}deg missing={miss} failing={failing}")
