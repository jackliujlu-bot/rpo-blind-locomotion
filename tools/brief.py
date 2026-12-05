import json, sys
r = json.load(open(sys.argv[1]))
for k, v in r.items():
    extra = f" drift={v['yaw_drift_deg']:+.1f}deg lat={v['lateral_dev_m']:+.2f}m" if "yaw_drift_deg" in v else ""
    print(f"{k:20s} fall={v['fall_rate']:.2f} vx_err={v.get('vx_err','-')} wz_err={v.get('wz_err','-')} climb={v.get('climb','-')}{extra}")
