#!/bin/bash
# usage: [JOBS=12] [RPO_MJCF_DIR=...] par_eval.sh <policy_dir with policy.pt> [seeds]
# Runs every sim2sim scenario on CPU in parallel, writes <policy_dir>/results.json and prints a summary.
D=$1; S=${2:-3}
D=$(realpath "$D")
cd "$(dirname "$0")"
JOBS=${JOBS:-12}
NAMES=$(python3 -c "import sim2sim_eval as s; print(' '.join(s.scenarios()))")
mkdir -p $D/parts
for n in $NAMES; do
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python3 sim2sim_eval.py $D/policy.pt --seeds $S --only $n --out $D/parts/$n.json > /dev/null 2>&1 &
  while [ $(jobs -r | wc -l) -ge $JOBS ]; do sleep 1; done
done
wait
python3 -c "
import json,glob,sys,sim2sim_eval as s
r={}
for n in s.scenarios():
    try: r.update(json.load(open('$D/parts/'+n+'.json')))
    except Exception as e: print('missing',n)
json.dump(r,open('$D/results.json','w'),indent=1)"
python3 brief.py $D/results.json
