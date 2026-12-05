#!/usr/bin/env bash
# Re-run the whole training pipeline that produced models/policy_blind_still.onnx (iteration 8498).
#
# usage (from the roboparty_train root, with its .venv activated):
#   bash /path/to/rpo-blind-locomotion/scripts/train_all.sh
#
# Env vars:
#   NUM_ENVS  (default 3584; 4096 runs out of memory on an 8 GB GPU)
#   FROM      first stage to run: 1 | 2 | 3 | 5 | 5b  (default 1). Later stages need the previous
#             stage's checkpoint; set CKPT to start from a provided checkpoint instead, e.g.
#             FROM=5 CKPT=/path/to/rpo-blind-locomotion/models/ckpt_6500.pt
#
# Total ~8500 iterations, ~3-3.6 s/iter on an RTX 5060 Laptop (8 GB)  ->  ~8 h.
#
# NOTE on exactness: the original run had two detours that this script does NOT repeat
# (see docs/TRAINING_LOG.md):
#   - iterations 0-1000 used yaw tracking std 0.3 (robot learned not to turn); the code now uses 0.5
#   - iterations 3000-4500 used the stock distance-based terrain curriculum (stalled at level ~4);
#     the code now uses the survival-based curriculum
# The resolved configs of every original stage are in runs/<stage>/env.yaml for reference.
set -euo pipefail

NUM_ENVS=${NUM_ENVS:-3584}
FROM=${FROM:-1}
TRAIN_PY=robolab/scripts/rsl_rl/train.py
LOGDIR=logs/rsl_rl/rpo_blind
COMMON="--viz=none --logger=tensorboard --num_envs=$NUM_ENVS"

[ -f "$TRAIN_PY" ] || { echo "run this from the roboparty_train root"; exit 1; }

latest() {  # latest checkpoint of the newest run whose name ends with $1
    local d; d=$(ls -dt $LOGDIR/*_"$1" | head -1)
    ls "$d"/model_*.pt | sort -t_ -k2 -n | tail -1
}

run() {  # run <task> <run_name> <max_iterations> [checkpoint]
    local task=$1 name=$2 iters=$3 ck=${4:-}
    echo "=== $name: $task, $iters iterations ${ck:+from $ck}"
    if [ -n "$ck" ]; then
        python $TRAIN_PY --task=$task $COMMON --max_iterations=$iters --run_name=$name --checkpoint="$ck" --resume_optimizer_state
    else
        python $TRAIN_PY --task=$task $COMMON --max_iterations=$iters --run_name=$name
    fi
}

stage_ge() { python3 -c "import sys; o=['1','2','3','5','5b']; sys.exit(0 if o.index('$FROM')<=o.index('$1') else 1)"; }

# Stage 1 (0 -> 3000): omni-directional walking on mixed terrain, stairs 3-17 cm, kicks 0.8 m/s, payload -1..+6.5 kg
if stage_ge 1 && [ "$FROM" = 1 ]; then
    run RPO-Blind stage1 3000
fi
# Stage 2 (3000 -> 5500): 60% stairs 5-20 cm, kicks 1.2 m/s every 2-5 s           -> model_5500 = policy_blind.onnx
if stage_ge 2; then
    CK=${CKPT:-}; [ "$FROM" = 2 ] && [ -n "$CK" ] || CK=$(latest stage1)
    run RPO-Blind-Kick stage2 2500 "$CK"; CKPT=
fi
# Stage 3 (5500 -> 6500): kicks 1.4 m/s, 20% standing commands, gated double-support reward
#                                                                                  -> model_6500 = policy_blind_robust.onnx
if stage_ge 3; then
    CK=${CKPT:-}; [ "$FROM" = 3 ] && [ -n "$CK" ] || CK=$(latest stage2)
    run RPO-Blind-Final stage3 1000 "$CK"; CKPT=
fi
# (Stage 4 RPO-Blind-Polish 6500 -> 7500 was tried and rejected: better flat tracking, worse stairs.)
# Stage 5 (6500 -> 7499): stand perfectly still at zero command (30% standing, feet-still penalty)
if stage_ge 5; then
    CK=${CKPT:-}; [ "$FROM" = 5 ] && [ -n "$CK" ] || CK=$(latest stage3)
    run RPO-Blind-Still stage5_still 1000 "$CK"; CKPT=
fi
# Stage 5b (7499 -> 8498): + 15% spin-in-place commands (stage 5 alone stopped turning on the spot)
#                                                                                  -> model_8498 = policy_blind_still.onnx
if stage_ge 5b; then
    CK=${CKPT:-}; [ "$FROM" = 5b ] && [ -n "$CK" ] || CK=$(latest stage5_still)
    run RPO-Blind-Still-Spin stage5b_still_spin 1000 "$CK"
fi
echo "final checkpoint: $(latest stage5b_still_spin)"
