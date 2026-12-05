#!/usr/bin/env bash
# Install the RPO blind-walking task into a roboparty_train checkout.
#
# usage: scripts/setup.sh /path/to/roboparty_train
#
# What it does (idempotent):
#   1. copies robolab_overlay/robolab/tasks/direct/blind  -> <train>/robolab/robolab/tasks/direct/blind
#   2. registers the task package in robolab/tasks/direct/__init__.py  (patches/robolab_register_blind.patch)
#   3. generates the 3 kg-head robot models with tools/add_head.py into
#      <train>/robolab/data/robots/roboparty/rpo/{urdf,mjcf}/*_head.*
#   4. checks the generated models are identical to the ones in assets/ (the models used for training)
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
TRAIN="${1:?usage: scripts/setup.sh /path/to/roboparty_train}"
TRAIN="$(cd "$TRAIN" && pwd)"
RL="$TRAIN/robolab"
RPO="$RL/data/robots/roboparty/rpo"

[ -d "$RL/robolab/tasks/direct" ] || { echo "robolab submodule not found under $TRAIN (run: git submodule update --init --recursive)"; exit 1; }
[ -f "$RPO/urdf/rpo.urdf" ] || { echo "rpo_description not found at $RPO (run: git submodule update --init --recursive)"; exit 1; }

echo "[1/4] copy task code"
rm -rf "$RL/robolab/tasks/direct/blind"
cp -r "$HERE/robolab_overlay/robolab/tasks/direct/blind" "$RL/robolab/tasks/direct/blind"

echo "[2/4] register task package"
INIT="$RL/robolab/tasks/direct/__init__.py"
if grep -q "from . import base, blind, interrupt" "$INIT"; then
    echo "      already registered"
else
    (cd "$RL" && git apply "$HERE/patches/robolab_register_blind.patch") || \
        sed -i 's/^from \. import base, interrupt$/from . import base, blind, interrupt/' "$INIT"
    grep -q "blind" "$INIT" || { echo "could not register blind in $INIT"; exit 1; }
fi

echo "[3/4] generate head models (3 kg head merged into torso_link)"
python3 "$HERE/tools/add_head.py" "$RPO" > /dev/null

echo "[4/4] compare with the models used for training"
ok=1
for f in urdf/rpo_head.urdf mjcf/rpo_head.xml mjcf/rpo_terrain_head.xml mjcf/rpo_stairs_head.xml; do
    if cmp -s "$RPO/$f" "$HERE/assets/$f"; then echo "      $f  identical"; else echo "      $f  DIFFERS"; ok=0; fi
done
[ $ok = 1 ] || echo "WARNING: generated head models differ from assets/ (different rpo_description commit?). Copy assets/ over them for an exact reproduction."

echo "done. Registered tasks: RPO-Blind, RPO-Blind-Kick, RPO-Blind-Final, RPO-Blind-Polish, RPO-Blind-Still, RPO-Blind-Still-Spin, RPO-Blind-Play"
