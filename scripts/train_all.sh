#!/usr/bin/env bash
# Train + evaluate every (arm, seed) job, spread round-robin across all visible GPUs (one job per GPU at a time).
# Usage: scripts/train_all.sh CONFIG "SEEDS" [ARM ...]
set -euo pipefail
CONFIG=${1:-configs/default.yaml}; SEEDS=${2:-0}; shift 2 || true
PY=${PY:-python}
if [ $# -gt 0 ]; then ARMS=("$@"); else
  mapfile -t ARMS < <($PY -c "from ptdq.common import load_config as l; [print(a['name']) for a in l('$CONFIG')['arms']]")
fi
NGPU=$(nvidia-smi -L | wc -l)
JOBS=(); for s in $SEEDS; do for a in "${ARMS[@]}"; do JOBS+=("$a:$s"); done; done
LOGDIR=logs; mkdir -p $LOGDIR
worker() {
  local g=$1 i=0
  for j in "${JOBS[@]}"; do
    if (( i % NGPU == g )); then
      local arm=${j%%:*} seed=${j##*:}
      echo "[gpu$g] train $arm seed $seed"
      CUDA_VISIBLE_DEVICES=$g $PY -m ptdq.train --config "$CONFIG" --arm "$arm" --seed "$seed" \
        >> "$LOGDIR/train_${arm}_s${seed}.log" 2>&1
      echo "[gpu$g] eval $arm seed $seed"
      CUDA_VISIBLE_DEVICES=$g $PY -m ptdq.evaluate --config "$CONFIG" --run "${arm}_s${seed}" \
        >> "$LOGDIR/eval_${arm}_s${seed}.log" 2>&1
    fi
    i=$((i+1))
  done
}
for ((g=0; g<NGPU; g++)); do worker $g & done
wait
echo "all jobs done"
