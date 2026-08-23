#!/bin/bash
# 对 2 号机搬来的格子统一判分（口径与 1 号机其余实验完全一致）。纯 CPU + 裁判 API，不占 GPU。
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP
set -a; . /root/autodl-tmp/VLMEvalKit/.env; set +a
O=/root/autodl-tmp/experiments/m2
T8=/root/autodl-tmp/LMUData/HRBench8K.tsv
LOCK=/tmp/score_m2.lock
mkdir "$LOCK" 2>/dev/null || { echo "ABORT: 已在运行"; exit 1; }
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
for t in "$@"; do
  [ -f "$O/${t}_scored_summary.json" ] && { echo "$t 已判过，跳过"; continue; }
  echo "=== $t ==="
  python ecp_score.py --pred ${O}/${t}_r?.jsonl --data "$T8" \
    --out ${O}/${t}_scored.csv 2>&1 | tail -16
done
echo "SCORE_M2_DONE $(date '+%F %T')"
