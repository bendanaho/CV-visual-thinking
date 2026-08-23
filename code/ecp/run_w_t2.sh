#!/bin/bash
# 准备工作二 @ T2 配置（HR-4K, 3500+1280）：补 W1 / W3 两格。
# 复用 tree_w/hr4K_trees1.jsonl（TreeVGR 定位，960 预算，800/800 合法点）；
# W0 / W2 由 scan_t2 的 t2_2 / t2_4 兼任，不重跑。
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP
set -a; . /root/autodl-tmp/VLMEvalKit/.env; set +a

O=/root/autodl-tmp/experiments/tree_w_t2
LOG=/root/autodl-tmp/logs
TSV=/root/autodl-tmp/LMUData/HRBench4K.tsv
QWEN=/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct
TREE=/root/autodl-tmp/models/TreeVGR-7B
PTS_T=/root/autodl-tmp/experiments/tree_w/hr4K_trees1.jsonl
mkdir -p "$O" "$LOG"

LOCK=/tmp/tree_w_t2.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "ABORT: 已有 W_T2 队列在运行"; exit 1
fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

one () {
  local TAG=$1 M=$2
  echo "=== $TAG 开始 $(date '+%F %T') ==="
  for r in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$r python ecp_stage2.py --data "$TSV" --model_path "$M" \
      --arch qwen2_5 --stage1 "$PTS_T" \
      --full_max_tokens 3500 --crop_max_tokens 1280 \
      --output "$O/${TAG}_r${r}.jsonl" --shard $r --nshard 4 \
      > "$LOG/wt2_${TAG}_r${r}.log" 2>&1 &
  done
  wait
  echo "--- $TAG 判分 $(date '+%F %T') ---"
  python ecp_score.py --pred ${O}/${TAG}_r?.jsonl --data "$TSV" \
    --out ${O}/${TAG}_scored.csv 2>&1 | tail -22
  echo "=== $TAG 完成 $(date '+%F %T') ==="
}

one W1t2 "$QWEN"
one W3t2 "$TREE"

echo "W_T2_ALL_DONE $(date '+%F %T')"
