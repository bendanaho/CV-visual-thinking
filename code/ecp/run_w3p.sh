#!/bin/bash
# W3'：两级都用 TreeVGR，作答改用 TreeVGR 官方提示词（放开版）。
# 与 W3（压制版）只差提示词与生成参数；坐标、裁剪、分辨率预算完全一致。
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP
set -a; . /root/autodl-tmp/VLMEvalKit/.env; set +a

O=/root/autodl-tmp/experiments/tree_w
LOG=/root/autodl-tmp/logs
TSV=/root/autodl-tmp/LMUData/HRBench4K.tsv
TREE=/root/autodl-tmp/models/TreeVGR-7B
PTS=$O/hr4K_trees1.jsonl
mkdir -p "$O" "$LOG"

LOCK=/tmp/w3p.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "ABORT: W3' 已在运行"; exit 1; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

echo "=== W3p 开始 $(date '+%F %T') ==="
for r in 0 1; do
  CUDA_VISIBLE_DEVICES=$r python ecp_stage2_tree.py --data "$TSV" --model_path "$TREE" \
    --stage1 "$PTS" --output "$O/W3p_r${r}.jsonl" --shard $r --nshard 2 \
    > "$LOG/w_W3p_r${r}.log" 2>&1 &
done
wait

echo "--- W3p 判分 $(date '+%F %T') ---"
python ecp_score.py --pred ${O}/W3p_r?.jsonl --data "$TSV" \
  --out ${O}/W3p_scored.csv 2>&1 | tail -22
echo "W3P_DONE $(date '+%F %T')"
