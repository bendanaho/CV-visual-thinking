#!/bin/bash
# T1 的 ③：单阶段 TreeVGR @ 2240 tokens（= ECP 的 960 全图 + 1280 裁剪块，算力配平）。
# 提示词沿用 ECP 官方提示词（与 ②/④ 一致），使"加不加 ECP 框架"成为唯一变量。
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP
set -a; . /root/autodl-tmp/VLMEvalKit/.env; set +a

O=/root/autodl-tmp/experiments/scan_t1
LOG=/root/autodl-tmp/logs
TSV=/root/autodl-tmp/LMUData/HRBench4K.tsv
TREE=/root/autodl-tmp/models/TreeVGR-7B
mkdir -p "$O" "$LOG"

LOCK=/tmp/t1c.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "ABORT: 已在运行"; exit 1; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

echo "=== T1-3 单阶段 TreeVGR @2240 开始 $(date '+%F %T') ==="
for r in 0 1; do
  CUDA_VISIBLE_DEVICES=$r python ecp_single.py --data "$TSV" --model_path "$TREE"     --arch qwen2_5 --full_max_tokens 2240     --output "$O/t1_c_single_tree_r${r}.jsonl" --shard $r --nshard 2     > "$LOG/t1c_r${r}.log" 2>&1 &
done
wait

echo "--- 判分 $(date '+%F %T') ---"
python ecp_score.py --pred ${O}/t1_c_single_tree_r?.jsonl --data "$TSV"   --out ${O}/t1_c_scored.csv 2>&1 | tail -20
echo "T1C_DONE $(date '+%F %T')"
