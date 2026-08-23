#!/bin/bash
# 任务3 第1部分：TreeVGR 接在哪一级（HR-4K, 960+1280, 压制版提示词）
#   W2 = Qwen2.5 定位 + TreeVGR 作答   （不依赖步骤1，先跑）
#   W1 = TreeVGR 定位 + Qwen2.5 作答
#   W3 = TreeVGR 定位 + TreeVGR 作答
# 参照 W0 = 两级都用 Qwen2.5 = 67.25（已有）
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP
set -a; . /root/autodl-tmp/VLMEvalKit/.env; set +a

O=/root/autodl-tmp/experiments/tree_w
LOG=/root/autodl-tmp/logs
TSV=/root/autodl-tmp/LMUData/HRBench4K.tsv
QWEN=/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct
TREE=/root/autodl-tmp/models/TreeVGR-7B
PTS_Q=/root/autodl-tmp/experiments/ecp/hr4K_s1.jsonl      # Qwen2.5 定位结果
PTS_T=$O/hr4K_trees1.jsonl                                 # TreeVGR 定位结果
mkdir -p "$O" "$LOG"

# 互斥保护（同 stage1，避免重复启动写坏文件）
LOCK=/tmp/tree_w.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "ABORT: 已有 W 队列在运行（$LOCK 存在）"; exit 1
fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

one () {                # $1=标签 $2=作答模型 $3=坐标文件
  local TAG=$1 M=$2 PTS=$3
  echo "=== $TAG 开始 $(date '+%F %T') ==="
  for r in 0 1; do
    CUDA_VISIBLE_DEVICES=$r python ecp_stage2.py --data "$TSV" --model_path "$M" \
      --arch qwen2_5 --stage1 "$PTS" \
      --output "$O/${TAG}_r${r}.jsonl" --shard $r --nshard 2 \
      > "$LOG/w_${TAG}_r${r}.log" 2>&1 &
  done
  wait
  echo "--- $TAG 判分 $(date '+%F %T') ---"
  python ecp_score.py --pred ${O}/${TAG}_r?.jsonl --data "$TSV" \
    --out ${O}/${TAG}_scored.csv 2>&1 | tail -22
  echo "=== $TAG 完成 $(date '+%F %T') ==="
}

one W2 "$TREE" "$PTS_Q"
one W1 "$QWEN" "$PTS_T"
one W3 "$TREE" "$PTS_T"

echo "W_ALL_DONE $(date '+%F %T')"
