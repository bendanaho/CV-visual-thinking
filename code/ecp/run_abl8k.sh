#!/bin/bash
# 衔接脚本：等 4K nocap 判分产出 → 停掉原队列（防止它继续跑 8K 的 16384）
# → 只跑 8K 的 tok2560 / tok5120 / nocap（按用户选项 2，跳过 16384）
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP
set -a; . /root/autodl-tmp/VLMEvalKit/.env; set +a

M=/root/autodl-tmp/models/Qwen2-VL-7B-Instruct
OUT=/root/autodl-tmp/experiments/ecp_abl
LOG=/root/autodl-tmp/logs
TSV=/root/autodl-tmp/LMUData/HRBench8K.tsv

echo "=== 等待 4K nocap 判分完成 $(date '+%F %T') ==="
while [ ! -f "$OUT/hr4K_nocap_scored_summary.json" ]; do sleep 30; done
echo "=== 4K nocap 完成，停止原队列 $(date '+%F %T') ==="
pkill -f run_ablation.sh
sleep 5
while pgrep -f ecp_single.py > /dev/null 2>&1; do sleep 15; done   # 等残留推理进程退出
sleep 20

one () {                 # $1=标签 $2...=额外参数
  local TAG=$1; shift
  echo "=== [8K] $TAG $(date '+%F %T') ==="
  for r in 0 1; do
    CUDA_VISIBLE_DEVICES=$r python ecp_single.py --data "$TSV" --model_path "$M" --arch qwen2 \
      --output "$OUT/hr8K_${TAG}_r${r}.jsonl" --shard $r --nshard 2 "$@" \
      > "$LOG/abl_hr8K_${TAG}_r${r}.log" 2>&1 &
  done
  wait
  python ecp_score.py --pred ${OUT}/hr8K_${TAG}_r?.jsonl --data "$TSV" \
    --out ${OUT}/hr8K_${TAG}_scored.csv 2>&1 | tail -20
}

one nocap   --no_caption          # 最便宜，先跑，快速确认链路
one tok2560 --full_max_tokens 2560
one tok5120 --full_max_tokens 5120

echo "ABL8K_DONE $(date '+%F %T')"
