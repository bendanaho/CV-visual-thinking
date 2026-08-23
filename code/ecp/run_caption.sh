#!/bin/bash
# 标签验证：把 'Full image:' / 'Cropped image:' 作为真正的 text 条目送入第二阶段。
# 官方写法会被 chat template 静默丢弃，模型收到的是两张无标注并排图。
# 假设：Qwen2.5-VL 在 8K 上无法自行推断"第二张是第一张的局部放大"，故第二阶段失效。
# 复用已有的第一阶段结果，只重跑第二阶段；8K 为主，4K 作对照。
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP
set -a; . /root/autodl-tmp/VLMEvalKit/.env; set +a

M=/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct
SRC=/root/autodl-tmp/experiments/ecp
OUT=/root/autodl-tmp/experiments/ecp_caption
LOG=/root/autodl-tmp/logs
mkdir -p "$OUT"

for B in 8K 4K; do
  TSV=/root/autodl-tmp/LMUData/HRBench${B}.tsv
  S1=$SRC/hr${B}_s1.jsonl
  [ -f "$S1" ] || cat $SRC/hr${B}_s1_r0.jsonl $SRC/hr${B}_s1_r1.jsonl > "$S1"

  echo "=== [$B] stage2 真标签 $(date '+%F %T') ==="
  for r in 0 1; do
    CUDA_VISIBLE_DEVICES=$r python ecp_stage2.py --data "$TSV" --model_path "$M" \
      --arch qwen2_5 --stage1 "$S1" --real_caption \
      --output "$OUT/hr${B}_s2cap_r${r}.jsonl" --shard $r --nshard 2 \
      > "$LOG/cap_hr${B}_r${r}.log" 2>&1 &
  done
  wait

  echo "=== [$B] 判分 $(date '+%F %T') ==="
  python ecp_score.py --pred ${OUT}/hr${B}_s2cap_r?.jsonl --data "$TSV" \
    --out ${OUT}/hr${B}_cap_scored.csv 2>&1 | tail -20
done

echo "CAPTION_DONE $(date '+%F %T')"
