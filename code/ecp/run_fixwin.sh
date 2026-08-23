#!/bin/bash
# 固定窗口口径（论文正文 w=h=1024）对照实验，4K 与 8K 各一轮。
# 与比例窗口（官方代码 ratio=0.25）唯一差别是裁剪窗口的定义：
#   比例：w*0.25 x h*0.25，随图像尺寸与宽高比变化
#   固定：1024x1024（超出图像时钳到图像尺寸）
# 坐标一律使用修正后的版本（按 smart_resize 尺寸归一化），故可与
# 4K 71.75 / 8K 63.25 那两行直接比较。
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP
set -a; . /root/autodl-tmp/VLMEvalKit/.env; set +a

O=/root/autodl-tmp/experiments/ecp_fixwin
FIX=/root/autodl-tmp/experiments/ecp_fix
LOG=/root/autodl-tmp/logs
M=/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct
mkdir -p "$O" "$LOG"

LOCK=/tmp/fixwin.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "ABORT: 已在运行"; exit 1; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

for B in 4K 8K; do
  TSV=/root/autodl-tmp/LMUData/HRBench${B}.tsv
  echo "=== ${B} 固定窗口 1024 开始 $(date '+%F %T') ==="
  for r in 0 1; do
    CUDA_VISIBLE_DEVICES=$r python ecp_stage2.py --data "$TSV" --model_path "$M" \
      --arch qwen2_5 --stage1 "$FIX/hr${B}_s1_fixed.jsonl" --crop_size 1024 \
      --output "$O/hr${B}_win1024_r${r}.jsonl" --shard $r --nshard 2 \
      > "$LOG/fixwin_${B}_r${r}.log" 2>&1 &
  done
  wait
  echo "--- ${B} 判分 $(date '+%F %T') ---"
  python ecp_score.py --pred ${O}/hr${B}_win1024_r?.jsonl --data "$TSV" \
    --out ${O}/hr${B}_win1024_scored.csv 2>&1 | tail -20
  echo "=== ${B} 完成 $(date '+%F %T') ==="
done

echo "FIXWIN_DONE $(date '+%F %T')"
