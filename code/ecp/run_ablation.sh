#!/bin/bash
# 验证实验：单阶段基线为何比论文低 4.75（4K）而 8K 又几乎一致。
#   A 组：full_max_tokens ∈ {2560, 5120, 16384}（960 已有，不重跑）
#   B 组：去掉 'Full image: ' 图片标签（960 预算）
# 判据：若 4K 随预算升到 ≈62.5 而 8K 停在 ≈55 → 论文两行基线来源不同。
# 先跑 4K（决定性），再跑 8K；每组跑完立即判分，便于中途查看。
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP
set -a; . /root/autodl-tmp/VLMEvalKit/.env; set +a

M=/root/autodl-tmp/models/Qwen2-VL-7B-Instruct
OUT=/root/autodl-tmp/experiments/ecp_abl
LOG=/root/autodl-tmp/logs
mkdir -p "$OUT" "$LOG"

one () {                 # $1=基准 $2=标签 $3...=额外参数
  local B=$1 TAG=$2; shift 2
  local TSV=/root/autodl-tmp/LMUData/HRBench${B}.tsv
  echo "=== [$B] $TAG $(date '+%F %T') ==="
  for r in 0 1; do
    CUDA_VISIBLE_DEVICES=$r python ecp_single.py --data "$TSV" --model_path "$M" --arch qwen2 \
      --output "$OUT/hr${B}_${TAG}_r${r}.jsonl" --shard $r --nshard 2 "$@" \
      > "$LOG/abl_hr${B}_${TAG}_r${r}.log" 2>&1 &
  done
  wait
  python ecp_score.py --pred ${OUT}/hr${B}_${TAG}_r?.jsonl --data "$TSV" \
    --out ${OUT}/hr${B}_${TAG}_scored.csv 2>&1 | tail -20
}

# ---- 4K：决定性的一组，先跑 ----
one 4K tok2560  --full_max_tokens 2560
one 4K tok5120  --full_max_tokens 5120
one 4K tok16384 --full_max_tokens 16384
one 4K nocap    --no_caption

# ---- 8K ----
one 8K tok2560  --full_max_tokens 2560
one 8K tok5120  --full_max_tokens 5120
one 8K tok16384 --full_max_tokens 16384
one 8K nocap    --no_caption

echo "ABL_ALL_DONE $(date '+%F %T')"
