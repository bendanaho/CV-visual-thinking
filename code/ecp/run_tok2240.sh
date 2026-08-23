#!/bin/bash
# 检验假设：论文的单阶段基线是"等算力对照"，即预算 = ECP 总预算 960+1280 = 2240 token。
# 预注册预测：
#   若成立 -> HR-4K ≈ 62.5（FSP ≈ 71.5）, HR-8K ≈ 55.1
#   若不成立 -> HR-8K ≈ 57.7（插值值），4K 明显偏离 62.5
# 模型与提示词与既有单阶段扫描完全一致（Qwen2-VL + ECP 工序2 提示词），只改 full_max_tokens。
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP
set -a; . /root/autodl-tmp/VLMEvalKit/.env; set +a

O=/root/autodl-tmp/experiments/ecp_abl
LOG=/root/autodl-tmp/logs
M=/root/autodl-tmp/models/Qwen2-VL-7B-Instruct
mkdir -p "$O" "$LOG"

LOCK=/tmp/tok2240.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "ABORT: 已在运行"; exit 1; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

for B in 4K 8K; do
  TSV=/root/autodl-tmp/LMUData/HRBench${B}.tsv
  echo "=== ${B} 单阶段 tok2240 开始 $(date '+%F %T') ==="
  for r in 0 1; do
    CUDA_VISIBLE_DEVICES=$r python ecp_single.py --data "$TSV" --model_path "$M" --arch qwen2 \
      --full_max_tokens 2240 \
      --output "$O/hr${B}_tok2240_r${r}.jsonl" --shard $r --nshard 2 \
      > "$LOG/abl_hr${B}_tok2240_r${r}.log" 2>&1 &
  done
  wait
  echo "--- ${B} 判分 $(date '+%F %T') ---"
  python ecp_score.py --pred ${O}/hr${B}_tok2240_r?.jsonl --data "$TSV" \
    --out ${O}/hr${B}_tok2240_scored.csv 2>&1 | tail -20
  echo "=== ${B} 完成 $(date '+%F %T') ==="
done

echo "TOK2240_DONE $(date '+%F %T')"
