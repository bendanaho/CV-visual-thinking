#!/bin/bash
# 收尾队列：等 T3 的锁释放后自动开跑，避免 GPU 空转。
# 顺序按信息量排：8K 主表 -> 8K crop 修复点 -> T1-c（4K 加大裁剪预算的空对照）。
# 约定同前：stage-1 定位预算固定 960，共用已有定位点；②④ 一律带 --fallback_full。
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP
set -a; . /root/autodl-tmp/VLMEvalKit/.env; set +a

O=/root/autodl-tmp/experiments/scan_rest
FIX=/root/autodl-tmp/experiments/ecp_fix
LOG=/root/autodl-tmp/logs
T4=/root/autodl-tmp/LMUData/HRBench4K.tsv
T8=/root/autodl-tmp/LMUData/HRBench8K.tsv
QWEN=/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct
TREE=/root/autodl-tmp/models/TreeVGR-7B
mkdir -p "$O" "$LOG"

LOCK=/tmp/scan_rest.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "ABORT: 已在运行"; exit 1; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

echo "=== 收尾队列：等待 T3 结束 $(date '+%F %T') ==="
while [ -d /tmp/scan_t3.lock ]; do sleep 60; done
echo "=== T3 已结束，开跑 $(date '+%F %T') ==="

run_single () {   # $1=tag $2=模型 $3=tokens $4=TSV
  echo "$1 开始 $(date '+%F %T')"
  for r in 0 1; do
    CUDA_VISIBLE_DEVICES=$r python ecp_single.py --data "$4" --model_path "$2"       --arch qwen2_5 --full_max_tokens $3       --output "$O/${1}_r${r}.jsonl" --shard $r --nshard 2       > "$LOG/rest_${1}_r${r}.log" 2>&1 &
  done
  wait
  python ecp_score.py --pred ${O}/${1}_r?.jsonl --data "$4"     --out ${O}/${1}_scored.csv 2>&1 | tail -18
  echo "${1}_DONE $(date '+%F %T')"
}

run_ecp () {      # $1=tag $2=作答模型 $3=full $4=crop $5=TSV $6=stage1
  echo "$1 开始 $(date '+%F %T')"
  for r in 0 1; do
    CUDA_VISIBLE_DEVICES=$r python ecp_stage2.py --data "$5" --model_path "$2"       --arch qwen2_5 --stage1 "$6" --fallback_full       --full_max_tokens $3 --crop_max_tokens $4       --output "$O/${1}_r${r}.jsonl" --shard $r --nshard 2       > "$LOG/rest_${1}_r${r}.log" 2>&1 &
  done
  wait
  python ecp_score.py --pred ${O}/${1}_r?.jsonl --data "$5"     --out ${O}/${1}_scored.csv 2>&1 | tail -18
  echo "${1}_DONE $(date '+%F %T')"
}

S1_4K=$FIX/hr4K_s1_fixed.jsonl
S1_8K=$FIX/hr8K_s1_fixed.jsonl

# --- A. 8K 主表补 ③④（①=hr8K_q25tok2240 58.62，②=hr8K_fixFB 64.12 已有）---
echo "STEP 1/6"; run_single r8k_3_single_tree "$TREE" 2240 "$T8"
echo "STEP 2/6"; run_ecp    r8k_4_ecp_tree    "$TREE" 960 1280 "$T8" "$S1_8K"

# --- B. 8K crop 修复点：裁剪块预算 1280 -> 3100（8K 无损约需 3089）---
echo "STEP 3/6"; run_ecp    r8k_fix_2_q25     "$QWEN" 960 3100 "$T8" "$S1_8K"
echo "STEP 4/6"; run_ecp    r8k_fix_4_tree    "$TREE" 960 3100 "$T8" "$S1_8K"

# --- C. T1-c：4K 上把裁剪块从 1280 加到 5120（预期为空对照，1280 已近无损）---
echo "STEP 5/6"; run_ecp    t1c_2_q25         "$QWEN" 960 5120 "$T4" "$S1_4K"
echo "STEP 6/6"; run_ecp    t1c_4_tree        "$TREE" 960 5120 "$T4" "$S1_4K"

echo "=== 收尾队列全部完成 $(date '+%F %T') ==="
echo "SCAN_REST_ALL_DONE"
