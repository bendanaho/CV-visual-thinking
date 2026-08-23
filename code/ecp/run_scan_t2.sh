#!/bin/bash
# 扫描 T2（HR-4K，全图 3500 + 裁剪块 1280；裸跑配平 4780）+ 顺手补 8K ② 的兜底。
# 约定：stage-1 定位预算全程固定 960，三档共用同一份定位点（ecp_fix/hr4K_s1_fixed.jsonl）；
#       所有走 Qwen2.5 定位的格子（②④）一律带 --fallback_full。
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP
set -a; . /root/autodl-tmp/VLMEvalKit/.env; set +a

O=/root/autodl-tmp/experiments/scan_t2
FIX=/root/autodl-tmp/experiments/ecp_fix
LOG=/root/autodl-tmp/logs
T4=/root/autodl-tmp/LMUData/HRBench4K.tsv
T8=/root/autodl-tmp/LMUData/HRBench8K.tsv
QWEN=/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct
TREE=/root/autodl-tmp/models/TreeVGR-7B
mkdir -p "$O" "$LOG"

LOCK=/tmp/scan_t2.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "ABORT: 已在运行"; exit 1; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

echo "=== 队列开始 $(date '+%F %T') ==="

# ---------- 0. 补 8K ② 的兜底（17 行，约 2 分钟）----------
echo "STEP 0/5 8K②兜底 $(date '+%F %T')"
for r in 0 1; do
  CUDA_VISIBLE_DEVICES=$r python ecp_stage2.py --data "$T8" --model_path "$QWEN"     --arch qwen2_5 --stage1 "$FIX/hr8K_s1_fixed.jsonl" --fallback_full --only_failed     --output "$FIX/hr8K_s2fixFB_r${r}.jsonl" --shard $r --nshard 2     > "$LOG/t2_s0_r${r}.log" 2>&1 &
done
wait
python ecp_score.py --pred ${FIX}/hr8K_s2fix_r?.jsonl ${FIX}/hr8K_s2fixFB_r?.jsonl   --data "$T8" --out ${FIX}/hr8K_fixFB_scored.csv 2>&1 | tail -18
echo "STEP0_DONE $(date '+%F %T')"

# ---------- T2 四格 ----------
# 用法: cell <名字> <脚本参数...>
run_single () {   # $1=tag $2=model $3=tokens
  echo "$1 开始 $(date '+%F %T')"
  for r in 0 1; do
    CUDA_VISIBLE_DEVICES=$r python ecp_single.py --data "$T4" --model_path "$2"       --arch qwen2_5 --full_max_tokens $3       --output "$O/${1}_r${r}.jsonl" --shard $r --nshard 2       > "$LOG/t2_${1}_r${r}.log" 2>&1 &
  done
  wait
  python ecp_score.py --pred ${O}/${1}_r?.jsonl --data "$T4"     --out ${O}/${1}_scored.csv 2>&1 | tail -18
  echo "${1}_DONE $(date '+%F %T')"
}

run_ecp () {      # $1=tag $2=作答模型 $3=full_tokens $4=crop_tokens
  echo "$1 开始 $(date '+%F %T')"
  for r in 0 1; do
    CUDA_VISIBLE_DEVICES=$r python ecp_stage2.py --data "$T4" --model_path "$2"       --arch qwen2_5 --stage1 "$FIX/hr4K_s1_fixed.jsonl" --fallback_full       --full_max_tokens $3 --crop_max_tokens $4       --output "$O/${1}_r${r}.jsonl" --shard $r --nshard 2       > "$LOG/t2_${1}_r${r}.log" 2>&1 &
  done
  wait
  python ecp_score.py --pred ${O}/${1}_r?.jsonl --data "$T4"     --out ${O}/${1}_scored.csv 2>&1 | tail -18
  echo "${1}_DONE $(date '+%F %T')"
}

echo "STEP 1/5"; run_single t2_1_single_q25  "$QWEN" 4780
echo "STEP 2/5"; run_ecp    t2_2_ecp_q25     "$QWEN" 3500 1280
echo "STEP 3/5"; run_single t2_3_single_tree "$TREE" 4780
echo "STEP 4/5"; run_ecp    t2_4_ecp_tree    "$TREE" 3500 1280

echo "=== T2 队列全部完成 $(date '+%F %T') ==="
echo "SCAN_T2_ALL_DONE"
