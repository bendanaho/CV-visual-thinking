#!/bin/bash
# HR-8K 剩余格子。用法: bash k8_rest.sh <任务名>
#   a = T3 ①③ 裸跑 19484 + T3 ② ECP 16384+3100   (给 4 卡机)
#   b = T2 ②④ ECP 7000+3100 + T3 ④ ECP 16384+3100 (给 3 卡机)
# T3 为 19484 token，逼近 24GB 上限；开 expandable_segments 减少碎片，
# 若仍 OOM 则每题 try/except 记 error，校验函数看到异常超标即中止，几分钟就能知道结果。
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP
[ -f /root/autodl-tmp/VLMEvalKit/.env ] && { set -a; . /root/autodl-tmp/VLMEvalKit/.env; set +a; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

O=/root/autodl-tmp/experiments/m2
FIX=/root/autodl-tmp/experiments/ecp_fix
LOG=/root/autodl-tmp/logs
T8=/root/autodl-tmp/LMUData/HRBench8K.tsv
QWEN=/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct
TREE=/root/autodl-tmp/models/TreeVGR-7B
S1=$FIX/hr8K_s1_fixed.jsonl
mkdir -p "$O" "$LOG"

N=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
[ "$N" -lt 1 ] && { echo "ABORT: 无卡"; exit 1; }
echo "检测到 $N 张卡"

LOCK=/tmp/k8rest_$1.lock
mkdir "$LOCK" 2>/dev/null || { echo "ABORT: 已在运行"; exit 1; }
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

check () {
  read -r tot bad < <(cat "$@" 2>/dev/null | python -c "
import sys, json
rs=[json.loads(l) for l in sys.stdin if l.strip()]
print(len(rs), sum(1 for r in rs if r.get('error')))
for r in rs:
    if r.get('error'): print('   ', r['index'], str(r['error'])[:100], file=sys.stderr); break
")
  echo "   行数: ${tot:-0} / 800   异常: ${bad:-0}"
  [ "${tot:-0}" -ne 800 ] && { echo "!!! 行数不足，中止"; exit 3; }
  [ "${bad:-0}" -gt 20 ] && { echo "!!! 异常过多（疑似 OOM），中止"; exit 2; }
  return 0
}

single () {
  echo ">>> $1 开始 $(date '+%T')  裸跑 $3 tok"
  for ((r=0;r<N;r++)); do
    CUDA_VISIBLE_DEVICES=$r python ecp_single.py --data "$T8" --model_path "$2" \
      --arch qwen2_5 --full_max_tokens $3 --output "$O/${1}_r${r}.jsonl" \
      --shard $r --nshard $N > "$LOG/k8_${1}_r${r}.log" 2>&1 &
  done
  wait; check ${O}/${1}_r?.jsonl; echo "${1}_DONE $(date '+%T')"
}

ecp () {
  echo ">>> $1 开始 $(date '+%T')  ECP $3+$4"
  for ((r=0;r<N;r++)); do
    CUDA_VISIBLE_DEVICES=$r python ecp_stage2.py --data "$T8" --model_path "$2" \
      --arch qwen2_5 --stage1 "$S1" --fallback_full \
      --full_max_tokens $3 --crop_max_tokens $4 --output "$O/${1}_r${r}.jsonl" \
      --shard $r --nshard $N > "$LOG/k8_${1}_r${r}.log" 2>&1 &
  done
  wait; check ${O}/${1}_r?.jsonl; echo "${1}_DONE $(date '+%T')"
}

echo "=== k8_rest $1 开始 $(date '+%F %T') ==="
case "$1" in
  a) single k8_t3_1_single_q25  "$QWEN" 19484
     single k8_t3_3_single_tree "$TREE" 19484
     ecp    k8_t3_2_ecp_q25     "$QWEN" 16384 3100 ;;
  b) ecp    k8_t2_2_ecp_q25     "$QWEN" 7000 3100
     ecp    k8_t2_4_ecp_tree    "$TREE" 7000 3100
     ecp    k8_t3_4_ecp_tree    "$TREE" 16384 3100 ;;
  *) echo "未知任务 $1"; exit 1 ;;
esac
echo "K8REST_${1}_ALL_DONE $(date '+%F %T')"
