#!/bin/bash
# 扫描 T4：全图 16384 + 裁剪块 1280；裸跑配平 17664。
# 目的不是找拐点（分辨力约 3 分，T2/T3 之差 0.25 本就测不出），
# 而是确立"饱和区间的上界"：16384 token ≈ 1285 万像素 = 4K 原图的 79%，
# 若从 T2(4780) 到 T4(17664) 预算增至 3.7 倍仍无可测变化，饱和结论跨度就足够大。
# stage-1 定位预算仍固定 960，三档共用同一份定位点（注 3）。
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP
set -a; . /root/autodl-tmp/VLMEvalKit/.env; set +a

O=/root/autodl-tmp/experiments/scan_t4
FIX=/root/autodl-tmp/experiments/ecp_fix
LOG=/root/autodl-tmp/logs
TSV=/root/autodl-tmp/LMUData/HRBench4K.tsv
QWEN=/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct
TREE=/root/autodl-tmp/models/TreeVGR-7B
mkdir -p "$O" "$LOG"

# 等探针跑完再开工，避免抢显存
while [ -d /tmp/probe_s1.lock ]; do sleep 60; done

LOCK=/tmp/t4.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "ABORT: 已在运行"; exit 1; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

echo "=== T4 开始 $(date '+%F %T') ==="

# 17664 token 单序列在 3090 上偏紧，每格跑完立刻查 OOM/异常，
# 否则 ecp_stage2 会把异常吞成 output=None，判 0 后混进分数里。
check () {
  n=$(cat "$@" 2>/dev/null | python -c "
import sys, json
bad = [json.loads(l) for l in sys.stdin if l.strip()]
bad = [r for r in bad if r.get('error')]
print(len(bad))
for r in bad[:3]:
    print('   ', r['index'], r['error'][:90], file=sys.stderr)
")
  echo "   异常行数: $n"
  if [ "$n" -gt 20 ]; then echo "!!! 异常过多，中止队列"; exit 2; fi
}

single () {   # $1=tag $2=model $3=tokens
  echo "$1 开始 $(date '+%F %T')"
  for r in 0 1; do
    CUDA_VISIBLE_DEVICES=$r python ecp_single.py --data "$TSV" --model_path "$2" \
      --arch qwen2_5 --full_max_tokens $3 \
      --output "$O/${1}_r${r}.jsonl" --shard $r --nshard 2 \
      > "$LOG/t4_${1}_r${r}.log" 2>&1 &
  done
  wait
  check ${O}/${1}_r?.jsonl
  python ecp_score.py --pred ${O}/${1}_r?.jsonl --data "$TSV" \
    --out ${O}/${1}_scored.csv 2>&1 | tail -18
  echo "${1}_DONE $(date '+%F %T')"
}

ecp () {      # $1=tag $2=作答模型 $3=full $4=crop
  echo "$1 开始 $(date '+%F %T')"
  for r in 0 1; do
    CUDA_VISIBLE_DEVICES=$r python ecp_stage2.py --data "$TSV" --model_path "$2" \
      --arch qwen2_5 --stage1 "$FIX/hr4K_s1_fixed.jsonl" --fallback_full \
      --full_max_tokens $3 --crop_max_tokens $4 \
      --output "$O/${1}_r${r}.jsonl" --shard $r --nshard 2 \
      > "$LOG/t4_${1}_r${r}.log" 2>&1 &
  done
  wait
  check ${O}/${1}_r?.jsonl
  python ecp_score.py --pred ${O}/${1}_r?.jsonl --data "$TSV" \
    --out ${O}/${1}_scored.csv 2>&1 | tail -18
  echo "${1}_DONE $(date '+%F %T')"
}

echo "STEP 1/4"; single t4_1_single_q25  "$QWEN" 17664
echo "STEP 2/4"; ecp    t4_2_ecp_q25     "$QWEN" 16384 1280
echo "STEP 3/4"; single t4_3_single_tree "$TREE" 17664
echo "STEP 4/4"; ecp    t4_4_ecp_tree    "$TREE" 16384 1280

echo "SCAN_T4_ALL_DONE $(date '+%F %T')"
