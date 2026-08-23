#!/bin/bash
# T4 续跑（四卡版）：只跑 ②③④，① 已在双卡完成，其结果原样保留。
# 与双卡版唯一差别是 nshard 2 -> 4；分片是逐题独立的，不影响任何结果。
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

N=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
echo "检测到 $N 张卡"
if [ "$N" -lt 2 ]; then echo "ABORT: 卡数异常"; exit 1; fi
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# 重启后 /tmp 可能残留旧锁，先清
rmdir /tmp/t4.lock 2>/dev/null
LOCK=/tmp/t4b.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "ABORT: 已在运行"; exit 1; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

# 清掉上次被打断的半截输出，避免与新分片混在一起
rm -f ${O}/t4_2_ecp_q25_r*.jsonl ${O}/t4_3_single_tree_r*.jsonl ${O}/t4_4_ecp_tree_r*.jsonl
echo "=== T4 续跑开始 $(date '+%F %T') ==="

check () {   # 既验行数完整（空文件/秒退会被抓住），也验异常比例
  read -r tot bad < <(cat "$@" 2>/dev/null | python -c "
import sys, json
rs=[json.loads(l) for l in sys.stdin if l.strip()]
print(len(rs), sum(1 for r in rs if r.get('error')))
for r in rs:
    if r.get('error'):
        print('   ', r['index'], str(r['error'])[:90], file=sys.stderr)
        break
")
  echo "   行数: ${tot:-0} / 800   异常: ${bad:-0}"
  if [ "${tot:-0}" -ne 800 ]; then echo "!!! 行数不足 800，任务未正常完成，中止队列"; exit 3; fi
  if [ "${bad:-0}" -gt 20 ]; then echo "!!! 异常过多（疑似 OOM），中止队列"; exit 2; fi
}

single () {   # $1=tag $2=model $3=tokens
  echo "$1 开始 $(date '+%F %T')"
  for ((r=0; r<N; r++)); do
    CUDA_VISIBLE_DEVICES=$r python ecp_single.py --data "$TSV" --model_path "$2" \
      --arch qwen2_5 --full_max_tokens $3 \
      --output "$O/${1}_r${r}.jsonl" --shard $r --nshard $N \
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
  for ((r=0; r<N; r++)); do
    CUDA_VISIBLE_DEVICES=$r python ecp_stage2.py --data "$TSV" --model_path "$2" \
      --arch qwen2_5 --stage1 "$FIX/hr4K_s1_fixed.jsonl" --fallback_full \
      --full_max_tokens $3 --crop_max_tokens $4 \
      --output "$O/${1}_r${r}.jsonl" --shard $r --nshard $N \
      > "$LOG/t4_${1}_r${r}.log" 2>&1 &
  done
  wait
  check ${O}/${1}_r?.jsonl
  python ecp_score.py --pred ${O}/${1}_r?.jsonl --data "$TSV" \
    --out ${O}/${1}_scored.csv 2>&1 | tail -18
  echo "${1}_DONE $(date '+%F %T')"
}

echo "STEP 2/4"; ecp    t4_2_ecp_q25     "$QWEN" 16384 1280
echo "STEP 3/4"; single t4_3_single_tree "$TREE" 17664
echo "STEP 4/4"; ecp    t4_4_ecp_tree    "$TREE" 16384 1280

echo "SCAN_T4_ALL_DONE $(date '+%F %T')"
