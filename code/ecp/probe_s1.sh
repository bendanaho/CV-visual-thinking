#!/bin/bash
# ③ 探针：第一阶段定位失败数是否随分辨率预算下降？
# 只跑 stage 1，不跑 stage 2。用于把 §六(5)"目标在降采样全图上不可见时定位会拒答"
# 从定性论断变成一条曲线。960 一档复用既有结果作为自洽性校验。
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP

O=/root/autodl-tmp/experiments/probe_s1
LOG=/root/autodl-tmp/logs
TSV=/root/autodl-tmp/LMUData/HRBench4K.tsv
M=/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct
mkdir -p "$O" "$LOG"

LOCK=/tmp/probe_s1.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "ABORT: 已在运行"; exit 1; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

echo "=== 探针开始 $(date '+%F %T') ==="
for B in 960 3500 7000; do
  echo "--- 预算 $B  $(date '+%F %T') ---"
  for r in 0 1; do
    CUDA_VISIBLE_DEVICES=$r python ecp_stage1.py --data "$TSV" --model_path "$M" \
      --arch qwen2_5 --full_max_tokens $B \
      --output "$O/s1_b${B}_r${r}.jsonl" --shard $r --nshard 2 \
      > "$LOG/probe_b${B}_r${r}.log" 2>&1 &
  done
  wait
  echo "B${B}_DONE $(date '+%F %T')"
done

echo "=== 统计 ==="
python - <<'PYEOF'
import json, glob
from collections import Counter
print('%8s %8s %8s %8s   %s' % ('预算', '总数', '定位失败', '失败率', '失败题(index)'))
for b in (960, 3500, 7000):
    rows = []
    for f in sorted(glob.glob('/root/autodl-tmp/experiments/probe_s1/s1_b%d_r?.jsonl' % b)):
        for line in open(f):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    fail = [r['index'] for r in rows if r.get('stage1_output') is None]
    print('%8d %8d %8d %7.2f%%   %s'
          % (b, len(rows), len(fail), 100.0 * len(fail) / max(1, len(rows)), sorted(fail)))
PYEOF
echo "PROBE_DONE $(date '+%F %T')"
