#!/bin/bash
# ② W0 兜底：与 W2 共享同一份定位点(hr4K_s1_fixed.jsonl)，故同样有那 12 行定位失败。
# 兜底补丁是框架级、模型无关的，§六 起对所有格子统一生效，否则 2x2 表里
# ② 用旧口径、④ 用新口径，"框架增益"与"作答模型增益"会被污染。
# 注意：§五 对官方 ECP 的忠实复现(71.75)保持不动 —— 官方框架没有兜底，失败判 0 就是官方行为。
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP
set -a; . /root/autodl-tmp/VLMEvalKit/.env; set +a

FIX=/root/autodl-tmp/experiments/ecp_fix
LOG=/root/autodl-tmp/logs
TSV=/root/autodl-tmp/LMUData/HRBench4K.tsv
QWEN=/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct

LOCK=/tmp/w0fb.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "ABORT: 已在运行"; exit 1; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

echo "=== W0 兜底 开始 $(date '+%F %T') ==="
for r in 0 1; do
  CUDA_VISIBLE_DEVICES=$r python ecp_stage2.py --data "$TSV" --model_path "$QWEN"     --arch qwen2_5 --stage1 "$FIX/hr4K_s1_fixed.jsonl"     --fallback_full --only_failed     --output "$FIX/hr4K_s2fixFB_r${r}.jsonl" --shard $r --nshard 2     > "$LOG/w0fb_r${r}.log" 2>&1 &
done
wait

echo "--- W0 兜底这 12 行的作答 ---"
cat ${FIX}/hr4K_s2fixFB_r?.jsonl | python -c "
import sys, json
for l in sys.stdin:
    if l.strip():
        j = json.loads(l)
        print(j['index'], repr(str(j.get('output'))[:60]))
"
echo "=================================================================="
echo "--- 判分: ② W0 + 兜底 ---"
python ecp_score.py --pred ${FIX}/hr4K_s2fix_r?.jsonl ${FIX}/hr4K_s2fixFB_r?.jsonl   --data "$TSV" --out ${FIX}/hr4K_fixFB_scored.csv 2>&1 | tail -20
echo "W0FB_DONE $(date '+%F %T')"
