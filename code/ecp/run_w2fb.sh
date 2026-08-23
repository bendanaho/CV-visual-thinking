#!/bin/bash
# W2 兜底版：第一阶段定位失败时，第二阶段仅用全图作答（退化为单阶段），而非整题作废。
# 兜底规则在看失败内容之前就已定死，触发条件只看 parse 是否返回 None：
#   - 模型无关：写在框架里，W1/W2/W3 一律适用，W1/W3 用 TreeVGR 定位故从不触发
#   - 不增预算：全图 960 token < 正常的 960+1280，W2 占不到便宜
#   - 不看内容：与那 12 题具体写了什么无关
# 只重跑定位失败的题（--only_failed），其余样本沿用原结果；
# 判分时把兜底文件排在原文件之后，load_preds 的 drop_duplicates(keep=last) 会自动覆盖。
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP
set -a; . /root/autodl-tmp/VLMEvalKit/.env; set +a

O=/root/autodl-tmp/experiments/tree_w
E=/root/autodl-tmp/experiments/ecp
FIX=/root/autodl-tmp/experiments/ecp_fix
LOG=/root/autodl-tmp/logs
TSV=/root/autodl-tmp/LMUData/HRBench4K.tsv
TREE=/root/autodl-tmp/models/TreeVGR-7B
mkdir -p "$O" "$LOG"

LOCK=/tmp/w2fb.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "ABORT: 已在运行"; exit 1; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

echo "=== W2 兜底 开始 $(date '+%F %T') ==="

# --- W2fix（修正坐标版，参与 W1/W2/W3 对比的那一路）---
for r in 0 1; do
  CUDA_VISIBLE_DEVICES=$r python ecp_stage2.py --data "$TSV" --model_path "$TREE"     --arch qwen2_5 --stage1 "$FIX/hr4K_s1_fixed.jsonl"     --fallback_full --only_failed     --output "$O/W2fixFB_r${r}.jsonl" --shard $r --nshard 2     > "$LOG/w2fb_fix_r${r}.log" 2>&1 &
done
wait
echo "--- W2fix 兜底样本 ---"
cat ${O}/W2fixFB_r?.jsonl | python -c "import sys,json; [print(json.loads(l)['index'], repr(str(json.loads(l).get('output'))[:60])) for l in sys.stdin if l.strip()]"

# --- W2（未修正坐标版，报告里若出现同样要打兜底）---
for r in 0 1; do
  CUDA_VISIBLE_DEVICES=$r python ecp_stage2.py --data "$TSV" --model_path "$TREE"     --arch qwen2_5 --stage1 "$E/hr4K_s1.jsonl"     --fallback_full --only_failed     --output "$O/W2FB_r${r}.jsonl" --shard $r --nshard 2     > "$LOG/w2fb_raw_r${r}.log" 2>&1 &
done
wait

echo "=================================================================="
echo "--- 判分 A: W2fix 原样（定位失败判 0）$(date '+%F %T') ---"
python ecp_score.py --pred ${O}/W2fix_r?.jsonl --data "$TSV" --no-judge 2>&1 | tail -20
echo "=================================================================="
echo "--- 判分 B: W2fix + 兜底 ---"
python ecp_score.py --pred ${O}/W2fix_r?.jsonl ${O}/W2fixFB_r?.jsonl --data "$TSV"   --out ${O}/W2fixFB_scored.csv 2>&1 | tail -20
echo "=================================================================="
echo "--- 判分 C: W2 未修正 + 兜底 ---"
python ecp_score.py --pred ${O}/W2_r?.jsonl ${O}/W2FB_r?.jsonl --data "$TSV"   --out ${O}/W2FB_scored.csv 2>&1 | tail -20
echo "W2FB_DONE $(date '+%F %T')"
