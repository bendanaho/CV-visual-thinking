#!/bin/bash
# 步骤 1：TreeVGR 官方提示词做 ECP 第一阶段定位，HR-4K 全量，双卡分片。
# 坐标系与取框规则由步骤 0 确定（smart_resize 尺寸归一化 / 取末框）。
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP

O=/root/autodl-tmp/experiments/tree_w
LOG=/root/autodl-tmp/logs
mkdir -p "$O" "$LOG"

# 互斥保护：曾因误判"启动失败"而重复启动，两批进程写同一组文件，
# 造成文件出现 NUL 空洞、4 条记录丢失。此处加锁，重复启动直接退出。
LOCK=/tmp/tree_s1.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "ABORT: 已有一个 stage1 在运行（$LOCK 存在）。确认无进程后手动 rmdir 再启动。"
  exit 1
fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

echo "=== TreeVGR stage1 开始 $(date '+%F %T') ==="
for r in 0 1; do
  CUDA_VISIBLE_DEVICES=$r python ecp_stage1_tree.py \
    --output "$O/hr4K_trees1_r${r}.jsonl" --shard $r --nshard 2 \
    > "$LOG/trees1_r${r}.log" 2>&1 &
done
wait

cat "$O/hr4K_trees1_r0.jsonl" "$O/hr4K_trees1_r1.jsonl" > "$O/hr4K_trees1.jsonl"
wc -l "$O/hr4K_trees1.jsonl"
echo "TREE_S1_ALL_DONE $(date '+%F %T')"
