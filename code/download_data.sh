#!/bin/bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate treevgr
export HF_ENDPOINT=https://hf-mirror.com
mkdir -p /root/autodl-tmp/data
echo '[1/2] TreeBench ...'
hf download HaochenWang/TreeBench --repo-type dataset --local-dir /root/autodl-tmp/data/TreeBench
echo '[2/2] V*Bench ...'
hf download craigwu/vstar_bench --repo-type dataset --local-dir /root/autodl-tmp/data/vstar_bench
echo 'all done'
