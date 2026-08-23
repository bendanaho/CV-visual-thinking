#!/bin/bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate treevgr
export HF_ENDPOINT=https://hf-mirror.com
echo '=== weights: TreeVGR-7B ==='
for i in 1 2 3; do
  hf download HaochenWang/TreeVGR-7B --local-dir /root/autodl-tmp/models/TreeVGR-7B && break
  echo "retry $i after 60s"; sleep 60
done
echo '=== resume vstar_bench ==='
for i in 1 2 3; do
  python -c "from huggingface_hub import snapshot_download; snapshot_download('craigwu/vstar_bench', repo_type='dataset', local_dir='/root/autodl-tmp/data/vstar_bench')" && break
  echo "retry $i after 60s"; sleep 60
done
echo '=== all done ==='
