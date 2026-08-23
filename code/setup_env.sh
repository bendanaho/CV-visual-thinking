#!/bin/bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate treevgr
MIRROR='-i https://pypi.tuna.tsinghua.edu.cn/simple'
echo '[1/3] torch 2.7.0 ...'
pip install torch==2.7.0 torchvision==0.22.0 $MIRROR 2>&1 | tail -2
echo '[2/3] requirements ...'
cd /root/autodl-tmp/TreeVGR && pip install -r requirements.txt $MIRROR 2>&1 | tail -2
pip install modelscope $MIRROR 2>&1 | tail -1
echo '[3/3] done'
