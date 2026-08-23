import os
os.environ['LMUData'] = '/root/LMUData'
from vlmeval.dataset import build_dataset
ds = build_dataset('VStarBench')
acc = ds.evaluate('/root/autodl-tmp/experiments/treevgr_vstarbench/TreeVGR-7B/T20260816-100427/TreeVGR-7B_VStarBench.xlsx', model='exact_matching')
print(acc)
