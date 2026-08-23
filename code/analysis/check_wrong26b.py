import re
import pandas as pd

pred = pd.read_csv('/root/autodl-tmp/experiments/treevgr_vstarbench_official/predictions_full.csv')
tsv = pd.read_csv('/root/LMUData/VStarBench.tsv', sep='\t')
opt = tsv.set_index('index')[['A','B','C','D']]

wrong = pred[pred['prediction'] != pred['answer'].astype(str).str.strip().str.upper()]
for _, r in wrong.iterrows():
    gt = str(r['answer']).strip().upper()
    gt_text = str(opt.loc[r['index'], gt])
    pr_text = str(opt.loc[r['index'], str(r['prediction'])]) if str(r['prediction']) in 'ABCD' else '?'
    t = re.sub(r'<box>.*?</box>', '', str(r['raw_output']), flags=re.DOTALL)
    t = re.sub(r'\s+', ' ', t.replace('</think>',' | ').replace('<|im_end|>',''))
    print(f"idx={r['index']} GT={gt}({gt_text[:30]}) pred={r['prediction']}({pr_text[:30]})")
    print('  tail:', t[-160:])
    print()
