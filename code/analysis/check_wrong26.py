import re
import pandas as pd

pred = pd.read_csv('/root/autodl-tmp/experiments/treevgr_vstarbench_official/predictions_full.csv')
tsv = pd.read_csv('/root/LMUData/VStarBench.tsv', sep='\t')
opt = tsv.set_index('index')[['A','B','C','D']]

wrong = pred[pred['prediction'] != pred['answer'].astype(str).str.strip().str.upper()]
print('wrong count:', len(wrong))

def tail_text(out):
    t = re.sub(r'<box>.*?</box>', '', str(out), flags=re.DOTALL)
    t = t.replace('</think>', ' ').replace('<|im_end|>', ' ')
    return t[-300:]

for _, r in wrong.iterrows():
    gt = str(r['answer']).strip().upper()
    gt_text = str(opt.loc[r['index'], gt])
    tail = tail_text(r['raw_output'])
    hit = gt_text.lower()[:25] in tail.lower()
    print(f"idx={r['index']} GT={gt} pred={r['prediction']} GTtext_in_tail={hit} | GT text: {gt_text[:60]}")
