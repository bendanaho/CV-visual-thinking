import re
import pandas as pd

XLSX = '/root/autodl-tmp/experiments/treevgr_vstarbench/TreeVGR-7B/T20260816-100427/TreeVGR-7B_VStarBench.xlsx'
df = pd.read_excel(XLSX)

def extract(pred):
    if not isinstance(pred, str):
        return None
    m = re.findall(r'<answer>\s*([A-D])\s*</answer>', pred, re.IGNORECASE)
    if m:
        return m[-1].upper()
    m = re.findall(r'answer is[:\s]*\(?([A-D])\)?', pred, re.IGNORECASE)
    if m:
        return m[-1].upper()
    m = re.findall(r'\b([A-D])\b(?=\W*$)', pred.strip())
    if m:
        return m[-1].upper()
    return None

df['pred_letter'] = df['prediction'].apply(extract)
df['correct'] = df['pred_letter'] == df['answer'].astype(str).str.strip().str.upper()

print('extract failed:', df['pred_letter'].isna().sum())
overall = df['correct'].mean() * 100
print(f'Overall: {int(df["correct"].sum())}/191 = {overall:.1f}')
for cat, g in df.groupby('category'):
    print(f'{cat}: {int(g["correct"].sum())}/{len(g)} = {g["correct"].mean()*100:.1f}')

df.to_csv('/root/autodl-tmp/experiments/treevgr_vstarbench/vstarbench_scored.csv', index=False)
