# -*- coding: utf-8 -*-
"""看清 TreeBench 里 9 个抽取失败样本的原始输出，判断是拒答/截断还是散文式。"""
import pandas as pd

RUNS = {
    'tree': '/root/autodl-tmp/experiments/treevgr_treebench_full/predictions_full.csv',
    'base': '/root/autodl-tmp/experiments/qwen_base_treebench_full/predictions_full.csv',
}
for tag, p in RUNS.items():
    df = pd.read_csv(p)
    letterish = df['prediction'].astype(str).str.strip().str.upper().str.fullmatch(r'[A-Z]')
    bad = df[~letterish]
    print(f'===== {tag}: {len(bad)} 个非字母预测 =====')
    for _, r in bad.iterrows():
        raw = str(r['raw_output'])
        print(f"--- idx={r['index']} cat={r['category']} GT={r['answer']}")
        print(f"    raw len={len(raw)}  tail: ...{raw[-260:]!r}")
    # 同时确认 OCR 题的选项确实写在 question 里
    ocr = df[df['category'].str.endswith('OCR')]
    pat = r'A\.|A\)|Options'
    frac = ocr['question'].astype(str).str.contains(pat, case=False, regex=True).mean()
    print('  [核对] OCR 题 question 中含选项文本的比例: %.2f' % frac)
