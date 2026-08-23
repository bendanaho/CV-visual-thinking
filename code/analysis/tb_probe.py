# -*- coding: utf-8 -*-
"""统计 TreeBench 两次运行中，精确匹配失败但可能"其实答对了"的样本规模。"""
import re
import pandas as pd

RUNS = {
    'tree': '/root/autodl-tmp/experiments/treevgr_treebench_full/predictions_full.csv',
    'base': '/root/autodl-tmp/experiments/qwen_base_treebench_full/predictions_full.csv',
}
for tag, p in RUNS.items():
    df = pd.read_csv(p)
    ocr = df['category'].str.endswith('OCR')
    exact = df.apply(lambda r: str(r['prediction']).upper() == str(r['answer']).upper(), axis=1)
    # 选择题里预测不是单个干净字母的 = 抽取失败（散文式或拒答）
    mcq = ~ocr
    letterish = df['prediction'].astype(str).str.strip().str.upper().str.fullmatch(r'[A-Z]')
    print(f'=== {tag}  n={len(df)}  Acc={exact.mean()*100:.2f}')
    print(f'  OCR(自由作答) {ocr.sum()} 题, 精确匹配正确 {(exact & ocr).sum()}')
    print(f'  选择题 {mcq.sum()} 题, 精确匹配正确 {(exact & mcq).sum()}')
    print(f'  选择题中预测非单字母(抽取失败) {(mcq & ~letterish).sum()}')
    print('  --- OCR 失败样例(前8) ---')
    for _, r in df[ocr & ~exact].head(8).iterrows():
        print(f"    GT={str(r['answer'])[:40]!r}  PRED={str(r['prediction'])[:60]!r}")
    print('  --- 选择题非字母样例(前5) ---')
    for _, r in df[mcq & ~letterish].head(5).iterrows():
        print(f"    GT={str(r['answer'])[:20]!r}  PRED={str(r['prediction'])[:80]!r}")
