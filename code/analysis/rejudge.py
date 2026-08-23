# -*- coding: utf-8 -*-
"""统一判分重评：对两模型的既有预测施加完全相同的判分规则。

原则：作答方式可以不同（各模型用其最优模式），判分必须公平。
- 不重跑推理，只重判分；不加载 TSV（无卡模式内存上限 2GB）
- 规则抽取优先，仅对规则无法解析的条目调用 LLM 裁判
- 裁判只看到 问题+选项+预测文本，不知道来自哪个模型
"""
import glob
import json
import os
import sys

import pandas as pd

from vlmeval.dataset.utils.multiple_choice import build_choices, extract_answer_from_item
from vlmeval.utils import can_infer

ROOT = '/root/autodl-tmp'
OUT = f'{ROOT}/experiments/rejudge'
os.makedirs(OUT, exist_ok=True)

FILES = {
    'base_vstar': 'experiments/qwen_base_vstarbench/*/*/*VStarBench.xlsx',
    'tree_vstar': 'experiments/treevgr_vstarbench/*/*/*VStarBench.xlsx',
    'base_hr4k': 'experiments/qwen_base_hrbench/*/*/*HRBench4K.xlsx',
    'tree_hr4k': 'experiments/treevgr_hrbench/*/*/*HRBench4K.xlsx',
    'base_hr8k': 'experiments/qwen_base_hrbench/*/*/*HRBench8K.xlsx',
    'tree_hr8k': 'experiments/treevgr_hrbench/*/*/*HRBench8K.xlsx',
}


def score(df, col):
    """V* 直接取均值；HR-Bench 先按 cycle 求均值再平均（复现官方口径）。"""
    out = {}
    if 'cycle_category' in df.columns:
        per = df.groupby('cycle_category')[col].mean()
        out['Overall'] = per.mean() * 100
        for cat, g in df.groupby('category'):
            out[str(cat)] = g.groupby('cycle_category')[col].mean().mean() * 100
    else:
        out['Overall'] = df[col].mean() * 100
        for cat, g in df.groupby('category'):
            out[str(cat)] = g[col].mean() * 100
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    from vlmeval.dataset.utils.judge_util import build_judge
    judge = build_judge(model='deepseek-chat', temperature=0, retry=5, verbose=False)
    assert judge.working(), '裁判不可用'
    print('裁判就绪: deepseek-chat\n', flush=True)

    summary = {}
    for tag, pat in FILES.items():
        path = [p for p in sorted(glob.glob(f'{ROOT}/{pat}')) if 'result' not in p][0]
        df = pd.read_excel(path)
        gt = df['answer'].astype(str).str.strip().str.upper()

        rule_opt, need = [], []
        for i, row in df.iterrows():
            item = row.to_dict()
            r = can_infer(str(item['prediction']), build_choices(item))
            rule_opt.append(r if r else '')
            if not r:
                need.append(i)

        df['opt_rule'] = rule_opt
        df['hit_rule'] = (df['opt_rule'] == gt).astype(int)   # = 现行 exact_matching

        print(f'[{tag}] 共 {len(df)} 条，规则无法解析 {len(need)} 条 → 交裁判', flush=True)
        judged = dict()
        for n, i in enumerate(need, 1):
            item = df.loc[i].to_dict()
            try:
                res = extract_answer_from_item(judge, item)
                judged[i] = (res.get('opt', 'Z'), str(res.get('log', ''))[:200])
            except Exception as e:
                judged[i] = ('Z', f'ERR:{type(e).__name__}')
            if n % 20 == 0:
                print(f'   ...{n}/{len(need)}', flush=True)

        df['opt_judge'] = df['opt_rule']
        df['judge_log'] = ''
        for i, (o, lg) in judged.items():
            df.at[i, 'opt_judge'] = o if o != 'Z' else ''
            df.at[i, 'judge_log'] = lg
        df['hit_judge'] = (df['opt_judge'] == gt).astype(int)

        rescued = sum(1 for i in judged if df.at[i, 'opt_judge'] != '')
        gained = sum(1 for i in judged if df.at[i, 'hit_judge'] == 1)
        df.to_csv(f'{OUT}/{tag}_rejudged.csv', index=False)

        summary[tag] = {
            'n': len(df), 'rule_fail': len(need), 'rescued': rescued, 'gained': gained,
            'old': score(df, 'hit_rule'), 'new': score(df, 'hit_judge'),
        }
        s = summary[tag]
        print(f'   裁判救回 {rescued} 条，其中答对 {gained} 条')
        print(f'   旧: {s["old"]}\n   新: {s["new"]}\n', flush=True)

    json.dump(summary, open(f'{OUT}/summary.json', 'w'), ensure_ascii=False, indent=1)
    print('REJUDGE_DONE')


if __name__ == '__main__':
    main()
