# -*- coding: utf-8 -*-
"""对 ECP 输出的 jsonl 判分，口径与本项目其余实验完全一致：
先用 VLMEvalKit 的规则抽取 can_infer，仅规则失败的样本交 DeepSeek 裁判；
HR-Bench 按 cycle_category 先平均再平均（官方轮转口径），FSP/FCP 分别统计。

用法: python ecp_score.py --pred a.jsonl [b.jsonl ...] --data <TSV> [--no-judge]
"""
import argparse
import json
import sys

import pandas as pd

sys.path.insert(0, '/root/autodl-tmp/VLMEvalKit')
from vlmeval.dataset.utils.multiple_choice import build_choices, extract_answer_from_item  # noqa: E402
from vlmeval.utils import can_infer  # noqa: E402


def load_preds(paths):
    rows = []
    for p in paths:
        for line in open(p):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows).drop_duplicates(subset='index', keep='last')


def score(df, col):
    out = {}
    per = df.groupby('cycle_category')[col].mean()
    out['Overall'] = per.mean() * 100
    for cat, g in df.groupby('category'):
        out[str(cat)] = g.groupby('cycle_category')[col].mean().mean() * 100
    return out


def main(args):
    sys.stdout.reconfigure(encoding='utf-8')
    pred = load_preds(args.pred)
    # 选项文本只在 TSV 里，判分需要，故按 index 关联（不读 image 列以省内存）
    meta = pd.read_csv(args.data, sep='\t',
                       usecols=['index', 'question', 'A', 'B', 'C', 'D', 'answer'])
    df = pred.merge(meta, on='index', suffixes=('', '_tsv'))
    assert len(df) == len(pred), '关联后行数变化：%d -> %d' % (len(pred), len(df))
    print('样本 %d 条' % len(df), flush=True)

    gt = df['answer'].astype(str).str.strip().str.upper()

    rule_opt, need = [], []
    for i, row in df.iterrows():
        item = row.to_dict()
        item['prediction'] = str(item.get('output') or '')
        r = can_infer(item['prediction'], build_choices(item))
        rule_opt.append(r if r else '')
        if not r:
            need.append(i)
    df['opt_rule'] = rule_opt
    df['hit_rule'] = (df['opt_rule'] == gt).astype(int)
    print('规则无法解析 %d 条' % len(need), flush=True)

    df['opt_final'] = df['opt_rule']
    df['judge_log'] = ''
    rescued = gained = 0
    if need and not args.no_judge:
        from vlmeval.dataset.utils.judge_util import build_judge
        judge = build_judge(model='deepseek-chat', temperature=0, retry=5, verbose=False)
        assert judge.working(), '裁判不可用'
        for n, i in enumerate(need, 1):
            item = df.loc[i].to_dict()
            item['prediction'] = str(item.get('output') or '')
            try:
                res = extract_answer_from_item(judge, item)
                o, lg = res.get('opt', 'Z'), str(res.get('log', ''))[:200]
            except Exception as e:
                o, lg = 'Z', 'ERR:%s' % type(e).__name__
            df.at[i, 'opt_final'] = '' if o == 'Z' else o
            df.at[i, 'judge_log'] = lg
            if n % 20 == 0:
                print('   ...%d/%d' % (n, len(need)), flush=True)
    df['hit'] = (df['opt_final'] == gt).astype(int)
    rescued = sum(1 for i in need if df.at[i, 'opt_final'] != '')
    gained = sum(1 for i in need if df.at[i, 'hit'] == 1)

    res = {
        'n': len(df), 'rule_fail': len(need), 'rescued': rescued, 'gained': gained,
        'stage1_missing': int(df['stage1_output'].isna().sum()),
        'exact_matching': score(df, 'hit_rule'),
        'fair_judge': score(df, 'hit'),
    }
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if args.out:
        df.drop(columns=[c for c in ('raw',) if c in df.columns]).to_csv(args.out, index=False)
        json.dump(res, open(args.out.replace('.csv', '_summary.json'), 'w'),
                  ensure_ascii=False, indent=1)
    print('SCORE_DONE')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--pred', nargs='+', required=True)
    p.add_argument('--data', default='/root/autodl-tmp/LMUData/HRBench4K.tsv')
    p.add_argument('--out', default='')
    p.add_argument('--no-judge', action='store_true')
    main(p.parse_args())
