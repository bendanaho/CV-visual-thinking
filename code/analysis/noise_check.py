# -*- coding: utf-8 -*-
"""体检①：给扫描每一格算出自身的四轮转散布，并对关键 Δ 做配对显著性检验。

两件事：
  A. 逐格 cycle 散布 —— 同一批题、仅选项轮转，分数的极差。这是"本格噪声"的直接度量。
  B. 配对检验 —— 两格答的是同一批 800 题，故用 McNemar：只看两格判断不一致的题，
     b = 前者对/后者错，c = 前者错/后者对，在 H0 下 b~Binom(b+c, 0.5)。
     这比拿两个 Overall 相减再跟"极差 2.0"比更直接。
"""
import itertools
import math
import os

import pandas as pd

E = '/root/autodl-tmp/experiments/'
CELLS = {
    'T1-1': E + 'ecp_abl/hr4K_q25tok2240_scored.csv',
    'T1-2': E + 'ecp_fix/hr4K_fixFB_scored.csv',
    'T1-3': E + 'scan_t1/t1_c_scored.csv',
    'T1-4': E + 'tree_w/W2fixFB_scored.csv',
    'T2-1': E + 'scan_t2/t2_1_single_q25_scored.csv',
    'T2-2': E + 'scan_t2/t2_2_ecp_q25_scored.csv',
    'T2-3': E + 'scan_t2/t2_3_single_tree_scored.csv',
    'T2-4': E + 'scan_t2/t2_4_ecp_tree_scored.csv',
    'T3-1': E + 'scan_t3/t3_1_single_q25_scored.csv',
    'T3-2': E + 'scan_t3/t3_2_ecp_q25_scored.csv',
    'T3-3': E + 'scan_t3/t3_3_single_tree_scored.csv',
    'T3-4': E + 'scan_t3/t3_4_ecp_tree_scored.csv',
    'T1c-2': E + 'scan_rest/t1c_2_q25_scored.csv',
    'T1c-4': E + 'scan_rest/t1c_4_tree_scored.csv',
    '8K-1': E + 'ecp_abl/hr8K_q25tok2240_scored.csv',
    '8K-2': E + 'ecp_fix/hr8K_fixFB_scored.csv',
    '8K-3': E + 'scan_rest/r8k_3_single_tree_scored.csv',
    '8K-4': E + 'scan_rest/r8k_4_ecp_tree_scored.csv',
    '8Kfx-2': E + 'scan_rest/r8k_fix_2_q25_scored.csv',
    '8Kfx-4': E + 'scan_rest/r8k_fix_4_tree_scored.csv',
}

PAIRS = [
    ('T2-4', 'T3-4', '④ T2 vs T3（你问的那一对）'),
    ('T2-2', 'T3-2', '② T2 vs T3'),
    ('T2-1', 'T3-1', '① T2 vs T3'),
    ('T2-3', 'T3-3', '③ T2 vs T3'),
    ('T1-4', 'T2-4', '④ T1 vs T2'),
    ('T1-2', 'T1c-2', '② 4K crop 1280 vs 5120（空对照）'),
    ('T1-4', 'T1c-4', '④ 4K crop 1280 vs 5120（空对照）'),
    ('8K-2', '8Kfx-2', '② 8K crop 1280 vs 3100（修复点）'),
    ('8K-4', '8Kfx-4', '④ 8K crop 1280 vs 3100（修复点）'),
    ('T1-1', 'T1-2', 'T1 框架增益 ①→②'),
    ('T1-1', 'T1-3', 'T1 底座增益 ①→③'),
    ('T3-1', 'T3-3', 'T3 底座增益 ①→③'),
]


def binom_two_sided(k, n):
    """H0: p=0.5 的精确双尾 p 值。"""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return min(1.0, 2 * tail)


def load(path):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    return df[['index', 'cycle_category', 'category', 'hit']].drop_duplicates('index')


data = {k: load(v) for k, v in CELLS.items()}
missing = [k for k, v in data.items() if v is None]
if missing:
    print('缺失: %s' % missing)

print('=' * 78)
print('A. 逐格四轮转散布（同一批题，仅选项轮转）')
print('=' * 78)
print('%-8s %8s %8s %8s %8s %8s %8s' % ('格', 'Overall', 'c0', 'c1', 'c2', 'c3', '极差'))
spreads = []
for k, df in data.items():
    if df is None:
        continue
    per = df.groupby('cycle_category')['hit'].mean() * 100
    vals = [per.get(c, float('nan')) for c in sorted(per.index)]
    rng = max(vals) - min(vals)
    spreads.append(rng)
    print('%-8s %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f'
          % (k, per.mean(), vals[0], vals[1], vals[2], vals[3], rng))
print('-' * 78)
print('极差：中位 %.2f | 均值 %.2f | 最小 %.2f | 最大 %.2f'
      % (sorted(spreads)[len(spreads) // 2], sum(spreads) / len(spreads),
         min(spreads), max(spreads)))

print()
print('=' * 78)
print('B. 配对检验（McNemar，同一批 800 题）')
print('=' * 78)
print('%-34s %8s %6s %6s %8s %s' % ('对比', 'ΔOverall', 'B胜', 'A胜', 'p', '判定'))
for a, b, name in PAIRS:
    da, db = data.get(a), data.get(b)
    if da is None or db is None:
        continue
    m = da.merge(db, on='index', suffixes=('_a', '_b'))
    win_b = int(((m.hit_a == 0) & (m.hit_b == 1)).sum())
    win_a = int(((m.hit_a == 1) & (m.hit_b == 0)).sum())
    d = (db.groupby('cycle_category')['hit'].mean().mean()
         - da.groupby('cycle_category')['hit'].mean().mean()) * 100
    p = binom_two_sided(win_b, win_b + win_a)
    tag = '显著' if p < 0.05 else ('边缘' if p < 0.10 else '不可区分')
    print('%-34s %+8.2f %6d %6d %8.3f %s' % (name, d, win_b, win_a, p, tag))
print('NOISE_DONE')
