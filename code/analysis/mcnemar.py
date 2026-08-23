# -*- coding: utf-8 -*-
"""比较四种做法，回答"该不该用 McNemar"。

1. 普通 McNemar（800 行）      —— 违反独立性，预期过于乐观
2. 聚类 McNemar（Durkalski）   —— 按题聚类修正方差，退化情形即普通 McNemar
3. Wilcoxon 符号秩（题级）      —— 用幅度的秩，比符号检验有功效
4. 题级自助法 95% CI           —— 上一轮用的
"""
import math
import os

import numpy as np
import pandas as pd
from scipy import stats

E = '/root/autodl-tmp/experiments/'
C = {
    'T1-1': 'ecp_abl/hr4K_q25tok2240', 'T1-2': 'ecp_fix/hr4K_fixFB',
    'T1-3': 'scan_t1/t1_c', 'T1-4': 'tree_w/W2fixFB',
    'T2-1': 'scan_t2/t2_1_single_q25', 'T2-2': 'scan_t2/t2_2_ecp_q25',
    'T2-3': 'scan_t2/t2_3_single_tree', 'T2-4': 'scan_t2/t2_4_ecp_tree',
    'T3-1': 'scan_t3/t3_1_single_q25', 'T3-2': 'scan_t3/t3_2_ecp_q25',
    'T3-3': 'scan_t3/t3_3_single_tree', 'T3-4': 'scan_t3/t3_4_ecp_tree',
    'T1c-2': 'scan_rest/t1c_2_q25', 'T1c-4': 'scan_rest/t1c_4_tree',
    '8K-1': 'ecp_abl/hr8K_q25tok2240', '8K-2': 'ecp_fix/hr8K_fixFB',
    '8K-3': 'scan_rest/r8k_3_single_tree', '8K-4': 'scan_rest/r8k_4_ecp_tree',
    '8Kfx-2': 'scan_rest/r8k_fix_2_q25', '8Kfx-4': 'scan_rest/r8k_fix_4_tree',
}
rng = np.random.default_rng(0)


def load(t):
    p = E + C[t] + '_scored.csv'
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p).drop_duplicates('index')[['index', 'hit']]
    d['q'] = d['index'] // 4
    return d


def tests(a, b):
    da, db = load(a), load(b)
    m = da.merge(db, on=['index', 'q'], suffixes=('_a', '_b'))
    bb = ((m.hit_a == 0) & (m.hit_b == 1)).astype(int)   # B 胜
    cc = ((m.hit_a == 1) & (m.hit_b == 0)).astype(int)   # A 胜
    B, Cn = int(bb.sum()), int(cc.sum())

    # 1 普通 McNemar（精确二项）
    k = min(B, Cn)
    p_plain = min(1.0, 2 * sum(math.comb(B + Cn, i)
                               for i in range(k + 1)) / 2.0 ** (B + Cn)) if B + Cn else 1.0

    # 2 聚类 McNemar（Durkalski）
    dd = (bb - cc).groupby(m.q).sum().to_numpy(dtype=float)
    denom = (dd ** 2).sum()
    X = (dd.sum() ** 2 / denom) if denom > 0 else 0.0
    p_clus = 1 - stats.chi2.cdf(X, 1)

    # 3 Wilcoxon 符号秩（题级 0~4 分之差）
    ga = da.groupby('q')['hit'].sum()
    gb = db.groupby('q')['hit'].sum()
    dv = (gb - ga).to_numpy(dtype=float)
    nz = dv[dv != 0]
    p_wil = stats.wilcoxon(nz).pvalue if len(nz) else 1.0

    # 4 题级自助法
    v = dv / 4 * 100
    bs = v[rng.integers(0, len(v), size=(20000, len(v)))].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return v.mean(), B, Cn, p_plain, p_clus, p_wil, lo, hi


PAIRS = [
    ('T1-1', 'T1-2', 'T1 框架增益 ①→②'),
    ('T2-1', 'T2-2', 'T2 框架增益 ①→②'),
    ('T3-1', 'T3-2', 'T3 框架增益 ①→②'),
    ('T1-1', 'T1-3', 'T1 底座增益 ①→③'),
    ('T3-1', 'T3-3', 'T3 底座增益 ①→③'),
    ('T2-2', 'T2-4', 'T2 底座增益 ②→④'),
    ('T2-4', 'T3-4', '④ T2 vs T3'),
    ('T1-4', 'T2-4', '④ T1 vs T2'),
    ('T1-2', 'T1c-2', '② 4K crop 1280→5120'),
    ('T1-4', 'T1c-4', '④ 4K crop 1280→5120'),
    ('8K-2', '8Kfx-2', '② 8K crop 1280→3100'),
    ('8K-4', '8Kfx-4', '④ 8K crop 1280→3100'),
    ('8K-1', '8K-2', '8K 框架增益 ①→②'),
]

print('=' * 96)
print('%-22s %7s %5s %5s | %9s %9s %9s | %-18s' %
      ('对比', 'Δ', 'B胜', 'A胜', '普通McN', '聚类McN', 'Wilcox', '自助 95% CI'))
print('=' * 96)
for a, b, name in PAIRS:
    if load(a) is None or load(b) is None:
        continue
    d, B, Cn, p1, p2, p3, lo, hi = tests(a, b)
    star = lambda p: ('%.4f' % p) + ('*' if p < 0.05 else ' ')
    print('%-22s %+7.2f %5d %5d | %9s %9s %9s | [%+6.2f,%+6.2f]%s' %
          (name, d, B, Cn, star(p1), star(p2), star(p3), lo, hi,
           '*' if lo * hi > 0 else ' '))
print()
print('注：* = p<0.05 或 CI 不含 0。B胜/A胜为 800 行级别的不一致计数。')
print('MCNEMAR_DONE')
