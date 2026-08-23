# -*- coding: utf-8 -*-
"""准备工作二 @ T2（3500+1280）的显著性检验，方法与 mcnemar.py 完全一致。"""
import math
import numpy as np
import pandas as pd
from scipy import stats

E = '/root/autodl-tmp/experiments/'
C = {
    'W0': 'scan_t2/t2_2_ecp_q25',      # Qwen 定位 + Qwen 作答
    'W1': 'tree_w_t2/W1t2',            # Tree 定位 + Qwen 作答
    'W2': 'scan_t2/t2_4_ecp_tree',     # Qwen 定位 + Tree 作答
    'W3': 'tree_w_t2/W3t2',            # Tree 定位 + Tree 作答
}
rng = np.random.default_rng(0)

def load(t):
    d = pd.read_csv(E + C[t] + '_scored.csv').drop_duplicates('index')[['index', 'hit']]
    d['q'] = d['index'] // 4
    return d

def tests(a, b):
    da, db = load(a), load(b)
    m = da.merge(db, on=['index', 'q'], suffixes=('_a', '_b'))
    bb = ((m.hit_a == 0) & (m.hit_b == 1)).astype(int)
    cc = ((m.hit_a == 1) & (m.hit_b == 0)).astype(int)
    B, Cn = int(bb.sum()), int(cc.sum())
    dd = (bb - cc).groupby(m.q).sum().to_numpy(dtype=float)
    denom = (dd ** 2).sum()
    X = (dd.sum() ** 2 / denom) if denom > 0 else 0.0
    p_clus = 1 - stats.chi2.cdf(X, 1)
    ga = da.groupby('q')['hit'].sum()
    gb = db.groupby('q')['hit'].sum()
    dv = (gb - ga).to_numpy(dtype=float)
    v = dv / 4 * 100
    bs = v[rng.integers(0, len(v), size=(20000, len(v)))].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return v.mean(), B, Cn, p_clus, lo, hi

PAIRS = [
    ('W0', 'W2', '仅换作答 W0->W2'),
    ('W0', 'W1', '仅换定位 W0->W1'),
    ('W1', 'W3', 'Tree定位下换作答 W1->W3'),
    ('W2', 'W3', 'Tree作答下换定位 W2->W3'),
    ('W0', 'W3', '全换 W0->W3'),
]
print('%-26s %7s %5s %5s | %10s | %-18s' % ('对比', 'Δ', 'B胜', 'A胜', '聚类McN p', '自助 95% CI'))
for a, b, name in PAIRS:
    d, B, Cn, p, lo, hi = tests(a, b)
    sig = '*' if p < 0.05 else ' '
    print('%-26s %+7.3f %5d %5d | %8.4f%1s | [%+6.2f,%+6.2f]%s' % (name, d, B, Cn, p, sig, lo, hi, '*' if lo*hi > 0 else ' '))
print('MCNEMAR_WT2_DONE')
