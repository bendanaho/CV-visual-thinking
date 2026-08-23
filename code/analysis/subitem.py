# -*- coding: utf-8 -*-
"""检验 §六 分析(2)：换定位 -> FSP 涨 / FCP 跌；换作答 -> 收益几乎全在 FCP。

子项各约 100 题，分辨力比 Overall 更差，故这条结论此前一直未经检验。
口径同前：题为独立单位，聚类 McNemar + 题级自助 CI。
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

E = '/root/autodl-tmp/experiments/'
C = {'W0': 'ecp_fix/hr4K_fixFB', 'W1': 'tree_w/W1',
     'W2': 'tree_w/W2fixFB', 'W3': 'tree_w/W3'}
rng = np.random.default_rng(0)


def load(t):
    d = pd.read_csv(E + C[t] + '_scored.csv').drop_duplicates('index')
    d['q'] = d['index'] // 4
    return d


D = {k: load(k) for k in C}

PAIRS = [('W0', 'W1', '换定位（作答=Qwen2.5）'),
         ('W2', 'W3', '换定位（作答=TreeVGR）'),
         ('W0', 'W2', '换作答（定位=Qwen2.5）'),
         ('W1', 'W3', '换作答（定位=TreeVGR）')]

for cat, label in [(None, 'Overall'), ('single', 'FSP 单实例'), ('cross', 'FCP 跨实例')]:
    print('=' * 78)
    print('%s' % label)
    print('=' * 78)
    print('%-26s %8s %10s %20s %s' % ('对比', 'Δ', '聚类McN p', '自助 95% CI', '判定'))
    for a, b, name in PAIRS:
        da, db = D[a], D[b]
        if cat:
            da, db = da[da.category == cat], db[db.category == cat]
        m = da[['index', 'q', 'hit']].merge(db[['index', 'q', 'hit']],
                                            on=['index', 'q'], suffixes=('_a', '_b'))
        # 聚类 McNemar
        d_i = ((m.hit_b - m.hit_a)).groupby(m.q).sum().to_numpy(dtype=float)
        den = (d_i ** 2).sum()
        X = (d_i.sum() ** 2 / den) if den > 0 else 0.0
        p = 1 - stats.chi2.cdf(X, 1)
        # 题级自助
        ga = da.groupby('q')['hit'].mean() * 100
        gb = db.groupby('q')['hit'].mean() * 100
        v = (gb - ga).dropna().to_numpy()
        bs = v[rng.integers(0, len(v), size=(20000, len(v)))].mean(axis=1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        tag = '显著' if (p < 0.05 and lo * hi > 0) else (
            '边缘' if p < 0.10 or lo * hi > 0 else '不可区分')
        print('%-26s %+8.2f %10.4f   [%+6.2f, %+6.2f]  %s' % (name, v.mean(), p, lo, hi, tag))
    print('  (题数 n=%d)' % len(v))
    print()
print('SUBITEM_DONE')
