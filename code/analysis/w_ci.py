# -*- coding: utf-8 -*-
"""给【准备工作二】那几个对比配上题级自助法 95% CI 与聚类 McNemar p。"""
import math
import numpy as np
import pandas as pd
from scipy import stats

E = '/root/autodl-tmp/experiments/'
C = {'W0': 'ecp_fix/hr4K_fixFB', 'W1': 'tree_w/W1',
     'W2': 'tree_w/W2fixFB', 'W3': 'tree_w/W3', "W3p": 'tree_w/W3p'}
rng = np.random.default_rng(0)


def load(t):
    d = pd.read_csv(E + C[t] + '_scored.csv').drop_duplicates('index')
    d['q'] = d['index'] // 4
    return d


D = {k: load(k) for k in C}

print('%-22s %8s %20s %10s' % ('对比', 'Δ', '95% CI', '聚类McN p'))
print('-' * 64)
for a, b, name in [('W0', 'W1', '换定位 W0→W1'),
                   ('W0', 'W2', '换作答 W0→W2'),
                   ('W2', 'W3', '再换定位 W2→W3'),
                   ('W0', 'W3', '两级都换 W0→W3'),
                   ('W3', 'W3p', '放开版 W3→W3′')]:
    da, db = D[a], D[b]
    ga = da.groupby('q')['hit'].sum()
    gb = db.groupby('q')['hit'].sum()
    m = pd.concat([ga.rename('a'), gb.rename('b')], axis=1).dropna()
    dv = (m.b - m.a).to_numpy(dtype=float) / 4 * 100
    bs = dv[rng.integers(0, len(dv), size=(20000, len(dv)))].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    # 聚类 McNemar
    mm = da[['index', 'q', 'hit']].merge(db[['index', 'hit']], on='index',
                                         suffixes=('_a', '_b'))
    d_i = (((mm.hit_a == 0) & (mm.hit_b == 1)).astype(int)
           - ((mm.hit_a == 1) & (mm.hit_b == 0)).astype(int)).groupby(mm.q).sum().to_numpy(float)
    den = (d_i ** 2).sum()
    p = 1 - stats.chi2.cdf(d_i.sum() ** 2 / den, 1) if den > 0 else 1.0
    print('%-22s %+8.2f   [%+6.2f, %+6.2f]   %8.3f %s'
          % (name, dv.mean(), lo, hi, p, '显著' if lo * hi > 0 else '不可区分'))
print()
print('注：CI 与 p 均以题为独立单位（200 题，每题 4 个轮转）。')
print('W_CI_DONE')
