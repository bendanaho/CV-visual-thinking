# -*- coding: utf-8 -*-
"""修正上一轮"六个条件合并 +3.25 [2.02, 4.52]"这个区间。

上一轮把六个条件的逐题差首尾相接当成 1200 个独立观测重抽，
但六个条件用的是同一批 200 题，彼此高度相关，这样做会把区间压得过窄。
正确做法：一次重抽"题"，六个条件在同一批重抽题上同步重算。
"""
import os

import numpy as np
import pandas as pd

E = '/root/autodl-tmp/experiments/'
C = {
    'T1-1': 'ecp_abl/hr4K_q25tok2240', 'T1-2': 'ecp_fix/hr4K_fixFB',
    'T1-3': 'scan_t1/t1_c', 'T1-4': 'tree_w/W2fixFB',
    'T2-1': 'scan_t2/t2_1_single_q25', 'T2-2': 'scan_t2/t2_2_ecp_q25',
    'T2-3': 'scan_t2/t2_3_single_tree', 'T2-4': 'scan_t2/t2_4_ecp_tree',
    'T3-1': 'scan_t3/t3_1_single_q25', 'T3-2': 'scan_t3/t3_2_ecp_q25',
    'T3-3': 'scan_t3/t3_3_single_tree', 'T3-4': 'scan_t3/t3_4_ecp_tree',
}
rng = np.random.default_rng(0)


def g(t):
    d = pd.read_csv(E + C[t] + '_scored.csv').drop_duplicates('index')
    d['q'] = d['index'] // 4
    return d.groupby('q')['hit'].sum() / 4 * 100


PAIRS = [('T1-1', 'T1-3'), ('T2-1', 'T2-3'), ('T3-1', 'T3-3'),
         ('T1-2', 'T1-4'), ('T2-2', 'T2-4'), ('T3-2', 'T3-4')]
NAMES = ['T1裸跑', 'T2裸跑', 'T3裸跑', 'T1+ECP', 'T2+ECP', 'T3+ECP']

M = pd.concat([(g(b) - g(a)).rename(n) for (a, b), n in zip(PAIRS, NAMES)], axis=1).dropna()
X = M.to_numpy()                      # 200 题 × 6 条件
n = len(X)
print('题数 %d，条件数 %d' % X.shape)
print('各条件点估计：' + ' | '.join('%s %+.2f' % (n_, v) for n_, v in zip(NAMES, X.mean(0))))
print()

idx = rng.integers(0, n, size=(20000, n))
# 错误做法（上一轮）：把 1200 个差值当独立
flat = X.reshape(-1)
bad = flat[rng.integers(0, len(flat), size=(20000, len(flat)))].mean(axis=1)
# 正确做法：按题聚类重抽，六个条件同步
good = X[idx].mean(axis=(1, 2))

for tag, bs in [('上一轮（把 1200 个差当独立）', bad), ('修正（按题聚类重抽）', good)]:
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print('%-28s Δ=%+.2f  95%% CI [%+.2f, %+.2f]  半宽 %.2f'
          % (tag, X.mean(), lo, hi, (hi - lo) / 2))

print()
print('条件之间的相关（同一批题，故高度相关）：')
print(pd.DataFrame(np.corrcoef(X.T), index=NAMES, columns=NAMES).round(2).to_string())
print('POOLED_DONE')
