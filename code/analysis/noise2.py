# -*- coding: utf-8 -*-
"""体检①·修订版。

发现 cycle 散布主要来自选项位置偏好而非随机噪声，且 800 行不独立
（index//4 = 题号，index%4 = 轮转号），故：
  A. 把散布拆成"位置偏好"来看，说明它不能当噪声尺度；
  B. 配对检验降到题级（200 题，每题得分 0~4），用符号检验/Wilcoxon；
  C. 对同一操作的两条臂（Qwen2.5 / TreeVGR）做合并检验。
"""
import math
import os

import pandas as pd

E = '/root/autodl-tmp/experiments/'
CELLS = {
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


def load(tag):
    p = E + CELLS[tag] + '_scored.csv'
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p).drop_duplicates('index')
    df['q'] = df['index'] // 4
    return df


def binom_two_sided(k, n):
    if n == 0:
        return 1.0
    k = min(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


data = {k: load(k) for k in CELLS}

print('=' * 76)
print('A. 散布的成因：各格预测字母的分布（若均匀应各 25%）')
print('=' * 76)
print('%-8s %7s %7s %7s %7s %10s' % ('格', 'A', 'B', 'C', 'D', '最大偏离'))
for k, df in data.items():
    if df is None or 'opt_final' not in df:
        continue
    v = df['opt_final'].astype(str).str.strip().str.upper()
    pct = [100.0 * (v == c).mean() for c in 'ABCD']
    print('%-8s %6.1f%% %6.1f%% %6.1f%% %6.1f%% %9.1f' %
          (k, pct[0], pct[1], pct[2], pct[3], max(abs(p - 25) for p in pct)))

print()
print('=' * 76)
print('B. 题级配对检验（200 题，每题 0~4 分；符号检验）')
print('=' * 76)
PAIRS = [
    ('T2-4', 'T3-4', '④ T2 vs T3'), ('T2-2', 'T3-2', '② T2 vs T3'),
    ('T2-1', 'T3-1', '① T2 vs T3'), ('T2-3', 'T3-3', '③ T2 vs T3'),
    ('T1-4', 'T2-4', '④ T1 vs T2'), ('T1-4', 'T3-4', '④ T1 vs T3'),
    ('T1-2', 'T1c-2', '② 4K crop 1280→5120'),
    ('T1-4', 'T1c-4', '④ 4K crop 1280→5120'),
    ('8K-2', '8Kfx-2', '② 8K crop 1280→3100'),
    ('8K-4', '8Kfx-4', '④ 8K crop 1280→3100'),
    ('T1-1', 'T1-2', 'T1 框架增益 ①→②'), ('T2-1', 'T2-2', 'T2 框架增益 ①→②'),
    ('T3-1', 'T3-2', 'T3 框架增益 ①→②'),
    ('T1-1', 'T1-3', 'T1 底座增益 ①→③'), ('T3-1', 'T3-3', 'T3 底座增益 ①→③'),
]
print('%-24s %8s %6s %6s %6s %8s %s' % ('对比', 'ΔOverall', 'B胜', 'A胜', '平', 'p', '判定'))
store = {}
for a, b, name in PAIRS:
    da, db = data.get(a), data.get(b)
    if da is None or db is None:
        continue
    ga = da.groupby('q')['hit'].sum()
    gb = db.groupby('q')['hit'].sum()
    m = pd.concat([ga.rename('a'), gb.rename('b')], axis=1).dropna()
    up = int((m.b > m.a).sum()); dn = int((m.a > m.b).sum()); eq = int((m.a == m.b).sum())
    d = (m.b.mean() - m.a.mean()) / 4 * 100
    p = binom_two_sided(up, up + dn)
    store[name] = (up, dn)
    tag = '显著' if p < 0.05 else ('边缘' if p < 0.10 else '不可区分')
    print('%-24s %+8.2f %6d %6d %6d %8.3f %s' % (name, d, up, dn, eq, p, tag))

print()
print('=' * 76)
print('C. 合并两条臂（同一操作，Qwen2.5 + TreeVGR 各一次独立检验）')
print('=' * 76)
for label, keys in [('4K crop 1280→5120（空对照）',
                     ['② 4K crop 1280→5120', '④ 4K crop 1280→5120']),
                    ('8K crop 1280→3100（修复点）',
                     ['② 8K crop 1280→3100', '④ 8K crop 1280→3100'])]:
    up = sum(store[k][0] for k in keys if k in store)
    dn = sum(store[k][1] for k in keys if k in store)
    p = binom_two_sided(up, up + dn)
    print('%-32s 变好 %3d 题 / 变差 %3d 题  p=%.4f  %s'
          % (label, up, dn, p, '显著' if p < 0.05 else '不显著'))
print('NOISE2_DONE')
