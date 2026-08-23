# -*- coding: utf-8 -*-
"""核查两个断言：
  断言1 "极差 2.0 是错的"  —— 先查 2.0 当初可能是在哪些格子上量的。
  断言2 "散布不是随机噪声" —— 决定性检验：把"模型偏爱某字母的程度"与
        "该字母作为答案的那一轮的正确率"对上。若散布是随机的，两者不应相关。
"""
import os

import numpy as np
import pandas as pd

E = '/root/autodl-tmp/experiments/'
CELLS = {
    'W0(=T1-2)': 'ecp_fix/hr4K_fixFB', 'W0未兜底': 'ecp_fix/hr4K_fix',
    'W1': 'tree_w/W1', 'W2fix': 'tree_w/W2fix', 'W2fixFB(=T1-4)': 'tree_w/W2fixFB',
    'W3': 'tree_w/W3', "W3'": 'tree_w/W3p',
    'T1-1': 'ecp_abl/hr4K_q25tok2240', 'T1-3': 'scan_t1/t1_c',
    'T2-1': 'scan_t2/t2_1_single_q25', 'T2-2': 'scan_t2/t2_2_ecp_q25',
    'T2-3': 'scan_t2/t2_3_single_tree', 'T2-4': 'scan_t2/t2_4_ecp_tree',
    'T3-1': 'scan_t3/t3_1_single_q25', 'T3-2': 'scan_t3/t3_2_ecp_q25',
    'T3-3': 'scan_t3/t3_3_single_tree', 'T3-4': 'scan_t3/t3_4_ecp_tree',
    'T1c-2': 'scan_rest/t1c_2_q25', 'T1c-4': 'scan_rest/t1c_4_tree',
    '8K-1': 'ecp_abl/hr8K_q25tok2240', '8K-2': 'ecp_fix/hr8K_fixFB',
    '8K-3': 'scan_rest/r8k_3_single_tree', '8K-4': 'scan_rest/r8k_4_ecp_tree',
    '8Kfx-2': 'scan_rest/r8k_fix_2_q25', '8Kfx-4': 'scan_rest/r8k_fix_4_tree',
}
# 作答模型（散布若来自位置偏好，应当只跟作答模型走）
ANSWERER = {
    'W0(=T1-2)': 'Qwen2.5', 'W0未兜底': 'Qwen2.5', 'W1': 'Qwen2.5',
    'W2fix': 'TreeVGR', 'W2fixFB(=T1-4)': 'TreeVGR', 'W3': 'TreeVGR', "W3'": 'TreeVGR',
    'T1-1': 'Qwen2.5', 'T1-3': 'TreeVGR',
    'T2-1': 'Qwen2.5', 'T2-2': 'Qwen2.5', 'T2-3': 'TreeVGR', 'T2-4': 'TreeVGR',
    'T3-1': 'Qwen2.5', 'T3-2': 'Qwen2.5', 'T3-3': 'TreeVGR', 'T3-4': 'TreeVGR',
    'T1c-2': 'Qwen2.5', 'T1c-4': 'TreeVGR',
    '8K-1': 'Qwen2.5', '8K-2': 'Qwen2.5', '8K-3': 'TreeVGR', '8K-4': 'TreeVGR',
    '8Kfx-2': 'Qwen2.5', '8Kfx-4': 'TreeVGR',
}

print('=' * 86)
print('断言1 核查：各格的四轮散布（极差与标准差），按作答模型分组')
print('=' * 86)
print('%-16s %-8s %7s %7s %7s %7s %7s %6s %6s %5s'
      % ('格', '作答', 'c0', 'c1', 'c2', 'c3', '极差', '标准差', '单调?', ''))
rows = []
for k, rel in CELLS.items():
    p = E + rel + '_scored.csv'
    if not os.path.exists(p):
        continue
    d = pd.read_csv(p).drop_duplicates('index')
    per = (d.groupby('cycle_category')['hit'].mean() * 100).sort_index()
    v = per.to_numpy()
    if len(v) != 4:
        continue
    mono = all(v[i] < v[i + 1] for i in range(3))
    rows.append((k, ANSWERER[k], v, v.max() - v.min(), v.std(ddof=1), mono))
    print('%-16s %-8s %7.2f %7.2f %7.2f %7.2f %7.2f %6.2f   %s'
          % (k, ANSWERER[k], v[0], v[1], v[2], v[3],
             v.max() - v.min(), v.std(ddof=1), '↑单调' if mono else '—'))

for who in ('Qwen2.5', 'TreeVGR'):
    g = [r for r in rows if r[1] == who]
    rg = [r[3] for r in g]
    mono = sum(1 for r in g if r[5])
    print('  %-8s n=%2d | 极差 中位 %5.2f 范围 %.2f~%.2f | 四轮单调递增的格数 %d/%d'
          % (who, len(g), sorted(rg)[len(rg) // 2], min(rg), max(rg), mono, len(g)))

print()
print('=' * 86)
print('断言2 决定性检验：字母偏好 ↔ 该字母做答案那一轮的正确率')
print('=' * 86)
print('（gold 字母 == 轮转号，已核验 100%；若散布是随机噪声，下面两列不应相关）')
print('%-16s %-8s %28s %28s %8s'
      % ('格', '作答', '预测各字母占比 A/B/C/D(%)', '各轮正确率 c0/c1/c2/c3(%)', '相关r'))
allr = []
for k, rel in CELLS.items():
    p = E + rel + '_scored.csv'
    if not os.path.exists(p):
        continue
    d = pd.read_csv(p).drop_duplicates('index')
    if 'opt_final' not in d:
        continue
    v = d['opt_final'].astype(str).str.strip().str.upper()
    freq = np.array([100.0 * (v == c).mean() for c in 'ABCD'])
    acc = (d.groupby('cycle_category')['hit'].mean() * 100).sort_index().to_numpy()
    if len(acc) != 4:
        continue
    r = np.corrcoef(freq, acc)[0, 1]
    allr.append(r)
    print('%-16s %-8s %28s %28s %+8.3f'
          % (k, ANSWERER[k],
             '/'.join('%.1f' % x for x in freq),
             '/'.join('%.1f' % x for x in acc), r))
allr = np.array(allr)
print('-' * 86)
print('相关系数 r：中位 %+.3f | 均值 %+.3f | r>0.9 的格数 %d/%d | r>0 的格数 %d/%d'
      % (np.median(allr), allr.mean(), (allr > 0.9).sum(), len(allr),
         (allr > 0).sum(), len(allr)))
print('SPREAD_DONE')
