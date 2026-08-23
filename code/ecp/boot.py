# -*- coding: utf-8 -*-
"""对关键对比给出题级自助法 95% 置信区间（比符号检验有功效，且能直接写进报告）。

抽样单位 = 题（200 题），每题得分 0~4；这是正确的独立单位，
因为同一题的 4 个轮转共用同一张图和同一组选项内容。
"""
import os

import numpy as np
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


def load(t):
    p = E + CELLS[t] + '_scored.csv'
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p).drop_duplicates('index')
    d['q'] = d['index'] // 4
    return d


data = {k: load(k) for k in CELLS}

# --- 前提核验：正确答案字母是否等于轮转号 ---
d = data['T1-2']
gt = d['answer'].astype(str).str.strip().str.upper()
cyc = (d['index'] % 4).map({0: 'A', 1: 'B', 2: 'C', 3: 'D'})
print('前提核验：gold 字母 == 轮转号 的比例 = %.1f%% (n=%d)'
      % (100.0 * (gt == cyc).mean(), len(d)))
print('        轮转号 == cycle_category 的比例 = %.1f%%'
      % (100.0 * (d['index'] % 4 == d['cycle_category']).mean()))
print()

rng = np.random.default_rng(0)
PAIRS = [
    ('T1-1', 'T1-2', 'T1 框架增益 ①→②'),
    ('T2-1', 'T2-2', 'T2 框架增益 ①→②'),
    ('T3-1', 'T3-2', 'T3 框架增益 ①→②'),
    ('T1-3', 'T1-4', 'T1 框架增益 ③→④'),
    ('T2-3', 'T2-4', 'T2 框架增益 ③→④'),
    ('T3-3', 'T3-4', 'T3 框架增益 ③→④'),
    ('T1-1', 'T1-3', 'T1 底座增益 ①→③'),
    ('T2-1', 'T2-3', 'T2 底座增益 ①→③'),
    ('T3-1', 'T3-3', 'T3 底座增益 ①→③'),
    ('T1-2', 'T1-4', 'T1 底座增益 ②→④'),
    ('T2-4', 'T3-4', '④ T2 vs T3'),
    ('T1-4', 'T2-4', '④ T1 vs T2'),
    ('T1-2', 'T1c-2', '② 4K crop 1280→5120'),
    ('T1-4', 'T1c-4', '④ 4K crop 1280→5120'),
    ('8K-2', '8Kfx-2', '② 8K crop 1280→3100'),
    ('8K-4', '8Kfx-4', '④ 8K crop 1280→3100'),
    ('8K-1', '8K-2', '8K 框架增益 ①→②'),
    ('8K-3', '8K-4', '8K 框架增益 ③→④'),
]

print('=' * 74)
print('题级自助法 95% CI（20000 次重抽，抽样单位=题）')
print('=' * 74)
print('%-24s %9s %20s %s' % ('对比', 'Δ', '95% CI', '判定'))
diffs = {}
for a, b, name in PAIRS:
    da, db = data.get(a), data.get(b)
    if da is None or db is None:
        continue
    ga = da.groupby('q')['hit'].sum()
    gb = db.groupby('q')['hit'].sum()
    m = pd.concat([ga.rename('a'), gb.rename('b')], axis=1).dropna()
    dv = (m.b - m.a).to_numpy(dtype=float) / 4 * 100
    diffs[name] = dv
    n = len(dv)
    idx = rng.integers(0, n, size=(20000, n))
    bs = dv[idx].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    sig = '显著' if lo * hi > 0 else '不可区分'
    print('%-24s %+9.2f   [%+6.2f, %+6.2f]   %s' % (name, dv.mean(), lo, hi, sig))

# --- 合并两条臂 ---
print()
print('=' * 74)
print('合并两条臂（把同一操作在两个作答模型上的逐题差拼在一起）')
print('=' * 74)
for label, ks in [('4K crop 1280→5120（空对照）',
                   ['② 4K crop 1280→5120', '④ 4K crop 1280→5120']),
                  ('8K crop 1280→3100（修复点）',
                   ['② 8K crop 1280→3100', '④ 8K crop 1280→3100'])]:
    dv = np.concatenate([diffs[k] for k in ks if k in diffs])
    n = len(dv)
    idx = rng.integers(0, n, size=(20000, n))
    bs = dv[idx].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print('%-30s Δ=%+6.2f  95%% CI [%+6.2f, %+6.2f]  %s'
          % (label, dv.mean(), lo, hi, '显著' if lo * hi > 0 else '不可区分'))

# --- 这个基准能分辨多大的差？ ---
print()
print('=' * 74)
print('分辨力：单格 Overall 的自助标准误')
print('=' * 74)
for k in ['T1-2', 'T2-4', '8K-2']:
    d = data[k]
    g = d.groupby('q')['hit'].sum().to_numpy(dtype=float) / 4 * 100
    idx = rng.integers(0, len(g), size=(20000, len(g)))
    bs = g[idx].mean(axis=1)
    print('  %-8s Overall %.2f  SE %.2f  95%% CI [%.2f, %.2f]'
          % (k, g.mean(), bs.std(), *np.percentile(bs, [2.5, 97.5])))
print('BOOT_DONE')
