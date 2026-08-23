# -*- coding: utf-8 -*-
"""收尾三问 + 体检②（定位落点分布）。

D1 框架增益是否随全图预算下降？—— 检验 (T1增益 − T2增益)，题级配对
D2 底座增益合并三档
D3 加大裁剪预算的效应在 4K 与 8K 上是否真的相反？（两样本，非配对）
E  定位落点：TreeVGR 是否更"锁定"、Qwen2.5 是否更"折中"
"""
import json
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
    'T1c-2': 'scan_rest/t1c_2_q25', 'T1c-4': 'scan_rest/t1c_4_tree',
    '8K-2': 'ecp_fix/hr8K_fixFB', '8K-4': 'scan_rest/r8k_4_ecp_tree',
    '8Kfx-2': 'scan_rest/r8k_fix_2_q25', '8Kfx-4': 'scan_rest/r8k_fix_4_tree',
}
rng = np.random.default_rng(0)


def g(t):
    d = pd.read_csv(E + C[t] + '_scored.csv').drop_duplicates('index')
    d['q'] = d['index'] // 4
    return d.groupby('q')['hit'].sum() / 4 * 100


def ci(v, n=20000):
    v = np.asarray(v, dtype=float)
    bs = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return v.mean(), lo, hi, '显著' if lo * hi > 0 else '不可区分'


print('=' * 72)
print('D1  框架增益是否随全图预算下降？（题级配对的差之差）')
print('=' * 72)
for arm, lo_, hi_ in [('Qwen2.5', '1', '2'), ('TreeVGR', '3', '4')]:
    g1 = g('T1-' + hi_) - g('T1-' + lo_)
    g2 = g('T2-' + hi_) - g('T2-' + lo_)
    g3 = g('T3-' + hi_) - g('T3-' + lo_)
    for tag, dv in [('T1增益 − T2增益', g1 - g2), ('T1增益 − T3增益', g1 - g3),
                    ('T2增益 − T3增益', g2 - g3)]:
        m, a, b, s = ci(dv.to_numpy())
        print('  %-8s %-16s %+6.2f  [%+6.2f, %+6.2f]  %s' % (arm, tag, m, a, b, s))

print()
print('=' * 72)
print('D2  底座增益（Qwen2.5→TreeVGR）合并全部档位')
print('=' * 72)
allv = []
for t, pair in [('T1裸跑', ('T1-1', 'T1-3')), ('T2裸跑', ('T2-1', 'T2-3')),
                ('T3裸跑', ('T3-1', 'T3-3')), ('T1+ECP', ('T1-2', 'T1-4')),
                ('T2+ECP', ('T2-2', 'T2-4')), ('T3+ECP', ('T3-2', 'T3-4'))]:
    dv = (g(pair[1]) - g(pair[0])).to_numpy()
    allv.append(dv)
    m, a, b, s = ci(dv)
    print('  %-8s %+6.2f  [%+6.2f, %+6.2f]  %s' % (t, m, a, b, s))
m, a, b, s = ci(np.concatenate(allv))
print('  %-8s %+6.2f  [%+6.2f, %+6.2f]  %s  <= 六个条件合并' % ('合计', m, a, b, s))

print()
print('=' * 72)
print('D3  加大裁剪预算：4K 与 8K 的效应是否真的相反？')
print('=' * 72)
d4 = np.concatenate([(g('T1c-2') - g('T1-2')).to_numpy(),
                     (g('T1c-4') - g('T1-4')).to_numpy()])
d8 = np.concatenate([(g('8Kfx-2') - g('8K-2')).to_numpy(),
                     (g('8Kfx-4') - g('8K-4')).to_numpy()])
for tag, v in [('4K 1280→5120（已足）', d4), ('8K 1280→3100（不足）', d8)]:
    m, a, b, s = ci(v)
    print('  %-22s %+6.2f  [%+6.2f, %+6.2f]  %s' % (tag, m, a, b, s))
bs = (d8[rng.integers(0, len(d8), size=(20000, len(d8)))].mean(axis=1)
      - d4[rng.integers(0, len(d4), size=(20000, len(d4)))].mean(axis=1))
lo, hi = np.percentile(bs, [2.5, 97.5])
print('  两者之差 %+6.2f  [%+6.2f, %+6.2f]  %s  <= 非配对（不同数据集）'
      % (bs.mean(), lo, hi, '显著' if lo * hi > 0 else '不可区分'))

print()
print('=' * 72)
print('E  体检②：定位落点分布（TreeVGR 锁定 vs Qwen2.5 折中？）')
print('=' * 72)


def pts(path):
    d = {}
    for line in open(path):
        line = line.strip()
        if line:
            j = json.loads(line)
            p = j.get('stage1_output')
            if p:
                d[j['index']] = (float(p[0]), float(p[1]))
    return d


q = pts(E + 'ecp_fix/hr4K_s1_fixed.jsonl')
t = pts(E + 'tree_w/hr4K_trees1.jsonl')
cat = pd.read_csv(E + C['T1-2'] + '_scored.csv').drop_duplicates('index')
cat = dict(zip(cat['index'], cat['category']))
ks = sorted(set(q) & set(t) & set(cat))
print('  可比样本 %d 行' % len(ks))


def dc(p):
    return ((p[0] - 0.5) ** 2 + (p[1] - 0.5) ** 2) ** 0.5


for c, label in [('single', 'FSP 单实例'), ('cross', 'FCP 跨实例')]:
    idx = [i for i in ks if cat[i] == c]
    dq = np.array([dc(q[i]) for i in idx])
    dt = np.array([dc(t[i]) for i in idx])
    sep = np.array([((q[i][0] - t[i][0]) ** 2 + (q[i][1] - t[i][1]) ** 2) ** 0.5
                    for i in idx])
    m, a, b, s = ci(dt - dq)
    print('  %s (n=%d)' % (label, len(idx)))
    print('    离图心距离  Qwen2.5 %.3f | TreeVGR %.3f | 差 %+.3f [%+.3f, %+.3f] %s'
          % (dq.mean(), dt.mean(), m, a, b, s))
    print('    两模型落点间距 中位 %.3f | 均值 %.3f' % (np.median(sep), sep.mean()))
print('FINAL_DONE')
