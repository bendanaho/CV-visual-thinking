# -*- coding: utf-8 -*-
"""步骤 1 产出校验：完整性 + 定位可用率 + 与 Qwen2.5 坐标的分歧程度。"""
import json

import pandas as pd

TREE = '/root/autodl-tmp/experiments/tree_w/hr4K_trees1.jsonl'
QWEN = '/root/autodl-tmp/experiments/ecp/hr4K_s1.jsonl'
TSV = '/root/autodl-tmp/LMUData/HRBench4K.tsv'


def load(p):
    rows, bad = {}, 0
    for line in open(p):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
            rows[r['index']] = r
        except Exception:
            bad += 1
    return rows, bad


t, tbad = load(TREE)
q, qbad = load(QWEN)
allidx = set(int(x) for x in pd.read_csv(TSV, sep='\t', usecols=['index'])['index'])

print('=== 完整性 ===')
print('  行数 %d | 损坏行 %d | 唯一 index %d | 应有 %d | 缺失 %d'
      % (len(t) + tbad, tbad, len(t), len(allidx), len(allidx - set(t))))

ok = {i: r for i, r in t.items() if r.get('stage1_output')}
print('\n=== 定位可用率 ===')
print('  拿到坐标 %d/%d = %.1f%%' % (len(ok), len(t), 100.0 * len(ok) / len(t)))
nb = [r.get('n_box', 0) for r in t.values()]
print('  平均框数 %.2f | 无框 %d | 多框 %d'
      % (sum(nb) / len(nb), sum(1 for x in nb if x == 0), sum(1 for x in nb if x > 1)))

print('\n=== 与 Qwen2.5 坐标的分歧 ===')
both = [i for i in ok if q.get(i, {}).get('stage1_output')]
d = []
for i in both:
    a, b = ok[i]['stage1_output'], q[i]['stage1_output']
    b = [min(max(v, 0.0), 1.0) for v in b]
    d.append(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5)
d.sort()
print('  可比样本 %d' % len(d))
print('  归一化距离: 中位 %.3f | 均值 %.3f | 90分位 %.3f' %
      (d[len(d) // 2], sum(d) / len(d), d[int(len(d) * .9)]))
for th in (0.05, 0.125, 0.25):
    print('  距离 < %.3f 的比例: %.1f%%（%s）'
          % (th, 100.0 * sum(1 for x in d if x < th) / len(d),
             '基本同一处' if th == 0.05 else ('落在同一裁剪窗口内' if th == 0.125 else '相隔较远')))

print('\n=== 坐标分布 ===')
for name, src in (('TreeVGR', ok), ('Qwen2.5', {i: q[i] for i in q if q[i].get('stage1_output')})):
    xs = [min(max(r['stage1_output'][0], 0.), 1.) for r in src.values()]
    ys = [min(max(r['stage1_output'][1], 0.), 1.) for r in src.values()]
    edge = sum(1 for x, y in zip(xs, ys) if x <= .05 or x >= .95 or y <= .05 or y >= .95)
    print('  %s: x均值 %.3f y均值 %.3f | 落在最外5%%边缘 %.1f%%'
          % (name, sum(xs) / len(xs), sum(ys) / len(ys), 100.0 * edge / len(xs)))
