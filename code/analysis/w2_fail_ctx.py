# -*- coding: utf-8 -*-
"""这 12 行到底对应几道原始题目？TreeVGR 在同样的题上输出了什么？"""
import json
import pandas as pd

IDX = [164, 165, 166, 276, 279, 752, 753, 754, 755, 758, 781, 782]
df = pd.read_csv('/root/autodl-tmp/LMUData/HRBench4K.tsv', sep='\t',
                 usecols=['index', 'question', 'A', 'B', 'C', 'D', 'answer',
                          'category', 'cycle_category'])
d = df[df['index'].isin(IDX)].set_index('index').loc[IDX].reset_index()

print('=== 这 12 行对应的题目 ===')
for _, r in d.iterrows():
    print('index=%-4s cycle=%-10s cat=%-7s ans=%s | %s'
          % (r['index'], r['cycle_category'], r['category'], r['answer'],
             str(r['question'])[:72]))

print()
print('不同 question 文本数: %d / 共 %d 行' % (d['question'].nunique(), len(d)))
for q, g in d.groupby('question', sort=False):
    print('  * %-70s -> %d 行 (index %s)' % (str(q)[:70], len(g), list(g['index'])))

print()
print('=== 同一道题的全部 cycle 里，有几行定位失败？ ===')
qs = set(d['question'])
allq = df[df['question'].isin(qs)]
for q, g in allq.groupby('question', sort=False):
    hit = [i for i in g['index'] if i in IDX]
    print('  %-60s 共 %d 个 cycle，失败 %d 个 %s'
          % (str(q)[:60], len(g), len(hit), hit))

print()
print('=== TreeVGR (W3) 在同样这 12 行的定位输出 ===')
t = {}
for line in open('/root/autodl-tmp/experiments/tree_w/hr4K_trees1.jsonl'):
    line = line.strip()
    if line:
        j = json.loads(line)
        t[j['index']] = j
for i in IDX:
    r = t.get(i) or {}
    raw = str(r.get('raw') or '').replace('\n', ' ')
    print('  index=%-4s point=%s' % (i, r.get('stage1_output')))
    print('       raw尾: %s' % raw[-180:])
print('CTX_DONE')
