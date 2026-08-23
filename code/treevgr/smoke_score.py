# -*- coding: utf-8 -*-
"""对 smoke test 四个条件打分：格式服从率 / 可抽取率 / 准确率（50 题）。

S1/S4 用官方提示词 -> 从 <answer>X</answer> 抽字母
S3   用 ECP 提示词  -> 输出应为单个字母
S2   是定位条件，不判对错，只看能否得到可用坐标（另见 smoke_s1rate.py）
"""
import json
import re
import sys

sys.path.insert(0, '/root/autodl-tmp/ECP')
from ecp_stage1 import parse_point

OUT = '/root/autodl-tmp/experiments/tree_smoke'
recs = {}
for tag in ('a', 'b'):
    for r in json.load(open('%s/smoke_%s.json' % (OUT, tag))):
        recs.setdefault(r['index'], {}).update(r)
rows = [r for r in recs.values() if 'S1' in r and 'S3' in r]
n = len(rows)


def from_answer_tag(t):
    m = re.search(r'<answer>(.*?)</answer>', str(t or ''), re.DOTALL)
    if not m:
        return None, False
    s = m.group(1).strip().upper()
    mm = re.search(r'\b([ABCD])\b', s)
    return (mm.group(1) if mm else None), True


def single_letter(t):
    s = str(t or '').strip().upper()
    m = re.match(r'^\(?([ABCD])\)?[\.\)]?\s*$', s)
    if m:
        return m.group(1), True
    mm = re.search(r'\b([ABCD])\b', s)          # 宽松兜底：文中出现的字母
    return (mm.group(1) if mm else None), False


print('样本 %d 题（HR-4K, cycle_category=0）\n' % n)
print('%-4s %-26s %10s %10s %10s' % ('条件', '说明', '格式服从', '可抽取', '准确率'))
for cond, desc, fn in [
    ('S1', '官方提示词 / 仅全图', from_answer_tag),
    ('S3', 'ECP提示词 / 全图+裁剪块', single_letter),
    ('S4', '官方提示词 / 全图+裁剪块', from_answer_tag),
]:
    got = ok = cor = 0
    for r in rows:
        letter, formatted = fn(r.get(cond))
        ok += 1 if formatted else 0
        if letter:
            got += 1
            cor += 1 if letter == r['answer'] else 0
    print('%-4s %-26s %9.0f%% %9.0f%% %9.0f%% (%d/%d)'
          % (cond, desc, 100.0 * ok / n, 100.0 * got / n, 100.0 * cor / n, cor, n))

# S2 定位可用率
u = sum(1 for r in rows if (lambda p: p is not None and 0 <= p[0] <= 1 and 0 <= p[1] <= 1)
        (parse_point(r.get('S2'), allow_bbox=True)))
print('\nS2  ECP提示词做定位            可用坐标 %.0f%% (%d/%d)' % (100.0 * u / n, u, n))

# 逐题对照：S4 相对 S1 的翻转（裁剪块是否帮忙）
def acc_pairs(ca, cb, fa, fb):
    f = t = 0
    for r in rows:
        a, _ = fa(r.get(ca))
        b, _ = fb(r.get(cb))
        if a and b:
            if a != r['answer'] and b == r['answer']:
                t += 1
            elif a == r['answer'] and b != r['answer']:
                f += 1
    return t, f

t, f = acc_pairs('S1', 'S4', from_answer_tag, from_answer_tag)
print('S1 -> S4（加裁剪块）: 错→对 %d, 对→错 %d' % (t, f))
t, f = acc_pairs('S4', 'S3', from_answer_tag, single_letter)
print('S4 -> S3（换ECP提示词）: 错→对 %d, 对→错 %d' % (t, f))
