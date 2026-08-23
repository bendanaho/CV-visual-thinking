# -*- coding: utf-8 -*-
"""汇总 TreeVGR smoke test 的三项指标。

格式服从率：输出能否被该条件对应的解析器接受
  S1/S4（官方提示词）-> 含成对的 <answer>...</answer>
  S2（ECP stage1）   -> 括号内恰为 2 个数
  S3（ECP stage2）   -> 输出为单个字母 A-D
可抽取率：无论格式如何，能否唯一确定一个选项
准确率：50 题中答对几道（以可抽取的答案为准，抽不出记错）
"""
import json
import re

OUT = '/root/autodl-tmp/experiments/tree_smoke'
recs = {}
for tag in ('a', 'b'):
    for r in json.load(open('%s/smoke_%s.json' % (OUT, tag))):
        recs.setdefault(r['index'], {}).update(r)
rows = list(recs.values())
print('样本数 %d' % len(rows))


def paren_nums(t):
    m = re.findall(r'\((.*?)\)', str(t))
    if not m:
        return -1
    try:
        return len([float(x.replace('x', '').replace('y', '')) for x in m[-1].split(',')])
    except Exception:
        return -1


def extract_letter(t):
    s = str(t or '')
    m = re.search(r'<answer>(.*?)</answer>', s, re.DOTALL)
    if m:
        s = m.group(1)
    s = s.strip().upper()
    m = re.search(r'\b([ABCD])\b', s)
    return m.group(1) if m else ''


def fmt_ok(cond, t):
    s = str(t or '')
    if s.startswith('ERROR') or not s:
        return False
    if cond in ('S1', 'S4'):
        return bool(re.search(r'<answer>.*?</answer>', s, re.DOTALL))
    if cond == 'S2':
        return paren_nums(s) == 2
    if cond == 'S3':
        return bool(re.fullmatch(r'[ABCD]', s.strip().upper()))
    return False


print('%-4s %10s %10s %10s   %s' % ('条件', '格式服从', '可抽取', '准确率', '备注'))
for cond in ('S1', 'S2', 'S3', 'S4'):
    vals = [r.get(cond) for r in rows]
    have = [v for v in vals if v is not None]
    n = len(have)
    if n == 0:
        print('%-4s  (无数据)' % cond)
        continue
    fmt = sum(1 for v in have if fmt_ok(cond, v))
    if cond == 'S2':
        nb = sum(1 for v in have if paren_nums(v) == 4)
        note = 'bbox(4数) %d/%d = %.0f%%' % (nb, n, 100.0 * nb / n)
        ext = acc = None
    else:
        ext = sum(1 for v in have if extract_letter(v))
        note = ''
    print('%-4s %9.0f%% %10s %10s   %s'
          % (cond, 100.0 * fmt / n,
             '%.0f%%' % (100.0 * ext / n) if ext is not None else '-',
             '-', note))

# 准确率单独算（需要按行取 answer）
print()
for cond in ('S1', 'S3', 'S4'):
    ok = tot = ext = 0
    for r in rows:
        v = r.get(cond)
        if v is None:
            continue
        tot += 1
        x = extract_letter(v)
        if x:
            ext += 1
            if x == r['answer']:
                ok += 1
    if tot:
        print('%s: 可抽取 %d/%d (%.0f%%) | 准确 %d/%d = %.1f%%'
              % (cond, ext, tot, 100.0 * ext / tot, ok, tot, 100.0 * ok / tot))

print()
print('--- S2 输出样例 ---')
for r in rows[:6]:
    print('  ', repr(str(r.get('S2'))[:100]))
print('--- S4 输出尾部样例 ---')
for r in rows[:3]:
    print('  ', repr(str(r.get('S4'))[-120:]))
