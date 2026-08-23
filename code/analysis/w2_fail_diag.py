# -*- coding: utf-8 -*-
"""W2 的定位失败题诊断：失败在哪一步、属于哪一类、对分数拖累多少。

只读已有的 jsonl，不需要 GPU。
失败判据与 ecp_stage1.parse_point 完全一致（取最后一个括号内的 2 或 4 个数）。
"""
import json
import re
from collections import Counter

S1 = '/root/autodl-tmp/experiments/ecp_fix/hr4K_s1_fixed.jsonl'   # W2fix 用的定位结果
W2 = '/root/autodl-tmp/experiments/tree_w/W2fix_r%d.jsonl'
W3 = '/root/autodl-tmp/experiments/tree_w/W3_r%d.jsonl'


def load_sharded(pat):
    d = {}
    for r in (0, 1):
        for line in open(pat % r):
            line = line.strip()
            if line:
                j = json.loads(line)
                d[j['index']] = j
    return d


def load_flat(p):
    d = {}
    for line in open(p):
        line = line.strip()
        if line:
            j = json.loads(line)
            d[j['index']] = j
    return d


def letter(x):
    s = str(x or '').strip().upper()
    if not s or s[0] not in 'ABCD':
        return ''
    return s[0] if len(s) == 1 or not s[1].isalpha() else ''


def classify(text):
    """复刻 parse_point 的失败分支，判定属于哪一类。"""
    t = str(text or '')
    if not t.strip():
        return 'E 空输出'
    groups = re.findall(r'\((.*?)\)', t)
    if not groups:
        return 'A 通篇无括号'
    last = groups[-1]
    parts = last.split(',')
    try:
        nums = [float(n.replace('x', '').replace('y', '')) for n in parts]
    except ValueError:
        return 'B 末括号内非数字'
    if len(nums) not in (2, 4):
        return 'C 末括号数字个数=%d' % len(nums)
    return 'OK(不该失败)'


s1 = load_flat(S1)
w2, w3 = load_sharded(W2), load_sharded(W3)
ks = sorted(set(w2) & set(w3))
fail = [i for i in ks if w2[i].get('stage1_output') is None]

print('=' * 72)
print('W2 定位失败 %d 题 / 共 %d 题 (%.2f%%)' % (len(fail), len(ks), 100.0 * len(fail) / len(ks)))
print('=' * 72)

cnt = Counter()
for i in fail:
    raw = (s1.get(i) or {}).get('raw')
    k = classify(raw)
    cnt[k] += 1

print('\n【失败类型分布】')
for k, v in cnt.most_common():
    print('  %-22s %d 题' % (k, v))

print('\n【逐题原始输出】(截断到 200 字符)')
for i in fail:
    r = s1.get(i) or {}
    raw = str(r.get('raw') or '').replace('\n', ' \n ')
    print('  --- index=%s | %s | %s' % (i, w2[i].get('category'), classify(r.get('raw'))))
    print('      raw: %s' % (raw[:200] if raw else '(无 raw 字段/空)'))
    print('      W2 output=%r  W3 output=%r  gt=%s'
          % (str(w2[i].get('output'))[:40], str(w3[i].get('output'))[:40],
             str(w2[i]['answer']).strip().upper()))

print('\n【这 12 题在 W3 中的表现】')
ok3 = sum(1 for i in fail if letter(w3[i].get('output')) == str(w3[i]['answer']).strip().upper())
print('  W3 答对 %d / %d = %.1f%%（W2 中一律判 0）' % (ok3, len(fail), 100.0 * ok3 / max(1, len(fail))))

rest = [i for i in ks if i not in set(fail)]
acc2 = sum(1 for i in rest if letter(w2[i].get('output')) == str(w2[i]['answer']).strip().upper()) / len(rest)
acc3 = sum(1 for i in rest if letter(w3[i].get('output')) == str(w3[i]['answer']).strip().upper()) / len(rest)
print('\n【剔除这 12 题后的配对比较】')
print('  W2 在其余 %d 题正确率 %.2f%%' % (len(rest), 100.0 * acc2))
print('  W3 在其余 %d 题正确率 %.2f%%' % (len(rest), 100.0 * acc3))
print('  差值 %+.2f 分（正=W3 更好）' % (100.0 * (acc3 - acc2)))

same = win3 = win2 = 0
for i in rest:
    gt = str(w2[i]['answer']).strip().upper()
    a, b = letter(w2[i].get('output')), letter(w3[i].get('output'))
    if a == b:
        same += 1
    elif b == gt:
        win3 += 1
    elif a == gt:
        win2 += 1
print('  配对翻转：相同 %d | W3 胜 %d | W2 胜 %d | 净 %+d 题' % (same, win3, win2, win3 - win2))

print('\n【反事实：若 W2 加"定位失败退化为单阶段"兜底】')
print('  上界（按 W2 自身正确率 %.1f%% 估计）：回收 %.1f 题 = %+.2f 分 -> W2 约 %.2f'
      % (100 * acc2, len(fail) * acc2, 100.0 * len(fail) * acc2 / len(ks),
         100.0 * (acc2 * len(rest) + acc2 * len(fail)) / len(ks)))
print('  注：真实兜底分数需实跑（这 12 题只用全图作答），此处仅为估计。')
print('DIAG_DONE')
