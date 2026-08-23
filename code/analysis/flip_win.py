# -*- coding: utf-8 -*-
"""比例窗口 vs 固定窗口：逐题翻转分析。

判据：系统性劣化 -> 翻转明显偏向一边；混沌不稳定 -> 两个方向接近。
同时按"窗口是否触发二次降采样"分组，检验阈值效应是否真的存在。
"""
import json

CROP_BUDGET = 1280 * 28 * 28
PAIRS = {
    '4K': ('/root/autodl-tmp/experiments/ecp_fix/hr4K_s2fix_r%d.jsonl',
           '/root/autodl-tmp/experiments/ecp_fixwin/hr4K_win1024_r%d.jsonl'),
    '8K': ('/root/autodl-tmp/experiments/ecp_fix/hr8K_s2fix_r%d.jsonl',
           '/root/autodl-tmp/experiments/ecp_fixwin/hr8K_win1024_r%d.jsonl'),
}


def load(pat):
    d = {}
    for r in (0, 1):
        try:
            for line in open(pat % r):
                line = line.strip()
                if line:
                    j = json.loads(line)
                    d[j['index']] = j
        except FileNotFoundError:
            pass
    return d


def letter(x):
    s = str(x or '').strip().upper()
    if not s or s[0] not in 'ABCD':
        return ''
    return s[0] if len(s) == 1 or not s[1].isalpha() else ''


def area(r):
    b = r.get('box')
    return (b[2] - b[0]) * (b[3] - b[1]) if b else None


for tag, (pa, pb) in PAIRS.items():
    A, B = load(pa), load(pb)
    ks = sorted(set(A) & set(B))
    same = win = lose = 0
    both_lossless = []
    for i in ks:
        gt = str(A[i]['answer']).strip().upper()
        a, b = letter(A[i].get('output')), letter(B[i].get('output'))
        if a == b:
            same += 1
        elif b == gt:
            win += 1
        elif a == gt:
            lose += 1
        aa, ab = area(A[i]), area(B[i])
        if aa and ab and aa <= CROP_BUDGET and ab <= CROP_BUDGET:
            both_lossless.append(i)
    n = len(ks)
    print('=' * 60)
    print('HR-%s  n=%d' % (tag, n))
    print('  答案相同 %d (%.1f%%) | 固定窗口答对而比例答错 %d | 反之 %d | 净 %+d 题 = %+.2f 分'
          % (same, 100.0 * same / n, win, lose, win - lose, 100.0 * (win - lose) / n))
    print('  换答案的题共 %d (%.1f%%)，其中固定窗口占优 %.1f%%'
          % (n - same, 100.0 * (n - same) / n,
             100.0 * win / max(1, (n - same))))
    print('  两种窗口都未触发降采样的题: %d' % len(both_lossless))
    if both_lossless:
        w2 = sum(1 for i in both_lossless
                 if letter(B[i].get('output')) == str(A[i]['answer']).strip().upper()
                 and letter(A[i].get('output')) != str(A[i]['answer']).strip().upper())
        l2 = sum(1 for i in both_lossless
                 if letter(A[i].get('output')) == str(A[i]['answer']).strip().upper()
                 and letter(B[i].get('output')) != str(A[i]['answer']).strip().upper())
        print('    这批题上：固定占优 %d / 比例占优 %d （若阈值效应为真，这批应无差异）' % (w2, l2))
