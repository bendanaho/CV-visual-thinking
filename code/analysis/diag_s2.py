# -*- coding: utf-8 -*-
"""为什么同样的裁剪块，Qwen2-VL 涨 10 分而 Qwen2.5-VL 不涨？

对四组 (模型 × 基准) 做同样的度量：
  1. 单阶段→ECP 的逐题翻转（错→对 / 对→错），按 FSP/FCP 拆开
  2. 两阶段与单阶段答案完全相同的比例（若极高，说明模型忽略了裁剪块）
  3. 裁剪框几何与二次降采样比例（排除输入侧差异）
"""
import json
from collections import Counter

SETS = {
    'Qwen2-VL   4K': ('/root/autodl-tmp/experiments/ecp_repro/hr4K_s2_r%d.jsonl',
                      '/root/autodl-tmp/experiments/ecp_repro/hr4K_single_r%d.jsonl'),
    'Qwen2-VL   8K': ('/root/autodl-tmp/experiments/ecp_repro/hr8K_s2_r%d.jsonl',
                      '/root/autodl-tmp/experiments/ecp_repro/hr8K_single_r%d.jsonl'),
    'Qwen2.5-VL 4K': ('/root/autodl-tmp/experiments/ecp/hr4K_s2_r%d.jsonl',
                      '/root/autodl-tmp/experiments/ecp/hr4K_single_r%d.jsonl'),
    'Qwen2.5-VL 8K': ('/root/autodl-tmp/experiments/ecp/hr8K_s2_r%d.jsonl',
                      '/root/autodl-tmp/experiments/ecp/hr8K_single_r%d.jsonl'),
}
CROP_BUDGET = 1280 * 28 * 28


def load(pat):
    d = {}
    for r in (0, 1):
        try:
            for line in open(pat % r):
                if line.strip():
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


for tag, (p2, p1) in SETS.items():
    S, G = load(p2), load(p1)
    ks = sorted(set(S) & set(G))
    if not ks:
        print('%s: 缺数据' % tag)
        continue
    same = flip = Counter()
    stat, cat_stat = Counter(), {}
    identical = 0
    for i in ks:
        gt = str(S[i]['answer']).strip().upper()
        a2, a1 = letter(S[i].get('output')), letter(G[i].get('output'))
        if a2 == a1:
            identical += 1
        k = ('对' if a1 == gt else '错') + '→' + ('对' if a2 == gt else '错')
        stat[k] += 1
        cat_stat.setdefault(S[i]['category'], Counter())[k] += 1
    n = len(ks)
    print('===== %s  n=%d' % (tag, n))
    print('  两阶段与单阶段答案相同: %d (%.1f%%)' % (identical, 100.0 * identical / n))
    print('  错→对 %d | 对→错 %d | 净 %+.2f 分'
          % (stat['错→对'], stat['对→错'], 100.0 * (stat['错→对'] - stat['对→错']) / n))
    for c in sorted(cat_stat):
        cc = cat_stat[c]
        m = sum(cc.values())
        print('    [%s] 错→对 %d, 对→错 %d, 净 %+.2f' % (c, cc['错→对'], cc['对→错'],
                                                    100.0 * (cc['错→对'] - cc['对→错']) / m))
    boxes = [(r['box'][2] - r['box'][0], r['box'][3] - r['box'][1]) for r in S.values() if r.get('box')]
    if boxes:
        down = sum(1 for w, h in boxes if w * h > CROP_BUDGET)
        sc = [min(1.0, (CROP_BUDGET / (w * h)) ** 0.5) for w, h in boxes]
        print('  裁剪框 top2 %s | 被二次降采样 %.0f%% | 平均线性缩放 %.3f'
              % (Counter(boxes).most_common(2), 100.0 * down / len(boxes), sum(sc) / len(sc)))
