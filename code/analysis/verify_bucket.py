# -*- coding: utf-8 -*-
"""T3 的对照检验：宽高比分桶的落差，究竟来自坐标错位还是图片本身更难？

对每个基准，在同一套分桶上比较三条线：
  A 单阶段（不使用任何坐标）      —— 若它也有落差，说明是图片难度差异
  B ECP + Qwen2.5 坐标（疑似错位） —— 假设 H 预测落差最大
  C ECP + Qwen2-VL 坐标（合规 0~1000）—— 若落差明显更小，坐实假设 H

判据：落差(B) 明显大于 落差(A) 且 大于 落差(C) → 坐标错位成立；
      三者落差接近 → 是图片难度，T3 作废。
"""
import json

BENCH = {
    '4K': dict(
        single='/root/autodl-tmp/experiments/ecp/hr4K_single_r%d.jsonl',
        ecp_q25='/root/autodl-tmp/experiments/ecp/hr4K_s2_r%d.jsonl',
        ecp_q2='/root/autodl-tmp/experiments/ecp_repro/hr4K_s2_r%d.jsonl',
        single_q2='/root/autodl-tmp/experiments/ecp_repro/hr4K_single_r%d.jsonl'),
    '8K': dict(
        single='/root/autodl-tmp/experiments/ecp/hr8K_single_r%d.jsonl',
        ecp_q25='/root/autodl-tmp/experiments/ecp/hr8K_s2_r%d.jsonl',
        ecp_q2='/root/autodl-tmp/experiments/ecp_repro/hr8K_s2_r%d.jsonl',
        single_q2='/root/autodl-tmp/experiments/ecp_repro/hr8K_single_r%d.jsonl'),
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


def acc(rows, idxs):
    v = [1 if letter(rows[i].get('output')) == str(rows[i]['answer']).strip().upper() else 0
         for i in idxs if i in rows]
    return (100.0 * sum(v) / len(v), len(v)) if v else (float('nan'), 0)


for tag, cfg in BENCH.items():
    print('=' * 70)
    print('HR-%s' % tag)
    ecp_q25 = load(cfg['ecp_q25'])
    size = {i: tuple(v['image_size']) for i, v in ecp_q25.items() if v.get('image_size')}
    sq = [i for i, (w, h) in size.items() if 0.98 <= w / h <= 1.02]
    ns = [i for i, (w, h) in size.items() if not (0.98 <= w / h <= 1.02)]
    print('  方形 %d 题 | 非方形 %d 题' % (len(sq), len(ns)))
    if not sq or not ns:
        print('  某一桶样本过少，跳过')
        continue

    lines = [
        ('A 单阶段(Qwen2.5, 无坐标)', load(cfg['single'])),
        ('B ECP(Qwen2.5 坐标)', ecp_q25),
        ('C ECP(Qwen2-VL 坐标)', load(cfg['ecp_q2'])),
        ('D 单阶段(Qwen2-VL, 无坐标)', load(cfg['single_q2'])),
    ]
    print('  %-26s %10s %10s %10s' % ('', '方形', '非方形', '落差'))
    for name, rows in lines:
        if not rows:
            print('  %-26s   （无数据）' % name)
            continue
        a, na = acc(rows, sq)
        b, nb = acc(rows, ns)
        print('  %-26s %8.1f%% %8.1f%% %+9.1f  (n=%d/%d)' % (name, a, b, b - a, na, nb))
