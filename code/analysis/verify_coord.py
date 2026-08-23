# -*- coding: utf-8 -*-
"""检验假设 H：Qwen2.5 在 ECP stage1 下输出的是 smart_resize 后图像的绝对像素坐标，
而框架按 /1000 解析，导致系统性坐标错位。

三个检验（互相独立，第 3 个最硬）：
  T1 分布封顶：若为绝对坐标，y 的取值上界应 ≈ resized_h，除以 1000 后被"封顶"。
              对照组用 Qwen2-VL（其训练约定就是 0~1000），应无此现象。
  T2 修正后一致性：按 resized 尺寸重新归一化后，与 Qwen2-VL 的定位点是否更接近。
              （Qwen2-VL 只是参照，不是真值，故此条为辅证。）
  T3 宽高比分桶准确率：假设 H 预测"图越偏离方形、y 误差越大、ECP 越失效"。
              直接用答对与否检验，不依赖任何参照模型 —— 最硬的一条。
"""
import json
import re
import statistics as st

import pandas as pd
from qwen_vl_utils.vision_process import smart_resize

MINP, MAXP = 28 * 28 * 256, 28 * 28 * 960
SETS = {
    '4K': dict(tsv='/root/autodl-tmp/LMUData/HRBench4K.tsv',
               q25='/root/autodl-tmp/experiments/ecp/hr4K_s1.jsonl',
               q2='/root/autodl-tmp/experiments/ecp_repro/hr4K_s1.jsonl',
               s2='/root/autodl-tmp/experiments/ecp/hr4K_s2_r%d.jsonl'),
    '8K': dict(tsv='/root/autodl-tmp/LMUData/HRBench8K.tsv',
               q25='/root/autodl-tmp/experiments/ecp/hr8K_s1.jsonl',
               q2='/root/autodl-tmp/experiments/ecp_repro/hr8K_s1.jsonl',
               s2='/root/autodl-tmp/experiments/ecp/hr8K_s2_r%d.jsonl'),
}


def load_jsonl(p):
    d = {}
    for line in open(p):
        line = line.strip()
        if line:
            try:
                r = json.loads(line)
                d[r['index']] = r
            except Exception:
                pass
    return d


def raw_nums(text):
    """从 stage1 原始输出里取最后一个括号里的数字（与 parse_point 同一逻辑）。"""
    m = re.findall(r'\((.*?)\)', str(text or ''))
    if not m:
        return None
    try:
        v = [float(x.replace('x', '').replace('y', '')) for x in m[-1].split(',')]
    except ValueError:
        return None
    if len(v) == 4:
        return [(v[0] + v[2]) / 2, (v[1] + v[3]) / 2]
    return v if len(v) == 2 else None


def letter(x):
    s = str(x or '').strip().upper()
    if not s or s[0] not in 'ABCD':
        return ''
    return s[0] if len(s) == 1 or not s[1].isalpha() else ''


for tag, cfg in SETS.items():
    print('=' * 66)
    print('HR-%s' % tag)
    meta = pd.read_csv(cfg['tsv'], sep='\t', usecols=['index'])
    q25, q2 = load_jsonl(cfg['q25']), load_jsonl(cfg['q2'])
    s2 = {}
    for r in (0, 1):
        s2.update(load_jsonl(cfg['s2'] % r))

    # 图像尺寸从 stage2 记录里取（那里存了 image_size），避免重解码大 TSV
    size = {i: tuple(v['image_size']) for i, v in s2.items() if v.get('image_size')}
    print('  有尺寸记录的题: %d' % len(size))
    ars = [w / h for (w, h) in size.values()]
    print('  宽高比: 中位 %.3f | 均值 %.3f | 方形(0.98~1.02)占比 %.1f%%'
          % (st.median(ars), sum(ars) / len(ars),
             100.0 * sum(1 for a in ars if 0.98 <= a <= 1.02) / len(ars)))

    rs = {}
    for i, (w, h) in size.items():
        rh, rw = smart_resize(h, w, factor=28, min_pixels=MINP, max_pixels=MAXP)
        rs[i] = (rw, rh)
    ex = list(rs.items())[0]
    print('  smart_resize 示例: 原图 %s -> %s' % (size[ex[0]], ex[1]))

    # ---- T1 分布封顶 ----
    def ydist(src, name):
        ys = []
        for i, r in src.items():
            v = raw_nums(r.get('raw'))
            if v and i in rs:
                ys.append(v[1] / 1000.0)
        if not ys:
            return
        print('    %-10s n=%d | y>0.65 占 %.1f%% | y 的 95 分位 %.3f | 原始 y 最大 %.0f'
              % (name, len(ys), 100.0 * sum(1 for y in ys if y > .65) / len(ys),
                 sorted(ys)[int(len(ys) * .95)], max(ys) * 1000))
    print('  [T1] 按 /1000 解析后的 y 分布：')
    ydist(q25, 'Qwen2.5')
    ydist(q2, 'Qwen2-VL')
    print('       参考：resized_h 中位 = %d（若为绝对坐标，y/1000 应封顶在 %.2f）'
          % (st.median([h for _, h in rs.values()]),
             st.median([h for _, h in rs.values()]) / 1000.0))

    # ---- T2 修正后与 Qwen2-VL 的一致性 ----
    d_old, d_new = [], []
    for i in rs:
        a, b = q25.get(i), q2.get(i)
        if not a or not b:
            continue
        va, vb = raw_nums(a.get('raw')), raw_nums(b.get('raw'))
        if not va or not vb:
            continue
        rw, rh = rs[i]
        old = (va[0] / 1000.0, va[1] / 1000.0)
        new = (va[0] / rw, va[1] / rh)
        ref = (vb[0] / 1000.0, vb[1] / 1000.0)
        f = lambda p, q: ((min(max(p[0], 0), 1) - min(max(q[0], 0), 1)) ** 2 +
                          (min(max(p[1], 0), 1) - min(max(q[1], 0), 1)) ** 2) ** 0.5
        d_old.append(f(old, ref))
        d_new.append(f(new, ref))
    if d_old:
        better = sum(1 for a, b in zip(d_old, d_new) if b < a)
        print('  [T2] 与 Qwen2-VL 点的距离（n=%d）: 现行 中位 %.3f -> 修正后 中位 %.3f | 改善样本 %.1f%%'
              % (len(d_old), st.median(d_old), st.median(d_new), 100.0 * better / len(d_old)))

    # ---- T3 宽高比分桶的 ECP 准确率 ----
    print('  [T3] 按宽高比分桶的 ECP 准确率（不依赖任何参照模型）：')
    buckets = {'方形 0.98~1.02': [], '偏离 <1.2': [], '偏离 >=1.2': []}
    for i, r in s2.items():
        if i not in size:
            continue
        w, h = size[i]
        a = max(w / h, h / w)
        k = '方形 0.98~1.02' if a <= 1.02 else ('偏离 <1.2' if a < 1.2 else '偏离 >=1.2')
        buckets[k].append(1 if letter(r.get('output')) == str(r['answer']).strip().upper() else 0)
    for k, v in buckets.items():
        if v:
            print('       %-14s n=%4d  准确率 %.1f%%' % (k, len(v), 100.0 * sum(v) / len(v)))
