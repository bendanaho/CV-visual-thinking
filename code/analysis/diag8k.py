# -*- coding: utf-8 -*-
"""查 HR-8K ECP 复现值高于论文 4.95 分的原因。

对 4K / 8K 两组做同样的度量，逐项对比：
  1. 原图尺寸与裁剪框尺寸分布
  2. 裁剪块送入模型前是否被 max_pixels 二次降采样，缩放比是多少
  3. 第二阶段相对第一阶段（单阶段）的逐题翻转情况：救回 / 带偏 / 不变
  4. FSP / FCP 分别的翻转情况
不加载模型，纯读 jsonl，无卡模式可跑。
"""
import json
from collections import Counter

R = '/root/autodl-tmp/experiments/ecp_repro'
CROP_BUDGET = 1280 * 28 * 28          # stage2 给裁剪块的 max_pixels
FULL_BUDGET = 960 * 28 * 28           # 全图预算


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def by_index(rows):
    return {r['index']: r for r in rows}


def letter(x):
    s = str(x or '').strip().upper()
    if not s or s[0] not in 'ABCD':
        return ''
    return s[0] if len(s) == 1 or not s[1].isalpha() else ''


for b in ['4K', '8K']:
    print('=' * 60)
    print('HR-%s' % b)
    s2 = load('%s/hr%s_s2_r0.jsonl' % (R, b)) + load('%s/hr%s_s2_r1.jsonl' % (R, b))
    sg = load('%s/hr%s_single_r0.jsonl' % (R, b)) + load('%s/hr%s_single_r1.jsonl' % (R, b))

    # 1) 尺寸
    imgs = Counter(tuple(r['image_size']) for r in s2 if r.get('image_size'))
    print(' 原图尺寸 top3:', imgs.most_common(3))
    crops = [(r['box'][2] - r['box'][0], r['box'][3] - r['box'][1]) for r in s2 if r.get('box')]
    print(' 裁剪框 top3:', Counter(crops).most_common(3))

    # 2) 二次降采样
    scales = []
    for cw, ch in crops:
        px = cw * ch
        scales.append(1.0 if px <= CROP_BUDGET else (CROP_BUDGET / px) ** 0.5)
    n_down = sum(1 for s in scales if s < 0.999)
    avg = sum(scales) / len(scales) if scales else 0
    print(' 裁剪块被二次降采样: %d/%d (%.0f%%)，平均线性缩放 %.3f'
          % (n_down, len(scales), 100.0 * n_down / max(1, len(scales)), avg))
    fullpx = [w * h for (w, h), c in imgs.items() for _ in range(c)]
    fs = [(FULL_BUDGET / p) ** 0.5 for p in fullpx]
    print(' 全图线性缩放 平均 %.4f（即全图信息保留比例）' % (sum(fs) / len(fs)))

    # 3) 逐题翻转
    S, G = by_index(s2), by_index(sg)
    stat = Counter()
    cat_stat = {}
    for i, r in S.items():
        g = G.get(i)
        if g is None:
            continue
        gt = str(r['answer']).strip().upper()
        a2, a1 = letter(r.get('output')), letter(g.get('output'))
        k = ('对' if a1 == gt else '错') + '→' + ('对' if a2 == gt else '错')
        stat[k] += 1
        cat_stat.setdefault(r['category'], Counter())[k] += 1
    tot = sum(stat.values())
    print(' 单阶段→ECP 翻转 (n=%d):' % tot)
    for k in ['错→对', '对→错', '对→对', '错→错']:
        print('   %s %4d (%.1f%%)' % (k, stat[k], 100.0 * stat[k] / tot))
    print('   净收益 %+d 题 = %+.2f 分' % (stat['错→对'] - stat['对→错'],
                                        100.0 * (stat['错→对'] - stat['对→错']) / tot))
    for c, cc in sorted(cat_stat.items()):
        n = sum(cc.values())
        print('   [%s] 错→对 %d, 对→错 %d, 净 %+.2f 分'
              % (c, cc['错→对'], cc['对→错'],
                 100.0 * (cc['错→对'] - cc['对→错']) / n))
