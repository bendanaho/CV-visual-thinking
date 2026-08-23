# -*- coding: utf-8 -*-
"""固定窗口 vs 比例窗口：按图像形状分桶，检验预注册的三条预测。

预测 1：4K 方形图（1008 vs 1024，面积差 3%）几乎无变化
预测 2：4K 非方形图（窗口面积翻倍）有明显变化
预测 3：8K 变化最大（窗口面积降到 43%，但不再触发二次降采样）
"""
import json

PAIRS = {
    '4K': ('/root/autodl-tmp/experiments/ecp_fix/hr4K_s2fix_r%d.jsonl',
           '/root/autodl-tmp/experiments/ecp_fixwin/hr4K_win1024_r%d.jsonl'),
    '8K': ('/root/autodl-tmp/experiments/ecp_fix/hr8K_s2fix_r%d.jsonl',
           '/root/autodl-tmp/experiments/ecp_fixwin/hr8K_win1024_r%d.jsonl'),
}
CROP_BUDGET = 1280 * 28 * 28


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


for tag, (p_ratio, p_win) in PAIRS.items():
    A, B = load(p_ratio), load(p_win)
    common = sorted(set(A) & set(B))
    size = {i: tuple(A[i]['image_size']) for i in common if A[i].get('image_size')}
    sq = [i for i in size if 0.98 <= size[i][0] / size[i][1] <= 1.02]
    ns = [i for i in size if i not in sq]
    print('=' * 68)
    print('HR-%s   共同样本 %d（方形 %d / 非方形 %d）' % (tag, len(common), len(sq), len(ns)))

    # 窗口几何对比
    def geo(rows, idxs, name):
        ar = []
        down = 0
        for i in idxs:
            b = rows[i].get('box')
            if not b:
                continue
            w, h = b[2] - b[0], b[3] - b[1]
            ar.append(w * h)
            if w * h > CROP_BUDGET:
                down += 1
        if ar:
            print('    %-8s 窗口面积均值 %.2fM | 触发二次降采样 %.0f%%'
                  % (name, sum(ar) / len(ar) / 1e6, 100.0 * down / len(ar)))

    for label, idxs in (('全部', common), ('方形', sq), ('非方形', ns)):
        if not idxs:
            continue
        a, na = acc(A, idxs)
        b, nb = acc(B, idxs)
        print('  [%s] n=%d  比例窗口 %.2f%%  ->  固定窗口 %.2f%%   差 %+.2f'
              % (label, na, a, b, b - a))
    print('  窗口几何：')
    geo(A, common, '比例')
    geo(B, common, '固定')
