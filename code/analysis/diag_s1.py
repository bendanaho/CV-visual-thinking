# -*- coding: utf-8 -*-
"""对比 Qwen2.5-VL 与 Qwen2-VL 的 ECP 第一阶段定位质量。

重点检验：Qwen2.5-VL 是否输出绝对像素坐标而非提示词要求的 0~1000 归一化。
若是，parse_point 的 x/1000 会得到 >1 的值，裁剪框被钳到图像边角，
第二阶段拿到的是错误区域 —— 这会造成 8K 上的大幅掉分。
"""
import json
from collections import Counter

RUNS = {
    'Qwen2.5-VL 4K': '/root/autodl-tmp/experiments/ecp/hr4K_s1.jsonl',
    'Qwen2.5-VL 8K': '/root/autodl-tmp/experiments/ecp/hr8K_s1.jsonl',
    'Qwen2-VL   4K': '/root/autodl-tmp/experiments/ecp_repro/hr4K_s1.jsonl',
    'Qwen2-VL   8K': '/root/autodl-tmp/experiments/ecp_repro/hr8K_s1.jsonl',
}

for tag, path in RUNS.items():
    try:
        rows = [json.loads(l) for l in open(path) if l.strip()]
    except FileNotFoundError:
        print('%s: 文件不存在 %s' % (tag, path))
        continue
    pts = [r['stage1_output'] for r in rows]
    ok = [p for p in pts if p is not None]
    oob = [p for p in ok if not (0 <= p[0] <= 1 and 0 <= p[1] <= 1)]
    print('===== %s  n=%d' % (tag, len(rows)))
    print('  解析失败 %d | 解析成功 %d | 其中越界(>1) %d (%.1f%%)'
          % (len(pts) - len(ok), len(ok), len(oob), 100.0 * len(oob) / max(1, len(ok))))
    if oob:
        print('  越界样例:', [[round(v, 2) for v in p] for p in oob[:5]])
    # 原始文本里出现的数值量级
    mags = Counter()
    for r in rows[:400]:
        raw = str(r.get('raw', ''))
        import re
        nums = [float(x) for x in re.findall(r'\d+(?:\.\d+)?', raw)[:4]]
        if nums:
            m = max(nums)
            mags['<=1' if m <= 1 else '<=1000' if m <= 1000 else '>1000'] += 1
    print('  raw 中最大数值量级分布(前400条):', dict(mags))
    # 落点分布：看是否集中在边角
    if ok:
        xs = [min(max(p[0], 0), 1) for p in ok]
        ys = [min(max(p[1], 0), 1) for p in ok]
        print('  钳位后落点 x 均值 %.3f 中位 %.3f | y 均值 %.3f 中位 %.3f'
              % (sum(xs) / len(xs), sorted(xs)[len(xs) // 2],
                 sum(ys) / len(ys), sorted(ys)[len(ys) // 2]))
        corner = sum(1 for x, y in zip(xs, ys) if x >= 0.95 or y >= 0.95 or x <= 0.05 or y <= 0.05)
        print('  落在图像最外 5%% 边缘的比例: %.1f%%' % (100.0 * corner / len(ok)))
