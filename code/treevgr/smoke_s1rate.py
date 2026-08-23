# -*- coding: utf-8 -*-
"""量化 TreeVGR 做 stage1 定位时，两种提示词的真实可用率。

方案甲：ECP stage1 提示词（S2）—— 用项目里真实的 parse_point 解析
方案乙：官方提示词（S1）—— 从 <box>[x1,y1,x2,y2]</box> 取中心

"可用"= 能得到一个落在图像范围内的代表坐标；否则第二阶段无图可裁、判 0。
"""
import json
import re
import sys

sys.path.insert(0, '/root/autodl-tmp/ECP')
from ecp_stage1 import parse_point   # 项目里真实使用的解析器

OUT = '/root/autodl-tmp/experiments/tree_smoke'
recs = {}
for tag in ('a', 'b'):
    for r in json.load(open('%s/smoke_%s.json' % (OUT, tag))):
        recs.setdefault(r['index'], {}).update(r)
rows = list(recs.values())


def box_center(text):
    """官方提示词路径：取第一个 <box>[x1,y1,x2,y2]</box> 的中心，归一化到 0~1。"""
    m = re.findall(r'<box>\s*\[([0-9,\s]+)\]\s*</box>', str(text or ''))
    if not m:
        return None
    try:
        v = [float(x) for x in m[0].split(',')]
    except ValueError:
        return None
    if len(v) != 4:
        return None
    x, y = (v[0] + v[2]) / 2, (v[1] + v[3]) / 2
    # TreeVGR 的 <box> 用的是输入图像的绝对像素坐标，需要按图缩放；
    # 这里只判断"能否取到框"，故仅做范围合法性检查。
    return [x, y] if x >= 0 and y >= 0 else None


def usable(p):
    return p is not None and 0 <= p[0] <= 1 and 0 <= p[1] <= 1


n = len(rows)
a_raw = [r.get('S2') for r in rows]
a_pt = [parse_point(t, allow_bbox=True) for t in a_raw]
a_strict = [parse_point(t, allow_bbox=False) for t in a_raw]

b_raw = [r.get('S1') for r in rows]
b_box = [box_center(t) for t in b_raw]

print('样本 %d' % n)
print()
print('方案甲：ECP stage1 提示词 + 项目解析器 parse_point')
print('  可用（含 bbox 取中心）: %d/%d = %.0f%%' % (sum(map(usable, a_pt)), n,
                                            100.0 * sum(map(usable, a_pt)) / n))
print('  若关闭 bbox 分支(官方原样): %d/%d = %.0f%%' % (sum(map(usable, a_strict)), n,
                                                100.0 * sum(map(usable, a_strict)) / n))
print('  解析出但越界(>1)      : %d' % sum(1 for p in a_pt if p is not None and not usable(p)))
print('  完全解析不出          : %d' % sum(1 for p in a_pt if p is None))
print()
print('方案乙：官方提示词 + <box> 取中心')
print('  含 <box> 的输出: %d/%d = %.0f%%' % (sum(1 for p in b_box if p is not None), n,
                                        100.0 * sum(1 for p in b_box if p is not None) / n))
print()
print('--- 方案甲解析失败的样例 ---')
k = 0
for t, p in zip(a_raw, a_pt):
    if p is None and k < 4:
        print('   ', repr(str(t)[:130]))
        k += 1
print('--- 方案乙 <box> 样例 ---')
for t in b_raw[:3]:
    m = re.findall(r'<box>[^<]*</box>', str(t))
    print('   ', m[:2])
