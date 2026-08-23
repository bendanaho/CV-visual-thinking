# -*- coding: utf-8 -*-
"""探针 960 档 与 既有 stage1（也是 960）为何失败数不同？

两条路径的差别：
  既有：QwenVL(low_mem=True) -> processor 构造时带 min/max_pixels，调用不传 image_option
  探针：同样 low_mem=True，但调用时额外传 image_option（我新加的 --full_max_tokens）
若两者送进模型的像素完全相同，raw 文本应逐字一致（贪心解码）。
"""
import json
import glob

E = '/root/autodl-tmp/experiments/'


def load(pat):
    d = {}
    for f in sorted(glob.glob(pat)):
        for line in open(f):
            line = line.strip()
            if line:
                j = json.loads(line)
                d[j['index']] = j
    return d


old = load(E + 'ecp/hr4K_s1.jsonl')
new = load(E + 'probe_s1/s1_b960_r?.jsonl')
ks = sorted(set(old) & set(new))
print('可比 %d 题' % len(ks))

same = sum(1 for i in ks if str(old[i].get('raw')) == str(new[i].get('raw')))
print('raw 文本逐字相同: %d / %d = %.1f%%' % (same, len(ks), 100.0 * same / len(ks)))

fo = set(i for i in ks if old[i].get('stage1_output') is None)
fn = set(i for i in ks if new[i].get('stage1_output') is None)
print('既有失败 %d 题: %s' % (len(fo), sorted(fo)))
print('探针失败 %d 题: %s' % (len(fn), sorted(fn)))
print('共同失败 %d 题: %s' % (len(fo & fn), sorted(fo & fn)))

print()
print('--- 只在既有中失败的题，两边的输出对比 ---')
for i in sorted(fo - fn)[:4]:
    print('index=%s' % i)
    print('  既有: %s' % str(old[i].get('raw'))[:130].replace('\n', ' '))
    print('  探针: %s' % str(new[i].get('raw'))[:130].replace('\n', ' '))
print()
print('--- 只在探针中失败的题 ---')
for i in sorted(fn - fo)[:4]:
    print('index=%s' % i)
    print('  既有: %s' % str(old[i].get('raw'))[:130].replace('\n', ' '))
    print('  探针: %s' % str(new[i].get('raw'))[:130].replace('\n', ' '))

# 若 raw 大面积不同，看看点位是否仍然接近（判断是否只是措辞抖动）
import statistics as st
ds = []
for i in ks:
    a, b = old[i].get('stage1_output'), new[i].get('stage1_output')
    if a and b:
        ds.append(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5)
if ds:
    print()
    print('两次定位点距离: 中位 %.4f | 均值 %.4f | >0.05 的占比 %.1f%%'
          % (st.median(ds), sum(ds) / len(ds),
             100.0 * sum(1 for d in ds if d > 0.05) / len(ds)))
print('CMP_DONE')
