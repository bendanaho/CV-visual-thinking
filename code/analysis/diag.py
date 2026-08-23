# -*- coding: utf-8 -*-
"""诊断 ECP 全量结果：stage1 定位失败原因 / stage2 判分失败类型 / 裁剪框统计。"""
import json
from collections import Counter

R = '/root/autodl-tmp/experiments/ecp'
for b in ['4K', '8K']:
    s1 = [json.loads(l) for f in ['r0', 'r1'] for l in open('%s/hr%s_s1_%s.jsonl' % (R, b, f))]
    s2 = [json.loads(l) for f in ['r0', 'r1'] for l in open('%s/hr%s_s2_%s.jsonl' % (R, b, f))]
    bad = [r for r in s1 if r['stage1_output'] is None]
    print('===== HR-%s  stage1 失败 %d/%d' % (b, len(bad), len(s1)))
    for r in bad[:6]:
        print('   raw=%r' % str(r['raw'])[:110])
    # 裁剪框尺寸
    sizes = Counter(tuple(r['box'][2] - r['box'][0] for _ in [0]) for r in s2 if r.get('box'))
    print('   裁剪宽度分布:', sizes.most_common(3))
    imgs = Counter(tuple(r['image_size']) for r in s2 if r.get('image_size'))
    print('   原图尺寸分布:', imgs.most_common(4))
    # stage2 输出
    outs = [r for r in s2 if r.get('output')]
    letters = Counter(str(r['output']).strip()[:1] for r in outs)
    print('   stage2 首字符分布:', letters.most_common(6))
    none2 = [r for r in s2 if not r.get('output')]
    print('   stage2 输出为空 %d，示例 error=%r' % (len(none2), str(none2[0].get('error'))[:90] if none2 else ''))
    longs = [r for r in outs if len(str(r['output']).strip()) > 3]
    print('   stage2 非单字母 %d，示例:' % len(longs))
    for r in longs[:4]:
        print('      %r' % str(r['output'])[:110])
