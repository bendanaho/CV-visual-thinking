# -*- coding: utf-8 -*-
"""按坐标系修正重算 Qwen2.5 的 stage1 坐标（不重跑推理，只重新解析已存的原始输出）。

假设 H：模型输出的是 smart_resize 后图像的绝对像素坐标，而框架按 /1000 解析。
实测为三种模式混杂，故按数值量级判定：
  v > resized_dim * 1.5        -> 原图绝对坐标，除以原图尺寸
  v <= resized_dim             -> 缩放后绝对坐标，除以 resized 尺寸
  介于两者之间                  -> 归入缩放后坐标（更接近），钳位到 [0,1]

注意：0~1000 归一化与"缩放后绝对坐标"在数值上无法区分（两者都落在 0~1064），
故此修正对真正服从 0~1000 的样本会引入反向误差。这是本方案的固有局限，
实验目的是检验"修正后整体是否变好"，而非逐条纠正。
"""
import argparse
import json
import re

from qwen_vl_utils.vision_process import smart_resize

MINP = 28 * 28 * 256


def raw_nums(text):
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


def main(args):
    maxp = 28 * 28 * args.full_max_tokens
    sizes = {}
    for line in open(args.sizes):
        r = json.loads(line)
        if r.get('image_size'):
            sizes[r['index']] = tuple(r['image_size'])

    n = fixed = miss = 0
    stat = {'orig': 0, 'resized': 0, 'nosize': 0}
    with open(args.output, 'w') as out:
        for line in open(args.stage1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            n += 1
            v = raw_nums(r.get('raw'))
            wh = sizes.get(r['index'])
            if v is None or wh is None:
                if v is None:
                    miss += 1
                else:
                    stat['nosize'] += 1
                out.write(json.dumps(r, ensure_ascii=False) + '\n')
                continue
            W, H = wh
            rh, rw = smart_resize(H, W, factor=28, min_pixels=MINP, max_pixels=maxp)
            x, y = v
            if x > rw * 1.5 or y > rh * 1.5:          # 原图坐标
                nx, ny = x / W, y / H
                stat['orig'] += 1
            else:                                      # 缩放后坐标
                nx, ny = x / rw, y / rh
                stat['resized'] += 1
            r['stage1_output'] = [min(max(nx, 0.0), 1.0), min(max(ny, 0.0), 1.0)]
            r['fixed'] = True
            fixed += 1
            out.write(json.dumps(r, ensure_ascii=False) + '\n')

    print('总计 %d | 已修正 %d | 无坐标 %d' % (n, fixed, miss))
    print('判定为原图坐标 %d | 缩放后坐标 %d | 缺尺寸 %d'
          % (stat['orig'], stat['resized'], stat['nosize']))
    print('FIX_DONE')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--stage1', required=True)
    p.add_argument('--sizes', required=True, help='含 image_size 字段的 stage2 输出，用于取原图尺寸')
    p.add_argument('--output', required=True)
    p.add_argument('--full_max_tokens', type=int, default=960)
    main(p.parse_args())
