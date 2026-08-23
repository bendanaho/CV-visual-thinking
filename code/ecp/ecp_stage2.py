# -*- coding: utf-8 -*-
"""ECP 第二阶段 P（Predict）—— 官方 MLLM-perception/stage2.py 的适配版。

改动：读 TSV；支持 --shard/--nshard；裁剪几何与分辨率预算做成命令行参数
（默认值 = 官方代码原值 ratio=0.25 / 裁剪块 max_pixels=1280*28**2），
以便后续把"窗口大小"与"二次降采样"两个因素分离开做消融。
提示词逐字保留官方原文。
"""
import argparse
import base64
import io
import json
import os

import pandas as pd
from PIL import Image
from tqdm import tqdm

from ecp_model import QwenVL

Image.MAX_IMAGE_PIXELS = None


def get_point_window(w, h, center, window_w, window_h):
    x1 = max(0, center[0] - window_w // 2 - max(0, center[0] + window_w // 2 - w))
    y1 = max(0, center[1] - window_h // 2 - max(0, center[1] + window_h // 2 - h))
    return [x1, y1, x1 + window_w, y1 + window_h]


def make_box(w, h, point, ratio, crop_size):
    if point is None:
        return None
    if crop_size:                      # 论文正文口径：固定正方形窗口
        ww = hh = min(crop_size, w, h)
    else:                              # 官方代码口径：按原图比例
        ww, hh = int(w * ratio), int(h * ratio)
    return get_point_window(w, h, point, ww, hh)


def make_prompt(data, image):
    w, h = image.size
    question = data['question']
    a, b, c, d = data['A'], data['B'], data['C'], data['D']
    prompt = (
        "Task: You are given an image and a multiple-choice question related to it. Analyze the image and select the correct answer.\n"
        "Question:\n"
        f"{question}\n"
        "Choices:\n"
        f"A: {a}\n"
        f"B: {b}\n"
        f"C: {c}\n"
        f"D: {d}\n"
        "Image Details:\n"
        f"Image size: ({w}, {h})"
        "Output format:\n"
        "Provide your answer as a single character: one of 'A', 'B', 'C', or 'D'."
    )
    return prompt


def main(args):
    df = pd.read_csv(args.data, sep='\t')
    if args.limit:
        df = df.iloc[:args.limit]
    stage1 = {}
    for line in open(args.stage1):
        r = json.loads(line)
        stage1[r['index']] = r['stage1_output']

    idxs = list(range(args.shard, len(df), args.nshard))
    if args.only_failed:      # 只重跑第一阶段定位失败的题（用于补跑兜底，不动其余样本）
        idxs = [i for i in idxs if stage1.get(int(df.iloc[i]['index'])) is None]
    print('[shard %d/%d] %d rows' % (args.shard, args.nshard, len(idxs)), flush=True)

    model = QwenVL(args.model_path, low_mem=False, arch=args.arch)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    image_option = [
        {'min_pixels': 28 * 28 * 256, 'max_pixels': 28 * 28 * args.full_max_tokens},
        {'min_pixels': 28 * 28 * 256, 'max_pixels': 28 * 28 * args.crop_max_tokens},
    ]

    with open(args.output, 'w') as f:
        for i in tqdm(idxs):
            data = df.iloc[i]
            ans = {'index': int(data['index']), 'category': str(data['category']),
                   'cycle_category': str(data['cycle_category']), 'answer': str(data['answer'])}
            try:
                image = Image.open(io.BytesIO(base64.b64decode(data['image'])))
                w, h = image.size
                s1 = stage1.get(int(data['index']))
                ans['stage1_output'] = s1
                ans['image_size'] = [w, h]
                if s1 is None and args.fallback_full:
                    # 通用兜底：第一阶段无可解析坐标时，第二阶段仅用全图作答
                    # （该题退化为单阶段）。触发条件只看 parse 是否返回 None，
                    # 与失败内容无关，且不增加视觉预算（960 < 960+1280）。
                    ans['fallback'] = True
                    ans['output'] = model(make_prompt(data, image), [image],
                                          image_caption=['Full image: '],
                                          image_option=[image_option[0]],
                                          caption_as_text=args.real_caption)[0]
                else:
                    if s1 is None:
                        raise ValueError('stage1 point missing')
                    point = [int(s1[0] * w), int(s1[1] * h)]
                    box = make_box(w, h, point, args.ratio, args.crop_size)
                    crop = image.crop(box)
                    ans['box'] = box
                    ans['output'] = model(make_prompt(data, image), [image, crop],
                                          image_caption=['Full image: ', 'Cropped image: '],
                                          image_option=image_option,
                                          caption_as_text=args.real_caption)[0]
            except Exception as e:
                ans['output'] = None
                ans['error'] = '%s: %s' % (type(e).__name__, e)
            f.write(json.dumps(ans) + '\n')
            f.flush()
    print('STAGE2_DONE', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='/root/autodl-tmp/LMUData/HRBench4K.tsv')
    p.add_argument('--stage1', required=True)
    p.add_argument('--model_path', default='/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct')
    p.add_argument('--output', required=True)
    p.add_argument('--arch', default='qwen2_5', choices=['qwen2', 'qwen2_5'])
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--nshard', type=int, default=1)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--real_caption', action='store_true',
                   help='把图片标签作为真正的 text 条目送入（官方写法会被 chat template 丢弃）')
    p.add_argument('--ratio', type=float, default=0.25)          # 官方代码默认
    p.add_argument('--crop_size', type=int, default=0)           # >0 则用固定正方形（论文口径）
    p.add_argument('--fallback_full', action='store_true',
                   help='定位失败时仅用全图作答（退化为单阶段），而非整题作废')
    p.add_argument('--only_failed', action='store_true',
                   help='只处理第一阶段定位失败的题，用于补跑兜底后与原结果合并')
    p.add_argument('--full_max_tokens', type=int, default=960)   # 官方代码默认
    p.add_argument('--crop_max_tokens', type=int, default=1280)  # 官方代码默认
    main(p.parse_args())
