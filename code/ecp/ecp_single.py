# -*- coding: utf-8 -*-
"""ECP 的单阶段对照（论文 Fig.1(a) 的 conventional single-stage framework）。

与 ecp_stage2.py 唯一的区别：只喂降采样后的全图，不做第一阶段定位、不给裁剪块。
提示词、分辨率预算（默认 960 tokens）、生成参数与两阶段完全一致，
因此二者之差才是 ECP 方法本身的贡献 Δ。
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
from ecp_stage2 import make_prompt

Image.MAX_IMAGE_PIXELS = None


def main(args):
    df = pd.read_csv(args.data, sep='\t')
    if args.limit:
        df = df.iloc[:args.limit]
    idxs = list(range(args.shard, len(df), args.nshard))
    print('[shard %d/%d] %d rows' % (args.shard, args.nshard, len(idxs)), flush=True)

    model = QwenVL(args.model_path, low_mem=False, arch=args.arch)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    image_option = [{'min_pixels': 28 * 28 * 256, 'max_pixels': 28 * 28 * args.full_max_tokens}]

    with open(args.output, 'w') as f:
        for i in tqdm(idxs):
            data = df.iloc[i]
            ans = {'index': int(data['index']), 'category': str(data['category']),
                   'cycle_category': str(data['cycle_category']), 'answer': str(data['answer']),
                   'stage1_output': None}
            try:
                image = Image.open(io.BytesIO(base64.b64decode(data['image'])))
                ans['image_size'] = list(image.size)
                cap = [''] if args.no_caption else ['Full image: ']
                ans['output'] = model(make_prompt(data, image), [image],
                                      image_caption=cap,
                                      image_option=image_option)[0]
            except Exception as e:
                ans['output'] = None
                ans['error'] = '%s: %s' % (type(e).__name__, e)
            f.write(json.dumps(ans) + '\n')
            f.flush()
    print('SINGLE_DONE', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='/root/autodl-tmp/LMUData/HRBench4K.tsv')
    p.add_argument('--model_path', default='/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct')
    p.add_argument('--output', required=True)
    p.add_argument('--arch', default='qwen2_5', choices=['qwen2', 'qwen2_5'])
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--nshard', type=int, default=1)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--no_caption', action='store_true',
                   help="去掉 'Full image: ' 图片标签（该标签本为两阶段区分两张图而设）")
    p.add_argument('--full_max_tokens', type=int, default=960)   # 与两阶段全图预算一致
    main(p.parse_args())
