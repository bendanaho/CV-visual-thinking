# -*- coding: utf-8 -*-
"""ECP 第一阶段 EC（Extract Candidate）—— 官方 MLLM-perception/stage1.py 的适配版。

改动：读 VLMEvalKit 的 HR-Bench TSV（字段与官方 parquet 完全一致）而非 parquet；
支持 --shard/--nshard 做多卡数据并行；临时文件按 shard 区分避免多进程互踩。
提示词与解析逻辑逐字保留官方原文。
"""
import argparse
import base64
import io
import json
import os
import re

import pandas as pd
from PIL import Image
from tqdm import tqdm

from ecp_model import QwenVL

Image.MAX_IMAGE_PIXELS = None


def make_prompt(data, image):
    w, h = image.size
    question = data['question']
    a, b, c, d = data['A'], data['B'], data['C'], data['D']
    prompt = (
        f"Given an image of size ({w}, {h}) and the following multiple-choice question:\n"
        f"Question: {question} Choose answer among choice A, B, C and D\n"
        f"A: {a}\n"
        f"B: {b}\n"
        f"C: {c}\n"
        f"D: {d}\n"
        "Identify the most important object in the image necessary to answer the question.\n"
        "Output Format: (x, y)\n"
        "Both x and y must be strictly normalized from 0 to 1000, regardless of the original image dimensions.\n"
        "The output must be a single coordinate point (x, y) representing the most relevant object.\n"
    )
    return prompt


def parse_point(text, allow_bbox=True):
    """解析第一阶段输出的代表坐标，返回 [x, y]（归一化到 0~1）。

    官方 stage1.py 只处理"两个数=一个点"的情况，遇到模型输出边界框（四个数）
    会抛异常返回 None。但论文 3.1 节明确规定：输出为 bbox 时取其中心作为代表
    坐标 O_rep。Qwen2.5-VL 的 grounding 倾向比官方所用的 Qwen2-VL 更强，实测
    约 26% 的题会直接给框，若不补这一分支，这些题在第二阶段无图可裁而被判 0，
    与论文方法不符。故此处按论文补齐 bbox 分支，两个数的路径与官方逐字一致。
    """
    try:
        answer = re.findall(r'\((.*?)\)', text)
        nums = [float(n.replace('x', '').replace('y', ''))
                for n in answer[-1].split(',')]
        if len(nums) == 4 and allow_bbox:       # 论文 3.1：bbox 取中心
            x = (nums[0] + nums[2]) / 2
            y = (nums[1] + nums[3]) / 2
        elif len(nums) == 2:
            x, y = nums
        else:
            return None
        if 0 <= x <= 1 and 0 <= y <= 1:
            return [x, y]
        return [x / 1000, y / 1000]
    except Exception:
        return None


def main(args):
    df = pd.read_csv(args.data, sep='\t')
    if args.limit:
        df = df.iloc[:args.limit]
    idxs = list(range(args.shard, len(df), args.nshard))
    print('[shard %d/%d] %d rows' % (args.shard, args.nshard, len(idxs)), flush=True)

    model = QwenVL(args.model_path, low_mem=True, arch=args.arch)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    with open(args.output, 'w') as f:
        for i in tqdm(idxs):
            data = df.iloc[i]
            ans = {'index': int(data['index']), 'category': str(data['category']),
                   'cycle_category': str(data['cycle_category']), 'answer': str(data['answer'])}
            try:
                image = Image.open(io.BytesIO(base64.b64decode(data['image'])))
                out = model(make_prompt(data, image), image,
                            image_option=[{'min_pixels': 28 * 28 * 256,
                                           'max_pixels': 28 * 28 * args.full_max_tokens}])[0]
                ans['raw'] = out
                ans['stage1_output'] = parse_point(out, allow_bbox=not args.strict_official)
            except Exception as e:
                ans['raw'] = 'ERROR: %s: %s' % (type(e).__name__, e)
                ans['stage1_output'] = None
            f.write(json.dumps(ans) + '\n')
            f.flush()
    print('STAGE1_DONE', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='/root/autodl-tmp/LMUData/HRBench4K.tsv')
    p.add_argument('--model_path', default='/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct')
    p.add_argument('--output', required=True)
    p.add_argument('--arch', default='qwen2_5', choices=['qwen2', 'qwen2_5'])
    p.add_argument('--strict_official', action='store_true',
                   help='严格照官方 stage1.py 语义：只接受两个数，bbox 一律判失败')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--nshard', type=int, default=1)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--full_max_tokens', type=int, default=960,
                   help='第一阶段全图预算；默认 960 与 low_mem 的 processor 设置一致，'
                        '故不传时行为与既有实验完全相同')
    main(p.parse_args())
