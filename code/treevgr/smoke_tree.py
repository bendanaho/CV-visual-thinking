# -*- coding: utf-8 -*-
"""TreeVGR × ECP 接线方式的 smoke test（HR-4K 50 题，4 个条件）。

  S1  官方提示词 + 仅全图            -> ③ 的本来面目（基准）
  S2  ECP stage1 提示词 + 仅全图      -> ④ 的 stage1 用 ECP 提示词时的服从率
  S3  ECP stage2 提示词 + 全图+裁剪块  -> ④ 的 stage2「压制」版
  S4  官方提示词 + 全图+裁剪块        -> ④ 的 stage2「放开」版

裁剪块统一取自已有的 Qwen2.5-VL stage1 定位结果，使 S3/S4 之间只差提示词、
S4/S1 之间只差多了一张裁剪图，归因干净。

注意：本测试只能测「格式服从率」和「最终答案对错」，测不了「框画得准不准」
（HR-Bench 无 bbox 标注），报告中不得把服从率写成定位准确率。
"""
import argparse
import base64
import io
import json
import os
import re

import pandas as pd
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

Image.MAX_IMAGE_PIXELS = None

MODEL = '/root/autodl-tmp/models/TreeVGR-7B'
TSV = '/root/autodl-tmp/LMUData/HRBench4K.tsv'
S1_SRC = '/root/autodl-tmp/experiments/ecp/hr4K_s1.jsonl'
OUT = '/root/autodl-tmp/experiments/tree_smoke'

TREE_SYS = ('A conversation between user and assistant. The user asks a question, and the '
            'Assistant solves it. The assistant MUST first think about the reasoning process '
            'in the mind and then provide the user with the answer. The reasoning process and '
            'answer are enclosed within <think> </think> and <answer> </answer> tags, '
            'respectively. When referring to particular objects in the reasoning process, the '
            'assistant MUST localize the object with bounding box coordinates between <box> and '
            '</box>. You MUST strictly follow the format.')

FULL_OPT = {'min_pixels': 28 * 28 * 256, 'max_pixels': 28 * 28 * 960}
CROP_OPT = {'min_pixels': 28 * 28 * 256, 'max_pixels': 28 * 28 * 1280}


def tree_user_text(d):
    opts = 'A. %s\nB. %s\nC. %s\nD. %s' % (d['A'], d['B'], d['C'], d['D'])
    return (str(d['question']) + ' Options:\n' + opts +
            '\nSelect the best answer to the above multiple-choice question based on the image. '
            'After the reasoning process, respond with only the letter of the correct option '
            'between <answer> and </answer>.')


def ecp_stage1_text(d, w, h):
    return (
        f"Given an image of size ({w}, {h}) and the following multiple-choice question:\n"
        f"Question: {d['question']} Choose answer among choice A, B, C and D\n"
        f"A: {d['A']}\nB: {d['B']}\nC: {d['C']}\nD: {d['D']}\n"
        "Identify the most important object in the image necessary to answer the question.\n"
        "Output Format: (x, y)\n"
        "Both x and y must be strictly normalized from 0 to 1000, regardless of the original image dimensions.\n"
        "The output must be a single coordinate point (x, y) representing the most relevant object.\n")


def ecp_stage2_text(d, w, h):
    return (
        "Task: You are given an image and a multiple-choice question related to it. Analyze the image and select the correct answer.\n"
        f"Question:\n{d['question']}\nChoices:\n"
        f"A: {d['A']}\nB: {d['B']}\nC: {d['C']}\nD: {d['D']}\n"
        f"Image Details:\nImage size: ({w}, {h})"
        "Output format:\nProvide your answer as a single character: one of 'A', 'B', 'C', or 'D'.")


def crop_of(img, pt):
    if pt is None:
        return None
    w, h = img.size
    cx, cy = int(pt[0] * w), int(pt[1] * h)
    ww, hh = int(w * 0.25), int(h * 0.25)
    x1 = max(0, cx - ww // 2 - max(0, cx + ww // 2 - w))
    y1 = max(0, cy - hh // 2 - max(0, cy + hh // 2 - h))
    return img.crop([x1, y1, x1 + ww, y1 + hh])


def main(args):
    df = pd.read_csv(TSV, sep='\t')
    df = df[df['cycle_category'].astype(str) == '0'].head(args.n).reset_index(drop=True)
    pts = {}
    for line in open(S1_SRC):
        r = json.loads(line)
        pts[r['index']] = r['stage1_output']

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        device_map='auto', low_cpu_mem_usage=True)
    proc = AutoProcessor.from_pretrained(MODEL)
    os.makedirs(OUT, exist_ok=True)

    def run(msgs, official):
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if official:
            text += '<think>'
        ii, vi = process_vision_info(msgs)
        inp = proc(text=[text], images=ii, videos=vi, padding=True, return_tensors='pt').to(model.device)
        with torch.inference_mode():
            if official:      # 官方 TreeVGR 生成参数
                g = model.generate(**inp, top_p=0.001, top_k=1, temperature=0.01,
                                   repetition_penalty=1.0, max_new_tokens=1024,
                                   use_cache=True, do_sample=True)
            else:             # ECP 生成参数
                g = model.generate(**inp, max_new_tokens=128)
        return proc.batch_decode([o[len(i):] for i, o in zip(inp.input_ids, g)],
                                 skip_special_tokens=True)[0]

    recs = []
    for i in tqdm(range(len(df))):
        d = df.iloc[i]
        img = Image.open(io.BytesIO(base64.b64decode(d['image'])))
        w, h = img.size
        rec = {'index': int(d['index']), 'answer': str(d['answer']).strip().upper(),
               'category': str(d['category'])}
        crop = crop_of(img, pts.get(int(d['index'])))

        for cond in args.conds.split(','):
            try:
                if cond == 'S1':
                    m = [{'role': 'system', 'content': [{'type': 'text', 'text': TREE_SYS}]},
                         {'role': 'user', 'content': [dict({'type': 'image', 'image': img}, **FULL_OPT),
                                                      {'type': 'text', 'text': tree_user_text(d)}]}]
                    rec['S1'] = run(m, True)
                elif cond == 'S2':
                    m = [{'role': 'user', 'content': [dict({'type': 'image', 'image': img}, **FULL_OPT),
                                                      {'type': 'text', 'text': ecp_stage1_text(d, w, h)}]}]
                    rec['S2'] = run(m, False)
                elif cond == 'S3':
                    if crop is None:
                        rec['S3'] = None
                        continue
                    m = [{'role': 'user', 'content': [dict({'type': 'image', 'image': img}, **FULL_OPT),
                                                      dict({'type': 'image', 'image': crop}, **CROP_OPT),
                                                      {'type': 'text', 'text': ecp_stage2_text(d, w, h)}]}]
                    rec['S3'] = run(m, False)
                elif cond == 'S4':
                    if crop is None:
                        rec['S4'] = None
                        continue
                    m = [{'role': 'system', 'content': [{'type': 'text', 'text': TREE_SYS}]},
                         {'role': 'user', 'content': [dict({'type': 'image', 'image': img}, **FULL_OPT),
                                                      dict({'type': 'image', 'image': crop}, **CROP_OPT),
                                                      {'type': 'text', 'text': tree_user_text(d)}]}]
                    rec['S4'] = run(m, True)
            except Exception as e:
                rec[cond] = 'ERROR: %s: %s' % (type(e).__name__, e)
        recs.append(rec)
        json.dump(recs, open('%s/smoke_%s.json' % (OUT, args.tag), 'w'), ensure_ascii=False)
    print('SMOKE_DONE_%s' % args.tag, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--conds', default='S1,S2,S3,S4')
    p.add_argument('--tag', required=True)
    p.add_argument('--n', type=int, default=50)
    main(p.parse_args())
