# -*- coding: utf-8 -*-
"""ECP 第一阶段（Extract Candidate）的 TreeVGR 版：用官方提示词定位。

与 ecp_stage1.py（Qwen2.5 + ECP 提示词）的差别只在"谁来定位、用什么提示词"，
输出格式完全一致，故 ecp_stage2.py 可直接读取。

两项配置由步骤 0（20 题实测 + 视觉验证）确定，不要随意改动：
  1. <box> 的坐标空间是 smart_resize 之后的尺寸（4032² 在 960 预算下为 840），
     不是原图尺寸、也不是千分制。归一化必须除以 smart_resize 的结果。
  2. 取**最后一个** <box>。TreeVGR 由粗到细推理，首框是大范围、末框才是
     具体目标（q0 末框正是答案所在的门牌，首框只是建筑；q2 末框含信箱与人物，
     首框只裁到衣服）。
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
from qwen_vl_utils.vision_process import smart_resize
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

Image.MAX_IMAGE_PIXELS = None

TREE_SYS = ('A conversation between user and assistant. The user asks a question, and the '
            'Assistant solves it. The assistant MUST first think about the reasoning process '
            'in the mind and then provide the user with the answer. The reasoning process and '
            'answer are enclosed within <think> </think> and <answer> </answer> tags, '
            'respectively. When referring to particular objects in the reasoning process, the '
            'assistant MUST localize the object with bounding box coordinates between <box> and '
            '</box>. You MUST strictly follow the format.')


def user_text(d):
    opts = 'A. %s\nB. %s\nC. %s\nD. %s' % (d['A'], d['B'], d['C'], d['D'])
    return (str(d['question']) + ' Options:\n' + opts +
            '\nSelect the best answer to the above multiple-choice question based on the image. '
            'After the reasoning process, respond with only the letter of the correct option '
            'between <answer> and </answer>.')


def last_box_center(text, rw, rh):
    """取最后一个 <box> 的中心，按 smart_resize 尺寸归一化到 0~1。"""
    boxes = []
    for m in re.findall(r'<box>\s*\[([0-9,\.\s]+)\]\s*</box>', str(text or '')):
        try:
            v = [float(x) for x in m.split(',')]
        except ValueError:
            continue
        if len(v) == 4:
            boxes.append(v)
    if not boxes:
        return None, 0
    b = boxes[-1]
    x = (b[0] + b[2]) / 2 / rw
    y = (b[1] + b[3]) / 2 / rh
    x, y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
    return [x, y], len(boxes)


def main(args):
    df = pd.read_csv(args.data, sep='\t')
    if args.limit:
        df = df.iloc[:args.limit]
    idxs = list(range(args.shard, len(df), args.nshard))
    print('[shard %d/%d] %d rows' % (args.shard, args.nshard, len(idxs)), flush=True)

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        device_map='auto', low_cpu_mem_usage=True)
    proc = AutoProcessor.from_pretrained(args.model_path)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    opt = {'min_pixels': 28 * 28 * 256, 'max_pixels': 28 * 28 * args.full_max_tokens}

    with open(args.output, 'w') as f:
        for i in tqdm(idxs):
            d = df.iloc[i]
            ans = {'index': int(d['index']), 'category': str(d['category']),
                   'cycle_category': str(d['cycle_category']), 'answer': str(d['answer'])}
            try:
                img = Image.open(io.BytesIO(base64.b64decode(d['image'])))
                W, H = img.size
                rh, rw = smart_resize(H, W, factor=28,
                                      min_pixels=opt['min_pixels'], max_pixels=opt['max_pixels'])
                msgs = [{'role': 'system', 'content': [{'type': 'text', 'text': TREE_SYS}]},
                        {'role': 'user', 'content': [dict({'type': 'image', 'image': img}, **opt),
                                                     {'type': 'text', 'text': user_text(d)}]}]
                text = proc.apply_chat_template(msgs, tokenize=False,
                                                add_generation_prompt=True) + '<think>'
                ii, vi = process_vision_info(msgs)
                inp = proc(text=[text], images=ii, videos=vi,
                           padding=True, return_tensors='pt').to(model.device)
                with torch.inference_mode():
                    g = model.generate(**inp, top_p=0.001, top_k=1, temperature=0.01,
                                       repetition_penalty=1.0, max_new_tokens=1024,
                                       use_cache=True, do_sample=True)
                raw = proc.batch_decode([o[len(x):] for x, o in zip(inp.input_ids, g)],
                                        skip_special_tokens=True)[0]
                pt, nb = last_box_center(raw, rw, rh)
                ans['stage1_output'] = pt
                ans['n_box'] = nb
                ans['resized'] = [rw, rh]
                ans['raw'] = raw[-400:]          # 只留尾部，便于排查又不撑爆文件
            except Exception as e:
                ans['stage1_output'] = None
                ans['raw'] = 'ERROR: %s: %s' % (type(e).__name__, e)
            f.write(json.dumps(ans, ensure_ascii=False) + '\n')
            f.flush()
    print('TREE_STAGE1_DONE', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='/root/autodl-tmp/LMUData/HRBench4K.tsv')
    p.add_argument('--model_path', default='/root/autodl-tmp/models/TreeVGR-7B')
    p.add_argument('--output', required=True)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--nshard', type=int, default=1)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--full_max_tokens', type=int, default=960)
    main(p.parse_args())
