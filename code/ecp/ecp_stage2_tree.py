# -*- coding: utf-8 -*-
"""ECP 第二阶段的「放开版」：TreeVGR 用自己的官方提示词作答（输入仍是全图+裁剪块）。

与 ecp_stage2.py（压制版，ECP 单字母提示词）只差提示词与生成参数，
裁剪几何、分辨率预算、坐标来源全部一致，故 W3′ 与 W3 之间只有一个变量。

判分口径保持统一：output 存放 <answer></answer> 里的内容（无标签则存全文），
raw 存完整输出备查。这与任务一中 TreeBench 官方脚本的做法一致——
裁判只做「翻译」，从模型自己的格式里取出最终答案，不改判。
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


def get_point_window(w, h, center, ww, hh):
    x1 = max(0, center[0] - ww // 2 - max(0, center[0] + ww // 2 - w))
    y1 = max(0, center[1] - hh // 2 - max(0, center[1] + hh // 2 - h))
    return [x1, y1, x1 + ww, y1 + hh]


def main(args):
    df = pd.read_csv(args.data, sep='\t')
    if args.limit:
        df = df.iloc[:args.limit]
    pts = {}
    for line in open(args.stage1):
        r = json.loads(line)
        pts[r['index']] = r['stage1_output']

    idxs = list(range(args.shard, len(df), args.nshard))
    print('[shard %d/%d] %d rows' % (args.shard, args.nshard, len(idxs)), flush=True)

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        device_map='auto', low_cpu_mem_usage=True)
    proc = AutoProcessor.from_pretrained(args.model_path)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    full_opt = {'min_pixels': 28 * 28 * 256, 'max_pixels': 28 * 28 * args.full_max_tokens}
    crop_opt = {'min_pixels': 28 * 28 * 256, 'max_pixels': 28 * 28 * args.crop_max_tokens}

    with open(args.output, 'w') as f:
        for i in tqdm(idxs):
            d = df.iloc[i]
            ans = {'index': int(d['index']), 'category': str(d['category']),
                   'cycle_category': str(d['cycle_category']), 'answer': str(d['answer'])}
            try:
                img = Image.open(io.BytesIO(base64.b64decode(d['image'])))
                W, H = img.size
                p = pts.get(int(d['index']))
                ans['stage1_output'] = p
                if p is None:
                    raise ValueError('stage1 point missing')
                cx, cy = int(p[0] * W), int(p[1] * H)
                box = get_point_window(W, H, (cx, cy), int(W * args.ratio), int(H * args.ratio))
                crop = img.crop(box)
                ans['box'] = box
                ans['image_size'] = [W, H]

                msgs = [{'role': 'system', 'content': [{'type': 'text', 'text': TREE_SYS}]},
                        {'role': 'user', 'content': [
                            dict({'type': 'image', 'image': img}, **full_opt),
                            dict({'type': 'image', 'image': crop}, **crop_opt),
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
                m = re.search(r'<answer>(.*?)</answer>', raw, re.DOTALL)
                ans['output'] = m.group(1).strip() if m else raw
                ans['has_answer_tag'] = bool(m)
                ans['raw'] = raw[-500:]
            except Exception as e:
                ans['output'] = None
                ans['error'] = '%s: %s' % (type(e).__name__, e)
            f.write(json.dumps(ans, ensure_ascii=False) + '\n')
            f.flush()
    print('STAGE2_TREE_DONE', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='/root/autodl-tmp/LMUData/HRBench4K.tsv')
    p.add_argument('--stage1', required=True)
    p.add_argument('--model_path', default='/root/autodl-tmp/models/TreeVGR-7B')
    p.add_argument('--output', required=True)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--nshard', type=int, default=1)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--ratio', type=float, default=0.25)
    p.add_argument('--full_max_tokens', type=int, default=960)
    p.add_argument('--crop_max_tokens', type=int, default=1280)
    main(p.parse_args())
