# -*- coding: utf-8 -*-
"""步骤 0：TreeVGR 官方提示词做定位前的三项校验（20 题，HR-4K）。

  1) 坐标系：<box> 里的数值是原图坐标、smart_resize 后坐标、还是千分制？
  2) 取首框还是末框：两者差异有多大、哪个更靠近题目问的目标
  3) 视觉验证：按各候选坐标系裁图存盘，人工看一眼哪个裁对了

不下结论、只出证据；跑完由人判断后再固化到 stage1 脚本里。
"""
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

MODEL = '/root/autodl-tmp/models/TreeVGR-7B'
TSV = '/root/autodl-tmp/LMUData/HRBench4K.tsv'
OUT = '/root/autodl-tmp/experiments/step0'
N = 20
FULL_OPT = {'min_pixels': 28 * 28 * 256, 'max_pixels': 28 * 28 * 960}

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


def boxes_of(text):
    out = []
    for m in re.findall(r'<box>\s*\[([0-9,\.\s]+)\]\s*</box>', str(text or '')):
        try:
            v = [float(x) for x in m.split(',')]
        except ValueError:
            continue
        if len(v) == 4:
            out.append(v)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(TSV, sep='\t')
    df = df[df['cycle_category'].astype(str) == '0'].head(N).reset_index(drop=True)

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        device_map='auto', low_cpu_mem_usage=True)
    proc = AutoProcessor.from_pretrained(MODEL)

    recs = []
    for i in tqdm(range(len(df))):
        d = df.iloc[i]
        img = Image.open(io.BytesIO(base64.b64decode(d['image'])))
        W, H = img.size
        rh, rw = smart_resize(H, W, factor=28,
                              min_pixels=FULL_OPT['min_pixels'],
                              max_pixels=FULL_OPT['max_pixels'])

        msgs = [{'role': 'system', 'content': [{'type': 'text', 'text': TREE_SYS}]},
                {'role': 'user', 'content': [dict({'type': 'image', 'image': img}, **FULL_OPT),
                                             {'type': 'text', 'text': user_text(d)}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + '<think>'
        ii, vi = process_vision_info(msgs)
        inp = proc(text=[text], images=ii, videos=vi, padding=True, return_tensors='pt').to(model.device)
        with torch.inference_mode():
            g = model.generate(**inp, top_p=0.001, top_k=1, temperature=0.01,
                               repetition_penalty=1.0, max_new_tokens=1024,
                               use_cache=True, do_sample=True)
        raw = proc.batch_decode([o[len(x):] for x, o in zip(inp.input_ids, g)],
                                skip_special_tokens=True)[0]

        bs = boxes_of(raw)
        rec = {'index': int(d['index']), 'question': str(d['question'])[:120],
               'answer': str(d['answer']), 'orig': [W, H], 'resized': [rw, rh],
               'n_box': len(bs), 'boxes': bs, 'raw_len': len(raw)}
        if bs:
            mx = max(max(b[0], b[2]) for b in bs)
            my = max(max(b[1], b[3]) for b in bs)
            rec['max_xy'] = [mx, my]
            rec['fits_resized'] = bool(mx <= rw + 1 and my <= rh + 1)
            rec['fits_1000'] = bool(mx <= 1000 and my <= 1000)
            rec['fits_orig'] = bool(mx <= W + 1 and my <= H + 1)
            # 首框 / 末框 中心，按三种坐标系各裁一张图存盘（仅前 3 题）
            if i < 3:
                for which, b in (('first', bs[0]), ('last', bs[-1])):
                    for space, (sx, sy) in (('resized', (rw, rh)), ('k1000', (1000, 1000)),
                                            ('orig', (W, H))):
                        cx, cy = (b[0] + b[2]) / 2 / sx, (b[1] + b[3]) / 2 / sy
                        if not (0 <= cx <= 1 and 0 <= cy <= 1):
                            continue
                        px, py = int(cx * W), int(cy * H)
                        ww, hh = int(W * .25), int(H * .25)
                        x1 = max(0, min(px - ww // 2, W - ww))
                        y1 = max(0, min(py - hh // 2, H - hh))
                        img.crop([x1, y1, x1 + ww, y1 + hh]).resize((512, 512)).save(
                            '%s/q%d_%s_%s.png' % (OUT, i, which, space))
                img.resize((640, 640)).save('%s/q%d_full.png' % (OUT, i))
        recs.append(rec)
        json.dump(recs, open('%s/probe.json' % OUT, 'w'), ensure_ascii=False, indent=1)

    n = len(recs)
    wb = [r for r in recs if r['n_box']]
    print('\n===== 步骤 0 结果 (%d 题) =====' % n)
    print('输出含 <box> 的题: %d/%d' % (len(wb), n))
    print('平均框数: %.2f | 出现多框的题: %d' % (
        sum(r['n_box'] for r in wb) / max(1, len(wb)),
        sum(1 for r in wb if r['n_box'] > 1)))
    for key, name in (('fits_resized', '落在 smart_resize 尺寸内'),
                      ('fits_1000', '落在 0~1000 内'),
                      ('fits_orig', '落在原图尺寸内')):
        print('  %s: %d/%d' % (name, sum(1 for r in wb if r.get(key)), len(wb)))
    print('\n原图 / 缩放后尺寸示例:', wb[0]['orig'], wb[0]['resized'] if wb else '-')
    print('max_xy 样例:', [r['max_xy'] for r in wb[:8]])
    print('\n首框与末框中心距离(按缩放坐标系归一化):')
    for r in wb[:10]:
        if r['n_box'] > 1:
            rw, rh = r['resized']
            f, l = r['boxes'][0], r['boxes'][-1]
            fc = ((f[0] + f[2]) / 2 / rw, (f[1] + f[3]) / 2 / rh)
            lc = ((l[0] + l[2]) / 2 / rw, (l[1] + l[3]) / 2 / rh)
            print('  idx %d: 首(%.2f,%.2f) 末(%.2f,%.2f) 距离 %.3f'
                  % (r['index'], fc[0], fc[1], lc[0], lc[1],
                     ((fc[0] - lc[0]) ** 2 + (fc[1] - lc[1]) ** 2) ** 0.5))
    print('\n裁剪图已存至 %s（q0~q2，first/last × resized/k1000/orig）' % OUT)
    print('STEP0_DONE')


if __name__ == '__main__':
    main()
