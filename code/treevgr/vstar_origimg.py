# -*- coding: utf-8 -*-
"""对照实验：只把图片来源从 VLMEvalKit TSV(base64) 换成原始 jpg 文件。

其余一切（prompt、生成参数、min/max_pixels、选项拼接含 nan）与
inference_vstar_local.py 逐字一致，保证唯一变量是图像来源。
"""
import json, os, re, time

import pandas as pd
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

MODEL_DIR = '/root/autodl-tmp/models/TreeVGR-7B'
OUT_DIR = '/root/autodl-tmp/experiments/treevgr_vstar_origimg'
VSTAR = '/root/autodl-tmp/data/vstar_bench/'
os.makedirs(OUT_DIR, exist_ok=True)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_DIR, torch_dtype=torch.bfloat16,
    attn_implementation='flash_attention_2',
    device_map='auto', low_cpu_mem_usage=True)
processor = AutoProcessor.from_pretrained(
    MODEL_DIR, min_pixels=1280 * 28 * 28, max_pixels=16384 * 28 * 28)

df = pd.read_csv('/root/LMUData/VStarBench.tsv', sep='\t')
orig = {int(r['question_id']): r for r in
        (json.loads(l) for l in open(VSTAR + 'test_questions.jsonl'))}
print('rows:', len(df), flush=True)

SYS = ('A conversation between user and assistant. The user asks a question, and the Assistant '
       'solves it. The assistant MUST first think about the reasoning process in the mind and then '
       'provide the user with the answer. The reasoning process and answer are enclosed within '
       '<think> </think> and <answer> </answer> tags, respectively. When referring to particular '
       'objects in the reasoning process, the assistant MUST localize the object with bounding box '
       'coordinates between <box> and </box>. You MUST strictly follow the format.')

records = []
t0 = time.time()
for idx in range(len(df)):
    item = df.iloc[idx]
    i = int(item['index'])
    opts = '\n'.join(f'{c}. {item[c]}' for c in 'ABCD')       # 保持与原脚本一致
    qs = item['question'] + ' Options:\n' + opts
    img_path = VSTAR + orig[i]['image']                        # ← 唯一改动：读原始文件
    content = [
        {'type': 'image_url', 'image_url': f'file://{img_path}'},
        {'type': 'text', 'text': qs + '\nSelect the best answer to the above multiple-choice '
         'question based on the image. After the reasoning process, respond with only the letter '
         'of the correct option between <answer> and </answer>.'},
    ]
    messages = [{'role': 'system', 'content': [{'type': 'text', 'text': SYS}]},
                {'role': 'user', 'content': content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + '<think>'
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                       padding=True, return_tensors='pt').to(model.device)
    with torch.inference_mode():
        gen = model.generate(**inputs, top_p=0.001, top_k=1, temperature=0.01,
                             repetition_penalty=1.0, max_new_tokens=1024,
                             use_cache=True, do_sample=True)
    out = processor.batch_decode([g[len(a):] for a, g in zip(inputs.input_ids, gen)],
                                 skip_special_tokens=False)[0]
    m = re.search(r'<answer>(.*?)</answer>', out, re.DOTALL)
    records.append({'index': i, 'category': item['category'], 'question': str(qs)[:300],
                    'answer': item['answer'],
                    'prediction': m.group(1).strip().upper() if m else '',
                    'raw_output': out})
    if (idx + 1) % 20 == 0:
        print(f'[{idx+1}/191] {time.time()-t0:.0f}s', flush=True)

rdf = pd.DataFrame(records)
rdf.to_csv(f'{OUT_DIR}/predictions_full.csv', index=False)
rdf['correct'] = rdf['prediction'] == rdf['answer'].astype(str).str.strip().str.upper()
lines = [f"==> Overall {int(rdf['correct'].sum())}/191 = {rdf['correct'].mean()*100:.2f}"]
for cat, g in rdf.groupby('category'):
    lines.append(f"{cat}: {int(g['correct'].sum())}/{len(g)} = {g['correct'].mean()*100:.2f}")
print('\n'.join(lines), flush=True)
open(f'{OUT_DIR}/summary.txt', 'w').write('\n'.join(lines) + '\n')
print('ORIGIMG DONE', flush=True)
