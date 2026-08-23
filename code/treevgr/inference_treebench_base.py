# TreeVGR-7B full TreeBench run — local assets, per-item logging
import ast, re, os, json, time
import pandas as pd
import numpy as np
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

MODEL_DIR = '/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct'
TSV = '/root/autodl-tmp/data/TreeBench/TreeBench.tsv'
OUT_DIR = '/root/autodl-tmp/experiments/qwen_base_treebench_full'
os.makedirs(OUT_DIR, exist_ok=True)

def compute_box_iou(predict_str, target_boxes):
    matches = re.findall(r'<box>(.*?)</box>', predict_str, re.DOTALL)
    all_boxes = []
    for match in matches:
        m = re.match(r'\[(\d+),(\d+),(\d+),(\d+)\]', match.strip())
        if m:
            x1, y1, x2, y2 = map(int, m.groups())
            if x1 < x2 and y1 < y2:
                all_boxes.append([x1, y1, x2, y2])
    if not target_boxes:
        return 0.0
    total = 0.0
    for t in target_boxes:
        best = 0.0
        for p in all_boxes:
            ix1, iy1 = max(p[0], t[0]), max(p[1], t[1])
            ix2, iy2 = min(p[2], t[2]), min(p[3], t[3])
            iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
            inter = iw * ih
            a1 = (p[2]-p[0]) * (p[3]-p[1]); a2 = (t[2]-t[0]) * (t[3]-t[1])
            union = a1 + a2 - inter
            iou = inter / union if union > 0 else 0.0
            best = max(best, iou)
        total += best
    return total / len(target_boxes)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_DIR, torch_dtype=torch.bfloat16,
    attn_implementation='flash_attention_2',
    device_map='auto', low_cpu_mem_usage=True)
processor = AutoProcessor.from_pretrained(
    MODEL_DIR, min_pixels=1280*28*28, max_pixels=16384*28*28)

df = pd.read_csv(TSV, sep='\t')
print('rows:', len(df), flush=True)

records = []
t0 = time.time()
for idx in range(len(df)):
    item = df.iloc[idx]
    qs = item['question'] if item['category'].endswith('OCR') else item['question'] + ' Options:\n' + item['multi-choice options']
    content = [
        {'type': 'image_url', 'image_url': f"data:image/jpeg;base64,{item['image']}"},
        {'type': 'text', 'text': qs + '\nSelect the best answer to the above multiple-choice question based on the image. After the reasoning process, respond with only the letter of the correct option between <answer> and </answer>.'},
    ]
    messages = [
        {'role': 'system', 'content': [{'type': 'text', 'text': 'A conversation between user and assistant. The user asks a question, and the Assistant solves it. The assistant MUST first think about the reasoning process in the mind and then provide the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively. When referring to particular objects in the reasoning process, the assistant MUST localize the object with bounding box coordinates between <box> and </box>. You MUST strictly follow the format.'}]},
        {'role': 'user', 'content': content},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + '<think>'
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors='pt').to(model.device)
    with torch.inference_mode():
        gen = model.generate(**inputs, top_p=0.001, top_k=1, temperature=0.01,
                             repetition_penalty=1.0, max_new_tokens=1024,
                             use_cache=True, do_sample=True)
    out = processor.batch_decode([g[len(i):] for i, g in zip(inputs.input_ids, gen)],
                                 skip_special_tokens=False)[0]
    try:
        targets = ast.literal_eval(item['target_instances'])
    except Exception:
        targets = []
    iou = compute_box_iou(out, targets)
    m = re.search(r'<answer>(.*?)</answer>', out, re.DOTALL)
    pred = m.group(1).strip().upper() if m else out
    records.append({'index': int(item['index']), 'category': item['category'],
                    'l2-category': item.get('l2-category', ''),
                    'question': str(qs)[:300], 'answer': item['answer'],
                    'prediction': pred, 'iou': iou, 'raw_output': out})
    if (idx + 1) % 20 == 0:
        pd.DataFrame(records).to_csv(f'{OUT_DIR}/predictions_partial.csv', index=False)
        print(f'[{idx+1}/405] elapsed {time.time()-t0:.0f}s', flush=True)

pd.DataFrame(records).to_csv(f'{OUT_DIR}/predictions_full.csv', index=False)

tags = ['Perception/Attributes', 'Perception/Material', 'Perception/Physical State',
        'Perception/Object Retrieval', 'Perception/OCR',
        'Reasoning/Perspective Transform', 'Reasoning/Ordering', 'Reasoning/Contact and Occlusion',
        'Reasoning/Spatial Containment', 'Reasoning/Comparison']
total = correct = 0
lines = []
for tag in tags:
    c = t = 0
    for r in records:
        if r['category'] == tag:
            t += 1
            if str(r['prediction']).upper() == str(r['answer']).upper():
                c += 1
    total += t; correct += c
    lines.append(f"{tag} {c}/{t}={round(c/t*100,2) if t else 0}")
lines.append(f"==> Overall {correct}/{total}={round(correct/total*100,2)}")
lines.append(f"==> Mean IoU: {round(float(np.mean([r['iou'] for r in records]))*100,2)}")
summary = '\n'.join(lines)
print(summary)
with open(f'{OUT_DIR}/summary.txt', 'w') as f:
    f.write(summary + '\n')
print('FULL RUN DONE')
