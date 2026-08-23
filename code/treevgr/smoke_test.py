# Smoke test: run 2 TreeBench samples through TreeVGR-7B locally
import ast, re, base64, io
import pandas as pd
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

MODEL_DIR = '/root/autodl-tmp/models/TreeVGR-7B'

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_DIR, torch_dtype=torch.bfloat16,
    attn_implementation='flash_attention_2',
    device_map='auto', low_cpu_mem_usage=True)
processor = AutoProcessor.from_pretrained(
    MODEL_DIR, min_pixels=1280*28*28, max_pixels=16384*28*28)

df = pd.read_csv('/root/autodl-tmp/data/TreeBench/TreeBench.tsv', sep='\t')
print('rows:', len(df))

for idx in [0, 100]:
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
    m = re.search(r'<answer>(.*?)</answer>', out, re.DOTALL)
    print('=' * 20, f'sample {idx}', '=' * 20)
    print('QUESTION:', str(qs)[:150])
    print('GT answer:', item['answer'], '| pred:', m.group(1).strip() if m else 'NO TAG')
    print('OUTPUT:', out[:600])
print('SMOKE TEST DONE')
