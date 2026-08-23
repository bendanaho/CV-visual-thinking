# -*- coding: utf-8 -*-
"""决定性检验：两条路径送进模型的像素是否相同？
  路径A(既有): processor 构造时带 min/max_pixels，message 里不带
  路径B(探针): message 的 image 条目里带 min/max_pixels
若 resized 尺寸逐张相同，则我的 patch 未改变行为，差异只能来自生成的非确定性。
"""
import base64
import io

import pandas as pd
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor

Image.MAX_IMAGE_PIXELS = None
MP = '/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct'
MINP, MAXP = 28 * 28 * 256, 28 * 28 * 960

proc = AutoProcessor.from_pretrained(MP, min_pixels=MINP, max_pixels=MAXP)
df = pd.read_csv('/root/autodl-tmp/LMUData/HRBench4K.tsv', sep='\t', nrows=12)

same = 0
for k in range(len(df)):
    img = Image.open(io.BytesIO(base64.b64decode(df.iloc[k]['image'])))

    mA = [{'role': 'user', 'content': [{'type': 'image', 'image': img},
                                       {'type': 'text', 'text': 'x'}]}]
    mB = [{'role': 'user', 'content': [{'type': 'image', 'image': img,
                                        'min_pixels': MINP, 'max_pixels': MAXP},
                                       {'type': 'text', 'text': 'x'}]}]
    iA, _ = process_vision_info(mA)
    iB, _ = process_vision_info(mB)
    # process_vision_info 不知道 processor 的默认值，故 A 走的是 qwen_vl_utils 的内置默认
    pA = proc(text=['x'], images=iA, return_tensors='pt')
    pB = proc(text=['x'], images=iB, return_tensors='pt')
    gA = tuple(pA['image_grid_thw'][0].tolist())
    gB = tuple(pB['image_grid_thw'][0].tolist())
    tA, tB = gA[1] * gA[2] // 4, gB[1] * gB[2] // 4
    ok = gA == gB
    same += ok
    print('%2d 原图%-14s A:grid%s=%5d tok | B:grid%s=%5d tok | %s'
          % (k, str(img.size), gA, tA, gB, tB, '一致' if ok else '★不同'))
print()
print('逐张一致: %d / %d' % (same, len(df)))
print('PATH_DONE')
