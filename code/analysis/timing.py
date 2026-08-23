# -*- coding: utf-8 -*-
"""拆解 ECP 单题耗时：base64 解码 / PNG 落盘 / 裁剪 各占多少（不涉及 GPU）。"""
import base64
import io
import time

import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
df = pd.read_csv('/root/autodl-tmp/LMUData/HRBench4K.tsv', sep='\t', nrows=8)

t_dec = t_png = t_crop = 0.0
for i in range(8):
    b = df.iloc[i]['image']
    t = time.time(); img = Image.open(io.BytesIO(base64.b64decode(b))); img.load(); t_dec += time.time() - t
    t = time.time(); img.save('/root/autodl-tmp/_t.png'); t_png += time.time() - t
    w, h = img.size
    t = time.time(); img.crop([0, 0, int(w * .25), int(h * .25)]).save('/root/autodl-tmp/_tc.png'); t_crop += time.time() - t

print('图像尺寸示例:', img.size)
print('每题平均: 解码 %.2fs | 全图存PNG %.2fs | 裁剪存PNG %.2fs' % (t_dec / 8, t_png / 8, t_crop / 8))
