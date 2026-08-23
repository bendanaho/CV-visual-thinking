# -*- coding: utf-8 -*-
"""生成真实场景演示 TSV（HR-Bench 格式，image 列为 base64）+ 供 fix_points.py 用的 sizes 文件。
用法: python gen_demo_tsv.py
题目目前是占位模板：请先打开 spar_supermarket_4000.jpg，对照图片把下面的题目/选项/答案改好再运行。
"""
import base64, csv, json
from pathlib import Path
from PIL import Image

IMG = Path(__file__).parent / 'spar_supermarket_4000.jpg'
OUT_TSV = Path(__file__).parent / 'demo_spar.tsv'
OUT_SIZES = Path(__file__).parent / 'demo_sizes.jsonl'

img = Image.open(IMG)
W, H = img.size
b64 = base64.b64encode(open(IMG, 'rb').read()).decode('ascii')
print(f'image: {W}x{H}, base64 {len(b64)} chars')

# ==================== 在此填写题目（务必对照图片核实选项） ====================
# Q1: FSP / OCR（single）——找一个小目标读出细节
# Q2: FCP / 关系（cross）——跨目标空间关系
# 注意：1) 答案是"不看图答不出来"的；2) 四个选项有且仅有一个正确；3) 题干预留了行/列位置，请按实际图片改。
ROWS = [
    dict(index=0, category='single', cycle_category='0',
         question='What is the large price shown on the red promotional tag (PLUKK & MIKS) in the middle of the shelf?',
         A='39.90', B='43.90', C='46.90', D='49.90', answer='B'),
    dict(index=1, category='cross', cycle_category='0',
         question='On the bottom shelf, on which side of the red-capped bottles are the green-capped bottles?',
         A='Left', B='Right', C='They are mixed alternately', D='There are no green-capped bottles', answer='A'),
]
# ============================================================================

with open(OUT_TSV, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f, delimiter='\t', quoting=csv.QUOTE_ALL)
    w.writerow(['index', 'answer', 'question', 'A', 'B', 'C', 'D', 'category', 'cycle_category', 'image'])
    for r in ROWS:
        w.writerow([r['index'], r['answer'], r['question'], r['A'], r['B'], r['C'], r['D'],
                    r['category'], r['cycle_category'], b64])

with open(OUT_SIZES, 'w', encoding='utf-8') as f:
    for r in ROWS:
        f.write(json.dumps({'index': r['index'], 'image_size': [W, H]}) + '\n')

print(f'wrote {OUT_TSV.name} ({len(ROWS)} rows) and {OUT_SIZES.name}')
