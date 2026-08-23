# -*- coding: utf-8 -*-
"""真实场景演示可视化：定位框/裁剪块叠加图 + 四配置答案对比表。
用法: python make_figure.py --tsv demo_spar.tsv --results <results_dir> --out <out_dir>
results_dir 里放从 AutoDL 下载的 jsonl: demo_s1_fixed / demo_1 / demo_1h / demo_2 / demo_3 / demo_4 / demo_4free
输出: q{index}_panel.png(原图标注+裁剪块并排) / answers_table.png / answers.md / treevgr_trace_q{index}.txt
"""
import argparse, base64, csv, io, json, re
from pathlib import Path
from PIL import Image, ImageDraw

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

def load_tsv(path):
    rows = {}
    with open(path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            idx = int(r['index'])
            img = Image.open(io.BytesIO(base64.b64decode(r['image'])))
            rows[idx] = {**r, 'img': img}
    return rows

def load_jsonl(path):
    if not Path(path).exists():
        print(f'[warn] missing {path}')
        return {}
    out = {}
    for line in open(path, encoding='utf-8'):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
            out[int(r.get('index'))] = r
        except json.JSONDecodeError:
            pass
    return out

def extract_choice(text):
    m = re.findall(r'<answer>\s*([A-D])\s*</answer>', str(text or ''))
    if m:
        return m[-1]
    m = re.findall(r'([A-D])', str(text or '')[-40:])
    return m[-1] if m else str(text or '')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tsv', required=True)
    ap.add_argument('--results', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    rows = load_tsv(args.tsv)
    s1 = load_jsonl(Path(args.results) / 'demo_s1_fixed.jsonl')
    cfgs = {
        'demo_1':      '① 裸跑 Qwen2.5 @960',
        'demo_1h':     '①′ 裸跑 Qwen2.5 @16384',
        'demo_2':      '② ECP + Qwen2.5 (960+1280)',
        'demo_3':      '③ 裸跑 TreeVGR @960',
        'demo_4':      '④ ECP + TreeVGR 压制版 (960+1280)',
        'demo_4free':  '④ 放开版 (仅展示推理链)',
    }
    res = {k: load_jsonl(Path(args.results) / (k + '.jsonl')) for k in cfgs}
    # 裁剪框取任意一个 stage2 输出里的 box 字段（②④ 共用同一份定位点）
    box_src = next((res[k] for k in ['demo_4', 'demo_2', 'demo_4free'] if res[k]), {})

    answers_md = ['| 配置 | ' + ' | '.join(f'Q{i}' for i in sorted(rows)) + ' |', '|---|---|---|']
    trace_lines = {}
    for name, label in cfgs.items():
        if not res[name]:
            continue
        line = [label]
        for i in sorted(rows):
            rec = res[name].get(i, {})
            raw = rec.get('output', '')
            choice = extract_choice(raw)
            hit = '✓' if choice == rows[i]['answer'] else '✗'
            line.append(f'{choice} {hit}')
            if 'free' in name:
                trace_lines.setdefault(i, []).append(raw)
        answers_md.append('| ' + ' | '.join(line) + ' |')

    # 每题的标注图 + 裁剪块
    for i in sorted(rows):
        r = rows[i]
        img = r['img'].copy()
        W, H = img.size
        draw = ImageDraw.Draw(img)
        box = box_src.get(i, {}).get('box') if box_src else None
        pt = s1.get(i, {}).get('stage1_output') if s1 else None
        if box:
            x1, y1, x2, y2 = [int(v) for v in box]
            draw.rectangle([x1, y1, x2, y2], outline=(255, 50, 50), width=max(3, W // 300))
            crop = r['img'].crop((x1, y1, x2, y2))
        elif pt:
            cx, cy = int(pt[0] * W), int(pt[1] * H)
            rpx = int(W * 0.25 / 2)
            draw.rectangle([cx - rpx, cy - rpx, cx + rpx, cy + rpx], outline=(255, 50, 50), width=max(3, W // 300))
            crop = r['img'].crop((max(0, cx - rpx), max(0, cy - rpx), min(W, cx + rpx), min(H, cy + rpx)))
        else:
            crop = r['img']
        crop_w = 800
        crop_h = int(crop.size[1] * crop_w / crop.size[0])
        crop = crop.resize((crop_w, crop_h))
        disp_w = 800
        disp_h = int(H * disp_w / W)
        disp = img.resize((disp_w, disp_h))
        panel = Image.new('RGB', (disp_w + crop_w + 20, disp_h), 'white')
        panel.paste(disp, (0, 0))
        panel.paste(crop, (disp_w + 20, 0))
        panel.save(outdir / f'q{i}_panel.png')
        (outdir / f'q{i}_question.txt').write_text(
            f'[{r["category"]}] {r["question"]}\nA. {r["A"]}  B. {r["B"]}  C. {r["C"]}  D. {r["D"]}\n答案: {r["answer"]}\n',
            encoding='utf-8')
        print(f'wrote q{i}_panel.png')

    (outdir / 'answers.md').write_text('\n'.join(answers_md), encoding='utf-8')
    for i, lines in trace_lines.items():
        (outdir / f'treevgr_trace_q{i}.txt').write_text('\n\n---\n\n'.join(lines), encoding='utf-8')

    # matplotlib 答案表
    data = []
    for line in answers_md[2:]:
        data.append([c.strip() for c in line.strip('|').split('|')])
    fig, ax = plt.subplots(figsize=(9, 2.4))
    ax.axis('off')
    tb = ax.table(cellText=data, loc='center', cellLoc='center')
    tb.auto_set_font_size(False)
    tb.set_fontsize(12)
    tb.scale(1, 1.9)
    fig.savefig(outdir / 'answers_table.png', dpi=200, bbox_inches='tight')
    print('wrote answers_table.png / answers.md / treevgr_trace_q*.txt')

if __name__ == '__main__':
    main()
