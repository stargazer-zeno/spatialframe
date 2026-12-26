"""Render a count chart from public MQ19 JSON only.

Usage: python -B scripts/mq19_chart.py reports/mq19_pairs NEW.svg.
No raw questions, IDs or model predictions are displayed.
"""
import argparse
from pathlib import Path
import json
from xml.sax.saxutils import escape


def svg(folder):
    source = json.loads((folder / 'pairs.json').read_text())
    scores = json.loads((folder / 'evaluation.json').read_text())
    models = source["model_order"]
    if models != scores["model_order"]:
        raise ValueError("Different model order")
    buf = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 546" role="img">',
           '<title>MirrorQA 训练集四折诊断，手题排序和五组训练对照</title>',
           '<rect width="900" height="546" fill="#f7fafb"/>',
           '<g font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif">']
    def label(x, y, words, size=16, bold=400, color="#122e40", align="start"):
        buf.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{align}" '
                   f'font-size="{size}" font-weight="{bold}">{escape(str(words))}</text>')
    def rect(x,y,w,h,c):
        buf.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="3"/>')

    label(36, 39, "手部同题异图 · 每对含两张图、两种选项顺序", 22, 700)
    label(36, 68, "原双序监督读出，色块内为配对数。只排对表示分数有序，但至少有一次回答错误。", 15)
    colors = ['#096c67','#88500e','#6f7786']
    for j, title in enumerate(["四答全对", "两序排序都对，四答未全对", "至少一序未排对"]):
        x = (180, 357, 705)[j]
        rect(x, 88, 16, 16, colors[j])
        label(x+23, 102, title, 15)
    for j, model in enumerate(models):
        g = source['models'][model]['dual']['hand']
        y = 119 + 48*j
        label(36, y+24, ["8B","4B"][j], 19, 700)
        label(91, y+24, f"{g['n']} 对")
        off = 0
        for n, col in zip([g['four'],g['threshold'],g['one_order']+g['neither']], colors):
            width = 685 * n / g["n"]
            if n:
                rect(180+off, y, width-2, 36, col)
                label(180+off+width/2, y+24, n, 18, 700, "#ffffff", "middle")
            off += width
    label(36, 254, "训练对照 · 四答全对数", 22, 700)
    xs = [330,475,650,793]
    for i, x in enumerate(xs):
        label(x, 286, ["8B 全部 /175", "4B 全部 /175", "8B 手 /17","4B 手 /17"][i], 16, 600, align="middle")
    for i,(key,name) in enumerate([("dual","普通双序"),("center","同题中心约束"),
                                   ("weight","仅重加权"),("gap","差异约束"),("shuffle","错配中心约束")]):
        y = 316 + i*38
        rect(26, y-23, 848, 35, "#d6ebe8" if i==1 else "#ffffff")
        label(40,y,name,16,650 if i==1 else 400)
        for k,x in enumerate(xs):
            g = scores['models'][models[k%2]]['arms'][key]['groups']
            label(x, y, g['all' if k<2 else 'hand']['four'],17,650 if i==1 else 400,align='middle')
    label(36, 520, "同一训练划分的探索性结果。175 对包含 133 对耳眼题，17 对手题也在总数中。", 15)
    return '\n'.join(buf + ['</g>','</svg>',''])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(svg(args.folder))
