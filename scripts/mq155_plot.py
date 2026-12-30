"""Render the MQ155 training audit from summary.json into a standalone SVG.

python -B scripts/mq155_plot.py SUMMARY NEW_SVG
The two bar columns use separate denominators and zero baselines.
"""
import argparse
from html import escape
import json
from pathlib import Path


def draw(data):
    n = data["n"]
    rows = (("score", "按人物检测分"), ("area", "按人物框面积"), ("mirror", "干扰物品位置"),
            ("nearest", "中心距离"), ("support", "物品覆盖率"))
    if n < 1 or len({k for k, _ in rows}) != len(data["totals"]):
        raise ValueError("unexpected table")
    ink, muted = "#173044", "#4b6278"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="435" viewBox="0 0 980 435"',
           ' role="img" aria-labelledby="title desc">',
           '<title id="title">同一组物框，改变选人规则</title>',
           f'<desc id="desc">左图为 {n} 张图中整对命中数。右图为 {2*n} 个参考人中的边际命中数。</desc>',
           '<rect width="980" height="435" fill="#fbfcfd"/>',
           '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">']

    def text(x, y, s, color=ink, size=17, weight=400):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}">{escape(s)}</text>')

    text(32, 43, "换一种选人规则，能多找对几组？", size=26, weight=700)
    text(32, 76, f"HICO 训练图 · {n} 组 · 共用原检测 · 前两件物品按横向顺序分配", muted, 16)
    text(32, 124, "选人依据", muted, 16)
    text(216, 124, f"两人都找对物品   / {n} 张图", weight=600)
    text(600, 124, f"各自找对物品   / {2*n} 人", weight=600)
    for i, (key, label) in enumerate(rows):
        color = {"support": "#057568", "nearest": "#3165a0"}.get(key, "#70869a")
        y = 164+47*i
        text(32, y, label, ink, 17, 600 if key == "support" else 400)
        result = data["totals"][key]["horizontal"]
        for x, count, total in ((216, result["both"], n), (600, result["single"], 2*n)):
            if not 0 <= count <= total:
                raise ValueError("counts")
            for width, fill in ((266, "#e4ebef"), (266*count/total, color)):
                svg.append(f'<rect x="{x}" y="{y-17}" width="{width:.2f}" height="20" fill="{fill}"/>')
            text(x+280, y, str(count), color, 19, 700)
    text(32, 407, "两列均从零起算。右列保留另一人匹配失败时仍可归属的命中。", muted, 15)
    return "\n".join(svg+["</g>", "</svg>"])+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    picture = draw(json.loads(args.table.read_bytes()))
    with args.out.open("x") as handle:
        handle.write(picture)
