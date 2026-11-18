"""Validate release table bindings and generate a local paginated image review page.

Usage: render_full_release.py RELEASE_DIR. Reads release JSONL and original NAS
images, writes review.html with question, answer, split and observation filters.
"""
import argparse
from collections import Counter
from pathlib import Path
import json
import os

from mirrorframe.io import sha256, read_jsonl


def render(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    for name, digest in manifest["bindings"].items():
        assert sha256(folder / name) == digest
    sources = read_jsonl(folder / "sources.jsonl")
    excluded = read_jsonl(folder / "excluded.jsonl")
    ids = [s["source_id"] for s in sources + excluded]
    assert len(ids) == len(set(ids)) == manifest["inventory"]
    src = {q: s for s in sources for q in s["question_ids"]}
    labels = {r["question_id"]: r for r in read_jsonl(folder / "supervision.jsonl")}
    obs = {r["question_id"]: r for r in read_jsonl(folder / "observations.jsonl")}
    inputs = read_jsonl(folder / "human_inputs.jsonl") + read_jsonl(folder / "animal_inputs.jsonl")
    assert set(src) == set(labels) == set(obs) == {q["question_id"] for q in inputs}
    assert len(inputs) == len(src)
    rows = []
    for q in inputs:
        key = q["question_id"]
        s = src[key]
        view = obs[key]
        rows.append([key,s["split"],s["category"],q["question"],q.get("options",[]),
                     labels[key]["semantic_answer"],view["status"],
                     os.path.relpath(q["image"],folder),os.path.relpath(view["image"],folder)])
    payload = json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c")
    page = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>逐题查看</title>
<style>body{font:16px system-ui;max-width:1000px;margin:2rem auto}img{max-width:46%;height:200px;object-fit:contain}article{border-top:1px solid #aaa;padding:1rem}button,input{margin:.5rem;padding:.4rem}</style>
<h1>数据集逐题查看</h1><label>搜索题目、划分、类别或工具状态 <input id="filter"></label>
<button id="prev">上一页</button><button id="next">下一页</button><span id="count"></span><main></main>
<script>const rows=PAYLOAD;let page=0;const el=id=>document.getElementById(id);
function show(){const term=el('filter').value.trim().toLowerCase(), a=rows.filter(r=>r.slice(0,7).join(' ').toLowerCase().includes(term));
page=Math.max(0,Math.min(page,Math.ceil(a.length/10)-1));el('count').textContent=a.length+' 题 · 第 '+(page+1)+' 页';
const main=document.querySelector('main');main.replaceChildren();
for(const r of a.slice(page*10,page*10+10)){const box=document.createElement('article');
for(const t of [r[0]+' · '+r[1]+' · '+r[2],r[3],r[4].join(' '),'答案 '+r[5]+' · 工具 '+r[6]]){const p=document.createElement('p');p.textContent=t;box.append(p)}
for(const i of [7,8]){const img=document.createElement('img');img.alt=i===7?'原图':'工具观察';img.src=r[i];box.append(img)}main.append(box)}}
el('filter').oninput=()=>{page=0;show()};el('prev').onclick=()=>{page--;show()};el('next').onclick=()=>{page++;show()};show()</script></html>"""
    (folder/"review.html").write_text(page.replace("PAYLOAD",payload),encoding="utf-8")
    print(len(sources),len(excluded),len(inputs),Counter(q["split"] for q in inputs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    render(parser.parse_args().folder.resolve())
