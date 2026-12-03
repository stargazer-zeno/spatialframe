"""Regrade sealed phase-one predictions and build an offline case gallery and TSV.

Run from the checkout root with PYTHONPATH=src, supplying an unused NAS output
directory. Reads the frozen public-input manifest, gold, outputs and case images.
No model, API, or new tool observation is needed.
"""

import argparse
import base64
import csv
from html import escape
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from mirrorframe.io import read_jsonl, sha256, write_json
from report_semantic_gain import SEEDS, _bootstrap


REPORT = Path("reports/native_fallback_language_v1")
RUN = Path("artifacts/runs/native_fallback_official_20261129T151141Z_pengxingchen-91")
ITEMS = Path("artifacts/runs/native_warm_test_20261128T134824Z_pengxingchen-91/items.json")
GOLD = Path("data/annotations/native_official_v3/test_gold.jsonl")
ARMS = ("single", "agent", "RL", "CE")
COMPARISONS = (("agent", "single"), ("RL", "agent"), ("RL", "CE"))
LETTERS = "ABCD"
NAMES = {"single": "原图 SFT", "agent": "增强 Agent", "RL": "回退 RL", "CE": "同输入监督"}
DOMAINS = {"human": "人物", "animal": "动物"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def grade():
    bindings = {name: digest for digest, name in
                (line.split(maxsplit=1) for line in (REPORT / "assets.sha256").read_text().splitlines())}
    blind_path = RUN / "blind.json"
    metrics_path = RUN / "metrics.json"
    protocol_path = RUN / "protocol.json"
    for path in (ITEMS, GOLD, blind_path, metrics_path, protocol_path):
        require(sha256(path) == bindings[str(path)], f"Frozen asset changed: {path}")
    blind = load(blind_path)
    protocol = load(protocol_path)
    items = load(ITEMS)
    gold_rows = read_jsonl(GOLD)
    gold = {row["id"]: row for row in gold_rows}
    ids = [item["id"] for item in items]
    n = protocol["items"]
    require(len(ids) == len(gold_rows) == len(gold) == len(set(ids)) == n == 1107
            and set(ids) == set(gold), "Official denominator or IDs changed")
    require(protocol["seeds"] == list(SEEDS) and sha256(GOLD) == protocol["gold_hash"], "Protocol mismatch")
    recount, diffs, predictions, flat = {}, {}, {}, []
    for seed in SEEDS:
        path = RUN / f"seed_{seed}.json"
        require(sha256(path) == blind[str(seed)] == bindings[str(path)], f"Seed {seed} binding")
        packet = load(path)
        rows = packet["rows"]
        require(packet["seed"] == seed and [r["id"] for r in rows] == ids, "Seed row identities")
        for item, row in zip(items, rows, strict=True):
            truth = gold[item["id"]]
            size = len(item["options"])
            require(size == truth["n"] and size in (2, 4) and truth["answer"] in LETTERS[:size],
                    f"Option map: {item['id']}")
            require(item["category"] in DOMAINS and type(row["available"]) is bool, "Invalid route or domain")
            require(all(type(row[a]) is int and 0 <= row[a] < size for a in ARMS), "Option out of range")
            if row["available"]:
                require(item["observation"] and row["agent"] == row["RL"] == row["CE"], "Marked route changed")
            flat.append(dict(seed=seed, id=item["id"], source_group=item["source_group"], category=item["category"],
                             observation_on_disk=bool(item["observation"]), route="marked" if row["available"] else "raw",
                             gold=truth["answer"], **{a: LETTERS[row[a]] for a in ARMS}))
        avail = np.array([r["available"] for r in rows])
        require(packet["raw_count"] == int((~avail).sum()), "Raw fallback count")
        hits = {a: np.array([LETTERS[r[a]] == gold[r["id"]]["answer"] for r in rows]) for a in ARMS}
        counts = {}
        masks = {"all": np.ones(n, dtype=bool), "raw": ~avail, "marked": avail}
        masks.update({d: np.array([item["category"] == d for item in items]) for d in DOMAINS})
        for group, mask in masks.items():
            counts[group] = dict(n=int(mask.sum()), **{a: int(hits[a][mask].sum()) for a in ARMS})
        for new, old in COMPARISONS:
            diff = hits[new].astype(int) - hits[old].astype(int)
            key = f"{new}-{old}"
            counts[key] = dict(fixed=int((diff > 0).sum()), harmed=int((diff < 0).sum()))
            diffs.setdefault(key, []).append(diff)
        recount[str(seed)] = counts
        predictions[seed] = rows
    paired = _bootstrap(items, {k: np.mean(v, axis=0) for k, v in diffs.items()})
    archived = load(metrics_path)
    require(archived["counts"] == recount, "Archived integer counts differ")
    for comparison, stats in paired.items():
        for name, value in stats.items():
            np.testing.assert_allclose(value, archived["paired"][comparison][name], rtol=0, atol=1e-10)
    return items, gold, predictions, flat, {"counts": recount, "paired": paired}


def select_cases(items, gold, predictions):
    """One case per contrast, direction and domain. Rotate seeds, sort by official ID."""
    chosen = []
    used = set()
    for new, old in COMPARISONS[:2]:
        for direction in ("纠错", "致错"):
            for domain in DOMAINS:
                seed = SEEDS[len(chosen) % len(SEEDS)]
                candidates = []
                for item, row in zip(items, predictions[seed], strict=True):
                    answer = gold[item["id"]]["answer"]
                    movement = (LETTERS[row[new]] == answer, LETTERS[row[old]] == answer)
                    if (movement == (direction == "纠错", direction == "致错")
                            and row["available"] == (new == "agent") and item["category"] == domain
                            and item["id"] not in used):
                        candidates.append((item["id"], item, row))
                require(candidates, f"Empty case stratum: {seed} {new} {direction} {domain}")
                ident, item, row = min(candidates, key=lambda c: c[0])
                used.add(ident)
                chosen.append(dict(seed=seed, new=new, old=old, direction=direction,
                                   item=item, row=row, answer=gold[ident]["answer"]))
    return chosen


def thumbnail(path, expected, crop=None):
    require(sha256(path) == expected, f"Image binding: {path}")
    with Image.open(path) as image:
        image = image.convert("RGB")
        if crop:
            image = image.crop(crop)
        image.thumbnail((680, 500), Image.Resampling.LANCZOS)
        buf = BytesIO()
        image.save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def case_card(case):
    item, row = case["item"], case["row"]
    require(sha256(item["tool_record"]) == item["tool_record_sha256"], "Tool record binding")
    panels = [("原图", thumbnail(item["image"], item["image_sha256"]))]
    if row["available"]:
        panels.append(("归档标记视图" + ("（按记录裁剪）" if item["crop"] else ""),
                       thumbnail(item["observation"], item["marked_sha256"], item["crop"])))
    figures = "".join(f'<figure><img alt="{label}" src="{uri}"><figcaption>{label}</figcaption></figure>'
                      for label, uri in panels)
    answers = " · ".join(f'{NAMES[a]} <b>{LETTERS[row[a]]}</b>' for a in ARMS)
    options = "".join(f"<li>{escape(o)}</li>" for o in item["options"])
    movement = f'{LETTERS[row[case["old"]]]} → {LETTERS[row[case["new"]]]}'
    route = "标记路径" if row["available"] else "原图回退"
    reason = ""
    if not row["available"]:
        reason = "已归档标记候选，本种子走原图回退。" if item["observation"] else "未取得标记观察，本种子走原图回退。"
    return f"""<article data-dir="{case['direction']}" id="q-{item['id']}">
<h2>{DOMAINS[item['category']]} · {NAMES[case['old']]} → {NAMES[case['new']]} · {case['direction']}</h2>
<p class="meta">种子 {case['seed']} · 题号 <code>{item['id']}</code> · {route}</p>
<p lang="en"><strong>{escape(item['question'])}</strong></p><ul lang="en">{options}</ul>
<div class="images">{figures}</div><p>预测变化 <b>{movement}</b>　官方选项 <b>{case['answer']}</b></p>
<p>{answers}</p><p class="meta">{reason}</p></article>"""


def gallery(cases):
    cards = "\n".join(case_card(case) for case in cases)
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>原题纠错与致错案例</title>
<style>
*{box-sizing:border-box}body{max-width:980px;margin:auto;padding:20px;font:17px/1.6 system-ui,sans-serif;color:#193444}
h1,h2{line-height:1.35}h2{font-size:1.2rem}article{padding:18px 0;border-top:1px solid #b7c6c8}
.images{display:flex;flex-wrap:wrap;gap:14px}figure{margin:0;max-width:100%}img{max-width:100%;width:auto;max-height:300px;display:block}
.meta,figcaption{color:#48606c;font-size:.9em} select{font:inherit} a{color:#175470} ul{padding-left:1.5rem}
</style><main><h1>官方原题上的纠错与致错</h1>
<p>八个不同题号，按比较、方向和人物／动物各取一题。种子按 25、26、27 循环，同层取题号字典序最小的未用题。缩略图来自冻结文件。</p>
<p><a href="predictions.tsv" download>下载全量逐题选项（TSV）</a>　<a href="cases.json">查看案例来源与文件指纹</a></p>
<label>显示 <select id="direction"><option>全部</option><option>纠错</option><option>致错</option></select></label>
""" + cards + """</main><script>document.querySelector('select').onchange=e=>{
for(const card of document.querySelectorAll('article'))card.hidden=e.target.value!=='全部'&&card.dataset.dir!==e.target.value
}</script></html>"""


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="new or empty NAS directory")
    out = cli.parse_args().output
    require(not out.exists() or not any(out.iterdir()), "Destination is not empty")
    items, gold, predictions, flat, recount = grade()
    cases = select_cases(items, gold, predictions)
    html = gallery(cases)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.tsv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=flat[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(flat)
    write_json(out / "cases.json", cases)
    (out / "index.html").write_text(html, encoding="utf-8")
    write_json(out / "recount.json", dict(**recount, source_groups=len({i["source_group"] for i in items}),
               archived_observations=sum(bool(i["observation"]) for i in items), seed_rows=len(flat),
               hashes={f: sha256(out / f) for f in ("predictions.tsv", "cases.json", "index.html")}))
    print(out / "index.html")


if __name__ == "__main__":
    main()
