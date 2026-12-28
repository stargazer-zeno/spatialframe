# 看到结果后的同图复查

已知主解码在两骨干各净损失两张，平移对照单独作答净增两张和一张。下面仅核对两次改善是否出现在同一批照片，以及是否依赖某一种位置条件。只读取封存的原图、中性代号干预和训练答案，分组沿用[实验协议](trial.md)中的几何偏差中位数。不选择新阈值或路由。统计以图片为单位，两个模型不是独立样本。

从报告运行目录复现，[输出](overlap.json)中表格的行和列依次为 4B、8B，相对原图的顺序为误伤、不变、改对。未配对样本无干预，故仅此表限于 76 张。

~~~bash
python -B - "$MQ90" "$RUN" <<'PY'
import json, statistics, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from mq8_data import dump
from mq77_inputs import load, seal
from mq90_auto import LABELS
from mq90_score import LOCKED

old, run = map(Path, sys.argv[1:])
results = load(run/"results.json")
meta = seal(run/"blind", results["pins"]["decisions"])
seal(run/"paired", meta["inputs"])
seal(old/"locked", LOCKED)
key = load(old/"corrected/labels.json", LABELS)
photos = load(old/"locked/decisions.json")
q4, q8 = [load(run/"blind"/(m+".json"))["rows"] for m in ("q4", "q8")]
drift = {r["i"]: r["drift"] for r in load(run/"paired/paired.json")
         if 112 <= r["i"] < 354 and r["status"] == "paired"}
mid = statistics.median(drift.values())
out = {}
for method in ("contrast", "control"):
    tables = {k: [[0]*3 for _ in range(3)] for k in ("all", "low", "high")}
    nouns = [set(), set()]
    for a, b in zip(q4, q8, strict=True):
        i = a["i"]
        assert b["i"] == i and i in drift
        name, y = photos[i]["name"], key[i]["y"]
        va, vb = a["votes"], b["votes"]
        p, q = [1+int(v[method] == y)-int(v["B"] == y) for v in (va, vb)]
        for label in ("all", "low" if drift[i] <= mid else "high"):
            tables[label][p][q] += 1
        if p == 2:
            nouns[0].add(name)
        if q == 2:
            nouns[1].add(name)
    assert sum(map(sum, tables["all"])) == len(drift) == 76
    out[method] = dict(tables=tables, gain_nouns=list(map(len, nouns)),
                       shared_gain_nouns=len(nouns[0] & nouns[1]))
print(out)
dump(run/"overlap.json", out)
PY
~~~
