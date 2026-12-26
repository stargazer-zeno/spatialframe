# MQ60 · 拆开姿态置信度和动作选择的作用

在两模型采集和标签联结完成前预先写下补充描述统计。只用于解释主协议的 W 与 B，不改变策略、主分母或判据。报告各可靠腕数量下左右两侧的样本数与命中，平衡准确率为两侧召回的算术平均。固定只答右侧的命中数就是右侧样本数。

在单可靠腕组，A 和 B 对每张图都相同。在双可靠腕组，W 与 A、R 均相同，B 改按置信度。没有可靠腕时五种方法都直接答题。因此 W 超过 B 的净命中可精确拆成两部分。分别按组内出现的物名配对重抽，用第二份实现核对区间。该分解不说明语言模型一定在读取物名。

复现时在仓库根目录指定 P 为能运行计分脚本的 Python，H 为本轮新建工作目录。程序读取已封存的计分结果，写入新的 diagnostic.json，文件仅含统计。

~~~bash
"$P" -B - "$H/score" "$H/diagnostic.json" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, "scripts")
from mq8_data import dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq60_score import paired, tally, METHODS
from mq60_verify import grouped
import numpy as np

score, out = map(Path, sys.argv[1:])
verify(score, load(score/"seal.json")["files"])
models = load(score/"records.json")
result = {}
for m, rows in models.items():
    parts = {}
    for key, select in (("one", lambda r: r["n"] == 1),
                        ("two", lambda r: r["n"] == 2),
                        ("none", lambda r: r["n"] == 0),
                        ("all", lambda r: True)):
        part = [r for r in rows if select(r)]
        left, right = [tally([r for r in part if r["y"] == s]) for s in (0, 1)]
        balanced = {k: (left["correct"][k]/left["n"] + right["correct"][k]/right["n"])/2
                    for k in METHODS} if left["n"] and right["n"] else {}
        item = dict(left=left, right=right, balanced=balanced)
        if key in ("one", "two"):
            mask = np.array([select(r) for r in rows])
            hits = {k: np.array([int(r["pred"][k] == r["y"]) for r in rows]) for k in METHODS}
            names = np.array([r["name"] for r in rows])
            gap = paired(part, "W-B")
            require(grouped(hits, {key: mask}, {"W-B": {key: gap}}, names) == 1, "interval")
            item["W-B"] = gap
            if key == "one":
                require(all(r["pred"]["A"] == r["pred"]["B"] for r in part), "single")
        parts[key] = item
    for key in ("positive", "negative"):
        require(sum(parts[p]["W-B"][key] for p in ("one", "two")) == paired(rows, "W-B")[key],
                "decomposition")
    result[m] = parts
dump(out, result)
print("side breakdown and paired strata verified")
PY
~~~
