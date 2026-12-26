# MQ60 · 事后核查腕点标注与回退

读过主结果后才增加这张交叉表和 A 对 R、B 的配对比较。用于定位样本构成变化和回退影响，不能用作独立确认，也不能用 Halpe 标注决定推理分支。复用与[条件分解](diagnostic.md)相同的 P 和 H 变量，在仓库根目录执行。输入为本机计分记录，输出为 [exploratory.json](exploratory.json)。

~~~bash
"$P" -B - "$H/score" "$H/exploratory.json" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, "scripts")
from mq8_data import dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq60_score import paired, tally
root, out = map(Path, sys.argv[1:])
verify(root, load(root/"seal.json")["files"])
extra = {}
for m, rows in load(root/"records.json").items():
    single = [r for r in rows if r["n"] == 1]
    def detail(z):
        return dict(**tally(z), used=sum(r["used"] for r in z),
                    gain=sum(r["pred"]["W"] == r["y"] != r["pred"]["A"] for r in z),
                    harm=sum(r["pred"]["A"] == r["y"] != r["pred"]["W"] for r in z))
    cells = {w: detail([r for r in single if r["wrist"] == w])
             for w in ("both", "close", "left", "right", "none")}
    require(sum(v["n"] for v in cells.values()) == len(single), "strata")
    extra[m] = dict(single=cells, available=detail([r for r in single if r["used"]]),
                    unavailable=detail([r for r in single if not r["used"]]),
                    gaps={k: paired(rows, k) for k in ("A-R", "A-B")})
dump(out, extra)
print(extra)
PY
~~~
