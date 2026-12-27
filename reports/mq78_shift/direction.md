# MQ78 · 前后方向类题面的事后核查

用途　说明为何不能把 MQ72 的 depth 代码解释为相机深度。已知主分析与补充表中该类有 154 题、44 个共同错误后，检查全部训练题面并记录以下计数命令。分组按用词设计，未用各组的命中率选词。使用私有档案，公开结果不含题目和逐题记录。只统计旧策略交集，不新增回答。

board 表示题中提到滑板、冲浪板或板，step 为迈步相关词，person 是人体或人称代词，camera 仅检查显式相机和观察者用词。四组在这批题中不相交。其余为 rest。最大两个重复题面另做整组剔除。先统一大小写和空格，后统计已有连通组。没有命中 camera 不能排除隐含视角，出现人称代词也不能证明基准轴。movable 只代表有第二个改变呈现的候选方案。

~~~bash
python -B - "$MQ72" "$RUN" <<'PY'
from pathlib import Path
import sys, re
from collections import Counter
import numpy as np

w, r = map(Path, sys.argv[1:])
def table(p):
    with np.load(p, allow_pickle=False) as d:
        return dict(d)
bank = table(w/"observe/bank.npz")
program = table(w/"predictions/programs.npz")
t = table(r/"results/targets.npz")
ds = [table(r/"predictions"/(m+"_mirror.npz")) for m in ("q4","q8")]
for k in ("group", "part"):
    np.testing.assert_array_equal(bank[k], t[k])
for d in ds:
    np.testing.assert_array_equal(bank["h"], d["h"])
a = program["code"] == "depth"
qs = [" ".join(q.lower().split()) for q in bank["text"]]
fail = np.logical_and.reduce([d[x] != t["y"] for d in ds for x in ("B","V","X0","X1","P")])
assert (len(t["y"]),sum(fail),sum(a),sum(a & fail)) == (609,83,154,44)
rx = dict(board=r"\b(board|surfboard|skateboard)\b", step=r"\bstep(ping|ped|s)?\b",
          person=r"\b(body|him|her|himself|herself)\b", camera=r"\b(camera|viewer|lens|observer)\b")
bins = {k: a & np.array([bool(re.search(p,q)) for q in qs]) for k,p in rx.items()}
assert max(sum(bins.values())) <= 1
bins["rest"] = a & ~np.logical_or.reduce(list(bins.values()))
assert np.array_equal(sum(bins.values()), a.astype(int))
freq = Counter(qs[i] for i in np.flatnonzero(a))
top = max(freq.values())
second = sorted(freq.values(), reverse=True)[1]
rest = a & np.array([freq[q] < second for q in qs])
print("maxima", top, second)
print("key n groups errors error_groups dual dual_errors movable movable_errors")
for k, mask in {"all": a, **bins, "without_top_two":rest, "other_codes":~a}.items():
    dual = mask & (bank["h"] != 0)
    movable = mask & ds[0]["changed"]
    print(k, sum(mask), len(set(t["group"][mask])), sum(mask & fail),
          len(set(t["group"][mask & fail])), sum(dual), sum(dual & fail),
          sum(movable), sum(movable & fail))
PY
~~~
