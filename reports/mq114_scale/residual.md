# MQ114 · 原有方法的剩余错误

本页为看到[主比较](README.md)之后的描述统计，用于确定下一项诊断的范围。输入为相同 369 项训练决策和 [MQ80](../mq80_depth/README.md) 的历史深度记录。未增删评测题，也没有根据错题重新选方向、算法、阈值或部位。

## 先看全图几何 M

[分层结果](residual.json)中，数组按题数、4B 错题、8B 错题、同时答错、共同错误涉及的连通组排序。组数不可跨行相加。

|情况|题数|4B 错|8B 错|共同错|相关组|
|---|---:|---:|---:|---:|---:|
|缺可用双候选|118|58|52|24|20|
|有候选但无可执行测量|103|50|50|36|32|
|有测量但分差太小|12|4|4|2|2|
|已用全图几何|136|11|11|11|11|
|总计|369|123|117|73|63|

未执行测量的 103 题中，91 题属于前后方向，32 题两个模型均错。其余为交叉 4 题、其他 8 题。已经使用几何的 136 题共用一次姿态和固定规则，两个模型给出相同结果，不能当作独立复现。

## 再看已使用深度的基线

MQ80 已经处理过前后方向。按当时的题意分类，91 题中 67 题请求该工具，相机相对逆深度在两视图上同序的 64 题使用其排序，其余保留 M。这里用 K 指这个历史策略，避免和本轮 C 混淆。已逐题重建并对齐封存的 M、K 和关联组。K 在全部 609 道手脚腿题上的历史得分为 468 / 470。本次只重算其脚腿部分。

|情况|题数|4B 错|8B 错|共同错|相关组|
|---|---:|---:|---:|---:|---:|
|缺可用双候选|118|58|52|24|20|
|原几何已执行|136|11|11|11|11|
|使用深度|64|13|13|13|13|
|请求深度但证据不足|3|1|1|1|1|
|前后题未分配方向|24|11|15|10|9|
|其他|24|10|9|6|6|
|总计|369|104|101|65|58|

[第二次分层](prior.json)用相同数组顺序。K 在脚腿 369 题答对 **265 / 268**。使用深度的 64 题与原有几何 136 题不重叠，逐题核验严格复核对 K 的影响和对 M 的影响完全相同。相机远近无法直接确认人体朝向或行进方向。缺双候选 118 题中有 24 题共同答错，不能据此推断有 24 题一定可以通过恢复候选修好，也不能把这部分叫作人物定位真值。

## 复现

沿用主报告变量。第一段从封存的预测与训练白名单生成 residual.json，第二段增加 MQ80 与 MQ93 两个历史运行根目录生成 prior.json。两个输出均拒绝覆写。

~~~bash
python -B - "$MQ16" "$RUN" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, "scripts")
import numpy as np
from mq114_score import frozen, truth, dump
source, run = map(Path, sys.argv[1:])
d = frozen(run/"blind", (run/"blind.sha256").read_text().split()[0])
y = truth(source, d)
pair, active = d["h"] != 0, d["rule"] != 0
fields = dict(no_pair=~pair, unavailable=pair & ~np.isfinite(d["full"]),
              weak=pair & ~active & np.isfinite(d["full"]), active=active)
np.testing.assert_array_equal(sum(fields.values()), np.ones(len(y)))
both = (d["q4M"] != y) & (d["q8M"] != y)
def count(t):
    return [int(t.sum()), int(sum(t & (d["q4M"] != y))),
            int(sum(t & (d["q8M"] != y))), int(sum(t & both)), len(set(d["group"][t & both]))]
report = {}
for scope in ("all", "foot", "leg"):
    mask = np.ones(len(y), bool) if scope == "all" else d["part"] == scope
    report[scope] = {k: count(t & mask) for k, t in fields.items()}
    report[scope]["total"] = count(mask)
report["no_measure_by_code"] = {c: count(fields["unavailable"] & (d["code"] == c))
                                for c in np.unique(d["code"][fields["unavailable"]]).tolist()}
print(report)
dump(run/"residual.json", report)
PY
python -B - "$MQ16" "$RUN" "$MQ80" "$MQ93" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, "scripts")
import numpy as np
from mq114_score import frozen, truth, dump, array, seal
from mq80_score import FROZEN
from mq93_fit import design
source, run, depth, prior = map(Path, sys.argv[1:])
d = frozen(run/"blind", (run/"blind.sha256").read_text().split()[0])
seal(depth/"freeze", FROZEN)
seal(depth/"scored", "306f7300be6a9f085033886ae980de5fdf25118367eb6261db8b19bc9e1d7f0b")
c = array(depth/"freeze/cues.npz")
b = design(prior/"input")
take = b["part"] != "hand"
np.testing.assert_array_equal(d["ids"], b["ids"][take])
np.testing.assert_array_equal(b["group"][c["ix"]], c["group"])
directed = (d["code"] == "depth") & (d["h"] != 0)
np.testing.assert_array_equal(np.flatnonzero(take)[directed], c["ix"])
m = np.zeros(609, int)
m[c["ix"]] = c["C"]*c["mult"]
use = m[take] != 0
assert not np.any(use & d["use_M"]) and use.sum() == 64
request = np.zeros(609, bool)
request[c["ix"]] = c["mult"] != 0
bins = dict(no_pair=d["h"] == 0, measured=d["use_M"], depth_used=use,
            depth_failed=directed & request[take] & ~use,
            depth_unrouted=directed & ~request[take],
            other=(d["h"] != 0) & ~d["use_M"] & ~directed)
np.testing.assert_array_equal(sum(bins.values()), np.ones(len(d["ids"])))
old = {}
for k in ("q4", "q8"):
    z = array(depth/"scored"/(k+".npz"))
    np.testing.assert_array_equal(z["M"], b[k+"_M"])
    np.testing.assert_array_equal(z["C"], np.where(m, m, z["M"]))
    old[k] = z["C"][take]
    np.testing.assert_array_equal(np.where(use, m[take], d[k+"A"])-old[k], d[k+"A"]-d[k+"M"])
y = truth(source, d)
bad = [(v != y) for v in old.values()]
def count(t):
    both = t & bad[0] & bad[1]
    return [int(t.sum()), int(sum(t & bad[0])), int(sum(t & bad[1])),
            int(sum(both)), len(set(d["group"][both]))]
report = {k: count(v) for k, v in bins.items()}
report["total"] = count(np.ones(len(y), bool))
print(report)
dump(run/"prior.json", report)
PY
~~~
