# MQ62 · 区分读出方向和判断阈值

补充诊断，在训练已封存、目标采集未完成时登记。只解释固定读出在高像素上限上的行为，不选择新阈值、不校准参数、不改变主判据。输入为封存预测、既有姿态顺序、原图表示及对应训练答案，输出 diagnostics.json。

1. 计算 K 与各无环动作头的方向余弦。接近一表示增设训练目标后最终线性方向仍很相似。不能由此声称不同模型学到了相同表征。
2. 只对双候选 184 题，按身体侧答案乘以估计顺序定义动作画面位置代理。统计选第二位置的频数，以及连续分差区分两个位置的 AUC，平局半分。按两种估计顺序另列。这里没有独立的位置真值。若正负组为空就不估计 AUC。
3. 同时报告冻结标记分差 F。不同方法的分差尺度不同，不直接比较绝对均值。AUC 是排序诊断，不以追求更高分数为由移动决策边界。

沿用报告中的变量，P 是项目 Python。仅在评分后执行。

~~~bash
"$P" -B - "$BASE" "$MQ61" "$OUT" "$NEW4" "$NEW8" <<'PY'
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, "scripts")
from mq8_data import dump, digest
from mq16_fit import load
from mq23_transfer import verify
from mq25_score import sign
from mq61_score import array, read
from mq50_loss import contrast
base, prev, out, q4, q8 = map(Path, sys.argv[1:])
verify(out/"score", {"results.json": load(out/"score/seal.json")["results"]})
for d in ("fit", "predictions"):
    verify(out/d, load(out/d/"seal.json")["files"])
_, td, _, y = read(base, prev/"input", prev/"fit")
h = td["h"]
def auc(s, g):
    diff = s[g == 1, None]-s[g == -1][None, :]
    if diff.size == 0:
        return None
    z = float(((diff > 0).sum()+.5*(diff == 0).sum())/diff.size)
    assert abs(z-float(np.mean([np.mean((a > s[g == -1])+0.5*(a == s[g == -1])) for a in s[g == 1]]))) < 1e-10
    return z
def describe(s, label):
    return dict(n=len(s), true_second=int(sum(label > 0)), chose_second=int(sum(s > 1e-12)),
                mean=float(s.mean()), sd=float(s.std()), auc=auc(s, label))
result = {}
for key, p in (("q4", q4), ("q8", q8)):
    verify(p, load(p/"seal.json")["files"])
    assert digest(p/"seal.json") == load(out/"predictions/seal.json")["captures"][key]
    w = array(out/"fit"/(key+"_params.npz"))
    x = np.load(p/"states.npy", allow_pickle=False).astype(float).mean(1)
    z = (x-w["mu"])/w["scale"]
    pred = array(out/"predictions"/(key+"_high.npz"))
    scores = {k: z @ w[k] for k in ("K", "A", "S", "N", "Q")}
    scores["F"] = contrast(td[key])[:, -1]
    pred["F"] = array(prev/"fit"/(key+"_target.npz"))["F"]
    block = {}
    for k, s in scores.items():
        np.testing.assert_array_equal((sign(s)*h)[h!=0], pred[k][h!=0])
        block[k] = {g: describe(s[m], (y*h)[m]) for g, m in
                   (("all", h!=0), ("aligned", h==1), ("reverse", h==-1))}
        if k != "F":
            block[k]["cosine_to_K"] = float((w[k] @ w["K"])/(np.linalg.norm(w[k])*np.linalg.norm(w["K"])))
    result[key] = block
    print(key, "K", block["K"]["all"], "A", block["A"]["all"], "F", block["F"]["all"])
dump(out/"diagnostics.json", result)
PY
~~~
