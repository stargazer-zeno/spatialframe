# MQ115 · 两个模型为何会一起答错更多题

这是看到[主结果](README.md)后的描述分析。用同一批封存决策核对已存在的低调用量策略，不在此处改变选择规则。输入为 369 道原生训练题的历史预测与新视图封存，输出为[共同错误和配对差](joint.json)。数组按“两者都错、只有一个模型对、两者都对”排列。

## 共用一条姿态规则的影响

K 为历史几何与深度策略，原 118 道缺双候选的题直接回答。V 在这 118 道先采用单侧判断，无法使用时再按题面补双侧，仍不可用才直答。其余 251 道原样保留。

|范围|题数|K 同错 / 一对 / 同对|V 同错 / 一对 / 同对|4B 净增|8B 净增|
|---|---:|---:|---:|---:|---:|
|原来只有一条完整线段|44|6 / 22 / 16|14 / 0 / 30|+3|+3|
|前组以外成功补对|23|4 / 13 / 6|7 / 2 / 14|0|+5|
|其余缺候选题|51|14 / 27 / 10|14 / 27 / 10|0|0|
|缺候选小计|118|24 / 62 / 32|35 / 29 / 54|+3|+8|
|全部脚腿题|369|65 / 75 / 229|76 / 42 / 251|+3|+8|

在 44 道单侧题上，两种模型使用完全相同的可见性规则。共同错误增加 8 题，共同答对也增加 14 题。另 23 题的共同错误净增 3 题。共享判断会让两个骨干的成败更相关。这里的共同错误是两种预测同时答错的次数，不代表总体准确率下降。

## 低调用量对照

下表在 369 题全量比较 V，方括号为连通组重抽的 95% 百分点区间。V 与 S 的图文调用样本数相同，差异只来自上表第二组。V 对 K 的净增幅度与旧 MQ66 的 V 对 F 相同，因为新增深度和几何只改变其余 251 题。

|参考|4B 改对 / 改错|4B 百分点|8B 改对 / 改错|8B 百分点|
|---|---:|---:|---:|---:|
|K 原策略|19 / 16|+0.81 [−2.49, 3.95]|18 / 10|+2.17 [−1.06, 5.22]|
|P 优先补对|5 / 4|+0.27 [−1.37, 1.84]|4 / 4|0 [−1.58, 1.43]|
|S 仅用单侧|7 / 7|0 [−2.01, 1.96]|9 / 4|+1.36 [−0.89, 3.67]|

保留 V 和 S 作低成本对照。现有结果无法区分单侧完整性、实际可见性、动作语义和人物识别。后续须核查第三种模型对原有路线的依赖，并把共同使用姿态规则的题从独立模型证据里分出。

## 复算

用主报告中的 RUN、MQ16，原样生成 joint.json，不覆写历史。

~~~bash
python -B - "$MQ16" "$RUN" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, "scripts")
import numpy as np
from mq115_score import frozen, truth, paired, dump
base, run = map(Path, sys.argv[1:])
d = frozen(run/"blind", (run/"blind.sha256").read_text().split()[0])
y = truth(base, d)
s = d["side"] != 0
q = d["question"] & ~s
other = d["gap"] & ~(s | q)
np.testing.assert_array_equal(s.astype(int)+q+other, d["gap"].astype(int))
result = {}
for name, mask in dict(all=np.ones(len(y), bool), gap=d["gap"], single=s,
                       added=q, rest=other).items():
    sub = {}
    for arm in ("K", "S", "P", "V", "A"):
        hits = sum((d[k+"_"+arm][mask] == y[mask]).astype(int) for k in ("q4", "q8"))
        sub[arm] = np.bincount(hits, minlength=3).tolist()
    for k in ("q4", "q8"):
        z = d[k+"_V"]
        sub[k] = {}
        for arm in ("K", "P", "S"):
            sub[k][arm] = paired(d[k+"_"+arm][mask], z[mask], y[mask], d["group"][mask])
        np.testing.assert_array_equal(z[other], d[k+"_K"][other])
    print(name, sub["K"], sub["V"], *(sub[k]["K"]["net"] for k in ("q4", "q8")))
    result[name] = sub
dump(run/"joint.json", result)
PY
~~~
