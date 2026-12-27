# 换色动作的收益上限

MQ71 的事后诊断。主实验封存和计分后，才提出这个问题。以下计算使用训练答案，既不训练或部署，也不修改主结果。它只问现有两条作答路径最多能挽回多少错误。给定照片与已冻结的答案规则，单看首问和看两次后作答各有一个潜在结果。将两者的正确性差从高到低排列，取**恰好**与实际调用同样多的名额。这个不可部署的理想值仍依赖给定照片、首色、工具和读出，不是其他工具或研究方向的上界。

|范围与规则|可改题数|复查数|仅首问对|仅复查对|两路都错|实际对|理想上限|最多再改对|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|MirrorQA 有手形的持物题，J 4B|103|71|3|8|10|90|93|3|
|同上，J 8B|103|85|2|9|11|90|92|2|
|同上，R 4B|103|71|2|5|12|89|91|2|
|同上，R 8B|103|85|2|6|13|88|90|2|
|MirrorQA 所有双候选，R 4B|435|325|21|28|82|333|353|20|
|同上，R 8B|435|325|22|36|93|320|342|22|
|HICO 有手形的留出图，J 4B|95|71|7|11|13|75|82|7|
|同上，J 8B|95|72|9|6|19|67|76|9|

**当前策略能作用的 103 道题里，继续优化名单即使有完美信息也只能再多对 3 / 2 题。** 扩展到 435 道双候选后，原读出 R 下仍有 82 / 93 题两路都错。该计数逐模型统计，不代表两模型在同一批照片上同时答错。没有分离姿态、物体身份和视觉响应的各自责任。要扩大收益，应优先增加能改变这些答案的新观察，并保留同成本的直接与简单几何对照。所有记录见[汇总](ceiling.json)。

## 复现

按[主报告](README.md)完成评分，沿用同一组变量。在空白的 ceiling.json 目标下运行。仅在冻结预测后使用历史训练答案。

~~~bash
python -B - "$BASE" "$MQ61" "$MQ69" "$NEW" <<'PY'
import sys
sys.path.insert(0,"scripts")
from mq71_predict import sealed
from mq69_score import truth
from mq61_score import array
from mq8_data import digest,dump
from mq16_fit import load
from mq25_score import sign
from pathlib import Path
import numpy as np
base, source, old, out = map(Path,sys.argv[1:])
sealed(old,out)
assert digest(out/"predictions/seal.json")==load(out/"score/results.json")["predictions"]
_,info=truth(base,source,old)
summary={}
for tag in ("held","mirror"):
    geom=array(out/"geometry"/(tag+".npz"))
    v=geom["valid"]
    for k in ("q4","q8"):
        p=array(out/"predictions"/f"{k}_{tag}_hash.npz")
        b=array(old/"data"/f"{k}_{tag}.npz")
        w=array(out/"predictions"/f"{k}_weights.npz")["J"]
        g=np.tanh(geom["features"]/[.1,.1,.2])
        u=b["screen"][np.arange(len(v)),b["j"]]
        m=b["screen"].mean(1)
        h=b["h"]
        y=info[tag][0]
        for a,mask in (("J",v),("R",v),("full_R",h!=0)):
            first,second=u,m
            name=a
            if a=="J":
                first=u*(1+w[0])+g@w[1:4]
                second=m*(1+w[4])+g@w[5:8]
            else:
                name="R"
            ask=p[name+"_calls"][mask,1]
            one=sign(first[mask])*h[mask]
            two=sign(second[mask])*h[mask]
            np.testing.assert_array_equal(np.where(ask,two,one),p[name][mask])
            c=one==y[mask]
            d=two==y[mask]
            count=int(ask.sum())
            delta=d.astype(int)-c
            actual=int(np.where(ask,d,c).sum())
            bound=int(sum(c)+sum(sorted(delta,reverse=True)[:count]))
            assert bound<=sum(c|d) and bound>=actual
            record=dict(n=int(sum(mask)),only_first=int(sum(c&~d)),only_second=int(sum(d&~c)),
                        both_wrong=int(sum(~c&~d)),checks=count,current=actual,ceiling=bound,
                        room=bound-actual)
            print(tag,k,a,record)
            summary[f"{tag}_{k}_{a}"]=record
assert not (out/"ceiling.json").exists()
dump(out/"ceiling.json",summary)
PY
~~~
