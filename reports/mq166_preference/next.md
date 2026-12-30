# MQ167 接续 · 同一组人体测量，题意究竟提供了多少信息？

用于落实 [MQ166](README.md) 后的核心方法验证。以下仅完成无答案的覆盖核对，尚未拟合固定规则或计算新准确率。

## 核心方法和待证主张

保留以人体自身左右为输出的姿态辅助解码。先定位同一个人的两侧候选，按题意选择证据和方向。能直接测量时比较两侧，遇到踢球、持物等无法由测量直接回答的动作时，让模型在匿名标记间选择，再转回人体左右。缺少可靠候选时使用原流程的回退。需要解释的是，**同样的姿态证据，知道问的是抬高、落低还是弯曲，能多答对多少题？**

[MQ133](../mq133_ablation/README.md) 已显示在 609 道开发题上，几何与深度两项相对匿名标记合计净增 30 / 38 题。[MQ149](../mq149_full/README.md) 复测历史接触过的 1,107 题，Full 比单次直答高 8.22 / 9.39 / 9.94 个百分点，但比已有姿态方法 M 只多 4 / 4 / 5 题。前者混合了工具、题意、回退等多种贡献，后者不能支撑把新增补测作为主创新。MQ166 的训练也没有显示稳定增量。接下来优先分离题意选择的贡献。

## 已验证的覆盖

复用 [MQ138](../mq138_integrated/README.md) 的 609 道训练题和 MQ124、MQ79/80 的既有测量。全图几何有 150 道，含两道没有原双标记的腿题，所以比 MQ166 教学池多两道。深度有 64 道。其余 395 道固定不动。原始测量复算的 214 票逐题匹配三款模型的 Full。三者在这些题上共用同一回答，统计一次。

|路径和部位|题数|连通组|各折题数|原程序分布|
|---|---:|---:|---|---|
|几何，手|12|11|4 / 5 / 2 / 1|近膝 2、抬高 4、近腰 3、近脸 3|
|几何，脚|83|62|12 / 25 / 19 / 27|向上 48、向下 16、抬脚跟 19|
|几何，腿|55|50|8 / 16 / 18 / 13|向上 35、弯曲 9、向下 2、伸直 8、抬脚跟 1|
|深度，脚|50|38|17 / 7 / 7 / 19|正方向 46、负方向 4|
|深度，腿|14|13|3 / 3 / 3 / 5|正方向 14|

组数按行去重。深度题中固定取正方向与题意方向最多有 4 道不同，净增幅度上限为 4/609，约 0.66 个百分点。这是决策差异上限，无法说明 4 道中哪种判断正确。几何题应单列，脚题占比较高，另报去掉脚题后的差值。

## 下一轮固定比较

1. 保留原图、人物、部位、候选、工具调用、可用性阈值、路径和其余 395 道的预测。两组共享原路径准入已经使用的题意信息。控制组在比较测量时只知道路径、部位和测量结果。结论只涉及通过准入后使用具体动作词及方向的增量。
2. 原法沿用 MQ72 严格执行器与 MQ79 深度判定。几何观测按人体右减左取符号，不能再乘一次画面顺序。两侧有限且差值绝对值不低于原阈值才可用，弯曲 10 度、脚跟 0.15、其余 0.035。深度统一用原两次观测的稳定方向乘以画面到身体的映射 h。原法另乘题意方向，固定列不乘。深度列仅给原深度题。
3. 朴素对照按几何列原序依次取第一个可用测量，深度题优先用相机方向，全部取正。**主要对照**在每个路径和部位组合内，仅用另外三折训练答案学习一个固定的测量优先顺序和每列正负号，留出折执行时不读具体题文。按 MQ16 分组隔离，按键白名单解码。禁止用题号、来源、图像摘要、模板或原法选择的测量列作为特征。
4. 用子集动态规划求固定序列在训练侧的最优解。已挑列集合 S 决定哪些行仍无可用值。尝试每一未用列及其两个方向，得分为当前首次能判行的命中数加上扩大集合后的最优得分。全列用尽后余行未答计错。并列按原字段顺序，深度列排在深度路径首位，每列正号优先。保存各折列表，另以小例全排列验证。不同折绝不共享拟合列表。预测封存后才拼接计分。
5. 主比较报 214 题配对净增、改对、误伤、未答和差异数，另按完整 609 题报告占比变化。以原连通组配对重抽 10,000 次，种子 20261230，区间仅作开发诊断。拆分几何与深度、手脚腿、四折、去脚题及去掉最大题型“几何向上”后的结果，全量同时保留。区分固定顺序、固定方向与题意的差异，不把三款模型的相同票重复计数。确认图文输入和工具次数相同，另记对照训练的答案成本。
6. 不设启动门槛，直接用 CPU 完成这一项判别。若胜过训练得到的固定列表且去掉脚题后仍有收益，重点撰写按动作选择可验证证据的机制和边界。若只集中于脚或高频题型，结论限定到对应题型。若持平或下降，保留可复现的姿态解码与对照结果，放弃“题意选择产生额外收益”这一主张。三种结果都进入论文证据整理，停止围绕这批训练题迭代选择器。独立泛化仍需未见来源单独验证。

## 复现本次覆盖检查

从仓库根目录使用与 MQ166 相同环境，RUNS 指向历史归档父目录。只读取已有题面、身份、模型输出和测量。以下命令不训练或评分。

```bash
python -B - "$RUNS" <<'PY'
from pathlib import Path
from collections import Counter
import numpy as np,sys
sys.path.insert(0,"scripts")
from mq150_data import run, MIRROR, sealed, array, seal, same
from mq30_data import plan, components
from mq72_observe import FIELDS
from mq72_agent import CUT, execute
from mq138_lock import BASE
from mq161_evidence import depth_bank
from mq79_prepare import parse
from mq77_policy import sign
root=Path(sys.argv[1])
d,r,v=sealed(run(root,'138_integrated'),MIRROR)
p=run(root,'124_measure')
seal(p/'selected',seal(p/'blind',BASE)['selected'])
z=array(p/'selected/measures.npz')
ix=z["ids"].argsort()
ids=d["ids"]
for k in ("ids","sha","part","group"):
    same(d[k],z[k][ix])
q,idx,fold,part=plan(run(root,'16_body'))
same(components(q,idx)[ids],d["group"])
same(part[ids],d["part"])
same([q[i]["sha"] for i in ids],d["sha"])
bank=depth_bank(root)
rows=r['Full']
case=np.array([x['kind'] for x in rows])
same(case=='geometry',z['M'][ix]!=0)
cuts=np.array([CUT.get(k,.035) for k in FIELDS])
print('fields',FIELDS)
for key in ('geometry','depth'):
    for limb in ('hand','foot','leg'):
        mask=(case==key)&(part[ids]==limb)
        if not mask.any(): continue
        codes=[]
        for j in np.flatnonzero(mask):
            row=rows[j]
            if key=='geometry':
                code=z['code'][ix[j]]
                obs=z['obs'][ix[j]]
                assert execute(code,obs,True)==row["vote"]
                codes.append(str(code))
            else:
                _,xy,raw,h,pol=bank[d["sha"][j]]
                assert parse(q[ids[j]]["question"])[1]==pol
                assert h==z["h"][ix[j]]
                same(sign(raw)*h*pol,[row["vote"]]*2)
                codes.append(str(pol))
            same(v['Full'][j],[row['vote']]*3)
        u=z["obs"][ix[mask]]
        gap=np.abs(u[:,1]-u[:,0])
        use=np.isfinite(gap)&(gap>=cuts)
        print(key,limb,int(sum(mask)),len(set(d["group"][mask])),
              np.bincount(fold[ids[mask]],minlength=4).tolist(),
              dict(Counter(codes)),use.sum(0).tolist())
PY
```
