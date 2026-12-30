# MQ166 · 用可测量的题教模型在两种答案间选择

2026-12-30。接续 [MQ165](README.md)。本页固定下次低成本方法实验，附无答案覆盖核验。已核对可用输入，未训练或计分。沿用[人体空间推理计划](../../docs/plan/human_centric_spatial_reasoning_v1.md)的手、脚、腿范围。

## 先确定核心

暂定论文主体为**基于姿态的动作定位与人体左右解码**。先定位同一人物的候选肢体。能由题意和关节或深度计算时走既有测量，否则标记两个候选、交换颜色，让模型指出动作发生的位置，再按姿态顺序换算到人体左右。保留无法配对时的原有处理。工程底座固定为 [Full](../mq138_integrated/README.md)，[匿名标记、直接回答及简化流程](../mq133_ablation/README.md)都要保留。历史复测表明 Full 在三个模型上超过原图单答，[新增局部步骤相比已有姿态方法的增量很小](../mq149_full/README.md)。目前可主张的是流程可执行和历史效果，尚缺明确的独立方法贡献。

下一步只问一个问题。**在能直接测量的题上学到的偏好，能否帮助无法测量的题选择更可靠的答案？** 例如，题目问哪只脚抬得更高，姿态估计可以给出两侧踝高的差。当原图直答和标记判断相反，记录哪一条路径符合测量。对问“哪只脚踢球”的图，不把踝高当成踢球依据，只迁移两条路径出现分歧时的选择策略。这两类题的分布很可能不同，需要直接检验。

[MQ150](../mq150_trust/README.md) 用训练答案学习何时拒绝已出结果的工具，[MQ159](../mq159_nested/README.md) 检查有监督四图复查。本次测量结果只提供训练侧的弱偏好。学生只作用于原先就没有直接测量结果的双标记分支，评估是否能把工具的作用迁移到这些题。固定工具本身可能会错。不能把符合测量写成过程正确。

## 盲查结果

原 609 道训练题有 435 道可以直接画双标记。按 Full 路径划分，以下三行互斥。只有原图双序和匿名标记双配色明确选反时，才有可选的答案。

|路径|双候选|手 / 脚 / 腿|4B 分歧|8B 分歧|
|---|---:|---:|---:|---:|
|全图关节测量|148|12 / 83 / 53|66|79|
|深度判断|64|0 / 50 / 14|30|26|
|原双标记分支|223|172 / 35 / 16|65|101|

全图几何另有 2 道不具备原双候选，排除于教师池，仍按 Full 计入全量。原双标记分歧中，手脚腿为 41 / 16 / 8 与 74 / 19 / 8。可训练分歧却只有 0 / 4 道手题。手部主要检验从脚腿跨部位迁移。两个模型分别用自己的观察。四个留出折各有 58 至 80 和 68 至 85 道可训练分歧。历史归档有开发接触，交叉拟合不能恢复独立性。

## 最小训练与公平对照

1. 固定 MQ16 原四折。逐模型逐折，只从另外三折中读取两种测量分支的有效冲突。检查题文、来源、原图和连通组不跨折。对原双标记分支的留出图只读已有观察，其他路径保持 Full。不以文件名、题号、群组、部位、题文或答案作策略输入。
2. 记 A 为匿名双配色动作经人体映射的侧别，D 为原图双选项顺序合并的侧别。每条路径有两个均已定向到人体右为正的分差。令 r 为两数平均的绝对值，b 为两数半差的绝对值。r 衡量合并后强度，b 衡量换色或换序带来的波动。在 A 与 D 冲突的训练图中，测量符合 D 记 +1，符合 A 记 −1。测量只用于计算偏好，不可见时不产生伪标签。
3. 以四个量 rA、bA、rD、bD 为输入，训练折内按列中心化并除以总体标准差，常数列置零。加截距，最小化平方误差之和加不含截距的参数平方和。固定正则 1，不调参。分数大于 10⁻¹² 才换到 D，否则保留 A。主方法使用教师偏好，不用训练答案。首次筛查选择小模型以便检验监督信息本身。
4. 对照包括 Full、全换 D、原始分差较大者、只用两列 r 的同监督模型、同额随机、按骨干和训练折内测量类型打乱偏好、固定测量输出侧但打乱图像对应后再计算偏好。打乱各 1,000 次，种子 20261230。另将相同特征直接按原训练答案监督，单列人工答案访问，使用相同的教师冲突训练行。先锁定所有无答案预测，再逐折确认训练和留出行隔离，封存监督对照后才对照训练答案评估。
5. 在 609 道、原 223 道及 65 / 101 道分歧上报改对、误伤、未答、两模型共同错和手脚腿分解。单列腕序常见与少见情况。按原连通组配对重抽 10,000 次，留折外预测固定。部署时无法提前知道分歧，给全部 223 道双标记题补两次直答。每模型逻辑图文输入从 574 增至 1,020。比较同输入可用的对照，也单列原流程成本。
6. 若两模型的净收益都为正，且均优于不学习的同预算方法和打乱偏好的均值，才考虑在已有 HICO 持物记录上检验冻结迁移。效应与不确定性均照实报告。若几乎不改答或收益可由固定选择解释，保留 Full，停止此训练方案，不事后换部位、挑骨干或扩大模型。该试验只需已有 CPU 数组。

## 重放覆盖

从仓库根目录设置 RUNS 为历史任务父目录。核验 MQ16、69、138 的封存、题目身份、两路原始分差与原投票。下列程序不汇入问答答案。

```bash
python -B - "$RUNS" <<'PY'
from pathlib import Path
import sys,numpy as np
from collections import Counter
sys.path.insert(0,"scripts")
from mq150_data import run, MIRROR, sealed, seal, array, load, same
from mq161_evidence import COLOR
from mq77_policy import sign
from mq30_data import plan,components
from mq8_data import digest
root=Path(sys.argv[1])
d,r,v=sealed(run(root,"138_integrated"),MIRROR)
pub,idx,fold,part=plan(run(root,'16_body'))
ids=d["ids"]
same(d["sha"],[pub[i]["sha"] for i in ids])
same(d["group"],components(pub,idx)[ids])
same(d["part"],part[ids])
q=run(root,"69_agent")/"data"
meta=load(q/"seal.json",COLOR)
def source(name):
    assert digest(q/name)==meta['files'][name]
    return array(q/name)
ref=source("meta.npz")
ix=ref["ids"].argsort()
same(ref["ids"][ix],ids)
route=np.array([a["kind"] for a in r["Full"]])
for j,m in enumerate(["q4","q8"]):
    obs=source(m+"_mirror.npz")
    print(m,{k:x.shape for k,x in obs.items()})
    h=obs["h"][ix]
    dual=h!=0
    screen=obs["screen"][ix]
    same(h[dual],[a["order"] for i,a in enumerate(r["L"]) if dual[i]])
    same(sign(screen[dual].mean(1))*h[dual],v["L"][dual,j])
    direct=obs["direct"][ix]
    same(sign(direct.mean(1)),v["D"][:,j])
    if j==0:
        first=h
    same(h,first)
    print(m,"dual",sum(dual))
    train=dual&np.isin(route,["geometry","depth"])
    test=route=="original"
    same(train|test,dual)
    assert not (train&test).any()
    bad=v["L"][:,j]*v["D"][:,j]==-1
    for f in np.unique(fold):
        tr=train&bad&(fold[ids]!=f)
        te=test&bad&(fold[ids]==f)
        assert not (set(d["group"][tr])&set(d["group"][te]))
        print("fold",f,int(sum(tr)),int(sum(te)))
    for k in ["geometry","depth","original"]:
        use=dual&(route==k)
        print(k,int(sum(use)),len(set(d["group"][use])),Counter(part[ids[use]].tolist()),Counter(h[use].tolist()))
        conflict=use & (v["L"][:,j]*v["D"][:,j]==-1)
        print("conflict",int(sum(conflict)),Counter(part[ids[conflict]].tolist()))
        if k!="original":
            same(v["Full"][use,0],v["Full"][use,1])
            print("tool slots",Counter((h[use]*v["Full"][use,j]).tolist()),"diff",int(sum(v["Full"][use,j]!=v["L"][use,j])))
            print("per fold",Counter(fold[ids[use]].tolist()))
PY
```
