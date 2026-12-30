# MQ165 方案 · 模型对左右提示的反应，和它自己认为的左右一致吗？

2026-12-30。接续 [MQ164](README.md)，目标仍是利用可靠的视觉证据把动作手映射到人物自身的左右。先用既有训练档案判断是否值得做下一次干预。本页只完成身份核对和覆盖统计，未测下面的相关性或新方法效果。

## 动机

[MQ84](../mq84_timing/README.md) 提前给出人物左右后，手题得分更高。[MQ85](../mq85_rename/README.md) 用代号也能提高得分，8B 改答还可能跟着 alpha 走。[本轮](README.md) 在局部图加四次检查没有稳定超过双配色代号。只看正确率无法区分三种情况。模型可能利用自己的左右判断，也可能跟着某个词走，还可能根本没有改变定位，只改变了输出强度。

假设模型看原图时更倾向于“右手”。在标记图上把同一只手描述成右手和左手，它对这只手的支持度是否也会改变？同样操作换成 alpha 和 beta 能否解释这种变化？这里测模型自己的行为，允许原图判断出错。

## 冻结后再看的量

1. 只保留历史双候选。同图同题的两配色分差统一为更倾向画面右边的手时为正，再取均值。h 为姿态估计右手在画面右边时的 +1，否则 −1。a 为 N 中 alpha 在画面右边时的 +1，否则 −1。E 是姿态侧别提示，X 反转左右，N 和 R 对调代号，L 不给代号或左右。沿用原工具和提示，不加入人工答案。
2. 定义 V=h(E−X)/2，W=a(N−R)/2。V 表示改称右手时的相对支持，W 表示改称 alpha 时的相对支持。D 取未标记原图在两种答案次序下对人体右手的平均分差。MirrorQA 用 MQ61 的 choice，HICO 用 MQ150 的原始双序分差。逐题核对 D 与原历史直答、图像身份和顺序。不能把 D 当成直接观测到的视线或腕选择。
3. 在同题同选项或同物名、相同 h、相同 L 画面选择方向的单元内，取不同图片的无序对。对比 D 和 V 的排序一致性，主量为各单元内 sign(Dᵢ−Dⱼ) × sign(Vᵢ−Vⱼ) 的平均，再给每个可比较单元同等权重。绝对差不超过 10⁻¹² 记零，保留分母。分开算 W 和 hL，报告 V 相对两者的差值，并补充相同单元内打乱 D 的分布。种子 20261230，10,000 轮，两个模型与两个来源各自报告。共图的成对比较不视为独立样本。
4. 逐题列入原训练覆盖统计，未匹配和同源数量单列。报告按题文或物名整组移除后的方向和全部双候选描述量。另固定 a 做敏感性核验。提前合并不同问题、事后放宽匹配、根据参考答案筛选单元都会破坏解释。记录极小组和识别限制。

## 已核对的可用量

只核对原始分差、颜色解码、两次采集重合的 N 和编号、可配组大小。两模型各有 312 张双候选图。下表按上述主条件初计，未加额外来源筛选。样本在两模型间重叠。

|来源|骨干|双候选|至少两图的单元|入组图|无序对|
|---|---|---:|---:|---:|---:|
|MirrorQA|4B|184|10|23|16|
|MirrorQA|8B|184|12|28|21|
|HICO|4B|128|28|106|188|
|HICO|8B|128|28|108|192|

MirrorQA 可配对很少，主要贡献是诊断。即使 V 与 D 比两项对照更一致，也只能说明响应存在关联，可能混有动作强度或视觉线索。若两模型、两来源均保留方向且没有单组主导，再检验固定视觉内容、只改左右词时的变化是否对修正错误有用。若与代号或动作强度相当，保留姿态解码与代号基线，结束这项解释。当前不安排新推理、训练或正式评测。

## 复现覆盖

设置 RUNS 指向历史训练运行父目录，从仓库根目录执行。需要 MQ16、61、83、84、85 原封存记录。输出为上表的计数。

```bash
python -B - "$RUNS" <<'PY'
from pathlib import Path
from collections import Counter
import sys
import numpy as np
sys.path.insert(0, "scripts")
from mq150_data import run, seal, load, array, same
from mq85_views import history
from mq86_decode import HISTORY
from mq77_inputs import MODELS
from mq77_policy import order
from mq83_score import BLIND
from mq30_data import plan
from mq83_predict import PRIOR
from mq8_data import read, digest
root = Path(sys.argv[1])
b = run(root, "85_rename")
seal(b/"blind", HISTORY)
capture = Path((b/"capture.path").read_text().strip())
assert capture.resolve().parent == b.resolve()
a = run(root, "83_mapping")/"blind"
seal(a, BLIND)
p = run(root, "61_route")/"input"
assert load(p/"seal.json", PRIOR)["files"]["target.npz"] == digest(p/"target.npz")
ids = array(p/"target.npz")["ids"]
pub = plan(run(root, "16_body"))[0]
for m in MODELS:
    old = history(run(root, "84_timing"), m)[4:]
    seal(capture/m, load(b/"blind/cost.json")[m]["seal"])
    new = read(capture/m/"scores.jsonl")
    assert len(old) == len(new) == 312
    start = 0
    for name in ("transfer", "mirror"):
        r = array(b/"blind"/(name+"_"+m+".npz"))
        info = array(a/(name+".npz"))
        ix, h = r["rows"], r["h"]
        end = start+len(ix)
        pre, post = old[start:end], new[start:end]
        same([item["arms"]["N"]["scores"] for item in pre],
             [item["arms"]["N"]["scores"] for item in post])
        same([item["alpha"] for item in post], r["alpha"])
        for source, k in ((pre,"L"),(pre,"E"),(pre,"X"),(post,"N"),(post,"R")):
            v = order([item["arms"][k]["scores"] for item in source])
            same(np.sign(v.mean(1))*h, r[k][ix])
        key = list(info["group"][ix]) if name == "transfer" else [
            (pub[i]["question"], tuple(pub[i]["options"])) for i in ids[ix]]
        groups = Counter(zip(key, h.tolist(), (r["L"][ix]*h).tolist()))
        nk = [k for k in groups.values() if k > 1]
        print(name, m, len(ix), "blocks/rows/pairs", len(nk), sum(nk), sum(k*(k-1)//2 for k in nk))
        start = end
PY
```
