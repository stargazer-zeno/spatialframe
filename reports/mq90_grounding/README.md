# MQ90 · 重新选择物品框能修复多少持物侧错误？

这份报告用 HICO 训练照片检验是否值得训练物品归属模型。先看[给定框协议](protocol.md)和[检测前补充方案](detection.md)，再对照[原始统计](summary.json)、[独立复算](check.json)、[自动检测](auto.json)与[论文取舍](method.md)。

**停止在现有候选上训练物品重排器，保留双配色动作选择与姿态解码。** 迁移组 242 张里，使用检测最高分框的 4B 答对 190 张，8B 答对 185 张。即使知道每题答案，固定腕点和判手规则再换框也最多各补 5 张。上限 195 / 190，原 Agent 为 195 / 178，另一个等图文输入的中性代号方案已到 195 / 189。这里的上限只约束这套候选和重排操作。

![从全组到可挽回样本，以及四项干预相对原方案的差](effects.svg)

## 1　归属和选手是两个环节

例子是“这个人用哪只手拿杯子”。画面有多只杯子时，模型需要找到属于该人的那一只。即使找对了，杯子框也可能同时靠近两手。我们冻结人物、姿态和回退，仅替换双腕条件下的动作选择。

三组互不重复，422 张图的文件名、LFS 摘要与大小、JPEG 尺寸、人物和旧预测均核对成功。沿用 HAKE 单侧持物标注为答案代理，Halpe 关联人物。422 项均回连唯一目标，无目标框按同名同坐标跨人物复用的记录。其他人物框不足以在仅有预测的档案里独立复核该标记。原样本已排除部分重叠持物关系及同人同名的冲突。多框来自该图所有人物和动作的同名交互标注，精确去重。单框无法证明画面中只有一个实例。所有数据已用于探索，四格按条件平衡，合计数不代表自然频率。

|已曝光训练组|照片 / 物名|双腕 / 单腕 / 直答|同名多框|另一框与目标重叠低于 0.5|其中两框指向不同手|
|---|---:|---:|---:|---:|---:|
|[来源](../mq57_factor/README.md)|112 / 28|84 / 26 / 2|79|25|5|
|[迁移](../mq60_transfer/README.md)|242 / 25|128 / 65 / 49|175|48|10|
|[四格](../mq87_crossed/README.md)|68 / 17|56 / 11 / 1|42|8|1|

迁移与来源物名互斥。四格照片独立，17 名都已出现。合并只认 53 个字面物名。主差按物名整组配对重抽 10,000 次，种子 20261227，百分位区间描述本批训练记录的波动。小组多且数量不均，另列物名等权和删一名统计。两骨干共用几何信息。

**参照**　4B 为 Qwen3.5-4B，8B 为 Qwen3-VL-8B-Instruct。L 在原图两腕处画环，互换颜色后对齐两次动作选择分差，按姿态将位置还原为身体左右。仅有一只可靠腕就取该侧，无可区分双腕且非单腕时用双序直答。E 提前写入测量侧别，N 使用中性代号，二者见 [MQ84](../mq84_timing/README.md)。D 为全图双序直答。L 统一沿用 [MQ83](../mq83_mapping/README.md) 和 [MQ87](../mq87_crossed/README.md) 记录。

**干预**　T 给定关联目标框。P 在相同物名中找框中心离人物框中心最近的物品。U 仅当所有候选一致支持同一手时替换。S 取最高分检测框。每个物品先比两腕到矩形的距离，再比到中心的距离。双腕需在图内、置信均至少 0.5、横坐标不同。缺失、必要比较平局或 U 不一致均沿用 L。全量不删题。S、P、U 的自动版共用一次检测。T、标注 P、标注 U 使用特权输入。

## 2　换框的真实空间

以下每格均为答对张数，按 4B / 8B 排列。参考框的最佳归属并不保证最近腕正确。

|规则|来源 112|迁移 242|四格 68|
|---|---:|---:|---:|
|D 全图直答|67 / 56|159 / 129|38 / 34|
|L 原 Agent|90 / 82|195 / 178|58 / 54|
|E 提前写入左右|—|193 / 177|56 / 57|
|N 中性代号|—|195 / 189|54 / 59|
|T 关联框|90 / 88|192 / 190|59 / 59|
|P 标注框|90 / 88|187 / 185|58 / 59|
|U 标注框|91 / 88|189 / 187|58 / 58|
|S 最高分检测框|86 / 82|190 / 185|55 / 52|
|P 检测框|84 / 80|184 / 179|59 / 56|
|U 检测框|87 / 82|192 / 179|57 / 53|

主组按双腕 128 张单看，L 答对 108 / 93，T 都答对 105。相同几何决策替换了能力不同的动作选择器，导致总分变化异号。T 对标注 P 两者均改对 6、误伤 1，配对差 +2.07 [0.00, 4.00] 个百分点。10 张远离目标且手票相反的照片横跨 7 个物名。第二条筛选成立，触发真实检测。T 对 L 只在 8B 净增，且该模型对 N 仅多 1 张。即使事后在 T 和 L 中任选，4B 也只能由 195 增至 201，8B 由 178 至 199。

|迁移组相对 L|4B 改对 / 误伤|4B 差及区间，百分点|8B 改对 / 误伤|8B 差及区间，百分点|
|---|---:|---:|---:|---:|
|T|6 / 9|−1.24 [−4.17, 1.62]|21 / 9|+4.96 [0.00, 9.77]|
|S|7 / 12|−2.07 [−5.83, 1.14]|18 / 11|+2.89 [−2.29, 7.55]|
|P 自动|6 / 17|−4.55 [−7.61, −1.79]|15 / 14|+0.41 [−4.31, 4.53]|
|U 自动|5 / 8|−1.24 [−4.04, 1.43]|10 / 9|+0.41 [−3.93, 4.00]|

8B 的 S 对 L 按物名等权为 −5.47 个百分点，微平均为 +2.89。删去任一物名后净增最少 3 题。大组、小组赋权直接影响结论，不能按图片净增宣称跨物名可靠。S 在四格组两模型均退。没有自动策略通过预设的两模型迁移与压力条件。

## 3　哪些错误能由训练选框器修复

全 422 张单名检测中 30 张无保留框，338 张至少一个框覆盖目标，296 张最高分框覆盖目标。覆盖按 IoU ≥ 0.5，分母保留漏检。迁移组对应 9、203、179。迁移组有 128 张可替换，120 张同时有自动框，49 张有多框，26 张框间手票不同，只有 5 张最高分手票错且另一票对，覆盖 5 个物名。其余 21 张分歧图已经选对手。重排没有达到至少 8 张、4 名的条件。

- 只换框的后见上限以 S 为起点，最高分和手票均无平局。两个模型的 5 个可挽回样本完全相同。若放宽到可在 L 和任一检测框之间选择，最多挽回 L 的 8 / 21 个错误，4B 要达到净增 8，需全收且零误伤。这个放宽后的上限也没有给出可部署的选择信号。
- **结果后诊断**　120 张中 S 的手票有 25 张错，12 张最高分框已覆盖关联目标，13 张未达到覆盖阈值。把框直接替换成标注目标也仅修正其中 4 张。上述可挽回的 5 张中，2 张存在同时覆盖目标且投正确手票的备用框，另 3 张只能靠未达到重叠阈值的框选对手。这不证明替代框一定属于其他物体，说明单看手侧得分不足以验证定位。
- 迁移组有参考双腕时，少见序共 28 张，T 对 L 净差 −1 / +4，常见序 110 张为 −1 / +7，参考序未知 104 张为 −1 / +1。手票的正确性也会受腕点位置和侧别估计影响，本轮无法逐项归因。

## 4　预算与复核

仅新增本地 Grounding DINO tiny 检测。单卡 A100 80 GB，模型初始化 5.807 秒，含读图和后处理的检测循环 78.013 秒，峰值 Torch 分配 2024.67 MiB。每图一次，fp32，种子 20261227，版本和权重修订号见[记录](auto.json)。用已有 RTMW 与双配色响应模拟干预。L 合计 422 次姿态、640 个图文输入，D 为 844 个图文输入。自动对照全额另计 422 次检测。没有实测新的端到端时延或训练成本。

在打开本次计分文件前封存几何票，在自动计分前再次独立封存。历史答案为已曝光训练信号，HAKE 匹配本身用到交互状态，不能视为盲测。首轮计分误将来源组按画面横轴排列的腕点当成解剖顺序。依据原始 left 索引校正并重算，少见序由 112 修正为 56。仅来源与合并的参考序分层有变，主表和门槛未变。保留两次输出。独立复核 2,928 项历史回答、1,266 项几何票、2,532 项分模型判决和 48 个区间。另逐图复核自动干预票及回退。

## 5　复现与文件索引

下列变量指向已有、版本匹配的训练目录。需要 HAKE、Halpe、HICO 训练文件、MQ23/57/60/83/84/87 运行档案以及模型目录。JPEG 按文件名平放于 HICO。RUN 为新建目录，与三份命名以 _mq83_mapping、_mq84_timing、_mq87_crossed 结尾的运行档案同级。公开仓库保留代码、汇总和校验摘要，逐题证据、旧预测和权重另存。只有 Git 无法独立运行以下全流程。

[几何规则](../../scripts/mq90_rules.py)由[输入核对](../../scripts/mq90_inputs.py)调用。[计分](../../scripts/mq90_score.py)输出主表，[复算](../../scripts/mq90_check.py)从原预测矩阵、候选和计分标签独立校验。分析使用 Python 3.10.22、NumPy 1.26.4、Pillow 12.3.0。

~~~bash
set -euo pipefail
mkdir "$RUN"
python -B scripts/mq90_inputs.py "$HAKE" "$HALPE" "$HICO" "$MQ57" "$MQ60" "$MQ83" "$MQ84" "$MQ87" "$RUN/locked"
python -B scripts/mq90_score.py "$RUN/locked" "$MQ23" "$MQ57" "$MQ60" "$MQ87" "$RUN/corrected"
python -B scripts/mq90_check.py "$RUN/locked" "$RUN/corrected" "$RUN/check.json"
python -B - "$RUN" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
assert json.loads((p/"corrected/summary.json").read_bytes())["gates"]["allow_detector"]
data = json.loads((p/"locked/evidence.json").read_bytes())
with (p/"requests.json").open("x") as f:
    json.dump([{k: r[k] for k in ("file","name","size","sha")} for r in data], f, sort_keys=True)
PY
~~~

[单卡检测](../../scripts/mq90_detect.py)只读单物名请求、原图和固定模型。在已获配且只暴露一张空闲卡的节点运行。使用 Python 3.10.21，Torch 2.6.0+cu124，Transformers 5.14.1，NumPy 2.2.6。

~~~bash
HF_HUB_OFFLINE=1 python -B scripts/mq90_detect.py "$RUN/requests.json" "$HICO" "$MODELS" "$RUN/capture"
~~~

回到分析环境。[回放](../../scripts/mq90_replay.py)对检测做去重与决策，[自动计分](../../scripts/mq90_auto.py)核验每张手票、覆盖及上限，[作图](../../scripts/mq90_chart.py)生成主图，[测试](../../tests/test_mq90_grounding.py)覆盖极端输入和筛选条件。

~~~bash
set -euo pipefail
pin=$(sha256sum "$RUN/capture/seal.json" | cut -d' ' -f1)
python -B scripts/mq90_replay.py "$RUN/requests.json" "$RUN/capture" "$pin" "$MQ57" "$MQ60" "$MQ87" "$RUN/replay"
pin=$(sha256sum "$RUN/replay/seal.json" | cut -d' ' -f1)
python -B scripts/mq90_auto.py "$RUN/locked" "$RUN/corrected" "$RUN/replay" "$pin" "$RUN/auto.json"
python -BI scripts/mq90_chart.py "$RUN/corrected/summary.json" "$RUN/auto.json" "$RUN/effects.svg"
python -B -m unittest discover -s tests -p 'test_mq90_grounding.py' -v
~~~

结果后的覆盖诊断可单独复算。

~~~bash
python -B - "$RUN" <<'PY'
from pathlib import Path
from collections import Counter
import json,sys
sys.path.insert(0,"scripts")
from mq23_join import iou
root=Path(sys.argv[1])
def read(k):
    return json.loads((root/(k+".json")).read_text())
rows,raw,det,truth=map(read,("locked/decisions","locked/evidence","replay/decisions","corrected/labels"))
z=Counter()
for r,v,d,t in zip(rows,raw,det,truth,strict=True):
    if r["panel"]!="transfer" or not d["votes"]: continue
    assert d["top"]==0 and 0 not in d["votes"]
    y=t["y"]
    a=[iou(b,v["obj"])>=.5 for b in d["boxes"]]
    z["eligible"]+=1
    z["top_hit" if a[0] else "top_miss"]+=1
    if d["votes"][0]==y: continue
    z["wrong"]+=1
    z["wrong_hit" if a[0] else "wrong_miss"]+=1
    if y in d["votes"]:
        z["can_rerank"]+=1
        z["fix_hit" if any(u and w==y for u,w in zip(a,d["votes"])) else "fix_miss"]+=1
    if r["T"]==y:z["target_correct"]+=1
print(z)
PY
~~~
