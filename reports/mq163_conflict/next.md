# MQ164 方案 · 替换一只手后，模型的选择会跟着变吗？

2026-12-30。承接 [MQ163](README.md)，仍以人体参考系和动作归属为目标。下一步检验局部图是否为选择动作手提供独立证据。已经核实旧记录的覆盖量，尚未对新决策计分。只重放 [MQ86](../mq86_tiles/README.md) 已有公开训练来源的模型响应，无需新图、训练或 GPU。

## 直观例子

假设两块手部裁片为 A 和 B，B 看起来拿着杯子。先把 A 放左格、B 放右格，再交换位置。即使两次都选择 B，模型仍可能只是偏爱 B 的外观。用 AA 和 BB 重复图检查固定位置偏好。若只把右格从 A 换成 B 就增加选右的倾向，而只把左格从 A 换成 B 则增加选左的倾向，并且两种背景手下都成立，才把这次局部判断列作有支持的候选。重复图没有正确槽位，不能当作额外标注。

## 定义与可能的反例

同一问题与画布下，令 xAB、xBA、xAA、xBB 为每种排布合并两配色后的右格分差。MQ86 的 BA 已按候选逆映射，恢复格子坐标时必须反号。局部票 t=sign((xAB−xBA)/2)，正表示 B。只有下面四项最小值大于 10⁻¹² 时接受局部证据。

- t(xAB−xAA) 和 t(xBB−xBA) 检验固定左格时替换右格。
- t(xAB−xBB) 和 t(xAA−xBA) 检验固定右格时替换左格。

这等价于两个重复图读数都严格落在 AB 与 BA 之间且距端点足够远。四次比较并不独立。令 F=(xAB−xBA)/2，S=(xAB+xBA)/2。新判据要求 |F| 大于 max(|S−xAA|, |S−xBB|) 加容差。原换位一致近似要求 |F|>|S|。若重复图的读数只反映一般位置偏好，按同样的 |F| 或换位余量排序就可能达到同一成绩。该干预只能验证对手部图像替换的响应，背景、服饰和物品显著性仍可能主导，不能单凭这一点声称理解了动作。

## 已完成的无标签预查

按 MQ86 历史标记判断 L 与局部四输入融合的 C 比较。这里的 C 是 MQ86 局部判断，不是 MQ163 的几何冲突策略。双腕时 t 乘原姿态腕序得到人体左右。表中后四列均限于 C 与 L 明确冲突的行，且均未读取对应问答标注。

|面板和骨干|全部|双腕|冲突|换位一致|替换通过|都通过|两规则决定不同|
|---|---:|---:|---:|---:|---:|---:|---:|
|MirrorQA 手题 4B|240|184|31|14|8|4|14|
|MirrorQA 手题 8B|240|184|41|20|14|11|12|
|HICO 迁移 4B|242|128|17|10|8|6|6|
|HICO 迁移 8B|242|128|22|18|15|15|3|

HICO 8B 仅 3 张能区分两种判据。先在相同分母上核对覆盖，再看完整面板的结果。不要把同一问题的四个读数或两个模型计为独立图片。

## 计分前要锁定的比较

1. 重建 L 和 C，逐项复现历史结果。先固定冲突与所有输出，随后连接训练标注。主决策在冲突且通过替换时采用局部票，其他保留 L。主分母是 MirrorQA 240 道手题与 HICO 242 张迁移训练图。非双腕按历史回退。另看 MirrorQA 原 609 题与这 240 题的可核对交集，核实路由能否替代，再决定是否计入整合对照，不能假定历史 L 等于 Full。
2. 固定比较原 L、全换 C、换位一致、按 |F| 及 |F|−|S| 同额排序、同额随机与重复图错配。以同模型同面板内的其他双腕图片整对置换 AA 和 BB，保持左右次序，报告可用同物名或同题来源的比例、不可匹配行及随机期望。不能由训练答案决定供体。记录逐项是否等同和差异题数。用真实同图的重复状态比等额排序和错配多纠正了哪些判断，作为是否存在独立证据的直接检验。
3. 按既有人员和候选口径，MirrorQA 报侧别，HICO 报侧别与原 P 框联合命中，另列参考腕可验证部分。按原问题连通组或物名做 10,000 次配对重抽，种子 20261230。保留两模型各自的改对、误伤、共同错与成本。先看原标记，双腕用四个局部输入，只有冲突再读取四个重复输入。单列现有低成本启发式。分开核对前期 MQ86 的严格匹配与 MQ161 的距离筛选，不能互换分母。
4. 若新判据与简单排序结论相同、结果集中于极少数图片或无法跨来源复核，停止扩展这版判据。只有反事实替换的图像对应本身有稳定价值，才考虑用已有训练轨迹蒸馏一个是否需要复查的低成本模型。继续保留手脚腿与外部数据的原边界。

## 复现覆盖

仓库根目录设置 RUNS 为原训练运行父目录。仅需原盲预测与脚本，打印各行的分母和覆盖数。

```bash
python -B - "$RUNS" <<'PY'
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, "scripts")
from mq77_inputs import seal, MODELS, load
from mq77_policy import sign
from mq150_data import run, array
root = run(Path(sys.argv[1]), "86_tiles")/"blind"
pin = load(Path("reports/mq86_tiles/results.json"))["predictions"]
seal(root, pin)
print("MQ86", pin)
for name in ("mirror", "transfer"):
    for m in MODELS:
        d = array(root/f"{name}_{m}.npz")
        ix, h = d["rows"], d["h"]
        ab, rev = d["C_raw"].mean(2).T
        aa, bb = d["D_raw"].mean(2).T
        ba = -rev
        side = sign((ab-ba)/2)
        np.testing.assert_array_equal(side*h, d["C"][ix])
        np.testing.assert_array_equal(sign(d["C_raw"].mean(2)), d["C_separate"])
        strict = np.minimum((ab-aa)*side, (bb-ba)*side) > 1e-12
        strict &= np.minimum((ab-bb)*side, (aa-ba)*side) > 1e-12
        stable = sign(ab)*sign(ba) == -1
        pool = d["C"][ix]*d["L"][ix] == -1
        print(name, m, len(d["L"]), len(ix), int(pool.sum()),
              *[int((pool & group).sum()) for group in
                (stable, strict, stable & strict, stable ^ strict)])
PY
```
