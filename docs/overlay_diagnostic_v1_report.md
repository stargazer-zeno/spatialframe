# 提示说明与真实框点叠图对照：最终分析

用途：报告九组固定开发对照的真实结果及适用边界。使用：结合冻结协议、原始预测和实际输入图像复核。输入为已接收32对开发问题及同一模型；输出为可复算比较，不产生新标注。

## 结论

**把相同框点真正画到输入图片上，本轮观察到小幅收益，主要发生在画面左右；身体左右问题没有因此解决。** 完整叠图VD为37/64（57.8125%），原基线A为34/64（53.125%），净多答对3题。相对原基线，两题均正确仍为9/32；不能把单题的改善说成配对能力已提升。

更严格的同提示比较V0→VD，从32/64提高到37/64：纠错6题、致错1题，净+7.8125个百分点。7个对错变化全部是screen题，body正确率保持13/32、逐题对错状态不变；这不等于身体题输出内容完全相同，格式敏感性结果见下文。这支持“视觉标记在这批样本上帮助了画面几何判断”的解释；不能据此断言模型内部采用了哪一种计算机制。

“信息增加后肯定更好”仍不能成立：完整叠图VD再加完全相同的数值成为H，准确率从57.8125%降到54.6875%。本轮数据表明信息表达方式重要，但固定模型不会保证正确利用新增或重复信息。

## 全部预定结果

九组各64题，包含body/screen各32题；每个来源一对独立问题。576条dev均有完整预测记录，其中569条为合法left/right回答、7条为带代码围栏的格式失败；unknown和推理失败均为0。V0有3条格式失败，R有2条，VC/VD各1条，其他组为0；全部按冻结规则计错，主结果未放宽解析。之前九组36条训练smoke全部通过。

|组|实际条件|整体正确率|body正确/32|screen正确/32|两题均正确/32|
|---|---|---|---|---|---|
|A|原图、原提示（复跑）|34/64，53.125%|15|19|9|
|D|原图＋数值框点、原提示（复跑）|31/64，48.4375%|13|18|7|
|V0|原图、清晰字段/图例/参考系说明|32/64，50%|13|19|6|
|T|原图＋数值框点、同V0说明|32/64，50%|14|18|7|
|R|同T，再加明确的画面横坐标比较规则|34/64，53.125%|12|22|8|
|VB|实际叠红色目标框、同V0说明|35/64，54.6875%|14|21|9|
|VC|实际叠目标＋蓝色主体框、同V0说明|35/64，54.6875%|13|22|8|
|VD|实际叠目标＋主体＋黄色匿名肩/髋点、同V0说明|37/64，57.8125%|13|24|9|
|H|与VD完全相同的叠图＋数值、与T相同提示|35/64，54.6875%|14|21|8|

[完整指标](../artifacts/overlay_diagnostic_v1/results/metrics.json)含每组区间、13项预定比较、body/screen、配对转移及成本。[逐题核验页面](../artifacts/overlay_diagnostic_v1/results/review.html)展示实际模型输入PNG与全部原始输出；改善/退化筛选特指V0→VD。

## 哪些解释得到支持

1. **清晰解释字段，并未单独带来稳定改善。** D→T净多对1题（8纠错、7致错）；screen仍为18/32。A→V0只改提示，总体反而少对2题。提示确实影响结果，但“解释更长/更清楚”并不等于已经修好。
2. **明确比较规则有局部作用，但执行仍不可靠。** T→R的screen从18/32升到22/32，body从14/32降到12/32。32道screen题所给坐标的算术关系均与既有审核答案一致，但R仍有10题未通过：9条合法回答的左右判断错误，另1条格式失败且围栏内的左右内容也错误。因此相关信息和计算指令已提供，仍不足以保证模型答对；不能把所有错误直接归为“模型完全没看到信息”。
3. **叠图的主要收益集中在画面几何。** 在提示逐字相同的V0→VB→VC→VD顺序中，screen正确数19→21→22→24；整体净变化依次+3、0、+2题。这个固定添加顺序不等于各信息成分在所有组合下的独立效应。V0→VD的body正确率均13/32，仍有19题计错。严格评分逐题对错状态相同，但V0有3条body格式失败、VD有1条；不能因此宣称答案内容完全没变。
4. **相对原基线的body下降不能归咎于叠图。** A的body为15/32，V0已降到13/32，VD仍为13/32。下降在改变提示时已出现；完整叠图没有提高body正确数。匿名点也没有提供身体左/右身份，不能把它们的画面位置直接当成解剖侧别。
5. **叠图与数值并用不一定互补。** VD→H修复1道body题的格式（围栏内原有的侧别内容本就正确），却致错3道screen题，净少对2题；但从数值条件T出发加叠图，T→H仍净多对3题。需要区分比较起点，不能只选有利的一项。

## 增益有多确定

所有区间按source_group聚类bootstrap 2000次，seed=20260920；数值为百分点。32对来源的样本规模较小，多组探索性比较未做多重比较校正。

|比较|纠错/致错|整体净变化及95%区间|配对净变化及95%区间|
|---|---|---|---|
|V0→VD，同提示下加完整叠图（主要比较）|6 / 1|+7.8125，区间[0, +15.625]|+9.375，区间[−3.125, +25]|
|A→VD，相对原始实际基线|10 / 7|+4.6875，区间[−6.25, +17.1875]|0，区间[−18.75, +18.75]|
|T→R，明确画面计算规则|8 / 6|+3.125，区间[−7.8125, +14.0625]|+3.125，区间[−12.5, +18.75]|
|T→H，相同数值提示加叠图|4 / 1|+4.6875，区间[−1.5625, +10.9375]|+3.125，区间[−6.25, +12.5]|
|VD→H，相同叠图加数值|1 / 3|−3.125，区间[−9.375, +1.5625]|−3.125，区间[−15.625, +6.25]|

主要单题区间下界碰到0，原基线比较区间跨0；可以报告本批样本上的正向观察，不能声称已经证明稳定优于基线。现有dev已被查看，标签来自机器辅助审核，evidence_verified=false；本轮不是独立final或训练收益验证。

## 格式问题与事后敏感性检查

主表始终使用原严格JSON评分，不修复模型输出。为区分格式与左右判断，另外登记事后检查：仅去掉准确匹配的外层Markdown JSON围栏，再使用原严格解析器；不改内容、不使用gold决定如何解析、不覆盖原始预测。结果见[格式敏感性记录](../artifacts/overlay_diagnostic_v1/formats_verification.json)。

|组|主评分正确数/64|仅去围栏后的内容正确数/64|
|---|---|---|
|A / D|34 / 31|34 / 31|
|V0 / T / R|32 / 32 / 34|34 / 32 / 34|
|VB / VC / VD / H|35 / 35 / 37 / 35|35 / 36 / 38 / 35|

7条格式失败中，4条围栏内的侧别内容正确、3条本身也判断错误。同提示V0→VD的增益从主评分的+5题变成内容检查的+4题：screen仍净+5题，body内容净少对1题。该body题为mq_26812d2fb7e63d1c1a9b_body，V0围栏内为正确left，VD为错误right。VD→H在去围栏后body内容完全相同，整体净少对3题。由此，画面左右的叠图收益仍在，身体侧别没有改善，“加数值必然更好”仍不成立；这些事后数值不能替换预先登记的主指标。

## 四个实际案例

以下是助手对实际输入叠图的开发复核，不修改审核标签，也不产生独立人体定位证据。原始回答在页面中逐组可查。

- **[婴儿握遥控器](../artifacts/overlay_diagnostic_v1/results/review.html#mq_1ba32801a4abd75c80a3_screen)：加匿名点后纠正。** 目标中心x=268.8，双肩中点x=336.89，应为画面left。V0、VB、VC均答right，VD答left，H保持left；R也答对。成人与婴儿都接触遥控器，叠图明确了这道题所指的婴儿手及肩点。观察到点的加入伴随纠正，不把“此前一定绑错人物”作为已证实原因。
- **[白背心男子握飞盘](../artifacts/overlay_diagnostic_v1/results/review.html#mq_d5bcc0ce31140582a79b_screen)：加点反而致错。** 目标中心x=284.08，双肩中点x=274.91，应为right，差约9.17像素。V0、VB、VC答right，VD改为left，H也为left。这是V0→VD唯一的退化题；靠近中线是可复核的图像特征，但尚不能确定模型为何翻转。
- **[白衣击球者抬鞋](../artifacts/overlay_diagnostic_v1/results/review.html#mq_54add6f1444e6ffcd1ee_screen)：数字重复信息带来退化。** 目标中心x=332.8，双髋中点x=352.005，应为left。VD答left，H在相同PNG上增加数值后改答right；T和R也答right。此例直接说明“数值已经给出”或“再重复给一遍”不保证正确利用。
- **[左侧7号运动员击掌](../artifacts/overlay_diagnostic_v1/results/review.html#mq_bedcc2cdf2732e8eb62e_screen)：明确公式仍未正确执行。** 目标中心x=236.8，双肩中点x=166.825，应为right。T答right，增加计算规则后的R反而答left；VD/H均答right。只能确认规则条件下的输出与数值关系不符，无法仅凭最终答案区分算术、任务识别或图像判断中的内部原因。

## 实验与验证完整性

- [冻结协议](../artifacts/overlay_diagnostic_v1/protocol.json)及[输入哈希清单](../artifacts/overlay_diagnostic_v1/inputs.json)在本轮dev推理前固定。原图不改写，派生同尺寸PNG；红框目标、蓝框主体、黄点匿名肩/髋。无身体侧别、答案、箭头或新增坐标数字。每题只输入一张图，独立调用，不读取配对题/答案或审核文本。
- V0/VB/VC/VD提示逐字相同；T/H提示逐字相同；VD/H使用完全相同PNG。先检查真实HF视觉张量确实随叠图变化，再核查全部dev逐题视觉token数一致、公平比较组输入token数一致。叠图改动了框线/点所在像素，因而不是严格的“原图像素完全保留且只增信息”。
- 同一官方Qwen3.5-4B快照、bfloat16、无adapter、greedy、thinking disabled、max_pixels262144、max_new_tokens64、seed20260920。模型元数据、分片元数据和依赖版本与上一轮一致；A/D共128条原始回答逐字复现上一轮，差异0条。
- 正式结果全部来自GPU2的一套运行：[执行索引](../artifacts/overlay_diagnostic_v1/execution.json)、[完整来源](../artifacts/overlay_diagnostic_v1/results/run_index.json)。已完成全部9×4训练smoke和9×64开发预测。GPU任务结束后按事先登记的整套完成规则停止自己的CPU备用任务，保留23条训练smoke预测和中断状态，CPU dev为0条，未混入主结果；见[CPU部分记录索引](../artifacts/overlay_diagnostic_v1/cpu_partial_index.json)及[选择记录](../artifacts/overlay_diagnostic_v1/selection.json)。
- [指标复验](../artifacts/overlay_diagnostic_v1/results_verification.json)重新解析raw JSON、逐项复算全部区间/转移并独立核对整数正确数、完整输入哈希及源码快照。50项完整单元测试通过，见[日志](../artifacts/overlay_diagnostic_v1/tests.txt)。
- [浏览器验证](../artifacts/overlay_diagnostic_v1/browser_verification.json)通过64题、128张实际图片解码、筛选及只读性检查。截图发现服务器缺中文字库后，仅增加用户级文泉驿字体并复验真实字体使用及中文截图；原检查/截图保留，[字体来源与SHA](../artifacts/overlay_diagnostic_v1/browser_font_setup.json)可查，未安装系统包。

资源仅为本次运行观测：九组dev共输出8091 tokens，逐题推理耗时合计约580.28秒（不含加载、GPU排队、CPU备用及核验）；PyTorch已分配峰值约8.60–8.69GiB。V0/VD输入token总数均31202，T/H均38240。按固定顺序运行、期间有独立CPU备用任务，不把组间耗时波动解释为可靠加速结论。所有成本明细见metrics.json。

## 建议的下一步

保留真实叠图作为后续开发候选，重点转向两条可分离的检查：画面关系使用明确的坐标计算器；身体侧别单独核查人体朝向、肢体归属及左右身份绑定。当前坐标审计32/32一致是既有观察的算术检查，不是新增模型实验，不能当作“模型100%正确”。后续提示或方法先在训练划分确定，再冻结新比较；独立泛化结论需要新来源数据。此次不追加训练、扩标或新的提示搜索。

## 访问、复算与迁移

服务器本地核验页：<http://127.0.0.1:8765/artifacts/overlay_diagnostic_v1/results/review.html>。服务从仓库根目录启动；远端电脑可沿用SSH端口转发 `ssh -N -L 8765:127.0.0.1:8765 <登录用户>@<服务器地址>`。

```bash
# 检查冻结输入，不加载大模型。
conda run --prefix /opt/conda/envs/spatialframe python -m mirrorframe.overlay_diagnostic verify
# 从真实完整运行生成一份新目录；不要覆盖已交付results。
conda run --prefix /opt/conda/envs/spatialframe python -m mirrorframe.overlay_report --run artifacts/runs/20261004T055952Z_pengxingchen-91_overlay_6db2995d --out /tmp/overlay_recomputed_NEW
# 跨服务器重建Git忽略的派生PNG，逐张对照冻结SHA。
conda run --prefix /opt/conda/envs/spatialframe python -m mirrorframe.overlay_diagnostic rebuild-views
```

紧凑预测、smoke、协议、指标、索引、核验页与报告已纳入Git；模型、Conda、完整runs、PNG与浏览器缓存仍在本机/NAS，不因推送Git而备份。PNG可从Git原图按清单重建；没有完整runs时可从紧凑预测独立复算所有指标：

```bash
conda run --no-capture-output --prefix /opt/conda/envs/spatialframe python - <<'PY'
import json
from pathlib import Path
from mirrorframe.io import read_jsonl
from mirrorframe.paired_diagnostic import DATA, select
from mirrorframe.overlay_diagnostic import GROUPS
from mirrorframe.overlay_report import calculate
root = Path('artifacts/overlay_diagnostic_v1/results')
records = {g: read_jsonl(root / f'predictions_{g}.jsonl') for g in GROUPS}
metrics, _ = calculate(select(read_jsonl(DATA), 'dev'), records)
assert metrics == json.loads((root / 'metrics.json').read_text())
print('全部九组及13项比较复算一致')
PY
```
