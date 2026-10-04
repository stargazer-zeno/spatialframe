# 32对开发集配对基线与感知瓶颈诊断：v3结果解读

用途：解释本轮真实实验结果并指导最终人工核验。使用：先读本报告，再打开[只读核验页](../artifacts/paired_diagnostic_v3/results/review.html)查看案例。输入为已接收辅助审核数据和四组独立模型输出；输出为开发诊断结论、证据边界与下一步建议。数值来源唯一入口为[机器可读指标](../artifacts/paired_diagnostic_v3/results/metrics.json)，自动汇总见[生成报告](../artifacts/paired_diagnostic_v3/results/report_zh.md)。

## 结论

四组各64题均已真实运行，未观察到添加数值框点带来的总体增益。原图A组34/64正确（53.125%），提供目标框、主体框及匿名锚点的D组31/64正确（48.4375%）。A→D纠错5题、致错8题，净变化−4.6875个百分点，按source_group聚类的95% bootstrap区间为[−14.0625,+6.25]个百分点，包含零，不能据此声称确定的总体提升或下降。

dev标签为left 34题、right 30题，A的53.125%也仅等于本样本的多数类占比；这一事后数据描述不构成新增模型实验组。

这不是独立final，也不是实际定位工具收益评测。92对数据来自机器辅助、单人人工审核，保留`evidence_verified=false`；历史数据存在暴露，source_group并不证明新来源独立性。本轮仅使用32对dev，不训练、不扩标、不开展GRPO。

## 实验身份与主要指标

官方Qwen/Qwen3.5-4B，revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`，无adapter。两个权重分片和tokenizer的SHA256与官方LFS元数据一致；详见[模型清单](../artifacts/paired_diagnostic_v2/model_manifest.json)和[传输/校验记录](../artifacts/paired_diagnostic_v2/download_transport.json)。固定greedy、关闭thinking、max_pixels=262144、max_new_tokens=64、seed=20260920；四组共用原图和处理器，观察为原图像素坐标。D仅含按(x,y)排序的两个匿名肩/髋锚点。

|组|观察|单题正确数|body|screen|两题均正确数|
|---|---|---|---|---|---|
|A|原图|34/64，53.125%|15/32，46.875%|19/32，59.375%|9/32，28.125%|
|B|A＋目标框|29/64，45.3125%|16/32，50%|13/32，40.625%|6/32，18.75%|
|C|B＋主体框|31/64，48.4375%|14/32，43.75%|17/32，53.125%|7/32，21.875%|
|D|C＋匿名锚点|31/64，48.4375%|13/32，40.625%|18/32，56.25%|7/32，21.875%|

单题与配对置信区间、body/screen区间均按source_group重采样2000次，seed=20260920；本dev共有32个source_group，每个含一对问题。完整区间见机器指标与生成报告，不把64题当作64个独立来源。

|比较|纠错|致错|净变化（百分点）|95%区间（百分点）|
|---|---|---|---|---|
|A→B|4|9|−7.8125|[−17.1875,+3.125]|
|B→C|4|2|+3.125|[−4.6875,+10.9375]|
|C→D|4|4|0|[−7.8125,+7.8125]|
|A→D|5|8|−4.6875|[−14.0625,+6.25]|

256条输出均为合法JSON，格式失败、unknown、推理失败均为0，覆盖率100%。每组输出896 tokens；逐题耗时合计A/B/C/D约55.99/57.17/56.62/60.53秒，不含模型加载。峰值PyTorch已分配显存约8.60–8.63 GiB，非整卡总显存。实际均使用GPU2（RTX3090），每组前检查空闲资源；OMP/MKL线程均为4。采用PyTorch兼容后端，没有安装可选FLA/causal-conv1d加速。成本是本次观测值，不是独立性能基准。

## 瓶颈分析与归因边界

- **格式**：首轮v2训练smoke A的4题均输出带代码围栏的JSON，严格解析失败，未启动dev。保留[失败原始记录](../artifacts/paired_diagnostic_v2/failed_smoke_index.json)。在查看任何dev结果前注册[v3](../artifacts/paired_diagnostic_v3/protocol.json)，仅明确禁止围栏，不放宽解析或增加token预算。v3四组训练smoke共16题通过后才运行dev；[smoke记录](../artifacts/paired_diagnostic_v3/smoke_index.json)可查。
- **目标定位**：B相对A未改善总体表现，主要下降来自screen（19→13题正确）；这不支持“只补目标定位即可解决”的假设，但不能证明模型原来是否选错目标，也不能把退化归咎于框的质量。
- **主体归属**：B→C的screen纠错4题、致错0题，同时body致错2题。主体框可能帮助部分场景，但结果变化不是主体绑定正确性的独立证据，逐题因果归因保持未确定。
- **身体身份与参考系**：C→D的screen净增加1题正确，body减少1题，配对正确数不变。20对审核答案在body/screen之间相反；其中A/B/C/D分别有12/12/14/11对给出相同答案。这是任务区分不充分的候选信号，不能据此断言所有错误都来自参考系混淆。
- **数值观察使用**：对32道screen题，按`目标框中心x`与`两匿名锚点平均x`比较所得关系全部与既有审核答案一致；D仍有14题不符。这个事后算术检查仅使用已提供观察，见[坐标审计](../artifacts/paired_diagnostic_v3/results/coordinate_audit.json)。它说明“已有相关数值观察”不足以保证回答正确；没有新增实验组，也不产生独立人体定位证据。

自动[错误分析](../artifacts/paired_diagnostic_v3/results/error_analysis.json)覆盖所有至少一组出错的题；定位、主体归属、身份、参考系均保留“未确定”。以下视觉查看属于助手开发复核，不改变审核标签或`evidence_verified`。

## 优先人工核验的四个案例

|案例|实际变化|建议核验重点|
|---|---|---|
|[握麦克风男子](../artifacts/paired_diagnostic_v3/results/review.html#mq_2871956011a44d7dd0c0_body)|C→D：body由right变left而致错；screen由right变left而纠错|同一对两个问题的改善/退化相互抵消。图中多人戴墨镜，应确认主体与握麦克风的手；D是否把画面侧别用于身体侧别只能作为候选解释。|
|[左侧7号运动员击掌](../artifacts/paired_diagnostic_v3/results/review.html#mq_bedcc2cdf2732e8eb62e_screen)|screen的A/B/C/D为right/left/right/left；审核答案right|目标中心x=236.8、肩点平均x=166.825，D却答left。检查目标是否为左侧球员举起的手，以及模型对明确数值观察的使用；不据此认定定位器失效。|
|[婴儿握遥控器](../artifacts/paired_diagnostic_v3/results/review.html#mq_1ba32801a4abd75c80a3_screen)|screen仅D纠正为left；body四组均right且正确|图中成人和婴儿都接触遥控器。核对框指向婴儿的手：目标中心x=268.8，肩点平均x=336.89。D使这一对两题均正确。|
|[女子握甜甜圈](../artifacts/paired_diagnostic_v3/results/review.html#mq_bf4e9bf0831737df3996_body)|body从A的left改为B/C/D的right并纠错；screen一直left且正确|查看身体右手与画面左侧的区别。目标框带来改善是现象，不能单凭此例确定A此前定位错误。|

只读页面可筛选含错误41题、含改善12题、含退化13题；改善/退化按四个预定组间比较的并集统计，可重叠，不能与A→D的5/8直接相加比较。页面展示原图和人工查看用的框点叠图；推理只使用原图与数值观察。页面不修改标注。

## 复算与访问

完整运行命令及日志位置见[执行索引](../artifacts/paired_diagnostic_v3/execution_index.json)，每组模型/数据/源码/环境来源见[运行索引](../artifacts/paired_diagnostic_v3/results/run_index.json)。紧凑原始输出`predictions_A/B/C/D.jsonl`已保留；即使未迁移完整runs，仍可从仓库根目录复算所有指标：

```bash
conda run --no-capture-output --prefix /opt/conda/envs/spatialframe python - <<'PY'
import json
from pathlib import Path
from mirrorframe.io import read_jsonl
from mirrorframe.paired_diagnostic import DATA, select
from mirrorframe.paired_report import score, transitions
p = Path('artifacts/paired_diagnostic_v3/results')
gold = select(read_jsonl(DATA), 'dev')
saved = json.loads((p/'metrics.json').read_text())
details = {}
for group in 'ABCD':
    metrics, details[group] = score(gold, read_jsonl(p/f'predictions_{group}.jsonl'))
    assert metrics == saved['groups'][group]
for a, b in ('AB', 'BC', 'CD', 'AD'):
    result = transitions(gold, details[a], details[b])
    result['frames'] = {f: transitions([r for r in gold if r['frame']==f], details[a], details[b]) for f in ('body','screen')}
    assert result == saved['comparisons'][a+'_'+b]
print('全部指标与2000次聚类bootstrap复算一致')
PY
```

回环服务地址：`http://127.0.0.1:8765/artifacts/paired_diagnostic_v3/results/review.html`。本机服务从仓库根目录启动：

```bash
conda run --no-capture-output --prefix /opt/conda/envs/spatialframe python -m http.server 8765 --bind 127.0.0.1
```

远程访问先在自己的电脑执行 `ssh -N -L 8765:127.0.0.1:8765 <登录用户>@<服务器地址>`，再打开上述地址。服务仅监听回环地址。若换服务器，完整克隆保留原图相对路径即可重启服务；不需要模型来查看页面。

[验收记录](../artifacts/paired_diagnostic_v3/results/verification.json)：四组256条、原始输出哈希、白名单输入、独立整数正确数、全部指标/区间复算一致；全套41项测试通过，[日志](../artifacts/paired_diagnostic_v3/tests.txt)保留。Chromium实际解码32张图片并验证64题、筛选、叠图、无页面异常，见[浏览器结果](../artifacts/paired_diagnostic_v3/results/browser_verification.json)。

## 下一阶段建议

先核验上述四类案例，优先区分主体选择、身体身份与坐标关系使用。下一个协议可比较明确的数值关系计算与直接模型回答，再按现行实施计划接入真实定位器的固定工具对照；必须登记新版本，保持本次结果不变。当前证据不支持直接进入大规模训练或GRPO，也不支持宣称定位工具增益。扩标和独立final仍属于后续范围，本轮未执行。

模型在`/root/nas/model/Qwen3.5-4B`，Conda在`/opt/conda/envs/spatialframe`，完整runs在`artifacts/runs/`，均未随Git推送；旧私有审核提交与历史完整runs仍未转移。Git仅保存代码、配置、紧凑原始预测、指标、来源、报告及核验页面。
