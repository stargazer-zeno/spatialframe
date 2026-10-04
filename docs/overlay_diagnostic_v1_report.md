# 提示说明与真实框点叠图对照

用途：记录九组固定开发对照的设计、实际结果与边界。使用：结合冻结协议、原始预测与实际输入图像复核。输入为已接收32对开发问题和同一模型；输出为可复算比较，不生成新标注。

## 当前状态

**协议、输入图像和检查已完成；GPU任务已取得空闲GPU2并通过九组训练smoke、进入dev；独立CPU备用对照也在训练smoke，尚无本轮dev准确率结果。** 本页在运行完成后补充真实结果，不能把准备工作或合成测试视作模型收益。

## 要验证的问题

前轮数值框点未提高总体准确率。本轮区分：字段/参考系说明不足、画面坐标规则未执行、数值与图像不易对应，以及视觉叠图是否帮助。增加信息不保证当前模型正确使用；报告所有预定组，包括无增益或退化，不按dev结果挑提示或画法。

沿用32对dev、两对train smoke，Qwen3.5-4B官方固定revision851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a、无adapter、greedy、thinking disabled、max_pixels262144、max_new_tokens64、seed20260920。现有dev有历史暴露，标签为机器辅助审核，evidence_verified=false；本轮是后续开发诊断，不是独立final。

|组|图像|文本观察与提示|用于分离的因素|
|---|---|---|---|
|A|原图|原v3提示，无观察|复跑原基线|
|D|原图|原v3提示，完整数值框点|复跑前轮完整数值条件|
|V0|原图|清晰字段、坐标方向、参考系和颜色图例说明，无观察|提示改变自身的影响|
|T|原图|同V0说明，完整数值框点|D→T：说明提示的影响|
|R|原图|同T，再加画面题的横坐标比较规则|T→R：明确计算规则的影响|
|VB|叠目标框|与V0逐字相同提示，无数值|目标视觉标记|
|VC|叠目标与主体框|与V0逐字相同提示，无数值|主体视觉标记|
|VD|叠目标、主体框、匿名肩/髋点|与V0逐字相同提示，无数值|完整视觉标记，主要比较V0→VD|
|H|与VD完全相同叠图|与T逐字相同提示，完整数值|T→H：数值基础上加叠图；VD→H：叠图基础上加数值|

A→VD是实际基线比较，同时包含提示与像素两种变化；V0→VD是同提示的完整叠图比较。T→VD比较两种表达方式；叠图会改动少量底图像素，因此不是严格的“信息集合只增不减”。

## 图像与输入完整性

- 原图不改写；另存同尺寸无损PNG。红色目标框、蓝色主体框、黄色匿名点；框不填充。坐标完全复用前轮提供的数值，不增添身体左/右名称、连接线、中线、箭头、坐标数字或答案文字。
- 线宽=max(2,round(min(W,H)/256))，点半径=max(3,round(min(W,H)/128))。框点可能遮挡少量原图像素；每张叠图的改动比例记录在inputs.json。
- 34张来源图（2张smoke＋32张dev），每图三种叠图，共102张派生PNG。配对两题共享相同叠图，但独立模型调用，只提供当前题。每题仅输入一张图。
- JSON输入白名单与旧实验一致，不提供gold、文件名、源ID、配对答案或审核文本。匿名点按坐标排序，不携带身体侧别身份。
- [输入清单](../artifacts/overlay_diagnostic_v1/inputs.json)保存原图、叠图和逐题提示SHA256；[预处理核验](../artifacts/overlay_diagnostic_v1/inputs_verification.json)确认四道smoke题的真实HF视觉张量随叠图改变，但各组视觉token预算一致。此核验没有运行模型预测。
- 完整[冻结协议](../artifacts/overlay_diagnostic_v1/protocol.json)登记九组逐字提示、来源与比较；九组36条训练smoke须无格式/推理失败后才进入576条dev预测。准确率不是smoke放行条件，unknown在dev计错。

## 分析与交付要求

主要比较V0→VD的单题及两题均正确率；同时给出A→VD的实际基线收益。分别报告body/screen、纠错/致错、2000次source_group bootstrap区间和资源成本；13项预定组间比较均展示，不只选最大值。区间未校正多重比较，小样本探索结果不作普遍有效性主张。

额外审计A/D与旧v3逐题原始输出是否复现；对画面题检查所给目标中心横坐标与匿名点均值的关系。坐标算术只作诊断，不修复模型输出，也不能用于推断身体侧别。依据真实案例解释改善和退化，不能由一次回答变化认定模型内部原因。

## 执行与复算

```bash
# 输入已冻结；verify不加载权重，不能重复prepare覆盖协议。
conda run --prefix /opt/conda/envs/spatialframe python -m mirrorframe.overlay_diagnostic verify
# 唯一实际推理任务已在等待空闲卡。续接前先核查execution.json所指status与活进程，不重复启动。
conda run --no-capture-output --prefix /opt/conda/envs/spatialframe python -m mirrorframe.overlay_diagnostic run --wait-seconds 21600
# 完成后用execution.json记录的真实RUN路径生成结果；OUT必须不存在。
conda run --prefix /opt/conda/envs/spatialframe python -m mirrorframe.overlay_report --run RUN --out artifacts/overlay_diagnostic_v1/results
conda run --prefix /opt/conda/envs/spatialframe python scripts/check_overlay_diagnostic.py results
```

全量原始runs与102张PNG位于本机/NAS且Git忽略；协议、输入哈希、紧凑预测、指标、报告和验证记录入Git。迁移后可用以下命令从Git原图重建缺失叠图，并逐张对照冻结SHA256：

```bash
conda run --prefix /opt/conda/envs/spatialframe python -m mirrorframe.overlay_diagnostic rebuild-views
```

本机浏览器依赖复用[迁移指南](next_stage_server_guide.md)记录的独立缓存；从仓库根目录启动回环HTTP服务后，执行：

```bash
LD_LIBRARY_PATH=/root/.cache/spatialframe-browser-deps/root/usr/lib/x86_64-linux-gnu conda run --prefix /opt/conda/envs/spatialframe python scripts/check_overlay_diagnostic.py browser
```

## CPU备用执行（GPU持续占用后的资源调整）

先以4线程bfloat16对一条训练smoke做可行性检查，生成47.13秒；随后登记8线程CPU备用后端，权重、输入图、逐字提示、bfloat16、解码及评分预算均不变。首条备用smoke实测31.17秒。此调整不依据dev表现，不进行提示搜索。

CPU注册见[后端协议](../artifacts/overlay_diagnostic_v1/cpu_protocol.json)，运行索引见[execution_cpu](../artifacts/overlay_diagnostic_v1/execution_cpu.json)。CPU和GPU各自从全套smoke运行，不拼接预测；按登记规则使用先完整完成的一套，GPU若先完整完成则终止仅本任务的CPU备用进程并保留部分记录。CPU数值计算可能与CUDA不同，因此使用该套自身A/D基线，后端差异另记，不以CPU/GPU耗时之差冒充叠图成本。

CPU完整运行生成报告可沿用同一report命令；复算时必须指定真实CPU路径：`python scripts/check_overlay_diagnostic.py results --run RUN`。当前CPU仅在smoke阶段，不能据此报告dev完成。
