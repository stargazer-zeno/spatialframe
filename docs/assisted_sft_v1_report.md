# 辅助标签多任务SFT开发实验

用途：登记第4阶段训练与同输入评价，供续接和核查。使用方式：当前状态读progress，精确参数读artifacts/assisted_sft_v1/protocol.json；本文不把工程就绪当作训练收益。

本阶段使用assisted_reviewed_v3的320对train，保留80对dev。独立入口 `python -m mirrorframe.assisted_sft prepare|verify|train` 不改变正式证据trainer的双人独立来源门槛。来源保持machine_assisted_human_reviewed、evidence_verified=false。

每道训练问题产生两个任务：与既有C0/CR/CT相同提示的答案监督，以及明确请求frame、目标框、主体框、身体身份和答案的状态监督。标签只在assistant输出中，用户输入仅当前问题和图像；不输入文件名、配对答案或人工身份。来源按pair_id的SHA奇偶确定原图或审核框点叠图，同对两题和两任务使用同视图。匿名肩髋点不标身体左右。膝盖题的髋点识别仅扩展新训练渲染，不改旧评价入口。

固定首种子20260920，一轮1280条、micro batch1、累积8、160个优化步；bf16 LoRA r8/alpha16，语言注意力投影可训练，视觉编码器冻结，梯度检查点，学习率1e-4、warmup8步后线性衰减。仅监督assistant token，prefix逐token核验，非有限loss/梯度即失败。先独立8条smoke，正式训练从原模型重新起步；只使用最终checkpoint，不看dev选择超参。当前入口不支持训练恢复，失败运行完整保留，不能冒充无损resume。

评价固定C0原图／CR审核完整叠图／CT自动工具叠图三条件、同提示和64输出token／262144像素预算。直接复用已核验的旧32＋新增48对输入和自动定位结果，不重新运行工具。训练前结果可复用，但须核对每条raw、图像、提示、模型和协议身份。训练后同样独立推理160题×3，报告单题、body/screen、配对、纠错／致错、source-group bootstrap区间、格式失败及成本。

这是混合答案／状态监督与混合视图的整体SFT试验。没有答案单任务训练消融时，不能把改善单独归因于辅助状态；只跑一个种子，不作独立final或动态策略结论。后续轨迹SFT与条件性GRPO不包含在本次固定输入SFT交付内。

训练现已完成：正式run `20261014T143346Z_pengxingchen-91_assisted_sft_cbe09391` 正常exit0，160优化步／1280条任务（640答案＋640状态）、监督token68342，训练2734.23秒（不含模型初始化），平均样本loss0.4672，可训练参数3637248，峰值allocated GPU显存11197894656字节。独立训练核验全部通过，56个LoRA B矩阵非零，adapter有限且哈希一致。训练loss不等同dev准确率。最终adapter仅NAS保存，紧凑训练记录在artifacts/assisted_sft_v1/training，文件SHA在training.json；没有断点恢复支持。训练后评价已完成；实际run与状态见progress和execution。前次预处理因旧锚点识别不含膝盖而失败，仅生成部分可重建PNG，日志与部分产物保存在artifacts/runs/20261014_assisted_sft_prepare_partial_pengxingchen-91，没有模型训练或dev输出。

运行顺序：训练完成后，`python scripts/check_assisted_sft.py training --run TRAIN_RUN`；`python -m mirrorframe.assisted_sft_eval run --run TRAIN_RUN`；`python -m mirrorframe.assisted_sft_eval report --run EVAL_RUN`；`python scripts/check_assisted_sft.py results`。训练验收检查1280条顺序、覆盖、监督token、有限loss和adapter非零更新；结果验收从raw独立计数单题、参考系、配对与纠错／致错。区间沿用既有source-group bootstrap，不宣称独立双实现复算。

## 完成结果与主要限制

本轮辅助标签SFT固定输入对照已完成，训练与评价均exit0。评价run为 `20261014T152024Z_pengxingchen-91_assisted_sft_eval_9ac571b1`，三个条件各160题，共480条真实预测。训练源代码为5fc4395基点加冻结模块／run源码快照；评价源码及adapter哈希在[run_index](../artifacts/assisted_sft_v1/results/run_index.json)，后续报告提交不代替实际运行源码。

|条件|正确题数（前→后，/160）|body（前→后，/80）|screen（前→后，/80）|两题均对（前→后，/80）|
|---|---:|---:|---:|---:|
|C0 原图|83→113|37→49|46→64|19→43|
|CR 审核框点叠图|95→127|37→52|58→75|27→50|
|CT 自动工具叠图|81→107|36→47|45→60|21→39|

C0训练前后净+18.75pp（48纠错／18致错），95%区间[9.375,27.50]pp；CR净+20.00pp（45／13），区间[11.25,28.75]pp；CT净+16.25pp（45／19），区间[6.875,25.625]pp。配对正确率分别净+30.00、+28.75、+22.50pp，对应区间[17.50,42.50]、[15.00,42.50]、[11.25,35.00]pp。这是当前开发集上整体SFT方案的变化，不能隔离归因为辅助状态标签。

训练后同checkpoint内，C0→CR净+8.75pp（24纠错／10致错），区间[1.875,15.625]pp，主要来自screen；body仅净多对3题，区间跨0。C0→CT净−3.75pp（7纠错／13致错），区间[−10.00,1.875]pp，配对少对4组。自动CT仍没有超过同提示原图，不能把CT训练前后进步归为自动工具增益。CR仍是辅助审核观察条件，不是可部署的全自动成绩。

### 身体左右的类别退化必须单列

总体body正确数上升，但不是两侧都改善。dev身体题left42、right38；训练题left152、right168。训练前C0/CR/CT分别77/79/78题回答right（另有格式失败），呈现明显单侧偏置。SFT后分别49/46/49题回答right，输出更加分散。

|条件|left召回（前→后，/42）|right召回（前→后，/38）|两侧平均召回（前→后）|
|---|---:|---:|---:|
|C0|1→21|36→28|48.56%→61.84%|
|CR|0→24|37→28|48.68%→65.41%|
|CT|0→20|36→27|47.37%→59.34%|

right召回下降21.05／23.68／23.68pp，超过协议中关键类别下降10pp需检查的范围。已检查逐类混淆矩阵、近均衡的train侧别分布及真实退化案例；本轮不根据dev改训练预算或追分。现有证据支持“减少了原有right偏置，平均判断改善，同时损失部分right题”，不足以称为稳健掌握身体身份。下一次扩展应在train检查类别损失、任务/视图影响并冻结对照；当前无法区分答案监督、辅助状态与混合视图各自贡献。完整矩阵与计算来自[analysis.json](../artifacts/assisted_sft_v1/analysis.json)。

### 实际案例核查

助手查看实际原图／叠图，未修改人工标签、未新增独立人工证据；路径和SHA在[case_audit](../artifacts/assisted_sft_v1/case_audit.json)。

- `mq_05ef2eb284050a0135a6_body`：轮滑运动员抬起的脚，审核框圈住目标轮滑鞋，C0由right改为left，三种SFT条件均答对。这是单例纠错，不证明具体学习机制。
- `mq_1ba32801a4abd75c80a3_body`：正面婴儿用画面左侧的手握遥控器，对应其自身右手。C0由正确right退化为left，三种SFT条件都错，体现right类召回退化。
- `mq_099ad38d64c3089f9e19_body`：冲浪者靠近板前端的脚，两套叠图均选中该脚和同一人物，渲染相差988像素；SFT C0/CR答left，CT却答right。不能把全部CT损失概括为选错目标，具体机制仍未确定。

## 格式、公平性、成本与交付核验

原始输出严格计分，训练后480条均无格式失败。训练前C0/CR/CT格式失败为2/2/3；仅去围栏的事后敏感性正确数为85/96/83，SFT保持113/127/107，因此提升不只是格式修复。所有160题训练前后输入图像SHA、提示SHA、实际输入／视觉token一致，解码上限同为64；模型仅增加冻结方案产生的最终adapter。36道工具失败回退题，训练后CT与C0原始回答逐字相同。

工具输出与成本复用既有124可用／36回退记录，未再次运行定位器；历史438次CPU调用共2153.27秒。SFT本次三组模型回答耗时C0 122.56秒、CR 140.82秒、CT 119.97秒，生成token均1600（每题10）；基线为2250/2250/2255。加上历史工具成本后CT小计2273.24秒，单题中位14.56秒、p95 17.44秒。这是分项合计，排除初始化、渲染、排队；跨日期负载及输出长度不同，不能据此声称在线延迟获得公平提升。

2000次source-group bootstrap使用种子20260920，未经多重比较校正；当前按v3 gold顺序生成抽样，旧合并报告按旧批＋新增批顺序，有限次抽样端点可略有差异，原始记录和整数成绩不变。保留单模型／单种子、语料历史暴露与机器辅助来源限制，不提供独立final，不评价动态策略或状态输出的独立可信度。

[独立训练验收](../artifacts/assisted_sft_v1/training_verification.json)、[独立结果计数](../artifacts/assisted_sft_v1/results_verification.json)、[完整指标](../artifacts/assisted_sft_v1/results/metrics.json)、[浏览器验收](../artifacts/assisted_sft_v1/browser_verification.json)可追溯到真实记录。在线页160题、480图及全部筛选通过，中文截图已目视检查。新增类别分析测试和交付全套测试日志见[tests_delivery.log](../artifacts/assisted_sft_v1/tests_delivery.log)。

[在线打开训练前后核验页](http://127.0.0.1:8766/sft/index.html)（沿用8766 SSH转发，无需下载内嵌大文件；客户端转发端到端未由本轮浏览器测试代替验证）。发布器为 `python scripts/publish_assisted_sft_review.py --out NEW_DIRECTORY`；服务指向原有/tmp/spatialframe-online-review，页面图片按需加载。

最终adapter权重SHA256为 `77100593af2ebf0e2622962c68d3183d4cc8a6d19663eb33e3e5b8cb81afdf8f`，位置 `artifacts/runs/20261014T143346Z_pengxingchen-91_assisted_sft_cbe09391/adapter/adapter_model.safetensors`。最终adapter、完整run、模型与PNG仅共享NAS，紧凑配置／原始输出／日志／指标／索引随Git。迁移时需保留该adapter；缺失时不能重新训练后宣称无损恢复。

本轮辅助SFT对照完成；后续按[实施计划](implementation_plan.md)准备真实工具轨迹和动态策略，先在train检查上述类别退化与任务混合影响。尚未开展轨迹SFT、GRPO、9B容量对照或独立final。
