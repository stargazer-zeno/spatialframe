# 工具接口修复候选 v1 结果

用途：报告固定两候选的train开发对照。读取完整指标、审计和逐题页；不代表独立泛化或Agent自主收益。

候选前进门槛：两候选均未通过，不扩建教师/SFT，不进入RL。

|来源|条件|单题|两题均对|身体左召回|身体右召回|对OLD_D纠错/致错|
|---|---|---|---|---|---|---|
|pilot|OLD_D|97/128|36/64|11/32|28/32|0/0|
|pilot|OLD_T|90/128|31/64|24/32|12/32|14/21|
|pilot|CLEAN_D|93/128|33/64|12/32|26/32|2/6|
|pilot|CLEAN_T|96/128|35/64|8/32|31/32|3/4|
|pilot|CLEAN_O|95/128|35/64|8/32|32/32|4/6|
|pilot|GROUND_D|95/128|34/64|12/32|27/32|2/4|
|pilot|GROUND_T|96/128|35/64|8/32|32/32|4/5|
|pilot|GROUND_O|93/128|33/64|7/32|31/32|3/7|
|validation|OLD_D|103/128|42/64|17/32|30/32|0/0|
|validation|OLD_T|90/128|32/64|28/32|12/32|17/30|
|validation|CLEAN_D|104/128|44/64|18/32|29/32|2/1|
|validation|CLEAN_T|92/128|33/64|8/32|29/32|3/14|
|validation|CLEAN_O|94/128|34/64|9/32|29/32|1/10|
|validation|GROUND_D|104/128|44/64|19/32|28/32|3/2|
|validation|GROUND_T|91/128|32/64|8/32|27/32|4/16|
|validation|GROUND_O|92/128|30/64|6/32|27/32|3/14|

|来源|比较|单题差|配对差|配对95%区间|
|---|---|---|---|---|
|pilot|CLEAN_T minus CLEAN_D|0.0234|0.0312|[-0.078125, 0.125]|
|pilot|CLEAN_T minus CLEAN_O|0.0078|0.0000|[-0.0625, 0.0625]|
|pilot|GROUND_T minus GROUND_D|0.0078|0.0156|[-0.078125, 0.109375]|
|pilot|GROUND_T minus GROUND_O|0.0234|0.0312|[-0.03125, 0.09375]|
|pilot|CLEAN_D minus OLD_D|-0.0312|-0.0469|[-0.125, 0.03125]|
|pilot|GROUND_D minus OLD_D|-0.0156|-0.0312|[-0.109375, 0.046875]|
|pilot|CLEAN_T minus OLD_T|0.0469|0.0625|[-0.109375, 0.21875]|
|pilot|GROUND_T minus OLD_T|0.0469|0.0625|[-0.109375, 0.234375]|
|validation|CLEAN_T minus CLEAN_D|-0.0938|-0.1719|[-0.28125, -0.0625]|
|validation|CLEAN_T minus CLEAN_O|-0.0156|-0.0156|[-0.09375, 0.0625]|
|validation|GROUND_T minus GROUND_D|-0.1016|-0.1875|[-0.3125, -0.078125]|
|validation|GROUND_T minus GROUND_O|-0.0078|0.0312|[-0.03125, 0.09375]|
|validation|CLEAN_D minus OLD_D|0.0078|0.0312|[0.0, 0.078125]|
|validation|GROUND_D minus OLD_D|0.0078|0.0312|[-0.03125, 0.09375]|
|validation|CLEAN_T minus OLD_T|0.0156|0.0156|[-0.15625, 0.1875]|
|validation|GROUND_T minus OLD_T|0.0078|0.0000|[-0.171875, 0.171875]|

完整可用性/题型/左右分层、成本和ok-only视觉对照见metrics.json；所有失败/unknown保留分母。
前轮pilot输入与本次重算对比：{'OLD_D': {'n': 128, 'input_mismatches': 0, 'output_changes': 0}, 'OLD_T': {'n': 128, 'input_mismatches': 0, 'output_changes': 0}}

新验证集与前轮pilot/smoke源图隔离，但来自历史教师使用过的train池。仅固定两种候选，没有追加提示搜索。接口改变以整段模板+生成前缀为单位，不能归因于单个词。
18例助手审查不是独立人工真值，不修改历史gold/几何。旧14个左纠错中13个在无标记副本旧提示也正确，5例工具不可用；多个目标/人物框可见错配。
输入/原文核验覆盖smoke+formal共2080条，独有历史1924，独立整数单元112、区间32项。
浏览器、测试、进程收尾见delivery_audit.json；不把外部固定工具成绩写成自主Agent成绩。

## 本阶段判断与下一步

两候选均失败，不能声称Agent已有收益，也未启动新的教师扩建、SFT或RL。新验证集128题/64源图：旧直答103题、42对；CLEAN直答104题、44对，工具92题、33对；GROUND直答104题、44对，工具91题、32对。CLEAN工具相对自身直答纠错3题、致错15题；GROUND纠错4题、致错17题。两者配对差分别为−17.19和−18.75个百分点，source bootstrap 95%区间分别为[−28.13,−6.25]和[−31.25,−7.81]个百分点；这是训练池开发子集内的负结果，不是独立泛化检验。

在102道工具可用验证题上，CLEAN真实V3为72题正确，无标记副本74题；GROUND分别73和74题。T−O的单题区间均跨零，没有真实标记的正收益证据。不可用26题仍保留分母，T/O输入完全相同且显式复用。身体左侧召回从各自直答18/32、19/32均降至8/32；右侧分别29/32不变、28/32降至27/32。因此不是仅差一两个样本的门槛失败。

旧pilot中工具相对自身直答有小幅改善（CLEAN +3题/+2对；GROUND +1题/+1对），但仍未超过旧直答97题/36对；该趋势没有迁移到新验证子集。新直答104/128相对旧103/128只多1题，不能把这点提示收益计为Agent工具收益。所有正式条件格式失败和unknown均为0，本轮下降不能归因于格式解析。

旧18例复核的原缓存查询已按执行SHA提取到review/query_traces.json：13例ok、5例unavailable；3例带unsupported_target_relation警告。例mq_97aed141aaa3f414c7d9_body的“戴派对帽”“支撑下巴”未进入实际检测query，实际仅person wearing dark jersey./hand.；另外存在query保留目标关系但预测框仍错的例子。这是定位链路的具体线索，不是全部失败的因果归因；复核依然非盲、助手辅助、evidence_verified=false，未改gold或自动观察。

下一唯一建议是版本化修复V3的主体/目标关系保留及候选选择，然后用冻结来源和相同直答/真实工具/无标记对照验证定位与答案收益。应同时报告不可用率，不能只过滤困难题或输入人工gold几何制造提升。本阶段到此交付；此建议尚未实施。只有工具候选成立后，才值得做匹配Agent训练及动态评价；RL不能用于绕过该证据缺口。

## 执行与验收

smoke32条、正式2048条全部成功；实际模型生成分别28和1896次，合计1924次，156条为按协议的不可用T/O精确复用。无新增在线后端调用，工具为真实历史缓存重放。正式单GPU子进程墙钟1251.277秒（含加载和记录），smoke69.767秒；没有训练或新增权重。验证集CLEAN_D/T实际输入token为37952/61708，模型生成墙钟64.81/68.49秒；GROUND_D/T为47040/70796、66.30/69.90秒。时间不是纯GPU kernel时间，完整逻辑/实际成本见metrics.json；不能把复用O节省的开销当部署加速。

2080条实际processor输入及生成token复原通过，403独立输入图像、112整数单元、32项区间独立复算通过。旧pilot的OLD_D和OLD_T各128题输入和输出均与11月1日完全一致。284项完整unittest通过（28.483秒）；控制图重建检查0缺失，现有文件SHA一致。Chromium核验256卡片、2048原文面板、398独立页面图片和24种筛选通过，无页面错误；截图已查看，临时HTTP服务关闭。

推理source commit为54ddd8dba40da728bf03491e0f5f0ef9c1796b9b，协议SHA41b05b936747061e3db86dffc027d39d5283e6137f872f2763ffc63456602f4f。正式raw SHA151a7ea8fb595dc507fce0d0a028d747269fa700c5beeacecb6e06392c5301cf。模型仍为原Qwen3.5-4B/V640，adapter SHA876c07f38e67ca7702f121538a7a4e540d9fdf051b3beb6c3ac46399529634d3；无下载或环境升级。完整run、模型/图片/环境留NAS，紧凑raw/config/status随Git且逐字校验；交付提交与推理源码分开记录。

证据入口：[完整指标](../artifacts/tool_interface_repair_v1/results/metrics.json)、[逐题页](../artifacts/tool_interface_repair_v1/results/review.html)、[交付核验](../artifacts/tool_interface_repair_v1/results/delivery_audit.json)、[资源索引](../artifacts/tool_interface_repair_v1/resource_index.json)、[冻结协议](tool_interface_repair_v1_protocol.md)。
