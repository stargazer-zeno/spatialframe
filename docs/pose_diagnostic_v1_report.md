# 关键点、骨架与输入组合开发对照

用途：记录11组固定输入实验及结论。使用：结合冻结协议、原始输出、指标和只读输入页面复核。2026-10-05已完成44条GPU smoke和704条dev，指标复算、56项测试与浏览器核验通过。旧CPU部分输出保留。

冻结协议：[protocol](../artifacts/pose_diagnostic_v1/protocol.json)；输入清单：[inputs](../artifacts/pose_diagnostic_v1/inputs.json)。本轮源自用户核查VD仅两个匿名点的发现。

旧VD仅含肩/髋两点；本轮增加相关肢体或全部可用肩、肘、腕、髋、膝、踝。缺失点保持缺失。明确L/R的条件单列审核身份oracle。统一图例条件控制提示变化。

运行：`python -m mirrorframe.pose_diagnostic prepare --model MODEL`（仅首次冻结）；`python -m mirrorframe.pose_diagnostic run`（新run，单空闲GPU）；迁移后 `python -m mirrorframe.pose_diagnostic rebuild-views`（按哈希重建忽略的PNG，需冻结字体文件）。报告使用 `python -m mirrorframe.pose_report --run RUN --out artifacts/pose_diagnostic_v1/results`，核验脚本 `python scripts/check_pose_diagnostic.py inputs|results|browser`。

32对已暴露开发样本，辅助审核来源、evidence_verified=false。仅比较当前模型和预登记输入组合，不证明独立泛化、真实自动工具或训练收益。

输入覆盖：32张dev源图共有287个非空关节点，平均每图8.97个；按当前题上／下肢筛选保留171个，平均5.34个；原VD固定每图2点。未补造缺失点，连线只有端点均存在才画出。全部组视觉token预算相同，融合数值会增加文本token，实际成本单列。

运行smoke只以真实推理失败为停止条件；格式失败保留、dev严格计错，不据smoke准确率调输入。此前九组实验已出现少量围栏格式问题，本轮在dev之前明确此规则。CPU备用单独登记，先完成整套的后端作为本轮结果，绝不按答案质量选择或混合。

## 预登记输入矩阵

|组|实际图像|关节点|连线|身体左右身份|额外数值|
|---|---|---|---|---|---|
|A|原图|无|无|无|无，原提示|
|VD|目标框＋人物框|两点|无|无|无，旧VD图例|
|C|与VD完全相同|两点|无|无|无，新统一图例|
|P|框＋点|相关上/下肢|无|无|无|
|S|框＋点＋连线|相关上/下肢|有|无|无|
|F|框＋点|全部可用点|无|无|无|
|G|框＋点＋骨架|全部可用点|有|无|无|
|N|原图|数值表示全部点|数值表示连接|无|框、匿名点及边|
|GN|与G完全相同|全部可用点|有|无|与N完全相同|
|I|与G相同几何＋L/R字样|全部可用点|有|审核身份|无|
|IN|与I完全相同|全部可用点|有|审核身份|框、命名点及边|

C/P/S/F/G/I共用完全相同文字输入，N/GN也共用相同文字。P/S和F/G节点的位置、代码和颜色相同，仅连线有无不同。I通过L-/R-提供解剖左右，属于已审核身份信息，不与匿名组混成一个有效性排名。

所有新增可用点标注关节类型：S肩、E肘、W腕、H髋、K膝、A踝。C到P同时增加节点与关节类型标识，因此只能将差异归于这组新增观察表达，不能声称单独测出了点数量的因果效应。数值融合增加文本长度；视觉预算和输出上限保持相同。

## 2026-10-05 完整结果与解释

[完整指标与预登记比较](../artifacts/pose_diagnostic_v1/results/report_zh.md) · [实际输入核验页](../artifacts/pose_diagnostic_v1/results/review.html) · [重评分核验](../artifacts/pose_diagnostic_v1/results_verification.json) · [运行索引与原始文件哈希](../artifacts/pose_diagnostic_v1/results/run_index.json)。

本次匿名组最好的组合是 **C：目标框＋人物框＋原两个匿名点，配新统一图例**。单题38/64（59.375%）、配对11/32（34.375%）；配对与P/S/F并列。旧VD为37/64、9/32。C相对VD纠错6、致错5，净+1.5625pp，95%源图bootstrap区间[−7.8125,+10.9375]pp；配对净+6.25pp，区间[0,+15.625]pp。C和VD实际图片完全相同，差异来自提示／图例，不能归给更丰富姿态。

|组|单题/64|body/32|screen/32|配对/32|格式失败|
|---|---:|---:|---:|---:|---:|
|A|34|15|19|9|0|
|VD|37|13|24|9|1|
|C|38|13|25|11|1|
|P|36|13|23|11|4|
|S|36|13|23|11|5|
|F|36|13|23|11|3|
|G|34|11|23|9|7|
|N|22|10|12|4|16|
|GN|34|13|21|10|8|
|I（身份oracle）|31|11|20|8|7|
|IN（身份oracle）|38|17|21|9|6|

### 增加点、连线与融合的实际效果

- **更多匿名关键点没有超过C。** C→P严格纠错0、致错2，均为screen；其中滑冰者一题只是多了JSON围栏，另一题的侧别内容确实改变。P→S和P→F总体持平但各有逐题交换，不能称答案相同。全身点F再加骨架G净少对2题，body从13降到11。
- **数值融合并非普遍有效。** 原图加匿名坐标N只有22/64，并有16条格式失败；加骨架图GN升到34/64，相对N纠错16、致错4，净+18.75pp，区间[+6.25,+31.25]pp。但GN与G单题持平，body多对2题、screen少对2题；对旧VD仍净少对3题。
- **身份标签需单独解释。** 仅在图上加L/R的I没有改善G：31对34，body均11/32。I再加命名数值IN达到38/64，body17/32（本轮严格评分最高），但配对仅9/32。I→IN纠错13、致错6，净+10.9375pp，区间[0,+21.875]pp；body净+6题。这只表明该表示在当前审核身份条件下更易被利用，不证明自动身份工具可靠，也不能将I→IN当作纯粹“左右身份有无”的效应。

### 格式敏感性与成本

704条dev共有58条格式失败，均按冻结规则计错；unknown和推理失败均0。补充分析只剥除精确外层JSON围栏，不改raw或主评分：A/VD/C/P/S/F/G/N/GN/I/IN内容正确数为34/38/39/38/38/37/37/31/35/36/41。C仍是匿名组单题最高，但补充配对F为12/32、C为11/32，说明配对排名对格式规则敏感；不能只看一个排名断言全局最优。I、IN补充body分别15/32、20/32，身份加数值的观察也不全由格式解释。

所有组逐题视觉token相同，中位数234；C/P/S/F/G/I的输入token逐题一致，中位数603。N/GN为965.5，IN为1050；这是总输入token（含视觉），数值会增加文字成本。模型调用耗时中位数C约0.896秒、G约0.881秒、N约0.966秒、GN约0.965秒、IN约1.003秒；不是含自动工具的端到端耗时，渲染在推理前完成。完整p95、生成token和峰值显存见metrics。

### 核验与可复算性

运行 `artifacts/runs/20261005T011317Z_pengxingchen-91_pose_f9f9ddec`，主机pengxingchen-91，单GPU2，源码提交 `28e54ec41f63cbf1367beeed5fd5d602fff5256e`；冻结来源和快照逐项通过。44条smoke无失败，704条dev全部保存；模型固定revision与协议不变。A/VD共128条dev原始回答逐字复现九组旧结果。

本轮命令（仓库根目录，Conda spatialframe）：

```bash
conda run -n spatialframe python -m mirrorframe.pose_diagnostic verify
conda run --no-capture-output -n spatialframe python -m mirrorframe.pose_diagnostic run --wait-seconds 60
conda run -n spatialframe python -m mirrorframe.pose_report --run artifacts/runs/20261005T011317Z_pengxingchen-91_pose_f9f9ddec --out artifacts/pose_diagnostic_v1/results
conda run -n spatialframe python scripts/check_pose_diagnostic.py results
LD_LIBRARY_PATH=/root/.cache/spatialframe-browser-deps/root/usr/lib/x86_64-linux-gnu conda run -n spatialframe python scripts/check_pose_diagnostic.py browser
conda run -n spatialframe python -m unittest discover -s tests -v
```

这些是实际执行记录；已有输出不覆盖，复验时可直接调用check脚本的results()/browser()只读函数，report用新目录。从紧凑结果复算可调用 `pose_report.calculate(select(read_jsonl(DATA),'dev'), {g: read_jsonl(results/f'dev_{g}.jsonl') for g in GROUPS})`，不需要完整run或重新推理。metrics复算、独立整数计数、紧凑raw与原run一致均通过；56项测试通过。Chromium实际解码448个图像元素（64题×7种图），body/screen筛选与只读页面通过；助手查看截图确认中文可读。

助手另查看滑冰者G和双人网球场景I实际PNG：前者关节文字在小图中有拥挤，后者左右前缀与骨架可见。滑冰者screen在VD中回答right、C中left，P中则为带围栏的left；网球场景screen为VD right→C left。核查用于解释输入展示和原始输出，未重新审核标签或创造独立证据。完整记录见[本轮接管与验收](../artifacts/pose_diagnostic_v1/continuation_handoff.json)。

### 下一阶段选择

建议真实自动工具固定流程以C的两点观察和统一图例为主要候选，同时保留VD及同提示无观察基线，以分离提示与工具收益。当前不优先扩大到全身密集骨架；IN只保留为身体身份使用诊断。沿用实施计划的人工核查要求后，在训练划分实现真实目标定位、人物归属和肩/髋点工具，再冻结开发比较；不在本轮追加训练、扩标或动态策略实验。

以上来自同一32对已暴露开发数据、单checkpoint与辅助审核来源，所有区间为未校正探索性比较，evidence_verified=false；不能主张独立泛化或稳定最优。

## 暂停与跨服务器续接

本节保留2026-10-04历史暂停及跨服务器恢复方法；该阶段已于2026-10-05完成，不应再次自动重跑。2026-10-04用户要求暂停以节省等待开销。GPU等待与CPU推理均已停止，退出143；完整状态和31条CPU原始输出见[pause_handoff.json](../artifacts/pose_diagnostic_v1/pause_handoff.json)。无dev预测，不选胜出组、不作新准确率结论。

已完成：11组冻结协议、204张确定性叠图、实际预处理检查、旧A/VD输入哈希一致、防侧别／gold泄漏测试、评分与核验页生成器；全套56项测试通过。未完成：完整44条smoke、704条dev、真实结果复算、浏览器结果页验收、结果分析。

代码检查点为main的4053d623cedc29fa7bbd1b22b5e210ddbad43a05；使用其后的暂停交接提交或更新的main。当前主机pengxingchen-91，GPU等待run为`artifacts/runs/20261004T124605Z_pengxingchen-91_pose_a78721da`，CPU部分run为`artifacts/runs/20261004T125001Z_pengxingchen-91_pose_cpu_de9e211e`。紧凑暂停记录随Git；完整runs、模型、Conda与PNG不随Git。PNG可按冻结清单重建，原审核数据无需重新标注。

下一服务器在收到用户继续指令后按以下顺序处理：

1. 检查本地改动，fetch后尽可能fast-forward到main；读本交接与[环境指南](next_stage_server_guide.md)，建立Conda spatialframe并检查依赖。不要假定旧机绝对路径或GPU编号。
2. 使用本机可用位置的固定模型：`python scripts/download_model.py --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --out 本机模型目录`。首次恢复检查下载状态、数据与模型来源，之后复用有效检查。不要以未固定的main下载替代本次checkpoint。
3. **现有运行器的迁移限制：** v1协议保存了旧模型绝对路径及完整下载manifest；`run --model`当前不覆盖该冻结路径，只有prepare使用此参数。新下载即使权重相同，manifest也可能不同。若不能恢复完全一致的路径/manifest，先新增版本化迁移登记／运行入口，绑定本机模型并验证同revision与文件哈希，保持11组提示、几何、样本、解码和预算不变。保留v1及原源码；不要编辑v1协议、伪造旧下载记录或绕过verify。新增文件同步登记file_index。此为迁移适配，不是重新挑选实验条件。
4. 叠图字体为`/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf`，SHA在protocol.style.font_sha256。字体与源码一致时运行`python -m mirrorframe.pose_diagnostic rebuild-views`恢复PNG并核对全部哈希。可从旧机单独复制字体/派生PNG；若不可恢复相同字体，使用新协议如实记录展示变化，不宣称逐像素复现。
5. 输入与模型就绪、单张GPU确实空闲后启动新run。原运行器不支持resume；从所有11组×4条smoke重新开始，再运行11组×64条dev，不与旧CPU部分记录拼接。本轮无需默认启动CPU备用。若采用原v1条件，命令为`python -m mirrorframe.pose_diagnostic run --wait-seconds 60`；迁移新版用对应入口，避免长时间空等。
6. 完整结束后用对应report生成新results，运行results/browser核验并查看真实输入；按匿名与审核身份分别比较单题、配对、body/screen、纠错/致错、格式敏感性和成本。只有这一阶段完成才能回答当前最佳组合。更新progress/index、适用测试、提交推送并核对远端同步。

可直接给下一会话的指令：

> 阅读AGENTS.md、docs/progress.md和docs/pose_diagnostic_v1_report.md的暂停交接，继续完成已冻结的11组关键点/骨架输入对照。保留旧run，不重做标注，不训练；先处理本机环境、固定模型及协议路径迁移，空闲单GPU启动全新完整run，再交付真实结果与分析。Agent工具选择想法已在implementation_plan记录，待本实验后推进。
