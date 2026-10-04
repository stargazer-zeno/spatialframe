# 关键点、骨架与输入组合开发对照

用途：记录11组固定输入实验及结论。使用：结合冻结协议、原始输出、指标和只读输入页面复核。当前已按用户要求暂停：CPU31条smoke、dev 0条，不能把输入检查当模型实验结果。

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

## 暂停与跨服务器续接

2026-10-04用户要求暂停以节省等待开销。GPU等待与CPU推理均已停止，退出143；完整状态和31条CPU原始输出见[pause_handoff.json](../artifacts/pose_diagnostic_v1/pause_handoff.json)。无dev预测，不选胜出组、不作新准确率结论。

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
