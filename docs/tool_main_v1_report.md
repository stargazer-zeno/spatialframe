# 查询修复与固定工具主干对照

用途：交付现有数据上的C0／OLD_CT／NEW_CT真实对照，判断查询修复是否产生回答收益。使用方式：先看主结论与表格，再查看[完整指标](../artifacts/tool_main_v1/metrics.json)、[逐题页](../artifacts/tool_main_v1/index.html)和[运行协议](../artifacts/tool_main_v1/protocol.json)。

## 结论

**保留v3工程修复，但目前不足以把自动工具作为优于原图的主方法。** 合并dev上新工具143/200，旧工具134/200，原图141/200；配对正确54/100、49/100、53/100。新工具明显缓解旧工具的损害，但相对原图仅净增2题、1对，身体题总成绩及左右召回完全相同，净增来自screen。下一步优先汇总并行身份监督消融，不扩展GRPO、提示搜索或工具复杂度。

这是历史暴露语料、单checkpoint的开发结果，不能称独立泛化验证。全部失败、回退及负结果纳入分母；未根据calibration/dev结果修改规则或追加实验。

## 改动与既有诊断

v3独立保留旧fixed_tools及v2，保持检测/姿态模型、阈值、NMS、候选选择、裁剪和渲染不变。保留球拍最长匹配、主体角色与末尾部位分离及可表达动作；普通残留修饰词改为warning，不再整题拒绝。关键否定、无法确定主体/目标及矛盾方向仍明确unavailable；不借用审核框或答案修复定位。

640道main train：v2允许40，v3允许576（90%），其中536带未完整表达限定的warning；64拒绝＝主体结构32、目标类别18、否定14。576条可执行查询中，相对旧定位器的实际后端查询496变化、80相同。这是**查询许可率，不是语义或定位准确率**。[逐项查询](../artifacts/tool_main_v1/training_queries.jsonl)与[变化汇总](../artifacts/tool_main_v1/query_change_summary.json)保留未表达语义。

直接复用既有40图助手诊断：29遗漏限定、7明显误译、4基本保留；对应本轮最长词匹配、部位解析和显式warning的动机。原第一遍SHA已核实，不重做审查，不把这些判断升级为独立真值；`assistant_visual_review`、`human_review=null`、`evidence_verified=false`不变。详见[原审查报告](query_repair_v2_report.md)。仅改变查询不保证目标变正确。

## 实验与真实结果

使用input_search_v1相同的轨迹训练前assisted SFT adapter；原图单张262144像素、相同C提示、贪心解码、256输出token上限。失败CT精确回退C0请求。320对train只开发规则，53对备用train校准检查，80对主dev与20对备用dev固定评价。没有训练、下载新数据或人工等待。

旧C0/CT共612条，经原artifact_manifest哈希、checkpoint、输入图片、提示、解析和依赖身份核查后复用；NEW_CT真实生成306条。两条训练smoke一条工具成功、一条真实不可用，两条模型输出均严格解析；另核对精确回退。校准后未选候选或调整查询。

| 集合 | C0正确题／配对 | OLD_CT正确题／配对 | NEW_CT正确题／配对 |
|---|---:|---:|---:|
| calibration：106题／53对 | 75／29 | 75／28 | 78／30 |
| 原dev：160题／80对 | 113／43 | 107／39 | 115／43 |
| 备用dev：40题／20对 | 28／10 | 27／10 | 28／11 |
| 合并dev：200题／100对 | 141／53 | 134／49 | 143／54 |

合并dev的C0／OLD_CT／NEW_CT分别为：body **62／59／62**，screen **79／75／81**；body-left **29/52／26/52／29/52**，body-right **33/48／33/48／33/48**。原dev的body-left多对1题、body-right少对1题，备用dev恰好相反；合并不退化不代表每个子集都不退化。全部918条回答均通过严格格式解析。

- NEW_CT对C0：14纠错、12致错；单题+1pp，源图bootstrap 95%区间[-4.5,+6]pp；主指标配对+1pp，区间[-6,+8]pp。
- NEW_CT对OLD_CT：11纠错、2致错；单题+4.5pp，区间[+1,+8]pp；配对+5pp，区间[0,+11]pp。
- 校准NEW_CT对C0：5纠错、2致错；78对75题，30对29配对，不作为重新训练或选择的依据。

均按source_group做2000次配对bootstrap，seed20260920；区间为探索性开发区间。相对旧工具有改善信号，相对原图的主指标并未排除无收益。

## 改善从哪里来、成本是多少

合并dev旧工具156/200可用，新工具136/200可用；全306题分别224/306与198/306。新查询许可270/306，但许可后也可能因歧义候选、无有效检测或锚点失败而不可用。

| dev可用状态 | 题数 | C0／OLD_CT／NEW_CT正确数 | 新对旧净变化 |
|---|---:|---:|---:|
| 新旧均可用 | 118 | 84／80／82 | +2 |
| 旧可用、新回退 | 38 | 28／25／28 | +3 |
| 旧失败、新可用 | 18 | 10／10／14 | +4 |
| 新旧均回退 | 26 | 19／19／19 | 0 |

因此9题改善不全是新定位更准确：其中3题来自回退避开旧观察的损害；新旧均可用的118题仍比C0少对2题。以上为描述性分组，不是新的独立实验或目标框准确率。

为省计算，仅当原图SHA与完整查询trace均一致时共享一次真实观察；body/screen答案生成仍各自独立，不共享答案。306题对应153个唯一请求，实际364次后端检测/姿态调用、1721.73秒定位组件耗时；按每题重放计为728次、3443.45秒。失败调用计费，预检拒绝有实测耗时且后端调用0。旧工具本轮不新增调用，历史逐题记录为822次、4135.15秒，不能称本轮实际消耗。缓存与渲染均不产生新证据。

NEW_CT实际回答306题，输入167322 tokens（含53050视觉tokens），输出3060 tokens；回答组件251.10秒，不含初始化。dev回答组件p50/p95为C0 0.771/0.815秒（历史）、OLD_CT 0.789/1.037秒（历史）、NEW_CT 0.776/1.047秒（本轮）。这些是分离组件记录，**不是在线端到端延迟或同场运行速度对照**。

## 核验与交付

- 全套152项unittest通过（13.104秒）；[测试日志](../artifacts/tool_main_v1/tests_delivery.log)。
- [独立审计](../artifacts/tool_main_v1/independent_audit.json)从raw重新计数918条，逐项匹配整数、配对和转移；检查306工具记录、模型输入SHA、源码快照。108条NEW_CT回退与对应C0的图像、提示和原始回答完全一致；根代理另行复算得到相同结论。
- [真实Chromium检查](../artifacts/tool_main_v1/browser.json)：306题、918图全部解码，改善/退化及集合筛选通过，无页面错误；[截图](../artifacts/tool_main_v1/review.png)已实际查看。仅验证本机HTTP，不声称用户SSH转发已验证。
- 查看入口：<http://127.0.0.1:8770/>。只保留此只读HTTP服务，PID776940；模型/工具进程已退出，指定GPU0释放至1MiB/0%，无等待器或驻留。GPU1的独立任务不受影响。
- 运行主机pengxingchen-91，共享NAS；分支research/tool-main-20261016。实现提交7137559；冻结准备以01a3306为基点加源码SHA，真实运行的完整source_snapshot为精确代码证据，区别于最终文档提交。详细身份见[runtime_identity.json](../artifacts/tool_main_v1/runtime_identity.json)。
- 工具run：`artifacts/runs/20261016T021556Z_pengxingchen-91_tool_main_tools`；模型run：`artifacts/runs/20261016T024559Z_pengxingchen-91_tool_main_infer`。均在本任务checkout，不改原仓库；完整运行与PNG留NAS，紧凑raw/协议/指标/审计/HTML/截图随Git。29MB页面缩略图与smoke视图可由既有原图/观察重建，不作为新数据或独立证据，不上传普通Git；本轮无新增权重或必须另传的不可替代checkpoint。

复核命令（从任务checkout运行）：

```bash
PYTHONPATH=$PWD/src conda run -n spatialframe python -m unittest discover -s tests -v
LD_LIBRARY_PATH=/root/.cache/spatialframe-browser-deps/root/usr/lib/x86_64-linux-gnu PYTHONPATH=$PWD/src conda run --no-capture-output -n spatialframe python scripts/check_tool_main.py --browser-url http://127.0.0.1:8770/
```

本分支任务已完成，无未运行组。下一动作是与身份监督分支一起审查集成，依据两个主干实验选择唯一后续实验；不把工程bug修复包装成身份推理创新，也不以新数据收集阻塞当前结果汇总。
