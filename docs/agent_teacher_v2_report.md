# 公平工具教师与 Agent-v2 匹配对照

用途：报告冻结单种子开发实验；结合raw、整数复算和逐题页面阅读。历史开发暴露与evidence_verified=false不变。

## 五个问题的结论

1. **公平接口下有105个严格工具纠错机会，占1280题的8.20%。** 必须是D合法但内容错误、T合法正确且工具可用。工具可用894题中，同时有205个致错；另外386题不可用，不能作为成功工具调用正例。D/T均无格式失败或unknown。D为1010/1280题、396/640对正确；T降为913/1280题、317/640对。完整正确性交叉包含不可用路径，因此纠错164、致错261，与互斥可用性五类不能混用。事后oracle为1174/1280题、538/640对，仅描述两条已有路径的空间。
2. **旧162条调用正例中65条（40.12%）来自直答格式失败，原证据不足以支持内容纠错监督。** 公平重建后，这65条中10条仍满足严格条件、55条被移除；其余97条合法错误中94条保留、3条移除。总体保留104、移除58、新增1，得到105条。不能把65条都解释为没有真实工具机会，也不能把本轮移除58条全归因于旧格式失败。
3. **Agent-v2没有超过匹配控制。** 主指标两题均正确：旧dev为52/100对55/100（差−3.00个百分点，95%配对区间[−10.00,+4.00]）；新评价为62/92对64/92（差−2.17个百分点，区间[−11.96,+7.61]）。单题分别147/200对149/200、151/184对152/184。区间跨零，不声称稳定劣化，但没有支持工具选择增益的证据。
4. **Agent-v2动态相对自身公平直答的主指标增益没有跨两个划分成立。** 旧dev由51/100到52/100，差+1.00个百分点、区间[−2.00,+4.00]；新评价均62/92，差0、区间[−3.26,+3.26]。动态仅调用1/200、5/184题。强制直答与自主回答的前缀不同，即使不调用也可能改变答案；这些微小差异不能全部归因于工具。动态还低于自身FIXED的61/100、63/92（差−9.00、−1.09个百分点）。旧Agent历史参考为58/100、66/92，也高于本轮动态；它不是匹配控制。
5. **本轮不建议直接进入RL，完成交付后停止。** 唯一建议的后续任务：基于已保存机会表，诊断并修复工具后回答的左右偏移，首先减少右侧题的工具致错。105个严格正例全是left，而205个可用致错中200个是right；预测left从497增至906。不可用消息后也存在偏移，现有证据尚不能把原因定位到几何检测器；应把实际观察与工具后消息/回答接口的影响区分清楚。本轮不开展这项修复、不追加训练或搜索。

## 匹配对照与结论边界

两组独立从同一已验收V640初始化，均2560记录槽、1646有效记录、914零贡献槽、320名义更新/319非零学习率有效更新。有效监督覆盖1280题，决策槽有效366题。仅105个决策目标不同：A-Control为正确answer，Agent-v2为locate；槽2实际工具历史和答案、样本顺序、掩码、有效权重1均相同。这个对照测量“将纠错题的直接答案目标替换为调用目标”的增量，并不纯粹隔离动作token。目标token分别19752和19227，实际成本单列。

A-Control公平直答对V640：旧dev单题146→147、配对55→54；新评价单题139→150、配对53→64。新评价的答案监督增益无需自主工具选择，不能归给Agent调用策略。旧dev原80对中，Agent-v2动态44/80、控制46/80、自身直答42/80；追加20对为8/20、9/20、9/20，不能只挑选有利子集。

原V640固定工具相对直答在旧dev纠错27/致错31、新评价16/30；训练后Agent-v2对应16/9与16/18。工具收益随训练和划分变化，不能笼统声称工具对所有模型都无用。当前训练教师的左右偏移和新评价致错风险仍需优先解决。

32道冻结train在线题全部完成，actual_on_demand模式下自主请求0、实际后端调用0、缓存命中0。没有强制补调用，因此本轮没有新的在线工具执行成功证据；仅验证该模型在该子集选择直答的流程。历史工具执行及离线精确重放证据保留，不能替代这次零调用事实。

所有题含格式失败/unknown进入分母。2000次bootstrap按source_group配对抽样、seed20260920；这些是单种子且有历史开发暴露的区间，evidence_verified=false，不是独立新来源泛化证明。校准完整运行后再评价旧dev、新评价；未挑选超参/checkpoint、追加epoch或种子。下面保留全部自动汇总及成本；最终验收证据随交付另附。

## 全部指标与成本

公平接口下严格工具纠错正例 105/1280；可用性分层 {'direct_wrong_tool_correct': 105, 'direct_correct_tool_wrong': 205, 'both_correct': 516, 'both_wrong': 68, 'tool_unavailable': 386}。
格式/unknown：{'d_format_failure': 0, 't_format_failure': 0, 'd_unknown': 0, 't_unknown': 0}。事后gold路径oracle为 {'question_correct': 1174, 'question_n': 1280, 'pair_correct': 538, 'pair_n': 640, 'deployable': False}，不可部署，不进入模型。
教师左右分布：{'call_positive_by_gold': {'left': 105, 'right': 0}, 'available_harm_by_gold': {'left': 5, 'right': 200}, 'predicted': {'C0_FORCED_ANSWER': {'right': 783, 'left': 497}, 'FIXED': {'left': 906, 'right': 374}}}；成功观察、失败消息与工具后回答接口的贡献未分离，不把左右偏移直接归因于定位器。
旧162调用正例中65由直答格式失败造成，不能作为真实工具内容纠错；逐题变化见teacher_audit/old_new_cross.json。

|划分|模型/模式|正确/题|两题均正确/对|调用|格式失败|
|---|---|---|---|---|---|
|calibration|V640/C0_FORCED_ANSWER|74/106|26/53|0|0|
|calibration|V640/FIXED|76/106|28/53|106|0|
|calibration|V640/DYNAMIC|74/106|26/53|0|0|
|calibration|A-Control/C0_FORCED_ANSWER|79/106|29/53|0|0|
|calibration|A-Control/FIXED|79/106|30/53|106|0|
|calibration|A-Control/DYNAMIC|78/106|28/53|0|0|
|calibration|Agent-v2/C0_FORCED_ANSWER|72/106|23/53|0|0|
|calibration|Agent-v2/FIXED|78/106|28/53|106|0|
|calibration|Agent-v2/DYNAMIC|74/106|24/53|1|0|
|calibration|Old-Agent-reference/DYNAMIC|77/106|29/53|46|0|
|old_dev|V640/C0_FORCED_ANSWER|146/200|55/100|0|0|
|old_dev|V640/FIXED|142/200|48/100|200|0|
|old_dev|V640/DYNAMIC|145/200|53/100|0|1|
|old_dev|A-Control/C0_FORCED_ANSWER|147/200|54/100|0|0|
|old_dev|A-Control/FIXED|151/200|60/100|200|0|
|old_dev|A-Control/DYNAMIC|149/200|55/100|0|0|
|old_dev|Agent-v2/C0_FORCED_ANSWER|144/200|51/100|0|0|
|old_dev|Agent-v2/FIXED|151/200|61/100|200|0|
|old_dev|Agent-v2/DYNAMIC|147/200|52/100|1|0|
|old_dev|Old-Agent-reference/DYNAMIC|150/200|58/100|82|0|
|new_eval|V640/C0_FORCED_ANSWER|139/184|53/92|0|0|
|new_eval|V640/FIXED|125/184|39/92|184|0|
|new_eval|V640/DYNAMIC|139/184|52/92|0|2|
|new_eval|A-Control/C0_FORCED_ANSWER|150/184|64/92|0|0|
|new_eval|A-Control/FIXED|152/184|67/92|184|0|
|new_eval|A-Control/DYNAMIC|152/184|64/92|0|0|
|new_eval|Agent-v2/C0_FORCED_ANSWER|149/184|62/92|0|0|
|new_eval|Agent-v2/FIXED|147/184|63/92|184|0|
|new_eval|Agent-v2/DYNAMIC|151/184|62/92|5|0|
|new_eval|Old-Agent-reference/DYNAMIC|152/184|66/92|70|0|
|old_dev_original80|V640/C0_FORCED_ANSWER|117/160|45/80|0|0|
|old_dev_original80|V640/FIXED|117/160|40/80|160|0|
|old_dev_original80|V640/DYNAMIC|116/160|43/80|0|1|
|old_dev_original80|A-Control/C0_FORCED_ANSWER|121/160|45/80|0|0|
|old_dev_original80|A-Control/FIXED|126/160|52/80|160|0|
|old_dev_original80|A-Control/DYNAMIC|122/160|46/80|0|0|
|old_dev_original80|Agent-v2/C0_FORCED_ANSWER|117/160|42/80|0|0|
|old_dev_original80|Agent-v2/FIXED|126/160|53/80|160|0|
|old_dev_original80|Agent-v2/DYNAMIC|121/160|44/80|1|0|
|old_dev_original80|Old-Agent-reference/DYNAMIC|123/160|49/80|64|0|
|old_dev_added20|V640/C0_FORCED_ANSWER|29/40|10/20|0|0|
|old_dev_added20|V640/FIXED|25/40|8/20|40|0|
|old_dev_added20|V640/DYNAMIC|29/40|10/20|0|0|
|old_dev_added20|A-Control/C0_FORCED_ANSWER|26/40|9/20|0|0|
|old_dev_added20|A-Control/FIXED|25/40|8/20|40|0|
|old_dev_added20|A-Control/DYNAMIC|27/40|9/20|0|0|
|old_dev_added20|Agent-v2/C0_FORCED_ANSWER|27/40|9/20|0|0|
|old_dev_added20|Agent-v2/FIXED|25/40|8/20|40|0|
|old_dev_added20|Agent-v2/DYNAMIC|26/40|8/20|0|0|
|old_dev_added20|Old-Agent-reference/DYNAMIC|27/40|9/20|18|0|

|划分|比较（后者减前者）|纠错/致错|配对差|配对95%区间|
|---|---|---|---|---|
|old_dev|A-Control/DYNAMIC__Agent-v2/DYNAMIC|6/8|-0.0300|[-0.1, 0.04]|
|old_dev|Agent-v2/C0_FORCED_ANSWER__Agent-v2/DYNAMIC|4/1|0.0100|[-0.02, 0.04]|
|old_dev|Agent-v2/FIXED__Agent-v2/DYNAMIC|11/15|-0.0900|[-0.18, -0.01]|
|old_dev|V640/C0_FORCED_ANSWER__A-Control/C0_FORCED_ANSWER|9/8|-0.0100|[-0.08, 0.05]|
|old_dev|Old-Agent-reference/DYNAMIC__Agent-v2/DYNAMIC|10/13|-0.0600|[-0.14, 0.02]|
|old_dev|V640/C0_FORCED_ANSWER__V640/FIXED|27/31|-0.0700|[-0.2, 0.06]|
|old_dev|A-Control/C0_FORCED_ANSWER__A-Control/FIXED|8/4|0.0600|[0.01, 0.12]|
|old_dev|Agent-v2/C0_FORCED_ANSWER__Agent-v2/FIXED|16/9|0.1000|[0.02, 0.18]|
|new_eval|A-Control/DYNAMIC__Agent-v2/DYNAMIC|11/12|-0.0217|[-0.11956521739130435, 0.07608695652173914]|
|new_eval|Agent-v2/C0_FORCED_ANSWER__Agent-v2/DYNAMIC|3/1|0.0000|[-0.03260869565217391, 0.03260869565217391]|
|new_eval|Agent-v2/FIXED__Agent-v2/DYNAMIC|19/15|-0.0109|[-0.11956521739130435, 0.10869565217391304]|
|new_eval|V640/C0_FORCED_ANSWER__A-Control/C0_FORCED_ANSWER|14/3|0.1196|[0.043478260869565216, 0.20652173913043478]|
|new_eval|Old-Agent-reference/DYNAMIC__Agent-v2/DYNAMIC|18/19|-0.0435|[-0.15217391304347827, 0.07608695652173914]|
|new_eval|V640/C0_FORCED_ANSWER__V640/FIXED|16/30|-0.1522|[-0.2717391304347826, -0.043478260869565216]|
|new_eval|A-Control/C0_FORCED_ANSWER__A-Control/FIXED|9/7|0.0326|[-0.03260869565217391, 0.10869565217391304]|
|new_eval|Agent-v2/C0_FORCED_ANSWER__Agent-v2/FIXED|16/18|0.0109|[-0.10869565217391304, 0.11956521739130435]|

|训练组|有效记录/保留槽|有效监督题/决策题|目标token|模型输入/视觉token|非零梯度/LR更新|训练墙钟秒|峰值显存字节|
|---|---|---|---|---|---|---|---|
|A-Control|1646/2560|1280/366|19752|799425/447974|320/319|3103.043|11528370176|
|Agent-v2|1646/2560|1280/366|19227|798900/447974|320/319|3051.590|11528370176|

无loss槽不计有效监督记录，但保留在2560槽和320次名义更新中；训练墙钟包含预处理/日志，不冒称纯GPU kernel时间。
动态没有在两个评价划分同时超过匹配控制和自身公平直答，不能据旧Agent提升归因于工具选择，本轮不默认进入RL。
未按结果重训、挑checkpoint或增加种子。两组目标长度与实际成本不同，不声称纯动作token隔离。
在线冻结32题：{'n': 32, 'requests': 0, 'actual_backend_calls': 0, 'success': 0, 'unavailable': 0, 'cache_hits': 0, 'components': {'end_to_end_seconds': 30.809877928346395, 'decision_seconds': 30.800577227957547, 'generation_seconds': 30.01625995710492, 'generated_tokens': 416, 'visual_tokens': 5425, 'image_encodings': 32}, 'tool_components': {'backend_load_seconds': 0, 'current_backend_seconds': 0, 'render_seconds': 0, 'dispatch_seconds': 0}, 'note': 'frozen train subset, process check only; zero requests is not autonomous backend success'}。
全部题含unknown/格式失败进入分母；完整body/screen、身体左右召回、工具失败和token成本见metrics.json及costs.json。
报告生成后的独立raw复算、浏览器、全量输入token核验和最终272项测试均已通过；验收绑定见下节。

## 验收、复现入口与存储

- [教师审计与逐题交叉](../artifacts/agent_teacher_v2/teacher_audit/report.md)、[1280题教师页面](../artifacts/agent_teacher_v2/teacher_audit/review.html)、[490题评价页面](../artifacts/agent_teacher_v2/results/review.html)。页面含原图、实际V3观察（可用时）、各模型动作/答案/原文，以及改善/退化筛选；工具ok不表示定位正确。Chromium实测教师1087张/评价400张独立图像解码，全部筛选通过、零JS错误，临时127.0.0.1服务已关闭。截图人工查看仅确认呈现，不增添几何人审证据。
- [完整指标与区间](../artifacts/agent_teacher_v2/results/metrics.json)、[训练与推理成本](../artifacts/agent_teacher_v2/results/costs.json)、[独立整数/张量核验](../artifacts/agent_teacher_v2/results/independent_recount.json)：50个报告单元、40项比较复算一致；两组各112/112张量改变，原始V640序列化张量重建共同初始化一致。
- [全量token核验](../artifacts/agent_teacher_v2/results/token_input_verification.json)：11个run、7009生成回合、4062种独有实际图像历史，input_ids重建和生成token解码全部一致。仅CPU处理器核验，无新增模型推理，不修补原始输出。
- [最终验收清单](../artifacts/agent_teacher_v2/results/delivery_audit.json)、[272项完整测试日志](../artifacts/agent_teacher_v2/tests_final_full.log)（21.394秒）、[紧凑文件来源与SHA](../artifacts/agent_teacher_v2/compact_manifest.json)、[模型索引](../artifacts/agent_teacher_v2/model_index.json)。82份紧凑记录与完整run原件字节一致，所有计算/审计进程已退出，没有GPU等待器。

完整教师run保存在NAS：`/root/nas/spatialframe_tasks/visual-agent-rl-v1/artifacts/runs/20261031T023535Z_pengxingchen-91_agent_teacher_v2_teacher`；匹配训练与评价run：`/root/nas/spatialframe_tasks/visual-agent-rl-v1/artifacts/runs/20261031T024536Z_pengxingchen-91_agent_teacher_v2_matched`。两组最终adapter分别位于后者的`train_A-Control/adapter`、`train_Agent-v2/adapter`。safetensors SHA分别为`305f50022e9434624dece59ae85cbaab537b8f569c2388dd181f75c94485a211`、`aa3c2bba532eaad205a310982c8037b78a3b523eda54189ee8c514e856a1227d`。

权重、完整run/source snapshot、图像/缓存和环境留NAS；Git保存紧凑raw、训练记录、指标、审计和报告。基础模型Qwen3.5-4B修订`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`在`/root/nas/model/Qwen3.5-4B`；本轮没有下载模型。GitHub单独克隆不能恢复非公开数据、训练adapter或环境，需按模型索引从NAS转移，不能宣称仅Git即可无损重建。

教师推理源提交`9382dbf25f1f7a7f7ce8c685fc2049422bcfbebf`，训练核心冻结提交`b83155dd500b1f72eae05da74a62251f40613085`；运行Git因报告/产物提交不同而变化，实际源快照及SHA已逐阶段绑定。协议SHA为`ff54e9b31506b725b5a9bbccba8a794e855722e6416a97111b5b1d81be79a60f`的完整值以protocol文件和验收清单为准。最终交付提交与这些推理/训练源码提交分开，远端SHA在交付消息核实，避免自引用提交。
