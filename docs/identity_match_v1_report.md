# 原图身份信息匹配对照

用途：记录现有数据单种子M_REP/M_ID实验。使用：与metrics.json、verification.json、run_index.json及review.html交叉核对。输入为冻结训练与真实预测，输出为开发结论。

## 结论与下一步

**当前没有足够证据证明匹配身份监督优于重复答案监督。** 已验证：dev单题142→145/200，配对51→53/100；配对差+2个百分点，探索性95%区间[-3,+7]个百分点，包含零。7题纠错、4题致错；body增加5题，screen减少2题，左右两类body召回均上升。旧dev配对增加2，新dev不变；校准单题减少1而配对增加1。合理推断是这次特定干预产生小幅且不一致的变化；是否稳定、是否真正改善身份绑定仍待验证，不能将其作为论文主方法优势。

下一步先由独立集成任务核对本报告/raw、结合并行CPU诊断，再选唯一后续实验；本分支不自动追加训练。若继续研究，优先针对已观察到的参照系错误设计可区分结构绑定与类别偏置的冻结干预，而不是直接增加训练量或GRPO。本轮不要求下载新数据，但现有数据只能支持开发结论。

两组从同一原始Qwen3.5-4B独立初始化同配置LoRA，仅用320对训练原图；答案slot相同，状态slot的共同auxiliary_side分别监督为body_identity或semantic_answer。所有用户输入、目标结构和token长度匹配；仅辅助值不同。53对备用train作校准，100对dev作方案确定后的开发评价；历史暴露与辅助来源保留，evidence_verified=false。

|划分|组|正确/题数|两题均正确/对数|body|screen|身体左召回|身体右召回|
|---|---|---|---|---|---|---|---|
|calibration|M_REP|75/106|28/53|60.4%|81.1%|51.5%|75.0%|
|calibration|M_ID|74/106|29/53|60.4%|79.2%|54.5%|70.0%|
|dev_old|M_REP|114/160|42/80|60.0%|82.5%|42.9%|78.9%|
|dev_old|M_ID|117/160|44/80|66.2%|80.0%|50.0%|84.2%|
|dev_new|M_REP|28/40|9/20|65.0%|75.0%|70.0%|60.0%|
|dev_new|M_ID|28/40|9/20|65.0%|75.0%|80.0%|50.0%|
|dev|M_REP|142/200|51/100|61.0%|81.0%|48.1%|75.0%|
|dev|M_ID|145/200|53/100|66.0%|79.0%|55.8%|77.1%|
|calibration_same|M_REP|16/28|4/14|35.7%|78.6%|40.0%|25.0%|
|calibration_same|M_ID|16/28|5/14|42.9%|71.4%|50.0%|25.0%|
|calibration_opposite|M_REP|59/78|24/39|69.2%|82.1%|56.5%|87.5%|
|calibration_opposite|M_ID|58/78|24/39|66.7%|82.1%|56.5%|81.2%|
|dev_old_same|M_REP|36/56|9/28|50.0%|78.6%|35.3%|72.7%|
|dev_old_same|M_ID|36/56|10/28|53.6%|75.0%|41.2%|72.7%|
|dev_old_opposite|M_REP|78/104|33/52|65.4%|84.6%|48.0%|81.5%|
|dev_old_opposite|M_ID|81/104|34/52|73.1%|82.7%|56.0%|88.9%|
|dev_new_same|M_REP|8/16|1/8|37.5%|62.5%|60.0%|0.0%|
|dev_new_same|M_ID|8/16|1/8|37.5%|62.5%|60.0%|0.0%|
|dev_new_opposite|M_REP|20/24|8/12|83.3%|83.3%|80.0%|85.7%|
|dev_new_opposite|M_ID|20/24|8/12|83.3%|83.3%|100.0%|71.4%|
|dev_same|M_REP|44/72|10/36|47.2%|75.0%|40.9%|57.1%|
|dev_same|M_ID|44/72|11/36|50.0%|72.2%|45.5%|57.1%|
|dev_opposite|M_REP|98/128|41/64|68.8%|84.4%|53.3%|82.4%|
|dev_opposite|M_ID|101/128|42/64|75.0%|82.8%|63.3%|85.3%|

|dev组|类别|召回正确/总数|召回率|
|---|---|---|---|
|M_REP|body/left|25/52|48.1%|
|M_REP|body/right|36/48|75.0%|
|M_REP|screen/left|51/56|91.1%|
|M_REP|screen/right|30/44|68.2%|
|M_ID|body/left|29/52|55.8%|
|M_ID|body/right|37/48|77.1%|
|M_ID|screen/left|49/56|87.5%|
|M_ID|screen/right|30/44|68.2%|

|划分|组|格式失败|unknown|body预测left/right|screen预测left/right|
|---|---|---|---|---|---|
|calibration|M_REP|0|0|22/31|34/19|
|calibration|M_ID|0|0|24/29|31/22|
|dev|M_REP|0|0|37/63|65/35|
|dev|M_ID|0|0|40/60|63/37|

|dev比较|纠错|致错|单题净变化/95%区间|配对净变化/95%区间|
|---|---|---|---|---|
|M_REP__M_ID|7|4|1.5% / [-0.015, 0.045]|2.0% / [-0.03, 0.07]|

区间按source_group配对bootstrap 2000次、seed20260920；为探索性开发区间，不能消除历史暴露或单种子限制。unknown/格式失败仍计错。

|训练组|单GPU训练壁钟秒|显存峰值GB|监督token|用户前缀token|视觉token|辅助值token|
|---|---|---|---|---|---|---|
|M_REP|2855.8|11.20|68982|544476|227800|640|
|M_ID|2596.4|11.20|68982|544476|227800|640|

同样本顺序与160次名义optimizer更新；继承原调度最后一步LR=0，159次非零学习率更新。input_tokens指用户前缀，完整处理序列token=前缀+监督；视觉token包含在前缀内。本轮逐例完整模板长度相同、token权重相同，但不据此宣称实际计算耗时相同。训练秒数含CPU输入准备与checkpoint保存，是单GPU训练壁钟时间，并非CUDA kernel事件时间或在线延迟。训练初始化哈希一致且最终权重均变化，旧adapter和smoke权重均未用于正式初始化。

解释边界：M_ID−M_REP隔离共同中性辅助字段的身份信息与重复当前答案内容。body题辅助值相同，训练差异仅来自部分screen题。即使阳性也不能单凭本实验声称学会身体结构绑定，阴性也不否定其他身份建模方法。相同/相反子集按冻结标签预定，属于探索性辅助解释。旧I/G训练模板不同，不作跨模板因果归因。没有根据dev修改规则、选checkpoint或追加训练。

完整权重、run/source_snapshot与steps保留独立任务NAS，紧凑raw和指标随Git；review.html内嵌原图缩略图，仅供核验，实际模型原图哈希见逐题记录。

|评价组：校准＋dev共306题|生成token|输入token|视觉token|组件总秒|生成组件秒|峰值GB|
|---|---|---|---|---|---|---|
|M_REP|3060|167322|53050|272.78|265.14|9.30|
|M_ID|3060|167322|53050|258.24|249.82|9.30|

评价时间为逐题组件累计，不含模型初始化，不称在线端到端延迟。训练实际辅助值监督均为640 token；206/640状态任务（32.2%）、206/1280序列（16.1%）不同，序列化目标恰好206个token不同，占68982监督token约0.30%。这些仅描述干预范围，不认定为结果原因，也不据此追加训练或调权。

## 运行、核验与存储交接

- 基点4d894a5；推理源身份由protocol与各run/source_snapshot固定，最终交接提交不是推理源码提交。正式协议SHA256：0977521d05d39b04931e3920527034ed5aa0b23b63b33cfa929aaa5d486c6dea。
- 主机pengxingchen-91，同NAS；正式两组只用GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2。M_ID smoke曾在GPU1完成，随后外部占用导致两次claim_gpu失败，均未加载模型/训练；旧协议及失败记录以_resource_gpu1保留。父执行方明确重新分配GPU0后，M_REP smoke和两组正式训练从base新建run，不是断点恢复。
- 顺序托管进程795921及全部训练/评价PID已退出，sequence_exit_code.txt为0，没有本任务计算/等卡驻留。未启动新的页面服务，由集成任务提供统一入口。
- 最终完整unittest：161项通过，33.852秒；报告器再次严格解析全部612条raw，核对整数成绩、1280步顺序、160次更新/159非零LR、同初始化、实际权重变化、逐例匹配token、adapter SHA以及旧结果输入身份。日志在artifacts/identity_match_v1/tests_delivery.log与results/verification.json。
- 结果与自含逐题页面：[review.html](../artifacts/identity_match_v1/results/review.html)、[metrics.json](../artifacts/identity_match_v1/results/metrics.json)、[run_index.json](../artifacts/identity_match_v1/results/run_index.json)、[历史参照](../artifacts/identity_match_v1/results/historical_reference.json)。306题原图、两组raw及改善/退化、相同/相反筛选；缩略图不是模型实际输入替代物。
- 权重与完整runs在/root/nas/spatialframe_tasks/identity-match/artifacts/runs/。M_ID训练20261016T064311Z_pengxingchen-91_identity_match_M_ID_train_354fabea；M_REP训练20261016T072653Z_pengxingchen-91_identity_match_M_REP_train_4d5d6612；各自adapter/保存权重。精确文件SHA见training_M_ID/M_REP.json，权重不提交普通Git。
- M_ID评价20261016T081537Z_pengxingchen-91_identity_match_M_ID_eval_3ede2be0；M_REP评价20261016T082056Z_pengxingchen-91_identity_match_M_REP_eval_005e8d0b。全部compact raw、训练steps、协议和结果随Git；完整runs、准备源码快照和权重须从NAS转移，不声称Git含权重。
- 独立clone的历史pack有lion09.jpg坏blob，已用原工作文件一致Git OID写入正确loose对象，仅修本clone；该图不在实验输入。未下载数据、未修改其他checkout。
- 本分支research/identity-match-v1-20261016交付后由父任务独立审查、正常集成，不由本任务修改main。无未运行组；历史资源失败完整保留。evidence_verified=false及所有历史开发暴露边界不变。
