# 原图同图双参照系对照

用途：记录现有数据单种子REPEAT/PAIR实验。使用：与metrics.json、verification.json、run_index.json及review.html交叉核对。输入为冻结训练与真实预测，输出为开发结论。

## 结论与下一步

**本轮完成，但未建立联合双问题训练优于重复问题训练的稳定证据。** 已验证：dev正确142→144/200，配对53→54/100；主配对差+1个百分点，探索性95%区间[-6,+7]个百分点。单题纠错9/致错7，body净变化0，screen增加2题。body左召回27/52→30/52，但右召回35/48→32/48，不能将左侧改善当作整体身体辨别能力提高。

校准配对28→32/53；旧dev42→45/80，新dev11→9/20。预定same子集配对14→12/36，opposite子集39→42/64。合理推断是结果存在参照系及类别间权衡；是否来自更好区分双题、预测侧别偏移或单种子波动仍待验证，现有数据不足以作机制归因。不能将teacher-forced双题训练直接称为学会结构绑定，也不能以此否定所有身份方法。

下一步先完成父任务独立审计、统一页面及集成；不追加训练追分。科研上不建议现在扩大SFT组数或进入GRPO，应先提出能区分真实参照系理解与类别偏移的单一可证伪检验，再决定是否值得继续投入。任何后续实验均由综合报告确定，本分支不自动启动。旧BASE/A/G/I/M_ID/M_REP仅作背景参照，训练目标/模板不同，不以跨任务分数作因果归因。

两组从同一原始Qwen3.5-4B独立初始化同配置LoRA，仅用320对训练原图。每图4slot：双方相同的body/screen单题，PAIR另外两条分别body+screen及screen+body，REPEAT则body+body及screen+screen。每个原问题标签监督3次，单题/answer_1/answer_2各1次。全部assistant目标结构与长度匹配，双题用户上下文及逐例前缀长度不同，不称等计算。53对备用train作校准，100对dev作方案确定后的开发评价；历史暴露与辅助来源保留，evidence_verified=false。

|划分|组|正确/题数|两题均正确/对数|body|screen|身体左召回|身体右召回|
|---|---|---|---|---|---|---|---|
|calibration|REPEAT|73/106|28/53|62.3%|75.5%|60.6%|65.0%|
|calibration|PAIR|79/106|32/53|66.0%|83.0%|63.6%|70.0%|
|dev_old|REPEAT|113/160|42/80|61.3%|80.0%|47.6%|76.3%|
|dev_old|PAIR|116/160|45/80|62.5%|82.5%|54.8%|71.1%|
|dev_new|REPEAT|29/40|11/20|65.0%|80.0%|70.0%|60.0%|
|dev_new|PAIR|28/40|9/20|60.0%|80.0%|70.0%|50.0%|
|dev|REPEAT|142/200|53/100|62.0%|80.0%|51.9%|72.9%|
|dev|PAIR|144/200|54/100|62.0%|82.0%|57.7%|66.7%|
|calibration_same|REPEAT|17/28|5/14|50.0%|71.4%|60.0%|25.0%|
|calibration_same|PAIR|18/28|6/14|50.0%|78.6%|60.0%|25.0%|
|calibration_opposite|REPEAT|56/78|23/39|66.7%|76.9%|60.9%|75.0%|
|calibration_opposite|PAIR|61/78|26/39|71.8%|84.6%|65.2%|81.2%|
|dev_old_same|REPEAT|38/56|11/28|57.1%|78.6%|41.2%|81.8%|
|dev_old_same|PAIR|38/56|11/28|57.1%|78.6%|52.9%|63.6%|
|dev_old_opposite|REPEAT|75/104|31/52|63.5%|80.8%|52.0%|74.1%|
|dev_old_opposite|PAIR|78/104|34/52|65.4%|84.6%|56.0%|74.1%|
|dev_new_same|REPEAT|10/16|3/8|50.0%|75.0%|60.0%|33.3%|
|dev_new_same|PAIR|8/16|1/8|37.5%|62.5%|60.0%|0.0%|
|dev_new_opposite|REPEAT|19/24|8/12|75.0%|83.3%|80.0%|71.4%|
|dev_new_opposite|PAIR|20/24|8/12|75.0%|91.7%|80.0%|71.4%|
|dev_same|REPEAT|48/72|14/36|55.6%|77.8%|45.5%|71.4%|
|dev_same|PAIR|46/72|12/36|52.8%|75.0%|54.5%|50.0%|
|dev_opposite|REPEAT|94/128|39/64|65.6%|81.2%|56.7%|73.5%|
|dev_opposite|PAIR|98/128|42/64|67.2%|85.9%|60.0%|73.5%|

|dev组|类别|召回正确/总数|召回率|
|---|---|---|---|
|REPEAT|body/left|27/52|51.9%|
|REPEAT|body/right|35/48|72.9%|
|REPEAT|screen/left|52/56|92.9%|
|REPEAT|screen/right|28/44|63.6%|
|PAIR|body/left|30/52|57.7%|
|PAIR|body/right|32/48|66.7%|
|PAIR|screen/left|52/56|92.9%|
|PAIR|screen/right|30/44|68.2%|

|划分|组|格式失败|unknown|body预测left/right|screen预测left/right|
|---|---|---|---|---|---|
|calibration|REPEAT|0|0|27/26|31/22|
|calibration|PAIR|0|0|27/26|33/20|
|dev|REPEAT|0|0|40/60|68/32|
|dev|PAIR|0|0|46/54|66/34|

|dev比较|纠错|致错|单题净变化/95%区间|配对净变化/95%区间|
|---|---|---|---|---|
|REPEAT__PAIR|9|7|1.0% / [-0.03, 0.045]|1.0% / [-0.06, 0.07]|

区间按source_group配对bootstrap 2000次、seed20260920；为探索性开发区间，不能消除历史暴露或单种子限制。unknown/格式失败仍计错。

|训练组|单GPU训练壁钟秒|显存峰值GB|监督token|用户前缀token|视觉token|答案值token|
|---|---|---|---|---|---|---|
|REPEAT|2488.6|11.20|17280|539614|227800|1920|
|PAIR|2423.9|11.20|17280|539614|227800|1920|

同样本顺序与160次名义optimizer更新；继承原调度最后一步LR=0，159次非零学习率更新。input_tokens指用户前缀，完整处理序列token=前缀+监督；视觉token包含在前缀内。本轮逐例assistant输出长度相同，用户前缀可不同，token权重相同，不宣称实际计算耗时相同。训练秒数含CPU输入准备与checkpoint保存，是单GPU训练壁钟时间，并非CUDA kernel事件时间或在线延迟。训练初始化哈希一致且最终权重均变化，旧adapter和smoke权重均未用于正式初始化。

解释边界：PAIR−REPEAT测试联合双问题训练与重复问题的整体干预，不是纯身份绑定或contrastive loss。标准teacher forcing令answer_2可以看到前一个assistant gold；REPEAT可复制answer_1，PAIR相反对不能。user输入没有gold，评价仅独立单题，无配对问题或答案。阳性不能独自证明身体结构绑定，阴性不否定其他方法。旧任务模板不同，不作跨模板因果归因。固定same/opposite子集属于探索性辅助分析，未据dev改方案或追加训练。

完整权重、run/source_snapshot与steps保留独立任务NAS，紧凑raw和指标随Git；review.html内嵌原图缩略图，仅供核验，实际模型原图哈希见逐题记录。

|评价组：校准＋dev共306题|生成token|输入token|视觉token|组件总秒|生成组件秒|峰值GB|
|---|---|---|---|---|---|---|
|REPEAT|3060|167322|53050|230.69|224.63|9.30|
|PAIR|3060|167322|53050|288.09|281.18|9.30|

评价时间为逐题组件累计，不含模型初始化，不称在线端到端延迟。完整监督与前缀token逐组实际统计，所有题进入分母，不只计算某个成功子集。

## 运行与核验交接

- 独立checkout：/root/nas/spatialframe_tasks/frame-pair-main；分支research/frame-pair-main-20261017；基点4a7fcdc9d22236c58c80b6183100df5a57e763ae。代码首次冻结提交6c5c872；protocol记录准备基点及实际源码SHA，各run/source_snapshot保留运行源码，后续交接提交不是推理源码身份。
- 协议SHA256：0cd36e6ac294534800b2df68eaecb50bb50ca4197cebb6aaa4134a7f7c751106。现有320对训练、53对校准与100对dev，无新数据下载，未重训或推理旧checkpoint。label来源/evidence_verified=false及历史开发暴露边界不变。
- 主机pengxingchen-91，NAS //172.20.137.85/pengxingchen。准备时GPU0被外部任务占用，父执行方在协议冻结前明确分配GPU1 UUID GPU-d1dfbcd1-99f5-e9ba-f62f-b2b50e596c95；本阶段两smoke、两正式训练、两评价全部使用GPU1，每次加载前检查，没有失败重跑或断点恢复，不改动他人任务。
- 两个smoke各8微步/1更新，覆盖same/opposite各图四slot且权重真实变化；正式两组从base重新独立初始化，同初始trainable SHA8ca6d9e8bc792f30745d7a4d2bc99ab29850b165490f71c55e08c1003604bcfb。最终PAIR SHA9733df1c7362a7a09768c4895bcd8220a862f6accdd720c45d103fcb3e218b93，REPEAT SHAd89ce1231250e96f516fdbfc2b3b8320b8fe32512fb8a24d6fe1d22b19771c09。
- 实际逐组1280有序微步、160更新、159非零LR、逐例assistant mask及结束标记检查通过。所有640原问题标签各3次，single/answer_1/answer_2各1次。逐例prefix可不同，但交换顺序使总和相同：每组17280监督、539614前缀、227800视觉、1920答案值token；不声称同计算耗时。
- 最终代码完整unittest 177项通过15.149秒；报告器严格复算612条raw整数、12预定划分、侧别、纠错致错，核对训练/初始化/adapter SHA/实际token。源代码此后无变更；纯文档交付另执行diff检查。证据见artifacts/frame_pair_v1/tests_delivery.log及results/verification.json。
- 六阶段全部exit0，sequence_exit_code.txt为0；PID834592/834903/835158/837354/838947/839374均结束，顺序tmux退出，无本任务计算/等卡驻留。没有新增HTTP服务，父任务负责统一页面及浏览器验收。
- [逐题页面](../artifacts/frame_pair_v1/results/review.html)内嵌306题原图缩略图及两组raw，支持改善/退化、same/opposite筛选；[指标](../artifacts/frame_pair_v1/results/metrics.json)、[run索引](../artifacts/frame_pair_v1/results/run_index.json)、[历史参照](../artifacts/frame_pair_v1/results/historical_reference.json)可交叉核对。缩略图仅供查看，实际模型输入哈希见raw。
- 权重仅NAS：本checkout/artifacts/runs/20261017T081934Z_pengxingchen-91_frame_pair_PAIR_train_680d841e/adapter，以及20261017T090023Z_pengxingchen-91_frame_pair_REPEAT_train_91911e4e/adapter。精确文件SHA见training_PAIR/REPEAT.json。完整run与准备snapshot不进入普通Git，需要转移时从NAS复制；紧凑raw、步骤、指标、协议、日志和自含HTML随Git。
- 评价run分别20261017T094221Z_pengxingchen-91_frame_pair_PAIR_eval_659609ea与20261017T094743Z_pengxingchen-91_frame_pair_REPEAT_eval_2ac5500f。原raw SHA分别f2252397f5d472cdfe5750fde196b906e423b733e203da1cbe2783cbea92c6b3与8d32c3105b31440e29f9bfcea7ee62e490c6d119fcb66fa127550fb320c3d9c9。
- 本任务提交推送独立分支并验证远端SHA后，由父任务正常集成main；本checkout不改main、不改其他任务目录。无未运行组或资源依赖。
