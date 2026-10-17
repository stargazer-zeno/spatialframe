# 原图同图双参照系对照

用途：记录现有数据单种子REPEAT/PAIR实验。使用：与metrics.json、verification.json、run_index.json及review.html交叉核对。输入为冻结训练与真实预测，输出为开发结论。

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
