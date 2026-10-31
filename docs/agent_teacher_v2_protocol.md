# 公平教师与 Agent-v2 匹配对照冻结协议

用途：在本轮推理和查看本轮dev结果之前冻结完整实验条件。使用：机器配置见 `artifacts/agent_teacher_v2/protocol.json`，原始要求见同目录 `user_request.txt`，当前状态只见 [progress](progress.md)。本协议不随结果调整。

640个接收训练源图1280题；53对校准、100对旧dev、92对新内部评价。按source_group、pair_id、图像SHA检查隔离。历史开发暴露和evidence_verified=false保留。原图、工具、标签、历史runner只读，不下载、不安装依赖，不新增逐图审批。

教师和两组训练统一从已验收V640独立加载，索引及权重SHA须一致。教师每题分别运行原图C0_FORCED_ANSWER与固定一次V3的FIXED；直接复用pipeline_v1强制前缀和实际工具路径。全部贪心，每图262144像素，总生成256 token；动态第一段32 token。侧别不进入前缀，配对题独立。已有真实观察按精确问题、图像、后端身份重放；本轮不复用任何旧模型答案，消除旧禁用工具C0冒充强制直答的风险。

机会表首先按工具不可用分为第5类；可用题按D错T对、D对T错、均对、均错分为前4类。另报不受可用性分层覆盖的完整D/T正确性2×2交叉表、格式失败和unknown。严格调用正例仅为D合法left/right但内容错、T合法正确、工具可用；D格式失败和unknown不计。oracle按事后gold选现有D/T最佳路径，报告逐题与两题均正确上界，仅为描述，不进入模型或评价题筛选。旧162调用正例与新正例逐题交叉，旧65格式失败单独列出。

两组固定seed20260920的既有question顺序，每题先决策槽后工具答案槽，2560槽。调用正例的Agent-v2目标locate，A-Control目标正确answer；D合法正确而T未正确的题，两组目标正确answer。其余决策槽均无loss。工具后槽全部监督正确answer，两个组相同历史、实际观察或unavailable。有效权重1，屏蔽槽0；屏蔽槽保留累计位置，显式零贡献，不调用全mask交叉熵。只监督最后assistant及结束标记。该对照测量把真实纠错题的直答目标替换为调用目标的增量；目标长度、动作token和计算成本并非完全隔离。

一遍固定顺序，micro_batch1、累积8、320名义更新，LR5e-5、warmup8后线性衰减至第320步0，AdamW weight_decay0.01、betas(0.9,0.999)、eps1e-8、amsgrad=false、clip_norm1。LoRA r8/alpha16/dropout0，BF16，冻结视觉编码器，gradient checkpointing，8192上下文。正式组分别重新加载V640，不继承smoke。smoke固定覆盖call/direct/inactive/unavailable，两组共同初始化、loss掩码、非零有效更新和保存重载均须验证。无调用正例即停止后续训练；否则无额外提分门槛。不挑中间checkpoint、不追加epoch或种子。

评价先完成全部三模型的53对校准，再100对旧dev，再92对新评价，每个模型均三模式。只评价最终checkpoint。主比较Agent-v2动态对匹配控制动态、自身强制直答、自身FIXED。辅助列A-Control/V640直答和旧Agent历史参考。全部题含失败进入分母，主报两题均正确，另报单题、body/screen、身体左右召回、格式失败/unknown、调用/工具成功失败、纠错致错、token与组件时间。旧dev/新评价分别报告；旧80/追加20按既有来源记录拆分。按source_group配对bootstrap2000次，seed20260920，不把单种子开发区间当稳定泛化证据。

真实在线检查复用已冻结32道train题，只运行Agent-v2 DYNAMIC，实际后端、实际返回与时间保留；零调用如实报告，不补强制调用。仅验证流程，不作泛化成绩。

独立从raw重新严格解析并复算整数和分母，检查划分、输入/观察、共同初始化、真实权重更新、最终adapter、无loss槽和两组差异，不修补raw。完整unittest、逐题原图/实际观察/答案/动作页面与改善退化筛选；服务器如需启动只绑定127.0.0.1。紧凑raw与报告随Git，权重和完整run留NAS并记SHA。

两个评价划分动态均超过匹配控制和自身直答，才建议下一轮无调用惩罚RL；区间跨零只称候选信号。只胜旧Agent不归因于工具选择。工具明显致错时仅建议一项最主要改进；不明确则如实报告，不追加训练。无论正负完成中文报告和Git交付后停止，不自动运行RL。
