# 单回合匹配动作学习 v1

用途：在看本轮训练/校准结果前冻结参数及验收。使用：`python -m mirrorframe.single_turn_agent prepare`，随后`python scripts/run_single_turn_agent.py`顺序执行；完整结果独立核验后交付。承接[教师报告](single_turn_teacher_v1_report.md)，不修改其原始槽或监督。

两组各530槽，使用相同种子20261106的固定随机排列；保留既有3调用题×4重复规则。Control/Agent各从原V640独立初始化，语言LoRA r8/alpha16/dropout0，BF16基础、FP32 LoRA、sdpa。只训练一轮，累积8槽，最后2槽按2归一化，共67步；AdamW lr5e-5、weight_decay0.01、betas0.9/0.999、eps1e-8、clip1。前4步warmup，此后线性降至10%，末步非零。无额外正例采样、追加轮次或中间checkpoint选择。相同步数/槽数不声称等算力，记录实际训练墙钟及token。

先做可丢弃的Agent8槽smoke，包含调用/直答/掩码槽，保存后在新模型进程真实重载并生成8次；正式两组重新从V640开始。每次记录实际初始张量SHA、梯度、学习率、参数差和序列化SHA，校准推理又独立核对实际重载张量。无有效更新即失败。

评价固定106题/53对历史calibration，不看old_dev/new_eval。三模型V640/Control/Agent×DIRECT/FIXED/DYNAMIC。DIRECT与DYNAMIC用相同新决策提示，DIRECT固定answer前缀，DYNAMIC自由32token；只在真实locate时调用工具，再以公共原图/当前问题/真实512×512工具图组成单回合最终提示，最多总256生成token。FIXED为强制工具控制。工具后的上下文压缩是预定协议，不添加gold/文件名/配对答案；实际两段历史和生成均保留。常规评价使用精确历史自动工具缓存，不称在线执行。

在线检查固定16个train题：全部3个视觉正例加13个种子抽样题，Agent分别FIXED/DYNAMIC，真实按需后端；用于确认动作是否学会和真实执行，不是独立泛化。即使零调用也执行固定工具，报告真实零调用，不用固定调用冒充自主调用。

开发收益门槛：Agent动态配对正确数严格高于自身DIRECT及Control动态，单题不低于二者，并存在至少一次真实自主且后端成功的在线调用。允许单种子、小规模且不要求统计显著性，但保留历史暴露及evidence_verified=false；通过后仍需采样概率/奖励、非零RL更新和保存重载检查，不能直接宣称RL成功。失败保留，不按校准结果改提示或重训；下一方法另立版本。本轮不自动启动RL。

始终一个空闲GPU，阶段切换最多30秒等待清退，不重试失败训练/推理。UTC+host新run，保留所有部分产物；完整权重/图像/NAS运行，紧凑记录/报告随Git。
