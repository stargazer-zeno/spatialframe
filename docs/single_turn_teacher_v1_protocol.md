# 单回合 V3 动作教师 v1

用途：冻结下一阶段匹配动作学习的教师输入和监督规则。使用：`python -m mirrorframe.single_turn_teacher prepare` 后由 `scripts/run_single_turn_teacher.py` 顺序执行 smoke/formal；完整 raw 经过独立核验后 `build --output RUN/formal` 生成两组匹配槽。

本阶段不是 RL 或 Agent 正收益验证。承接[上一轮报告](relational_tool_probe_v2_report.md)的单回合 V3 线索，不追溯修改 BOX/CROP 失败门槛。原冻结工具与模型保持不变。

- 从历史 train 池四层各抽32源图，共256题；排除三个先前诊断的 selection/smoke，另抽8题功能 smoke。种子20261106。历史教师训练暴露仍存在，不能视为独立新来源测试。calibration/dev/new_eval 不参与本轮选择、生成或监督。
- D：允许 answer/locate 的新决策提示，但强制 answer 前缀；A：同一提示自由贪心决策，最多32 token。A 只记录原始决策，若调用不在本轮继续执行，不能称在线 Agent 收益。
- T：真实历史 V3 自动视图；O：无标记原图。二者均512×512等比例 letterbox，完全相同的单回合最终回答提示和 answer 前缀；O 与 V3 自身可用性匹配。不可用时没有第二图，O 精确复用 T，明记复用及实际生成成本。保持失败，不引入人工几何。
- D/T/O 均256输出预算，262144最大图像像素、8192上下文。V640 冻结同起点，保存逐次实际 input_ids/completion_ids、原文、图像SHA及加载权重身份；不支持推理恢复。
- 严格调用监督只接受 D、T、O 都是合法 left/right，D错、T对、O错且工具可用。D正确时监督直接回答；其余决策槽零权重。每题工具后答案槽始终监督 gold；gold仅在离线 build 使用。
- 两组完全相同的问题、顺序、历史、掩码和槽数，只在严格调用槽上 Agent 用 locate、Control 用 gold answer。每个严格调用题的两个槽重复4次，其他题一次；此权重规则在看本轮预测前冻结。重复是开发训练加权，不能扩大独立样本数或作为推理输入。
- 用户允许放宽探索门槛：只要存在至少一个严格视觉调用机会，即可继续开发匹配 SFT，无需显著性或左右都出现；必须报告失衡和小样本风险。这不是 RL 就绪门槛。下一阶段训练超参数在启动训练前另行冻结，不能用训练集收益宣称动态泛化。
- RL进入仍需要真实动态策略相对自身直答和同起点匹配训练控制有开发集收益、实际自主后端调用、采样概率/奖励一致、非零更新及保存重载。答案正确为主要奖励，不奖励调用本身；追加SFT对照及历史暴露限制遵循[实验协议](experiment_protocol.md)。

本轮完整 raw、图像和 snapshot 在 NAS 唯一UTC/host run；紧凑 raw/config/status、数据清单和核验随Git。`evidence_verified=false`，不新增人工证据，不再启动已完成 probe。
