# 关键点、骨架与输入组合开发对照

用途：记录11组固定输入实验及结论。使用：结合冻结协议、原始输出、指标和只读输入页面复核。当前正在执行，不能把输入检查当模型实验结果。

冻结协议：[protocol](../artifacts/pose_diagnostic_v1/protocol.json)；输入清单：[inputs](../artifacts/pose_diagnostic_v1/inputs.json)。本轮源自用户核查VD仅两个匿名点的发现。

旧VD仅含肩/髋两点；本轮增加相关肢体或全部可用肩、肘、腕、髋、膝、踝。缺失点保持缺失。明确L/R的条件单列审核身份oracle。统一图例条件控制提示变化。

运行：`python -m mirrorframe.pose_diagnostic prepare --model MODEL`（仅首次冻结）；`python -m mirrorframe.pose_diagnostic run`（新run，单空闲GPU）；迁移后 `python -m mirrorframe.pose_diagnostic rebuild-views`（按哈希重建忽略的PNG，需冻结字体文件）。报告使用 `python -m mirrorframe.pose_report --run RUN --out artifacts/pose_diagnostic_v1/results`，核验脚本 `python scripts/check_pose_diagnostic.py inputs|results|browser`。

32对已暴露开发样本，辅助审核来源、evidence_verified=false。仅比较当前模型和预登记输入组合，不证明独立泛化、真实自动工具或训练收益。

输入覆盖：32张dev源图共有287个非空关节点，平均每图8.97个；按当前题上／下肢筛选保留171个，平均5.34个；原VD固定每图2点。未补造缺失点，连线只有端点均存在才画出。全部组视觉token预算相同，融合数值会增加文本token，实际成本单列。

运行smoke只以真实推理失败为停止条件；格式失败保留、dev严格计错，不据smoke准确率调输入。此前九组实验已出现少量围栏格式问题，本轮在dev之前明确此规则。CPU备用单独登记，先完成整套的后端作为本轮结果，绝不按答案质量选择或混合。
