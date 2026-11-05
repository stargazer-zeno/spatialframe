# 纯框观察诊断 v1 结果

用途：记录真实观察对照、独立审计与下一阶段依据；使用：配合[冻结协议](box_observation_probe_v1_protocol.md)和[当前进度](progress.md)续接。证据位于`artifacts/box_observation_probe_v1/`。

本阶段完成，纯框方案未通过机会门槛，不能据此进入RL。已运行272次真实回答（正式256、smoke16），没有新训练、保留集评价或在线后端执行。

|正式训练来源，128题/64图|正确题|两题均正确源图|
|---|---:|---:|
|原直答D|105|44|
|旧V3工具T|111|49|
|纯框B|107|46|
|匹配无标记O|107|45|

B相对D纠错6/致错4，相对匹配O纠错2/致错2，相对旧T纠错2/致错6。仅1个可用B正确而D/O均错的机会，gold为left，未满足至少4个且覆盖两侧的冻结要求；selected=null。D沿用原强制回答的决策提示，几何归因须以相同提示/状态/尺寸的O为参照。不能将相对D多2题归因为新框观察收益，也不能从配对多1推断稳定提升。smoke8题：D8/4对，T/B/O均7/3对；未据smoke调参。

本轮将自动人物/目标框与可选关节点解耦，保留旧失败，只接受原真实检测、有效query、分数≥0.25、有限图内坐标及目标中心位于人物框加10%范围内。当前样本没有恢复任何不可用观察：正式94题原可用仍可用、34题原不可用仍不可用；smoke8题均可用。因此实际证据检验的是去掉匿名关节点后的纯框视图，不能声称提高覆盖率。所有不可用仍入分母，无坐标修复、伪造观察或标签修改；可解析预测不代表定位身份正确。

独立审计重建238种新输入的token/像素/生成文本、自动执行资格和源图分组评分，通过272条实际生成及原D/T候选复用核对。无格式错误，回答LoRA未变，evidence_verified=false。333项完整unittest通过25.443秒；审计13.299秒。新增回答生成墙钟smoke11.494秒、正式139.759秒；控制器阶段smoke50.101秒、collect204.597秒、report1.707秒，包含加载/预处理/NAS开销。工具观察为绑定的历史真实执行重放，新增后端调用0，不能冒充在线Agent或省略部署定位成本。

事后只读定位诊断：64个正式来源中4个selected_owner.label为shirt（2个旧可用、2个旧不可用），对应完整候选和执行SHA保存在owner_label_diagnostic.json。这是检测器自身标签的流程异常线索，不是独立人工身份判定，也未据此改本轮输入/评分。该文件由fit清单关联bindings、按execution.path去重后读取selected_owner及locate_owner.candidates生成；可从冻结执行重建。

下一阶段前瞻检验人物候选类型约束：先在训练来源核对选择器是否把服饰候选当人物，定义只依据公开检测标签/当前问题的可执行修正，冻结后实际重跑必要定位和匹配对照。不能从旧框直接改身份、使用gold修框或只挑已知答案失败；保留旧V3强参照，先证明严格纠错机会和可学收益，再开放最后36源图并做实际episode/采样更新。当前目标仍未完成。

运行交付：host pengxingchen-91，CIFS checkout `/root/nas/spatialframe_tasks/visual-agent-rl-v1`，分支research/visual-agent-rl-v1-20261024，推理源码bb0de49；唯一run `artifacts/runs/20261105T201510Z_pengxingchen-91_box_observation_probe_v1`。controller2658988、smoke2659000、collect2659318、report2659713均exit0，于UTC2026-11-05 20:19:26终态，已核验进程退出、四卡空闲，无GPU等待器。协议SHA a492431cde2738cd2db95a01c2b920ad969a822990754eefe3e2f6b9a56d43f5；正式raw SHA 7f608e3a6405e8d9f80e711d42af9449352723d165515c20d7860d74535bb75d；LoRA SHA 6411a46c26f9deb447f7966da1b76dc3d05c7c3cafd6c560e61a5e75817f7fee。紧凑证据/清单/报告Git，完整执行/模型/视图/环境NAS，详见compact_manifest与resource_index；原reward两项dirty及controls保留，远端交付SHA在消息核验。
