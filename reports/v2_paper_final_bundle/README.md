# FrameGuard 论文终版图表包

六张表均提供 Markdown、CSV 和 LaTeX。准确率以比例表示，配对差以百分点表示。官方划分存在历史暴露。P5 使用机器共识标签，缺少独立人工核验。covered 仅指云端历史覆盖的同题子集。

延迟实测设备为 NVIDIA GeForce RTX 4090。每个策略在三个种子上各重算相同的 100 题。单题延迟为常驻模型执行的三段同步墙钟时间之和，模型初始化和阶段切换开销单列于计时范围之外。加速比以全调用 R2 的平均耗时为分子。历史 P6c 使用另一批开发题。

在 CrossConsensus 全分母双题上，4B Circular 的 SFT-Cyclic 为 41.32%，Local R2 为 35.26%，Local RL-High 为 35.81%。在延迟样本中，RL-Balanced 每题均值为 1.433 秒，相对全调用 R2 的加速比为 1.17×。

- [Table1_Main_Results](Table1_Main_Results.md) · 主结果与分母
- [Table2_Component_Ablation](Table2_Component_Ablation.md) · 组件与策略配对差
- [Table3_DualFrame_Paired](Table3_DualFrame_Paired.md) · 参考系及双题全对率
- [Table4_Causal_Fault_Robustness](Table4_Causal_Fault_Robustness.md) · 开发集故障条件
- [Table5_System_Latency_Cost](Table5_System_Latency_Cost.md) · 单卡延迟与历史系统成本
- [Table6_RL_Diagnosis](Table6_RL_Diagnosis.md) · RL 策略诊断
