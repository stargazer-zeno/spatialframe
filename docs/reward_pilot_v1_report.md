# 准确率优先的小规模奖励对照

用途：报告固定一次64题训练、53对校准实验；不作稳定提升或独立泛化结论。

|检查点/模式|正确/106|两题均正确/53|工具请求|
|---|---:|---:|---:|
|Agent/C0_FORCED_ANSWER|75|26|0|
|Agent/FIXED|78|31|106|
|Agent/DYNAMIC|77|29|46|
|cost/C0_FORCED_ANSWER|77|28|0|
|cost/FIXED|77|30|106|
|cost/DYNAMIC|77|29|36|
|acc/C0_FORCED_ANSWER|78|29|0|
|acc/FIXED|77|30|106|
|acc/DYNAMIC|77|29|46|

未完成项：{}

只有最终checkpoint；无dev调参，无调用正奖励；缓存组件时间不是实际在线端到端延迟。
16步对照只能判断早期训练信号，不能证明320步长期避免零调用。全部区间为开发探索性区间。

下一项建议：统一有效直答接口重建训练集工具纠错机会表，先核实可学习收益，不自动增加RL训练。


完整来源、训练日志、bootstrap与逐题页面位于 `artifacts/reward_pilot_v1/`；完整run及权重位于 `/root/nas/spatialframe_tasks/visual-agent-rl-v1/artifacts/runs/20261030T124558Z_pengxingchen-91_reward_pilot`。
