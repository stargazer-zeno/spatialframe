# 完整在线Agent验证与RL开发入口结果 v1

用途：交付冻结104题真实在线复现、独立审计和RL开发入口结论；使用：结合[协议](answer_bandit_online_v1_protocol.md)、artifacts/answer_bandit_online_v1/{results,audit,resource_index,compact_manifest}.json复核。输入为冻结Init/RL/SFT及现场工具记录，输出为完整对照、成本和限定结论。

## 结论与范围

开发RL入口通过：真实在线Agent相对自身直答及同路由无标记观察均有净收益，所有调用决定/答案复现，真实RL工程链路已在[上一轮](answer_bandit_v1_report.md)核验。用户允许适当放宽范围后，入口在本轮推理前冻结；没有修改旧pilot_gain_gate=false。进入RL开发阶段的目标已达到，不代表RL已优于SFT或具有独立泛化能力。

| 模型 | 直答D 正确题/完整对 | 动态工具R | 同路由无标记RO |
|---|---:|---:|---:|
| Init | 84/34 | 87/37 | 84/34 |
| RL | 83/32 | 87/36 | 84/33 |
| 追加SFT | 85/34 | 87/36 | 84/33 |

分母104题/52源图。RL R为83.65%，比自身D增加4题（3.85个百分点）/4对，比RO增加3题（2.88个百分点）/3对。Init R仍有更多完整对；RL与追加SFT的R答案相同，因此不将RL checkpoint晋升为已证明更优的模型。可复用Init及固定路由作为后续优化基线，保留RL/SFT权重作对照。

源图bootstrap 2000次/seed20261114：RL R相对D的题准确率差95%区间[-0.96,9.62]个百分点、配对差[-1.92,19.23]；相对RO分别[-0.96,7.69]和[-1.92,15.38]。均包含零，不能声称统计稳定改善。这104题本轮未参与梯度/路由拟合，但来源有历史暴露；仅left/right/unknown三类受限动作，固定路由未用RL更新。最后36源图未开放；evidence_verified=false，独立泛化和自由生成均未证明。

## 实际运行与成本

完整执行104次现场Control特征前向、936次回答前向；每题先计算决定，再按需定位。77次独立物理工具请求、197次后端组件调用，55次可用、22次不可用，缓存命中0、冷启动1。失败保留分母，无人工纠正观察。真实观察只供同题六个R/RO控制共享；每条R/RO策略部署仍需77次请求，不将对照共享冒充生产加速。

online进程1401.669秒，CPU报告1.678秒。RL D记录组件时间32.125秒，RL R 1034.467秒、RO 1034.318秒；后两者包含现场特征及工具dispatch。以上为组件求和，不是服务端端到端延迟。工具收益伴随显著CPU定位成本，不主张提速。

独立审计21.452秒通过：236种输入、2338事件，重建公开特征/决策、原V3自动检测选择/pose/像素、token、概率、完整源图评分及区间；104调用决定和936答案与冻结回放一致，特征/logprob复现误差0，独立概率误差9.60e-7。三个实际LoRA加载/终态hash一致。完整unittest 341项通过（21.676秒），见tests_full.log。

上一轮RL实际128动作、8更新、7个非零奖励方差组，8步非零梯度、LoRA发生变化，参考冻结，保存重载误差0；匹配追加SFT完成10步，实际模型工作流80.961秒对RL72.817秒，完整步超出8.143秒，不称严格等计算量。该工程证据与本轮在线审计共同满足开发入口；旧RL额外优势失败仍保留。

## 可复现交接

- host pengxingchen-91；CIFS //172.20.137.85/pengxingchen；唯一写入checkout /root/nas/spatialframe_tasks/visual-agent-rl-v1；branch research/visual-agent-rl-v1-20261024。原checkout只读，未触碰无关reward日志/git_handoff及controls。
- 推理源码5204d91，协议SHA256 8144249f563ba66fc11da5763a842315ffd2e238c7c7a2e1990a114caf3abf69。唯一run artifacts/runs/20261105T211056Z_pengxingchen-91_answer_bandit_online_v1；controller2664438、online2664446、report2665020均exit0，UTC2026-11-05T21:34:19终态。独立audit2665030退出；同host确认计算/GPU等待器已结束，四卡空闲。
- online/raw.jsonl SHA256 2eea208aa264c5ed3a00d0fe234a7574b8b552f33db186fc91e02d35daa64617；routes fb2424217cb4cc9f89633a26173e39ea85e07b67851aa5ac9bea4d77175569ed；events 0d89c32a8896f27652b7225dab13cc9fd2c3f998fee43f111bc2fa2e88fb8138。逐文件哈希见compact_manifest；模型/后端/进程见resource_index，审计脚本SHA见audit。
- 基座/root/nas/model/Qwen3.5-4B，原Control及RL/SFT adapter路径/hash冻结在protocol/resource_index；独特学习权重与完整图像/hidden/运行留NAS，紧凑输入/原始概率/工具记录/事件/审计随Git。缺失权重不得重训冒充恢复。
- 执行入口：PYTHONPATH=src python scripts/run_answer_bandit_online.py；已有完整结果不要重跑。CPU复核：PYTHONPATH=src python scripts/audit_answer_bandit_online.py --run artifacts/runs/20261105T211056Z_pengxingchen-91_answer_bandit_online_v1。环境/root/.cache/spatialframe/visual-agent-rl-v1-env/bin/python，OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4。

本阶段完整目标审核：在线工具净收益、真实非缓存自主调用、完整对照及复现、RL真实采样/更新/重载、独立审计与测试均通过；入口目标收口。后续依实施计划推进有预算的RL质量优化或论文材料，验收必须比较Init与追加SFT、成本和完整对，不能继续将本入口重复验收当新收益。独立最终主张需要另行冻结新来源评价，本阶段未执行或声称完成。
