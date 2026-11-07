# 回答RL v2：固定路由、有限选型、三种子终评

用途：登记用户批准的本轮科学配置和自动执行边界。使用：先读progress；机器身份和参数以artifacts/answer_bandit_v2/protocol.json为准。历史runner不修改，失败原记录不覆盖。

## 固定输入与方法

复用answer_bandit_v1已核验Control/Init语言LoRA、原Qwen3.5-4B、V3工具、7维路由、三类left/right/unknown条件概率。视觉、工具、路由和参考Init冻结；只更新回答语言LoRA。没有自由文本回答或路由联合RL。路由特征不含gold、配对答案或文件名语义。

原训练池408题/204图全量训练；原fold0 104题/52图改为开发选型；原剩余72题/36图在六个复验模型冻结后一次终评。源图、图像SHA、pair和题ID隔离。全部历史暴露，最后36图身体右侧偏多、缺少下肢左侧；distribution.json记录真实分布，非独立/均衡测试。标签沿用assisted来源，evidence_verified=false。

RL/SFT均从相同Init独立初始化，3轮/306步/每步4题。排序为sorted question_id经random.Random(seed+epoch*1000003)逐轮打乱，同种子双臂同顺序。RL每题真实前向概率采8次，共9792动作；温度0.8，正确奖励1否则0，逐题归一化优势，零方差不补样；clip0.2，KL(ref||current)。SFT三类CE加同方向KL。

两方法各六候选：LR=3e-6/1e-5/3e-5 × KL=0.02/0.005。初筛种子20261119；调度KL0.02先，逐LR成对，再KL0.005。AdamW betas(.9,.999)、eps1e-8、weight_decay0，梯度裁剪1；前8步warmup，至306线性衰减（最后一步LR0，实际非零步记录）。等样本暴露/等更新，不声称等FLOPs。各轮末独立重载验证和104题R评价。

## 选择、复验与终评

只有完成双臂训练与评价的成对配置可选；分别按完整源图正确对数、单题正确数、较早轮次、较低LR、较高KL选择。全部没超过Init也保留真实最佳训练候选，不能用Init伪装RL。

各方法冻结配置/轮数后用20261120/20261121/20261122独立重训，保留原306步学习率日程并在所选轮次截断，以复现初筛所选checkpoint的训练过程。只评价最终轮次，不再按开发集选种子。正式模型不用smoke权重。两步真实smoke检查奖励、参考冻结、权重变化及独立重载，通过后才训练。

六个复验模型完成训练与重载后写endpoint_freeze。72题现场用原Control提取特征、固定路由按需执行真实工具；每题观察可供Init及六模型共享，分别评价D/R/RO，合计1512回答。不以正确性选样，不用缓存假冒现场调用；物理执行及各策略部署成本分开。

主报三个种子均值/范围/整数成绩，RL-R对Init-R及匹配SFT-R；辅报自身D/RO、body/screen、左右召回及成本。源图2000次配对bootstrap，种子20261123，先源图内平均种子，不能把72×3当216独立样本。

## 预算与自动执行

单CPU controller管理最多4个GPU worker，独立输出/明确UUID，每次加载前检查空卡，不停别人的进程。全部worker占卡墙钟合计<=86400秒（含加载/保存/评价）；初筛43200、复验28800、smoke终评14400，节省可结转，30秒保守停止余量。无卡最长等待30秒，无后台waiter。预算不足只选完整成对候选；复验未全完不开放终评；终评未全完不输出部分分母分数。不重试科学配置，不改变算法掩盖失败。

入口：`python -m mirrorframe.answer_bandit_v2 prepare`冻结协议；`scripts/run_answer_bandit_v2.py --output NEW_RUN`在tmux运行并自动调度train/evaluate/selection/online；其后`finish_answer_bandit_v2.py --run NEW_RUN`报告、独立审计、完整unittest、页面校验、更新文档、仅提交任务范围并推送当前分支。每次run用UTC+host命名，不支持拼接恢复。无下载、无共享环境安装。

## 结论与终点

平均配对超过Init/SFT且单题不下降为增益信号；另至少两个种子配对同时超过Init/匹配SFT为可重复开发增益；配对区间支持正差为更强证据。仍不称独立泛化。仅dev提升不是终评增益；权衡、失败、负结果完整报告。到此结束，不自动扩搜、不写论文。第二阶段身体身份绑定目标保留但本轮不启动。

原始模型、adapter、图像、完整run和源码快照留NAS；紧凑raw、协议、指标、审计和报告Git，resource_index绑定来源与SHA。当前任务分支推送核验，不合并main。
