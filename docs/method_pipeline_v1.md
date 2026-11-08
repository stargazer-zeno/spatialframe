# 单次 V3 视觉工具选择 Agent

用途：定义本轮实际方法、模块与证据边界。使用：配合[运行手册](pipeline_runbook.md)定位代码和产物；当前执行状态只见[progress](progress.md)。本轮不写论文、不包装创新性；以下正式预算已登记，完成与否须检查实际运行记录。

当前实际交付为[answer_refinement_v1](answer_refinement_v1_protocol.md)：冻结Control特征与7维路由→按需真实V3→三类回答；先SFT得到W，再固定一轮回答RL，工具/路由/视觉和参考W均不更新。六组对照及完整评价完成，RL平均高于W和追加SFT各1题/1对，但重复性标准未过、直答配对略退化；见[综合分析](answer_refinement_v1_analysis.md)。下文的无分类器生成式Agent及联合动作RL均为历史方法，不能与当前固定路由回答RL混称。

当前方法增量见[回答RL v2](answer_bandit_v2_protocol.md)：固定既有7维路由与真实V3，仅语言LoRA学习三类答案；对称RL/SFT选型与三种子终评用于检验额外回答学习收益。以下旧方法和失败结论保留，当前完成状态以progress为准。

本轮新增方法分支见[公平教师与Agent-v2协议](agent_teacher_v2_protocol.md)：从V640重建强制直答/固定工具机会，严格内容纠错才监督调用；匹配答案控制和Agent-v2共享掩码、工具后目标与初始化。它检验真实纠错题的直答目标替换为调用目标的增量，不是纯动作token消融。下文是保留的旧Pipeline/RL方法，不是本轮训练起点或配置。 本轮真实结果见[Agent-v2报告](agent_teacher_v2_report.md)：公平教师严格机会105，两组完成匹配训练，但动态没有超过控制组；不自动进入RL。

后续[接口修复对照](tool_interface_repair_v1_report.md)固定两种提示/回答前缀候选，各配直答、真实V3及无标记副本，并保留旧直答。新train验证子集两候选均未通过：工具配对33/64和32/64，低于各自直答44/64；因此未开展新的Agent训练或RL。具体协议见[接口实验](tool_interface_repair_v1_protocol.md)，它没有改变下述历史训练配置。

[关系定位v2](relational_tool_probe_v2_report.md)加入基础VLM中文指称定位与单回合图像消费；仅完整JSON围栏兼容，不改坐标。新BOX/CROP候选均未过门槛，旧V3单回合参照出现尚未显著的正向线索；下一步仅计划匹配动态选择验证，未新增SFT/RL。以下历史训练配置不变。

策略是同一个 Qwen3.5-4B VLM 加语言 LoRA，没有路由分类器。原图和当前问题决定直接回答或请求一次 V3；调用后必须给最终答案。工具只执行自动定位、姿态及可视化，不提供身体左右答案。视觉编码器、查询 v3、检测/姿态权重、阈值、候选规则和渲染全部冻结。

```mermaid
flowchart LR
 I[原图＋当前问题] --> P[同一VLM生成动作]
 P -->|answer| A[侧别答案]
 P -->|locate，最多一次| T[真实检测／姿态／V3渲染]
 T -->|ok：实际V3＋最小状态| F[同一VLM，保留原图上下文]
 T -->|unavailable：只有状态| F
 F --> A
```

```mermaid
flowchart LR
 V[已完成视觉辅助SFT V640] --> S[已完成轨迹SFT Agent]
 S --> R[一次GRPO：动作与答案语言LoRA]
 S --> C[独立追加SFT：原2560监督回合]
 S --> REF[冻结参考Agent]
 REF --> R
 R --> B[实际模型训练工作流秒数]
 B --> C
 R --> E[预算终点，统一三模式评价]
 C --> E
```

|模块与代码|输入 → 输出|学习|
|---|---|---|
|`pipeline_v1.Policy`|PIL原图/当前题/允许的历史 → 真实生成token、原文、成本|仅语言LoRA|
|`visual_agent_dialogue.first_turn/tool_history`|当前题、实际图、最小状态 → 固定模板历史|否|
|`pipeline_v1.OnlineTool` → `visual_assistance.DenseLocator` → `query_repair_v3.AutomaticLocatorV3`|原图/当前题 → 自动框、实际匿名关节点、失败原因|冻结|
|`visual_assistance.render(...,'V3',...)`|真实自动几何 → 原图上橙目标框、蓝人物框、绿匿名点|否|
|`pipeline_resources.Replay`|图像SHA、逐字问题、后端身份 → 已登记自动观察或cache_miss|否|
|`pipeline_training`|仅train生成轨迹/目标 → GRPO或追加SFT final adapter|语言LoRA r8/alpha16/dropout0|
|离线报告|raw、独立标签、source_group → 整数指标/配对区间/逐题页|否|

动作严格为 `{"action":"locate"}` 或 `{"action":"answer","semantic_answer":"left"}`；答案取 `left/right/unknown`，拒绝额外字段、重复字段和代码围栏。成功观察只向模型传实际 V3 图及 `{"status":"ok"}`；失败只传 `{"status":"unavailable"}` 和禁止再次调用的固定指令。详细几何、异常、路径和权重身份只进审计日志，不进模型文本。失败也计一次请求；不注入审核框点，不修补模型原文。工具失败时原图仍留在第一轮上下文。

调用前只有一张原图。调用后的完整历史包含原图和成功时的一张 V3；失败不加图。每张图最多262144像素，DYNAMIC决策最多32 token，全部生成总计最多256 token。第二轮重新编码完整上下文，因此一次成功动态调用最多3次图像编码，不等于只有2次编码。

为保持历史评价身份，第二轮中的 locate 历史保留原来的规范化序列；它是外部上下文而非新的模型生成。GRPO分别保存每段原始 `input_ids/completion_ids`，第一段动作只按第一段实际采样上下文计算概率，第二段只评分自己实际生成的答案；不对规范化历史再次算loss。生成后不decode再encode采样结果，EOS也保留。Qwen的多模态token type数组随追加文本同步扩展。

策略看不到gold、样本ID、文件名语义、审核描述、配对信息或另一题答案。PIL载入消除路径文本。训练器在生成之后读取该题train标签算奖励；报告再读取评价标签评分。两题始终独立推理。机器辅助来源及 `evidence_verified=false` 不变，全部是历史暴露的开发实验。

## 目标函数与掩码

SFT-Control复用原2560回合、目标和固定权重：每题一个动作决策回合、一个工具后答案回合。`trajectory_dialogue.masked_batch`验证模板prefix逐token一致，仅末个assistant目标和EOS参与加权交叉熵；之前的用户、图像、工具和强制调用历史全部屏蔽。

GRPO只使用1280道train题，每题4条temperature=.8/top_p=1/top_k=0的on-policy采样；每4题16轨迹微批累积一次更新，最多5120轨迹/320名义更新，每组只更新一次。奖励：

`R = 1[最终格式合法且left/right匹配gold] - 0.02 × 请求数`。

unknown、缺失和无效答案不获正确奖励；失败请求同样扣费。组优势为 `(R_i-mean(R))/(sample_std(R)+1e-4)`，零方差组记录且不重采样。对每条轨迹的实际生成动作和答案token取平均，再对16轨迹取平均：

`L = mean_i mean_t {-min(r_it A_i, clip(r_it,.8,1.2) A_i) + .02 [exp(d_it)-d_it-1]}`，其中 `r=exp(logπθ-logπold)`、`d=logπref-logπθ`。所有概率都用同一温度缩放。old/reference/current统一采用无cache、逐token实际prefix、单位置logit的BF16前向；每token立即backward再按完整轨迹长度归一，避免保留多个完整计算图。old概率在更新前重算并与generate采样分数核对（绝对logprob误差门槛1e-5）；当前/旧概率train/eval比值误差也须≤1e-5。保存两者而不掩盖数值差异。参考是独立加载的相同Agent adapter，始终冻结并核对开始/结束hash，不能以关闭LoRA后的base替代。

上述目标按[DeepSeekMath原论文](https://arxiv.org/abs/2402.03300)的序列归一GRPO定义；对照[TRL v0.24.0实现](https://github.com/huggingface/trl/blob/v0.24.0/trl/trainer/grpo_trainer.py)的温度、因果shift和`loss_type="grpo"`。采用本项目两段多模态轨迹适配，未使用TRL默认单段trainer，也不把奖励加权SFT称作GRPO。这里保留原序列长度归一的偏置局限。

两训练分支都从同一Agent独立加载，创建新AdamW，不恢复不存在的历史optimizer。BF16（含原输出投影）、gradient checkpointing、LR1e-6、warmup8后线性衰减，clip norm1。正式RL重新加载共同Agent，不继承smoke。RL同时更新动作与答案生成的语言LoRA，不能单独声称只学路由。

有限train兼容性检查发现整段BF16评分与逐prefix采样差异；FP32输出投影虽减轻首例误差，后续仍超门槛，故未采用。最终选择一致的逐prefix路径；RL无cache生成及每个评分/反向token均会重新编码图像，逐pass记录实测编码次数、视觉token和时间，不把它冒称一次编码。正式greedy评价仍沿用既有cache路径，三checkpoint相同。 后续固定右pad/逐位置输出头探针在6段（单图/双图/EOS/块边界）的概率和因果误差均为0，但两段梯度relative L2为1.92%/1.69%、单步AdamW更新量差13.07%/6.46%，未通过预登记兼容性阈值；该提速候选被拒绝，正式保持已验收的逐prefix实现。详细原始证据见 `artifacts/visual_agent_rl_v1/padding_probe/`。

SFT预算在RL完成、正式评价前冻结：累计rollout模型工作、旧/参考评分、策略反向与更新的墙钟秒数。模型/工具加载、工具CPU执行、日志与校验另列。SFT沿原固定顺序循环，smoke步耗时预估并固定学习率日程，在预算附近的完整optimizer步结束；报告实际偏差、暴露与全部token。这是墙钟匹配，不是精确FLOPs匹配，不因误差重训。

## 真实执行、重放与对照解释

在线默认懒调用真实后端：只有解析出locate才派发，禁止静默缓存。显式replay通过新manifest的图像内容＋逐字问题＋完整后端身份查找。manifest绑定原有逐题自动执行，原body/screen可共享完整query trace相同的历史执行；登记原问题和实际历史执行问题，不运行时搜索近似题。未知精确问题返回cache_miss。缓存请求、历史去重执行和本轮实际执行分别统计。

|模式/比较|能回答|不能回答|
|---|---|---|
|C0_FORCED_ANSWER|动作生成前固定answer/schema，只生成侧别后缀的原图表现|不是自主选择，不衡量禁用工具指令遵循|
|FIXED|外部固定locate后同模型利用真实观察的表现|不能算自主调用|
|DYNAMIC|同一模型选择与回答的部署路径表现|少请求不等于总时延更低|
|RL动态 vs 同起点预算匹配SFT动态|这一次优化目标在本开发数据/预算下的整体差异|不隔离路由、答案、采样暴露等单独因果因素|
|RL动态 vs 当前Agent|整轮RL后的变化|不能排除额外训练本身作用|
|同checkpoint三模式|工具使用与自主选择相对外部固定控制的差异|不是各模式等计算量|

强制直答前缀为 `{"action":"answer","semantic_answer":"`，保存前缀及真实后缀，未固定left/right/unknown，不把生成后的locate修成答案。旧C0仍是旧的禁用工具指令遵循实验，raw保持不变。

历史事实保留：Agent动态请求198/490；尚未稳定胜过固定；旧C0有115次locate违例；162个正调用教师标签中65个来自教师C0格式失败。SFT-Control继承该来源局限。当前工具有解析、检测、姿态及渲染失败，定位ok不等于几何正确。单种子、开发数据、单checkpoint起点均不能证明独立泛化或创新性；身体身份研究为第二阶段，当前不执行。

逐条实际验证、覆盖缺口和结果以运行报告及验收为准；工程链路可运行与科学假设获支持分开判定。

## 2026-10-30 奖励诊断版本

旧正式方法、参数和结果保持冻结。新入口为 `python -m mirrorframe.reward_pilot`，协议在 `artifacts/reward_pilot_v1/protocol.json`；64训练题、53对校准，R-cost/R-acc从已验收Agent独立初始化，各16更新/256轨迹，只改变调用扣分0.02或0；2步warmup，末步LR0。smoke复用真实缓存、2次更新，不是新增在线后端证据。最多一张GPU，训练累计8h含smoke，评价1h，失败/超时保留部分产物。controller必须用tmux运行；launch存在时先核对所属主机，不重复启动。完成后运行 `scripts/finalize_reward_pilot.py --run RUN`，无新dev推理，无自动下一轮。

精确prefix逐token路径产生重复前向输入/视觉token，不能与唯一问题输入数混为一谈；旧57.7h墙钟匹配SFT约40.44遍不等于等FLOPs，也不能仅由暴露量断言过拟合。原RL最终贪心零调用与训练采样仍有调用是不同统计对象。
