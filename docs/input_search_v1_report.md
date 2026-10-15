# 类别退化与输入方式校准

用途：记录连续两阶段任务的第一阶段协议、选择依据与实际结果。使用方式：当前状态看progress，精确提示／预算／选择门槛看artifacts/input_search_v1/protocol.json；现阶段尚无完成结果。

上一轮SFT的body右侧召回下降21–24pp，尽管两侧平均召回和整体正确率提高。此阶段使用未被SFT优化器训练的53对train备用数据（106题）选择输入方式；原80对dev和20对此前未评价的dev备用只在方案冻结后用于诊断，不参与选择。备用数据仍有同语料历史暴露和辅助标注来源，不是独立final。

固定14条件：C0/F0为原图＋旧提示／参考系专用提示；CR/FR/NR/ZR/HR/SR为审核框点下的旧提示、专用提示、原图＋数值、完整人物与目标的15%上下文裁剪、叠图＋数值、显式状态输出；CT/FT/NT/ZT/HT/ST是相同接口的真实自动工具版本。所有观察都去除身体左右身份标签，工具只读原图和当前问题。没有工具结果则回退原图与空观察，不借用审核几何。

同一最终SFT checkpoint、单图262144像素上限、256输出token上限、固定种子与贪心解码。裁剪实际视觉token可能不同，提示长度和实际生成token按条件记录。状态输出采用预登记的独立严格schema（state与semantic_answer），主指标评分声明答案，不将状态自述当成独立证据；原始输出完整保留。旧64token实验不直接冒充此次256token基线。

选择分三类：最佳审核方案以CR为身体逐类召回锚点；最佳可部署和最佳无工具方案以C0为锚点。任一身体侧别召回允许最多下降5pp，在合格者中按配对正确数、总正确数、四类平均召回、较少生成token、冻结候选顺序排序。锚点始终可选，因此无新候选通过时保留原方案。候选名单、门槛和排序在任何本轮模型回答前冻结；不根据dev表现回头选提示。

原80对dev工具输出复用前次已核验记录。53对train备用及20对dev备用共146道题补跑同版本DINO＋RTMW，保存完整失败、原始观察、图像与来源哈希；新的渲染不产生新证据。完整运行在artifacts/runs，新图像在artifacts/tool_views/input_search_v1，紧凑协议与索引在artifacts/input_search_v1。

运行顺序：`python -m mirrorframe.input_search prepare` → `tools` → `calibration` → `select` → `dev`。每次运行新ID，无推理resume；最多一张空闲GPU、等待最多60秒。两阶段授权与下一阶段要求见[实施计划](implementation_plan.md)。

结果生成入口：`python -m mirrorframe.input_search_report calibration` 或 `dev`。它核对输入／提示／源码／raw身份和选择规则，输出分开校准、旧dev、新dev及合并指标；状态schema先验证，再将声明答案仅在内存投影给既有评分器，磁盘raw不改、状态不修正答案。当前工具run和进程身份见progress；模型校准尚未启动。

独立核验命令：`python scripts/check_input_search.py calibration` 或 `dev`，复算整数、类别召回、配对、转移及同图视觉token一致性，dev阶段同时重算冻结选择。

## 2026-10-15暂停

用户要求暂停，已核实并终止本任务CPU工具进程。80条记录（36条新调用、44条复用）完整保留；尚无校准或dev答案，不产生准确率结论。95项测试通过。运行器不支持resume，下次保留此run并新建完整工具run，随后继续冻结校准／评价流程；状态、哈希和恢复顺序以[progress](progress.md)及[暂停清单](../artifacts/input_search_v1/pause_handoff.json)为准。

2026-10-15已获用户续接授权，现已新建完整工具run，历史暂停输出保留；当前身份见progress。dev完成并独立核验后，运行 `python scripts/publish_input_search_review.py` 生成 `http://127.0.0.1:8766/input-search/index.html`（沿用SSH转发），页面按原／新增dev、参考系及相对C0改善／退化筛选。尚未生成实际结果页。

成本按每个条件分别报告模型回答耗时、实际工具尝试次数／耗时及两者合计。工具失败仍计入成本，历史复用按其原始耗时计入；这些组件时间之和不冒充同时实测的端到端延迟。审核几何条件不包含人工标注成本，不能把它与部署工具成本直接等同。独立核验器从raw和工具记录复算该账目。

## 输入阶段的助手视觉诊断

校准题 `mq_13adc5e53fd4b2e26106_body` 问“拎黑色包的手”。助手实际查看审核叠图及自动叠图：自动工具选中了另一只手，人物框和肩点则基本重合。日志中的目标查询是 `hand.`，丢失“拎黑色包”关系；另一只手检测分数0.497高于拎包手候选0.397。该案例表明状态ok只表示工具产出，不保证语义目标正确。此为校准输入诊断，不改变冻结条件或标注，不构成独立人工证据；模型影响待完整校准结果确认。[逐图哈希及原始候选](../artifacts/input_search_v1/visual_review.json)。

## 完整工具输入核验

恢复run正常exit0，306题全部齐全，146条新调用与160条历史复用来源、输入和所有图像哈希通过核验。校准106题ok68／unavailable38；原dev160题124／36；新增dev40题32／8。不可用观察为空并按冻结规则回退原图。ok只表示产生观察，不是定位准确率。紧凑记录与身份见[tools_verification](../artifacts/input_search_v1/tools_verification.json)，当前校准进程见progress；尚无完整模型结果。
