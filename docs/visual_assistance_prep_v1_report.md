# 视觉辅助准备 v1 报告（用户要求暂停，尚未阶段交付）

用途：记录本轮扩标与自动视觉辅助真实结果、证据位置及剩余工作。使用：结合[当前进度](progress.md)续接；本文目前是进行中报告，不代表用户要求已全部完成。更新：2026-10-19。

## 数据真实状态

从旧reserve 1794候选冻结seed20260920顺序，沿用既有来源/精确/近重复隔离。首批420张：新增训练上/下肢各160、val内部评价上/下肢各50；首批图像哈希与尺寸核对通过。旧320对训练、53对校准及100对dev原样保留，**尚未扩到640对正式训练**；新增评价仅同语料内部评价准备，不是独立final。

420/420真实DINO/RTMW预标注完成，原始输出全部保留。助手第一遍仅完成186张：130初查通过、19排除、37待细查；第一遍通过不代表所有几何已核验。完整助手几何验证0、人工检查0、正式新增接收0。剩余234张及需要细查的图必须继续，不以这186张初查替代全批要求。

候选/盲包/冻结队列/抽检计划：`data/annotations/visual_assistance_prep_v1/`。抽检seed20261005，连续20条抽1，共21组；尚无真实回执，全部group approval为空。修正与监督单独存放，`pending_packet.jsonl`及`supervision.jsonl`不作为正式训练接收文件，全部`evidence_verified=false`。

## 工具与小规模模型运行

新增`visual_assistance.py`复用v3检测与选择规则，截取同次真实RTMW输出，保留12个肩/肘/腕/髋/膝/踝点的可用性、原始数组和真实边，不修改历史runner。失败按组件分类，全部稀疏组件齐备才给辅助视图；密集额外点可缺，不补造。

冻结10个旧train源图、20道题。7种表示各20条、自主动作20条、指定真实动作20条，共180条实际模型记录。缓存工具12/20可用、8/20查询不可用，可用记录有9–12个密集点；这是工具可用率，不是独立定位准确率。自主工具调用0；指定真实调用20，二者不混称学会自主工具使用。未运行任何校准/dev/新增评价答案预测，也未训练。

首次接线错误将答案-only提示配到旧ST解析器，导致合法答案错误判失败。原run和raw完整保留；当前源码改用对应严格C0答案schema，并对原raw生成派生重解析记录，**没有重跑模型或放宽格式**。重解析仍有11条格式失败，不抹去失败。

`artifacts/visual_assistance_prep_v1/smoke_audit.json`确认140张实际表示哈希/尺寸、原图回退、T/VT坐标相同、V2包含于V3、V3/V4点位相同、连线端点真实可用、每题输出预算≤256。实际输入历史、raw、token、时间在`smoke_raw.jsonl`；解析修正视图在`smoke_reparsed.jsonl`；实际调用记录在`smoke_live_tools.json`。尚须补充真实/合成异常路径覆盖及完整模型输入处理核验，不把工程smoke称准确率提升。

## 身份与资产

- checkout：`/root/nas/spatialframe_tasks/visual-assistance-prep`；分支`research/visual-assistance-prep-20261019`；基线`901bb16ab01e908b9df365de28ea193fd5bcf9a5`。
- 运行源码：预标注`8cd6e64`，工具`cb1522a`，模型`619b03e`。后续解析修正是派生核验，不改历史源码身份。
- 模型：历史已验收initial assisted checkpoint，按历史协议核验全部adapter SHA；不按dev选权重。路径/身份见`resource_map.json`、`smoke_protocol.json`。
- 主机pengxingchen-91，GPU0 UUID `GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2`；全部本轮计算已正常退出，无等卡进程。共享Conda未修改，pip check和本checkout导入身份通过。
- 完整run路径及pid见`preannotation_execution.json`、`smoke_tools_execution.json`、`smoke_model_execution.json`；运行时长/逐条耗时保留各run和日志，汇总尚待最终报告。
- 初步页面：[核查页](../artifacts/visual_assistance_prep_v1/review.html)。原图/姿态sheet、抽检和问题筛选已生成；全部新增样本七表示及smoke可视展示尚未完成。未启动新HTTP服务。

## 验收缺口与后续

6项相关合成测试通过，真实smoke独立审计通过；最终完整unittest、页面浏览器检查与最终交付尚未完成。

必须继续剩余原图核查、细查与完整几何确认，按冻结队列同层顺序补足有效候选，运行新增样本question-only自动几何与同源七表示，补齐审核页面和全部失败/成本核验，更新真实计数与资源分类，最后全套测试并提交推送核对远程SHA。

**目前不具备进入六组训练的条件。** 缺人工回执时也应先完成全部自动部分，最终仅集中交付抽检需求；不能把当前不完整工作当作仅缺人工抽检。此阶段未完成，已按用户要求暂停；恢复时从第187张（inspection/032.jpg）续接，详见当前进度。
