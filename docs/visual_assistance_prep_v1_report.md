# 视觉辅助准备 v1 阶段报告

用途：记录扩标、同源表示与真实工具闭环的实际结果、验收证据和接收缺口。使用：本报告供用户检查；续接状态见[进度](progress.md)，任务顺序见[实施计划](implementation_plan.md)。更新：2026-10-20。

## 交付结果与接收状态

本阶段可自动完成部分已完成：真实预标注629张，助手初查和逐点复核各629张，最终叠图追加审计50次；得到412个有效待抽检题对。人工检查与正式新增接收均为0，所有派生记录保留`evidence_verified=false`。没有启动正式训练、全量评价或RL，没有下载图片或模型。

从现有1794候选（原train1623、val171）以seed20260920冻结顺序，分层顺序处理首批420及替补153、41、6、7、2张。未按被测模型答对与否选图，未跨划分补位。

| 用途／部位 | 计划新增 | 实际处理 | 有效待抽检 | 剩余队列 | 缺口 |
|---|---:|---:|---:|---:|---:|
| train上肢 | 160 | 230 | 160 | 506 | 0 |
| train下肢 | 160 | 249 | 160 | 638 | 0 |
| 内部评价上肢 | 50 | 67 | 50 | 21 | 0 |
| 内部评价下肢 | 50 | 83 | 42 | 0 | 8 |

629张中有效412、排除153、必要参考点缺失48、画面关系模糊16。后两类保留待查，不能当作有效题对。初查470条pass不等于最终412条几何与题意通过；最终审计另排除6条人物运动语义不符记录，并修正1条人物框及不确定脚踝点，保留原决定和追加修正链。工程审计首次捕获该人物框未包含目标中心，失败日志保留，修正后全量审计通过。

**旧320对main train、53对校准和100对dev原样保留；当前正式训练规模仍320对。** 新320对只有在实际抽检接收后才可能扩到640对。原始accepted数据将校准也标在train来源池中，因此审计里的373个旧train来源指320 main train＋53 calibration，不是373个主训练源图。新增92对来自原val，是同语料冻结内部评价，不是独立final；未在校准、旧dev或新增评价执行答案预测。

有效412条按连续20条抽1、尾组也抽，seed20261005，共21组；全部处理629条的32组计划另外保留，不混用。每组实际人工状态与组批准分别为空；任何标签/有效性错误须扩审整组。入口为[交付清单](../data/annotations/visual_assistance_prep_v1/delivery_manifest.json)和[有效候选抽检计划](../data/annotations/visual_assistance_prep_v1/delivery_spotcheck_plan.json)。

## 自动工具、审核标注和七种表示

版本化`visual_assistance.py`复用v3检测阈值、查询及选择规则，保留同次RTMW实际输出中的肩/肘/腕/髋/膝/踝可用点；匿名点不含身体左右提示，不补造缺点。组件齐备才产生辅助观察，失败明确分类并回退原图。审核修正、身份与答案单独保存，审核叠图上的编号只用于核查，不进入模型输入。

新增629张均以原图和原始英文问题实际执行question-only接口，**0/629可用，629条query_unavailable**；没有下游检测/姿态调用，密集点覆盖0。后端沿用原查询规则，未为提高覆盖翻译问题或调参。这与使用盲预标注包完成DINO/RTMW人工辅助标注是两条不同流程，不能把后者的修正几何冒充运行时输出。

保存629×7＝4403个C0/T/V1/V2/V3/V4/VT表示及各自提示、成本、哈希。英文查询失败时六个辅助表示均原图回退，不能称为4403个有效标记观察或新增独立图片。后续若要正式训练自动视觉表示，需要先解决这一语言覆盖缺口并冻结新协议。

[新增审计](../artifacts/visual_assistance_prep_v1/candidate_audit.json)验证原始文件哈希、来源/划分与近重复隔离记录、各层顺序、接收真实性、4403张尺寸/像素/哈希、提示保留原问题、表示包含关系、476条未排除记录的几何与标签一致性。自动接口不接收样本ID、文件名语义、审核框、gold或配对答案。这里复用历史隔离证据，不将其升级为事件级独立来源证明。

## 旧train真实功能smoke

固定10个已接收main train源图、20道题，七表示各20条＋自主动作20条＋指定实时动作20条，共180条实际回答。使用历史已验收initial assisted adapter，没有按dev分数选checkpoint或训练新权重。贪心解码、单图262144像素、答案上限256输出token保持既有协议。

缓存工具12/20可用、8/20查询不可用；成功记录含9–12个可用密集点。这是组件可用率60%，不代表独立定位准确率或所有关键点视觉正确。自主工具调用0；指定实时调用20，其中12可用、8查询失败，实际底层组件调用36。指定调用验证实际工具→观察→回答链，不能声称模型学到了主动调用。

首次实现误将答案-only提示连接到ST状态解析器。原raw及历史源码完整保留，只用对应严格C0 schema生成派生重解析，不重跑或放宽格式；仍有11条格式失败。原始输入历史、图像、提示、回答、token、调用和计时见[smoke raw](../artifacts/visual_assistance_prep_v1/smoke_raw.jsonl)，派生结果见[重解析](../artifacts/visual_assistance_prep_v1/smoke_reparsed.jsonl)。

[真实smoke审计](../artifacts/visual_assistance_prep_v1/smoke_audit.json)核对180记录、140个表示、失败回退、T/VT相同坐标、V2包含于V3、V3/V4点位相同与边端点可用、输入和输出预算。实际运行覆盖成功与查询不可用；检测失败、姿态缺失、渲染失败另外用合成测试验证，未伪造真实运行案例。本阶段不报告准确率提升。

## 成本、源码与资源

记录组件耗时总和，不等于跨暂停会话墙钟时间：629张预标注222.700秒；新增工具分派298.184秒、表示渲染296.495秒。旧smoke缓存工具173.367秒，指定实时分派197.801秒（含重复CPU后端初始化）；模型加载26.581秒、调用136.955秒，其中生成129.934秒。模型输入53268 token（视觉24696）、生成1848 token，记录峰值GPU内存9299471872字节。详见[cost_summary](../artifacts/visual_assistance_prep_v1/cost_summary.json)及各raw逐条时间。

- 独立checkout：`/root/nas/spatialframe_tasks/visual-assistance-prep`；分支`research/visual-assistance-prep-20261019`，基线`901bb16ab01e908b9df365de28ea193fd5bcf9a5`。原checkout和用户depthlm.pdf未改。
- 实际推理源码：首批预标注`8cd6e64`，旧工具`cb1522a`，模型`619b03e`；替补001为`fc12214`，002–005为`cd7346c`。交付修正不冒称原推理源码；输入和源码快照由各run绑定。
- [运行索引](../artifacts/visual_assistance_prep_v1/run_index.json)保存原3次运行、5批替补及视图执行身份。完整run保留本checkout的`artifacts/runs/`，紧凑raw副本/哈希进入Git；[资源映射](../artifacts/visual_assistance_prep_v1/resource_map.json)与[smoke协议](../artifacts/visual_assistance_prep_v1/smoke_protocol.json)保存准确路径/权重身份。
- Base为`/root/nas/model/Qwen3.5-4B`；adapter为原仓库`artifacts/runs/20261014T143346Z_pengxingchen-91_assisted_sft_cbe09391/adapter`，沿用已核实全部SHA，不重新下载或训练。
- 主机pengxingchen-91，CIFS `//172.20.137.85/pengxingchen`；仅用GPU0 UUID `GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2`。Conda spatialframe未修改，既有依赖/本checkout导入核验复用。
- 源码、紧凑raw、审核记录、索引、协议、HTML、截图及报告随Git。原图复用现有数据；生成图在`artifacts/tool_views/visual_assistance_prep_v1/`，可按生成器和manifest重建，但已绑定的审核证据图应保留。完整runs、权重和环境不入普通Git；跨服务器需按资源映射转移，NAS可见不等于Git备份。

## 页面、检查与下一步

[本地核查页](../artifacts/visual_assistance_prep_v1/review.html)包含629候选原图、最终审核叠图、所有实际七表示、缺失/监督来源、抽检及问题筛选，以及180条真实smoke输入/raw/轨迹。只读服务为`http://127.0.0.1:8776/artifacts/visual_assistance_prep_v1/review.html`，仅绑定127.0.0.1；远程使用需自行已有端口转发，未声称外部访问已验证。

最终完整命令`PYTHONPATH="$PWD/src" conda run --no-capture-output -n spatialframe python -m unittest discover -s tests -v`通过197项（13.466秒），见[测试日志](../artifacts/visual_assistance_prep_v1/tests_delivery.log)。真实Chromium通过629候选/180smoke卡片、5项筛选及5831个唯一图片解码，无页面错误；见[browser_check](../artifacts/visual_assistance_prep_v1/browser_check.json)。[进程核查](../artifacts/visual_assistance_prep_v1/process_audit.json)确认10个记录计算PID均已退出、无本任务计算/等卡进程；只保留本机页面服务PID1002502。页面检查未提交人工回执。

**暂不具备进入六组训练的条件。** 待用户检查上述21组抽检项、错误扩审和未决几何；确认英文查询覆盖的后续修复范围，以及内部评价缺8对时的协议处理。当前不追加外部采集、不修改查询规则追求本轮结果、不启动六组训练/全量评价/RL。自动准备交付后停止等待结果检查。
