# 开发数据扩充与新增dev评价

用途：报告本次人工审核接收、固定配额、方法继承与真实执行状态。使用方式：先核对数据manifest，再阅读新增／合并评价产物；本数据不提供独立final。

## 数据交付

用户001提交440条审核，保护字段与确认快照全部通过。原始SHA256为3fdd59af715cd2691d196c85620791de769cfa556fc03cb25a215ffdc103a564，原件仅NAS归档，紧凑接受记录随Git。381对可导出；其余35条缺必要锚点、18条目标靠近画面中线、6条不可判断，不计入有效配对。

依照原冻结selection的stratum_rank，保留旧92对，补入train上肢128／下肢132对、dev上肢21／下肢27对。主集320 train、80 dev，每图body/screen一对，共400对800题；73对有效新增保留为已审核备用，不根据模型结果挑选。主集上下肢各train160、dev40，400个来源组唯一，旧92对内容完全相同。

主集：[manifest](../data/annotations/assisted_reviewed_v3/manifest.json)；[数据与覆盖检查](../artifacts/expansion_eval_v1/data_verification.json)。train身体／画面侧别相同114对、相反206对；dev相同28对、相反52对。可见性、多人、遮挡、侧背视角、交叉腿等原始困难标签完整保留，类别计数可重叠，不据此声称无偏覆盖。

## 人工修改与后续抽检

[修改统计](../data/annotations/assisted_reviewed_v3/review_changes.json)：57条侧别修改中46条是unknown补全、11条是已有left/right修改；53条目标框改动中22条原先无框、31条已有框调整；34条关节字段改变，可能包含补点、删点、身份或位置调整。不能将这些字段变化直接等同自动定位器准确率：预填已混合真实工具与助手监督，原始预测没有被伪装为人工证据。

用户后续扩充规则已持久化：每20条随机抽1条（固定种子、尾组也抽），发现标签／有效性错误则全组复查。见[实验协议](experiment_protocol.md)。本批仍是逐条审核；未来未实际检查条目保留machine_assisted_group_spotcheck及human_review=null，所有来源evidence_verified=false。

## 评价方法与当前状态

[expansion_eval_v1协议](../artifacts/expansion_eval_v1/protocol.json)继承fixed_tool_v1六组A/V0/VD/C0/CR/CT，模型Qwen3.5-4B、固定提示、像素／token预算及真实DINO＋RTMW规则均不变。新增48对dev对应96题×6=576条回答；先运行同旧批次4条train题×6=24条smoke。旧32对dev只复用经过哈希与条件检查的原始回答，分别报告新增48对及合并80对。

运行命令：`conda run -n spatialframe python -m mirrorframe.expansion_diagnostic run --wait-seconds 60`。当前真实状态以[execution](../artifacts/expansion_eval_v1/execution.json)及其run/status.json为准。工具只接收原图像素与当前问题；工具失败回退原始图像。CPU工具不是CPU回答替代；模型回答最多使用一张空闲GPU，最多等待60秒，无后台无限等卡。

完整运行、报告生成及独立核验均已完成。报告命令为 `python -m mirrorframe.expansion_report --run RUN --out artifacts/expansion_eval_v1/results`，随后运行 `python scripts/check_expansion_eval.py results` 与browser。置信区间按source_group做2000次bootstrap，仅为探索性开发估计，未校正多重比较。

## 完成结果（2026-10-06）

新增run为 `20261006T054933Z_pengxingchen-91_expansion_eval_2372bec0`，实际推理源码3ab03b5及run/source_snapshot；100条工具、24条smoke、576条dev回答全部完成，exit0。使用一张GPU3，结束后已释放。前次GPU超时run完整保留，不拼接部分预测。新旧CPU工具观察、失败状态及图像SHA完全一致，见[重复执行核验](../artifacts/expansion_eval_v1/tool_repeatability.json)。

|条件|新增正确/96|合并正确/160|合并body/80|合并screen/80|合并两题均对/80|
|---|---:|---:|---:|---:|---:|
|A 原始基线|52|88|39|49|22|
|V0 清晰提示原图|40|74|36|38|11|
|VD 同提示审核叠图|49|88|36|52|21|
|C0 坐标关系提示原图|46|83|37|46|19|
|CR 同提示审核框点|55|95|37|58|27|
|CT 同提示自动框点|47|81|36|45|21|

审核叠图对screen提供了开发信号，但body仍是主要瓶颈。合并V0→VD纠错17、致错3，净+8.75个百分点，95%区间[3.75,13.75]；80道body对错状态均未变化。C0→CR纠错20、致错8，净+7.50个百分点，区间[1.25,13.75]；body纠错1、致错1，净收益0。这里比较的是观察条件，不是训练收益；审核框点含人工与助手来源，不能当作全自动系统效果。

自动CT仍未形成总体增益。合并C0→CT纠错11、致错13，净−1.25个百分点，区间[−7.50,5.00]；CR→CT纠错3、致错17，净−8.75个百分点，区间[−13.75,−3.75]。新增批C0→CT仅净多对1题（8纠错／7致错），不能据此称为稳定提升。自动工具在新增96题中72题可用、24题回退，合并124/160可用；可用不代表选对目标。新增失败为20歧义、2无检测、2锚点缺失／低置信度，24道回退题原始回答与C0一致。

screen坐标计算器单列：审核观察新增48/48、合并80/80，自动观察新增27/48、合并46/80。它直接使用坐标关系，且审核几何与标签同源，不是独立真值评价或模型推理增益；不能用于body。用户确认的高质量预标注经过助手监督及人工校正，与CT运行时直接调用DINO＋RTMW并不是同一条流程，不能将前者准确率外推给CT。

## 两个实际视觉核查案例

助手实际查看了以下两题的审核及自动叠图，仅用于诊断，没有修改标注，也没有新增人工证据；结构记录见[case_audit](../artifacts/expansion_eval_v1/case_audit.json)。

- `mq_448b469f7bedb67f54fa_screen`：蓝衣乒乓球运动员“没有拿球拍的手”。自动主体框正确，但目标框落在另一只握拍手，目标框与审核框IoU为0；审核坐标关系right，自动为left，CT随之答错。这是目标描述绑定失败，工具状态ok并不能排除它。
- `mq_bc26b6d82fcb6300ee3d_screen`：卷发女孩“伸向马头的手”。审核和自动框均位于女孩伸出的手，自动框较小；两套坐标计算器都给left，CR也答left，CT却答right。说明供给正确横向关系仍不足以保证模型答对，不能仅把全部损失归因于定位；本例不能进一步证明具体视觉机制。

## 公平性、成本与验收

视觉token数、C0/CR/CT提示token数检查通过，旧32对条件与原始哈希通过后才复用。严格格式失败按错误计分：合并A/V0/VD/C0/CR/CT为0/7/2/2/2/3。事后仅去除代码围栏的敏感性计数为88/78/90/85/96/83，仍不改变CT没有总体收益的判断；主评分与原始输出不改。

新增CPU工具共260次调用、1254.85秒，CT工具＋回答小计1351.30秒，单题中位14.22秒；合并438次工具调用、2153.27秒，CT小计2319.34秒。成本不含模型加载、渲染和排队，不能等同端到端在线延迟。

[生成指标报告](../artifacts/expansion_eval_v1/results/report_zh.md)、[独立复算](../artifacts/expansion_eval_v1/results_verification.json)、[浏览器验收](../artifacts/expansion_eval_v1/browser_verification.json)及[全部产物清单](../artifacts/expansion_eval_v1/artifact_manifest.json)保留紧凑原始记录和哈希。全套77项测试通过，96题288张图实际解码与筛选通过。完整run、PNG和权重仅NAS，紧凑结果随Git。

在线只读页：[打开新增96题核验页](http://127.0.0.1:8766/results/index.html)，沿用现有SSH的8766端口转发，无需下载内嵌大文件。图片按需请求，仍会产生实际浏览流量；临时页面可用 `python scripts/publish_expansion_review.py --out NEW_DIRECTORY` 重建。[发布记录](../artifacts/expansion_eval_v1/online_review.json)保留实际路径与图片哈希。

第3阶段完成。下一续接进入[实施计划](implementation_plan.md)第4阶段辅助状态SFT，以固定train训练并比较同预算输入下的训练前后body、screen和配对表现；正式证据trainer门槛保持。9B容量对照暂缓，本轮未训练或运行final。当前仍为单模型、单种子、既有语料暴露下的开发诊断，evidence_verified=false，不提供独立最终结论。
