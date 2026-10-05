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

报告入口已实现但只有完整run才能生成：`python -m mirrorframe.expansion_report --run RUN --out artifacts/expansion_eval_v1/results`，随后 `python scripts/check_expansion_eval.py results` 与browser。未生成完整结果前，不报告新增或合并成绩。自动工具可用率与其框点准确率分开；screen坐标计算器单列，body不套用画面横坐标。置信区间按source_group做2000次bootstrap，不作独立final或训练收益主张。

9B容量对照暂缓；本阶段不训练SFT。后续阶段仅在本阶段真实完成后启动。

## 本轮执行终态（2026-10-06）

数据扩充已完成，评价尚未完成。正式run `20261005T154552Z_pengxingchen-91_expansion_eval_442bd476` 完成100条真实CPU工具定位；新增dev96题中72条工具可用、24条回退原图（20歧义、2无检测、2锚点缺失／低置信度）。图像与回退哈希均通过核验，见[工具核验](../artifacts/expansion_eval_v1/tool_verification.json)。

随后等待空闲GPU60秒超时，进程exit1、无等待残留，模型回答0条。四张卡均占用，不停止其他用户任务。没有新增或合并模型指标；77项工程测试通过不能替代真实评价。续接资源与完整命令见[resource_handoff](../artifacts/expansion_eval_v1/resource_handoff.json)。保留失败run，空卡后按同协议新建完整run；不重新接收人工数据，不冒充断点恢复。
