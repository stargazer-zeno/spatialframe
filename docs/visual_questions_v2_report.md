# 正式问题接通与训练准备 v2：自动工作已完成

用途：交付本轮正式中文问题接通、真实观察、回执入口与六组训练准备的实际结果。使用：先查看本报告与页面，按原21组规则进行真实人工抽检；本阶段交付后停止，不自动训练或评价回答。运行和接续状态见[进度](progress.md)。

## 结论与真实分母

1770道正式中文题已接通真实工具，885份等价查询执行缓存、6195张七表示图全部通过审计；固定新增train的120条真实回答smoke、六组14080条训练预览、实际接收清单、监督mask/初始化路径、浏览器及最终209项测试均已完成。没有启动六组正式训练、全量回答评价或RL，没有新增下载或重做629张预标注。

新增412源图仍全部待接收：训练320（上/下肢各160），内部评价92（上50/下42）。实际人审0、批准组0、新增正式接收0；当前正式训练分母仍是旧320源图，新评价正式接收分母为0。旧53对校准和100对dev不变。六组整体尚不具备正式训练条件，具体缺项是原21组真实抽检回执及必要扩审/修订；不是等待工具成功率达到100%或补凑100对评价。全部辅助来源继续`evidence_verified=false`。

## 输入接线与隔离

修复前，`candidate_views.jsonl`使用英文源问题，629条全部失败回退；修复后，从原`supervision.jsonl`的`pair_questions.body/screen`导出正式问题。新版本`data/annotations/visual_questions_v2/`分别保存输入、答案监督、审核几何和英文来源。旧预标注、失败缓存、raw及历史manifest保留。

冻结题数为旧train640、新train640、校准106、旧dev200、新评价184。工具只接收原图和当前中文字符串，渲染提示及训练样本使用同一文本。问题身份包含图像SHA/文本/frame；执行身份包含图像、完整v3解析结果（含warning）及后端源码/资源/配置。仅等价查询共享执行，逐题映射独立；不按sample_id缓存，不用审核框选人物或补点，不删否定/动作/服饰限定，不改变解析规则、阈值或权重。

[输入审计](../artifacts/visual_questions_v2/input_audit.json)逐项核对1770题与原中文/标签/英文来源；[保存检查](../artifacts/visual_questions_v2/preservation_check.json)记录22项旧输入/产物/身份SHA不变。完整映射SHA：`27dbe1364761982c21a9d67a6e20020e51c72850cab16412d0d73acf1954ebaf`；问题manifest SHA：`c73ab880c7207a4bd84c20ef6dcf33b47f4ab6a33ddc8b810aea8cd3d4bfb46f`。

## 全量真实观察与成本

下表按问题计数，body/screen各占一题。warning是解析器保留的警告出现次数，可一题多条，不是独立人工错误率；ok也不等于定位正确。新增train解析允许540/640，实际ok442/640，两个指标不混同。

| 划分 | 题数 | ok | unavailable | 查询/检测/姿态失败 | warning次数 |
|---|---:|---:|---:|---|---:|
| 旧train | 640 | 452 | 188 | 64 / 112 / 12 | 1138 |
| 新增train | 640 | 442 | 198 | 100 / 90 / 8 | 840 |
| 校准 | 106 | 62 | 44 | 16 / 26 / 2 | 200 |
| 旧dev | 200 | 136 | 64 | 20 / 44 / 0 | 268 |
| 新增评价 | 184 | 112 | 72 | 34 / 36 / 2 | 280 |

合计1204题ok、566题失败；按源图/等价执行为602可用、283失败。所有失败保留原图回退及真实已发生调用成本，无渲染失败。原始逐题warning、完整点数分布和成本见[全量审计](../artifacts/visual_questions_v2/all_audit.json)与[成本汇总](../artifacts/visual_questions_v2/cost_summary.json)。

下表可用点均值包含失败题；零点数按题统计。组件调用、秒数按唯一执行计，换frame或表示不重复计检测。旧train另有历史复用18次组件调用未重新收费。

| 划分 | 平均可用点/零点题数 | 本轮组件调用 | 工具秒数 | 渲染秒数 |
|---|---|---:|---:|---:|
| 旧train | 7.33 / 178 | 782 | 3474.308 | 206.531 |
| 新增train | 7.22 / 192 | 764 | 3431.771 | 154.528 |
| 校准 | 5.87 / 44 | 120 | 569.617 | 28.296 |
| 旧dev | 6.79 / 64 | 244 | 1170.895 | 45.889 |
| 新增评价 | 6.43 / 72 | 206 | 969.610 | 41.579 |

885份缓存来源：历史已证同身份10、新train smoke10、暂停前完整665、恢复后200。当前阶段缓存实际新增2116次底层调用，工具9616.201秒、渲染476.821秒；含加载/渲染的materialization记录10119.730秒，与前两项重叠，不能相加。smoke缓存已包含于全量汇总，不再加一次；指定实时smoke另有36次调用，故本轮已完整记录的底层调用合计2152次。

用户暂停时中断的单次在途请求没有完整结果或组件计时，其日志和部分run保留，不编造成本。以上是完整记录的组件耗时，排除这次未量化中断、缓存核验I/O及用户暂停时间，不声称是整阶段全部墙钟消耗。

## 七表示确实提供了什么

C0/T图像相同，T增加真实文字坐标；V2/VT图像相同，VT增加与T一致的坐标。V2点位包含于V3，V3/V4点位相同、V4只加有效端点之间的连线，无左右身份文字或专属颜色，不补造缺失点。

602个可用源图中，C0→V1、V1→V2、V3→V4均602/602发生像素变化；V2→V3为601/602。唯一例外是新增train `mq_1aa060d9b045837f31a6`，自动姿态仅有两参考点（索引5/6）可用，因此V3=V2，真实保留；见[例外记录](../artifacts/visual_questions_v2/representation_exception.json)。283个失败源图的辅助表示均回退，不计入可比观察分母。像素不同只证明表示发生变化，不证明几何正确或准确率收益。

## 固定新增train真实smoke

按预先冻结规则取10源图/20题（上下肢各前4，再取前2个查询拒绝源图），不按回答挑图。10工具执行/18组件调用，逐题12ok/8查询失败，70视图通过；已实际查看全部10图并保存[助手视觉记录](../artifacts/visual_questions_v2/smoke_visual_review.json)：有拿食物手替代托盘手、后脚替代身前脚、宽框、肩点偏移及多人骨架混合风险。未据此调参或换样本，助手观察不构成人工接收。

使用既有initial assisted adapter，C0/T/V2/V3各20、DYNAMIC20、FIXED_LIVE20，共120条真实回答。自主调用0；指定实时调用20（12ok/8失败，36组件调用）。贪心、单图262144像素、答案总预算256 tokens保持；严格C0解析0格式错误。旧阶段11条格式错误raw原样保留，没有修分重跑或评价集答案预测。

输入41710 tokens（视觉23880）、生成1308 tokens；回答调用112.754秒，其中生成108.234秒，实时工具分派180.836秒。[回答审计](../artifacts/visual_questions_v2/smoke_model_audit.json)、[原始回答](../artifacts/visual_questions_v2/smoke_raw.jsonl)；raw SHA `9b3f7411cd75acb76ce7ea7c7673900ec8ef5d2eeb9fb305d2a925f42eb04d39`。这些是功能检查，不报告准确率提升。

## 回执页面与需要用户完成的检查

[人工回执页](../artifacts/visual_questions_v2/review.html)保留412候选、原21组及固定抽检项，展示原图、两道正式题、标签与可编辑审核几何。实际检查人显式选择确认/修正/无效，导出或导入进度；框可拖拽、点可编辑/置缺失，不要求手改大量JSON。

请按页面原21组抽检；发现标签或有效性错误就扩审该原组，未解决身份/必要点/画面关系不接收。实际人审与组批准分开保存，未亲自检查的组内条目不会被标成已人工检查。取得真实回执后使用：

```sh
PYTHONPATH="$PWD/src" conda run --no-capture-output -n spatialframe python -m mirrorframe.visual_question_review --receipt /path/to/actual-receipts.json
```

导入器生成追加版本，保留父版本与原始回执；问题修订仅失效相应问题/执行身份，标签修订不重做检测。无效新train只沿原队列生成未执行的替补请求，不挪用评价图。新版本可用`visual_question_page --parent DIR`、`visual_question_tools all --questions DIR`及`visual_training_prep protocol|build|check --questions DIR`重建相关内容并重算实际分母；不重做629预标注。

本轮浏览器合成回执只用于隔离环境验收，全部丢弃，真实导入0。浏览器通过原21抽检项、显式导出/导入、错误扩审原组、1770题观察与120条smoke筛选及6225个唯一图片解码，无页面错误；[浏览器证据](../artifacts/visual_questions_v2/browser_final.json)。

## 六组训练准备，未开始训练

| 组 | 目标源图 | 输入/epochs | 预览任务数 | 名义更新 | 已接收源图 |
|---|---:|---|---:|---:|---:|
| V320 | 320 | C0＋V2 / 1 | 1280 | 160 | 320 |
| V640 | 640 | C0＋V2 / 1 | 2560 | 320 | 320 |
| V320-Repeat | 320 | 同一C0＋V2 / 2 | 2560 | 320 | 320 |
| R640 | 640 | 两次C0 / 1 | 2560 | 320 | 320 |
| T640 | 640 | C0＋文字坐标T / 1 | 2560 | 320 | 320 |
| D640 | 640 | C0＋V3 / 1 | 2560 | 320 | 320 |

每源图body/screen各两答案任务。完整目标14080条/1760名义更新；固定19评价单元×(106＋200＋184)=9310回答，不增加实验组。已接收清单没有新增待查数据，四个640组正式检查明确拒绝源图数不足；V320/Repeat数据检查通过也不意味着本轮启动训练。若仅按当前接收数据重新规划，总计1120更新/5814评价回答只是另行重算数，不是已批准替代方案。

六组均指向相同原始Qwen3.5-4B独立LoRA，正式起点无旧adapter。seed20260920、micro_batch1、grad_accum8、r8/alpha16/dropout0、LR1e-4、warmup8后线性衰减、weight_decay0.01、BF16、视觉冻结、gradient checkpointing；AdamW betas(.9,.999)、eps1e-8、amsgrad false、clip1等实际参数见[协议](../artifacts/visual_questions_v2/training/protocol.json)和optimizer_base_reference.json。

真实processor验证20题×7表示共140个mask，仅监督最终assistant答案JSON和结束标记；用户/图像提示全部屏蔽，不加入身份/定位状态/长推理监督。meta-only构造确认56语言层LoRA目标及视觉冻结，没有加载基础权重、adapter或创建优化器。全部14080预览任务、顺序/两任务/两epoch重复、真实接收分母与初始化证据通过[独立训练准备审计](../artifacts/visual_questions_v2/training/audit.json)。

## 验收、运行与保存

最终一次完整`python -m unittest discover -s tests -v`：209项全部通过，12.365秒；[测试日志](../artifacts/visual_questions_v2/tests_delivery.log)。之后只做报告与证据整理，没有代码/输入/评分修改。早期浏览器选择器失败日志、原629失败、旧raw、用户暂停exit130及部分产物全部保留。

工作区`/root/nas/spatialframe_tasks/visual-assistance-prep`，分支`research/visual-assistance-prep-20261019`，主机pengxingchen-91，CIFS `//172.20.137.85/pengxingchen`。工具smoke源码2eb5610，回答smoke源码a9cb373，暂停前工具源码d5c5583，恢复后的实际工具源码685d94c；最终交接提交另行记录，不混称推理源码。恢复run `20261020T150047Z_pengxingchen-91_formal_question_tools_all_c9f14b31`正常exit0，完整[run索引](../artifacts/visual_questions_v2/run_index.json)绑定原暂停记录和各源提交。

全部本任务计算和检查进程已退出，无GPU等待。回答smoke使用GPU0 UUID `GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2`后释放；工具沿用原CPU协议，没有无卡后的回答CPU回退。只读8776服务PID1002502保留，绑定127.0.0.1；[进程核验](../artifacts/visual_questions_v2/process_audit.json)。旧服务日志不提交，未停止他人进程。

页面入口：`http://127.0.0.1:8776/artifacts/visual_questions_v2/review.html`和`observations.html`，已核验服务器本地浏览器访问，未验证用户侧转发。源码、正式输入、紧凑缓存JSON/raw、清单、协议、页面、测试和交付索引进入任务分支Git；生成PNG与完整run/部分映射保留NAS，权重仍按原resource_map.json转移，不进入普通Git。旧run缺失不触发重做；当前全部引用资源可用，未下载新模型或图片。

最终SHA及远程核实见交付消息。本阶段自动工作完成后停止；下一步是用户检查结果和真实抽检接收，不自动进入六组训练、全量评价或RL。
