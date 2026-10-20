# 正式问题接通与训练准备 v2（已恢复执行，未完成）

用途：记录本轮正式中文问题、真实观察、回执接收入口和六组配置的实际状态。使用：当前运行与下一步以[进度](progress.md)为准；本报告在全量工具/最终验收完成后更新，当前不是阶段完成声明。

## 已冻结的问题与边界

修复对象是原`supervision.jsonl`中的`pair_questions.body/screen`。英文源问题仍作独立审计元数据保留，旧629条失败缓存、629张预标注和审核成果未改。新增`data/annotations/visual_questions_v2/inputs.jsonl`共1770题：旧train640、新train640、calibration106、old_dev200、新评价184。每源图独立body/screen两题；监督、审核几何、原始英文与题目生成来源分文件保存。

工具只接收加载的原图像素和当前正式中文字符串；渲染提示与后续训练样本使用同一冻结文本。问题身份包含图像SHA、文本和frame；定位执行身份包含图像、完整v3解析结果（含warning）及后端源码/资源/配置。只有完整解析结果和后端身份相同才共享执行，逐题映射与提示独立。未删否定/动作/服饰限定，未更改解析规则、阈值、选择规则或检测权重。旧540/640只是解析允许率，不替代真实工具结果。

新增320训练源图和92内部评价源图仍待接收；评价采用上肢50、下肢42，不补凑100。正式新增接收0，旧320训练/53校准/100dev保持原样；全部辅助标签仍`evidence_verified=false`。本轮不训练六组模型、不运行校准或评价回答、不开展RL或额外消融、不下载图片/权重。

独立[输入审计](../artifacts/visual_questions_v2/input_audit.json)已逐题核对全部1770正式文本、标签来源与新增英文审计元数据；[保存核验](../artifacts/visual_questions_v2/preservation_check.json)确认22项既有输入、旧产物及运行身份SHA保持不变。正式入口只接受布尔true的接收状态，字符串不能被误当作已接收；相关12项测试通过。

## 固定新增train真实smoke

冻结规则为每肢前4源图，再取前2个查询拒绝源图，共10图/20题，不依据模型答对选样。完整工具执行10次、18底层组件调用；逐题12可用/8查询失败，70个七表示经像素/哈希/几何一致性核验。实际查看全部10图：目标误选（托盘手被选成拿食物的手、身前脚被选成后脚）、框偏宽、肩点偏移和多人骨架混合风险如实记录，不据此改规则或换样本。

成功6源图的V1/V2/V3/V4/VT像素均不同于C0；新增成对像素审计确认C0→V1、V1→V2、V2→V3、V3→V4分别6/6发生变化，渲染失败不计入可比观察分母；T图像保持原图但有真实坐标。T/VT坐标相同、V2包含于V3、V3/V4点位相同仅连线不同；失败回退原图。工具ok不代表定位正确，也不代表密集点全部可见/准确。

使用同一历史已验收initial assisted adapter运行C0/T/V2/V3各20题、DYNAMIC20、FIXED_LIVE20，共120条真实回答。自主调用0，指定实时调用20，其中12可用/8查询失败、36底层调用。严格C0格式错误0；原阶段11条错误raw未重写，未为消除格式失败重跑。本轮不计算准确率增益。

实际输入41710 tokens（视觉23880），生成1308 tokens；回答调用112.754秒，其中生成108.234秒；指定实时分派180.836秒。工具smoke独立执行耗时91.476秒、渲染8.605秒。以上为记录的组件耗时总和，不是整会话墙钟时间。

证据：[问题清单manifest](../data/annotations/visual_questions_v2/manifest.json)、[工具审计](../artifacts/visual_questions_v2/smoke_audit.json)、[实际逐图检查](../artifacts/visual_questions_v2/smoke_visual_review.json)、[回答审计](../artifacts/visual_questions_v2/smoke_model_audit.json)、[原始回答](../artifacts/visual_questions_v2/smoke_raw.jsonl)。

## 全量固定观察（暂停后已恢复执行）

冻结协议后启动1770题工具缓存，顺序为旧train→新train→calibration→old_dev→new_eval；只生成工具观察，不执行评价答案预测。复用已证同身份的旧dense10次执行及新smoke缓存，不为了换表示重复检测。真实状态、逐题日志、失败与部分缓存保存在`artifacts/visual_questions_v2/`；最终需按划分汇总可用/失败/warning/点数及真实成本，当前不得将计划1770写成实际已完成。

用户要求暂停后，已核实身份并用SIGINT停止任务，会话exit130；runner保留真实`failed/KeyboardInterrupt()`。1370/1770题部分映射与缓存保留NAS，尚未全量审计；详细暂停身份与SHA见[暂停记录](../artifacts/visual_questions_v2/pause_record.json)。用户已重新激活目标；身份核验后以新run `20261020T150047Z_pengxingchen-91_formal_question_tools_all_c9f14b31`、源码685d94c、PID1052061继续，只复用已验证完整缓存，原中断run和日志保留。

中断run：`artifacts/runs/20261020T074446Z_pengxingchen-91_formal_question_tools_all_e3023517`，实际源码`d5c5583`，主机pengxingchen-91、PID1020883，CPU沿用既有后端。此为原工具执行方式，不是无GPU后的回答模型CPU回退；GPU回答smoke已退出。

## 人工回执与接收

[回执页面](../artifacts/visual_questions_v2/review.html)保留原21组与抽检项，展示原图、正式两题、标签和可修改审核几何。实际检查人手动选择确认/已修正/无效后保存，导出JSON回执；也可导入进度。图上拖拽框、点选关节点或置缺失，不要求手写大量JSON。

回执导入入口（仅在取得实际用户回执后执行）：

```sh
PYTHONPATH="$PWD/src" conda run --no-capture-output -n spatialframe python -m mirrorframe.visual_question_review --receipt /path/to/actual-receipts.json
```

导入器验证父版本、冻结抽检计划、显式检查人/时间/结论、完整修改快照和几何有效性，按原组规则生成追加版本。实际人审与组批准分离；错误保留且扩审整组，未解决身份/必要点/画面关系不接收。问题修改只改变相应问题身份；标签单独修改不重做检测。无效新train按原队列前缀生成未执行替补请求，原错误与回执不丢弃。

导入输出版本目录可用`visual_question_page --parent DIR`生成对应页面，`visual_question_tools all --questions DIR`只补充新身份观察；原版本不覆盖。随后用`visual_training_prep protocol|build|check --questions DIR`重新冻结实际版本的配置/样本/分母。新增候选若尚无回执，正式训练列表不会包含它们。

当前真实已检查0、批准组0、正式接收0；412个现有待查快照通过几何/回执schema验证。浏览器已验证原21抽检项、显式导出/导入、错误扩审原组20项、20题观察/120smoke及100个唯一图像；合成浏览器回执全部丢弃，未导入接收系统。全量页面仍待缓存完成后更新并最终验收。

## 六组准备与尚未完成的验收

配置已保留V320/V640/V320-Repeat/R640/T640/D640；相同原始Qwen3.5-4B独立LoRA初始化，正式起点不使用smoke旧adapter。seed20260920、micro_batch1、grad_accum8、r8/alpha16/dropout0、LR1e-4、warmup8后线性衰减、weight_decay0.01、BF16、视觉编码器冻结及gradient checkpointing。其他优化器参数见协议和本地已安装AdamW默认参数记录。

实际处理器对固定20题×7表示共140个样本验证仅监督assistant答案JSON与结束标记，所有用户/图像提示token被屏蔽。meta-only构造确认56个语言层LoRA目标，视觉层冻结，未加载基础权重/adapter、未创建优化器、未训练。

[训练协议](../artifacts/visual_questions_v2/training/protocol.json)冻结完整目标14080微批暴露/1760名义更新；19评价单元×（106＋200＋184）＝9310正式回答。实际接收数改变必须重算。全量观察完成后才能构造并独立核验全部六组预览与已接收清单；当前该项及最终全套unittest尚未完成，不能宣称具备正式训练条件。

相关12项合成测试通过（含临时目录完整回执导入/顺序替补，以及单表示渲染失败的审计；测试回执未进入真实数据）；最终还需全量工具审计、六组样本审计、完整浏览器核验、全套unittest、资源/进程/原始输入保存核对和最终Git交付。

## 身份与保存

工作区`/root/nas/spatialframe_tasks/visual-assistance-prep`，分支`research/visual-assistance-prep-20261019`；同CIFS `//172.20.137.85/pengxingchen`。原两项未推送复核提交已正常补推，不合并main。真实工具smoke源码2eb5610，回答smoke源码a9cb373，完整run及PID/GPU身份在对应execution.json；回答GPU0 UUID `GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2`，已退出。

Base、adapter与检测/姿态权重继续使用原[资源映射](../artifacts/visual_assistance_prep_v1/resource_map.json)，不重复大模型哈希；新的基座小文件与已冻结下载revision核对另存训练参考。源码/紧凑raw/协议/缓存JSON/页面/索引随Git，PNG与完整run在NAS，原权重按资源映射转移。现有只读8776服务未改变，可访问`http://127.0.0.1:8776/artifacts/visual_questions_v2/review.html`；旧review_service.log不提交、不删除。
