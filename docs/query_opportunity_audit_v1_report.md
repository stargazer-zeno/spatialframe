# 查询语义与训练集工具机会审计 v1

用途：交付研究调整后的第一阶段计算审计与人工盲查材料。使用方式：先读结果和限制，再打开盲查页；统计由`scripts/audit_tool_opportunities.py`读取冻结训练记录生成，当前接续状态只见[progress](progress.md)。

## 状态与范围

640条main train／320源图的查询复算、严格raw重解析、动作标签核对、输入哈希与源图像素核验完成；未重新推理、调用定位器、训练或改动旧工具。40源图按种子20261015从排序后的320来源均匀抽样，抽样不看预测、正确性或词法标记。**实际人工盲查0/40，仍待完成；实验1不能标为全部完成。**

[盲查页面](../artifacts/query_opportunity_audit_v1/blind_review.html)只包含原图、当前body问题、实际工具查询与坐标，可展开红目标／蓝主体／黄锚点叠图，不显示旧答案、模型答案或统计类别。审核人填写题意保持、目标、主体、几何和歧义备注后导出JSON；空白不计审核。它是新的审计，不改变既有人工标注，也不把助手检查记为人类检查。使用已有仓库HTTP服务时入口为 http://127.0.0.1:8765/artifacts/query_opportunity_audit_v1/blind_review.html 。

全部汇总见[summary.json](../artifacts/query_opportunity_audit_v1/summary.json)，逐题记录见[queries.jsonl](../artifacts/query_opportunity_audit_v1/queries.jsonl)，输入／生成器／产物哈希及主机见[manifest](../artifacts/query_opportunity_audit_v1/manifest.json)。本次审计读取的教师已经在这些训练来源上拟合，不将训练成绩外推为新来源效果。

## 已验证结果

|范围|C0正确|ST正确|纠错|致错|均对|均错|可用且纠错的locate标签|
|---|---:|---:|---:|---:|---:|---:|---:|
|全体640题|480|456|56|80|400|104|45|
|body 320题|208|197|36|47|161|76|28|
|screen 320题|272|259|20|33|239|28|17|
|工具ok 464题|343|325|45|63|280|76|45|
|工具unavailable 176题|137|131|11|17|120|28|0|

- ST净少对24题（−3.75pp）；源图配对两题均对C0为185/320、ST为162/320。
- 使用gold逐题选两组较好结果的事后并集为536/640、配对223/320，仅描述该教师与两种接口的机会参照，不能部署，也不是未来工具或方法的数学上界。真实可用工具纠错45次与冻结动作标签逐条一致。
- 45次正动作中body28、screen17，因此训练集并不支持“调用机会只在screen”的推断。但工具可用两类净收益都为负，且ST接口不等于实际多轮FIXED，不能直接据此训练新策略。
- 不可用176题仍有11纠错／17致错，是提示／输出接口变化，不能算定位证据收益。

## 查询压缩与描述性几何一致性

|词法检查标记|题数|源图数|解释边界|
|---|---:|---:|---|
|否定未编码|14|7|查询未保留否定；可能退化为普通部位或相反持物语义|
|球拍映射成ball|26|13|词表缺泛称球拍，被“球”匹配|
|动作简化为部位|154|77|检出动作词，但最终查询只有hand/arm/leg/foot|
|人物号码未编码|36|18|检出数字球衣号，查询未表达|
|人物颜色未编码|350|175|检出颜色字符但无wearing描述；仅候选问题，不是独立错误率|
|查询无法解析|6|3|保持真实unavailable，无模型工具调用|

这些检查不是完整语义解析，可能漏检或误报，类别重叠，不可相加成总体错误率。确切示例：“拿球的手”和“没有拿球的手”均映射为`hand holding a ball.`；“没有拿球拍的手”也得到该查询。原实现保留不变，后续采用新版本修复。

464题工具可用记录中，自动目标框与辅助审核框IoU≥0.5为152/464（32.76%），主体框436/464（93.97%）。同源两个问题通常共享定位，不能视为464个独立图。否定组目标框为0/14达到0.5，球拍误映射组为2/20；这是与辅助审核标签的一致性，不是独立定位准确率或因果证明。

否定组答案纠错1／致错1，净0；球拍误映射组纠错4／致错3，净+1。**查询缺陷真实存在，但仅修复这些缺陷能否提升答案仍待实验。**不得把全部工具损失归因于此，也不按当前错误挑新评价样本。

## 成本、复现与后续

历史工具共1690次底层调用、8237.02秒，含失败；新审计没有这些计算开销。C0/ST教师历史生成token分别6400/53576，回答耗时521.69/3078.84秒，详见summary.teacher_cost；不同日期的组件耗时不能当在线延迟。输入模型和初始adapter身份引用原训练协议并写入manifest，不重复加载或哈希大型权重。

复现至新目录：

```bash
conda run -n spatialframe python scripts/audit_tool_opportunities.py --out artifacts/query_opportunity_audit_recheck
conda run -n spatialframe python -m unittest discover -s tests -v
```

重建目录不同会影响页面相对链接，页面应保持在仓库`artifacts/<目录>/`下；脚本拒绝覆盖既有目录、输入哈希改变、跨split来源、重复／缺失ID、raw解析与缓存不一致，以及历史查询或动作标签不符。冻结检查针对本次旧查询源码；未来工具应放新模块，不覆盖旧冻结实现。

独立检查从教师raw复算四格整数计数，与报告一致；真实Chromium完成40图片解码、28个可用工具叠图和表单导出检查，无页面错误。导出使用软件测试占位文字并丢弃，不计人工审核；只验证服务器本地HTTP，不代表客户端SSH已验证。检查证据见[verification.json](../artifacts/query_opportunity_audit_v1/verification.json)。初次浏览器启动缺libnspr4，复用已有浏览器依赖目录后通过，没有安装新依赖。

浏览器复验命令（同一主机）：

```bash
LD_LIBRARY_PATH=/root/.cache/spatialframe-browser-deps/root/usr/lib/x86_64-linux-gnu conda run -n spatialframe python scripts/check_query_opportunity_audit.py --out /tmp/query_audit_verification_new.json
```

最终全套`python -m unittest discover -s tests -v`：136项通过（10.908秒），包含7项新增审计测试；日志见本目录产物tests_delivery.log。

下一步：完成40图人工盲查并保留独立提交；实验2按[冻结设计](../configs/query_repair_v1_protocol.json)准备新来源校准集和独立版本工具。设计已冻结，但新数据清单、来源去重和新实现哈希未就绪，**执行锁未完成，模型实验未启动**。该依赖不阻塞本次计算审计交付。旧dev不能替代新校准集。
