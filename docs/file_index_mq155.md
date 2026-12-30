# MQ155 文件索引

用途为定位选人对照的现用脚本与已封存统计。先读[报告](../reports/mq155_actors/README.md)，再按原始输入条件重放。未分发原始数据、检测框、逐样本预测或图片。

|文件|用途与输入输出|
|---|---|
|[scripts/mq155_choose.py](../scripts/mq155_choose.py)|读取 MQ154 无参考请求和原检测，按五种方法选人、三种策略分配，保存盲选决定。|
|[scripts/mq155_eval.py](../scripts/mq155_eval.py)|供评分程序调用。执行独立单人归属、全对匹配、枚举上限和按图配对重抽。|
|[scripts/mq155_score.py](../scripts/mq155_score.py)|核验选择收据，读取训练参考、代理和旧结果，生成逐组统计和私有明细。|
|[scripts/mq155_verify.py](../scripts/mq155_verify.py)|以标准库从同一批封存检测复算三种主要选人规则、逐人成败及稀疏配对的精确检验。|
|[scripts/mq155_plot.py](../scripts/mq155_plot.py)|将主汇总转换为两张并列横向条形图，分别显示双对和边际命中。|
|[tests/test_mq155_actors.py](../tests/test_mq155_actors.py)|以合成框测试选人、反射、平手、缺失、可达性、单人计分、复核和绘图。|
|[reports/mq155_actors/protocol.md](../reports/mq155_actors/protocol.md)|只读训练诊断的事前方案、主比较和停止条件。|
|[reports/mq155_actors/summary.json](../reports/mq155_actors/summary.json)|评分程序生成。包含预定各组、费用相同的对照、逐类结果和区间。|
|[reports/mq155_actors/verify.json](../reports/mq155_actors/verify.json)|第二套算法对主对照的复算结果和事后精确检验。|
|[reports/mq155_actors/results.svg](../reports/mq155_actors/results.svg)|图表程序由 summary.json 生成的结果图。|
|[reports/mq155_actors/README.md](../reports/mq155_actors/README.md)|研究结论、局限、外部来源、命令及复现说明。|
|[docs/file_index_mq155.md](../docs/file_index_mq155.md)|本轮公开文件索引，逐样本和未脱敏内容保留在私有档案。|
