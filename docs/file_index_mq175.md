# MQ175 文件索引

通过[实验报告](../reports/mq175_review/README.md)核对输入、输出和执行顺序。脚本、报告、合成测试和汇总已纳入研究分支。原始逐题归档、白名单、工作量明细和运行日志留本机。图表可由公开汇总重绘。重放完整分析需已有训练封存，无需下载权重。

|文件|状态|用途|
|---|---|---|
|[scripts/mq175_policy.py](../scripts/mq175_policy.py)|使用中|预设分配、三票决定、逐模型计费与提前停止，供封存程序调用|
|[scripts/mq175_lock.py](../scripts/mq175_lock.py)|使用中|旧归档 → 无答案投票、开销和摘要|
|[scripts/mq175_stats.py](../scripts/mq175_stats.py)|使用中|由评分器调用，分组、转移、重抽和精确检验|
|[scripts/mq175_score.py](../scripts/mq175_score.py)|使用中|无答案封存和训练白名单 → 命中记录与汇总|
|[scripts/mq175_audit.py](../scripts/mq175_audit.py)|使用中|归档及可选命中记录 → 检验逐项费用、票、变化及组统计|
|[scripts/mq175_dissent.py](../scripts/mq175_dissent.py)|使用中|评分后用既有命中记录分解分歧与交叉效应|
|[scripts/mq175_plot.py](../scripts/mq175_plot.py)|使用中|汇总计数 → 可重建的 SVG 图|
|[tests/test_mq175.py](../tests/test_mq175.py)|使用中|合成三票、分配、费用和组统计测试|
|[tests/test_mq175_dissent.py](../tests/test_mq175_dissent.py)|使用中|枚举三人意见和弃答，核对改答分解|
|[reports/mq175_review/protocol.md](../reports/mq175_review/protocol.md)|冻结|本轮输入、分配、判据和预算|
|[reports/mq175_review/README.md](../reports/mq175_review/README.md)|使用中|研究结论、分层和运行命令|
|[reports/mq175_review/check.json](../reports/mq175_review/check.json)|生成|两次核验的最终复算范围|
|[reports/mq175_review/budget.json](../reports/mq175_review/budget.json)|生成|各轮图文输入、词元与图块工作量|
|[reports/mq175_review/results.json](../reports/mq175_review/results.json)|生成|41 种安排和配对推断|
|[reports/mq175_review/dissent.json](../reports/mq175_review/dissent.json)|生成|评分后分歧分解|
|[reports/mq175_review/effects.svg](../reports/mq175_review/effects.svg)|生成|主要比较和完整三票分歧|
|[reports/mq175_review/next.md](../reports/mq175_review/next.md)|计划|下一轮动作核验的设计、输入预查与适用边界|
|[paper/human_spatial_v4/review.md](../paper/human_spatial_v4/review.md)|草稿|工作论文的多数票附录|
|[docs/file_index_mq175.md](../docs/file_index_mq175.md)|使用中|逐文件清单和运行入口|
