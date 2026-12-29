# MQ147 阶段文件索引

按任务检索新增脚本、测试与报告。各条说明输入、产物与当前用途，使用命令见报告。计算档案沿用本机交接记录。

## TASK-MQ147 · MirrorQA 独立评分与微小增益核验 · 2026-12-29

- [使用说明与结果](../reports/mq147_scoring/README.md)记录目前完成状态、无答案发现、可复现命令与正式入口。[评分协议](../reports/mq147_scoring/protocol.md)固定主次比较、重复题干及删组诊断。
- [mq147_receipt.py](../scripts/mq147_receipt.py)读 MQ146 冻结清单、原图与单次运行，CPU 重建六阶段交付中的提交和费用，产生无答案收据及逻辑界。
- [mq147_training.py](../scripts/mq147_training.py)读取两批训练档案和复核摘要，产出脱敏的[训练侧改答计数](../reports/mq147_scoring/training.json)。已运行，仅作机制核对。
- [mq147_score.py](../scripts/mq147_score.py)读完整正式交付、复核摘要及历史分组，按固定清单独立核对答案，输出本地统计、核查记录与摘要。仅通过合成验收，正式运行待交付。
- [test_mq147_scoring.py](../tests/test_mq147_scoring.py)通过 unittest 使用独立合成题验证微小净变化、集中度、循环、空答和封存失败。
