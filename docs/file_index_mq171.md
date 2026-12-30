# MQ171 · 同视角膝踝和中点次序

本页按相对路径列出本轮研究产物。操作步骤见[主报告](../reports/mq171_segment/README.md)。复算需要 MQ81 封存的训练归档。原始包、逐视图数组、逐片段结果与运行日志只保存在本地。

|文件|用途和状态|
|---|---|
|[scripts/mq171_segment.py](../scripts/mq171_segment.py)|在用。读取 MQ81 训练封存，计算膝、踝和两个中点的深度次序，生成汇总与本地逐视图记录。|
|[scripts/mq171_check.py](../scripts/mq171_check.py)|在用。用齐次投影和射线交点复算，按机位、人和片段核验封存结果。|
|[tests/test_mq171.py](../tests/test_mq171.py)|在用。用 unittest 运行 14 项合成数据测试，核对阈值、投影、计数与缺失。|
|[reports/mq171_segment/protocol.md](../reports/mq171_segment/protocol.md)|归档。提取次序前登记比较、输入限制和复核标准。|
|[reports/mq171_segment/README.md](../reports/mq171_segment/README.md)|在用。查看结果、边界、运行命令和复现条件。|
|[reports/mq171_segment/results.json](../reports/mq171_segment/results.json)|生成。CPU 汇总全帧和每秒第一帧的分母、反序和分组支持。|
|[reports/mq171_segment/check.json](../reports/mq171_segment/check.json)|生成。单卡复算报告偏差及统计核验情况。|
|[reports/mq171_segment/effects.svg](../reports/mq171_segment/effects.svg)|生成。根据汇总绘制不同深度差条件下的反序比较。|
|[reports/mq171_segment/next.md](../reports/mq171_segment/next.md)|在用。查询公开原题的核验限制和固定取点下的参照轴诊断建议。|
|[paper/human_spatial_v4/segment.md](../paper/human_spatial_v4/segment.md)|在用。英文论文附录，根据训练几何结果说明取点影响。|
|[docs/file_index_mq171.md](../docs/file_index_mq171.md)|在用。按路径查找本阶段产物及用途。|
