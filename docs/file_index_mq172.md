# MQ172 · 相机深度与人体前轴

本页索引输入、输出和使用方式。运行顺序见[研究报告](../reports/mq172_axis/README.md)。原始包、数组、逐片段结果和执行日志仅在本机存档。

|文件|用途及状态|
|---|---|
|[scripts/mq172_input.py](../scripts/mq172_input.py)|在用。读取训练白名单、原始三包及 MQ81 封存，写本机八关节数组与摘要。|
|[scripts/mq172_axes.py](../scripts/mq172_axes.py)|在用。读取新数组与摘要，单卡双精度计算同帧三机位的相机、髋肩和二维投影方向。|
|[scripts/mq172_stats.py](../scripts/mq172_stats.py)|在用。由复核脚本调用，输入方向记录，输出分组、配对、反序和片段支持。|
|[scripts/mq172_audit.py](../scripts/mq172_audit.py)|在用。读取封存，用 CPU 独立投影和行列式复算，输出汇总、核对表与本地片段表。|
|[tests/test_mq172.py](../tests/test_mq172.py)|在用。以 unittest 运行 15 项构造场景和缺失处理测试，无需原始数据。|
|[reports/mq172_axis/protocol.md](../reports/mq172_axis/protocol.md)|归档。提取新部位之前保存的假设、对照、分层与复查标准。|
|[reports/mq172_axis/README.md](../reports/mq172_axis/README.md)|在用。查阅结论、局限、各对照和复算命令。|
|[reports/mq172_axis/results.json](../reports/mq172_axis/results.json)|生成。全帧和每秒首帧的分组计数、人物支持和配对表。|
|[reports/mq172_axis/check.json](../reports/mq172_axis/check.json)|生成。独立核对结果、输入协议摘要和验证范围。|
|[reports/mq172_axis/effects.svg](../reports/mq172_axis/effects.svg)|生成。按汇总中主集正背侧和近界四组绘制的符合率。|
|[reports/mq172_axis/next.md](../reports/mq172_axis/next.md)|计划。固定训练侧候选，比较真实图像深度、二维肩线与三维参照。|
|[paper/human_spatial_v4/axis.md](../paper/human_spatial_v4/axis.md)|在用。依据统计表撰写的英文机制分析草稿。|
|[docs/file_index_mq172.md](../docs/file_index_mq172.md)|在用。本轮文件、用途和生成关系。|
