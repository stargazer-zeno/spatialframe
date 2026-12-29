# MQ148 阶段文件索引

用于定位 SpatialFrame v4 新增的论文段落、统计推导和复现材料。训练档案保留在本机。

## TASK-MQ148 · 人体空间推理方法篇与共同错误 · 2026-12-29

- [中文结论与推导](../paper/human_spatial_v4/README.md)说明训练回放的适用范围、证据来源和复现方式。[英文稿](../paper/human_spatial_v4/sections.md)供方法篇写作，含方法、已有训练比较和新事后分析。正式原题仍未评分。
- [decompose.py](../paper/human_spatial_v4/decompose.py)读取 MQ138 两份公开汇总，按唯一可行解生成[逐分支转移计数](../paper/human_spatial_v4/transitions.json)。[图 1](../paper/human_spatial_v4/overrides.svg)依总表绘制，每格一题。
- [test_mq148_shared.py](../tests/test_mq148_shared.py)通过 unittest 覆盖直方图、无解、多解、穷举转移和原档案计数。
