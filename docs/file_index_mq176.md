# MQ176 文件索引

2027-01-02。供接续者从[实验报告](../reports/mq176_verify/README.md)定位两款模型的动作核验实验。命令从项目根目录执行，输入清单、逐题分数和模型权重保存在本机。

| 文件 | 类型 | 用途与输入输出 |
|---|---|---|
| [scripts/mq176_views.py](../scripts/mq176_views.py) | 在用 | 提供原图渲染、三种提问、词元分差及画面到人物的侧别换算，供清单、推理与重放共用 |
| [scripts/mq176_roster.py](../scripts/mq176_roster.py) | 在用 | 核对历史 Full 和 MQ91，输出无答案请求、指纹与旧票 |
| [scripts/mq176_capture.py](../scripts/mq176_capture.py) | 在用 | 每款模型运行一次，保存词元分数、先导检查、计时及峰值显存 |
| [scripts/mq176_readout.py](../scripts/mq176_readout.py) | 在用 | 核对两次捕获，封存四项核验对照、联合读数、两项基线及成本 |
| [scripts/mq176_stats.py](../scripts/mq176_stats.py) | 在用 | 从投票、命中与关联组计算改对、误伤、检错和配对统计 |
| [scripts/mq176_score.py](../scripts/mq176_score.py) | 在用 | 接入训练白名单并保存结果与本地复核掩码 |
| [scripts/mq176_audit.py](../scripts/mq176_audit.py) | 在用 | 独立重建候选分数、图像及映射，评分前后各运行一次 |
| [scripts/mq176_plot.py](../scripts/mq176_plot.py) | 在用 | 从结果与覆盖汇总生成 SVG |
| [tests/test_mq176.py](../tests/test_mq176.py) | 测试 | 合成输入验证渲染、词元归并、符号与批次约定 |
| [tests/test_mq176_cross.py](../tests/test_mq176_cross.py) | 测试 | 合成测试交叉对照、独立重建和训练统计 |
| [reports/mq176_verify/protocol.md](../reports/mq176_verify/protocol.md) | 文档 | 事前定义两款模型的主比较及完整样本 |
| [reports/mq176_verify/contrast.md](../reports/mq176_verify/contrast.md) | 文档 | 推理期间、评分前记录的配色分解及检错对照 |
| [reports/mq176_verify/README.md](../reports/mq176_verify/README.md) | 文档 | 结果、限制和复现命令 |
| [reports/mq176_verify/coverage.json](../reports/mq176_verify/coverage.json) | 生成 | 由 readout 汇总输入、计时、换色冲突与旧票差异 |
| [reports/mq176_verify/results.json](../reports/mq176_verify/results.json) | 生成 | 由 score 汇总原分母及分部位比较 |
| [reports/mq176_verify/check.json](../reports/mq176_verify/check.json) | 生成 | 由 audit 输出独立复核统计 |
| [reports/mq176_verify/effects.svg](../reports/mq176_verify/effects.svg) | 生成 | 由 plot 绘制的配对效果和分歧图 |
| [reports/mq176_verify/next.md](../reports/mq176_verify/next.md) | 文档 | 下一次主线实验的边界、比较与成本 |
| [paper/human_spatial_v4/verify.md](../paper/human_spatial_v4/verify.md) | 文档 | 论文英文材料，限定开发期证据的含义 |
| [docs/file_index_mq176.md](../docs/file_index_mq176.md) | 文档 | 本轮公开交接文件与调用关系 |
