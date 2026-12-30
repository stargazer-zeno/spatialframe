# MQ153 · 来源核查与候选覆盖索引

用途与用法　[项目文件索引](file_index.md)的本轮补充，连接[结果及复现说明](../reports/mq153_native/README.md)与实现。原始图像、日志、逐图预测和历史缓存不随仓库发布。

- [mq153_region.py](../scripts/mq153_region.py)　启用，连接已封存动作与既有接触匹配，输出双口径计数和配对区间。
- [mq153_plot.py](../scripts/mq153_plot.py)　启用，用汇总 JSON 绘制联合命中与分组差异图。
- [mq153_catalog.py](../scripts/mq153_catalog.py)　启用，核对公开训练文件目录和限定文件头，输出列名、类别与摘要。
- [mq153_requests.py](../scripts/mq153_requests.py)　启用，按原训练索引、路由与缓存姿态封存 12 张短测请求，双手信息单独保存。
- [mq153_detect.py](../scripts/mq153_detect.py)　启用，通过单卡入口使用封存清单和本地权重，输出逐图原始检测。
- [mq153_probe.sh](../scripts/mq153_probe.sh)　启用，核对主机、卡、时间和环境，启动一次 12 张训练图检测。
- [mq153_coverage.py](../scripts/mq153_coverage.py)　启用，复核已封存检测与姿态，输出覆盖、歧义和费用，不读答案。
- [test_mq153_region.py](../tests/test_mq153_region.py)　启用，unittest 合成核验严格槽匹配、覆盖与按组重抽。
- [test_mq153_catalog.py](../tests/test_mq153_catalog.py)　启用，unittest 以合成 ZIP 头验证指定成员名、边界和不完整字段。
- [test_mq153_probe.py](../tests/test_mq153_probe.py)　启用，unittest 合成核验短语、手槽、空检、去重与多框冲突。
- [protocol.md](../reports/mq153_native/protocol.md)　归档，原生来源和标注范围诊断的预设条件。
- [probe.md](../reports/mq153_native/probe.md)　归档，独立于外部来源的训练侧短测配置与停止条件。
- [catalog.json](../reports/mq153_native/catalog.json)　生成，训练子表目录与样例字段，不能替代完整标注。
- [region.json](../reports/mq153_native/region.json)　生成，24 种决策的原始与局部返回框计数、标准子组与配对区间。
- [regions.svg](../reports/mq153_native/regions.svg)　生成，展示同一动作在不同手框下的分差和统计区间。
- [coverage.json](../reports/mq153_native/coverage.json)　生成，单卡检测短测的环境、封存摘要、候选计数与覆盖。
- [README.md](../reports/mq153_native/README.md)　启用，按问题查看结果、独立外推限制与复核命令。
