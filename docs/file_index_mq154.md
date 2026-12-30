# MQ154 文件索引

按用途定位本轮代码和汇总。执行顺序及前置档案见[报告](../reports/mq154_identity/README.md)。代码为现用诊断，统计为封存的训练侧结果。敏感输入、原图、模型和逐样本输出均不分发。

|路径|用途、输入与输出|
|---|---|
|[scripts/mq154_pairs.py](../scripts/mq154_pairs.py)|读取固定训练标注、MQ38 单手代理和镜像目录，筛选同名首对并分开保存查询与答案。|
|[scripts/mq154_images.py](../scripts/mq154_images.py)|核验选中训练 JPEG，按需补齐同版缺图，对照 MQ90 记录并生成无框请求。|
|[scripts/mq154_detect.py](../scripts/mq154_detect.py)|按给定输入、图片及权重进行人物和物名检测，保存未评分预测。|
|[scripts/mq154_probe.sh](../scripts/mq154_probe.sh)|检查目标机、时间和单卡空闲情况，调用检测程序。|
|[scripts/mq154_assign.py](../scripts/mq154_assign.py)|由评分程序调用，按候选几何计算独立、横序及联合分配。|
|[scripts/mq154_score.py](../scripts/mq154_score.py)|先写出所有分配，再读取参考并输出配对成败、单项统计及区间。|
|[scripts/mq154_gaps.py](../scripts/mq154_gaps.py)|复查训练参考、模型返回和评分档案，输出人和物候选的可达性缺口。|
|[scripts/mq154_schema.py](../scripts/mq154_schema.py)|严格核对 ENIGMA-51 转换训练表前缀，保存类别和可读字段。|
|[tests/test_mq154_identity.py](../tests/test_mq154_identity.py)|离线合成输入覆盖人物对齐、并列、缺框、重复、参考对应和训练首部边界。|
|[reports/mq154_identity/protocol.md](../reports/mq154_identity/protocol.md)|检测前固定训练取样、候选、分配与判据。|
|[reports/mq154_identity/summary.json](../reports/mq154_identity/summary.json)|评分程序生成。保留各组完整分母、逐类结果、耗时、版本与核验统计。|
|[reports/mq154_identity/gaps.json](../reports/mq154_identity/gaps.json)|候选审查程序生成。记录失败交集与筛选环节的上限。|
|[reports/mq154_identity/prefix.json](../reports/mq154_identity/prefix.json)|固定 32 KiB 前缀一次成功读取的摘要和可见字段。未读到的部分记为 null。|
|[reports/mq154_identity/README.md](../reports/mq154_identity/README.md)|汇总证据、局限、后续条件和复现命令，包含事后候选上限复算。|
|[docs/file_index_mq154.md](../docs/file_index_mq154.md)|本轮公开路径索引。大文件及未脱敏内容保留在各自的本地档案。|
