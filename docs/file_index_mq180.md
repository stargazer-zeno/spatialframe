# MQ180 · 相机远近和人体前后

2027-01-02。从[实验报告](../reports/mq180_frames/README.md)阅读结果与复现流程。本机保留逐帧特征、每折系数、预测、训练骨架和全部执行日志。以下为公开文件。

|文件|用途|
|---|---|
|[scripts/mq180_data.py](../scripts/mq180_data.py)|冻结 ASPset-510 训练侧投影、标定及配对输入|
|[scripts/mq180_fit.py](../scripts/mq180_fit.py)|单卡双精度按人留出拟合，保存系数与连续预测|
|[scripts/mq180_check.py](../scripts/mq180_check.py)|使用原始坐标乘积和成对距离在 CPU 重算每一折|
|[scripts/mq180_stats.py](../scripts/mq180_stats.py)|逐端判断及按人的主比较、子组与对照|
|[scripts/mq180_audit.py](../scripts/mq180_audit.py)|从几何投影和原始预测重建所有方法计数及检验|
|[scripts/mq180_plot.py](../scripts/mq180_plot.py)|从公开结果重画比较图|
|[tests/test_mq180.py](../tests/test_mq180.py)|合成坐标、身份隔离、错配和求解测试|
|[tests/test_mq180_stats.py](../tests/test_mq180_stats.py)|恒定、复制、反号、交换机位、分母与统计测试|
|[reports/mq180_frames/protocol.md](../reports/mq180_frames/protocol.md)|拟合前登记的主比较与约束|
|[reports/mq180_frames/README.md](../reports/mq180_frames/README.md)|本轮判断、分析与复算方法|
|[reports/mq180_frames/support.json](../reports/mq180_frames/support.json)|投影有效性和姿态支持|
|[reports/mq180_frames/results.json](../reports/mq180_frames/results.json)|所有对照、组别、人员与检验结果|
|[reports/mq180_frames/recount.json](../reports/mq180_frames/recount.json)|CPU 对系数与连续值的核对摘要|
|[reports/mq180_frames/check.json](../reports/mq180_frames/check.json)|几何与分组计数复核摘要|
|[reports/mq180_frames/effects.svg](../reports/mq180_frames/effects.svg)|主条件的参照分解和逐人差异图|
|[reports/mq180_frames/next.md](../reports/mq180_frames/next.md)|下一阶段的冻结迁移方案与姿态预查|
|[paper/human_spatial_v4/frames.md](../paper/human_spatial_v4/frames.md)|论文英文实验说明|
|[docs/file_index_mq180.md](../docs/file_index_mq180.md)|本页|
