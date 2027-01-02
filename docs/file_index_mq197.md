# MQ197 · 单图三维位移回归文件索引

用途　衔接[项目索引](file_index.md)。训练和复核按[复算说明](../reports/mq197_vector/README.md)进行。下列脚本和测试用于冻结实验，生成结果只保留汇总，衍生数组、模型和日志留在本机。

|路径|用途和状态|
|---|---|
|[`scripts/mq197_data.py`](../scripts/mq197_data.py)|核验历史关节及标定，重建三维位移监督。|
|[`scripts/mq197_loss.py`](../scripts/mq197_loss.py)|为拟合及合成测试构造按人聚合的多视角正规方程。|
|[`scripts/mq197_fit.py`](../scripts/mq197_fit.py)|单卡训练 13 个留人折，保存参数与留出向量。|
|[`scripts/mq197_check.py`](../scripts/mq197_check.py)|CPU 独立复核直接损失、梯度、留出预测及旧基线。|
|[`scripts/mq197_score.py`](../scripts/mq197_score.py)|以封存预测和历史距离比例对照统计主项、分层和误差。|
|[`scripts/mq197_audit.py`](../scripts/mq197_audit.py)|按另一路径复算配对转移、方向及误差分解。|
|[`scripts/mq197_plot.py`](../scripts/mq197_plot.py)|读取统计表输出双端效应图。|
|[`scripts/mq197_identity.py`](../scripts/mq197_identity.py)|事后公式核对，原始与推导正则系数的标量回归。|
|[`tests/test_mq197_loss.py`](../tests/test_mq197_loss.py)|合成正规方程、自动求导、截距及对角项测试。|
|[`tests/test_mq197_scope.py`](../tests/test_mq197_scope.py)|标定、次序、平移和留人边界测试。|
|[`tests/test_mq197.py`](../tests/test_mq197.py)|有限差分、时序、评分与个体等权测试。|
|[`tests/test_mq197_identity.py`](../tests/test_mq197_identity.py)|验证缩放等式与截距。|
|[`reports/mq197_vector/protocol.md`](../reports/mq197_vector/protocol.md)|拟合前冻结的主要假设与评价方案。|
|[`reports/mq197_vector/README.md`](../reports/mq197_vector/README.md)|结果、成本、解释、限制和复算命令。|
|[`reports/mq197_vector/support.json`](../reports/mq197_vector/support.json)|生成，标定与输入核验量。|
|[`reports/mq197_vector/work.json`](../reports/mq197_vector/work.json)|生成，52 个解的计算记录。|
|[`reports/mq197_vector/check.json`](../reports/mq197_vector/check.json)|生成，CPU 复算误差汇总。|
|[`reports/mq197_vector/results.json`](../reports/mq197_vector/results.json)|生成，按人和机位统计的配对结果。|
|[`reports/mq197_vector/diagnostic.json`](../reports/mq197_vector/diagnostic.json)|生成，世界系误差、分差和身体参照分解。|
|[`reports/mq197_vector/audit.json`](../reports/mq197_vector/audit.json)|生成，重算核对范围。|
|[`reports/mq197_vector/effects.svg`](../reports/mq197_vector/effects.svg)|生成，主结果和个体差异。|
|[`reports/mq197_vector/identity.md`](../reports/mq197_vector/identity.md)|事后等式推导及附加核验约定。|
|[`reports/mq197_vector/identity.json`](../reports/mq197_vector/identity.json)|生成，两个指定系数的复算结果。|
|[`reports/mq197_vector/next.md`](../reports/mq197_vector/next.md)|计划，真实视频定位验证与完整输入交付。|
|[`paper/human_spatial_v4/ankle_vector.md`](../paper/human_spatial_v4/ankle_vector.md)|论文材料，机制对照与限制。|
|[`docs/file_index_mq197.md`](file_index_mq197.md)|当前索引，使用入口与状态。|
