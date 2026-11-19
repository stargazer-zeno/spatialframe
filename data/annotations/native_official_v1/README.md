# 官方原题实验冻结清单 v1

用途：原图基线、原题 SFT、选择性工具及回答 RL 共用的数据和评分协议。以本目录 manifest.json 核对输入和输出哈希；图片在 NAS，未复制或重标。

|用途|人物二选一|动物二选一|动物四选一|全部|
|---|---:|---:|---:|---:|
|训练|365|223|565|1153|
|选型|363|53|140|556|
|测试|725|104|278|1107|

本地发布 train 的 2639 张中，924 张不在官方 train，9 张属于跨官方划分组，553 张只有人物配对标注，剩余 1153 张逐条核对官方题干、选项和图像 SHA。合并官方去重组、库存近重复组件、相同内容/像素及历史保护名单后，训练无新增剔除；官方 val 有 6 张与 test 同源（初筛仅发现 4 张），不用于选型。test 不删题。所有保留图片逐文件核对 SHA 并成功解码。历史项目开发暴露依然存在。

读取各 split 的 inputs 和 gold，以 id 关联；模型只见图像像素、question、options，不暴露文件名、来源或审核信息。训练用官方 answer。sources 中的 reviewed_answer 可与官方表逐项比较：两者不同共 389/1153（人物 73、动物二选一 33、动物四选一 283）；这不是标错率，不据此剔除训练题。excluded 记排除原因。工具不读取来源或监督表；失败时仍须提交原图回答。

在任务 checkout 使用 spatialframe 环境：`python scripts/annotation/native_official.py freeze 新目录` 重建；`python scripts/annotation/native_official.py score 数据目录/test_gold.jsonl 预测.jsonl` 评分，每行包含 id、shift（原顺序为 0）、prediction（当前选项字母）。循环测试追加 --circular，按 rotated(options, shift) 为每个偏移独立推理，不能从单次预测换算；每题全部换序正确才得分。无效字母计错，漏报、重复、多余预测报错，不产生正式成绩。工具失败不改变分母。

本阶段为 CPU 数据验收，未训练、未产生模型预测。人工构造的三题覆盖三类接口：与官方 metrics.py 和 metrics_circular.py 的原始判分函数核对，原顺序 3/3、循环 2/3；另核验清单哈希、来源隔离及输入与监督对齐。完整 unittest：466 项通过。
