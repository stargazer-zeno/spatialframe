# MQ101 · 公开资料能验证哪一步

本表用于从已发布的原始任务中筛选步骤监督。结合本地训练档案与 2026-12-28 查阅的论文、公开格式和仓库说明，输出证据边界和下一步准入条件。公开说明、实际取得的文件、用途许可、独立真值是四个不同条件。没有代为接受条款、下载受限原图或读取外部测试标签。

## 已有档案

|来源|可用的证据|不支持的结论|
|---|---|---|
|[MirrorQA](https://aclanthology.org/2026.acl-long.1879/) 训练侧|609 张历史开发照片、原题和身体左右终答，按既有子集核对 240 手、245 脚、124 腿。原训练清单还含其他题，本轮未评分。|没有与自动姿态独立的两个步骤标注。即使手和腿都涨分，也不能推出模型学会理解动作。|
|[MQ74](../mq74_evidence/README.md) 与 [MQ87](../mq87_crossed/README.md) 的 HICO、HAKE、Halpe 交集|4,657 条关系登记中，三批姿态档案对应 422 张不同照片。用人工解剖腕点检查自动腕序的几何一致性。MQ87 按姿态和答案格子选图。|匹配质量、人物选择和可见性会偏置结果。持物侧乘腕序所得画面位置共享标签。不能同时作为动作及身份两条独立证据。MQ60 的 242 张已用于 [MQ100 拟合](../mq100_pose/README.md)。|
|[VISOR 训练标注](https://data.bris.ac.uk/data/dataset/2v6cgv1x04ol22qp9rm9x2j6a7)|[MQ75](../mq75_targets/README.md) 记录 11,431 帧的接触关联，有 28 个参与者 ID。只能检验其定义的接触。|[MQ88](../mq88_binding/README.md) 的 40 组四问分折 18、1、21、0，原图没有完整组。轮廓及接触标签同源。无法支持完整持握、第三视角或下肢结论。|
|[MQ74 已审计的 BHOI](../mq74_evidence/README.md)|保留交互区域作为弱信息。|旧档案缺左右手框及其有效性信息，不能以交互范围充当人体侧别。|

本次检查了三个 HICO 面板之间及它们与 609 张开发照片之间的精确摘要交叉。未完成全库感知近重复、裁切版、原始摄影者或跨视频身份核查。三批 HICO 不能算三个新数据源，53 个物名不能当作 53 个独立来源组。

## 候选来源及下一步核对

|优先级与公开入口|现有依据|进入实验前还差什么|
|---|---|---|
|P0 [Hands23 读取示例](https://github.com/ddshan/hands23_data/blob/3ce279b400ad76db214f41b2d78229c0abfdf167/vis/vis_hands23.py) × [COCO-WholeBody 格式](https://github.com/jin-s13/COCO-WholeBody/blob/master/data_format.md)|前者有手框、侧别、接触和物框，后者按人物给出全身、手和有效性信息。优先对照 COCO 重叠部分。|[历史访问记录](../mq75_targets/README.md) 未确认可单独获取的官方训练清单和稳定人物键，合并包曾有证书问题。本轮未读该包。需核对[发布限制](https://openreview.net/attachment?id=6ldTxwhgtP&name=supplementary_material#page=28)、[WholeBody 条款](https://github.com/jin-s13/COCO-WholeBody)、原图和公司场景适用性。|
|P1 [RefHuman](https://github.com/bo-miao/RefHuman) 与 [ChildPlay-Hand](https://arxiv.org/abs/2409.09319)|前者可考察人物指代和姿态，后者涉及手的操作。|先核对 COCO 同源、相邻视频帧以及手框来源。由手臂或姿态推导的框不能独立评判同一类姿态推断。|
|P1 [HOI-Ref / HOI-QA](https://arxiv.org/abs/2404.09933)|有原生手、物和交互指代问题。|先查 Ego4D、EPIC 等上游许可与 VISOR 视频重合。第一人称关系可验证局部观察，但不能代替第三人称人体参考系。|
|P2 [EgoHome](https://github.com/perceptron-ai-inc/egohome_public_release#license) 与 [IMPACT v1.1](https://huggingface.co/datasets/KratosWen/IMPACT)|前者可考察第一视角行为，后者有多视角资料和[官方指标](https://github.com/Kratos-Wen/IMPACT/blob/main/docs/BENCHMARK.md)。|先查可用划分、标注粒度和许可。仅供评测的材料保持封闭。按同一次执行合并同步视角。动作分段或动作标签无法单独证明解剖侧别。|

## 下一次审计的最小交付

1. 仅登记可用的训练清单、版本、适用条款、原图来源键与像素摘要。先排除历史曝光、跨划分重复和版本不一致，登记每个排除原因的数量。缺少获准训练入口时结束该来源，保留缺口。
2. 以同图同人物为单位，隐藏侧别和终答，按手框和腕点几何做一对一匹配。匹配规则和距离阈值在看答案前固定。多人、多解、失效关键点、同类物歧义及镜像方向不清分别统计。仅匹配本身消耗的信息不能再当独立检验依据。用另一套原生关系标注确认目标，另查是否共享标注来源。
3. 在可核验训练交集上统计自然关系错误及来源组数，手、脚和腿独立登记。无下肢动作标注时只评原题终答。优先检查模型对同图不同目标的反应，并区分定位、接触与持握。若关系步骤过门槛而身份不过，仅评单步复查的价值。不能用生成题、重复帧、左右翻转或多模型重复错误补足数量。
