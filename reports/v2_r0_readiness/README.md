# FrameGuard R0 · 五折与独立机器共识封存

用途与使用方式：读取本目录的冻结索引、题级清单和核验结果。输入为上游官方划分、模型与适配器清单、P5 原始候选及两家机器回执，输出见 [seal.json](seal.json) 和 [独立复算](independent_recount.json)。

## 结果

|集合|总数|human2|animal4|animal2|source_group|
|---|---:|---:|---:|---:|---:|
|[Body](p5_cross_consensus_body.json)|174|107|35|32|143|
|[Screen](p5_cross_consensus_screen.json)|283|166|78|39|228|
|[同图完整配对](p5_cross_consensus_pairs.json)|121|75|23|23|104|

121 对中同侧 73 对、异侧 48 对。四选身体题先按完整肢体选项判定跨模型一致，再取解剖侧与画面侧比较。母集为原始冻结的 400 张图、800 道题。每帧以原始选项解码 Kimi 的明确字母，和 GPT 的合法语义选项完全相等才保留；问号、无效回执和分歧不入集。独立复算直接读取各帧 GPT 原始回执，与使用私有汇总预标注的生成器逐题交叉核验。所有标签保留机器来源、人工核查空值和证据未验证标记。

|[训练折](train_5fold.json)|题数|human2|animal4|animal2|
|---|---:|---:|---:|---:|
|0|450|252|135|63|
|1|450|252|135|63|
|2|449|252|134|63|
|3|449|252|135|62|
|4|449|252|135|62|

2,247 题共 2,246 个来源簇。固定种子 20260920。五折和官方 556 dev、1,107 test 的 21 组两两比较中，ID、图像 SHA-256、来源簇的交集均为零。400 张候选图的下载源与规范化图像 SHA-256 对历史 5,853 图交集为零，原图/镜像感知指纹在汉明距离 8 以内也无匹配。

## 复核与存储

从 v2 工作树根目录执行。setup 用于首次建档，已有紧凑封存时停止；recount 可读取原始资料重新核验已发布的两个副本。

```sh
conda run -n spatialframe python scripts/v2_r0_setup.py
conda run -n spatialframe python scripts/v2_r0_recount.py
conda run -n spatialframe python -m unittest discover -s tests -v
```

[协议](protocol.json) 记录输入路径、算法和脚本 SHA-256。[资产记录](R0_readiness.json) 保存六套适配器配置及权重哈希。Qwen 分片沿用封存清单 SHA-256 并核对现场字节数；配置、适配器、DINO 和 RTMW 权重实际读取校验。完整输入与原始回执由 NAS 保存，紧凑清单随 Git 分支交接。运行副本为 `artifacts/runs/v2_r0_20261213T062512Z_pengxingchen-91/`。复算绑定的封存 SHA-256 为 `65d88345b502ed724d2774f4d80fc1efb71cdc0c313a5bb3b773ba59c17c188a`。

定位旧资产时，目录检查预览过历史复核队列的短片段。生成器与复算器均从全部 400 张冻结草案重建，不导入旧队列或联合标签。旧 Kimi 回执的历史指纹是跨生产方的聚合哈希，所以资产核验流式哈希整个旧包；共识判定只解码 GPT-4.1 与 Kimi-K2.5 两方的回执。此次没有运行评测、调参或外部 API 调用。

## 全量测试

[首次全测日志](unittest.log) 记录 567 项，561 项通过，6 项因 NAS/CIFS 临时目录语义报错，0 跳过。5 项为 readiness 夹具创建目录符号链接失败，1 项为同一锁的第二次非阻塞获取在 CIFS 上返回 EACCES。3 项 R0 专项均通过。全绿验收待完成。
