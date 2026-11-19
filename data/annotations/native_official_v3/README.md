# 官方训练池与原题视觉复标 v3

用途：不再要求训练图必须进入旧版项目标注发布集。从官方 train 出发保留每个可用来源的一道原题，并对新增题另行做辅助视觉标注。本目录是原题 SFT 训练资产，不是机器复核通过清单。

官方 train 3880 题全量处置：v2 已有 1706；新增 446；与官方验证或测试同组 56；受历史隔离规则保护 1656（含历史非训练划分、库存禁止训练及审计排除组，并不表示全都曾参与模型评测）；相同来源的剩余题 16。见 official_train_ledger.jsonl。最终 2152 题（人物 1252、动物二选一 245、动物四选一 655）。验证 556、测试 1107 与 v2 字节一致。所有新增图片已检查 SHA 和解码。inputs 只供取图、原题与原选项，使用独立 gold 的官方答案；新增项标为 official_gold_only，不能当作正式几何标签。

446 条复标队列不含答案。复用项目的原图盲初标、独立复核和最多一次分歧裁定，记录定位与语义答案；一致仅为 provisional，仍不等于人工真值，通过前不能充作工具观察。图像本身有歧义时保留 unresolved，不改官方 SFT 金标。合并入视觉辅助资产前按原抽查规则复核。raw、API 回执与中间记录按题原子写入 NAS；密钥不进入清单。

运行目录：artifacts/runs/20261119T082415Z_pengxingchen-91_native_original_relabel_v3/，tmux：sf-native-original-relabel-v3。读取 status.json 或 items/*/annotation.json 看实际处置，controller.log 看退出原因。保持同一运行目录、输入与配置身份后可用 spatialframe 环境执行 PYTHONPATH=src python scripts/annotation/extend_official_pool.py relabel data/annotations/native_official_v3 --run 原运行目录。不要在运行中重复启动。全库准备命令同入口 prepare 新目录。未运行模型训练或终评。
