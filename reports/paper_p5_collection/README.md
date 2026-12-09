# P5 独立盲测候选集与第三方 API 预标注

本报告供研究负责人和独立评价保管人交接使用，两位标注员各自领取离线盲标包。已冻结 **400 张照片、400 道英文身体参考系原题**，每题另配一道询问同一目标在画面中位置的问题。正式纳入数、人工一致率、模型终评准确率均须等独立盲标、来源核验和抽检完成。采集阶段已收到 0 份真实人工提交，已签发 0 道正式题。[采集统计](metrics.json) · [独立复算](independent_recount.json)

## 候选集与选题

照片取自 Wikimedia Commons 220 张、iNaturalist 180 张。从 97 份检索回执得到 4,924 个逐图来源记录。排除与历史资料存在来源冲突的 35 条元数据后，按预定的题型、来源组和种子顺序抽取 1,450 张，成功下载 1,450 张。对原图和镜像进行近重复连通分量排除后，1,369 张进入出题队列。作者只看照片和指定题型。有可唯一描述的目标即可出题，拒绝和不确定记录都保留。先按每类首次合格顺序冻结题目，再分别调用 API 回答身体题和画面题。[来源与出题协议](protocol.json)

| 题型 | 尝试出题 | 无唯一目标 | 其他未入选 | 冻结原题 | 机器标为清晰的身体题 | 机器标为清晰的画面题 |
|---|---:|---:|---:|---:|---:|---:|
| 人体四肢二选 | 358 | 138 | 0 | 220 | 216 | 219 |
| 动物四肢四选 | 168 | 44 | 4 | 120 | 117 | 120 |
| 动物双侧部位二选 | 66 | 6 | 0 | 60 | 57 | 59 |

共对 592 张照片尝试出题。188 张未找到唯一目标，另有 4 张动物四选照片在相同输入下连续三次得到 HTTP 404，保留为请求未获响应。按冻结顺序继续取候选，达到三个预定配额。

正文中的一道原题对应一张照片。画面题用于同目标参考系诊断，正式身体题分母单独计算。模型标为两个参考系均清晰的有 389 对，至少一个参考系需要复核的有 11 对。机器在身体题、画面题上分别返回 unknown 1、1 次。这些状态未参与选题或删除，人工标注员在各自的任务包中看不到机器答案。出题与预标注共用同一模型，可能共享视觉或表述偏差。独立正确性由真人盲标与裁决核定。全部题干均由第三方模型依据照片新写。拍摄者、原始图号和许可逐图保存在来源记录中。开放图源和题型配额限定了本批的抽样范围。[各题型清晰度分布](metrics.json) · [逐图署名和许可](../../artifacts/runs/p5_collection_20261209T005550Z_pengxingchen-91/review_packets/attribution.csv)

## 来源独立性与模型冻结

- 采集窗口为 2026-04-23 至 2026-12-07，依据原始拍摄或观察日期。逐图记录采用 CC BY、CC BY-SA 或 CC0。导出研究用照片时应用 EXIF 朝向，转为 RGB，限制长边至 1,024 像素，去除元数据并保留原始链接、变换说明和指纹。[Wikimedia Commons 复用说明](https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia) · [iNaturalist 开放照片档案](https://registry.opendata.aws/inaturalist-open-data/)
- 与历史冻结 train 2,247、dev 556、test 1,107 及早期开发资产合计 **5,853 个唯一图像指纹**比对。检查下载字节与规范化图像的 SHA-256，以及原图和水平镜像的 64 位 dHash。汉明距离 ≤8 时建立近重复连接，连到历史图的整个新图分量退出。独立复算对所有入选图重新解码，与全历史及其他入选图交叉检查，命中 0 张。[独立复算](independent_recount.json) · [历史指纹清单](../../artifacts/runs/p5_collection_20261209T005550Z_pengxingchen-91/history.json)
- 当前有 304 个**暂定来源组**，已知来源 ID 和暂定组与历史重合 0 个。入选动物照片中有 180 个带观察 ID 的来源记录，Commons 有 93 张带具名活动分类，0 张触发已知历史活动匹配。旧资料中部分上游身份缺失，同一活动也可能由多位摄影者记录。保管人须核实拍摄活动、系列和历史重合，冻结实际来源组后才可声称事件独立。[逐图来源核验表](../../artifacts/runs/p5_collection_20261209T005550Z_pengxingchen-91/review_packets/provenance_review.csv) · [活动分类原始证据封存](../../artifacts/runs/p5_collection_20261209T005550Z_pengxingchen-91/event_seal.json)
- 已绑定 49 项方法资产，包括 4B/9B 模型与适配器、几何工具和冻结的 P3a 路由。4B 的 Balanced/High 工作点 λ 为 0.090/0.010，9B 为 0.085/0.000。正式结果使用已核实来源组的配对自助法，种子 20260920、2,000 次。按历史 dev 离散度外推，400 个独立组时 4B/9B 几何增益的预计 95% 半宽约为 4.09/4.00 个百分点。事件聚类和审核淘汰会改变实际精度。[冻结方法与终评口径](protocol.json)

## API 用量

正式预标注一次只发送一张去除元数据的照片、一条当前问题及其选项，身体和画面两个请求使用各自独立的上下文。三张冒烟照片在候选集之外。下表的用量取自逐请求回执。

| 环节 | 请求尝试 | HTTP 成功 | 输入 token | 输出 token | 总 token |
|---|---:|---:|---:|---:|---:|
| 技术冒烟 | 12 | 12 | 11,531 | 526 | 12,057 |
| 正式出题 | 605 | 588 | 614,442 | 21,821 | 636,263 |
| 身体参考系预标注 | 408 | 396 | 359,534 | 17,337 | 376,871 |
| 画面参考系预标注 | 402 | 400 | 362,534 | 16,763 | 379,297 |
| 合计 | 1,427 | 1,396 | 1,348,041 | 56,447 | 1,404,488 |

所有视觉请求均指定 `gpt-4.1`。成功回执中 1,148 份带版本名 `gpt-4.1-2025-04-14`，248 份仅回传别名 `gpt-4.1`，两种返回均已原样保存。1,427 次尝试中有 31 次 HTTP 404。400 道身体题收到 396 份结构化响应，另 4 道在三次相同请求后保留为缺失。400 道画面题全部收到结构化响应。796 份响应中有 794 份给出选项，2 份明确返回 unknown。原始 HTTP 失败和最终缺失记录分别计数。

本批未取得可按请求独立核验的实际账单金额。采集和预标注使用 CPU，GPU 用时 0 小时。预注册的强直答对照为 Gemini-3.8-flash，本批正式对照请求为 0。[分阶段资源明细](metrics.json)

## 人工交接与一次性终评

1. 两位标注员各自只接收自己的压缩包。解压后用浏览器打开 `review.html`，每人有 800 个独立呈现的单题。双方顺序及题目 ID 独立随机化。遇到目标不唯一、遮挡或题意不清时可选“无法判定”并记录原因。表单可本地续填或导出进度，最终分别导出 `P5-A-submission.json` 和 `P5-B-submission.json` 交回。[标注包 A](../../artifacts/runs/p5_collection_20261209T005550Z_pengxingchen-91/review_packets/review_A.zip) · [标注包 B](../../artifacts/runs/p5_collection_20261209T005550Z_pengxingchen-91/review_packets/review_B.zip)
2. 独立保管人填写来源核验表的实际活动、核实后的来源组、历史重合判断、依据和审核人。比较两份返回，将分歧或无法判定的题交给人工裁决。另按冻结种子 20261005 对每连续 20 张抽 1 张，本批首轮 20 张，发现显著错误扩审整组。最终只签发两个参考系均可回答的同目标题对。正式身体原题应有 300–500 道。[来源核验表](../../artifacts/runs/p5_collection_20261209T005550Z_pengxingchen-91/review_packets/provenance_review.csv) · [冻结抽检清单](../../artifacts/runs/p5_collection_20261209T005550Z_pengxingchen-91/review_packets/spotcheck_plan.json)
3. `paper_p5_packet.py RUN compare A.json B.json DEST` 产生逐题裁决清单。`paper_p5_release.py RUN A.json B.json provenance.csv decisions.jsonl spotchecks.jsonl DEST` 校验两位审核人、逐项裁决、来源与抽检，再分别输出公开题目清单和保管人持有的金标。裁决记录使用 `key, frame, reviewer, basis, choice`，抽检记录使用 `key, reviewer_id, significant_error, resolved`。[人工返回比较入口](../../scripts/paper_p5_packet.py) · [保管人签发入口](../../scripts/paper_p5_release.py)
4. 保管人签发公开清单 SHA-256 后，`paper_p5_final_api.py RUN PUBLIC_DIR ISSUED_SHA256 check` 可用 CPU 离线验清单和全量照片，`api` 模式才使用冻结强模型发起各循环排列直答。4B/9B 全分支和路由按预注册配置在最终清单上盲跑。各分支预测全部封存后，由保管人一次开封计分。[终评输入校验与强 API 入口](../../scripts/paper_p5_final_api.py)

## 核验与存放

独立复算验证真实 API 回执、逐图授权、题目纳入顺序、照片与两份 ZIP 的哈希、压缩包目录和题目字段。已通过 13 项专项测试，完整 unittest 551 项通过，0 失败、0 跳过。主机为 `pengxingchen-91`，采集源码 `3ffdaf92`，生产调度和完整原始回执保存在 [NAS 运行目录](../../artifacts/runs/p5_collection_20261209T005550Z_pengxingchen-91/)。Git 保留方法、指标、审计和汇总。公开标注包与机器回执按存储策略保存在共享 NAS。[审计与包指纹](audit.json) · [独立复算](independent_recount.json) · [测试日志](unittest.log)

| 交接文件 | 大小或条数 | SHA-256 |
|---|---:|---|
| 标注包 A | 133.4 MiB | `3e544a3ce4e63532da63fe6883ee5527227a91118168efe8798cf701e6efa882` |
| 标注包 B | 133.4 MiB | `bf3a50ac5dc97f077167bd8d49709ff753a28e6c43e93624552768544a584a38` |
| 保管人用候选机器标注 | 400 张照片 | `17d52f3e1ede77ebb5e12f733515c308eb64c3ff3c996f7a50fcc19f0a3bb61a` |
| 候选题目封存回执 | 400 张照片 | `f1078b51ad279989cea5d9076c533374619e65d2dd4548b3335f3d0c50b17145` |

机器预标注文件为 NAS 运行目录下的 `machine_private/preannotations.jsonl.gz`，其中 gold 与 human_review 均为空。保管人可查看[机器候选标注](../../artifacts/runs/p5_collection_20261209T005550Z_pengxingchen-91/machine_private/preannotations.jsonl.gz)。给两位标注员分发各自的 A、B 任务包。独立人工提交、最终来源组、正式模型盲预测和评分均待完成。
