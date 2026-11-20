# 官方 train 全覆盖原题复标

用途：对 3880 道官方 train 原题分别记录标注处置和实验准入；不修改 v3 的训练、验证、测试清单。coverage.jsonl 为逐题路由，manifest 绑定官方输入和补标队列。1153 道已审核原题复用，446 道由既有 controller 处理。补标队列 2281 道，其中 553 道过去仅有配对标注、1728 道原来因划分或同源关系不在 v3；均按原图原题盲标、独立复核及必要的一次分歧裁定。

后台任务 sf-native-original-full-review 在 artifacts/runs/20261119T082855Z_pengxingchen-91_native_full_review/ 写 handoff.json；等待前一 controller 解锁并检查成功状态后进入四并发，不抢并发配额。第一次启动因当前 Python 不支持 pidfd_open 退出，未发 API 请求；保留 controller.log，改用已有文件锁并核对第二次启动。原队列被中断时后续不自动刷请求，先恢复前一队列。补批回执和逐题结果在本 run/items。断线不影响服务器 tmux；不抵御服务器重启或 API 停服。

在任务 checkout 的 spatialframe 环境中设置 PYTHONPATH=src，运行 scripts/annotation/relabel_official_all.py report 本目录 --run 上述运行目录 可刷新 outcomes.jsonl 和 outcome_counts.json；follow 用相同参数续跑。机器一致为暂定通过，最终视觉验收仍依既有抽查流程；unresolved_after_review 为语义未解决，technical_error_pending、pending 均不能作为质量拒收。不得将标注通过数量直接当作可用于无泄漏终评的训练数，来源隔离另行记录；不训练模型。

## 最后一轮复标及分组验收

上一轮两批均正式结束：1153 条已有原题审核，1474 条初步一致，1196 条未解决，57 条技术错误。新任务 sf-native-last-review 对后两组共 1253 条做一次全新的像素坐标标注和独立语义核验，训练合格 466 条优先。旧记录不覆盖。真实服务器运行目录：artifacts/runs/20261120T021339Z_pengxingchen-91_native_last_review。配置绑定代码、输入、模型；API 只读取原图和原题选项。两路一致及结构有效为暂定通过，不当作人工证据。

随后把恢复题与上一轮暂定通过题合并，分人物/动物按冻结顺序每 20 题抽 1 题（含尾组，seed 20260920），API 同时检查原题答案及实际标注叠图；不通过则扩查整组。验收图是对标注的质检，不是可用于推理的独立工具观察。最终 dispositions.jsonl 保留全 3880 题处置，技术异常不会伪装成质量拒收。train_inputs.jsonl / train_gold.jsonl 为验收通过与 v3 训练资格的交集（使用官方金标），不是全部已复标题；另保留 2152 条无需几何审核的官方 SFT 清单。逐题机器来源、模型回执、运行成本与独立判断分别见 run/items 和 decisions。status.json 为进程阶段，最终 summary.json 需要核对后才可报告；未启动训练。

恢复入口：任务 checkout、spatialframe 环境、PYTHONPATH=src，运行 scripts/annotation/native_last_review.py 同一运行目录。先核验进程已退出及 protocol 一致。鉴权/技术失败保留实际状态，不无限追加语义轮次。
