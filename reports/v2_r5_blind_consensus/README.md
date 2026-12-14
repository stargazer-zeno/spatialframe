# R5 双规模独立盲测交接

用途：从共享 NAS 的正式公开清单启动 R5，核对资源、盲封存和完整分母。当前状态为 `ready_blocked_on_gpu`。

## 已完成的 CPU 工作

公开输入清单 `artifacts/runs/v2_r5_20261214T142336Z_pengxingchen-91/public_manifest.json` 的 SHA-256 为 `188e8398bee1c9b8d43d2d6ce1cbe424459aa865b5ff103c3e65a2985e2ca303`。以 R0 公开草稿及 R1 的缺失成员 ID 投影确定并集。只向模型传入单题文本、选项及对应像素或冻结证据。400 张候选图与 5,853 个历史图像指纹交集为零。

| 工作范围 | 图像 | 题目 |
|---|---:|---:|
| 候选原图前向范围 | 400 | 800 |
| 已有 P5-312 原图前向 | 312 | 624 |
| 待补 Base 和三种子 SFT 原图前向，每个规模 | 88 | 176 |
| 两套评测并集，本地观察、标记读出及 4B R3 | 378 | 710 |
| 其中新增的评测成员 | 66 | 86 |
| Hybrid 历史覆盖，含待跑 4B Hybrid 双流读出 | 312 | 624 |

共识集待计分 174 Body、283 Screen、121 对，其中 73 同侧、48 异侧；历史云端同题对照覆盖 143、228、101。P5-312 两个题型及配对分母均为 312。公开观察和标记读出按题生成，同一图上的两个问题独立处理。无候选通过 R2 阈值时复用原图 logits。预算统计以题为单位，成对准确率须两题同时正确。

已按训练回执核验 R3 的三份适配器和配置，实际目录为 `artifacts/runs/v2_r3_20261213T175950Z_pengxingchen-91/{seed}/{seed}/adapter_model.safetensors`。两规模三种子的历史循环读出均已逐题核对。第一次准备生成的候选盘点保留在 `artifacts/runs/v2_r5_20261214T141848Z_pengxingchen-91`；下次运行使用上面的正式清单。

Screen 的 Local R3 与 Local CE/RL 候选按原图宽度投影。中心位于 0.48 和 0.52 时分别归左和右，中间区间不给侧向。原始观察保存身体标签、画面侧向及图像尺寸。硬基线沿用冻结的 R2 选项规则。本次前向 worker SHA-256 为 `e714750d91df3dc11442ddc0995782fe8387626d71ca52c4017919bff91da895`。

## 资源与续跑

91 的 4 张 3090、188 的 3 张 3090、93 的 8 张 4090 均繁忙。逐卡 UUID、显存、采样时刻见 [readiness.json](readiness.json)。本次全套 unittest 共 603 项通过。UTC 15:28 单次复检后提交 GPU 作业 0 个，新增前向、云端请求均为 0。GPU 阶段、盲封存、开封和独立复算均待执行。

从项目根目录运行以下命令。入口检查空闲卡，提交 gpuq 单卡离线作业，若提交后仍排队则在 60 秒时撤回本次提交。输出作业 ID 可用 `gpuq jobs` 跟踪。

```bash
TMPDIR=/tmp PYTHONPATH=src:scripts conda run -n spatialframe python scripts/v2_r5_collect_and_forward.py dispatch artifacts/runs/v2_r5_20261214T142336Z_pengxingchen-91
```

作业在同一分配内执行 forward、seal、evaluate、recount。验收时核对运行目录的 `blind/seal.json`、本报告目录的同版封存、完整三张结果表及独立复算回执。输入与统计协议见 [protocol.json](protocol.json)，测试记录见 [unittest.log](unittest.log)。机器标签保留 `evidence_verified=false`、`human_review=null`。
