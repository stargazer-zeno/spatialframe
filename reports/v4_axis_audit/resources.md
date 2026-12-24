# SpatialFrame v4 无 NAS 资源与路径清单

用途与读法。以交接提交 `26ce8f1` 为基准，从仓库根目录按任务查表。离线分析只需前两行。其余行给出按需恢复输入的方法。本轮仅补齐 CPU 测试依赖和两份固定源码，未下载模型权重或数据集，未重训或运行模型。修订号均为便于查找的前缀，实际取用时以链接清单中的完整版本及文件摘要为准。

## 任务需要哪些输入

| 任务 | 已有证据与恢复条件 |
|---|---|
| 复核交接 | [Git 清单](../v4_github/data/manifest.json)列出 24 个载荷的摘要，连同清单共 25 个文件。标准库核对解压后的摘要、分组及选项轮换。六个集合的 19,540 题和 41,208 个计划条目描述工作量，回执只证明提交。 |
| 分析左右和前后 | 在 `reports/v4_github/data/` 按题目 ID 对齐 `groups.json.gz`、`s2_geometry.json.gz` 与 [S3h 预测](../v4_s3h_spatial/matched/predictions.json.gz)。可重放 915 题的四种决策及后验。687 道匹配真实图题缺少完整原图与逐题金标，只报告分歧和几何统计。 |
| 重建数据 | [S0 协议](../v3_s0_readiness/protocol.json)固定 3DSRBench 真实集 `5c90e422`、HSSD `d5f83671`、COMFORT 原版 `b1e5bcc4`、CV-Bench `bc284db5` 和 BLINK `a3666eb2`。按许可和所需子集获取，依 [S0 生成器](../../scripts/v3_s0_setup.py)核对图像、来源组、公开题目和隔离金标。Git 含 [MirrorQA 去重图文](../../data/mirrorqa_dedup_v1/)，仍须核对冻结切分、标注清单与训练重叠排除项。COMFORT 扩展分发包尚待确认。重建时依据源图像像素去重，保留同源问题间的分组关系，不凭题号顺序拼接。 |
| 复查观察者替换 | [AV2 试点](../v4_av2_pilot/README.md)与 [S3i 对照](../v4_s3i_spatial/README.md)保留开发记录。要复算角色真值需要核对原三维标注、相机参数、目标轨迹及版本。自动预标与人工验收分开记录，保持保留集关闭。 |
| 恢复感知与基线 | S0 含 DepthPro-hf、DINOv2、Orient Anything 和 Qwen2.5-VL-7B-Instruct `cc594898` 的来源。[SymPL 清单](../v4_s3_sympl/assets.json)另列源码 `384c75d0`、GroundingDINO、Depth Pro 和朝向权重等共 9 项，约 3.91 GB。两套朝向权重子目录不同。另查 [S3d](../v4_s3d_fullscope/README.md) 的检测、相对深度、姿态及 CLIP 对照。 |
| 恢复专用直答 | [SpatialReasoner 清单](../v4_s3d_fullscope/specialist_files.json)含 `7b77d2e6` 的 24 个文件，约 16.60 GB。核对作者代码 `adf1c0b7`、专用 Transformers `d4a6b409` 与张量索引。大小按清单字节求和，另留缓存和解包空间。 |
| 追溯原作业 | 未入库的完整原始回答、感知缓存、私有审核材料、训练断点和运行日志需原封存与校验记录。公开权重无法还原这些记录。可用生成器重建的页面另存并比对摘要。原机继续负责 CV-Bench、MirrorQA、3DSRBench 和 COMFORT 的队列、封存与评分，本机只接收已核验的 Git 更新。 |

## 先做离线核验

独立 Miniforge 环境 `spatialframe` 使用 Python 3.10.22 与 NumPy 2.2.6。以下命令不需要 GPU。完整测试还涉及 Pillow、OpenCV、PyArrow、Torch、PEFT、Transformers、`pdftotext` 和部分本地资产。如需验证模型接口，先核实本地处理器和分词器版本。对缺少固定源码或权重的测试保留真实结果，区分资产缺失、访问受限与代码断言失败。按[迁移指南](../../docs/next_stage_server_guide.md)逐项核验驱动与依赖，并记录缺项或跳过项。

```bash
conda activate spatialframe
python3 -B -I scripts/v4_github_check.py
python -B -I scripts/v4_github_check.py --replay
PYTHONPATH="$PWD/src:$PWD/scripts" python -B -m unittest discover -s tests -p 'test_v4_github.py' -v
```

本轮扩展测试通过独立的 CPU 依赖目录补充 Open3D CPU 0.19.0 和 Matplotlib 3.10.8，使用 Poppler 0.86.1。按 [S3 源码清单](../v4_s3_sympl/assets.json) 取回 SymPL 和 PyTorch3D 两个压缩包，逐个核实文件长度和 SHA-256 后放入 `$SYMPL_ROOT/repos/`。无需下载该清单内的模型。运行 `python -B -m unittest discover -s tests -p 'test_v4*.py' -v` 前设置上面的 PYTHONPATH，并确保 `SYMPL_ROOT` 指向已校验的本机缓存。

## 如何适配旧路径

用 `git grep -l '/root/nas' 26ce8f1 -- 'scripts/*.py' 'src/*.py' 'configs/*' 'tests/*.py'` 统计，依次命中 68、16、2、6 个文件，其中 v4 脚本 14 个。此数仅覆盖字面路径。还要检查从清单读取的运行目录，例如 `v4_s2_extract.py` 依赖 S0 封存的候选文件及其摘要。

- [通用解析器](../../src/mirrorframe/model_paths.py)依次采用 `--model`、`SPATIALFRAME_MODEL_DIR` 和 `artifacts/model_cache/Qwen3.5-4B`。下载入口 `scripts/download_model.py` 另用 `--repo-id`、`--revision` 和 `--out`。只在获准后按需下载到独立目录，核验完成标志和逐文件摘要。
- 在本机会话将 `HF_HOME`、`TORCH_HOME` 指向有权限且不入库的专用缓存。离线检查设置 `HF_HUB_OFFLINE=1`。测试使用的 `SYMPL_ROOT` 只定位上游缓存，运行脚本仍按各自接口传入资源目录。
- 冻结入口如 `v4_s3_population.py` 直接指定数据根。建议新增带版本的本地路径配置，分别映射数据、模型、缓存和历史封存，保留旧机默认值。先比对 [S0 清单](../v3_s0_readiness/seal.json)及协议，再写入全新的 `artifacts/runs/` 子目录。旧协议和下载清单只读保留，若目录结构或清单元数据不同，另存原标识、实际位置、逐项校验结果和环境差异。缺少不可替代的记录时暂停依赖它的步骤，继续独立分析。新增权重、原始数据、凭据及完整缓存留在 Git 外。
