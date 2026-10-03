# MirrorFrame-Agent

用途：身体身份与参考系绑定研究项目的入口。使用方式：新服务器先按迁移指南安装，Codex按AGENTS和当前进度继续，人工通过文件索引与核验页面检查成果。

**当前：P0完成，120条机器辅助人工审核已接收，92对问题（60对train、32对dev）。下一步为四组配对诊断，尚未取得独立验证的方法增益。**

## 主要入口

- [迁移与执行指南](docs/next_stage_server_guide.md)：Conda、自动模型下载、资源和具体诊断任务。
- [当前进度](docs/progress.md)：最新状态、资源依赖及下一动作。
- [实施计划](docs/implementation_plan.md)：当前任务与后续顺序。
- [文件介绍索引](docs/file_index.md)：文件用途、入口及目录职责。
- [工作规则](AGENTS.md)：Codex自动执行、精简验证、文件注释和跨服务器交接。
- [实验协议](docs/experiment_protocol.md)、[标注规范](docs/annotation_protocol.md)：研究及数据来源要求。

## 新服务器快速开始

先安装Conda，进入仓库根目录。下列CUDA wheel适用于支持CUDA 12.1 wheel的驱动；其他驱动按迁移指南调整PyTorch。

```bash
conda env create -f configs/conda-environment.yml
conda activate spatialframe
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r configs/environment-tested.txt
python -m pip install -e .
python scripts/download_model.py
python scripts/check_readiness.py
```

模型默认下载官方Qwen3.5-4B至 `artifacts/model_cache/Qwen3.5-4B/`，不会上传Git。首次解析固定commit，重复运行复用该版本的缓存；新模型版本不假定与旧机权重相同。推理/训练模型路径优先级为 `--model`、`SPATIALFRAME_MODEL_DIR`、项目缓存。显式指定旧模型路径仍可继续旧实验协议。

```bash
python -m mirrorframe.cli --help
python -m mirrorframe.train --help
python -m unittest discover -s tests -v
```

旧语义infer需要options；不能直接将当前无options派对文件传入。下一阶段的专用诊断入口尚待实现，具体任务见迁移指南。工具定位器仍未校准，正式状态trainer不把辅助审核标签视为独立证据。

## 审核数据与页面

[辅助审核页面](artifacts/annotation_assisted_v1/index.html) 和 [原盲标页面](artifacts/annotation/index.html) 保留。根目录启动 `python -m http.server 8765 --bind 127.0.0.1`，远程浏览器使用SSH端口转发。001审核已完成，无需再次逐张标注。

接收结果在 `data/annotations/assisted_reviewed_v1/`，清单记录来源和哈希，pairs为92对/184题，报告列明28条未导出原因。原始提交和完整runs不随Git同步；仅重验完整提交时才需恢复原始文件。就绪检查默认只读，`--out <新路径>`可另存报告；旧readiness文件只作历史参考。

## 目录与历史

`src/` 核心实现；`scripts/` 操作入口；`configs/` 环境/协议；`tests/` 测试；`docs/` 当前指导；`docs/archive/` 历史记录和汇报；`data/` 原始及版本化派生数据；`artifacts/` 页面与运行产物。详细说明见文件索引。

原始 `data/mirrorqa_dedup_v1` 和 `idea` 保持不变。现有test有历史暴露，不作为独立final。历史工程命令和实测结果见 [历史台账](docs/archive/progress_through_20261003.md)，当前操作以迁移指南为准。
