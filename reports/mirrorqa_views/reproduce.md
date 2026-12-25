# 复现单图左右手与同步分组试验

用途为从公开轨迹复建小样本、运行单图探针、核对分组损失与跨域读出。先阅读[试验范围和结果](README.md)。本页标识数据与依赖，完整运行缓存、逐图输出和模型权重均保留在研究环境。

## 来源与筛查

Rao Fu, Dingxi Zhang, Alex Jiang, Wanjia Fu, Austin Funk, Daniel Ritchie, Srinath Sridhar. [GigaHands: A Massive Annotated Dataset of Bimanual Hand Activities](https://arxiv.org/abs/2412.04244), CVPR 2025. [官方数据版本](https://huggingface.co/datasets/freddie007/GigaHands/tree/0908ac4be5688d8c5c881807348e872c3e67cba9)，[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，仅供符合条件的非商业研究。处理包括选片、取帧、带畸变投影、标记匿名圆环与统计汇总。未再发布图片或标注，未使用 MANO 模型文件。其他资源遵循[原试验](../mirrorqa_evidence/README.md)的来源与使用条款。

原始三维 JSONL 按视频帧号索引，有些行是无效占位，按左右 chosen_frames 交集取有效行。用腕关节和四个掌指关节中心代表手，检查深度、置信度、尺度、画内边界和横向间距。相机内参和四项畸变用于原始 1280×720 图像。按左右次序分别至少间隔 12 帧，该间隔不跨次序保证。两轮预检在不看模型输出时分别得到 33 与 63 对，揭示同帧号或文件名起点接近不能保证实测同步。最终取 16 段，每段最多五组机位对先读时间表，再取其中可用的最佳一组。1 段无合格组合。余下 15 段的 176 对候选经 3 ms 门槛及每种保留次序至少两对后得到 152 对。实测差值 19 至 2922 微秒，中位 1398.5 微秒。错时组同层循环错开半组，帧差最小 12，中位 120。时间一致不保证 3D 重建准确。

## 命令

在仓库根运行，设置 R 为新的运行目录，D 为私有数据目录，P 为原有 mq8 的已封存运行，M 为模型根目录。处理端 Python 3.10.21、NumPy 2.2.6、SciPy 1.15.3、OpenCV 4.11.0。fetch 可只用标准库。需要网络的仅为公开数据获取。GPU 推理端使用上一轮环境和本地模型。下列命令分环境执行。

```bash
set -eu
umask 077
mkdir -p "$D" "$R/pilot" "$R/fixed"
python -B scripts/mq9_fetch.py "$D"
python -B scripts/mq9_views.py plan "$D" "$R/pilot"
python -B scripts/mq9_fetch.py "$D" --clips "$R/pilot/candidates.json" --timing-only
python -B scripts/mq9_views.py choose "$D" "$R/pilot"
python -B scripts/mq9_fetch.py "$D" --clips "$R/pilot/pairs.json"
python -B scripts/mq9_views.py prepare "$D" "$R/pilot"
python -B scripts/mq9_views.py fixed "$D" "$R/fixed"
python -B scripts/mq9_fetch.py "$D" --clips "$R/fixed/pairs.json"
python -B scripts/mq9_views.py prepare "$D" "$R/fixed"
sha256sum "$R"/{pilot,fixed}/pairs.json
```

选择结果应分别对应以下两个 SHA-256。使用干净缓存，复用已有原始文件前与本地下载记录比对哈希。文件长度检查无法排除同长度损坏。

```text
1ef91369faf68d51a4cfce8cd7624a77e924c9ab84ff60ef9c5950cfcd4a8592  pilot/pairs.json
781396013ba97621fa5e101f9eab8467df36aebbdbefd17547eb596ab63f6798  fixed/pairs.json
```

在一张空闲 A100 上串行运行。已核验 Qwen3-VL-8B-Instruct 版本 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b，Qwen3.5-4B 版本 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a。依赖 mq8 的本地模型清单与下载审计。Transformers 5.17.0，PyTorch 2.6.0+cu124，BF16、SDPA、禁用思考，像素范围 65536 至 524288。4B 缺少可选的 flash-linear-attention，使用框架参考实现。8B 处理器有参数传递方式警告。保持上一轮配置和提示。每张图两次前向，8B 和 4B 的主试验分别用时 101.9 和 82.2 秒，固定机位分别 39.1 和 32.7 秒，含加载。峰值已分配显存约 16.8 和 9.1 GiB。

```bash
export CUDA_VISIBLE_DEVICES="$FREE_GPU" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3
for part in pilot fixed; do
  suffix=""
  if [ "$part" = fixed ]; then suffix="_fixed"; fi
  python -B scripts/mq8_vlm.py "$R/$part" "$M/Qwen3-VL-8B-Instruct" "$R/q8$suffix" --batch 4 --identity-only
  python -B scripts/mq8_vlm.py "$R/$part" "$M/Qwen3.5-4B" "$R/q4$suffix" --batch 4 --identity-only
done
```

回到 CPU 环境。需要本地恢复的 mq8 逐图特征、颜色输出、标签、输入封印以及 MirrorQA 训练标注。若无这些文件，能复建 GigaHands 输入和前向，完整迁移评分须先按上一阶段规程恢复。P 和 R 的路径可不同，封存后不要编辑清单。下列结果目录必须尚未存在。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -B scripts/mq9_probe.py "$R" "$P" "$R/result"
python -B scripts/mq9_audit.py "$R" "$R/result" "$R/audit.json"
python -B scripts/mq9_camera.py "$R"
python -B -m unittest discover -s tests -p 'test_mq[89].py' -v
```

[预先写入的方案](protocol.md)决定主比较。额外随机错时、机位未见时的另一默认值、固定机位遮挡排除和两步分解均为诊断，不能用于选模型。每个模型 16 个留人读出（含坐标）与 3 个全量重拟合。两轮拟合保存的两个 NPZ 与指标逐字节相同，另独立复放了两模型共 24 个逐图、错时、同步留人读出。统计区间只重采样人员，未重训。仅将这次结果用作立项依据。
