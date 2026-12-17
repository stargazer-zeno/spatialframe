# SymGuard S3 三级反事实路由

用途与使用方式：本目录记录 CPU 策略训练、单卡专家前向与独立盲评重放。运行身份及传输位置见[交接记录](../../docs/progress.md)。验收以 seal.json 与 independent_recount.json 为准。

## 冻结协议

原图专家复用 S1 的 262144 像素上限，双流专家复用 S2 的 200704 像素上限、384 像素画布和原始 FP32 LoRA。每题批处理全部循环移位。S1 原图的概率矩阵已对齐，S2 logits 按行进行温度缩放后还原语义顺序。策略先按 NFKC、去字母前缀、casefold 与空白规范化后的文本排序，最大四槽。选项置换测试作用于同一组已对齐专家观测；重新排列题面后 VLM 的非循环置换行为属于另一项测量。

原生训练样本沿用 S2 的来源组及原有故障，未另行合成 remove 标签。2D 层使用候选框、图像大小与关键点横向极性。几何基线无合法建议时记为弃答，准确率保留全分母。策略动作为跳过、二维和三维，二维成本 0.25，三维短路成本 0.60，完整三维成本 1。早退节省率的分母为已选三维动作次数，另报对所有题的比例。已有盲矩阵用于反事实比较，执行回放按需回调双流专家。物理端到端延迟留待 S5。

三级路由头宽 16，两个共享逐选项打分头各宽 24，激活为 tanh。两个方法均使用 Adam、学习率 0.008、批量 256、六轮、相同初始化与每轮排列。代价系数取 0 或 0.12，路由 logits 减去偏置乘以 [0, 0.25, 1]，偏置网格为 −2、−0.75、0、0.75、2、4。锁定阈值取 0.65、0.75、0.85，联合否决门限为 0.05。RL 的答案 KL 参考在可达掩码上归一化，二维锚定原图概率、三维锚定双流概率，均混入 10% 的合法选项均匀质量。动作 KL 的参考为均匀分布，系数均为 0.025，反致错惩罚为 0.5。CE 的动作教师按当前三个动作的硬预测及成本选定，金标不可达时该仲裁头答案损失为零。

每个外折的选点只用剩余四折内部再次留一折的预测；同一对留出折的模型可供两个方向复用。部署点用五折 OOF 选定后全训练集重拟合。High 在零成本系数候选中最大化清洁与故障准确率的等权平均，Balanced 在本方法 High 清洁准确率下方 0.75 个百分点以内最小化清洁有效成本。CE-Budget-Aligned 最小化与 RL-Balanced 的清洁成本绝对差，实际差值保留。模型选择全程仅用训练标签。

从 S1 冻结 ID 与 S2 核对过的清洁几何筛选三个桶，桶内按 ID 排序后共用种子 20261125 依次洗牌，各取前 100。A、B、C 合格数为 322、306、470。300 题 clean 行复用正式评测矩阵，七类干预生成 2100 行。盲矩阵第一列为原选项索引，−1 表示弃答，其余三列分别为动作、早退和百分之一成本单位。MirrorQA dev 的刚性 SymPL-Det 不读取候选肢体、融合朝向或被干预的局部得分，前三类非移除故障复用 S1 刚性画布前向，remove 使用新测的黑画布。S2 训练发布未采集刚性画布专家，OOF 诊断包含有真实训练矩阵的方法。

## Proposition 1 的适用条件

设原图规范槽胜者为 $r$，三维建议为 $g$。三维观测有效、越过锁定阈值且没有窄楔或高朝向熵时，允许扩充掩码的两个否决条件都含有 $r\ne g$。故 $r=g$ 时，对任意双流概率向量，完整掩码恒为 $\{g\}$。非身体参考系遇到未接地观测时，完整掩码按定义恒为 $\{r\}$。任意有限打分头在单元素掩码内的 argmax 均为该唯一槽。路由头只读调用前观测，两个实现选择相同动作；仅当选择三维且满足上述任一条件才短路。其余条件调用相同的专家与打分头。未接地身体题、三维建议与原图有冲突的高置信题均保留完整后验路径。

规约中 Direct、二维几何、完整三维几何、含后验专家的基线分别按 0、0.25、0.60、1.00 记账；SymPL-Det 作为含画布 VLM 前向的对照按 1.00 记账。节省次数仅在路由方法和它自身的无早退实现间统计。成本单位为事前规定的工具预算。

## 复现

在仓库根目录使用 spatialframe 环境，设置 PYTHONPATH=src:scripts、TMPDIR=/tmp。RUN 指向新的 NAS 运行路径，GPU 命令经 gpuq 的 spatialframe profile 分配单卡执行，设置与 S2 相同的 CUDA 动态库搜索路径。

```sh
python scripts/v3_s3_gpu_prep.py prepare "$RUN"
gpuq submit --project "$PWD" --gpus 1 --min-free-mib 18432 -- env PYTHONPATH=src:scripts TMPDIR=/tmp LD_LIBRARY_PATH="$LD_LIBRARY_PATH" /opt/conda/envs/spatialframe/bin/python scripts/v3_s3_gpu_prep.py forward "$RUN"
python scripts/v3_s3_symguard_rl.py geometry "$RUN"
python scripts/v3_s3_symguard_rl.py train "$RUN"
python scripts/v3_s3_symguard_rl.py blind "$RUN"
python scripts/v3_s3_symguard_rl.py seal "$RUN"
python scripts/v3_s3_recount.py "$RUN"
TMPDIR=/tmp PYTHONPATH=src:scripts conda run -n spatialframe python -m unittest discover -s tests -v
```
