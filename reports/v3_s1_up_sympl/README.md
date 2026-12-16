# SymGuard S1 公开观测、符号布局与盲评

用途与使用方式：本目录保存冻结分母、样张及复算回执。正式计算读取 NAS 中的 S0 公开记录和图像。逐图深度、逐题画布、逐旋转预测和盲封存位于运行目录。当前执行状态见[项目进度](../../docs/progress.md)。

## 分母与隔离

[评测清单](protocol_eval_v3.json)的 SHA-256 为 `27752b0b6cc499db264296eee7d01a8f032ef85cbed6353a83ea62435d7053f5`。先核验 [S0 接收回执](../v3_s0_readiness/seal.json)，再剔除按来源组扩展的全部排除 ID。所有 ID 均取自公开清单。COMFORT 从原始配置中读取轨迹角度映射。正式 S1 模型预测覆盖 9,905 道题，另有 2,247 道训练题只提取观测与画布。

| 数据 | 唯一题数 | 纳入规则 |
|---|---:|---|
| MirrorQA | 3,910 | train 2,247、dev 556、test 1,107 |
| P5 | 710 | 两协议保留 457 与 624 个成员 ID。同图、同参考系、同题干和同选项共用一次预测，原 ID 映射随清单保存 |
| 3DSRBench | 2,163 | 左右 467、前后 448、朝向 494。高度与另外四个 multi-object 类各取约 150 题。种子 20260920 按类别排列来源组，全纳最后一组 |
| COMFORT | 3,120 | 每个实际存在的场景与参考系组合取 12 个方位角。球体场景仅提供 Camera，车辆场景提供三种参考系。排除重复终点 |
| CV-Bench | 1,849 | Relation 649、Depth 600、Distance 600 |
| BLINK val | 400 | Multi-view 133、Spatial Relation 143、Relative Depth 124 |

协议中的 P5 子计数按执行时的唯一代表 ID 归属。评估原协议须联回 p5_aliases。全部外部集和 MirrorQA test 的标签保留至 S4。S1 的官方计分入口只接受 MirrorQA dev 专用标签文件。

## 几何与基线

确定性布局按 *Keep it SymPL* §3.1–3.2 的参考主体居中、朝向朝上、正交投影、实心色点、二值区域与定位重述构造。高度使用正视图，左右与可见性使用直线边界，距离与朝向比较使用圆形边界。按本项目协议，用公开确定性语法完成原论文的语言解析，深度质心沿用 S0 框内深度密度峰与 IQR。圆弧的尺度按当前观测设置。Body 和跨帧相机运动属于本项目向论文原任务之外的扩展。Body 的硬布局仅保留刚性主体质心，题干保留无法用圆点编码的动作条件。原图只进入 Direct。样张左栏仅用于人工对照。

姿态融合使用 OA 圆周一阶矩与具名肩髋。每对关节的深度差乘以 span² / (span² + 4 sigma_z²)。有框估计时使用其深度 IQR 标准差，否则取双关节平均距离的 3%。清晰、同号的横向关节排序可消除强 OA 的对跖翻转。置信度门限 0.75、水平跨度下限 0.08 米均为工程常数。某个实际病例若出现高分关键点左右互换，此规则仍会受影响。S0 冒烟记录中的两组左右跨度均为负。保留原始观测与融合前后的数值以供复核。

UP-SymPL 在局部观察者坐标中计算有符号边界距离及其一阶误差传播。质心 IQR 视为逐轴标准差，角误差以弧度计算。两目标比较采用距离差的一半，共享参考点的不确定性按同一随机变量传播。条件于已选取的投影尺度，中心 Gaussian 质量 erf(abs(distance)/(sqrt(2) sigma)) 为归一化边际。斜纹带宽取 1.28 倍投影标准差。边际仅描述几何边界可分性。检测遗漏、候选错配、单目深度偏差与运动中的锚点会降低端到端准确率。质心无法表达的接触、包含、部件关系保留在完整测试分母，记录不可用原因。

Body 布局使用 R2/R5 已封存的局部候选及公开图像选择分数，优先保留可用的关节身份，再对二类题使用躯干极性几何。Screen 使用画面中线。跨帧布局在两个真实帧之间匹配唯一候选的同名锚点，并使用环绕最短角差。所有派生图和机器关键点的 evidence_verified 均为 false。

## 执行与复算

控制端在已激活的 spatialframe 环境中执行。RUN 和 REPORT 使用共享 NAS 绝对路径。GPU 命令通过 gpuq submit --gpus 1 在分配的单卡上运行。渲染、评分及重算均可用 CPU。

```bash
export TMPDIR=/tmp PYTHONPATH=src:scripts
python scripts/v3_s1_extract_and_baseline.py freeze "$REPORT"
python scripts/v3_s1_extract_and_baseline.py extract "$RUN" --report "$REPORT"
python scripts/v3_s1_extract_and_baseline.py supplement "$RUN" --report "$REPORT"
python scripts/v3_s1_extract_and_baseline.py layouts "$RUN" --report "$REPORT"
python scripts/v3_s1_extract_and_baseline.py forward "$RUN" --report "$REPORT" --model Qwen2.5-VL-7B-Instruct
python scripts/v3_s1_extract_and_baseline.py forward "$RUN" --report "$REPORT" --model Qwen3.5-4B
python scripts/v3_s1_recount.py seal "$RUN" "$REPORT"
python scripts/v3_s1_recount.py diagnose "$RUN" "$REPORT"
python scripts/v3_s1_recount.py recount "$RUN" "$REPORT"
```

两个未微调基座对每个选项循环重排，在原选项轴对齐单 token 答案概率，同时报告平均概率读出与全旋转正确数。几何直接读出另记 geometric_index，缺失保留在总分母。Dev-Screen 使用候选框中心相对画面中线。Dev-Allo 将虚拟观察者置于画面中心、面向主体框中心，以候选框相对这条轴的左右作为诊断目标。这些标签仅供坐标、边际与符号读出的一致性诊断。姿态消融通过同一批真实 dev 候选切换 raw OA 和 fused 后验进行比较。

按发布 Parquet 的公开索引和类别两列独立联回，入选 3DSRBench 包含 1,072 个完整翻转对和 19 个上游单条目。COMFORT 覆盖 260 个场景与参考系组合。12 个样张位置在读取标签前按基准与子类定义，使用观测是否完整、实例歧义、边际和固定 ID 排序；双点示例优先展示可分辨的色点。这些样张用于检查画布，准确率以全分母计算。

渲染参数另按[作者代码快照](https://github.com/AIRLABkhu/SymPL/tree/384c75d0219dfaaf33280e01ebe5f0d2e19eeed3/sympl)核查。确定性模式把最大投影半径缩放至图宽的 0.4，面对方向的目标归一到图宽三分之一的同心圆，再按其到前向轴端点的距离切分。距离类硬布局对相邻半径实施 30 像素最小间隔与画框约束，Camera 的硬布局沿用公开实现的深度缩放 10。按本任务采用正交投影、固定黄色 #FFEE00、紫色第四点和循环选项读出。作者代码的相机内参重投影、自适应语言步骤和原始配色有差异，本文的基线属于注明条件的复现。

本次物理提取按 S0 文件 SHA-256 合并同图多题，共 9,731 个键。另按 RGB 尺寸与解码字节独立复算，得到 9,025 种像素内容，2,247 张训练图与所有入选评测集的交集均为 0。运行中的旧工作器分别处理不同编码。depth_aliases.json 以实测深度与焦距核对可互换的别名，保留每条原始记录和各题实际检测词表。后续从空目录执行 extract 会在模型前向前合并 RGB 相同的输入与词表。
