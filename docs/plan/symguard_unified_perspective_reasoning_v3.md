# SymGuard：面向广义视角识别与多参考系空间推理的不确定性符号投影与反事实路由强化学习框架

**用途（Purpose）**：系统调研三维与多参考系视角空间推理（Perspective-Aware Spatial Reasoning）最新前沿（重点对标 CVPR *Keep it SymPL* 与 ICCV *APC*），完成单卡 24 GiB 硬件与五大公开基准的可行性论证，并给出新一代统一方法框架 **`SymGuard`（`FrameGuard v3`）** 的完整数学建模、顶会级插图重绘工程规格与分阶段可执行实验蓝图。  
**使用方式与输入输出（Usage & I/O）**：作为下一轮方法扩充与顶会（CVPR / ICCV / NeurIPS / ACL 双栖兼容）论文升级的总设计文档；**输入**为现有 `FrameGuard v2`（`R0–R6` 已封存代码与实验资产）、参考论文 *Keep it SymPL* 及公开 3D 基础模型/基准，**输出**为 `S0–S6` 模块化代码升级规范、五大跨领域基准评测协议、Table 1–6 与 Figure 1–4 出版级图表设计规范。原始 `idea/1.png` 等历史构想文件原样保留，不做任何改动。

---

## 一、 核心痛点复盘：为什么现有 `FrameGuard v2` 需要升维？

在已完成并封存的 `FrameGuard v2`（`R0–R6`，详见 [paper_acl_frameguard_v2](file:///root/nas/spatialframe/docs/paper_acl_frameguard_v2/main.pdf)）中，我们虽然在 `MirrorQA`（`1,107 test`）与 `P5` 同图配对评测上实现了：
- 双参考系符号几何解耦使同图双题全对率提升 **`+28.95 pp`（4B）/ `+28.42 pp`（9B）**；
- 零 API 纯本地感知栈在 `MirrorQA` 测试集达到 **`77.45%`**，超越闭源 `Gemini-3.8-Flash Direct (70.46%)`；
- 公平同预算下 `FrameGuard-RL` 在四项清洁测试端点显著战胜 `Matched-CE`，并在翻转/错框故障下相对硬规则提升 **`+16.2 ~ +30.8 pp`**。

然而，若站在 **CVPR / NeurIPS / ACL 顶会高分论文（Spotlight / Oral）** 的审视高度，对照 *Keep it SymPL: Symbolic Projective Layout for Allocentric Spatial Reasoning in Vision-Language Models*（CVPR，Jang et al.），`v2` 仍暴露出三大结构性短板：

1. **问题定义局限于“局部肢体手性 vs 2D 画面左右”，缺乏广义三维视角识别理论高度**：
   - `v2` 的参考系仅涵盖非刚性人/兽局部部位（`left/right hand/paw`）与画面中线（`x < 0.5`），尚未触及更广阔的**三维场景他者视角推理（Allocentric Perspective-Taking）**——例如：*“站在雪人/自行车/狗所在的位置并朝它面向的方向看，企鹅在鸭子的左边还是右边？白板是否可见（前后遮挡）？骆驼和马谁离观察主体更近？车头正朝向招牌还是窗户？”*
2. **评测数据集偏窄，且跨域迁移仍存短板**：
   - `v2` 仅在 `MirrorQA` 与自采 `P5` 上验证，缺少 `3DSRBench`、`COMFORT`、`COCO-Spatial`、`CV-Bench`、`BLINK` 等公认的广义空间与视角基准；
   - 且由于 `MirrorQA` 训练集 95% 以上为 `Body` 题，`v2` 的 `R3` 双流适配器在 `P5-CrossConsensus` 画面题（`Screen`）上出现域偏移掉点（`42.40%`）。
3. **视觉表达与插图缺乏“几何直觉美感”**：
   - `v2` 采用抽象简笔画与纯文本证据标签 `<tool_evidence>`，而 *Keep it SymPL* 证明：**将三维空间关系正交投影并重述为高对比度二维符号布局画布（Symbolic Projective Layout）**，不仅能直接激活 VLM 原生最擅长的二维颜色区域定位能力，还能生成极具视觉说服力的真实场景—三维投影—符号画布对比大图。

---

## 二、 深度前沿调研与破局点：解剖 *Keep it SymPL* 与同期顶会工作的三大致命盲区

我们对 2024–2026 年视角识别与空间参考系推理的代表性路线进行了系统梳理：

### 2.1 四大现有技术流派对比

1. **自我视角三维微调流派（Egocentric 3D Fine-Tuning）**：
   - 代表工作：`SpatialVLM`（CVPR 2024）、`SpatialRGPT`（NeurIPS 2024）、`SpatialBot`（ICRA 2024）、`SD-VLM`（NeurIPS 2025）、`SpaRE`（ACL 2025）。
   - 核心局限：强绑定**相机自我视角（Observer/Camera-Centric）**。如 *Keep it SymPL* 表 1 所示，这类模型一旦遇到需要切换到场景内另一物体视角的他者推理（Allocentric），在 `3DSRBench left/right` 上准确率全部暴跌至 **`36.5%–49.7%`**（甚至低于随机猜测 `50.7%`！）。
2. **多视角/合成数据端到端训练流派（Allocentric Data Training）**：
   - 代表工作：`SAT`（COLM 2025）、`3D-Aware Geometric Distillation`（EMNLP Findings 2025）、`AlloEgo-VLM`（2026）。
   - 核心局限：依赖昂贵的多视角渲染或合成视频，极易过拟合特定句式并在真实图像上灾难性遗忘（`SAT` 在 `3DSRBench left/right` 仅 `44.56%`，在自我视角 `COCO-Spatial` 甚至退化至 **`39.00%`**）。
3. **心智图像视角转换流派（Mental Imagery Viewpoint Conversion）**：
   - 代表工作：`APC (Abstract Perspective Change)`（ICCV 2025，Lee et al.，开源仓库 `KAIST-Visual-AI-Group/APC-VLM`）。
   - 机制：用 `GroundingDINO + SAM + Depth-Pro + Orient-Anything` 提取粗糙 3D 盒并变换到目标观察者坐标系，改写为自我视角数值（`APC-Num`）或渲染视角图（`APC-Vis`）。
   - **核心局限**：① 严重偏向他者假设——在真实自我视角基准 `COCO-Spatial` 上，`APC-Num` 从原模型 `86.33% / 78.75%` **雪崩至 `49.00% / 27.00%`（暴跌 `-51.75 pp`！）**；② 跨关系鲁棒性极差（在 `COMFORT# visibility` 仅 `34.14%`）。
4. **符号投影布局重述流派（Symbolic Projective Layout）**：
   - 代表工作：**`Keep it SymPL`**（CVPR，Jang et al.，开源仓库 `AIRLABkhu/SymPL`）。
   - 机制：提出提升 VLM 空间推理的四大因子——**正交投影（Projection，顶视图/正视图）**、**圆点抽象（Abstraction，用不同纯色无特征圆点代替原物体）**、**二元空间切分（Bipartition，方向类用直线切分、距离/朝向类用圆弧切分）**、**颜色区域定位（Localization，涂成黄/黑两区，将“谁在左边/更近”改写为“红点还是蓝点在黄色区域内？”）**。

### 2.2 *Keep it SymPL* 的三大致命盲区——正是我们超越它的黄金切口！

细读 *Keep it SymPL* 第 3 节与第 4.7 节（**Figure 6 Error Breakdown** 及 **Table 1 vs Table 5**），可以发现一个极具戏剧性的科学矛盾：
- 在 *SymPL* 的理想消融表（Table 5）中，一旦生成正确的黄黑符号画布，VLM 回答“哪个色点在黄区”的成功率高达 **`100.00%`**；
- 然而在真实世界基准 **`3DSRBench`（Table 1）** 上，*SymPL* 的 `facing` 准确率却跌至 **`70.95%`**（**甚至输给了不加任何工具的 `Gemini-2.5-Flash 72.25%`！**），`visibility` 跌至 `75.00%`，`COMFORT# left/right` 仅为 `69.00%`！

**为什么“100% 好读的符号画布”在真实世界掉了 25~31 个百分点？根源在于 *SymPL* 的三大结构性缺陷：**

> **盲区一：刚体质心坍缩（Point-Particle Collapse）——完全丧失非刚性解剖手性与局部拓扑**
> *SymPL* 的 *Abstraction* 步骤将场景中每个物体强制坍缩为单一 3D 质心点 $p_j = (x_j, y_j, z_j)$ 和无特征纯色圆点（featureless circles），仅赋予单一刚体朝向向量 $v_r$。
> - 当面对人类或四足动物的**非刚性扭转姿态**（例如头部左转而躯干正对相机、举起右臂横跨身体中线）或**物体内部解剖手性问题**（`MirrorQA` / `P5-Body`：“小提琴手哪只手握弓？”、“狗抬起的是左前爪还是右后爪？”）时，纯色圆点彻底抹除了骨骼连接与肢体归属，*SymPL* 在此类任务上完全无法工作（退化至 `~50% / 25%` 随机基线）！
> - 更关键的是，在 `3DSRBench` 与 `COMFORT#` 中，大量参考观察者 $o_r$ 本身就是**人或动物**（如 *“From the woman's / dog's perspective...”*），仅靠单框输入 `Orient-Anything` 极易被局部肢体或歪头误导躯干主朝向！

> **盲区二：开环丢弃原图致盲（Open-Loop Visual Blindness & Hard-Boundary Hallucination）**
> *SymPL* Figure 6 明确揭示：其全部失败案例几乎 100% 来自上游基础模型失误——其中 **#1 头号杀手是 `Orient-Anything` 朝向向量 $v_r$ 估计错误（在 `facing` 中占 `16%`、`visibility` 占 `11%`、`left/right` 占 `10%`）**，其次是 **`GroundingDINO` 检测错框（`6%–8%`）** 与 **`Depth-Pro` 3D 深度反投影偏差（`3%–7%`）**。
> - **致命机制**：*SymPL* 用渲染出的黄黑圆点图**彻底替换了原始照片**（`used as input to a VLM instead of the original question`），且无论 `Orient-Anything` 的角度预测置信度有多低、目标点离分界线有多近，一律画出**非黄即黑的硬切分边界**！
> - 结果是：**一旦 `Orient-Anything` 把自行车或背影人物的朝向估反 $180^\circ$，黄黑区域随之彻底颠倒，被剥夺了原图视觉输入的 VLM 没有任何机会发现“画布与原图矛盾”，只能以 100% 的置信度输出错误答案（Garbage-In → 100%-Confident-Garbage-Out）！**

> **盲区三：无差别重型级联与缺乏自适应跨视角路由（Always-On Heavy Cascade）**
> *SymPL* 对每一道题都无条件串行执行：`2 次 VLM 文本实体/参考者抽取 + GroundingDINO + Depth-Pro 全图公制深度 + Orient-Anything + 3D 点云去噪投影渲染 + VLM 终答`。对于原图一眼可判的高置信自我视角题或简单关系题，这造成了巨大的算力浪费；而当工具在复杂遮挡场景下产出低质量噪声时，又缺乏基于强化学习的“跳过/守门/视觉否决”机制。

---

## 三、 `SymGuard` 统一方法框架与数学建模（我们的完整故事）

我们将当前 `FrameGuard` 的核心遗产（**显式参考系解耦 + 铰接姿态几何 + 抗噪双流表征 + 共识守门反事实 RL**）与 *SymPL* 的核心优势（**三维到二维正交投影 + 二元符号布局重述**）深度融合并双向升级，提出 **`SymGuard`（Uncertainty-Propagated Symbolic Projective Layout & Counterfactual Visual-Symbolic Routing Agent）**。

### 3.1 模块一：统一四参考系空间语法（Unified 4-Frame Spatial Grammar）

给定输入图像 $I$（或跨视角图像对 $\{I^{(m)}\}$）与自然语言空间问题 $Q$、候选选项集 $O = (o_1, \dots, o_K)$，轻量级结构化语法解析器 $\mathcal{G}(Q, O)$（零答案泄漏，纯公开文本+轻量实体槽位提取）输出统一空间查询五元组：
$$\mathcal{G}(Q, O) = \big(e_{\text{ref}}, \; \mathcal{E}_{\text{tar}}, \; \mathcal{F}, \; \mathcal{R}, \; \Pi_{\text{view}}\big)$$

其中四大参考系 $\mathcal{F}$ 与六大空间谓词族 $\mathcal{R}$ 定义了完整的广义视角空间：

| 参考系 $\mathcal{F}$ | 原点与主轴定义 | 典型空间谓词 $\mathcal{R}$ | 对应代表数据集 | 几何投影平面 $\Pi_{\text{view}}$ |
|---|---|---|---|---|
| **$\mathcal{F}_{\text{cam}}$（相机/画面自我参考系）** | 原点为相机光心 $C$；水平轴 $+X_{\text{cam}}$ 向右，垂直轴 $+Y_{\text{cam}}$ 向上，深度轴 $+Z_{\text{cam}}$ 沿光轴向前 | `left/right`, `above/below`, `closer/farther` (to camera), `front/behind` | `COCO-Spatial`, `P5-Screen`, `CV-Bench (2D & 3D)`, `BLINK (Depth/Spatial)` | 图像正视图 $(u, v)$ 或相机顶视图 $(X_{\text{cam}}, Z_{\text{cam}})$ |
| **$\mathcal{F}_{\text{allo}}$（三维物体他者参考系）** | 原点为参考主体 $e_{\text{ref}}$ 的 3D 质心 $p_r \in \mathbb{R}^3$；前向轴为 $e_{\text{ref}}$ 在地平面切向的朝向单位向量 $\hat{v}_r$ | `left/right` (of $e_{\text{ref}}$), `visibility / front-behind`, `closer` (to $e_{\text{ref}}$), `facing` | `3DSRBench`, `COMFORT#`, `COMFORT-VI` | 以 $p_r$ 为中心、$\hat{v}_r \uparrow$ 朝上的正交俯视投影平面（`above/below` 取侧正视图） |
| **$\mathcal{F}_{\text{body}}$（非刚性铰接解剖参考系）** | 原点为主体 $e_{\text{ref}}$ 的躯干中心；解剖左右由肩-髋骨骼拓扑与躯干正背朝向手性决定 | `anatomical chirality` (`left/right hand, arm, leg, forepaw, hindpaw, ear, eye`) | `MirrorQA` (2选1人体 / 4选1四足动物), `P5-Body` | 躯干局部归一化拓扑平面 + 铰接骨骼矢量图元 |
| **$\mathcal{F}_{\text{xview}}$（跨相机多视角一致性参考系）** | 以场景内锚点物体 $(e_{\text{ref}}, \hat{v}_r)$ 建立相机无关的规范化世界局部系 | 跨视角 `left/right`, `closer`, `visibility`, `facing` 及相机相对运动 | `COMFORT-Multi` (20视角), `BLINK (Multi-View)` | 规范化物体中心俯视对齐画布 |

---

### 3.2 模块二：姿态-三维朝向贝叶斯融合感知栈（Kinematic-Fused 3D Perception Stack）

全部组件均为**纯本地固定版本开源模型（零商业 API，单张 24 GiB GPU 常驻峰值显存 $\approx 10.3\text{ GiB}$）**：

1. **三维目标反投影与鲁棒内点估计（`GroundingDINO` + `Apple Depth-Pro`）**：
   - 对参考主体 $e_{\text{ref}}$ 与目标集 $\mathcal{E}_{\text{tar}}$ 检测边界框 $\{b_j\}$；
   - 由 `Depth-Pro` 估计全图公制深度图 $D(u,v)$ 与相机内参焦距 $f_{\text{px}}$；在框 $b_j$ 内采用高密度深度核内点滤波（剔除背景像素异常值），反投影得到三维坐标中位数 $p_j = (x_j, y_j, z_j)^\top$ **以及三维位置散布协方差 $\Sigma_{p_j} = \text{diag}(\sigma_{x_j}^2, \sigma_{y_j}^2, \sigma_{z_j}^2)$**（由掩码内点四分位距 $\text{IQR}$ 导出，而非 *SymPL* 的零方差单点！）。

2. **运动学骨架与 `Orient-Anything` 朝向分布融合（专门攻克 *SymPL* 16% 头号朝向错误！）**：
   - 对裁剪框 $b_r$ 运行 `Orient-Anything-Large`，不仅读取点估计，更直接提取其输出的方位角离散后验分布 $p_{\text{oa}}(\theta \mid b_r)$（$\theta \in [0, 2\pi)$），计算环形均值角 $\mu_{\text{oa}}$ 与环形集中度/不确定性角半径 $\sigma_{\theta,\text{oa}} = \sqrt{-2 \ln |\mathbb{E}[e^{i\theta}]|}$。
   - **运动学融合准则**：当 $e_{\text{ref}}$ 属于人物或四足动物类别时，同步调用现有轻量姿态网络（人体 `RTMW` / 动物 `AP-10K HRNet-W32`）提取左右肩 $(L_s, R_s)$ 与左右髋 $(L_h, R_h)$ 关键点：
     - 由肩宽水平向量 $\Delta x_{\text{torso}} = x_{L_s} - x_{R_s}$ 与深度差确定躯干正背朝向角 $\mu_{\text{pose}}$ 及关键点置信度集中度 $\kappa_{\text{pose}}$；
     - 在单位圆上做 **von Mises 共轭贝叶斯融合**：
       $$\kappa_{\text{fuse}} e^{i \mu_{\text{fuse}}} = \kappa_{\text{oa}} e^{i \mu_{\text{oa}}} + \kappa_{\text{pose}} e^{i \mu_{\text{pose}}}, \qquad \sigma_{\theta} = \kappa_{\text{fuse}}^{-1/2}$$
     - **物理意义**：当人歪头看侧面或动物扭身时，单框 `Orient-Anything` 常在头朝向与身体朝向间双峰摇摆（$\kappa_{\text{oa}}$ 低），此时骨架关键点直接锚定躯干真实朝向；若躯干遮挡（$\kappa_{\text{pose}} \to 0$），则平滑退化回 `Orient-Anything` 后验，并忠实保留高不确定性半径 $\sigma_\theta$！

---

### 3.3 模块三：不确定性传播符号投影布局（`UP-SymPL`: Uncertainty-Propagated Symbolic Projective Layout）

在获得带不确定性的三维几何状态 $\mathcal{U} = \{(p_r, \Sigma_{p_r}, \mu_{\text{fuse}}, \sigma_\theta), \; \{(p_i, \Sigma_{p_i})\}_{i=1}^M\}$ 后，我们将 *SymPL* 的四步硬确定性渲染升级为**可微边际与视觉不确定性同步编码的 `UP-SymPL`**：

1. **正交参考系变换**：
   - 对平面方位关系（`left/right`, `visibility/front-behind`, `closer`, `facing`），将所有目标点平移旋转至以 $p_r$ 为中心、$\hat{v}_r(\mu_{\text{fuse}})$ 指向画布正上方 $(0, +1)$ 的二维正交平面：
     $$d_i = R(-\mu_{\text{fuse}}) \begin{bmatrix} x_i - x_r \\ z_i - z_r \end{bmatrix} = \begin{bmatrix} \tilde{x}_i \\ \tilde{z}_i \end{bmatrix}$$
2. **解析投影置信边际 $m_{\text{proj}} \in [0, 1]$ 推导（`FrameGuard-R1` 死区在 3D 几何上的严格推广）**：
   - **方向型切分（Linear Bipartition）**：
     - `left/right`：判别函数 $g_{\text{LR}}(d_i) = -\tilde{x}_i$（左正右负），目标相对参考者的极角偏角为 $\phi_i = \text{atan2}(\tilde{x}_i, \tilde{z}_i)$；由误差传播定律，分界线有效不确定性角半宽为 $\Delta\theta_i = \sqrt{\sigma_\theta^2 + (\sigma_{\perp, i} / \|d_i\|_2)^2}$，归一化置信边际为：
       $$m_{\text{proj}} = \tanh\!\left(\frac{\min_i |\phi_i| \text{ or } |\phi_1 - \phi_2|}{\max(\Delta\theta, \epsilon_0)}\right)$$
     - `visibility / front-behind`：判别函数 $g_{\text{FB}}(d_i) = \tilde{z}_i$（前正后负），角距相对水平分界轴 $|\phi_i| = \pi/2$ 计算边际。
   - **距离与朝向型切分（Circular Bipartition）**：
     - `closer`（比较目标 $o_1, o_2$ 到 $o_r$ 距离 $\|d_1\|_2$ vs $\|d_2\|_2$）：边际为 $m_{\text{proj}} = \tanh\!\big(\frac{|\|d_1\|_2 - \|d_2\|_2|}{\sqrt{\sigma_{r,1}^2 + \sigma_{r,2}^2 + \epsilon_0^2}}\big)$；
     - `facing`（比较目标偏离朝向轴 $\hat{v}_r$ 的角距 $|\phi_1|$ vs $|\phi_2|$）：边际为 $m_{\text{proj}} = \tanh\!\big(\frac{||\phi_1| - |\phi_2||}{\sqrt{2\sigma_\theta^2 + \sigma_{\phi_1}^2 + \sigma_{\phi_2}^2}}\big)$。
   - **非刚性解剖手性型（Articulated Kinematic Glyph）**：
     - 对 $\mathcal{F}_{\text{body}}$，不在画布上画无特征圆点，而是绘制**带躯干左右极性色带的规范化骨架拓扑图元（含肩-髋中轴线与高亮候选肢体节点）**，沿用 `R1/R2` 已验证的解剖翻转与候选器分差边际！
3. **三区符号布局画布渲染（Tri-Zone Uncertainty Canvas）**：
   - 正区域涂高对比黄色（`#FFD60A`），负区域涂深炭黑（`#14181F`），**而在分界线两侧 $\pm 1.28\,\Delta\theta$（或 $\pm 1.28\,\Delta r$，对应 80% 置信包络）内绘制灰黄斜纹不确定性缓冲楔形区（Uncertainty Buffer Wedge）**！
   - 目标物体绘制为带黑色描边的鲜明色点（红 `#E63946`、蓝 `#1D70B8`、绿 `#2A9D8F`），参考主体位于中心并绘出带置信张角扇面的朝向箭头。

---

### 3.4 模块四：五折交叉拟合视觉-符号双流专家（5-Fold Cross-Fitted Visual-Symbolic Dual-Stream）

为彻底治愈 *SymPL* “丢弃原图致盲”和 `FrameGuard v2` “单次训练集内过置信 + 缺他者/画面参考系训练样本”的两大顽疾：

1. **双图耦合输入（Original Scene + `UP-SymPL` Canvas）**：
   - 双流 VLM 专家同时接收：**图像 1（带轻量颜色锚点框的原始场景图 $I$）+ 图像 2（`UP-SymPL` 三区符号投影画布 $I_{\text{sym}}$）+ 结构化几何摘要** `<frame>{F}</frame><sym_evidence>proposed={g}; margin={m_proj:.2f}; uncertainty={sigma_deg:.1f}deg; flags={flags}</sym_evidence>`；
   - 对 $|O|$ 个选项执行完整循环移位前向，按语义轴对齐并做行归一化池化：
     $$p_{\text{dual}}(y; T) = \frac{1}{|O|} \sum_{s=0}^{|O|-1} \Big[ P_s \, \text{softmax}\!\big(z^{(s)}_{\text{dual}} / T\big) \Big]_y$$
     严格保证 **100% 选项排列不变（`Vanilla == Circular`）**！

2. **多参考系平衡与三维故障对比微调（Multi-Frame & 3D-Fault Exposure）**：
   - 训练语料覆盖全部参考系（`MirrorQA` 训练集 `Body` + 由训练集已标定目标框零泄漏派生的 `Cam/Screen` 题 + 公开合成/训练集 `Allo3D` 视角题，严禁触碰任何评测/测试集！）；
   - 按比例注入四类真实三维工具故障视图（保留原问题真值 $y$ 不变）：
     - `azimuth_flip`（将 $\mu_{\text{fuse}}$ 旋转 $180^\circ$ 或 $\pm 90^\circ$，模拟 `Orient-Anything` 朝向反转）；
     - `depth_swap`（交换远近目标深度 $z_1 \leftrightarrow z_2$，模拟 `Depth-Pro` 边缘深度穿透）；
     - `wrong_entity_box`（替换为同类不相交干扰框，模拟 `GroundingDINO` 误检）；
     - `boundary_wedge`（高不确定性窄边际样本）。
   - 模型由此学会：**当 `UP-SymPL` 画布处于窄边际缓冲楔形区或与原图明显违背（如原图自行车车把明明朝左，画布却按朝右投影）时，主动利用原图视觉线索否决错误符号画布！**

3. **严格的五折折外交叉拟合（5-Fold Out-of-Fold Cross-Fitting）**：
   - 训练集按 `source_group` 划分为 5 折：第 $f$ 折样本的双流特征 $p_{\text{dual}}^{(-f)}$ **严格由仅在其余 4 折上微调的 LoRA 适配器推理产生**！
   - 这从根源上消除了 `v2` 中 `R3` 在训练集比开发集虚高 `+10 pp` 的样本内记忆偏差，让下游 RL 仲裁器在训练时看到 100% 真实的折外误差分布！

---

### 3.5 模块五：三级成本感知反事实路由与无损早退强化学习（`SymGuard-RL`）

1. **三级分层调用前路由策略 $\pi_{\theta_1}(a_1 \mid s_{\text{pre}})$**：
   - 仅基于调用前零工具特征 $s_{\text{pre}}$（原图 `SFT-Cyclic` 概率熵、top-2 边距、循环一致性、解析出的参考系 $\mathcal{F}$ 与关系类别 $\mathcal{R}$），在三种动作间选择：
     - $a_0 = \text{Skip}$（成本 $c_0 = 0$，耗时 `~0.31s`）：直接输出原图 `SFT-Cyclic` 答案（如高置信度自我视角 `above/below` 或清晰原图题，彻底杜绝 *APC* 在自我视角 `-51 pp` 的强行变换损伤！）；
     - $a_1 = \text{Kinematic-2D}$（成本 $c_1$，耗时 `~1.1s`）：仅运行 2D 检测 + 姿态/选择器（适用于非刚性局部手性与 2D 画面定位）；
     - $a_2 = \text{3D UP-SymPL}$（成本 $c_2$，耗时 `~1.6s`）：运行 `DINO + Depth-Pro + Orient-Anything (+ Pose)` 生成三维符号投影画布（适用于三维他者视角、可见性、远近与朝向推理）。

2. **数学无损共识锁定短路早退（Lossless Consensus-Lock Early-Exit）**：
   - 当 $a_1 \neq a_0$ 获得符号几何预测 $g$ 与投影置信边际 $m_{\text{proj}}$ 后：若 $m_{\text{proj}} \ge \tau_{\text{lock}}$（目标明确位于不确定性楔形区之外）**且几何预测已与原图读出一致（$g == \arg\max p_{\text{raw}}$）**，由于共识守门掩码已数学锁定唯一合法输出为 $g$，系统**直接短路返回 $g$，无需再跑双流 VLM 后验四旋前向**！
   - 在不改变任何一个预测比特（**0.00% 精度损失**）的前提下，省去约 55%~65% 已调用题目的后验 VLM 开销，将端到端物理加速比从 `1.17×` 推升至 **`~1.7×–2.0×`**！

3. **共识守门下的反事实效用强化学习目标（对比严格同预算 `Matched-CE`）**：
   - 仅对未早退的分歧/低边际题目运行双流专家 $p_{\text{dual}}$ 与调用后仲裁器 $\pi_{\theta_2}(y \mid s_{\text{post}}, \mathcal{M})$；
   - 共识守门掩码 $\mathcal{M}$：高置信共识（$m_{\text{proj}} \ge \tau_{\text{lock}} \land g \in \{y_{\text{raw}}, y_{\text{dual}}\}$）锁定 $\{g\}$；仅当原图专家与双流专家**联合选中同一挑战者 $y'$ 且各自相对 $g$ 的概率优势均 $\ge \delta_{\text{veto}}$** 时开放双专家否决 $\{g, y'\}$；
   - 反事实期望效用目标（在同初始化、同五折 OOF 特征、同步数、同掩码下对比 `Matched-CE`）：
     $$\mathcal{J}(\theta_1, \theta_2) = \mathbb{E}\!\left[ \pi_{\theta_1}(a_0)\, r_{\text{raw}} + \sum_{m \in \{1,2\}} \pi_{\theta_1}(a_m)\Big( \sum_{y} \pi_{\theta_2}^{(m)}(y)\, \mathbb{I}[y=y^*] - \lambda_{\text{cost}} c_m - \lambda_{\text{veto}} \mathbb{I}[g_m = y^*](1 - \pi_{\theta_2}^{(m)}(y^*)) - \beta D_{\text{KL}}(\pi_{\theta_2}^{(m)} \,\|\, \pi_{\text{ref}}^{(m)}) \Big) \right] - \beta_r D_{\text{KL}}(\pi_{\theta_1} \,\|\, \pi_0)$$

---

## 四、 宽数据集适配与单卡 24 GiB 可行性详表

本服务器集群配备 `RTX 3090 (24 GiB)` 与 `RTX 4090 (24 GiB)` 及大容量共享 `/root/nas/`。经逐一核验，所有新增模型与五大基准均为公开开源资产，**无需任何付费商业 API 即可完成全部主实验**：

### 4.1 开源模型栈显存与延迟核算

| 组件角色 | 开源模型与 HuggingFace / 官方标识 | 参数 / 磁盘大小 | 单卡推理显存 | 单题均摊耗时 (4090) | 许可证与本地部署状态 |
|---|---|---:|---:|---:|---|
| 主力多模态基座 A（纵向继承） | `Qwen/Qwen3.5-4B` & `Qwen/Qwen3.5-9B` | 4B / 9B (~26 GB) | 8.2 / 18.0 GiB | ~0.31s (4旋循环) | 已在 `/root/nas/model/` 校验就绪 |
| 主力多模态基座 B（与 *SymPL/APC* 同基座对齐） | `Qwen/Qwen2.5-VL-7B-Instruct` | 7B (~15 GB) | ~15.2 GiB | ~0.42s (4旋循环) | Apache-2.0，可直接 `download_model.py` 锁定 SHA 下载 |
| 开放词汇目标检测 | `GroundingDINO-SwinT-OGC` | 172M (~0.7 GB) | ~0.9 GiB | ~0.09s | 已在本地缓存就绪 |
| 单目公制深度与内参估计 | `apple/DepthPro-hf` (*Depth-Pro*, ICLR 2025) | ~300M (~1.8 GB) | **~5.2 GiB** | ~0.35s | Apple Sample Code License，HuggingFace 公开可下 |
| 三维物体 360° 朝向分布估计 | `Viglong/Orient-Anything` (Large, ICML) | 305M (~1.2 GB) | **~3.8 GiB** | ~0.12s | Apache-2.0，原生输出方位/俯仰概率分布 |
| 人体与四足动物关键点拓扑 | `RTMW` (ONNX) + `AP-10K HRNet-W32` | ~90M (~0.3 GB) | ~0.4 GiB | ~0.06s | 已在 `/root/nas/model/` 校验就绪 |

> **单卡 24 GiB 调度策略**：感知阶段（`DINO + Depth-Pro + Orient-Anything + Pose`）总显存仅 **`~10.3 GiB`**，可全套同时常驻单张 24 GiB 显卡高速批量提取完公开三维与姿态几何缓存（带 SHA-256 盲封存）；推理与五折 LoRA 微调阶段单独常驻 `4B / 7B / 9B` VLM（`8–18 GiB`），全程零 OOM 风险！

### 4.2 五大跨领域视角与空间推理基准适配矩阵

| 基准名称 | 来源与出处 | 题量规模（评测集） | 覆盖视角与核心子类 | 为什么必须纳入？（对论文故事的战略价值） |
|---|---|---:|---|---|
| **1. `3DSRBench`** | `ccvl/3DSRBench` (ICCV 2025, MS-COCO + HSSD 真实/多视角场景) | **2,772 题**（含他者视角核心子集 ~1,500+ 题） | 真实世界 **Allocentric** `left/right`, `visibility (front/behind)`, `facing`, `height`, `multi-object` | **正面击败 *SymPL* 与 *APC* 的主战场**：*SymPL* 在真实图像 `facing (70.95%)` 与 `visibility (75.00%)` 因朝向估计错误严重掉点，我们的姿态-朝向融合 + 双流视觉否决将直接攻克该痛点！ |
| **2. `COMFORT` 系列** | `sled-umich/COMFORT` (ICLR 2025 Oral) & `AIRLABkhu/SymPL` (`COMFORT# / VI / Multi`) | ~1,600–2,400 题 | **Allocentric** 四分类（`left/right`, `closer`, `visibility`, `facing`）、**视错觉 (`VI`)**、**20 视角球面相机一致性 (`Multi`)** | 验证 `UP-SymPL` 在标准受控他者视角、大小视错觉干扰以及**跨 20 个相机方位角的一致性率**上保持/超越 *SymPL* 的强优势。 |
| **3. `COCO-Spatial` / `CV-Bench`** | `nyu-visionx/CV-Bench` (NeurIPS 2024, 2,638 题 2D/3D 空间) & `COCO-Spatial` (CVPR 2024) | ~1,200–2,638 题 | 真实图像 **Egocentric** `left/right`, `above/below`, `relative depth / distance` | **暴击 *APC* 与 `SAT` 的自我视角退化**：证明 `SymGuard-RL` 的三级路由器在自我视角不仅零退化（对比 *APC* `-51.8 pp` 崩溃），还能在遮挡/深度歧义题上按需调用 `Depth-Pro` 提分且省去 >60% 冗余调用！ |
| **4. `BLINK` 空间与多视角子集** | `BLINK-Benchmark/BLINK` (ECCV 2024, Parquet 805 MB) | 3 个空间子集共 **~750 题** | `Multi-View Reasoning`, `Relative Depth`, `Spatial Relation` | 检验跨相机双图视角对应（$\mathcal{F}_{\text{xview}}$）与零样本泛化能力，极大增强 CVPR/ECCV 审稿人认可度。 |
| **5. `MirrorQA` + `P5-CrossConsensus`** | 本项目已封存（ACL 2026 + 零 Gemini 同图双参考系集，建议抽 30 分钟补完 121 对人工核验升级 `evidence_verified=true`） | `1,107` Test + `121` 同图对（`457` 题） | **Articulated Body** 非刚性人体/动物局部手性 + **同图 Body $\leftrightarrow$ Screen 视角切换** | **我们对 *SymPL* 和 *APC* 的降维打击杀手锏**：复现确定性 *SymPL* 在此数据集上因“圆点质心抽象抹除肢体拓扑”导致的彻底失效（`~50%`），凸显 `SymGuard` 四参考系大一统的不可替代性！ |

---

## 五、 顶会级图表体系重设计蓝图（彻底告别简笔画）

### 5.1 四张核心视觉大图（Figures 1–4 工程规格）

1. **Figure 1（首页右上单栏或跨双栏视觉冲击 Teaser：《Why Open-Loop Symbolic Projection Is Not Enough》）**：
   - 采用**两张真实高清照片 + 真实渲染画布**的三行对比卡片：
     - *Case A（`3DSRBench` 真实街景自行车/人物 `facing` 题）*：上游 `Orient-Anything` 受斜视遮挡影响产生 $150^\circ$ 朝向反转 → *Keep it SymPL* 生成颠倒的纯黄/纯黑圆点图并丢弃原图，VLM 盲答错误（红色 `✗`） → **`SymGuard` 渲染带宽扇形斜纹不确定性区的 `UP-SymPL` 画布并保留原图双流输入，RL 触发视觉否决答对（绿色 `✓`）**；
     - *Case B（`P5 / MirrorQA` 同图双参考系非刚性人物/小狗题）*：*Keep it SymPL* 把小狗坍缩成单个黄点，完全无法回答“抬起的是左前爪还是右前爪”（`✗`） → **`SymGuard` 自动路由至运动学拓扑画布，同时答对同图他者/身体题与画面题（`✓`）**。
2. **Figure 2（跨双栏完整方法流水线大图，对标并超越 *SymPL* Fig. 2）**：
   - 左侧输入真实场景图与四类视角问题 → **Stage 1：四参考系语法解析与三级反事实路由（`Skip 0.3s` / `2D-Kinematic` / `3D UP-SymPL`）** → **Stage 2：多模态 3D 几何与姿态融合提取**（展示真实的 `Depth-Pro` 彩色深度图与 3D 点云视锥、`Orient-Anything` 极坐标角度分布玫瑰图 $\oplus$ `RTMW` 躯干法向融合） → **Stage 3：`UP-SymPL` 三区不确定性符号画布生成**（并排展示线性方向切分、环形距离/朝向切分、铰接骨架图元三种真实渲染画布） → **Stage 4：原图-符号双流耦合读出与共识守门/早退 RL 仲裁**。
3. **Figure 3（跨五大基准真实定性案例矩阵，4 行 × 5 列跨栏大图，对标 *SymPL* Fig. 4）**：
   - 5 列分别对应：`Allocentric Left/Right (3DSRBench)`、`Allocentric Closer (COMFORT#)`、`Visibility / Occlusion (3DSRBench)`、`Facing under Ambiguity (3DSRBench)`、`Same-Image Articulated Body & Screen Pair (P5)`；
   - 4 行依次展示：① 原图 + 问题文本；② `Qwen2.5-VL + SoM / CoT` 响应；③ `APC-Vis` 与确定性 `SymPL` 的渲染画布及失败原因标注；④ **`SymGuard` 的 `UP-SymPL` 不确定性画布、路由决策与正确输出**。
4. **Figure 4（定量机理三联图）**：
   - **(a) 误差源消解对比（直接对标 *SymPL* Fig. 6）**：展示在 `3DSRBench` 抽样错误分解中，`SymGuard` 如何将 *SymPL* 的 `Facing Direction Error` 与 `Detection/3D Position Error` 大幅压降；
   - **(b) 三维工具故障注入鲁棒性曲线**：横轴为朝向角扰动幅度（$0^\circ \to 180^\circ$）与错框率，纵轴为准确率——确定性 *SymPL* 呈断崖式下跌，而 `SymGuard-RL` 平稳保持高水平；
   - **(c) 准确率—常驻无缓存墙钟延迟帕累托前沿**：展示无损共识早退 + 三级路由实现 **`~1.8×` 物理加速**且精度全面领先。

### 5.2 六张核心实验表（Tables 1–6 布局）

- **Table 1（主表 A — 广义他者视角三维空间推理）**：在 `3DSRBench`（`left/right`, `visibility`, `facing`, `height`）与 `COMFORT#`（四子类）上，使用相同基座（`Qwen2.5-VL-7B` 及 `Qwen3.5-4B/9B`）全面对比通用开闭源 VLM、视觉提示（`CoT / SoM / SCAFFOLD`）、自我视角 3D 模型（`SpatialVLM / SpatialRGPT`）、他者视角基线（`SAT / APC-Num / APC-Vis / Deterministic SymPL`）与 **`SymGuard-RL`**。
- **Table 2（主表 B — 非刚性解剖手性与同图跨视角切换）**：在 `MirrorQA`（`1,107 test`）与 `P5`（同图 `Body / Screen / Pair`）上对比，定量证明确定性 *SymPL* / *APC* 在非刚性细粒度空间推理上的结构性失效，以及五折交叉拟合 + 多参考系训练彻底修复 `v2` 在 `P5` 本地轨上的域偏移（使 `Local SymGuard-RL` 在 `P5` 双题全对率上显著超越原图 `SFT-Cyclic`！）。
- **Table 3（主表 C — 自我视角不退化、视错觉与跨视角一致性）**：汇总 `COCO-Spatial / CV-Bench`（自我视角）、`COMFORT-VI`（视错觉）与 `COMFORT-Multi / BLINK Multi-View`（多视角一致性）结果，证明**单一模型横跨全视角无短板**。
- **Table 4（核心方法消融表）**：依次拆解 ① 姿态-3D 朝向贝叶斯融合、② `UP-SymPL` 三区不确定性楔形画布 vs 硬二值画布、③ 原图+符号双流耦合 vs 仅符号画布（*SymPL* 模式）、④ 五折 OOF 交叉拟合 vs 单次样本内特征、⑤ **`SymGuard-RL` vs 严格同预算 `Matched-CE`** 的各自净增益与 95% 配对置信区间。
- **Table 5（因果故障干预表）**：在 `3DSRBench` 与 `MirrorQA` 开发集上注入 `180° Azimuth Flip`、`Depth Inversion`、`Disjoint Wrong Box`、`Tool Removal` 四类因果故障，量化双流守门 RL 相对开环 *SymPL* 的抗毁伤能力。
- **Table 6（单卡常驻无缓存系统延迟与调用预算分解表）**：实测全调用 *SymPL*、`SymGuard (No Early-Exit)`、`SymGuard-RL (High)`、`SymGuard-RL (Balanced + Lossless Early-Exit)` 的调用分布（$a_0 / a_1 / a_2$ 比例）、平均耗时、`P50 / P95` 与物理加速比。

---

## 六、 分阶段可执行实验路线图（Stages `S0 → S6`）

后续启动代码与实验执行时，建议继续在新隔离分支工作区（如 `/root/nas/spatialframe_tasks/symguard-v3`，分支 `research/symguard-v3-<date>`，100% 保护已完结的 `ag-agent-v2` 与 `ag-agent-paper-v1`）按以下 7 个高内聚阶段推进：

1. **阶段 `S0`（3D 模型与五大公开基准固化封存）**：
   - 下载并 SHA-256 锁定 `Depth-Pro`、`Orient-Anything-Large`（及可选同基座 `Qwen2.5-VL-7B-Instruct`）至 `/root/nas/model/`；
   - 下载并标准化封装 `3DSRBench`、`COMFORT (# / VI / Multi)`、`COCO-Spatial / CV-Bench`、`BLINK` 空间子集至版本化只读目录，严格划分并封存校准/训练源与盲测封存索引（零重叠校验）；（可选）用 30 分钟完成 `P5-CrossConsensus` 121 对图像人工快速复核，生成 `p5_human_verified_v1`。
2. **阶段 `S1`（确定性 *SymPL* 基线复现与 `UP-SymPL` 姿态融合画布引擎实现）**：
   - 实现高保真 `SymPL` 复现管线与升级版 `UP-SymPL`（含 `Orient-Anything` $\oplus$ `RTMW/AP-10K` von Mises 朝向融合、解析投影边际 $m_{\text{proj}}$、三区斜纹不确定性楔形画布与铰接骨架图元渲染器）；
   - 在单卡上批量提取并封存各数据集的无金标公开 3D/2D 几何观测缓存与渲染画布，验证仅靠“姿态融合 + `UP-SymPL`”在 `3DSRBench` 与 `MirrorQA` 上相对原版 *SymPL* 的第一波无训练跃升。
3. **阶段 `S2`（多参考系平衡与五折交叉拟合 `OOF` 视觉-符号双流微调）**：
   - 构建涵盖 `Cam + Allo3D + Body` 及四类 3D/2D 故障扰动的训练语料（严格零评测集泄漏）；
   - 执行 **5-Fold Out-of-Fold** 双流 LoRA 微调，产出无样本内过置信偏差的折外双流循环池化特征库，验证 `P5` `Screen` 题域偏移彻底消除。
4. **阶段 `S3`（三级反事实路由与无损共识早退强化学习 `SymGuard-RL` vs `Matched-CE`）**：
   - 在完全相同的五折 OOF 输入、初始化、步数与共识守门掩码下，训练三级路由+仲裁策略 `SymGuard-RL` 与严格同预算 `Matched-CE`；
   - 检验预注册验收门禁：**不仅在全端点显著胜出 `Matched-CE`，而且在清洁集上追平乃至超越 100% 调用硬投影规则（彻底消除 `v2` 混合轨 `-1.93 pp` 遗憾）！**
5. **阶段 `S4`（五大基准全分母盲封存一次性终评与因果故障干预）**：
   - 先封存 `blind/seal.json`，后一次性开封计分 `3DSRBench`、`COMFORT`、`COCO-Spatial / CV-Bench`、`BLINK`、`MirrorQA + P5` 全部主表及 `180° Azimuth Flip / Depth Swap / Wrong Box` 故障干预表，运行独立标量复算器生成 2,000 次配对 bootstrap 95% CI。
6. **阶段 `S5`（单卡常驻无缓存三动作+无损早退物理延迟实测）**：
   - 实测全调用 *SymPL* vs `SymGuard-RL (High / Balanced + Consensus Early-Exit)` 的逐题同步墙钟耗时与 `~1.8×` 真实物理加速比。
7. **阶段 `S6`（顶会级真图+3D 投影复合插图自动渲染与 CVPR/ACL 论文终版编撰）**：
   - 用自动化渲染管线输出真图 + `Depth-Pro` 3D 视锥 + `UP-SymPL` 画布复合矢量大图 `Figure 1–4` 与 `booktabs` `Table 1–6`，撰写并逐页视觉终审全新 `SymGuard` 顶会论文正稿。

---

## 七、 双栖投稿叙事适配建议（CVPR / ICCV / NeurIPS vs ACL / EMNLP）

本框架在题目与章节重心上天然支持**视觉顶会**与**自然语言多模态顶会**无缝切换：
- **若投递 CVPR / ICCV / NeurIPS**（正面接棒 CVPR *Keep it SymPL* 与 ICCV *APC / 3DSRBench*）：
  - 建议标题：***Beyond Crisp Dots: Uncertainty-Propagated Symbolic Projective Layouts and Counterfactual Routing for Perspective-Aware Spatial Reasoning***
  - 叙事重心：主打三维视觉投影几何（姿态-朝向流形融合、3D→2D 不确定性传播画布 `UP-SymPL`、闭环原图-符号双流抗毁伤）以及跨 5 大 3D/多视角基准的全面 SOTA 与 `1.8×` 物理推理加速。
- **若投递 ACL / EMNLP 主会长文**（接棒 ACL *MirrorQA*、`SpaRE` 与 ICLR *COMFORT*）：
  - 建议标题：***SymGuard: Grounding Spatial Frames of Reference via Uncertainty-Aware Symbolic Projection and Counterfactual Visual-Symbolic RL***
  - 叙事重心：主打自然语言空间参考系形式语法（自我/他者/内禀解剖/跨视角四参考系语义消歧）、语言指令到符号几何布局的可验证接地，以及反事实强化学习在工具不可靠条件下的认知仲裁机制。

---

## 八、 核心参考资料与开源资产锚点

1. **Keep it SymPL**: Jaeyun Jang et al., *Keep it SymPL: Symbolic Projective Layout for Allocentric Spatial Reasoning in Vision-Language Models*, CVPR (本地参考件：[Keep it SymPL.pdf](file:///root/nas/spatialframe/docs/paper_acl_frameguard_v2/Keep%20it%20SymPL.pdf)；官方代码：`https://github.com/AIRLABkhu/SymPL`)。
2. **APC**: Phillip Y. Lee et al., *Perspective-Aware Reasoning in Vision-Language Models via Mental Imagery Simulation*, ICCV 2025 (`arXiv:2504.17207`；代码：`https://github.com/KAIST-Visual-AI-Group/APC-VLM`)。
3. **3DSRBench**: Wufei Ma et al., *3DSRBench: A Comprehensive 3D Spatial Reasoning Benchmark*, ICCV 2025 (`arXiv:2412.07825`；数据集：`https://huggingface.co/datasets/ccvl/3DSRBench`)。
4. **COMFORT**: Zheyuan Zhang et al., *Do Vision-Language Models Represent Space and How? Evaluating Spatial Frame of Reference Under Ambiguities*, ICLR 2025 Oral (`arXiv:2410.17385`；数据集：`https://huggingface.co/datasets/sled-umich/COMFORT`)。
5. **Depth-Pro**: Aleksei Bochkovskii et al., *Depth Pro: Sharp Monocular Metric Depth in Less Than a Second*, ICLR 2025 (`https://huggingface.co/apple/DepthPro-hf`)。
6. **Orient-Anything**: Zehan Wang et al., *Orient Anything: Learning Robust Object Orientation Estimation from Rendering 3D Models*, ICML 2024 (`https://github.com/SpatialVision/Orient-Anything`)。
7. **CV-Bench & BLINK**: Peter Tong et al., *Cambrian-1 / CV-Bench*, NeurIPS 2024 (`https://huggingface.co/datasets/nyu-visionx/CV-Bench`)；Xingyu Fu et al., *BLINK: Multimodal Large Language Models Can See but Not Perceive*, ECCV 2024 (`https://huggingface.co/datasets/BLINK-Benchmark/BLINK`)。
8. **本项目既有基础**：`FrameGuard v2` 封存报告与代码（[ag-agent-v2](file:///root/nas/spatialframe_tasks/ag-agent-v2) 分支 `research/ag-agent-v2-20261213`，提交 `6d0359d5`）及主仓归档 [paper_acl_frameguard_v2](file:///root/nas/spatialframe/docs/paper_acl_frameguard_v2/README.md)。
