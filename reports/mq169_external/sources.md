# MQ169 · 外部数据与接口核对

2026-12-30。依据公开论文、作者代码、项目主页及目录响应核对数据身份。这里只记录可核实的发布和接口。下载状态、版本及运行结果以[主报告](README.md)为准。

## 哪套原题对应当前研究

[Jiahang Zhang 等的论文](https://arxiv.org/abs/2612.30357)在 [§3.1](https://arxiv.org/html/2612.30357v1#S3.SS1) 报告图像部分为 2,942 张图、3,299 道人物自身左右二选，含动作与姿态。论文描述的整体规模不能当作抬高、伸直、弯曲等特定问题的样本量。

通过[首作主页](https://jhang2020.github.io/)、[作者代码主页](https://github.com/jhang2020)、GitHub 仓库检索及 Hugging Face 目录交叉核实。[论文号](https://github.com/search?q=%222612.30357%22+in%3Areadme&type=repositories)和 [Spatial Latent Prompt](https://github.com/search?q=%22Spatial+Latent+Prompt%22+in%3Areadme&type=repositories) 各返回一个论文收录库。按首作账号检索 LR-Bench 未发现目标项目。这些查询只覆盖当时索引可见内容。未能确认 LR-Bench-Img 官方数据清单、代码、SLP 权重及各项授权。无法取得无答案题文，不能据此断言从未发布。

|容易混淆的名称|核对依据|
|---|---|
|[Gnociew/LR-bench](https://huggingface.co/datasets/Gnociew/LR-bench) 和 [pailchen/LR-bench](https://huggingface.co/datasets/pailchen/LR-bench)|两个目录都标记为 reviewer-assignment，文件清单为两份论文与审稿人评价文件。[RATE](https://arxiv.org/html/2601.19637v1) 明确指向前者。|
|[materialyze/mlip-lr-benchmarks](https://huggingface.co/datasets/materialyze/mlip-lr-benchmarks)|目录列 Au-MgO 与 cp_dimer 压缩包，未匹配视觉问答。|
|[whyawait/lr-bench](https://github.com/whyawait/lr-bench/commit/471ecefc1c83e94f100bbbec0805796d3d1ce099)|提交文件在 gamemodes/bench，无法对应目标作者和数据定义。|

## 能定位到哪一步

[Caltech 发行页](https://www.vision.caltech.edu/~mronchi/projects/RelativePose/)给出 [Relative Depth LSP v1.0 标注包](https://www.vision.caltech.edu/archive/ronchi_matteo/projects/RelativePose/Dataset/relative_depth_lsp_v1.json.zip) 和作者代码，页面明示代码与数据为 MIT。说明中每图随机五对关节，每对五人强制作二选，任务定义是从相机看哪个关节较近，没有等距选项。模型输入不需要投票、风险或置信度。该证据仅对应人工关节远近。

作者[标注下载清单](https://github.com/matteorr/rel_3d_pose/blob/dcb9838bfc575d267a99998982ba756f073bc5d8/mturk_data/readme.md)还指向 [CaltechDATA 正式记录](https://data.caltech.edu/records/4jfvz-7bg10)，DOI 10.22002/D1.20096。旧文件链接已返回 404，记录页保留[合并标注压缩包](https://data.caltech.edu/records/4jfvz-7bg10/files/relative_depth_lsp_v1.json.zip)。发布方列出该文件的 MD5 为 `028d63eed6f0b37001f48cda0f2dc078`。只使用这个 JSON 文件，不打开同目录的序列化对象、逐人投票包或模型输出。

原版 [LSP 论文第 7 页](https://bmva-archive.org.uk/bmvc/2010/conference/paper12/paper12.pdf#page=7) 介绍了 Flickr 图源和划分。[原图主页](https://sam.johnson.io/research/lsp.html) 在本次检查时不可达。[第三方重传说明](https://huggingface.co/datasets/LiuRunky/Leeds_Sports_Pose/blob/main/README.md) 未为全部图像提供可核对的原始授权链。本次未将标注许可直接用于原照片，未下载该重传。图像裁剪与坐标版本、是否统一采用人物自身的左右仍需与实际发行核对。

### 配对与符号

[原论文式 2](https://arxiv.org/pdf/1805.06880#page=4)中 −1 表示前一关节较近，+1 表示后一关节较近。复核作者代码版本 `dcb9838bfc575d267a99998982ba756f073bc5d8` 的三处对应关系。

1. [数据读取器](https://github.com/matteorr/rel_3d_pose/blob/dcb9838bfc575d267a99998982ba756f073bc5d8/src/data_loading/lsp_dataset.py#L24-L69)以 joint_names 查表重排，直接使用从 0 起的 kp0、kp1。标签按 2 × label − 1 映射。[关节表](https://github.com/matteorr/rel_3d_pose/blob/dcb9838bfc575d267a99998982ba756f073bc5d8/src/data_formats/misc.py#L23-L32) 规定 14 个名称。首轮清点只读取标识、划分和关节索引，不转换真实标签。
2. [计分代码](https://github.com/matteorr/rel_3d_pose/blob/dcb9838bfc575d267a99998982ba756f073bc5d8/src/lsp/test_lsp.py#L111-L121) 用深度坐标较小代表较近。其相等时归到后一关节。我们的[冻结深度算子](../../scripts/mq79_axis.py) 使用相对深度图，数值较大表示较近。原图与翻转恢复图各在候选周围取中位数，要求符号非零且相同，否则不使用该证据。后续比较必须区分原始二选计分和本方法的未答。
3. [关节接口](../../scripts/mq169_joint.py) 将给定顺序按横坐标排序后，按各自顺序映回原来的两个位置。原图像素坐标从 0 起。给定位和自动定位不能借用彼此的排序。自动定位用 COCO133 膝 13/14、踝 15/16、腕 9/10，保留原有 0.5 置信、图内、横坐标不同和间距至少 max(8 px, 0.035 × 短边) 的约束。真实数据接入前须核对坐标转换。

### 原法与单关节的区别

[现有 Full](../../scripts/mq138_policy.py) 对手不调用深度。腿的[测量中心](../../scripts/mq122_policy.py)为膝踝中点，足为脚跟与趾部中心的中点，见[端点和缺失规则](../../scripts/mq31_chains.py)。用单膝或单踝核实排序会改变图像采样位置。能否近似原方法须按相同图像和姿态实测。见[训练归档核对](compatibility.md)。
