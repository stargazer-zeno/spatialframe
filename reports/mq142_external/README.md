# MQ142 · 外部原生问答能验证姿态辅助的哪一部分？

本页供后续实验选择外部来源及复现无答案检查。承接[原研究计划](../../docs/plan/human_centric_spatial_reasoning_v1.md)、[先前资料调查](../mq101_audit/sources.md)和[本轮执行前方案](protocol.md)。2026-12-29 复核。没有新模型前向、分数、训练或测试集选参。当前连接仍在 SSH 握手时超时，[MQ141 的 21 题单卡短测](../mq141_smoke/README.md)没有新运行目录。

**主要判断**　OmniSpatial 训练部分找到 173 道人体侧别原题，其中 139 张图同时具备两种视角措辞的方向题。值得用于研究同一人物在不同提问下的参考系判断。现有二选入口在这里不会调用姿态。即使只解决格式问题，现有局部测量、投影和补测三项改动也没有可作用的题。不能用这批题论证 Full 比前版 M 更强。

**另一个实质风险**　旧 HICO 训练图片与原版 MirrorQA 有 4 对高度近似，包含当前开发集的两张图。已保存私有候选对和影响分组。后续评估 HICO 迁移时要标注接触史，维持官方分母，另列排除同源组的敏感性分析。没有更改历史划分、题目、模型或分数。

## 1　直接核验的训练题

[作者仓库](https://github.com/qizekun/OmniSpatial#dataset)区分训练探索与测试榜单。[发布快照](https://huggingface.co/datasets/qizekun/OmniSpatial/tree/6691f3288bb1ff207d6ead4d841b505de08a6fd8)中的训练 ZIP 长 6,835,246,583 字节。本次只读取 ZIP 目录所需的 1,289,840 字节及训练清单所在的 141,135 字节，合计 1,430,975 字节。未下载图片、完整压缩包或测试包。训练清单本身含标签，在内存中按白名单投影，未保留、打印或计数答案。搜索结果曾出现公开示例及作答，隔离于模型开发和评估。

原始题号单独使用只得到 4,339 个键。使用官方[评估入口](https://github.com/qizekun/OmniSpatial/blob/main/api_eval.py)的任务类型和题号复合键，可唯一定位 6,902 条记录。按任务目录与题号前缀映射，全部存在相应图片成员，排除系统附带条目后共 5,127 张，其中 996 张被多道题引用。原生四类的题数如下。

|类别|训练题数|
|---|---:|
|Perspective_Taking|3079|
|Spatial_Interaction|2564|
|Complex_Logic|1180|
|Dynamic_Reasoning|79|

每条记录保留四个槽。按非空内容计，有 4,582 条四项、312 条三项、2,004 条两项和 4 条全空。以下按互斥顺序检查能否进入现有 [MQ139](../../scripts/mq139_native.py) 策略。没有将空槽、重复槽或列表形式的问题自动修复为二选题。

|按顺序判定|记录数|
|---|---:|
|题干为列表|182|
|其余存在空题干或空选项|2146|
|题干和槽位有效，原始四选|4574|
|现行姿态入口可直接处理|0|

**可独立识别的候选**　按原始英文题面检查以 Which hand、Which foot 或 Which leg 开头的问题。严格前缀命中 172 道手题、1 道脚题、0 道腿题。换一种筛选法，单独用原始选项中左、右、无法判断、无法判断的排列筛查，所得 173 个复合 ID 完全相同。全部标记为 Perspective_Taking 下的 Egocentric，题干无显式左右词。它们只出现于训练清单。这里的标签是发布者的任务名，不足以确定拍摄机位。

[官方代码](https://github.com/qizekun/OmniSpatial/blob/main/api_eval.py)逐槽分配选项字母，直接作答路径将首字符与目标字母比较。两个措辞相同的槽位必须保留，重复文字不意味着评分端合并两项。未来应同时保留四个字母分数、解析失败和未知响应，明确区分未答与选择未知。没有依据把题目改成二选一，或对标签位置作任何假设。该代码中的其他评测模式有单独的解析逻辑，不能混用指标。

## 2　同图三题提供了什么证据

173 张图片中 34 张只有一道侧别题，其余 139 张还各有一道 Allocentric 题和另一道 Egocentric 题。共涉及 451 道原题。图片键和目录项的字节长度与 CRC 组合在这 173 张图上均无复用。原始图片可能来自同一场景或其不同裁剪，独立来源数量仍未知。

下列为发现同图组后新增的措辞检查。先查看四组无答案训练题，再做全量描述。没有计算预测或挑选有利样本。人称名词用固定的十个英文单数词粗筛，规则见[脚本](../../scripts/mq142_pairing.py)。

|同图检查，分母为 139|组数|
|---|---:|
|三题出现同一个且唯一可识别的人称名词|131|
|相机题出现 camera|139|
|相机题出现 facing|96|
|另一视角题出现 facing|107|
|另一视角题出现 looking|32|
|两道方向题都出现 facing|72|
|两道方向题选项内容相同，允许排列不同|1|
|选项内容和顺序都相同|0|

按去重后的方向选项交集计，共享 0、1、2、3、4 个方向的组数依次为 1、35、70、32、1。不能按字母或表面措辞定义跨题一致性。同一个称谓也不能证明指向同一个人，视线和身体朝向可能不同。此次没有独立标注支持把这 139 组当作逐步真值。

**可推翻的假设**　如果姿态提供的是可迁移的人体左右映射，在控制同图、相同模型和原生选项后，整套姿态辅助相对原图直答的收益应当仍能观察到。另一个解释是方法主要消除了答题位置偏好。后续须先固定主体、方向语义和原序对照，在单题输入彼此隔离的条件下，比较 D1、计费相同的双序或多次直答、匿名标记和姿态方案。禁止用另一道题的答案决定方法。申明外部效果前还需未暴露的评估材料与使用权限。

## 3　跨库来源与泄漏风险

对 [MQ57、MQ60、MQ87 三批](../mq101_audit/sources.md) 422 张训练侧 HICO 图计算指纹，覆盖 112、242、68 张。对比原版 MirrorQA 5,549 条图像记录的全部 5,518 份不同文件，包含被后续去重流程移出的图片。另以 MQ139 封存组键复核当前 3,910 条无答案输入对应的 3,909 份不同文件。只按原版划分和在用输入清单归属，不用旧清理表里的重分配列判断评测曝光。

沿用 [MQ139](../../scripts/mq139_overlap.py) 的候选条件。先比文件和同尺寸 RGB，再用 64 位差异哈希，Lanczos 距离至多 5、默认重采样距离至多 4 或任一镜像方向距离至多 4 即入选。独立按位段召回再逐位复核。直接两种距离均命中下表四对，镜像、同字节与同尺寸精确像素均未命中。附加校验将两幅 RGB 图均缩放到 128 × 128，对全部通道求相关系数与平均绝对差（0–255）。不按该相似度调门槛。

|HICO 批次|MirrorQA 原划分|现行输入|两种直接距离|RGB 相关|平均绝对差|
|---|---|---|---:|---:|---:|
|MQ60|val|dev|1 / 0|0.999793|0.846|
|MQ60|train|未纳入|0 / 0|0.999768|1.432|
|MQ87|val|dev|0 / 0|0.999831|0.765|
|MQ87|train|未纳入|0 / 0|0.999501|1.181|

四对均应保守视为同源候选。当前开发集有两条暴露，按原图、近重复和再加题面关联扩展后均为两条。MQ60 这批曾参与拟合，MQ87 有按条件筛图经历。结论限定于这 422 张图。当前训练和测试没有命中，不能据此排除其他来源或裁剪关系。也不能由图像重合推出测试标签已用于训练。

**OmniSpatial 跨库检查限度**　5,127 个 PNG 目录项只有 5,060 个不同的文件长度与 CRC 组合。与 MirrorQA 的 5,518 份文件及 HICO 的 422 份文件比对，没有同长度且 CRC 相同的候选。这项检查只能排查字节相同的文件。原图未取，像素、重编码、裁剪和真实来源均未比对。训练侧字符串题干与 MQ139 的三份输入按完全一致比较均为零，未比较题义。没有证据可以宣称数据独立。

## 4　其他可用来源与准入边界

**首选仍是保留原任务的问答。** [OmniSpatial 数据卡](https://huggingface.co/datasets/qizekun/OmniSpatial/blob/6691f3288bb1ff207d6ead4d841b505de08a6fd8/README.md)标记 Apache-2.0，[作者页](https://github.com/qizekun/OmniSpatial#dataset)单列测试包 CC BY-NC 4.0 和多种底层图源。不能把仓库标记外推为全部图像的训练授权，也未确认测试侧有相同类型题目。保留训练题作为接口检查，测试包保持未读。

**最有用的局部对照**　验证左右手定位是否可靠，可以优先考虑 EgoHome。[固定修订](https://huggingface.co/datasets/PerceptronAI/EgoHome/tree/9389a47fb86e04d2c4f00e11dab57f45fce37fa1)公开索引中有 137 个测试视频，按文件名前缀分为 46 组，最多一组 12 段。仅核对文件名，未读取视频和答案清单。分组数与[论文](https://arxiv.org/html/2612.08218v1)的来源描述相符，仍须核实分组映射，不能把每帧当成独立样本。区分机器初始化和后续人工校核。[官方离线评分](https://github.com/perceptron-ai-inc/egohome_public_release/blob/main/egohome/evaluate.py)提供无需外部裁判的模式，可核对第一人称手框与分侧动作。[使用说明](https://github.com/perceptron-ai-inc/egohome_public_release#license)区分企业评估发表和商业训练。若只测手框，需要单列任务、代价和机位差异，无法代替问答。

下表是文献及发布说明核查，没有据此下载新的图像、视频或标注包。

|来源|可提供的证据|暂缓或限定理由|
|---|---|---|
|[IMPACT 数据卡](https://huggingface.co/datasets/KratosWen/IMPACT/blob/main/README.md)与[官方任务](https://github.com/Kratos-Wen/IMPACT/blob/main/docs/BENCHMARK.md)|分侧动作分割，可按参与者留出|须区分基准清单和修订后总量。同步视角归到同一试次，先核对非商业许可。|
|[Hands23](https://github.com/ddshan/hands23_data#download-and-unzip)与[论文](https://papers.nips.cc/paper_files/paper/2023/file/612a7948f3294a02a63d970566ca8536-Paper-Conference.pdf#page=3)|手、接触、物体的局部检查|[补充材料第 23、28 页](https://proceedings.neurips.cc/paper_files/paper/2023/file/612a7948f3294a02a63d970566ca8536-Supplemental-Conference.pdf#page=23)说明 COCO 部分来自 2017 train，再按 80/10/10 划分，手之间没有配对。须独立确认归属、底图重合及标注和原图许可。|
|[COCO-WholeBody](https://github.com/jin-s13/COCO-WholeBody#terms-of-use)和[RefHuman](https://github.com/bo-miao/RefHuman#-refhuman-dataset)|人物关键点、掩码或指代|同属 COCO 不能推定交集。若靠待评左右侧确定匹配会导致循环验证。|
|[SingleQuery-BHOI](https://github.com/LGECTO-AIL-VIL/SingleQuery-BHOI-Dataset#download)与[论文](https://arxiv.org/pdf/2609.12155#page=10)|分侧接触、目标框匹配|已有训练侧接触史。接触可能涉及本人、他人及物体，不能当作抓持。先核对[使用条款](https://github.com/LGECTO-AIL-VIL/SingleQuery-BHOI-Dataset/blob/main/LICENSE-DATA.md)。|
|[ChildPlay-Hand](https://zenodo.org/records/14958923)及[生成代码](https://github.com/idiap/childplay_hand/blob/main/src/utils/generate_hand_bbox.py)|持物动作|由腕、肘推导的框不能充当独立手框真值。|
|[HOI-QA](https://github.com/Sid2697/HOI-Ref/blob/main/hoiqa_dataset/HOIQA_README.md)、[LR-Bench](https://arxiv.org/html/2612.30357v1)、[Spatial-MM](https://github.com/FatemehShiri/Spatial-MM)|保留原生提问的候选|分别缺少已核实的底层视频相交清单、固定可复现发布、明确可用划分与许可。|

## 5　后续顺序

优先按 [MQ141](../mq141_smoke/README.md) 检查 21 题短测的实际任务状态。GPU 可用时完成独立单卡验收。等待资源期间，使用已投影的 OmniSpatial 训练输入检验一个尽量小的四选接口，原题原选项原序，严格保留 C、D 和未答处理。先验证同图三题的文字指代、方向定义和来源分组，不能从邻题取得答案。不用新题补样本，不把训练诊断计入独立评测。

当前即使很小的正向差值也可以登记为探索线索。必须保留完整分母、平局、负差、配对不确定性和相同预算对照。当前没有可报告的新增模型效果。

## 6　复现与索引

基础提交 `77bd7c082392d0315c9321ac5c54cf519e854f52` 加本目录对应的脚本。Python 3.10.21、NumPy 2.2.6、Pillow 10.4.0，单线程，无抽样种子。合成测试可独立运行。实图复核须另备原版图像根 ASSETS 及四份以任务号命名的历史档案目录变量，不能只从 Git 恢复。RUN 指向不存在的本机私有目录。前两项网络读取只涉及官方训练包。EGO_META 应指向本轮 EgoHome API 原始索引快照，SHA-256 为 `8b76ba8f88c8932f832a18995f11f2e02800f1d9e6694c136df5abf7e6d6f739`，来自[公开索引](https://huggingface.co/api/datasets/PerceptronAI/EgoHome)。计数器等字段可能变化。新快照即使修订相同也须单独留档，后续固定摘要校验会拒绝不同版本，不能覆盖原始记录。

~~~bash
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s tests -p 'test_mq142*.py' -v
mkdir "$RUN"
python -B scripts/mq142_range.py "$RUN/inventory"
python -B scripts/mq142_manifest.py "$RUN/inventory" "$RUN/omni"
python -B scripts/mq142_cross.py "$ASSETS" "$MQ139" "$MQ57" "$MQ60" "$MQ87" "$RUN/inventory" "$RUN/cross"
python -B scripts/mq142_scope.py "$RUN/omni" "$RUN/inventory" "$MQ139" "$EGO_META" "$RUN/bindings"
python -B scripts/mq142_verify.py "$RUN" "$MQ139" "$RUN/checked2"
python -B scripts/mq142_pairing.py "$RUN" "$RUN/paired2"
cmp "$RUN/cross/cross.json" reports/mq142_external/cross.json
cmp "$RUN/bindings/scope.json" reports/mq142_external/scope.json
cmp "$RUN/checked2/review.json" reports/mq142_external/review.json
cmp "$RUN/paired2/pairing.json" reports/mq142_external/pairing.json
~~~

- [mq142_range.py](../../scripts/mq142_range.py) 按固定修订、文件总长和字节范围读取训练 ZIP 目录，保留成员、长度、CRC 与读取摘要。
- [mq142_manifest.py](../../scripts/mq142_manifest.py) 验证训练清单的成员名、偏移、解压长度和 CRC，仅保留无答案输入投影。
- [mq142_scope.py](../../scripts/mq142_scope.py) 从投影、目录、MQ139 和 EgoHome 公开文件名生成[兼容性统计](scope.json)及私有候选键。
- [mq142_cross.py](../../scripts/mq142_cross.py) 比较原版 MirrorQA 和三批 HICO 训练图片，生成[交叉结果](cross.json)与私有候选清单，另核对 OmniSpatial 文件大小与 CRC。
- [mq142_verify.py](../../scripts/mq142_verify.py) 用位段索引复算近重复，按原生选项独立计数，输出[核查汇总](review.json)、私有分组标记与同图问题索引。
- [mq142_pairing.py](../../scripts/mq142_pairing.py) 统计同图三题的措辞和选项交叉，输出[描述统计](pairing.json)和私有逐组记录。
- [test_mq142_external.py](../../tests/test_mq142_external.py) 用合成 ZIP、原生选项、视角词和指纹核验范围限制、非输入字段过滤与匹配。

|产物|SHA-256|
|---|---|
|omni/seal.json|`412ec1ebd1055c8fd4412f175f1d9efb7c2dbbe108e19e8dda35ff8bd329ee37`|
|cross/seal.json|`b4f18b834568a76117925fc12b5b02a9a6dcaf5b31e99393e1269cd5a726e46f`|
|bindings/seal.json|`44f6ab5867bd2471b08b5458f6431f732e6454407efe24d99a87eb9554c2f530`|
|checked2/seal.json|`f7d6f435dc83d3351d8f101c1a37fcfec0036d6c951bbe0d316bc6624993f81f`|
|paired2/seal.json|`c9289dbd32c996debc571897f882f597d0e145b48c6f454d7c1078c1a9104770`|
|cross.json|`74bec9b2e5d92ff2b35c2b636db9ee181ec37afeecdb1fb5f070a352331e794c`|
|scope.json|`d7445561b9c75bcfedfc2ab84b11c44f30ea8aeae16c79b99cd3d9ff7cb1c54c`|
|review.json|`c09e5f87968f730e691147dcc7e0448e83e2f6e107697735ef3189fb573ed3f5`|
|pairing.json|`dfa2d235d376ec2c02f8dc4f7f36f3d3b08bff7d87efc6c5d7a3deae9a4de70c`|

首次目录读取受跳转响应大小影响，调整传输上限后仍逐段核验最终 206 范围与长度。合成测试发现问号紧接手部名词时独立计数器解析失败，修复后私有逐组记录、图像分组和全部统计保持逐字节一致。新增 10 项及包含它们的 1,682 项 MQ 回归通过。全仓 2,553 项中有 9 个与上一阶段一致的环境错误，6 个缺少外部联合证据，3 个涉及旧存储访问权限。
