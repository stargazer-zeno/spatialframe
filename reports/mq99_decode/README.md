# MQ99 · 外部解码与模型合成的同信息对照

**2026-12-28 已完成单卡推理与复算。** 先读[实测结果与方法取舍](results.md)。本页保留[冻结方案](protocol.md)的复现入口和 12 月 27 日离线预检记录。所有原题属于已用于方法开发的 MirrorQA 训练部分。

## 发现与边界

[MQ91](../mq91_internvl/README.md) 中，原图双序直答 316/609，使用匿名环选动作后按逐图姿态解码 408/609，提前告知姿态对应关系再选环 414/609。三者的视觉信息和回答词不同。后两组都在模型之外完成身体左右换算，无法判断模型自己能否完成这一步。

我们在原来有双候选的 435 题上，重新对齐了两套提示交换红蓝环前后的身体侧别。[历史换色检查](controls.json) 只读封存的旧分数，没有重新看图推理或读答案。

|原提示|换色后同侧|换色后相反|有未答|
|---|---:|---:|---:|
|L 匿名标记|337|98|0|
|E 提前给出左右对应|314|121|0|
|E 手|156|28|0|
|E 脚|97|71|0|
|E 腿|61|22|0|

**265 题在两套提示下都经得起换色，其中 13 题两种提示却给出相反侧别。** 两个相反的答案不能同时正确。这给出一个具体反例，说明仅奖励换色一致会同时接受相互冲突的预测。由此既不能指定哪一个模型判断错了，也不能用 13/265 估计任一方法错误率。显式提示的脚题有 71/168 换色翻转，分层数字只作描述，主实验仍覆盖完整 609 题。

若同信息对照通过，后续目标应区分标记名称变换、动作位置和人物身份。保留选项与标记变换一致性作为约束，先要求独立证据能验证中间变量。用终答配合工具身份反推动作再监督同一工具，会引入循环验证。[MQ82](../mq82_paths/README.md) 展示了两步同时出错仍得到正确终答的风险。当前没有批准新的训练或数据采集。

## 怎样保证对照有意义

同一张图和同一张红蓝姿态表下分别问两个 A/B 问题。X 的选项写颜色，模型选中后从表里换算身体左右。M 的选项直接写身体左右。每次改变配色都更新表格。每组在同一次配色下都分别让 A 对应人物左和右，成对放入同一推理批次。模型实际接收的上下文相互独立。

- [CPU 核验](summary.json) 已检查 870 张渲染图与 MQ91 的像素一致。1,740 对输入的长度均相等，逐对只有两个选项词元不同。每臂 1,740 个新输入，2,810,900 个上下文词元，其中视觉词元 2,637,824 个。共用的回退另外复用 348 个原始输入，510,462 个词元。旧 E 请求输出颜色，缓存中其他词的分数不等于本轮 A/B 结果。
- 已复算 MQ91 的 1,218 份双序直答读数。将同一份 E 证据分别按两套选项作等价重编码，435 题均精确还原。加上 174 个回退后，用模拟目标跑通 609 行计分流程，决策分歧为零。这项[负对照](rehearsal.json)只测符号、回退和聚合。没有向新实验写入模拟推理记录。
- 真实推理时每条输入再核对离线词元指纹。先跑 7 题共 56 个输入，每题抽一对并轮换配色和 A 所在侧，核对原生前向、单序读出及批量结果。通过后采集 435 题，含试跑题重测。预计主批有 320 个八序列批次、230 个四序列批次，最长 3,440 个词元。每题只编码两个图像视图。两种方式合计 5,152 个视觉切块，不含单序核验。
- 计分前先封存决策和无标签分歧上界。按 176 个连通组重抽，另报去掉历史错配边的 484 组。门槛为至少净增 31 题、主区间下端大于零、去掉任一主组后仍净增、两种单配色和两个单一选项朝向上均净增。额外报告固定另一轴的逐格翻转，防止平均值掩盖抵消。即使通过，也只能说明两种回答接口的实测差异。M 可能绕开表格，选项语义也会影响模型。
- 当时 16 个离线测试及全部 1,246 个 MQ 测试通过。全库共 2,117 个测试，仍有 6 项外部文件缺失和 3 项旧路径权限错误，错误与上轮相同。当天未能连接 GPU。

## 复现与交接

需要 [MQ91](../mq91_internvl/README.md) 的私有输入、原始训练推理指针和封存解码，以及对应的 MQ16 训练清单、原始训练图像和固定版本 InternVL3.5-8B。CPU 检查使用 Python 3.10.21、NumPy 1.26.4、Pillow 10.4.0、Transformers 4.57.3。仅有 Git 无法还原历史模型输出。模型版本见 [MQ91 适配器](../../scripts/mq91_backend.py)。从仓库根目录启动，传入已核验的本地目录。保留 ready 和 wire 为同一父目录下的兄弟目录。

~~~bash
set -eu
python -B -m unittest discover -s tests -p 'test_mq99*.py' -v
: "${MQ91_RUN:?set the original run root}" "${MQ16_RUN:?set the original training manifest root}"
: "${IV_MODEL:?set the verified local InternVL3.5-8B root}" "${MQ99_OUT:?set a fresh persistent directory}"
mkdir "$MQ99_OUT"
python -B scripts/mq99_prepare.py "$MQ91_RUN" "$IV_MODEL" "$MQ99_OUT/ready"
python -B scripts/mq99_wire.py "$MQ91_RUN" "$MQ99_OUT/ready" "$IV_MODEL" "$MQ99_OUT/wire"
~~~

以下步骤需一张已授权的独立可见 GPU。本页不将命令示例记作运行结果。

~~~bash
set -eu
python -B scripts/mq99_capture.py "$MQ91_RUN" "$MQ99_OUT/ready" "$IV_MODEL" "$MQ99_OUT/raw"
raw_sha=$(sha256sum "$MQ99_OUT/raw/capture/seal.json" | cut -d' ' -f1)
python -B scripts/mq99_decode.py "$MQ91_RUN" "$MQ99_OUT/ready" "$MQ99_OUT/raw" "$raw_sha" "$MQ99_OUT/decoded"
decode_sha=$(sha256sum "$MQ99_OUT/decoded/seal.json" | cut -d' ' -f1)
python -B scripts/mq99_score.py "$MQ91_RUN" "$MQ16_RUN" "$MQ99_OUT/decoded" "$decode_sha" "$MQ99_OUT/summary.json"
~~~

[提示与映射](../../scripts/mq99_design.py) · [数据核验](../../scripts/mq99_prepare.py) · [分词指纹](../../scripts/mq99_wire.py) · [采集](../../scripts/mq99_capture.py) · [解码](../../scripts/mq99_decode.py) · [计分](../../scripts/mq99_score.py) · [离线测试](../../tests/test_mq99_decode.py)。本目录的 summary.json 只保存预检，真实评分输出位于新运行目录。
