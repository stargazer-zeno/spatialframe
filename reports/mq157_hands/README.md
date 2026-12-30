# MQ157 · 哪些公开标注能验证人、手和具体物品的对应

2026-12-30。用于决定 [MQ156](../mq156_support/README.md) 之后是否有条件继续同答案配对实验。输入为官方资料、公开词表和历史训练汇总。输出见[版本](revisions.json)与[逐词汇总](match.json)。[核查范围](protocol.md)限定为资料和元数据，没有读取新的逐图记录。

**结论。** 本轮没有确认一套同时提供可单取训练划分、独立人物归属、明确手侧和具名持物实例的来源。保留现有方法和强几何基线。Open Images 值得用于核查人物和物品的对应，缺少指定手侧的证据。不能据此开训或声称已经找到跨库验证集。

## 一　Hands23 能直接确定什么

|所需事实|核对结果与限制|
|---|---|
|手和接触物的关联|作者的[原始解析器](https://github.com/ddshan/hands23_data/blob/3ce279b400ad76db214f41b2d78229c0abfdf167/vis/vis_hands23.py#L13-L27)按行读取手侧、接触状态、手框、第一物体框、工具类型、第二物体框、抓握类型。手和接触框在同一记录中。记录没有具体物名、持有者 ID 或原始 COCO 图像 ID 字段。图像级映射还要单独核实。|
|持有和接触的区别|[论文 §3.2](https://proceedings.neurips.cc/paper_files/paper/2023/file/612a7948f3294a02a63d970566ca8536-Paper-Conference.pdf#page=4)说明自身或他人接触的框可以指整个人。持有任务至少需先限定 `object_contact`，再区分接触、持有和使用。[工具类型](https://github.com/ddshan/hands23_data/blob/3ce279b400ad76db214f41b2d78229c0abfdf167/data_util.py#L68-L112)仅区分工具、容器和其他等粗类。工具使用的第二目标不能直接当作手中物品。|
|转换后的关联|[数据仓转换器](https://github.com/ddshan/hands23_data/blob/3ce279b400ad76db214f41b2d78229c0abfdf167/data_prep/gen_coco_format.py#L161-L191)为当前列表从零编图号并保留文件名，当前循环还固定为调试分支。另一个[官方检测器转换器](https://github.com/EvaCheng-cty/hands23_detector/blob/1bc0f919ffa7a9f375e7e8042e1d26f3743d5819/data_prep/gen_coco_format.py#L152-L193)同样重新编号。[局部关联](https://github.com/EvaCheng-cty/hands23_detector/blob/1bc0f919ffa7a9f375e7e8042e1d26f3743d5819/data_prep/gen_coco_format.py#L220-L267)把手指向当前标注中的目标并复用相同框。其[三个前景类](https://github.com/EvaCheng-cty/hands23_detector/blob/1bc0f919ffa7a9f375e7e8042e1d26f3743d5819/data_prep/gen_coco_format.py#L345-L353)只表示手和两级目标。相同框不能独立证明同一实例，转换后的编号不可直接跨库连接。|
|训练入口|[数据仓](https://github.com/ddshan/hands23_data/blob/3ce279b400ad76db214f41b2d78229c0abfdf167/README.md#download-and-unzip)给出一个合并包，拆分清单和标注位于包内。[训练 JSON](https://github.com/EvaCheng-cty/hands23_detector/blob/1bc0f919ffa7a9f375e7e8042e1d26f3743d5819/README.md#L85-L98)需要本地转换。作者站点在本次严格 HTTPS 请求中证书链无法验证，未获取包体。已查资料中没有核实单独训练入口。未把访问问题等同于数据不存在。|
|来源与许可|[MQ142](../mq142_external/README.md) 与 [MQ153](../mq153_native/README.md) 按[作者补充材料](https://proceedings.neurips.cc/paper_files/paper/2023/file/612a7948f3294a02a63d970566ca8536-Supplemental-Conference.pdf#page=23)记录，COCO 部分来自 train2017，另按 80/10/10 划分，手之间未配对。本轮补充材料回读超时，此处沿用历史结论。不能按 COCO train2017 直接放行，亦须排除已用 VISOR 来源。底图的许可、引用要求及其他库的条款均不能代替对 Hands23 标注使用范围的核实。|

## 二　为什么不能直接拼接三个数据库

[COCO-WholeBody 训练入口及条款](https://github.com/jin-s13/COCO-WholeBody/blob/76f3b6331b6e15553fbee05951dbf49f1fad029c/README.md#L38-L67)单列了训练标注并限定研究和非商业使用。[逐人数据格式](https://github.com/jin-s13/COCO-WholeBody/blob/76f3b6331b6e15553fbee05951dbf49f1fad029c/data_format.md#L20-L52)有双手框、关键点及有效性，但缺少手到接触物的边。有效标志描述标注条件，不能证明接触。个别标注框还有不同的构造方式，不能要求不同库的坐标天然相等。

[SingleQuery-BHOI 论文第 9–10 页](https://arxiv.org/pdf/2609.12155#page=9)的上游构建会先按同侧腕点筛人，再用相对距离、人物区域和模型复核。物体匹配用最大重叠，未匹配可用泛化物体占位。由此得到的配对不能作为独立的手侧真值，持有语义也不能从二值接触直接得出。其[数据条款](https://github.com/LGECTO-AIL-VIL/SingleQuery-BHOI-Dataset/blob/c87e7ffb5a34410089527f31782be3e151b78b4b/LICENSE-DATA.md)和底图条款分开。

[训练包所在提交](https://github.com/LGECTO-AIL-VIL/SingleQuery-BHOI-Dataset/tree/c87e7ffb5a34410089527f31782be3e151b78b4b)与 [MQ74 的封存结果](../mq74_evidence/weak.json)完全一致。原 118,287 图、262,351 个人物段的归档中没有左右手框、左右手有效标志及两侧接触有效标志这六个字段。这里用相同 Git 提交和原包校验记录确认版本，未重下或重读训练包。不要把说明中的字段当作实际可用输入。

**若日后有合规的训练清单，可用以下顺序排查循环。** 先确认来源、划分和原图映射，剔除跨库重合、来源不明和已暴露的确认样本。在每张图内部遮盖两库的侧名，消除左右固定顺序，保留有效性、手框和同一人分组。只用这些信息建立可能匹配，单独记下缺失手与多解。若另一种可行匹配会改变持有者，将持有者记为未定。两只手都属于同一人也不保证能分出哪只手接触。封存关联后才揭示侧名做一致性诊断，并检查调换侧名和输入顺序是否影响关联。几何推断仍是代理，不能替代原生匹配真值。不得用这些参考框产生模型候选。

## 三　Open Images 可以回答哪一部分

[官方 V7 下载说明](https://storage.googleapis.com/openimages/web/download_v7.html)列出的关系资料使用 V6 表，训练标注入口响应成功，声明大小 356,502,404 字节，仅请求响应头。[标注定义与许可](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)区分关系和属性。标注来自 Google LLC，适用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，原图需逐张确认。本次仅在本地处理三份**类别词表**，共 50,351 字节。这里的数字均为词表统计或历史 HICO 统计。

- 1,466 种三元组中，关系严格等于 `holds` 的有 457 种，涉及 151 种目标。按官方主语类 Man、Woman、Boy、Girl 分别为 138、120、90、109 种。有 72 种目标同时出现在四种主语词表里。该关系不含手框或手侧。不把相互牵手的 `holding_hands` 或动作标签归入持物。
- 对照 MQ156 的名词，忽略大小写，下划线改为空格，其他字符保持原状。未合并别名及上下位词。例如 `cell_phone` 和 `Mobile phone`、`cup` 和 `Coffee cup` 均不算精确一致。词名不匹配不等于缺少相应概念。HICO 首对还包括携带，名称相同不能证明关系定义相同。

|既有 HICO 训练范围|精确匹配的物名|其中覆盖四种主语类的物名|物名相同的 HICO 人对|
|---|---:|---:|---:|
|每张图的首对|17/34|14|96/170|
|严格复核的全部同侧配对|4/9|4|4/18|

两组分母来自[原首对和全人对两条路径](../mq156_support/protocol.md)，不能相加。四个同侧匹配词对应瓶子、叉子、披萨和勺子。**4/18 只指原有 HICO 记录中物名与词表一致的比例。** Open Images 中两人各持同类物体、相互交换后确为错误、且几何规则不能解出的图数仍未知。

若后续授权核查逐图关系，先限定明确标有正关系的两个不同人物和两件同名不同物品。逐图排查共持、重复框、可用替代和标注覆盖，再报告人物与物框横序、最近中心、联合覆盖都无法完成的数量。该检查最多支撑人物到物品的对应，不能支撑手侧、镜像问答或跨任务提升。目前没有启动这一步。

## 四　如何复核

在仓库根目录执行下列命令。只获取官方公开词表，无需模型或逐图数据。输出保存在新临时目录，脚本在读取表格前检查固定版本的 SHA-256。

```bash
set -eu
work=$(mktemp -d)
url=https://storage.googleapis.com/openimages
for item in v6/oidv6-relationship-triplets.csv v6/oidv6-relationships-description.csv v7/oidv7-class-descriptions-boxable.csv
do
  curl --proto '=https' --max-filesize 200000 --max-time 60 -fsS "$url/$item" -o "$work/${item##*/}"
done
python -BI scripts/mq157_vocabulary.py "$work" "$work/match.json"
cmp "$work/match.json" reports/mq157_hands/match.json
python -B -m unittest discover -s tests -p 'test_mq157_vocabulary.py' -v
```

[程序](../../scripts/mq157_vocabulary.py)只读词表和既有 [MQ156 汇总](../mq156_support/summary.json)。本次另用 SQLite 按词名连接复算，两组名词清单、人对数和主语分布一致。另行执行的 [5 项测试](../../tests/test_mq157_vocabulary.py)及 MQ 专项 1,841 项通过。全仓 2,712 项中 9 项历史归档缺失或路径不可读，错误签名与上轮一致。专项与全仓计数重叠。

[上游版本清单](revisions.json)记录公开分支查询到的提交和 11 个说明、源码文件的 Git 对象号。在这些固定提交回读，与按分支读取的内容和对象号逐项相等。GitHub 公共目录接口本次返回 403，已使用 `git ls-remote` 及文件回读复核。未执行上游代码。
