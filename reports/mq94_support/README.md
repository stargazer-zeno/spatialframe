# MQ94 · 同图换问题，哪些对照真的存在

用这份报告决定是否训练 [MQ93 提出的证据选择器](../mq93_measure/research.md)。先读[主方案](protocol.md)和[附加检查](extension.md)，再查[原始来源指纹](sources.json)、[统计表](coverage.json)、[复计](check.json)和[下一步建议](research.md)。只统计官方训练题已有的结构。没有用答案筛题，没有训练或评测模型。

**决定停止按同一对对象的左右与上下问题训练选工具。** 全部 14,305,356 道 GQA 训练题中，2,345 张图同时有两类直接关系题，但固定同一对对象后只剩 58 张。按图拆分后，拟留出只剩 17 张，且 69 个问题组合的两项操作都能靠关键词识别。这个结果仅针对该配对定义，不能推出模型做对了空间关系。

## 哪里失去可比性

| 条件 | 拟训练图 | 拟留出图 | 合计 |
|---|---:|---:|---:|
| 图上存在水平和垂直轴直接题，允许对象不同 | 1,642 | 703 | 2,345 |
| 同一对对象，允许混用验证和选择 | 41 | 17 | 58 |
| 对象和回答形式都相同，主检查 | 41 | 17 | 58 |
| 再要求两类名在图中各自唯一、框合法、两轴间距足够 | 21 | 12 | 33 |
| 严格组中向右与向上指向不同对象 | 10 | 8 | 18 |
| 主检查中两个遮蔽模板都没出现在对应拟训练组 | — | 0 | — |

58 张图对应 61 个图像、对象对和问法的组合，共 228 个原题对，全部为关系验证。拟训练和拟留出分别有 42 和 19 组、159 和 69 对。只有 10 张拟留出图同时满足严格条件和两问对象提及顺序相同。框中心排序只是几何代理，没有判断答案或推断逐题正误。

**三个预设条件均未通过。** 按每图抽一个问题对、两方法的双问成功率相差 5 个百分点、20% 判断不一致、双侧 5% 和 80% 功效估算，至少需要 626 个独立单元，预留门槛为 630 张。10%、30% 和 50% 不一致时对应 312、940、1,568 张。即便将 58 张全部计入，仍不足。图号数是独立数量的乐观估计，尚未核对照片近重复。固定词表在主组的拟训练和拟留出按图等权命中两项操作的比例分别为 87.46% 和 100%。后者分母很小，无总体准确率含义。只记住拟训练模板所唯一对应的操作也能匹配拟留出 55/69 个问题对，按图等权 75.88%。两个原题面在拟训练中均未出现的组合有 67 对，遮掉对象名后两个模板都未见的组合为零。

## 补充证据

下表中的操作识别率仅使用提问中的词，按图内组合等权再对图等权。各行会重叠。更换比较对象或证据类型均不能补入主组。

| 同对象、同问法下的操作 | 拟训练图 | 拟留出图 | 留出题对 | 双模板未见图 | 规则识别两项操作 |
|---|---:|---:|---:|---:|---:|
| 水平或垂直与深度 | 561 | 218 | 1,319 | 3 | 90.39% |
| 水平或垂直与人物交互等 | 344 | 143 | 452 | 6 | 91.49% |
| 上面两类合并 | 890 | 354 | 1,771 | 5 | 90.70% |

合并后对应的拟训练模板集合也更大。双模板未见图数可以减少。双 select 的同异属性题有 184 张图含不同属性，比较级有 2,473 张图含不同末端词。比较级中 older、younger、healthier、less healthy 合占 9,436/9,464 题。正反词不构成新几何操作，不能按不同词数估算可训练任务数。

### 改变一个对象

在同图同问法中，保持一个对象及它在题面中的提及位置固定。两个问题遮蔽掉对象后的文字模板必须完全相同。严格组要求三个物体名称在该图中各自唯一，框在画布内且所用轴的两次相对间距均达到相应画布尺寸的 3.5%。

| 换对象条件 | 水平拟训练 | 水平拟留出 | 垂直拟训练 | 垂直拟留出 |
|---|---:|---:|---:|---:|
| 存在两个不同的另一对象 | 11,823 | 5,023 | 90 | 47 |
| 严格组 | 7,888 | 3,336 | 66 | 36 |
| 其中两个对象分居固定对象两边 | 3,536 | 1,480 | 7 | 8 |
| 严格组模板未在拟训练直接关系题出现 | — | 0 | — | 0 |

同时有两个对象对、每对都有两个轴的问题，且匹配共享对象位置及各轴模板的四问结构只有 1 张图。只有水平换对象有较大的样本支持。

[事后补充清点](anchor.json)针对水平严格组，未改主判据。拟留出中 3,165 张有验证对、1,382 张有选择对。两类各涉及 48 和 12 个遮蔽模板，最常见单模板分别覆盖 1,443 和 937 张。若要求两个归一化题面互异且均未在拟训练可归类的直接关系题中出现，合计 1,300 张，其中对象分居两侧的有 280 张。该 280 只作支持描述。按方位筛选后可以用“答案应该相反”的捷径，不能把它用作训练或主评测范围。

## 数据与复核

- 读取 [Stanford GQA 官方页面](https://cs.stanford.edu/people/dorarad/gqa/download.html)的 questions 1.2 全部十个训练分片及 scene graphs 1.1 的训练成员。原题由数据集提供，不生成问题。通过 HTTPS 范围读取共 1,136,328,173 字节压缩成员，另有目录、表头、格式核对和传输重试。核验 ETag、偏移量、成员名、大小、CRC32 并记录压缩及解压内容的 SHA-256。训练场景图涵盖 74,942 张图和 1,231,134 个对象。未取图片、验证和测试内容，未另加 balanced 副本。官方可公开获取。本轮未确认额外的再分发许可，原始数据及逐题衍生记录均不发布。
- 原始 JSON 包含答案字段。流式解码后仅使用方案允许的字段。3,306,205 题有两个合格指针，均可在对应训练图找到，2,558,496 题不属于选定的直接操作。直接验证从 706,559 降到 354,279，直接选择从 77,097 降到 75,725。其中分别有 42,146 和 54 题无法按固定词表唯一分族。过滤后 387,804 道直接关系题和 317,705 道双选择属性题进入投影。缺指针、可执行性和回答分布可能相关，不能把该子集视为无偏抽样。
- 对象指针仅来自 annotations.question。题面以空白切词按左闭右开区间遮蔽。唯一性按场景图中去首尾空格、统一小写的名称判断，未核实别名、指代歧义和人工标框质量。完整题面及遮蔽模板都按连续英数字词归一化后取摘要。只抽取程序依赖和允许的操作。关系参数的第二段只用于判定无方向族，不保留角色、原参数次序和结果定位信息。参见[官方生成器](https://github.com/dorarad/gqa/blob/ffb265df25755001e13e5d8e7ee284917198ffb5/questions/createQuestions.py#L5418-L5495)。
- [SQL 复计](check.json)从同一批 705,509 条投影重新构造连接，复算 4 种条件下的配对、图数、遮蔽模板、关键词和几何约束，以及固定对象换另一对象的图数。复核共享上游投影，不能证明解析语义完全正确。22 项新增测试及 1,134 项 MQ 测试通过。全库 2,005 项中的 6 项旧资源缺失、3 项旧路径权限错误与上轮一致。

## 复现

从仓库根目录运行，使用 Python 3.10.22 标准库及可验证官方 HTTPS 的证书。RUN 指向新的本机运行目录。以下为顺序读取。实际执行按 0–4、4–7、7–10 三段并行，左闭右开，统计前合并并校验。保留已有运行。失败时只在新目录对未完成分片重新投影，核对相同来源、场景图和代码后再合并已完成的分片与回执。脚本不自动覆盖或替换上游版本。

~~~bash
set -euo pipefail
mkdir "$RUN"
python -BI scripts/mq94_graph.py "$RUN/graph"
python -BI scripts/mq94_project.py "$RUN/graph" "$RUN/shards" 0 10
python -BI scripts/mq94_support.py "$RUN/graph" "$RUN/shards" "$RUN/score"
python -BI scripts/mq94_check.py "$RUN/graph" "$RUN/shards" "$RUN/score/coverage.json" "$RUN/check.json"
python -B -m unittest discover -s tests -p 'test_mq94*.py' -v
~~~

补充统计直接复用投影。不需要再次请求源文件。

~~~bash
python -BI - "$RUN/graph" "$RUN/shards" "$RUN/anchor.json" <<'PY'
import itertools, collections, sys, json
from pathlib import Path
sys.path.insert(0,"scripts")
from mq94_support import pool, write
from mq94_panels import held
graphs, images, _, _ = pool(Path(sys.argv[1]),Path(sys.argv[2]))
counts = collections.Counter()
templates = collections.defaultdict(set)
seen = {r.text for im,rows in images.items() if not held(im)
        for r in rows if r.mode in ("choose","verify")}
for im,rows in images.items():
    if not held(im):
        continue
    bucket = collections.defaultdict(dict)
    for r in rows:
        if r.mode not in ("choose","verify") or r.family != "X" or r.flags & 7 != 7:
            continue
        x,y = (r.a,r.b) if r.forward else (r.b,r.a)
        for pos,(a,b) in enumerate(((x,y),(y,x))):
            k=(r.mode,r.template,pos,a)
            bucket[k].setdefault(b,set()).add(r.text)
    labels=set()
    for (mode,t,pos,a),bs in bucket.items():
        if len(bs) < 2:
            continue
        templates[mode,t].add(im)
        labels.update([mode,"all",mode+"_slot"+str(pos)])
        for x,y in itertools.combinations(bs,2):
            coords = graphs[im][2]
            xa,xx,xy = [coords[z][0] for z in (a,x,y)]
            bracket = (xx-xa)*(xy-xa)<0
            if bracket:
                labels.update([mode+"_opposite","opposite"])
            if any(u!=v for u,v in itertools.product(bs[x],bs[y])):
                labels.update([mode+"_different","different"])
            if any(u!=v for u,v in itertools.product(bs[x]-seen,bs[y]-seen)):
                labels.update([mode+"_fresh","fresh"])
                if bracket:
                    labels.update([mode+"_fresh_opposite","fresh_opposite"])
    counts.update(labels)
for mode in ("choose","verify"):
    sizes=[len(v) for (m,t),v in templates.items() if m==mode]
    counts[mode+"_templates"]=len(sizes)
    counts[mode+"_max"]=max(sizes,default=0)
expect=json.loads((Path(sys.argv[2]).parent/"score/coverage.json").read_text())["extra"]["hold"]
assert counts["all"]==expect["strict_X"] and counts["opposite"]==expect["bracket_X"]
write(Path(sys.argv[3]),dict(counts))
print(dict(counts))
PY
~~~

[范围读取](../../scripts/mq94_stream.py) · [场景图](../../scripts/mq94_graph.py) · [问题投影](../../scripts/mq94_project.py) · [配对](../../scripts/mq94_panels.py) · [汇总](../../scripts/mq94_support.py) · [SQL](../../scripts/mq94_check.py) · [离线测试](../../tests/test_mq94_support.py)
