# MQ154 · 两个人拿着同类物品时，能否找对各自那一件

2026-12-30。本文记录训练侧反向检索短测，供后续决定应先改善候选覆盖还是分配。先读[事前方案](protocol.md)，复查[原分母与逐类汇总](summary.json)和[事后缺口分解](gaps.json)。没有更改 MirrorQA 回答策略或正式评测。

**暂不引入强制一一分配。** 给定人物和物品参考框时，联合分配在 170 组中双对 167 组，独立分配双对 159 组。换成真实检测后，给定人物时两者都是 22/48，连人物也用检测时都是 14/48。最简单的左右顺序对照在两种检测条件下分别达到 24 和 16。对这批图而言，找全人和物更值得优先检查。

## 样本与证据

[MQ32](../mq32_subject/README.md) 已经测过给物框选人。本次沿用同一训练来源，把方向倒过来。对每对查询同时处理两个人，试验目标为分别找到与其关联的物体。仅确认标注中的持有或携带关系。即使两物不重合，也不能推定真实世界中没有共用。两人约束对单人问题没有直接保证。

|按训练照片、尺寸、物名取首对|组数|
|---|---:|
|原记录，至少一对不相交物框分属不同人|406|
|进一步检查同名全部持有或携带标注，至少一人匹配不明确|214|
|同一人物名下出现不满足重叠要求的物框|13|
|不同人名下的物框存在重叠|9|
|保留，来自 170 张图、34 类名词|170|

排除项按首个不满足的条件计数。首对沿用旧规则，受物框坐标顺序影响，可能偏向画面一侧。模型和分配器均未取得这个配对顺序。170 组中，能精确连回 MQ38 单手持物记录的两人、仅一人、无人分别为 23、34、113 组。抽取的 48 组相应为 9、9、30。这些关联不能证明接触手、手部定位或左右身份。

清单按事前摘要顺序固定。48 张图均通过 [HICO 训练镜像固定版](https://huggingface.co/datasets/chelsielei/hico_train2015_split/tree/5b60c44194ef54520bf1a145cfe8af4641607f67) 的 LFS、文件长度、JPEG 与尺寸检查。原有两张，补齐 46 张共 8,562,583 字节，未覆盖旧文件。与既有 422 图对照，2 张完全相同，按 MQ142 像素及近重筛查未发现更多重合，48 张内也未命中近重。保留全部 48 张，不将其称为独立数据。照片受原发布条件约束，不提供图像或逐图标签。未读测试或验证划分。

## 同一张图，两次检测，共享所有候选

人物和物品分别调用 Grounding DINO tiny 一次。模型只看原图和类别词。第一层给定 Halpe 人框及对应的两个物框，仅验证几何。第二层保留给定人物，替换物框为全部同名自动检测。第三层按检测分数取前两个人，不按真值选人。人物对未匹配时该组记零。所有分配先写入本地，之后才打开目标对应表。调换人物输入顺序后，每种方法的输出必须同步交换。短测与人工框层条件不同，不能归因于单一框坐标偏差。

每格为两个人同时找对的组数。可达表示在该层输入中确实存在能选对的框对，不代表模型预测。物框 IoU 至少 0.5 且严格优于另一目标。横序将两人和前两件物品各按中心横坐标排序对应。独立覆盖按人框覆盖物框的面积比例选物，联合覆盖在不同候选中最大化两人覆盖率之和。覆盖同分按中心距离，最终平手的槽未答。首框在给定物框时按坐标序，在检测时按分数序。

|条件|总组|可达|固定首框|中心最近|独立覆盖|横序|联合覆盖|
|---|---:|---:|---:|---:|---:|---:|---:|
|参考人和物，全部|170|170|0|156|159|165|167|
|参考人和物，短测图|48|48|0|47|47|48|48|
|参考人，自动物|48|25|0|22|22|24|22|
|自动人，自动物|48|16|0|14|14|16|14|

在 170 组参考框上，独立覆盖有 11 组选择同一物框。联合覆盖使其中 8 组全对，另 3 组完全对调。配对增益为 4.71 个百分点，按照片重抽 10,000 次的 95% 区间为 [1.76, 8.24]。8 组收益里有 5 组来自风筝，另 3 组分别为棒球棒、甜甜圈和马。短测参考框层增益只有 1 组，区间 [0, 6.25] 个百分点。该层横序即可全对，样本难以鉴别更复杂的空间推理。

在自动物框的两层，对比联合与独立分配，没有任何一组从双对变成未双对或反过来，配对重抽退化到零，无法证明总体等效。单人计数却有损失。给定人时从 65/96 降至 59/96，自动人时从 38/96 降至 35/96。给定人时恰有 6 组仅一件候选仍能独立选对一人，强制不同框使两人均未答。横序在给定人时独胜联合 3 组、独负 1 组，在自动人时独胜 2 组、独负 0 组。短测中自行车 10 组、伞 6 组，自动物框分别有 10、1 组覆盖了两个目标。不能据此按类别调参。

## 为什么多框仍然不够

以下均为事后诊断，分数和主比较不变。48 组里只有 1 组没有物框。41 组有多个物框，其中 16 组仍未覆盖两件目标。按命中目标数分，0、1、2 件分别为 3、20、25 组。检测器已经按 0.25 解码后、同名过滤和去重后，两件物同时可达均为 25 组。这个记录不能估计阈值之前的召回。不能把所有漏框都归给分配器。

|前两个人与两件物品可用情况|物品齐|物品不齐|
|---|---:|---:|
|指定两人均匹配|16|11|
|人未配齐|9|12|

因此自动层 34 组联合失败中，32 组在当前池中无法双对，只剩 2 组有可选答案而未选对。人物候选进一步做静态可达性检查。按排名扩大可供匹配的人框数，物框池不变。第一列上限只要求存在两个不同人框分别达到 IoU 0.5，并且两件物可达。另两列要求各参考人框的最佳匹配领先次佳至少 0.1 且结果不同。使用参考人框找匹配，**只能用于核算潜力**。

|可查人框数|宽松人和物均可达|严格人匹配|严格人和物均可达|
|---|---:|---:|---:|
|2|16|27|16|
|4|21|36|21|
|8|22|42|22|
|全部|23|43|23|

增加候选至全部，人和物共同可达最多增加 7 组。只改分配，在前两人条件下至多追回 2 组。下一项低成本检查应冻结现有检测，比较仅按人物分数和依据人、物证据共同选人，显式保留证据不足时的单人回退。参照横序，要求同时报告选人、两物、整对与单人损失。自动找齐两人不能直接解决原题指代。先在旧档案上做可行性核验，不启动训练、不凭这批结果改变正式方法。

## 外部来源核查

[HOI-Synth](https://github.com/fpv-iplab/HOI-Synth#enigma-51) 真实 ENIGMA-51 转换版的完整训练成员名为 `train.json`。上次读取整个训练成员超时。本轮分段读取遇到 TLS 连接中断，另一次把前缀中还未出现的 annotations 误当作必备字段，已修正。最终只验证了从该成员局部头起 32 KiB，得到[完整的类别数组及首图字段](prefix.json)。类别仅为 hand 和 object，首图没有显式主体编号。annotations 为 null 表示该前缀不足以确认字段，不能断言整表缺失对应。全表校验未完成。首次成功来自固定范围的 curl 命令。相同检查封装成脚本后，因连接或读取超时，未能独立复读此前缀。按同一物名提示评估的条件仍不具备。

[原发布页](https://fpv-iplab.github.io/ENIGMA-51/)与[原始实现](https://github.com/fpv-iplab/ENIGMA-51/blob/04917fdbc48d262623adc9cc14d9f09f07978d15/README.md#L133-L150)没有解决训练划分独立导出与使用条件的核实问题。没有打开包含多划分的合并标注正文。没有从图名恢复人物或用接触偏移编造物名，没有下载 ENIGMA 图像。该结论只限制本轮的具名接触验证。

## 复现

源码起点 `e47cf1d8d327447a722e62d4dc0aec45b9b19e67`。HAKE、Halpe、MQ38、MQ57 和 MQ90 输入沿用既有训练档案。HICO 为同版共享图像缓存，MODELS 为已校验的模型目录。OUT 取新目录。封存的面板、请求及返回依次核对摘要。首次缺图数写入了面板收据。重跑先以 MQ90 的 422 个已验证原文件建立仅含符号链接的清单目录，供第一步还原首次缺图计数。实际读取和补图使用同版 HICO 目录，保留已有图片。复查清单、请求和封存摘要完全一致，缓存补齐后再次运行下载量为零。GPU 入口须指定 MQ154_HOST、MQ154_DEVICE、MQ154_PYTHON 和 MQ154_SECONDS，本次用单张空闲 A100 及 480 秒上限。Python 3.10.22，PyTorch 2.6.0+cu124，Transformers 5.17.0，种子 20261230，模型版本 `a2bb814dd30d776dcf7e30523b00659f4f141c71`。初始化 5.22 秒，96 次检测及读写 18.54 秒，峰值分配 1,987.8 MiB。CPU 评分使用 Python 3.10.21、NumPy 1.26.4。重放逐项决定、明细、汇总和缺口分解一致。新增 13 项和 MQ 专项 1,799 项通过。全仓 2,670 项保留 9 项旧错误，6 项缺历史证据，3 项旧挂载权限受限，错误签名与 MQ153 一致。完整公开文件见[索引](../../docs/file_index_mq154.md)。

```bash
mkdir "$OUT"
python -B - "$MQ90_REQUESTS" "$HICO" "$OUT/reference422" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, "scripts")
from mq8_data import digest
from mq90_detect import requests
prior, cache, out = map(Path, sys.argv[1:])
out.mkdir()
for row in requests(prior):
    p = (cache/row["file"]).resolve(strict=True)
    if digest(p) != row["sha"]:
        raise ValueError("prior cache mismatch")
    (out/row["file"]).symlink_to(p)
PY
python -B scripts/mq154_pairs.py "$HAKE" "$HALPE" "$MQ38_RUN" "$MQ57_METADATA" "$OUT/reference422" "$OUT/pairs"
python -B scripts/mq154_images.py "$OUT/pairs" "$MQ90_REQUESTS" "$HICO" "$OUT/images"
pin=$(sha256sum "$OUT/images/seal.json" | cut -d' ' -f1)
bash scripts/mq154_probe.sh "$OUT/images" "$pin" "$HICO" "$MODELS" "$OUT/detect"
raw=$(sha256sum "$OUT/detect/seal.json" | cut -d' ' -f1)
python -B scripts/mq154_score.py "$OUT/pairs" "$OUT/images" "$pin" "$OUT/detect" "$raw" "$OUT/scored"
python -B scripts/mq154_gaps.py "$OUT/pairs" "$OUT/detect" "$OUT/scored" "$OUT/gaps.json"
python -B -m unittest discover -s tests -p 'test_mq154*.py' -v
# 独立的训练端目录前缀核验需要公开 HTTPS 连通性
python -B scripts/mq154_schema.py "$OUT/prefix.json"
```

下列片段在项目根目录、沿用上面的 OUT 复核事后人框上限。

```bash
python -B - "$OUT/pairs" "$OUT/detect" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "scripts")
from mq8_data import read
from mq77_inputs import load
from mq154_gaps import support
from mq154_score import align
pairs, raw = map(Path, sys.argv[1:])
rows = load(pairs/"given.json")
truth = load(pairs/"truth.json")
panel = {r["sha"]: r["index"] for r in load(pairs/"panel.json")}
detections = read(raw/"raw.jsonl")
assert len(detections) == len(panel) == 48
for k in (2, 4, 8, None):
    feasible, matched, union = 0, 0, 0
    for r in detections:
        i = panel[r["sha"]]
        a = r["actors"]["boxes"][:k]
        t = rows[i]["people"]
        ok = support(a, t, False)
        found = align(a, t, rows[i]["size"]) is not None
        obj = support(r["objects"]["boxes"], truth[i]["target"], True)
        assert not found or ok
        feasible += ok and obj
        matched += found
        union += found and obj
    print(k, feasible, matched, union)
PY
```
