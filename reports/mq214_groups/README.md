# MQ214 · MirrorQA 原版能检验同一人物的多问一致性吗？

用途　检验[上一轮的提议](../mq213_switch/next.md)。参见[资格规则](protocol.md)、[逐文件索引](../../docs/file_index_mq214.md)和[论文表述](../../paper/human_spatial_v4/question_groups.md)。

**725 道人物题对应 725 张不同的图。同图、同人、不同问题的合格组数为零。** 因此无法估计整组全对率、Full 相对已有姿态方法 M 的组级增益、组级成本和统计区间。[主结果](coverage.json)将差值记作 `null`。不能据此推断两种方法效果相同。[MQ149 原版复测](../mq149_full/README.md)的单问结果保留。

## 怎样排除了漏配

原版共 1,107 题。核对未评分收据、五阶段输入版本、原题顺序与历史分组后，保留全部 725 道 human2 题。按原流程路由分别是手 200、脚 204、腿 70、未路由 251。排除 animal2 的 104 题及 animal4 的 278 题。选项轮换只算一次。

先检查无答案清单，随后写下资格细则，再用两个 CPU 线程读取全部原图，重新计算文件摘要及包含尺寸的解码 RGB 摘要。独立复核用时约 35 秒，遍历 612,171 个无序题对，其中人物题对 262,450 个。[复核记录](audit.json)显示文件与像素各有 1,106 个唯一值。唯一重复的一对都是 animal4。九种人物分组统计与直接枚举一致。原生题目标识不提供稳定的人物身份。即使身份已知，同图这一必要条件仍不成立。

| 人物分组依据 | 唯一值 | 多题组 | 覆盖题数 | 无序题对 | 组内含不同图像的多题组 |
|---|---:|---:|---:|---:|---:|
| sha | 725 | 0 | 0 | 0 | 0 |
| pixel | 725 | 0 | 0 | 0 | 0 |
| legacy | 725 | 0 | 0 | 0 | 0 |
| source | 724 | 1 | 2 | 1 | 1 |
| primary | 724 | 1 | 2 | 1 | 1 |
| near | 724 | 1 | 2 | 1 | 1 |
| question | 553 | 64 | 236 | 921 | 64 |
| wording | 552 | 65 | 238 | 922 | 65 |
| combined | 552 | 65 | 238 | 922 | 65 |

同来源的两题像素不同。历史 wording 和 combined 使用 [MQ139](../mq139_native/protocol.md) 的跨划分关联，两个端点可能经其他样本相连。按相似图、同一来源、相同问法或相同选项拼组都不能确认同图同人。这里不涉及跨照片的人物身份识别。

## 探索性检查 · 固定问法，改变画面

要求题干原文、每个选项及顺序完全相同，得到 554 种输入，其中 63 组包含多张图，覆盖 234 题。组内 920 对均来自不同像素和不同来源键。最大一组 28 题，贡献 378 对。共享题目使这些题对相关。[问法统计](prompts.json)和[文本条件统计](potential.json)描述同一分母的两种划分。

| 划分 | 多题组 | 题数 | 题对 |
|---|---:|---:|---:|
| 手 | 16 | 38 | 30 |
| 脚 | 26 | 73 | 116 |
| 腿 | 4 | 8 | 4 |
| 未路由 | 17 | 115 | 770 |
| 文本满足局部几何条件 | 17 | 40 | 39 |
| 文本满足方向条件 | 7 | 28 | 73 |
| 文本不满足新增条件 | 39 | 166 | 808 |

只有 24 组、68 题、112 对可能进入上述两种新增路径。此处只用历史文本条件，不知道各图能否通过几何检查、是否改变了输出、正确答案是否需要改变或结果是否改善。两张图间的人物、背景和姿态都可能变化。这一观察性对照最多检验相同提示下的跨图答题能力。未读取逐题金标、预测或得分，未训练或发起推理。见[后续方案](next.md)。

## 复现

从仓库根目录运行。使用 Python 3.10.21、NumPy 2.2.6、Pillow 10.4.0。设置 ASSETS 为对应的原图资产根目录，BANK 为 MQ139 原生归档，INPUT 为 MQ146 的 inputs/full，NATIVE 为 MQ146 完整推理归档，RECEIPT 指向 MQ147 的 receipt/receipt.json，OUT 为空目录。原图和历史封存目录需单独准备，Git 中保留统计和代码。输入、规则和收据摘要校验失败时停止。确定性计数不使用随机种子。

```bash
set -eu
export PYTHONPATH="scripts:src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s tests -p 'test_mq214*.py' -v
python -B scripts/mq214_coverage.py "$BANK" "$INPUT" "$NATIVE" "$RECEIPT" "$OUT/coverage.json"
python -B scripts/mq214_audit.py "$ASSETS" "$BANK" "$INPUT" "$OUT/coverage.json" "$OUT/audit.json"
python -B - "$BANK" "$INPUT" "$NATIVE" "$RECEIPT" "$OUT/prompts.json" <<'PY'
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import json,sys
from mq214_coverage import read_inputs
rows=read_inputs(*map(Path,sys.argv[1:5]))
human=[r for r in rows if r["family"]=="human2"]
groups=defaultdict(list)
for r in human:
    groups[(r["question"],tuple(r["options"]))].append(r)
buckets=[v for v in groups.values() if len(v)>1]
pairs=[(x,y) for g in buckets for x,y in combinations(g,2)]
assert all(x["pixel"]!=y["pixel"] for x,y in pairs)
assert len(pairs)==sum(x["question"]==y["question"] and x["options"]==y["options"]
                       for x,y in combinations(human,2))
assert all(len(set(r["part"] for r in g))==1 for g in buckets)
details={}
for route in ("hand","foot","leg","unrouted"):
    subset=[g for g in buckets if g[0]["part"]==route]
    details[route]=dict(groups=len(subset),rows=sum(map(len,subset)),
                        pairs=sum(len(g)*(len(g)-1)//2 for g in subset))
summary=dict(exact_text_and_ordered_options=len(groups),repeated=len(buckets),
             covered=sum(map(len,buckets)),pairs=len(pairs),
             largest=max(map(len,buckets),default=0),
             sizes=dict(Counter(map(len,buckets))),routes=details,
             distinct_sources=sum(x["source"]!=y["source"] for x,y in pairs))
print(summary)
with Path(sys.argv[5]).open("x") as f:
    print(json.dumps(summary,sort_keys=True,indent=2),file=f)
PY
python -B - "$BANK" "$INPUT" "$NATIVE" "$RECEIPT" "$OUT/potential.json" <<'PY'
from collections import Counter,defaultdict
from pathlib import Path
import json,sys
from mq214_coverage import read_inputs,seal,load
from mq139_contract import potential
from mq144_budget import CONTRACT
bank,inputs,run,receipt,new=map(Path,sys.argv[1:])
rows=read_inputs(bank,inputs,run,receipt)
seal(bank/"contracts",CONTRACT)
requests=load(bank/"contracts/requests.json")["test"]
groups=defaultdict(list)
for r,c in zip(rows,requests,strict=True):
    part=r["part"] if r["part"]!="unrouted" else c["part"]
    assert c["uid"]==r["uid"] and (c["part"] or "unrouted")==r["part"] and c["potential"]==potential(r["question"],part)
    if r["family"]=="human2":
        groups[r["question"],tuple(r["options"])].append(c["potential"])
records=[g for g in groups.values() if len(g)>1]
assert all(len(set(g))==1 for g in records)
def count(items):
    return dict(groups=len(items),rows=sum(map(len,items)),pairs=sum(len(g)*(len(g)-1)//2 for g in items))
summary={k:count([g for g in records if g[0]==k]) for k in ("geometry","direction","unchanged")}
assert sum(v["groups"] for v in summary.values())==len(records)==63
print(summary)
with new.open("x") as f:
    print(json.dumps(summary,sort_keys=True,indent=2),file=f)
PY
for file in coverage audit prompts potential
do
    cmp "$OUT/$file.json" "reports/mq214_groups/$file.json"
done
```

本轮新增 12 项测试通过，MQ 测试共 2,779 项通过。全仓 3,650 项中 9 项报错，与 MQ213 异常签名一致，涉及 6 项旧论文依赖缺失和 3 项历史路径权限问题。
