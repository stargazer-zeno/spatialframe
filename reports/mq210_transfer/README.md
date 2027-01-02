# MQ210 · 骨架上的提升能否带回真实照片？

用途　复查[冻结协议](protocol.md)下的 MirrorQA 历史训练问答。上一轮在 ASPset-510 上，联合网络直接输出比旧回归多完成 25/273 对。这里换到照片，旧姿态、人物、题意和回退保持不变，所有模型均冻结。

**全图 56→57/67，框内 17→16/18。两次变化都落在同一个历史关联组。** 新旧模型只在两道板类运动的脚题上给出不同的身体判断，图像摘要与题号均不同。去掉这一组后，全图均为 54/63，框内均为 15/15。没有足够证据用新模型替换原方法。停止在这些照片上做同类变体。

![全图只多一题，框内只少一题。下方拆分身体与相机判断对同一问答的影响。](effects.svg)

[开销](work.json) · [计分前核验](recount.json) · [完整统计](results.json) · [独立复算](audit.json) · [事后分解](diagnostic.json) · [论文材料](../../paper/human_spatial_v4/pose_to_answers.md) · [后续实验](next.md)

## 主结果

唯一主比较是全图 DB 减 B。54 个关联组只有 1 组发生净变化。净增 1.49 个百分点，整组重抽 95% 区间 [0.00, 4.60]，删一组后范围 [0.00, 1.67]，整组符号翻转双侧 p=1。框内 13 组另计，净减 5.56 个百分点，区间 [−15.79, 0.00]，p=1。删除与首批有关联的框内题后还剩 8 题，新旧身体判断全对。样本很少，零差值不能证明总体等效。分组和其他方法的比较仅供解释。

B 表示沿人物身体方向哪只脚更靠前，C 表示哪只脚更靠近相机。单独的 B、C 是 [原回归](../mq181_transfer/README.md)。[MQ209](../mq209_lifting/README.md) 的 D 是联合网络直接输出，G 由同一网络的三维关节计算，S 只训练两个连续距离。Full 是已有姿态问答流程。表内数字均为答对数，未答计错。

| 范围 | 题数 | Full | B | DB | SB | GB | C | DC | SC | GC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 全图 | 67 | 53 | 56 | 57 | 57 | 57 | 54 | 53 | 54 | 54 |
| 躯干相关 | 15 | 10 | 13 | 13 | 13 | 13 | 11 | 12 | 12 | 12 |
| 迈步 | 28 | 21 | 26 | 26 | 26 | 26 | 22 | 22 | 22 | 22 |
| 板类运动 | 24 | 22 | 17 | 18 | 18 | 18 | 21 | 19 | 20 | 20 |
| 脚 | 53 | 44 | 44 | 45 | 45 | 45 | 44 | 42 | 43 | 43 |
| 腿 | 14 | 9 | 12 | 12 | 12 | 12 | 10 | 11 | 11 | 11 |
| 指定人物框 | 18 | 14 | 17 | 16 | 16 | 17 | 15 | 16 | 16 | 16 |
| 框内去关联 | 8 | 6 | 8 | 8 | 8 | 8 | 7 | 8 | 8 | 8 |
| 完整第二批 | 61 | 36 | 39 | 38 | 38 | 39 | 37 | 38 | 38 | 38 |

前六行中，按动作和按部位是全图 67 题的两种划分。第二批有 61 题，其中 18 题可在指定人物框内测量，另 43 题保留原 Full 答案。两批有共同的历史关联组，不能合并当作独立题。删除发生变化的单个组与排除所有历史关联是两种不同的检查。

原 Full 回退列依次是 Qwen3.5-4B、Qwen3-VL-8B-Instruct、InternVL3.5-8B。全图原 Full 为 53、53、52，DB 均为 57。框内原 Full 均为 14，DB 均为 16。所有 85 行的 8 个测量都能作答，因此回退差异只影响完整第二批的未替换行。该批原 Full 为 36、43、35，DB 为 38、45、37，B 为 39、46、38。

## 真正改变了哪些答案

表内对照以左项替换右项，使用主回退列。DB 相对旧 B 的全图增量来自板类运动。DB 相对 Full 在迈步改对 6、误伤 1，在躯干相关改对 5、误伤 2，在板类运动改对 0、误伤 4。不能根据这些分组事后选择规则。

| 对照 | 全图改对 | 全图误伤 | 框内改对 | 框内误伤 |
| --- | ---: | ---: | ---: | ---: |
| DB-B | 1 | 0 | 0 | 1 |
| DB-SB | 0 | 0 | 0 | 0 |
| SB-B | 1 | 0 | 0 | 1 |
| GB-DB | 1 | 1 | 1 | 0 |
| GB-B | 2 | 1 | 0 | 0 |
| DC-C | 2 | 3 | 1 | 0 |
| DC-SC | 0 | 1 | 0 | 0 |
| SC-C | 2 | 2 | 1 | 0 |
| GC-DC | 1 | 0 | 0 | 0 |
| GC-C | 2 | 2 | 1 | 0 |
| DB-Full | 11 | 7 | 3 | 1 |
| B-Full | 11 | 8 | 3 | 0 |

全图 G 和 D 的身体判断总分相同，具体回答不同的两题中一得一失。DB 与 SB 在两批逐题相同，当前问答没有体现三维辅助监督的额外收益。全图 871 个逐折身体预测中 DB 和 B 有 29 次符号不同，涉及 8 题，连续量平均后只改变 1 题。框内 234 个逐折预测有 18 次不同，涉及 4 题，平均后也只改变 1 题。13 折共享训练人员，不按 13 次独立重复解释。

## 两种方向能覆盖多少现有错误

下面是事后拆分。分别用身体和相机方向回答同一道题，核对两者是否符合原问答记录。没有每题真实三维坐标和参考系标签，无法判断某一次损失源于姿态测量、所选方向还是问句含义。

| 输入 | 两者都对 | 仅身体对 | 仅相机对 | 两者都错 | 两者都错且 Full 对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全图旧回归 | 47 | 9 | 7 | 4 | 3 |
| 全图联合直接 | 47 | 10 | 6 | 4 | 3 |
| 框内旧回归 | 15 | 2 | 0 | 1 | 0 |
| 框内联合直接 | 15 | 1 | 1 | 1 | 0 |

全图 DB 错的 10 题中，有 6 题用 DC 能答对，另有 4 题两者都错。其中 3 题原 Full 能答对。即使事后知道该选哪个输出，D 的两种判断最多覆盖 63/67，旧回归也为 63/67。这个数字使用了命中信息，不能当成可部署方法得分。框内两种方法均最多覆盖 17/18。已有[只看问句的实验](../mq196_route/README.md)未学会区分两种方向。

## 方法与复核

- 复用 85 行左右肩、髋、膝、踝的二维坐标。人物和时间信息均未输入网络。13 折末步网络各自推理。G 先在每一折以颈和骨盆、左右髋计算前轴，再投影左右踝间位移。所有预测都先平均连续量再按题意转换一次。无效前轴只停用 GB。未决沿用各自 Full。
- 单卡 A100 推理进程 6.34 秒，批量和单图循环分别耗时 0.21 和 0.90 秒，包含各自读取折参数的时间。峰值分配 33.19 MiB。由已存二维点开始计时，未计入旧姿态提取或原问答开销。
- 先保存 GPU 结果，再以 CPU 复算。每次核对 6,630 个逐折方向、510 个平均后方向，均同号。CPU 相对 GPU 的连续输出最大绝对差小于 1.67×10⁻⁶。封存答案后再按 [MQ195 的历史回放办法](../mq195_photos/README.md)计分。独立程序用单图输出、显式叉积和另一历史回答复算 3,456 个答案及其命中、48 个配对推断，两批各 14 个统计范围。计分重放逐字节相同。13 项合成测试通过。
- 这些照片此前已用于开发。MirrorQA 原版 1,107 题没有重新计分。实测没有显示稳定的迁移收益。下一轮优先检验同一份人体表示能否回答不同部位的关系。

## 复现

从项目根目录运行。RUNS 为含 MQ173、174、181 的原运行目录集合，PHOTO 指 MQ181，LIFT 指 MQ209，OUT 是新建的空目录。需要完整的本地封存输入和权重，公开汇总仅包含统计。使用 Python 3.10.21、PyTorch 2.6.0+cu124、NumPy 2.2.6，单精度前向禁用 TF32，双精度几何和跨折平均。GPU_UUID 指空闲单卡。统计种子为 20270102，按组重抽 10,000 次。

```bash
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s tests -p 'test_mq210*.py' -v
CUDA_VISIBLE_DEVICES="$GPU_UUID" python -Bu scripts/mq210_apply.py "$PHOTO/panel" "$LIFT/train" "$OUT/apply"
ap=$(sha256sum "$OUT/apply/seal.json" | cut -d' ' -f1)
python -B scripts/mq210_check.py "$PHOTO" "$LIFT/train" "$OUT/apply" "$ap" "$OUT/blind"
bp=$(sha256sum "$OUT/blind/seal.json" | cut -d' ' -f1)
python -B scripts/mq210_score.py "$RUNS" "$OUT/blind" "$bp" "$OUT/scored"
sp=$(sha256sum "$OUT/scored/seal.json" | cut -d' ' -f1)
python -B scripts/mq210_audit.py "$RUNS" "$OUT" "$bp" "$sp" "$OUT/audit.json"
python -B scripts/mq210_diagnose.py "$PHOTO" "$OUT" "$sp" "$OUT/diagnostic.json"
python -BI scripts/mq210_plot.py "$OUT/scored/results.json" "$OUT/diagnostic.json" "$OUT/effects.svg"
```

以下为事后关联核对，不打印题号或图片摘要。

```bash
PYTHONPATH="scripts${PYTHONPATH:+:$PYTHONPATH}" python -B - "$PHOTO" "$OUT" <<'PY'
from mq150_data import array
from pathlib import Path
import json,sys,numpy as np
photo,p=map(Path,sys.argv[1:])
stats=json.loads((p/"diagnostic.json").read_bytes())
first=None
parents=[]
for tag in ("173_rgb","174_transfer"):
 d=array(photo/"panel"/(tag+".npz"))
 a=array(p/"blind"/(tag+".npz"))
 ix=d["main"]
 g=d['group'][ix]
 if first is not None:np.testing.assert_array_equal(np.isin(g,first),~d["unlinked"])
 else:first=g
 z=array(p/"scored/hits.npz")[tag][ix,:,0]
 flip=a["answer"][ix,0,0]!=a["answer"][ix,6,0]
 assert flip.sum()==1
 parents.append({key:set(d[key][ix[flip]]) for key in ('group','sha','ids')})
 print(tag,"changed category/part",d["category"][ix[flip]],d["part"][ix[flip]],"group size in sample",int((g==g[flip][0]).sum()))
 print("after excluding changed cluster",z[g!=g[flip][0]][:,[0,6]].sum(0))
 print("fold changes",stats[tag]["individual_changes"],stats[tag]["at_least_one_fold"])
 for k,(i,j) in zip(("D","S","G","old"),[(0,1),(2,3),(4,5),(6,7)]):
  y=z[:,i].astype(int)+z[:,j]
  q=stats[tag]["choices"][k]
  assert [int((y==2).sum()),int((y==0).sum()),int(((y==0)&z[:,8]).sum()),int((y>0).sum())]==[q[key] for key in ("both_right","both_wrong","both_wrong_full_right","any_right")]
  print(k,"paired strata",q)
for k in ("group","sha","ids"):print(k,"overlap of the changed items",len(parents[0][k]&parents[1][k]))
PY
```
