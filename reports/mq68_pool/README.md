# MirrorQA · 同一动作看两个位置，能减少左右判断错误吗？

2026-12-26 UTC，MQ68。用于决定是否继续研究移动标记。**停止在这套档案上组合四个分差。** 两种模型上，原位和移位的问题对比取平均，都比只用原位少答对 2 道。后者每道仅需一半的图文输入。详见[预案](protocol.md)、[完整统计](results.json)、[独立复核](verify.json)和[下一阶段研究设计](research.md)。

## 假设与范围

[MQ55](../mq55_shift/README.md) 表明双环位置对总体成绩有影响。[MQ67](../mq67_trust/README.md) 发现扣除移位后的信号无助于识别逐题错误。这里反向检验保留这些信号是否有助于答题。原位时，将原问题的换色校正分差减去同部位异题分差，得到 Q。移动两个环后同样得到 T。主方法 U 对 Q 与 T 等权平均，再根据正负判断人体左右。

沿用曝光过的 609 道训练题。399 道同时满足可平移和有错配问题的条件。其余 210 道沿用 MQ67 基线，包含 174 道没有双候选、31 道不能平移和 5 道无异题。先封存新预测，再联结训练答案。未用正式验证或测试答案。没有新增模型推理。

## 主比较

各格为 Qwen3.5-4B / Qwen3-VL-8B-Instruct 的正确题数。所有策略均无未答。手、脚、腿三栏只含主组。最后一列为全量每模型需要的逻辑图文输入，不含姿态、检测、生成错配问题的成本，未测部署速度。

|策略|主组 399|全量 609|手 163|脚 154|腿 82|输入|
|---|---:|---:|---:|---:|---:|---:|
|D 原图直接答|253 / 223|374 / 336|136 / 99|75 / 79|42 / 45|1218|
|A 原位原题|300 / 291|421 / 404|139 / 135|94 / 97|67 / 59|1218|
|B 历史监督双环|306 / 297|427 / 410|141 / 141|102 / 96|63 / 60|1218|
|Q 原位提问对比|302 / 300|423 / 413|145 / 146|98 / 97|59 / 57|2016|
|T 移位提问对比|288 / 272|409 / 385|137 / 132|95 / 92|56 / 48|2016|
|V 两处原题均值|294 / 288|415 / 401|143 / 143|91 / 87|60 / 58|2016|
|I 两处提问对比之差|259 / 264|380 / 377|124 / 120|90 / 91|45 / 53|3612|
|Z 异图移位对照|277 / 266|398 / 379|128 / 121|92 / 90|57 / 55|3612|
|U 两处提问对比均值|300 / 298|421 / 411|147 / 145|92 / 99|61 / 54|3612|

- 相对 A，U 在 4B 改对 44 道、改错 44 道，差 0.00 [−5.50, 5.04] 个百分点。在 8B 改对 46 道、改错 39 道，差 +1.75 [−3.44, 6.59] 个百分点。
- 相对 Q，U 在 4B 改对 15 道、改错 17 道，差 −0.50 [−3.22, 2.08] 个百分点。8B 改对 14 道、改错 16 道，差 −0.50 [−3.09, 2.18] 个百分点。两模型分别按 90、91 个错配连通组配对重抽 10000 次，种子 20261226，报告 95% 百分位区间。
- Q 和 T 同时正确 252 / 244 道，同时错误 61 / 71 道。分歧 86 / 84 道，只有 Q 正确 50 / 56，只有 T 正确 36 / 28。U 在分歧中答对 48 / 54 道。移位可以带来正确答案，等权合并却未可靠识别何时应采纳。
- U 比 Z 多答对 23 / 32 道，说明用其他照片替代会影响判断。Z 破坏了图像和响应之间的对应，不能据此证明 U 优于省去移位的 Q。U 相对 A 在手题净增 8 / 10 道，下肢净减 8 / 3 道。两模型均未通过区间和部位判据。

## 同题换图

只保留题面和选项相同、照片和来源均不同的图对。每个题面内先算两图都答对的比例，再对题面等权。图对复用照片，样本量不足以推断泛化。

|图对|A|Q|U|
|---|---:|---:|---:|
|应改变答案，40 对、17 个题面|60.78% / 46.57%|68.63% / 63.24%|62.75% / 58.33%|
|应保持答案，68 对、31 个题面|50.25% / 54.09%|52.40% / 60.00%|59.39% / 54.62%|

两模型的 U 都通过相对 A 的图对判据，但应变组都低于 Q。按冻结方案保留全部结果。

## 事后检查

[检查范围](supplement.md) · [结果](supplement.json)。在 399 道中，Q 相对原图直接答 D 多对 49 / 77 道，差 +12.28 [6.19, 18.66] / +19.30 [10.89, 26.90] 个百分点。Q 同时改变视觉输入、提问方式和身体侧解码，还使用更多输入，不能把增益归给错配提问。相对 A 只多对 2 / 9 道，区间 [−4.40, 4.94] / [−2.72, 6.76]。相对 B 少对 4 道 / 多对 3 道，区间 [−6.29, 4.01] / [−4.19, 5.38]。手题 Q 相对 A 的两组区间也跨零，不能事后改成手部成功。两个模型在相同下肢题上同时改对 8 道，同时改错 15 道。

## 复现

Python 3.10、NumPy，在仓库根目录运行。BASE 为 MQ16 运行根目录，PREVIOUS 为 MQ67 运行根目录，ROOT 为全新输出目录。公开目录仅含脱敏汇总。独立实现从 MQ67 四列连续分差重建每模型 5481 个判断，核对 54 项计数、36 项图对统计和 7 个区间。上游词分到四列分差的核查见 MQ67。

~~~bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir "$ROOT"
python -B scripts/mq68_predict.py "$BASE" "$PREVIOUS" "$ROOT"
sha256sum scripts/mq68_predict.py "$ROOT"/predictions/* > "$ROOT/predictions.sha256"
sha256sum -c "$ROOT/predictions.sha256"
python -B scripts/mq68_score.py "$BASE" "$ROOT"
python -B scripts/mq68_verify.py "$BASE" "$PREVIOUS" "$ROOT" "$ROOT/verify.json"
python -B -m unittest discover -s tests -p 'test_mq68*.py' -v
~~~

事后核对只读取已冻结的答案和训练标注。

~~~bash
python -B - "$BASE" "$ROOT" <<'PY'
import sys
sys.path.insert(0,"scripts")
from mq68_score import plan,labels,LOWER,array,np,Path,dump,require
a,r=map(Path,sys.argv[1:])
idx=plan(a)[1]
truth=labels(idx,("hand",))+labels(idx,LOWER)
m=[array(r/"predictions"/(k+".npz")) for k in ("q4","q8")]
for key in ("ids","use","part"):
 np.testing.assert_array_equal(m[0][key],m[1][key])
d=m[0]
valid=d["use"]
part=d["part"]
y=truth[d["ids"][valid]]
answers={}
for field in ("active","hand","lower","foot","leg"):
 ix=part==field
 if field=="active":ix[:]=True
 if field=="lower":ix=part!="hand"
 answers[field]={}
 for ref in "ABD":
  vals=[]
  for bank in m:
   values=np.array([bank[k][valid][ix]==y[ix] for k in ("Q",ref)],int)
   delta=values[0]-values[1]
   links,groups=np.unique(bank["linked"][ix],return_inverse=True)
   n=len(links)
   w=np.random.default_rng(20261226).multinomial(n,[1/n]*n,size=10000)
   rate=(w@np.bincount(groups,weights=delta))/(w@np.bincount(groups))
   rec=dict(groups=n,pp=float(100*delta.mean()),ci=(100*np.quantile(rate,[.025,.975])).tolist(),
            gains=int(sum(delta>0)),losses=int(sum(delta<0)))
   vals.append((rec,delta))
  joint=np.stack([e[1] for e in vals])
  row=dict(q4=vals[0][0],q8=vals[1][0],joint_gain=int(sum((joint==1).all(0))),
           joint_loss=int(sum((joint==-1).all(0))))
  answers[field][ref]=row
  if ref=="A" or field=="active":print(field,ref,row)
dump(r/"supplement.json",answers)
PY
~~~
