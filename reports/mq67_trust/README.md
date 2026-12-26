# MirrorQA · 模型对位置与问题都敏感，能据此判断它答对了吗？

2026-12-26 UTC，MQ67。本文记录[预设检验](protocol.md)、负结果和复现方式。**双重干预在两个模型上都没有超过普通置信度。** 在相同保留量下，4B 和 8B 各少保留 19 和 6 道正确答案。切换到原图回退也未补回损失。建议停止扩大这一可靠性方案。

[MQ55](../mq55_shift/README.md) 观察到把彩环移走会削弱模型对原问题的利用。这里进一步检验这种变化能否逐题预测模型的正误。以原位置的原题与异题分差为 Q，再扣除移位后的同一分差得到 I。两者都按模型原判断的方向取符号，数值越大越信任原答案。M 仅看原题换色校正后的绝对分差。各方法排序时都使用相同的原答案。

## 可比较的样本

MirrorQA 已曝光训练题 609 道。174 道没有双候选，31 道无法平移双环，5 道缺少同部位错配问题。剩余 399 道中，手 163、脚 154、腿 82。Qwen3.5-4B 和 Qwen3-VL-8B-Instruct 分别按自己的 90 和 91 个错配连通组配对重抽 10000 次。两个模型的错配问题可能不同。

404 道可平移题中，MQ55 与 MQ54 原位判定差异分别为原题 2 / 3 道、异题 3 / 7 道。237 道可平移下肢题与 [MQ66](../mq66_recover/README.md) 的 F 分别相差 2 / 1 道。四个条件均用 MQ55 同批响应。分数封存后才加载本轮训练答案。未使用正式验证或测试答案。

## 先识别错误，再尝试修复

以下均按 4B / 8B 排列。AUROC 衡量随机一对正确和错误回答中，正确回答排得更靠前的概率，并列按一半计。保留原答案的前 299 道约占 75%，余下 100 道改用原图双序直接答。全量统计含主组外 210 道固定答案，答对 121 / 113 道。各方法全量均无未答。

|排序方式|AUROC|保留答对 / 299|回退改对与改错|全量答对 / 609|每模型逻辑输入|
|---|---:|---:|---:|---:|---:|
|M 原位分差|0.782 / 0.723|252 / 232|+27 −19 / +20 −25|429 / 399|1418|
|Q 只替换问题|0.782 / 0.769|249 / 246|+24 −20 / +29 −22|425 / 411|2216|
|P 只移动位置|0.620 / 0.630|234 / 222|+18 −19 / +17 −23|420 / 398|2216|
|I 双重干预|0.627 / 0.676|233 / 226|+16 −26 / +17 −24|411 / 397|3812|
|Z 错配控制|0.627 / 0.606|236 / 232|+19 −21 / +21 −21|419 / 404|3812|
|R 随机|0.484 / 0.493|222 / 212|+13 −24 / +11 −41|410 / 374|1418|
|不回退|—|—|—|421 / 404|1218|
|主组全部原图直接答|—|—|—|374 / 336|1218|
|主组使用历史监督双环 B|—|—|—|427 / 410|1218|

![不同保留比例的准确率](coverage.svg)

|I 的配对差及 95% 区间|4B|8B|
|---|---:|---:|
|相对 M，AUROC × 100|−15.45 [−21.38, −9.33]|−4.71 [−11.09, 1.67]|
|相对 M，保留准确率百分点|−6.35 [−9.43, −3.28]|−2.01 [−5.48, 1.56]|
|相对 M，回退后正确题数|−18 [−29, −5]|−2 [−14, 9]|
|相对不回退，正确题数|−10 [−22, 2]|−7 [−18, 6]|

上述正确数区间在主组内重抽，每次按抽到的题数重新计算保留量。组大小不等，重抽总题数允许波动。I 在手、脚、腿的 AUROC 分别为 0.636、0.602、0.495 / 0.707、0.623、0.654，对应 M 为 0.890、0.697、0.736 / 0.858、0.597、0.775。8B 脚题方向不同，无法支持跨模型稳定增益。

I 每个主组样本需要八次图文输入，M 只需两次。表中再计入 100 道原图双序回退和主组外 210 道的双序输入。全部来自历史回放，本轮未新增模型前向计算。原位与移位四条件的实际采集覆盖每模型 404 × 8 次输入，历史直接答来自另一轮。逻辑输入无法代表端到端耗时。

## 事后检查，未纳入判据

- 移位后的原题与异题分差单独按符号答题仍对 288 / 272 道。按原预测方向对齐后，该分差预测原答案正误的 AUROC 为 0.732 / 0.686。由 Q 换成 I，4B 的保留集合更换 45 道，移出 36 道正确，移入 20 道正确。8B 更换 51 道，移出 40 道正确，移入 20 道正确。减掉的量含有预测信息。现有结果无法区分剩余局部视觉线索、场景信息和提问偏差的贡献。
- 在 399 道中，标记和直接答都正确的有 205 / 163 道，都错误的有 51 / 48。只有直接答正确的有 48 / 60，只有标记正确的有 95 / 128。I 转交的 100 道含 33 / 35 道原错误，直接答仅修复 16 / 17 道。识别错误只是第一步，后续更值得测量另一种观察能否提供有效纠错证据。
- Q 的 8B 结果值得作为强对照保留。4B 的 Q 和 M 排序能力接近，回退后 Q 少答对 4 道。未据此调整主方法或择优改报。

## 复现和证据

[完整汇总](results.json) · [独立核对](verify.json) · [追加诊断](audit.json)。每个模型从原始词分核验 1616 个条件分差、5481 个策略决策、30 项 AUROC、30 项保留计数。显式复制连通组样本复算四个配对区间。使用 Python 3.10、NumPy，仓库根目录执行。BASE、ARCHIVE 分别是 MQ16、MQ8 根目录，GRID 是 MQ51 的 capture，INPUT 是 MQ53 的 input，MQ54、MQ55、MQ66 为对应运行根目录，ROOT 指向不存在的目录。需保留上游原始采集及路径指针，公开汇总无法代替原始数据。

~~~bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir "$ROOT"
python -B scripts/mq67_predict.py "$BASE" "$ARCHIVE" "$GRID" "$INPUT" "$MQ54" "$MQ55" "$MQ66" "$ROOT"
sha256sum scripts/mq67_predict.py "$ROOT"/predictions/* > "$ROOT/predictions.sha256"
sha256sum -c "$ROOT/predictions.sha256"
python -B scripts/mq67_score.py "$BASE" "$ROOT"
python -B scripts/mq67_verify.py "$BASE" "$MQ54" "$MQ55" "$ROOT" "$ROOT/verify.json"
python -B scripts/mq67_chart.py "$ROOT/score/results.json" "$ROOT/coverage.svg"
python -B -m unittest discover -s tests -p 'test_mq67*.py' -v
~~~

追加诊断直接从封存预测计算。

~~~bash
python -B - "$BASE" "$ROOT" <<'PY'
import sys
sys.path.insert(0,'scripts')
from mq67_score import plan, labels, LOWER, Path, array, load, np, dump, auc
a,s=map(Path,sys.argv[1:])
idx=plan(a)[1];truth=labels(idx,('hand',))+labels(idx,LOWER)
audit={}
for k in ['q4','q8']:
 d=array(s/'predictions'/(k+'.npz'))
 y=truth[d['ids']][d['use']]
 a0,b,c,e=d['matrix'].T
 pred=np.sign(a0)
 hit=pred==y
 alt=d['direct'][d['use']]==y
 keptQ,keptI=[np.isin(np.arange(399),d['ranking'][i,:299]) for i in [1,3]]
 for j,mask in [(1,keptQ),(3,keptI)]:assert np.sum(hit&mask)==load(s/'score/results.json')['models'][k]['stats']['QI'[j//2]]['retained']['75']
 t=pred*(c-e)
 np.testing.assert_allclose(d['scores'][3],d['scores'][1]-t,atol=1e-12)
 out=dict(moved_contrast_auc=auc(t,hit),moved_correct=int(sum(np.sign(c-e)==y)),moved_zero=int(sum(c==e)),direct_only=int(sum(~hit&alt)),marker_only=int(sum(hit&~alt)),both_wrong=int(sum(~hit&~alt)),both_correct=int(sum(hit&alt)))
 for name,mask in [('removed',keptQ&~keptI),('added',keptI&~keptQ)]:
  out[name]=[int(sum(mask)),int(sum(mask&hit)),int(sum(mask&alt))]
 for j,name in enumerate(['M','Q','P','I','Z','R']):
  drop=d['ranking'][j,299:]
  out[name]=[int(sum(~hit[drop])),int(sum(~hit[drop]&alt[drop])),int(sum(hit[drop]&~alt[drop]))]
 print(k,out);audit[k]=out
dump(s/'audit.json',audit)
PY
~~~
