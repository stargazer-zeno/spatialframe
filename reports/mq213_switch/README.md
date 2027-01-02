# MQ213 · 换问膝盖时，模型知道何时该换侧吗？

用途　检验[预定的换侧学习方案](protocol.md)。脚踝与膝盖通常同序。让一个模型只判断两者是否反序，另一个直接判断膝盖的顺序，看哪个更能保留正确答案并修正错误。

**主比较没有改善。** 中心框下判断哪边膝盖沿人体朝向更靠前，两张图都答对时才得分。学习换侧答对 162/273 对，原样沿用踝答案答对 163 对。换对 0 对，损失 1 对，12 人持平、1 人下降。差为 −0.37 个百分点，按人重抽的 95% 区间为 [−1.10, 0.00]，删一人范围 [−0.40, 0.00]，枚举整人符号翻转的双侧 p=1。不能据此断言两者等效。

![换侧接近复制。直接分类的膝身体成绩更高，八项全对反而更低。](effects.svg)

[训练记录](work.json) · [预测封存](lock.json) · [完整统计](results.json) · [核验](audit.json) · [论文材料](../../paper/human_spatial_v4/switch_prediction.md) · [下一步](next.md)

## 如何比较

ASPset-510 开发中使用过的训练侧共 13 人，每人 21 个时刻，每个时刻分别看两个机位。每张图的输入只有左右肩、髋、膝、踝的归一化二维坐标。先锁定自动姿态的判断，再打开参考。问题和所问部位已知。按人留出，训练折互有重叠，区间和检验只描述此批受试者，不能替代新来源验证。

1. 全部方案沿用同一 [MQ209](../mq209_lifting/README.md) 几何踝答案。**学习换侧**在训练折用三维坐标推导膝踝是否反序。相应 logit 大于零才翻转预测踝答案。**直接分类**预测有符号膝距离是否为正。两模型同结构、同初态、同抽样，训练参数和梯度各自独立。固定未经加权的二元交叉熵，不用评估样本设阈值。身体方向取右减左位移在躯干前轴的投影，相机方向取负深度差。
2. [MQ211](../mq211_joint/README.md) 的专训联合和专训标量分别有无三维坐标辅助损失，都直接回归膝间距离。[MQ212](../mq212_queries/README.md) 的条件预测与几何计算取完整监督模型 F 的两种膝答案。本轮把踝答案统一换为冻结几何踝，因此这两项的八项全对不能照抄原表。
3. 踝为 A、膝为 K，身体为 B、相机为 C。单图分母 546，其余列均要求两个机位都答对，分母 273。膝四项合并 KB 和 KC，身体四项合并 AB 和 KB，八项是两部位两参考系在两图上全部正确。未答计错，本批没有未答。

| 方法 | KB 单图 | KB 两图 | AB | AC | KC | 膝四项 | 身体四项 | 八项 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 沿用踝 | 402 | 163 | 185 | 153 | 154 | 95 | 158 | 81 |
| 学习换侧 | 400 | 162 | 185 | 153 | 153 | 94 | 157 | 80 |
| 直接分类 | 417 | 178 | 185 | 153 | 148 | 93 | 141 | 56 |
| 专训联合 | 399 | 166 | 185 | 153 | 156 | 91 | 136 | 59 |
| 专训标量 | 396 | 167 | 185 | 153 | 159 | 94 | 136 | 59 |
| 条件预测 | 386 | 161 | 185 | 153 | 156 | 87 | 137 | 61 |
| 几何计算 | 335 | 109 | 185 | 153 | 148 | 60 | 91 | 36 |

## 直接分类赢在哪里

直接分类的 KB 两图全对为 178，比沿用踝多 15 对。事后配对比较中，改对 39 对、损失 24 对，8 人提高、2 人持平、3 人下降。差为 +5.49 个百分点，整人重抽 95% 区间 [0.37, 10.26]，删一人范围 [4.76, 6.75]。符号翻转双侧 p=0.0762。独立人物少，推断方法给出的证据强度有差别。这项探索性对照没有多重比较校正。

按真值分组，53 对身体反序里直接分类通过 16 对，沿用踝通过 5 对。220 对同序里分别通过 162 和 158 对。尽管如此，膝四项从 95 降至 93，八项从 81 降至 56。**单个问题的收益没有转化为同一组问题的完整收益。** 使用同一答案的策略在同序样本上本来就容易同时答对两问，也永远不可能在反序图上同时答对。

## 换侧是否真的发生

身体有 106 张反序和 440 张同序，相机有 53 张反序和 493 张同序。换对是反序时踝与膝都对，换反是反序时两项都错，误换是同序时两问给出了相反答案。误换不一定使膝问题答错，因为原踝也可能已错。以下动作均以冻结踝答案为参照。

| 方法 | 身体换对 | 换反 | 误换 | 相机换对 | 换反 | 误换 |
|---|---:|---:|---:|---:|---:|---:|
| 沿用踝 | 0 | 0 | 0 | 0 | 0 | 0 |
| 学习换侧 | 0 | 0 | 2 | 0 | 0 | 1 |
| 直接分类 | 29 | 9 | 71 | 12 | 1 | 78 |
| 专训联合 | 16 | 11 | 68 | 13 | 1 | 63 |
| 专训标量 | 17 | 11 | 74 | 13 | 1 | 62 |
| 条件预测 | 11 | 13 | 56 | 11 | 1 | 70 |
| 几何计算 | 21 | 8 | 126 | 14 | 1 | 88 |

学习换侧只在身体方向触发 2 次，相机方向触发 1 次。三次都在同序样本上把原本正确的膝判断改错。在两个参考系上，实际需要换侧时均未触发。它在固定规则下几乎总是沿用踝答案。

## 输入与批次

下表只报 KB 两图全对。分批列使用中心框。直接分类的收益主要在前两批，第三批低于沿用踝。参考投影用已知相机和三维点生成，不能作为真实图像方法的成绩。

| 方法 | 中心框 | 最大框 | 参考投影 | 第一批 65 | 第二批 130 | 第三批 78 |
|---|---:|---:|---:|---:|---:|---:|
| 沿用踝 | 163 | 166 | 191 | 36 | 79 | 48 |
| 学习换侧 | 162 | 165 | 189 | 36 | 79 | 47 |
| 直接分类 | 178 | 169 | 202 | 46 | 87 | 45 |
| 专训联合 | 166 | 158 | 194 | 42 | 82 | 42 |
| 专训标量 | 167 | 167 | 193 | 44 | 81 | 42 |
| 条件预测 | 161 | 146 | 183 | 39 | 76 | 46 |
| 几何计算 | 109 | 113 | 126 | 28 | 52 | 29 |

## 事后诊断

**训练涉及的姿态上也很少触发。** 将每个末步模型用于三个机位的归一化参考投影。按每折训练人物计入的 2,919,492 行含重复观测，并非独立样本，也不代表每行都被抽中训练。身体方向真反序 603,936 行，预测反序 13,882 行（0.48%），其中 7,605 行真反序。留人投影每行只计一次，共 243,291 行，其中真反序 50,328 行，触发 1,358 行（0.56%），命中 459 行。相机方向留人投影真反序 27,348 行，触发 575 行，命中 74 行。

固定零分界下决策近乎恒定，但连续分数具有一定排序信息。身体与相机的合并 ROC AUC 在训练人物投影上为 0.719、0.680，在留人投影上为 0.704、0.669，在 546 个中心框输入上为 0.654、0.611。并列分数计半。三批观测相关，不把行数当显著性检验的样本量。这些数据不能区分特征受限、类别比例和损失设计的因果贡献。没有据此改阈值。

**镜像一致性。** 对归一化二维骨架取水平反射并交换每对左右关节。在对应的三维变换中，膝和踝的两类有符号距离都应反号，两者是否反序应不变。546 张中心框输入中，直接分类的身体方向有 119 张没有反号，相机方向有 50 张没有反号。最大框对应 102、57 张。换侧分类的结果在中心框有 4、0 张改变，最大框有 3、0 张改变。恒定输出也能通过后一种检查，不能把一致性解释成正确率。检查对象是合成变换后的姿态，未测镜中图像识别或自然语言理解。

## 可复现设置

使用官方训练侧 81,097 个时刻、三个机位共 243,291 项观测。每折整人留出。两层各 128 单元 SiLU 和两个分类输出，每折 512 步，每步 512 行。AdamW，学习率 0.001，衰减 0.01。每折种子 20270102 加零起编号。初始、256、512 步各保存一次，39 个检查点包含优化器、抽样摘要、损失、随机状态和代码版本。未封存训练可使用相同输入和配置加 `--resume` 恢复。统计种子 20270102，按人重抽 10,000 次，枚举 8,192 种符号翻转。

单卡 A100，训练进程 41.84 秒，训练循环 34.88 秒，峰值分配 88.86 MiB。推理进程 8.41 秒，峰值分配 33.16 MiB。含读取折参数，两套模型共 0.43 秒，不含历史姿态提取。CPU 和 GPU 的 30,576 项方向一致，最大连续量偏差低于 1.91×10⁻⁶。评分重放逐字节一致，独立核对 2,184 个参考方向、45,864 个输出、42 张换侧统计表与 21 个整人比较，差异为零。14 项专项测试通过。

从项目根目录运行。KNEE、TORSO、OLD、LIFT、QUERY 分别为 MQ81、172、180、209、212 的完整本机目录。OUT 是专用空目录。公开汇总不含逐图记录与权重。GPU_UUID 指空闲单卡。环境沿用 Python 3.10.21、NumPy 2.2.6、PyTorch 2.6.0+cu124。训练与网络推理使用单精度，禁用 TF32。

```bash
set -euo pipefail
export PYTHONPATH="scripts:src${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s tests -p 'test_mq213*.py' -v
CUDA_VISIBLE_DEVICES="$GPU_UUID" python -Bu scripts/mq213_train.py "$KNEE" "$TORSO" "$OLD" "$LIFT/train" "$OUT/train"
fit=$(sha256sum "$OUT/train/seal.json" | cut -d' ' -f1)
CUDA_VISIBLE_DEVICES="$GPU_UUID" python -Bu scripts/mq213_lock.py "$LIFT" "$QUERY" "$OUT/train" "$fit" "$OUT/blind"
bp=$(sha256sum "$OUT/blind/seal.json" | cut -d' ' -f1)
python -B scripts/mq213_score.py "$KNEE" "$TORSO" "$OLD" "$LIFT" "$QUERY" "$OUT" "$bp" "$OUT/scored"
sp=$(sha256sum "$OUT/scored/seal.json" | cut -d' ' -f1)
python -B scripts/mq213_audit.py "$LIFT" "$QUERY" "$OUT" "$sp" "$OUT/audit.json"
python -BI scripts/mq213_plot.py "$OUT/scored/results.json" "$OUT/effects.svg"
```

以下代码在上述目录中执行事后诊断。镜像检查用 GPU 和 CPU 分别执行，4,368 个 logit 的正负判断均一致。保留全部折的原始投影分数，训练和主结果保持封存。

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" python -B scripts/mq213_audit.py --mirror "$LIFT" "$QUERY" "$OUT" "$bp" "$OUT/mirror" cuda
python -B scripts/mq213_audit.py --mirror "$LIFT" "$QUERY" "$OUT" "$bp" "$OUT/cpumirror" cpu
cmp "$OUT/mirror/reflection.json" "$OUT/cpumirror/reflection.json"
CUDA_VISIBLE_DEVICES="$GPU_UUID" python -Bu - "$KNEE" "$TORSO" "$OLD" "$OUT" "$fit" <<'PY'
import os,sys,torch as t,numpy as np
from pathlib import Path
from mq213_train import training,network,read,name,code,receipt,TRAIN
knee,torso,old,run=map(Path,sys.argv[1:5])
assert receipt(run/"train",sys.argv[5],code())["parent"]==TRAIN
assert t.cuda.device_count()==1
t.set_num_threads(1)
t.use_deterministic_algorithms(True)
t.backends.cuda.matmul.allow_tf32=False
free,total=t.cuda.mem_get_info()
assert free>=4*2**30
t.cuda.set_per_process_memory_fraction(2*2**30/total,0)
a=training(knee,torso,old)
x=t.as_tensor(a["x"].reshape(-1,16),device="cuda",dtype=t.float32)
who=a["ids"].repeat(3)
net=network(t).cuda().eval()
out=np.empty((13,len(who),2),np.float32)
with t.inference_mode():
 for i in range(13):
  r=read(t,name(run/"train",i,512))
  assert r["meta"]["held"]==i and r["meta"]["code"]==code()
  net.load_state_dict(r["model"])
  out[i]=t.cat([net(z) for z in x.split(8192)]).cpu().numpy()
assert np.isfinite(out).all()
with (run/"probe.npz").open("xb") as f:
 np.savez(f,raw=out,y=a["y"].reshape(-1,4)[:,:2],who=who)
print(os.getpid(),t.cuda.max_memory_allocated()/2**20,out.shape)
for held in (True,False):
 mask=(np.arange(13)[:,None]==who)==held
 print(held,mask.sum(),(out[mask]>0).sum(0))
PY
python -B - "$OUT" <<'PY'
import sys
from pathlib import Path
import numpy as np
from mq209_stats import interval
from mq205_stats import paired
from mq213_data import table
p=Path(sys.argv[1])
r=table(p/"probe.npz")
e=table(p/"scored/evaluation.npz")
h=r["who"]
o=r["raw"]
y=r["y"]
assert y.shape==(243291,2) and np.all(y!=0) and o.shape==(13,len(h),2)
def stats(label,x,v):
 for i in (0,1):
  a=x[:,i].astype(float)
  b=v[:,i]>0
  neg=np.sort(a[~b])
  pos=a[b]
  auc=sum(np.searchsorted(neg,pos,side=q).mean() for q in ("left","right"))/(2*len(neg))
  print(label,i,"n,pos,pred,tp",len(a),len(pos),int((a>0).sum()),int((pos>0).sum()),
        "mean prob,auc",round(float((1/(1+np.exp(-a))).mean()),6),round(auc,6))
for held in (True,False):
 mask=(np.arange(13)[:,None]==h)==held
 stats("held" if held else "in_fold",o[mask],np.broadcast_to(y,o.shape)[mask])
s=table(p/"blind/votes.npz")["s"][0,0]
t=e["y"].reshape(-1,4)
stats("center",s,-t[:,:2]*t[:,[3,2]])
ok=(e["z"][:,0,:,:,3]==e["y"][:,:,3]).all(2)
for rev in (False,True):
 m=((e["y"][:,:,0]!=e["y"][:,:,3]).any(1)==rev)
 print("reversed",rev,m.sum(),ok[:,m].sum(1).tolist())
print("direct minus copy",paired(ok[2],ok[1]),interval(ok[2].astype(int)-ok[1]))
PY
```
