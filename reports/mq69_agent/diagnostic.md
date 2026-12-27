# MQ69 · 固定工具请求后，改答选择贡献多少？

事后分析。主试验已计分，已知 4B 的 O 接受所有 27 次冲突，8B 接受 30 次中的 12 次。只做机制分解，不修改主判据，不按这些结果挑新策略。

先确认 O 与 K 的第一步参数相同。两种策略的第二步各决定一份原图复查名单。在每份名单上分别用 O 和 K 的第三步权重决策，再计算始终采纳或从不采纳直接答的两个参照。固定每次工具调用和初始配色。记 n(X,Y) 为第二步用 X、末步用 Y 时的正确数。O 相对 K 的增量分成两项。复查名单贡献取 n(O,K)−n(K,K) 与 n(O,O)−n(K,O) 的平均，改答贡献取相反替换顺序的对应差均值。二者和必须等于总差。此分析是输出的代数分解，不是训练因果效应。

运行时使用主报告的路径变量和 Python 环境。在 RUN 内生成逐题 diagnostic.npz 与汇总 diagnostic.json。

~~~bash
python -B - "$BASE" "$MQ61" "$RUN" <<'PY'
import sys
sys.path.insert(0, "scripts")
from mq69_score import truth, Path, array, np, KEYS, dump, require
from mq69_replay import policy
a,i,r=map(Path,sys.argv[1:])
locked={}
for k in KEYS:
 w=array(r/"fit"/(k+".npz"))
 o,f=(w[t].mean(0) for t in ("O","K"))
 np.testing.assert_array_equal(o[:4],f[:4])
 for tag in ("mirror","held"):
  d=array(r/"data"/(k+"_"+tag+".npz"))
  p=array(r/"predictions"/(k+"_"+tag+"_hash.npz"))
  rows={}
  for s,x in (("K",f),("O",o)):
   for end,last in (("K",f[10:]),("O",o[10:]),("always",[1,0,0,0,0]),("never",[-1,0,0,0,0])):
    pred,calls,adopt=policy(d,"hash","O",np.r_[x[:10],last])
    np.testing.assert_array_equal(calls,p[s+"_calls"])
    if end==s:np.testing.assert_array_equal(pred,p[s])
    if end=="never":
     np.testing.assert_array_equal(pred,np.where(calls[:,1],p["F"],p["A"]))
    if end=="always":
     np.testing.assert_array_equal(pred,np.where(calls[:,2],p["D"],np.where(calls[:,1],p["F"],p["A"])))
    rows[s+"_"+end]=pred
  locked[k+"_"+tag]=rows
np.savez(r/"diagnostic.npz",**{group+"_"+m:x for group,row in locked.items() for m,x in row.items()})
_,groups=truth(a,i,r)
out={}
for group,rows in locked.items():
 y=groups[group.split("_")[1]][0]
 n={m:int(sum(y==p)) for m,p in rows.items()}
 total=n["O_O"]-n["K_K"]
 select=(n["O_K"]-n["K_K"]+n["O_O"]-n["K_O"])/2
 revise=(n["K_O"]-n["K_K"]+n["O_O"]-n["O_K"])/2
 require(select+revise==total,"decomposition")
 out[group]=dict(counts=n,selection=select,revision=revise,total=total)
 print(group,out[group])
dump(r/"diagnostic.json",out)
PY
~~~
