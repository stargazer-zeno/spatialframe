"""Check MQ144 readouts and resource accounting with synthetic score records.

Run unittest discover -s tests -p 'test_mq144*.py'. No archives or GPUs.
"""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq144_budget import cost,summarize
from mq144_readout import analyze,delta,letter,offline,rank,MODES


def cases():
    rows,raw,packs=[],[],[]
    for i in range(21):
        n=2 if i<19 else 4
        extra=4 if i<5 else 2 if i<7 else 0
        keys=list(range(n+extra))
        v=[1.,1.]+[0.]*8+[1.,2.]
        hist=dict(logits=[v[:10]]*n,views=1,first=n,pad=7,direct_only=i<6) if i<9 else None
        views=[0,1,2] if extra else [0]
        rows.append(dict(uid=i,keys=keys,n=n,lengths=[7]*n+[10]*extra,
                         stratum="common/local" if i==0 else "other",history=hist,views=views))
        raw.append(dict(uid=i,packets={k:dict(scores=v) for k in keys}))
        t=dict(native=v,rounded=v,fp=[1.,1.001]+v[2:],hidden="x",error=0.)
        run={m:[deepcopy(t) for _ in (keys if m=="mixed" else keys[:n])] for m in MODES}
        packs.append(dict(uid=i,bill=dict(inputs=len(keys)),views=len(views),
                          joint=run,isolated=deepcopy(run),visual_hashes=["a","a"]))
    return rows,raw,packs


class Diagnostics(unittest.TestCase):
    def test_bf16(self):
        self.assertEqual(rank(-1.)-rank(-1.0078125),1)
        self.assertEqual(rank(-0.),rank(0.))
        self.assertEqual(rank(2.**-133)-rank(-2.**-133),2)
        for x in [float("nan"),0.01]:
            with self.assertRaises(ValueError):
                rank(x)

    def test_slots(self):
        a=[1.,1.]+[8.]*8+[3.,2.]
        b=a[::-1]
        self.assertIsNone(letter(a,2))
        self.assertEqual(letter(a,4),2)
        self.assertEqual(delta(a,b,2)["tie_to_choice"],1)
        self.assertEqual(delta(a,b,4)["switch"],1)
        with self.assertRaises(ValueError):
            letter(a[:10],4)

    def test_group_and_spacing(self):
        rows,raw,_=cases()
        output=offline(rows,raw)
        self.assertEqual(output["bf16_gaps"],{"0":38,"3":8})
        self.assertEqual(output["historical"]["changed_layout"]["orders"],14)
        self.assertEqual(output["historical"]["same_layout"]["orders"],4)
        raw[0]["packets"].pop(1)
        with self.assertRaisesRegex(ValueError,"order"):
            offline(rows,raw)

    def test_actual_denominators(self):
        rows,raw,pack=cases()
        x=analyze(rows,raw,pack)
        self.assertEqual(x["check"]["first_exact"],70)
        self.assertEqual(x["modes"]["joint_mixed"]["tie_to_choice"],38)
        self.assertEqual(x["altered_only"]["vision_copies"]["orders"],14)
        self.assertEqual(x["altered_only"]["joint_direct_single"]["orders"],46)
        pack[-1]["joint"]["mixed"][0]["hidden"]="bad"
        with self.assertRaisesRegex(ValueError,"reuse"):
            analyze(rows,raw,pack)

    def test_costs(self):
        self.assertEqual(cost("iv",[3400]*2+[3420]*4,13,True),
                         dict(inputs=6,batches=2,tokens=20480,padded=20520,tiles=39,max_length=3420))
        self.assertEqual(cost("q8",[200,210,190,220],0,True)["padded"],880)
        with self.assertRaises(ValueError):
            cost("iv",[4096],1,False)
        g=summarize([dict(primary=i,near=i,wording=i//2,combined=i//2) for i in range(5)])
        self.assertEqual(g["combined"],dict(groups=3,singles=1,largest=2))
        self.assertEqual(g["primary"]["singles"],5)


if __name__=="__main__":
    unittest.main()
