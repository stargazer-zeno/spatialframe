"""Synthetic controls for MQ145 official scoring and group comparisons.

Run unittest discover -s tests -p 'test_mq145*.py'. No dataset or model access.
"""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import mq145_pairs as pairs
from mq141_requests import submissions
from mq145_fees import physical,req,sensor_totals
from mq145_precision import path_stats,ev


def fixture():
    rows=[]
    refs=[]
    files={}
    groups=[]
    for i,(family,n) in enumerate([("animal4",4),("animal2",2),("human2",2),("human2",2)]):
        rows.append(dict(uid=str(i),key="sample"+str(i),family=family,options=list("ABCD"[:n]),
                         sha="shared" if i>1 else str(i)))
        refs.append(dict(id=rows[-1]["key"],n=n,family=family,answer="A"))
        groups.append(dict(uid=str(i),**{k:str(i) for k in pairs.VIEWS}))
    for model in pairs.MODELS:
        values=["ADCB","AA","BA","BA"]
        decisions=[{a:dict(answers=list(x)) for a in pairs.ARMS} for x in values]
        files[model]=submissions(rows,decisions)
    return rows,groups,refs,files


class Panels(unittest.TestCase):
    def test_four_slots_and_circular(self):
        rows,groups,refs,files=fixture()
        result,traces=pairs.evaluate(rows,groups,refs[::-1],files,100)
        for key,correct in (("original",2),("circular",1)):
            q=result[key]["official"]["iv"]["Full"]
            self.assertEqual(q["correct"],correct)
            self.assertEqual(q["by_family_correct"]["animal4"],1)
        shared=result["original"]["shared"]["Full"]
        self.assertEqual((shared["wrong"],shared["wrong_images"]),(2,1))
        self.assertIn("Full",traces["circular"]["1"]["wrong"])

    def test_abstentions(self):
        rows,goldgroup,refs,files=fixture()
        for k in ("original","circular"):
            files["iv"]["M"][k][-1 if k=="original" else -2]["prediction"]=""
        x,_=pairs.evaluate(rows,goldgroup,refs,files,40)
        scores=x["original"]["shared"]["M"]
        self.assertEqual(scores["blank_by_model"],[0,0,1])
        self.assertEqual((scores["unhit"],scores["wrong"]),(2,1))

    def test_order_and_width(self):
        rows,_,_,files=fixture()
        for k,v in (("id","sample1"),("shift",False),("prediction","D")):
            panel=deepcopy(files["iv"])
            panel["Full"]["circular"][6][k]=v
            with self.assertRaises(ValueError):
                pairs.validate(rows,panel)
        panel=files["q4"]
        panel["M"]["original"][0]["prediction"]="B"
        with self.assertRaisesRegex(ValueError,"original"):
            pairs.validate(rows,panel)

    def test_group_and_reference_binding(self):
        rows,groups,refs,files=fixture()
        with self.assertRaisesRegex(ValueError,"group"):
            pairs.evaluate(rows,groups[::-1],refs,files,10)
        refs[0]["family"]="human2"
        with self.assertRaisesRegex(ValueError,"reference"):
            pairs.evaluate(rows,groups,refs,files,10)

    def test_exact_families(self):
        scores=np.zeros((8,len(pairs.ARMS),3),bool)
        scores[:,pairs.ARMS.index("Full"),0]=True
        separate=pairs.paired(scores,np.arange(8),100)["comparisons"]
        self.assertEqual(separate["M"]["p"],[2/256,1.,1.])
        self.assertEqual(separate["M"]["holm"][0],6/256)
        self.assertEqual(separate["D2"]["holm"][0],30/256)
        self.assertEqual(separate["M"]["ci95"][0],[100.,100.])
        paired=pairs.paired(scores,np.arange(8)//2,100)["comparisons"]
        self.assertEqual(paired["M"]["p"][0],2/16)
        self.assertEqual(paired["M"]["net"][0],8)

    def test_within_group_cancellation(self):
        scores=np.zeros((4,len(pairs.ARMS),3),bool)
        scores[0,pairs.ARMS.index("Full")]=True
        scores[1,pairs.ARMS.index("M")]=True
        c=pairs.paired(scores,["x","x","y","z"],100)["comparisons"]["M"]
        self.assertEqual(c["gain"],[1]*3)
        self.assertEqual(c["harm"],[1]*3)
        self.assertEqual(c["ci95"],[[0,0]]*3)


class Accounting(unittest.TestCase):
    def test_physical(self):
        actual={}
        packets={}
        for i,n in enumerate([3400,3400,3420,3420,3400,3410]):
            view=str(i//2)
            text="prompt"+str(i)
            k=req.checksum([view,text])
            actual[k]=dict(view=view,spec=dict(text=text))
            packets[k]=dict(tokens=n,tiles=13)
        inputs=dict(jobs=dict(unique=actual,index={k:k for k in packets}),packets=packets,
                    bill=dict(tiles=13,encoded_views=3,padded=4*3420+2*3410,calls=2))
        self.assertEqual(physical("iv",inputs)["tiles"],39)
        inputs["bill"]["padded"]-=1
        with self.assertRaisesRegex(ValueError,"billing"):
            physical("iv",inputs)
        inputs["packets"]=dict(reversed(list(packets.items())))
        with self.assertRaisesRegex(ValueError,"order"):
            physical("iv",inputs)

    def test_partial_detection(self):
        p=dict(uid=1,depth=False,cache=dict(frame=dict(failed=False),
               detect=dict(failed=True,args=dict(noun="ball"))))
        obs=dict(uid=1,depth_seconds=None,bills={a:{} for a in pairs.ARMS})
        out=sensor_totals([dict(uid=1,part="leg")],[p],[obs])["physical"]
        self.assertEqual(out["known_categories"],0)
        self.assertEqual(out["uncertain_category_calls"],1)
        self.assertEqual(out["failed"],1)

    def test_precision_switch(self):
        a=[1.,1.]+[0.]*10
        t=dict(native=a,rounded=a,fp=[1.,1.001]+a[2:],error=0.)
        run={v:{m:[deepcopy(t),deepcopy(t)] for m in ev.MODES} for v in ("joint","isolated")}
        run["joint"]["single"][0]["fp"][1]=.99
        counts=path_stats(dict(n=2),dict(packets=[1,2]),run)
        self.assertEqual(counts["native_ever_tied"],2)
        self.assertEqual(counts["native_variable"],0)
        self.assertEqual(counts["fp_reversed"],1)
        self.assertEqual(counts["tie_resolved"],2)


if __name__=="__main__":
    unittest.main()
