"""Verify original and circular bookkeeping for the MQ141 live audit.

Run unittest discover -s tests -p 'test_mq143*.py'. No captures are required.
"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import mq143_smoke as audit


class CycleTest(unittest.TestCase):
    def test_rotate(self):
        for s in ("ADCB","BADC","CBAD","DCBA","AB","BA"):
            self.assertEqual(audit.status(list(s)),"stable")
        self.assertEqual(audit.status(["A","A"]),"letter")
        self.assertEqual(audit.status(list("ABCD")),"other")
        self.assertEqual(audit.status(["","A"]),"unanswered")
        with self.assertRaises(ValueError):
            audit.status(["A","D"])

    def test_cost_and_disagreement(self):
        def record(x):
            return dict(answers=x,fees=[dict(inputs=2,tokens=5),dict(inputs=2,tokens=6)])
        rows=[dict(options=["A","B"])]
        answers=[dict(D1=record(["A","B"]),D2=record(["B","A"]),M=record(["A",""]),
                      Full=record(["B",""]))]
        a=audit.compare(rows,answers,"Full")
        self.assertEqual((a["vs_D1"],a["vs_D2"],a["vs_M"]),(1,0,1))
        self.assertEqual((a["unanswered"],a["blank"],a["blank_slots"]),(1,0,1))
        self.assertEqual((a["requests"],a["tokens"]),(2,5))

    def test_direct(self):
        row=dict(question="Which direction?",options=["A. x","B. y","C. z","D. w"])
        item=audit.req.api.prepare(row["question"],row["options"],"D1",None)
        indices,unique,packets={},{},{}
        for j in range(4):
            job,=audit.req.api.requests(item,j,"q4")
            spec=audit.req.runtime.visible(job,None)
            indices[audit.req.signature(spec)]=j
            unique[j]=dict(spec=spec)
            values=[0,0]+[100]*8+[0,0]
            values[[11,10,1,0][j]]=1
            packets[j]=dict(scores=values)
        capture=dict(jobs=dict(index=indices,unique=unique),packets=packets)
        self.assertEqual(audit.direct(row,"q4",capture,"DCBA"),list("DCBA"))
        with self.assertRaises(ValueError):
            audit.direct(row,"q4",capture,"CDAB")


if __name__=="__main__":
    unittest.main()
