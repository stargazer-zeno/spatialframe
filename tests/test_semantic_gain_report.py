"""Check sealed-input ordering, exact contrasts, and clustered seed averaging on toy data."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import report_semantic_gain as r


def sample():
    data=[];gold={}
    for i in range(12):
        k=str(i); n=4 if i%3==2 else 2; ans=i%n
        p=dict(id=k,n=n,source_group="s"+str(i//2),request=i%2==0,available=i%4==0,side="left" if i%4==0 else None)
        for name in r.METHODS:
            p[name]=ans
        p["single"]=p["direct"]=(ans+1)%n if i<6 else ans
        p["parent"]=p["geo_zero"]=(ans+1)%n if i in (0,1,2,9) else ans
        p["RL_20261125"]=(ans+1)%n if i==11 else ans
        p["RL_20261126"]=(ans+1)%n if i==0 else ans
        p["RL_20261127"]=(ans+1)%n if i in (0,1) else ans
        gold[k]=dict(family=["human2","animal2","animal4"][i%3],answer="ABCD"[ans],n=n)
        data.append(p)
    return data,gold


class Reporter(unittest.TestCase):
    def test_seed_mean_and_full_denominator(self):
        rows,gold=sample();result=r.grade(r.verify_predictions(rows,12),gold)
        g=result["groups"]["all"];self.assertEqual((g["n"],g["sources"]),(12,6))
        self.assertEqual(g["paired_counts"]["parent-direct"],dict(fixed=3,harmed=1,net=2))
        self.assertAlmostEqual(result["comparisons"]["RL_mean-parent"]["delta_questions"],8/3)
        self.assertTrue(result["criteria"]["all_rl_over_parent"])
        self.assertFalse(result["criteria"]["stable_full_pipeline_established"])
        self.assertFalse(result["criteria"]["per_seed"]["20261127"]["rl_over_ce"])

    def test_paired_ci_on_whole_sources(self):
        rows,gold=sample();s=r.grade(rows,gold)
        import numpy as np
        per_group=[]
        for source in sorted({x["source_group"] for x in rows}):
            group=[p for p in rows if p["source_group"]==source]
            net=0
            for p in group:
                y="ABCD".index(gold[p["id"]]["answer"])
                net+=sum(int(p[f"RL_{seed}"]==y)-int(p["parent"]==y) for seed in r.SEEDS)/3
            per_group.append(net)
        rng=np.random.default_rng(20260920);boot=[]
        for _ in range(2000):
            drawn=rng.integers(0,len(per_group),size=len(per_group))
            boot.append(sum(per_group[k] for k in drawn)*100/len(rows))
        np.testing.assert_allclose(s["comparisons"]["RL_mean-parent"]["ci95_pp"],np.quantile(boot,[.025,.975]))

    def test_bad_binding_never_reads_gold(self):
        rows,gold=sample()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/"dev_predictions.json";h=root/"heads_freeze.json"
            p.write_text(json.dumps(rows));h.write_text("{}")
            b=dict(predictions_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),heads_sha256="tamper")
            binding=root/"dev_binding.json";binding.write_text(json.dumps(b))
            def no_gold(*a):raise AssertionError("Gold was accessed before binding verification")
            with self.assertRaises(ValueError):
                r.report(root,load_gold=no_gold,expected_n=12)
            b["heads_sha256"]=hashlib.sha256(h.read_bytes()).hexdigest();binding.write_text(json.dumps(b))
            def load_gold(split,counts):
                self.assertEqual(split,"dev");self.assertEqual(len(counts),12);return gold
            r.report(root,load_gold=load_gold,expected_n=12)
            self.assertEqual(len((root/"delivery/dev_questions.tsv").read_text().splitlines()),13)
            r.report(root,load_gold=load_gold,expected_n=12)


if __name__=="__main__":unittest.main()
