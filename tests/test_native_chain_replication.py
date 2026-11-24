"""Verify independent-seed scoring isolation, actual readouts, and source-paired comparisons.

Run with unittest discovery. The synthetic fixtures exercise separate seed bindings,
unavailable observations, ties, group resampling and mismatched rows without GPU or API.
"""
from copy import deepcopy
import csv
import hashlib
import subprocess
from pathlib import Path
import json
import os
import tempfile
import socket
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
import native_chain_scores as scoring
import native_chain_analysis as analysis


class IndependentScores(unittest.TestCase):
    def setUp(self):
        self.item=dict(id="a",image="original",observation="marked",crop=[1,2,3,4],
                       question="Which side?",options=["A. Left","B. Right"])

    def record(self, item):
        calls=[]
        def predict(row):
            calls.append(row.copy())
            return [2.,1.] if row["image"]=="original" else [3.,2.]
        values=scoring.score_item(item,predict)
        return dict(id="a",binding="seed_x",item_sha256=scoring.digest(item),rotations=values,
                    rotations_sha256=scoring.digest(values),physical_raw=len(values),
                    physical_marked=len(values)*bool(item["observation"])),calls

    def test_no_old_cache_and_complete_forward(self):
        item=dict(self.item,direct0=[900,0],marked0=[800,0])
        rec,calls=self.record(item)
        self.assertEqual(len(calls),4)
        self.assertEqual([r["image"] for r in calls],["original","marked"]*2)
        self.assertEqual(calls[0]["options"],self.item["options"])
        self.assertEqual(calls[2]["options"],["A. Right","B. Left"])
        self.assertTrue(all("direct0" not in row and "marked0" not in row for row in calls))
        scoring.scores_checked(rec,item,"seed_x")
        with self.assertRaises(ValueError):
            scoring.scores_checked(rec,item,"different_seed")

    def test_adapter_config_equality_preserves_behavior_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"config.json"
            def identity(modules,rslora):
                path.write_text(json.dumps(dict(target_modules=modules,use_rslora=rslora,r=8,lora_alpha=16)))
                return scoring.lora_identity(path)
            expected=identity(["q_proj","o_proj"],False)
            self.assertEqual(expected,identity(["o_proj","q_proj"],False))
            self.assertNotEqual(expected,identity(["o_proj","q_proj"],True))

    def test_unavailable_cost_and_corruption(self):
        item=dict(self.item,observation=None)
        rec,calls=self.record(item)
        self.assertEqual(len(calls),2)
        self.assertEqual(rec["physical_marked"],0)
        scoring.scores_checked(rec,item,"seed_x")
        rec["rotations"][0]["marked"]=[0.,10.]
        rec["rotations_sha256"]=scoring.digest(rec["rotations"])
        with self.assertRaises(ValueError):
            scoring.scores_checked(rec,item,"seed_x")


class ReplicatedGrading(unittest.TestCase):
    def fixture(self):
        gold={}
        rows=[]
        for i in range(12):
            ident=str(i)
            gold[ident]=dict(n=2,answer="A",family="human2")
            row=dict(id=ident,n=2,source_group=f"source{i%6}",request=False,available=False,side=None)
            for name in analysis.ARMS:
                row[name]=1
            row["single"]=int(i<8);row["direct"]=int(i<10)
            row["agent"]=int(i<4);row["RL"]=0;row["CE"]=0
            rows.append(row)
        return [deepcopy(rows) for _ in scoring.SEEDS],gold

    def test_complete_positive_stages_and_equal_control(self):
        data,gold=self.fixture()
        a=analysis.grade(data,gold)
        self.assertTrue(a["stable_development"])
        self.assertFalse(a["rl_advantage_over_matched_ce"])
        self.assertEqual(a["sources"],6)
        self.assertEqual(a["seed_mean"]["RL-CE"]["ci95_pp"],[0.,0.])
        self.assertEqual(a["seed_mean"]["RL-agent"]["delta_questions"],4)

    def test_mixed_seed_sources_rejected(self):
        data,gold=self.fixture()
        data[1][0]["source_group"]="different"
        with self.assertRaises(ValueError):
            analysis.grade(data,gold)

    def test_weakening_matched_readout_does_not_prove_full_chain(self):
        data,gold=self.fixture()
        for rows in data:
            for i,row in enumerate(rows):
                row["single"]=0
        result=analysis.grade(data,gold)
        self.assertTrue(result["matched_readout_tool_gain"])
        self.assertFalse(result["stable_development"])
        self.assertFalse(result["stable_with_attributable_tool"])

    def test_original_order_increase_cannot_replace_same_readout_tool_gain(self):
        data,gold=self.fixture()
        for rows in data:
            for row in rows:
                row["direct"]=row["agent"]
        result=analysis.grade(data,gold)
        self.assertTrue(result["stable_development"])
        self.assertFalse(result["matched_readout_tool_gain"])
        self.assertFalse(result["stable_with_attributable_tool"])


class PublishedQuestions(unittest.TestCase):
    def test_empty_final_side_survives_git_whitespace_checks(self):
        from publish_native_chain_replication import export_questions

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git","init","-q",str(root)],check=True)
            source = root/"nas.tsv"
            published = root/"published.tsv"
            cells=[["seed","group","side"],["20261125",'image "x"\tnear',""],["20261126","源图","left"]]
            with source.open("w",encoding="utf-8",newline="") as stream:
                csv.writer(stream,delimiter="\t",lineterminator="\n").writerows(cells)
            original=source.read_bytes()
            self.assertIn(b"\t\n",original)
            receipt=export_questions(source,published)
            self.assertEqual(source.read_bytes(),original)
            self.assertEqual(receipt,dict(source_sha256=hashlib.sha256(original).hexdigest(),
                                         published_sha256=hashlib.sha256(published.read_bytes()).hexdigest(),data_rows=2))
            with published.open(encoding="utf-8",newline="") as stream:
                self.assertEqual(list(csv.reader(stream,delimiter="\t")),cells)
            subprocess.run(["git","add",published.name],cwd=root,check=True)
            subprocess.run(["git","diff","--cached","--check"],cwd=root,check=True)


class UpstreamEvent(unittest.TestCase):
    def test_pid_handle_and_wrong_owner(self):
        import handoff_native_chain_replication as event
        current=event.identity(os.getpid())
        fd=event.open_pid(os.getpid())
        try:
            self.assertEqual(event.identity(os.getpid()),current)
        finally:
            os.close(fd)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"status.json").write_text(json.dumps(dict(status="running",controller=current["pid"],host=socket.gethostname())))
            with self.assertRaises(ValueError):
                event.validate_owner(current,root)
            good=dict(current,args=["python","scripts/run_native_sft_seeds.py","controller",str(root)])
            event.validate_owner(good,root)
            with self.assertRaises(ValueError):
                event.validate_owner(dict(good,args=[*good["args"][:-1],"/wrong/run"]),root)
