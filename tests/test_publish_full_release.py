"""Exercise atomic release filtering, viewer generation and rejection of stale API evidence."""
import importlib
from pathlib import Path
import sys
import tempfile
import unittest

from mirrorframe.pipeline_full import atom, jsonl
from mirrorframe.io import sha256, read_jsonl

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/annotation"))
publisher=importlib.import_module("publish_full_release")


class PublishTest(unittest.TestCase):
    def test_blind_disagreement_removes_every_join_and_binds_raw(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            c=root/"candidate"
            c.mkdir()
            run=root/"api"
            source=dict(source_id="src",source_group="group",category="animal",split="train",question_ids=["q"])
            q=dict(question_id="q",question="Which ear?",split="train",image="x.jpg")
            tables=dict(sources=[source],animal_inputs=[q],human_inputs=[],excluded=[],
                        supervision=[dict(question_id="q",semantic_answer="left")],
                        observations=[dict(question_id="q",status="unavailable",image="x.jpg")])
            for name,rows in tables.items():
                jsonl(c/(name+".jsonl"),rows)
            atom(c/"manifest.json",dict(inventory=1,bindings={p.name:sha256(p) for p in c.glob("*.jsonl")}))
            atom(run/"protocol.json",dict(manifest_sha256=sha256(c/"manifest.json"),seed=20260920,
                                          model="fixture",samples=["src"]))
            raw=run/"items/src/blind_acceptance.json"
            atom(raw,dict(status="ok",binding="b",value={"answers":["right"]}))
            jsonl(run/"decisions.jsonl",[dict(source_id="src",question_ids=["q"],answers=["right"],
                                              agrees=False,response_binding="b")])
            atom(run/"status.json",dict(phase="complete",sampled=1,expanded=0,excluded=["src"],
                                         decisions_sha256=sha256(run/"decisions.jsonl")))
            dest=root/"published"
            publisher.publish(c,run,dest)
            self.assertEqual(read_jsonl(dest/"excluded.jsonl")[0]["source_id"],"src")
            for name in ("animal_inputs","sources","observations","supervision"):
                self.assertEqual(read_jsonl(dest/(name+".jsonl")),[])
            self.assertTrue((dest/"review.html").is_file())
            atom(raw,dict(status="ok",binding="b",value={"answers":["left"]}))
            with self.assertRaises(AssertionError):
                publisher.publish(c,run,root/"stale")
            self.assertFalse((root/"stale").exists())
