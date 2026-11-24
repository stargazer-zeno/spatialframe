"""Synthetic contract checks for the option-equivariant pose-evidence inference module.

Run unittest discovery from the task checkout with its src on PYTHONPATH.
"""
from hashlib import sha256
import itertools
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import Mock, patch
import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import native_semantic_evidence as m


class SemanticAgentTests(TestCase):
    def fixture(self):
        return dict(route="limb_v3",part="foot",options=["A. Left front","B. Right front",
                    "C. Left hind","D. Right posterior"])

    def test_pre_call_uses_only_public_and_unrequested_uses_no_file_or_mark(self):
        item=dict(route="animal",part=None,options=["A. right","B. Left"])
        never=Mock(side_effect=AssertionError("invalid tool access"))
        with patch.object(m,"observation",never):
            out=m.decide(item,[.5,.5],False,never,never)
        self.assertFalse(out.request)
        self.assertEqual(out.parent_idx,1)
        never.assert_not_called()
        self.assertTrue(np.all(out.features[:,m.VISUAL_FEATURE_INDICES]==0))

    def test_requested_unavailable_never_reads_deferred_marked(self):
        x=self.fixture()
        never=Mock(side_effect=AssertionError("invalid marked readout"))
        with patch.object(m,"observation",return_value=({"status":"unavailable"},None)):
            out=m.decide(x,[.1,.2,.4,.3],True,never,lambda:({},never))
        self.assertTrue(out.request)
        self.assertFalse(out.available)
        self.assertEqual(out.parent_idx,out.v1_idx)
        never.assert_not_called()
        self.assertTrue(np.all(out.features[:,m.VISUAL_FEATURE_INDICES]==0))

    def test_extra_call_without_side_keeps_raw_even_when_marked_prefers_other(self):
        x=self.fixture()
        obs=lambda *a:({"status":"ok"},Path("."))
        for v1,expected in [(False,0),(True,3)]:
            with patch.object(m,"observation",obs),patch.object(m,"anatomical_evidence",return_value=("no_supported_side",None,0.)):
                out=m.decide(x,[.7,.1,.1,.1],v1,True,lambda:({},[.1,.1,.1,.7]))
            self.assertTrue(out.request)
            self.assertEqual((out.parent_idx,out.v1_idx,out.geo_zero_idx),(expected,)*3)

    def test_side_ranking_and_full_permutation_equivariance(self):
        x=self.fixture(); names=[m.text_body(s) for s in x["options"]]
        p=np.array([.66,.12,.08,.14]); q=np.array([.21,.32,.33,.14])
        def predict(it,p,q):
            with patch.object(m,"observation",return_value=({"status":"ok"},Path("."))),patch.object(m,"anatomical_evidence",return_value=("dino_part","right",.7)):
                return m.decide(it,p,True,True,lambda:({},q))
        original=predict(x,p,q)
        self.assertEqual(original.parent_idx,3)
        self.assertEqual(original.v1_idx,2)
        self.assertAlmostEqual(original.features[3,10],.7)
        self.assertAlmostEqual(original.features[3,3],np.log(.26))
        self.assertAlmostEqual(original.features[3,6],np.log(.22))
        for perm in itertools.permutations(range(4)):
            inds=list(perm)
            o=["ABCD"[j]+". "+names[i] for j,i in enumerate(inds)]
            out=predict(dict(x,options=o),p[inds],q[inds])
            np.testing.assert_allclose(out.features,original.features[inds],rtol=0,atol=1e-14)
            np.testing.assert_allclose(out.base_logits,original.base_logits[inds],rtol=0,atol=1e-14)
            self.assertEqual(inds[out.parent_idx],original.parent_idx)
            self.assertEqual(inds[out.geo_zero_idx],original.v1_idx)

    def test_malformed_source_fails_before_marked_read(self):
        x=dict(id="q0",question="Which foot?",image_sha256="abc",part="foot",route="limb_v3",
               options=["A. Left","B. Right"])
        mark=Mock(side_effect=AssertionError("invalid read"))
        with TemporaryDirectory() as directory:
            f=Path(directory)/"q0.json"
            raw=json.dumps(dict(id="q0",observation=dict(status="unavailable",input_identity=dict(question_id="q0",question="wrong",image_sha256="abc")))).encode()
            f.write_bytes(raw)
            x.update(tool_record=str(f),tool_record_sha256=sha256(raw).hexdigest())
            with self.assertRaisesRegex(ValueError,"Different tool input"):
                m.decide(x,[.4,.6],True,True,lambda:(raw,mark))
            x["tool_record_sha256"]="0"*64
            with self.assertRaisesRegex(ValueError,"Changed observation"):
                m.decide(x,[.4,.6],True,True,lambda:(raw,mark))
        mark.assert_not_called()


if __name__=="__main__":
    main()
