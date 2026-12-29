"""Adversarial fixtures for the MQ146 unscored job. No GPU or model files.

python -B -m unittest discover -s tests -p 'test_mq146*.py' -v
"""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq146_freeze import attach,choose,counts
from mq146_run import Traced,trace_check,req,config,columns,REVISIONS
from mq146_review import cost_shape


class SensorLedger(unittest.TestCase):
    def dispatch(self,fail=None,fatal=False):
        class Detector:
            def detect(self,im,name):
                if name==fail:
                    if fatal:
                        raise RuntimeError("backend")
                    raise req.api.ObservationUnavailable
                return [] if name=="chair" else [dict(box=[1,2,3,4])]
        events=[]
        device=Traced(Detector(),events.append)
        cache=dict(detect=dict(args=dict(noun="chair"),failed=False))
        try:
            cache["detect"]["value"]={k:device.detect(None,k) for k in ("person","chair")}
        except req.api.ObservationUnavailable:
            cache["detect"].update(failed=True,value=None)
        trace_check(cache,device.calls)
        self.assertEqual(len(events),2*len(device.calls))
        return cache,device.calls

    def test_empty_result_is_success(self):
        cache,events=self.dispatch()
        self.assertFalse(cache["detect"]["failed"])
        self.assertEqual(events[1]["value"],[])

    def test_stopped_at_person(self):
        _,events=self.dispatch("person")
        self.assertEqual([z["name"] for z in events],["person"])
        self.assertEqual(events[0]["status"],"unavailable")

    def test_missing_second_preserves_first(self):
        cache,events=self.dispatch("chair")
        self.assertIsNone(cache["detect"]["value"])
        self.assertEqual(events[0]["value"][0]["box"],[1,2,3,4])
        self.assertEqual([z["status"] for z in events],["ok","unavailable"])

    def test_bad_order_or_missing(self):
        cache,events=self.dispatch()
        for changed in (events[::-1],events[:1],[]):
            with self.assertRaises(ValueError):
                trace_check(cache,changed)
        with self.assertRaises(ValueError):
            trace_check({},events)

    def test_fatal_exception_not_a_fallback(self):
        with self.assertRaisesRegex(RuntimeError,"backend"):
            self.dispatch("person",True)


class JobInputs(unittest.TestCase):
    def test_identity(self):
        h="a"*64
        r=dict(uid="opaque",key="first",family="animal4",source="s",question="Which way?",
               sha=h,options=["A. 1","B. 2","C. 3","D. 4"])
        v=dict(benchmark="MirrorQA",subset="test",id="opaque",image_sha256=h,
               source_group="s",question=r["question"],options=r["options"],extra_images=[],
               image="images/aa/"+h+".jpeg")
        g=dict(uid="opaque",primary="1",near="1",wording="1",combined="1")
        def join(x):
            return attach(r,x,g,dict(size=[4,5]),"test")
        row=join(v)
        self.assertEqual(counts([row]),(1,4,0,4))
        for wrong in (dict(subset="train"),dict(answer="A"),dict(image="../out"),
                      dict(options=r["options"][::-1]),dict(id="bad")):
            with self.assertRaises(ValueError):
                join(dict(v,**wrong))

    def test_smoke_exclusion(self):
        with self.assertRaisesRegex(ValueError,"stratum"):
            choose([dict(sha="old",part="hand")],{"old"})

    def test_protocol(self):
        iv=dict(key="iv",seed=20261227,batch_tokens=16384,transformers="4.57.3",
                torch="2.6.0+cu124",cuda="12.4",template="internvl2_5",
                revision=REVISIONS["iv"],ids=columns("iv"))
        config("iv",iv)
        for wrong in (dict(seed=1),dict(batch_tokens=8192),dict(template="other"),
                      dict(ids=iv["ids"][::-1])):
            with self.assertRaises(ValueError):
                config("iv",dict(iv,**wrong))
        for m in ("q4","q8"):
            q=dict(key=m,seed=20261225,batch=4,transformers="5.17.0",torch=iv["torch"],
                   cuda=iv["cuda"],attention="sdpa",thinking=False,dtype="bfloat16",
                   revision=REVISIONS[m],ids=columns(m),pixels=[65536,524288])
            config(m,q)
            with self.assertRaises(ValueError):
                config(m,dict(q,thinking=True))

    def test_full_cost_tuple(self):
        x=dict(encoded_views=3,tokens=200,padded=202,inputs=4,batches=1,tiles=12,max_length=51)
        y=deepcopy(x)
        self.assertNotIn("encoded_views",cost_shape(x))
        y["padded"]+=1
        self.assertNotEqual(cost_shape(x),cost_shape(y))


if __name__=="__main__":
    unittest.main()
