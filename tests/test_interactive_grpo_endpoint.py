"""Exercise frozen route/readout swaps through the evaluation entry points using two artificial questions."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import interactive_grpo_eval as endpoint


class EndpointTest(unittest.TestCase):
    def test_net_route_gain_is_measured_with_the_final_reader_held_fixed(self):
        seed=20261205
        items=[dict(id=k,source_group=k,category="human",options=["A","B"],observation=("mark" if i==0 else None),
                    marked_sha256=("hash" if i==0 else None)) for i,k in enumerate(("called","skipped"))]
        with TemporaryDirectory() as tmp, patch.object(endpoint,"CHAINS",{seed:20261125}):
            run=Path(tmp)
            out=run/"eval/dev"
            name=f"dev_{seed}.json"
            endpoint.put(run/name,{k:[0,0,1] for k in ("called","skipped")})
            endpoint.put(run/"protocol.json",dict(files={name:endpoint.base.sha(run/name)}))
            for row in items:
                k=row["id"]
                endpoint.put(out/"init/pre"/(k+".json"),dict(route=[0,0],direct=[0,0]))
                for arm in ("ce","grpo"):
                    # On the skipped item GRPO improves the direct answer. On the other
                    # item only the request changes and the two frozen readers agree.
                    endpoint.put(out/str(seed)/arm/"pre"/(k+".json"),dict(
                        route=[0,2 if k=="called" and arm=="grpo" else 0],
                        direct=[0,2 if k=="skipped" and arm=="grpo" else 0]))
            endpoint.route_all(run,"dev",items)
            self.assertEqual(json.loads((out/"requested.json").read_text()),["called"])
            for tag in ("init",f"{seed}/grpo",f"{seed}/ce"):
                endpoint.put(out/tag/"post/called.json",dict(marked=[0,0]))
            with patch.object(endpoint.base.joint,"score_rows",return_value=[[dict(direct=[2,1])]]*2), \
                 patch.object(endpoint,"observation") as tool:
                endpoint.compose(run,"dev",items)
            tool.assert_called_once_with(items[0])
            with patch.object(endpoint.base,"labels",return_value={r["id"]:{"answer":"B"} for r in items}):
                endpoint.grade(run,"dev",items)
            result=json.loads((out/"metrics.json").read_text())["seeds"][str(seed)]
            self.assertEqual({k:result["counts"][k] for k in ("Init","GRPO","old_route","new_route","grpo_direct","CE")},
                             dict(Init=0,GRPO=2,old_route=1,new_route=1,grpo_direct=1,CE=0))
            self.assertEqual(result["differences"]["GRPO-old_route"],dict(fixed=1,harmed=0,net=1))
