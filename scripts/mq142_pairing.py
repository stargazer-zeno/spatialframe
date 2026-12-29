"""Descriptive follow-up on the MQ142 shared training images, no labels.

python -B scripts/mq142_pairing.py RUN NEW
Checks wording and slot overlap only. Never infer person identity from a noun,
equate gaze and body heading, or rewrite questions to create supervision.
"""
import argparse
from collections import Counter
from pathlib import Path
import re
from mq8_data import digest,dump
from mq77_inputs import load,seal
from mq77_policy import require
from mq142_scope import PROJECTION

CHECKED="f7d6f435dc83d3351d8f101c1a37fcfec0036d6c951bbe0d316bc6624993f81f"
PEOPLE=re.compile(r"\b(man|woman|boy|girl|person|child|lady|gentleman|player|athlete)\b",re.I)


def audit(side,camera,ego):
    q,c,e=[x["question"].lower() for x in (side,camera,ego)]
    nouns=[set(PEOPLE.findall(t)) for t in (q,c,e)]
    a,b=([t.strip().lower() for t in r["options"]] for r in (camera,ego))
    return dict(camera_word=bool(re.search(r"\bcamera\b",c)),
                camera_facing=bool(re.search(r"\bfacing\b",c)),
                ego_facing=bool(re.search(r"\bfacing\b",e)),
                ego_looking=bool(re.search(r"\blooking\b",e)),
                both_facing=all(re.search(r"\bfacing\b",x) for x in (c,e)),
                common_single_noun=nouns[0]==nouns[1]==nouns[2] and len(nouns[0])==1,
                same_slot_sequence=a==b,same_choice_multiset=sorted(a)==sorted(b),
                common_choices=len(set(a)&set(b)))


def main(root,out):
    seal(root/"omni",PROJECTION)
    seal(root/"checked2",CHECKED)
    rows={(x["task_type"],x["id"]):x for x in load(root/"omni/inputs.json")}
    ledger=[]
    for b in load(root/"checked2/bundles.json"):
        if len(b["ids"])==1:
            continue
        require(len(b["ids"])==3,"non-triple")
        side=rows[b["task"],b["side_id"]]
        extra=[rows[b["task"],i] for i in b["ids"] if i!=b["side_id"]]
        camera,ego=sorted(extra,key=lambda x:x["sub_task_type"])
        require([camera["sub_task_type"],ego["sub_task_type"]]==["Allocentric","Egocentric"],
                "unexpected tasks")
        ledger.append(dict(image=b["image"],checks=audit(side,camera,ego)))
    counts=Counter()
    overlap=Counter()
    for r in ledger:
        z=r["checks"]
        for k,v in z.items():
            if type(v) is bool:
                counts[k]+=int(v)
        overlap[z["common_choices"]]+=1
    summary=dict(n=len(ledger),wording=counts,shared_choices=overlap)
    out.mkdir()
    dump(out/"pairing.json",summary)
    dump(out/"records.json",ledger)
    dump(out/"seal.json",dict(code=digest(Path(__file__)),checked=CHECKED,
                             files={k.name:digest(k) for k in out.iterdir()}))
    print(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    main(**vars(p.parse_args()))
