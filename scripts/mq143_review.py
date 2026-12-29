"""Verify MQ143 row isolation, slot identity, token records and fail-closed behavior.

python -B scripts/mq143_review.py ROOT INPUT_PIN Q4_PIN Q8_PIN IV_PIN NEW
Uses deterministic transport probes, never predictions. No image or gold access.
"""
import argparse
from collections import Counter
from pathlib import Path

from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq143_tokens import frozen
import mq143_slots as adapter


def probes():
    for letter,index in zip("ABCD",(0,1,10,11),strict=True):
        v=[-2.,-2.]+[1e4]*8+[-2.,-2.]
        v[index]=1.
        yield letter,v
    yield "cd_tie",[-1.,-2.]+[1e4]*8+[2.,2.]
    yield "near_tie",[1.,1.-5e-13]+[1e4]*8+[0.,0.]
    yield "missing",None


def probe(rows):
    counts=Counter()
    for case,v in probes():
        records=[]
        for row in rows:
            item,part=adapter.prepare(row["question"],row["options"])
            out=adapter.decode(item,part,[v])
            expected=case if len(case)==1 else ""
            state=("unavailable" if v is None else "tie" if not expected else
                   "unknown" if row["options"][ord(case)-65]=="can not determine" else "selected")
            require(out["letter"]==expected and out["state"]==state,"probe decision")
            require(out["logits"]==([v[0],v[1],v[-2],v[-1]] if v else None),"projection")
            records.append(dict(uid=row["uid"],shift=0,prediction=out["letter"]))
            counts[state]+=1
        # Reverse incoming order to test restoration without assuming row order.
        result=adapter.submit(rows,records[::-1])
        require(len(result)==len(rows) and all(
                [x["task_type"],x["id"]]==r["key"] and x["prediction"]==expected
                for x,r in zip(result,rows[::-1],strict=True)),"binding")
    return counts


def main(root,pin,q4,q8,iv,out):
    rows=frozen(root/"input",pin)
    models={}
    for model,h in (("q4",q4),("q8",q8),("iv",iv)):
        path=root/model
        meta=seal(path,h)
        require(meta["input"]==pin and meta["adapter"]==digest(Path(adapter.__file__)),"adapter")
        records=load(path/"texts.json")
        stats=load(path/"summary.json")
        require(stats["model"]==model and stats["revision"]==adapter.REVISIONS[model]
                and stats["columns"]==adapter.columns(model),"model")
        used=Counter()
        for r,z in zip(rows,records,strict=True):
            opts=[letter+". "+text for letter,text in zip("ABCD",r["options"],strict=True)]
            plain="\n".join([r["question"],*opts,"Answer with the option letter only."])
            expected=[plain]
            if r["options"][-1]=="can not determine":
                part=r["question"].split()[1]
                used[part]+=1
                for a,b in (("left","right"),("right","left")):
                    expected.append(f"Red marks the person's {a} {part}. Blue marks the person's {b} {part}.\n"+plain)
            else:
                used["directions"]+=1
            require(z["uid"]==r["uid"] and [t["text"] for t in z["templates"]]==
                    [adapter.req.checksum(t) for t in expected],"single-question template")
            used["native"]+=1
            used["conditional"]+=len(expected)-1
            used["suffixes"]+=4*len(expected)
        require(used==stats["counts"],"template totals")
        models[model]=stats
    counts=probe(rows)
    summary=dict(rows=len(rows),probe_cases=len(list(probes())),synthetic_states=counts,
                 models=models,model_predictions=0)
    out.mkdir()
    dump(out/"checks.json",summary)
    dump(out/"seal.json",dict(input=pin,token_checks=[q4,q8,iv],code=digest(Path(__file__)),
         files={"checks.json":digest(out/"checks.json")}))
    print(summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","pin","q4","q8","iv","out"):
        parser.add_argument(name,type=Path if name in ("root","out") else str)
    main(**vars(parser.parse_args()))
