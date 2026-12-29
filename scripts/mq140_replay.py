"""Run the frozen seven policies against original scores, without grading.

python -B scripts/mq140_replay.py RUN INPUT_PIN Q4_PIN Q8_PIN IV_PIN MQ8 MQ33 MQ79
    HAND43 LOWER43 MQ91 MQ105 MQ122
All decisions are rebuilt from archived tool observations. Save original-ID
submissions, order-specific costs and a separate missing-observation inventory.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from mq8_data import digest,dump
from mq77_policy import require
from mq138_select import reader
from mq140_inputs import bound,MODELS
import mq139_native as api
import mq140_archive as archive
import mq140_runtime as runtime


def run_panel(rows,models,bind,state):
    armset=api.ARMS
    answers=np.zeros((len(rows),len(armset),len(models),2),dtype=np.int8)
    fees=np.zeros(answers.shape+(4,),dtype=np.int64)
    tools=np.zeros((len(rows),len(armset),5),dtype=np.int32)
    routes=[]
    for n,row in enumerate(rows):
        q,opts,part=row["question"],row["options"],row["part"]
        require(len(opts)==2,"only binary observations in this archive")
        run=bind(part,row["sha"],row["key"]) if part else None
        def invoke(text,target,method):
            require(text==q and target==part and run is not None,"nonlocal request")
            return run(text,method)
        routes.append([])
        for a,arm in enumerate(armset):
            item=api.prepare(q,opts,arm,invoke)
            if "use" in item:
                u=item["use"]
                tools[n,a]=[u["frame"],u["depth"],bool(u["detector"]),u["detector"],len(u["boxes"])]
            routes[n].append(item["kind"])
            for j,model in enumerate(models):
                results,bills=runtime.execute(item,model,archive.lookup(row,model,item,state))
                for s,(letter,bill) in enumerate(zip(results,bills,strict=True)):
                    require(not bill["failed"],"missing archive value")
                    answers[n,a,j,s]={"A":-1,"B":1,"":0}[letter]*(-1 if s else 1)
                    fees[n,a,j,s]=[bill[k] for k in ("inputs","unique","tokens","tiles")]
    return dict(answers=answers,fees=fees,tools=tools,routes=np.asarray(routes),
                uid=np.array([r["uid"] for r in rows]))


def exports(rows,models,data):
    book,records={},{}
    letters={-1:"A",0:"",1:"B"}
    for a,arm in enumerate(api.ARMS):
        x=data["fees"][:,a]
        counts=x[:,:,:,0]
        require(np.all(counts==counts[:,:1,:1]),"logical requests vary")
        if arm!="D1" and rows[0]["block"]=="common":
            np.testing.assert_array_equal(data["answers"][:,a,:,0],data["answers"][:,a,:,1])
        for j,m in enumerate(models):
            items=[dict(uid=r["uid"],shift=s,prediction=letters[data["answers"][i,a,j,s]*(-1 if s else 1)])
                   for i,r in enumerate(rows) for s in (0,1)]
            records[arm+"_"+m]=dict(original=api.submission(rows,items[::2],False),
                                     circular=api.submission(rows,items,True))
        cost=x[:,:,0,:].sum(0)
        book[arm]=dict(routes=Counter(data["routes"][:,a].tolist()),inputs=int(cost[0,0]),
            tokens=cost[:,2].tolist(),tiles=int(cost[:,3].sum()),tools=data["tools"][:,a].sum(0).tolist(),
            circular_logical=int(counts[:,0].sum()),circular_distinct=int(x[:,0,:,1].sum()))
    return book,records


def main(root,pin,pins,teacher,lower,depth,hand43,lower43,base,probe,price):
    rows=bound(root/"inputs",pin)
    versions,extra=archive.token_data(root,pins,pin)
    banks,aside,costs,cfg=archive.qwen(teacher,hand43,lower43,price,versions)
    iv,photos,cfg["iv"]=archive.intern(base,probe,versions)
    state=banks,aside,costs,extra,iv,photos
    bind=reader(teacher,lower,depth,Path((depth/"capture.path").read_text().strip()))
    payload={}
    summary=dict(models=cfg,token_check=versions)
    for name,models in (("common",MODELS),("side",MODELS[:2])):
        sub=[x for x in rows if x["block"]==name]
        data=run_panel(sub,models,bind,state)
        if name=="side":
            require(np.all(data["answers"]==data["answers"][:,:1]),"outside-domain intervention")
        summary[name],records=exports(sub,models,data)
        print(name,len(sub),summary[name]["Full"],flush=True)
        payload[name]=data,records
    target=root/"blind"
    target.mkdir()
    for name,(data,records) in payload.items():
        np.savez(target/(name+".npz"),**data)
        dump(target/(name+".json"),records)
    dump(target/"budget.json",summary)
    dump(target/"seal.json",dict(inputs=pin,tokens=pins,code=digest(Path(__file__)),
         archive=digest(Path(archive.__file__)),arms=list(api.ARMS),models=list(MODELS),
         files={x.name:digest(x) for x in target.iterdir()}))
    print(digest(target/"seal.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("pin")
    p.add_argument("pins",nargs=3)
    p.add_argument("paths",nargs=8,type=Path)
    a=p.parse_args()
    main(a.root,a.pin,a.pins,*a.paths)
