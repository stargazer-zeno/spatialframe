"""Prepare MQ179 from existing protected masks, without any score archive.

python -B scripts/mq179_roster.py RUNS MQ178 NEW_PANEL
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq111_geometry import pairs
from mq111_capture import views as historical
from mq112_inputs import PAIRED
from mq150_data import run, same, array
from mq178_roster import panel as source
import mq179_views as views

PANEL = "9c0e2028524ade4953c61f4e949b618e748b6df82f03620e28389477d9d5e1ae"
VOTES = "acd803739581f8e20c383868c06d0e5efaad24ee1f64881be565e857b7273891"
PLAN = "383bf69f6e4a658d827f0f1519d4be7c76b1fa527fbb229dc1f565edad8e754d"
PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq179_noun/protocol.md"


def versions():
    require(digest(PROTOCOL)==PLAN,"protocol")
    return [PLAN,PANEL,VOTES,PAIRED,digest(Path(__file__)),digest(Path(views.__file__))]


def create(root,old,out):
    version = versions()
    folder = old/"panel"
    z = source(folder,PANEL)
    requests, stamps = [load(folder/file) for file in ("requests.json","stamps.json")]
    table = {int(i):j for j,i in enumerate(z["ix"])}
    require(len(table)==len(requests)==len(stamps)==128,"dual support")
    pack,labels,positions = [],[],[]
    for r,masks in pairs(run(root,"111_occlusion")/"paired",PAIRED):
        if not 112<=r["i"]<354:
            continue
        i = r["i"]-112
        pos = table.pop(i)
        req = requests[pos]
        require(z["active"][i] and z["h"][i]==r["h"] and
                all(req[k]==r[k] for k in ("points","person","sha","size","name")) and
                z["sha"][i]==req["sha"] and z["group"][i]==req["name"],"image and pose")
        row = dict(request=req,pair=views.encode(masks))
        images,text,s = views.render(row)
        require(s["QO"]==stamps[pos],"old RGB and text")
        old_images = historical([(im,text["Q"]["L"]) for im in images["O"]],masks)
        for k in "TC":
            for im,(ref,_) in zip(images[k],old_images[k],strict=True):
                require(im.tobytes()==ref.tobytes(),"occlusion changed")
        pack.append(row)
        labels.append(s)
        positions.append(pos)
    pos = np.asarray(positions)
    ix = z["ix"][pos]
    g,clean = z["group"][ix],z["clean"][ix]
    same([len(ix),len(set(g)),clean.sum(),len(set(g[clean])),len(table)],[views.N,20,59,18,52])
    require(len({v for s in labels for k in ("QO","QT","QC") for v in s[k]["rgb"]})==6*views.N,
            "unique views")
    scope = dict(all=242,dual=128,geometry=120,paired=len(ix),groups=len(set(g)),
                 clean=int(clean.sum()),clean_groups=len(set(g[clean])),rgb=6*len(ix),
                 old_per_model=len(ix)*6,new_per_model=len(ix)*30)
    out.mkdir()
    dump(out/"requests.json",pack)
    dump(out/"stamps.json",labels)
    dump(out/"support.json",scope)
    np.savez_compressed(out/"index.npz",ix=ix,pos=pos,**{k:z[k][ix] for k in ("h","sha","group","clean")})
    dump(out/"seal.json",dict(version=version,files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(scope)
    print("panel",digest(out/"seal.json"))


def panel(folder,pin):
    require(seal(folder,pin)["version"]==versions(),"panel source")
    return array(folder/"index.npz")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root","old","out"):
        cli.add_argument(k,type=Path)
    create(**vars(cli.parse_args()))
