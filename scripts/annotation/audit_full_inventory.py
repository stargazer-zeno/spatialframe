"""Audit frozen full inventory and conservative near-duplicate training exclusions.

Usage: PYTHONPATH=src python scripts/annotation/audit_full_inventory.py --data DATA
--out NEW_DIR. Reads actual images and recorded identities, writes audit/edges;
never changes old splits or labels. Similarity candidates are not verified duplicates.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from PIL import Image,ImageOps
from mirrorframe.io import read_jsonl,sha256
from mirrorframe.pipeline_full import atom,jsonl


def dhash(im):
    im=im.convert('L').resize((9,8));v=list(im.getdata());n=0
    for y in range(8):
        for x in range(8):n=(n<<1)|int(v[y*9+x]>v[y*9+x+1])
    return n


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--out',required=True);a=p.parse_args();data=Path(a.data);out=Path(a.out);assert not out.exists();out.mkdir(parents=True)
    rows=read_jsonl(data/'inventory.jsonl');seen=set();fps=[];bad=[]
    for i,r in enumerate(rows):
        assert r['id'] not in seen;seen.add(r['id'])
        if r['disposition']=='invalid_image':bad.append(r['id']);continue
        assert sha256(r['image'])==r['image_sha256']
        with Image.open(r['image']) as im:
            im=im.convert('RGB');assert im.size==(r['width'],r['height']);h=dhash(im);mh=dhash(ImageOps.mirror(im))
        fps.append(dict(id=r['id'],hash=h,mirror_hash=mh,aspect=r['width']/r['height'],category=r['category'],split=r['split'],reused=r['disposition']=='reused'))
        if i%500==0:print('images',i,len(rows),flush=True)
    jsonl(out/'fingerprints.jsonl',fps);edges=[];blocked=set()
    for i,x in enumerate(fps):
        for y in fps[:i]:
            if x['category']!=y['category'] or abs(x['aspect']/y['aspect']-1)>.08:continue
            dist=min((x['hash']^y['hash']).bit_count(),(x['hash']^y['mirror_hash']).bit_count())
            if dist<=4:
                edges.append(dict(a=x['id'],b=y['id'],distance=dist,status='unresolved_similarity',cross_split=x['split']!=y['split']))
                blocked.update((x['id'],y['id']))
    jsonl(out/'near_candidates.jsonl',edges)
    atom(out/'audit.json',dict(status='passed',inventory_sha256=sha256(data/'inventory.jsonl'),unique_images=len(rows),invalid_images=bad,near_candidates=len(edges),training_exclusion_ids=sorted(blocked),policy='Conservative eligibility exclusion only; no old split edits, not proven duplicates. Resolve before future training use.',dispositions=Counter(r['disposition'] for r in rows),categories=Counter(r['category'] for r in rows)))
    print('complete',len(rows),len(edges),len(blocked),flush=True)


if __name__=='__main__':main()
