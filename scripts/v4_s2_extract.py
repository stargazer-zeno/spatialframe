"""Reconstruct the 915 public queries with verified v3 geometry, without answers.

Usage: RUN. Export a compact question and observation cache. Administrative
fields are used only for file lookup, provenance and subsequent cluster scoring.
"""
from pathlib import Path
import sys

from v4_s0_geometry import Inputs, candidates, unmasked_margin, parse_spatial_query
from v4_s1_packet import read,save
from v4_s1_history import digest

def filehash(path):
    return digest(path.read_bytes())

def require(ok,message):
    if not ok:
        raise ValueError(message)

ASSETS=Path('/root/nas/datasets/spatial_benchmarks_v3/v1')


def extract(run):
    seal=read(Path('reports/v4_s0_diagnostics/audit.json'))
    path=Path(seal['run'])/'geometry/candidates.json'
    require(filehash(path)==seal['sha256']['geometry/candidates.json'],'S0 order mismatch')
    data=Inputs()
    public={r['id']:r for r in data.eval}
    out=[]
    for c in read(path):
        r=public[c['id']]
        query={k:r[k] for k in ('question','options')}
        spec=parse_spatial_query(dict(query,benchmark='',subset=''))
        require(spec.frame=='F_ALLO' and spec.relation in ('REL_VIS','REL_LR') and
                len(spec.target_entities)==1,'unexpected parse')
        cache=data.geometry(r)
        pairs=candidates(spec,cache)
        require(pairs==c['pairs'] and c['unmasked']==unmasked_margin(spec,cache,pairs),'candidate drift')
        indices={k for p in pairs for k in p[:2]}
        objects={str(k):{key:cache['objects'][k][key] for key in
                 ('box','score','p','sigma_p','fusion','oa')} for k in sorted(indices)}
        out.append(dict(id=r['id'],image=r['image'],sha=r['image_sha256'],group=r['source_group'],
                        query=query,ref=spec.ref_entity,target=spec.target_entities[0],
                        relation=spec.relation,objects=objects,pairs=pairs,raw=c['unmasked']))
    require(len(out)==len({r['id'] for r in out})==915,'bad count')
    save(run/'queries.json',out)
    print(len(out),len(set(r['group'] for r in out)),filehash(run/'queries.json'))


if __name__=='__main__':
    extract(Path(sys.argv[1]))
