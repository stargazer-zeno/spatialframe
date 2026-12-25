"""Recount camera coverage and default sensitivity without using RGB.

Run python scripts/mq9_camera.py RUN after mq9_probe.py. Reads RUN/pilot,
RUN/fixed and RUN/result. Writes camera.json with aggregate counts only.
"""
import sys,numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from mq9_probe import SESSIONS
from mq8_data import checked, dump


def audit(r):
    t=checked(r/"pilot","sides.jsonl","labels.seal.json")
    people=np.array([SESSIONS.index(z['session']) for z in t])
    cam=np.array([z['camera'] for z in t])
    s=np.array([z['left'] for z in t])
    ntrain=np.zeros(len(t),int)
    balance=np.zeros(len(t),int)
    sums=Counter()
    for i,item in enumerate(t):
        ix=(people//2!=people[i]//2) & (cam==cam[i])
        ntrain[i]=ix.sum()
        balance[i]=sum(1 if z else -1 for z in s[ix])
        sums[item['camera']]+=1
    out=dict(cameras=len(sums),images=len(s),seen=int(sum(ntrain>0)),tied_seen=int(sum((ntrain>0)&(balance==0))))
    pairseen=(ntrain>0).reshape(-1,2).sum(1)
    for tie in [0,1]:
        ans=np.where(balance==0,tie,balance>0)
        good=(ans==s).reshape(-1,2).all(1)
        out['tie'+str(tie)]=dict(single=int(sum(ans==s)),both=int(good.sum()),by_seen=[[int(good[pairseen==j].sum()),int(sum(pairseen==j))] for j in range(3)])
        if tie==1:
            for v in ('q8','q4'):
                a=np.load(r/f'result/{v}.npz')
                assert np.array_equal(a['oof_camera']>0,ans)
                for mode in ('single','sham','sync','frozen'):
                    hit=((a['oof_'+mode]>0)==s).reshape(-1,2).all(1)
                    out[v+'_'+mode]=[int(sum(hit[pairseen==j])) for j in range(3)]
    seq=defaultdict(list)
    for item in t[::2]:
        seq[item['session'],item['seq']].append(item['left'])
    out['constant_segments']=sum(len(set(v))==1 for v in seq.values())
    out['n_segments']=len(seq)
    out['segment_fixed_ceiling']=sum(max(Counter(v).values()) for v in seq.values())
    out['lag_us']=np.percentile([z['lag_us'] for z in t],[0,50,100]).tolist()
    out['closest_fixed_frame']=int(min(abs(i['frame']-j['frame']) for i in checked(r/"fixed","sides.jsonl","labels.seal.json") for j in t if (i['session'],i['seq'])==(j['session'],j['seq'])))
    dump(r/'camera.json',out)
    print(out)

if __name__ == "__main__":
    audit(Path(sys.argv[1]))
