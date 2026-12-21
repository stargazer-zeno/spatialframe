"""Run a CPU RTMW pose-only pilot on v4 dev, never reserved data. Usage: CACHE RUN.

Inputs to the predictor are stripped RGB pixels, text and choices. Freeze all
predictions before joining the provisional dev labels and estimating paired power.
"""
import io
from pathlib import Path
import sys
from statistics import NormalDist
import math
import numpy as np
from PIL import Image
from mirrorframe.spatial_input_v4 import predict
from v4_s1_history import digest
from v4_s1_packet import save,read

PIN='9a9bc17c13ff0a1e37507f45a037a21bc410cd08374b0e664c57d0080843aa58'


def paired_power(discordance,effect=.05):
    """Two-sided 5% normal approximation for a paired binary event, 80% power."""
    z=NormalDist()
    if not 0<effect<=discordance<=1:
        raise ValueError('incompatible alternative')
    return math.ceil(((z.inv_cdf(.975)*math.sqrt(discordance)+
                       z.inv_cdf(.8)*math.sqrt(discordance-effect**2))/effect)**2)


def measure(truth,results):
    methods=('aware','screen_only','body_only')
    stats={}
    events={}
    for m in methods:
        hits={}
        slices={}
        for t in truth:
            p=results[t['id']]
            h=p is not None and p[m]==t['answer']
            hits.setdefault(t['group'],{})[t['kind']]=h
            for k in [t['kind'],'body' if t['body'] else 'screen','all']:
                slices.setdefault(k,[]).append(h)
        pair=np.array([g['base'] and g['frame'] for g in hits.values()])
        events[m]=pair
        stats[m]=dict(n=len(pair),both=int(pair.sum()),slices={k:[sum(v),len(v)] for k,v in slices.items()})
    for m in methods[1:]:
        better=int(sum(events['aware'] & ~events[m]))
        worse=int(sum(~events['aware'] & events[m]))
        rate=(better+worse)/len(events[m])
        stats[m].update(aware_gain=better,aware_harm=worse,discordance=rate,
                        n_for_5pp=paired_power(rate) if rate>=.05 else None)
    return stats


def observe_cpu():
    from rtmlib import RTMPose
    import onnxruntime as ort
    model=next(Path('/root/nas/model/rtmw_pose').glob('*.onnx'))
    data=model.read_bytes()
    if digest(data)!=PIN:
        raise ValueError('model mismatch')
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=3
    opts.inter_op_num_threads=1
    # Use RTMPose's own preprocessing and decoding with a bounded CPU session.
    session=ort.InferenceSession(data,sess_options=opts,providers=['CPUExecutionProvider'])
    pose=RTMPose.__new__(RTMPose)
    pose.session=session
    pose.mean=(123.675,116.28,103.53)
    pose.std=(58.395,57.12,57.375)
    pose.backend='onnxruntime'
    pose.model_input_size=(192,256)
    pose.to_openpose=False
    cache={}
    def observe(pixels):
        key=(pixels.shape,digest(pixels.tobytes()))
        if key not in cache:
            points,_=pose(pixels[:,:,::-1].copy())
            cache[key]=points[0]
        return cache[key]
    return observe


def pilot(cache,run):
    folder=run/'cohort'
    seal=read(folder/'manifest.json')
    def load(name):
        f=folder/name
        if digest(f.read_bytes())!=seal['files'][name]:
            raise ValueError(name)
        return read(f)
    src=load('sources.json')
    samples=load('dev.public.json')
    obs=observe_cpu()
    results={}
    for r in samples:
        key=r['image_sha256']
        data=(cache/'images'/f"{src[key]['coco']}.jpg").read_bytes()
        if digest(data)!=key:
            raise ValueError('photo integrity')
        pixels=np.array(Image.open(io.BytesIO(data)).convert('RGB'))
        results[r['id']]=predict(pixels=pixels,question=r['question'],options=r['options'],observe=obs)
    save(run/'dev_predictions.json',results)
    stats=measure(load('dev.private.json'),results)
    save(run/'pilot.json',dict(sha256=PIN,results=stats,evidence_verified=False))
    print(stats)


if __name__=='__main__':
    pilot(*map(Path,sys.argv[1:]))
