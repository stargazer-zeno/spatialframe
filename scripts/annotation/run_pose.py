"""CPU-only real pose proposals; no answers or model evaluation inputs."""
import argparse, hashlib, importlib.metadata, json, os, time
from pathlib import Path
os.environ['OMP_NUM_THREADS'] = '4'
import cv2
cv2.setNumThreads(2)
import onnxruntime as ort
_original_session=ort.InferenceSession
def limited_session(*args, **kwargs):
    options=kwargs.pop('sess_options', None) or ort.SessionOptions()
    options.intra_op_num_threads=4
    options.inter_op_num_threads=1
    return _original_session(*args, sess_options=options, **kwargs)
ort.InferenceSession=limited_session
from rtmlib import Wholebody

def main():
    p=argparse.ArgumentParser();p.add_argument('--packet',default='data/pilot_v1/blind_packet.jsonl');p.add_argument('--out',required=True);p.add_argument('--limit',type=int,default=0);a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    rows=[json.loads(x) for x in Path(a.packet).read_text().splitlines()]
    if any(set(r)&{'answer','options','semantic_answer'} for r in rows):raise ValueError('not a blind packet')
    if a.limit:
        # Fixed smoke selection: six upper and six lower limbs.
        rows=rows[:a.limit//2]+rows[40:40+a.limit-a.limit//2]
    meta={'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'packet_sha256':hashlib.sha256(Path(a.packet).read_bytes()).hexdigest(),'backend':'onnxruntime','device':'cpu','mode':'balanced','packages':{x:importlib.metadata.version(x) for x in ['rtmlib','onnxruntime','numpy']}}
    (out/'source.py').write_text(Path(__file__).read_text())
    meta['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out/'run.json').write_text(json.dumps(meta,indent=2))
    try:model=Wholebody(mode='balanced',backend='onnxruntime',device='cpu',to_openpose=False); error=None
    except Exception as e:model=None;error=repr(e)
    with (out/'predictions.jsonl').open('w') as f:
        for i,r in enumerate(rows):
            result={'sample_id':r['sample_id'],'source':'rtmlib_wholebody','is_gold':False}
            try:
                if model is None:raise RuntimeError(error)
                im=cv2.imread(str(Path('data/mirrorqa_dedup_v1/images')/r['image']))
                if im is None:raise ValueError('image unreadable')
                t=time.monotonic();points,scores=model(im)
                result.update(status='ok',keypoints=points.tolist(),scores=scores.tolist(),seconds=time.monotonic()-t)
                # RTMLib detector is callable and returns genuine boxes, not inferred skeleton extents.
                result['boxes']=model.det_model(im).tolist()
            except Exception as e:result.update(status='error',error=repr(e))
            f.write(json.dumps(result)+'\n');f.flush();print(i+1,len(rows),result['status'],flush=True)
    cache=Path.home()/'.cache'/'rtmlib'
    meta['weights']=[{'path':str(q),'sha256':hashlib.sha256(q.read_bytes()).hexdigest()} for q in cache.rglob('*') if q.is_file()] if cache.exists() else []
    (out/'run.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main()
