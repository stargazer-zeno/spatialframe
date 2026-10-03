"""Text-conditioned CPU candidate detection from blind questions only."""
import os
os.environ['OMP_NUM_THREADS']='4'
import argparse,json,time,hashlib
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--model',default='IDEA-Research/grounding-dino-tiny');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    model_id=a.model
    meta={'model_id':model_id,'device':'cpu','threshold':0.25,'text_threshold':0.25,'input':'blind_packet.jsonl images + neutral object categories; no gold','upstream_model':'IDEA-Research/grounding-dino-tiny','upstream_revision':'a2bb814dd30d776dcf7e30523b00659f4f141c71','packet_sha256':hashlib.sha256(Path('data/pilot_v1/blind_packet.jsonl').read_bytes()).hexdigest()}
    (out/'source.py').write_text(Path(__file__).read_text())
    meta['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out/'run.json').write_text(json.dumps(meta,indent=2))
    try:
        proc=AutoProcessor.from_pretrained(model_id);model=AutoModelForZeroShotObjectDetection.from_pretrained(model_id).eval();error=None
    except Exception as e:model=None;error=repr(e)
    with (out/'predictions.jsonl').open('w') as f:
        for i,line in enumerate(Path('data/pilot_v1/blind_packet.jsonl').read_text().splitlines()):
            r=json.loads(line)
            if set(r)&{'answer','options','semantic_answer'}:raise ValueError('not blind')
            q=r['question'].lower();label='hand' if 'hand' in q else 'arm' if 'arm' in q else 'foot' if 'foot' in q or 'feet' in q else 'leg';prompt=f'person. {label}.'
            result={'sample_id':r['sample_id'],'prompt':prompt,'is_gold':False}
            try:
                if model is None:raise RuntimeError(error)
                im=Image.open(Path('data/mirrorqa_dedup_v1/images')/r['image']).convert('RGB');inputs=proc(images=im,text=prompt,return_tensors='pt');t=time.monotonic()
                with torch.inference_mode():outputs=model(**inputs)
                pred=proc.post_process_grounded_object_detection(outputs,inputs.input_ids,threshold=.25,text_threshold=.25,target_sizes=[im.size[::-1]])[0]
                result.update(status='ok',boxes=pred['boxes'].tolist(),scores=pred['scores'].tolist(),labels=pred.get('text_labels',pred.get('labels')),seconds=time.monotonic()-t)
            except Exception as e:result.update(status='error',error=repr(e))
            f.write(json.dumps(result)+'\n');f.flush();print(i+1,result['status'],flush=True)
    cache=Path(model_id) if Path(model_id).is_dir() else Path.home()/'.cache/huggingface/hub/models--IDEA-Research--grounding-dino-tiny/snapshots'
    meta['weights']=[{'path':str(x),'sha256':hashlib.sha256(x.read_bytes()).hexdigest()} for x in cache.rglob('*') if x.is_file()] if cache.exists() else []
    (out/'run.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main()
