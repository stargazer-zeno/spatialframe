"""Record final SymPL canvases alongside untouched S3b calls on one gpuq GPU.

Usage: S3A_RUN WEIGHT_ROOT NEW_OUT. The observer sees the return value and
canvas only after inference and synchronization. Join by execution order,
validate last-call pixel identity, and seal a separate lossless archive.
"""
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
from zipfile import ZipFile

import v4_s3b_run as base
from v4_s3_assets import sha
from v4_s3_population import checked,write


def image_record(canvas,result):
    if canvas is None:
        if result.get('colors'):
            raise ValueError('missing final pixels')
        return None,None
    if canvas.mode!='RGB' or canvas.size!=(512,512) or not result.get('colors'):
        raise ValueError('unexpected canvas')
    rgb=sha256(canvas.tobytes()).hexdigest()
    calls=result['calls']
    consumed=bool(calls and calls[-1]['images']==[dict(size=[512,512],rgb=rgb)])
    if not consumed and result.get('answer') and not result['answer'].lower().startswith('fail'):
        raise ValueError('unmatched successful read')
    buf=io.BytesIO()
    canvas.save(buf,format='PNG')
    return dict(rgb=rgb,consumed=consumed),buf.getvalue()


def run(scope,root,dest):
    if dest.exists():
        raise FileExistsError(dest)
    exported=[]
    folder=dest/'canvases'
    class Observer(base.Trace):
        def predict(self,*args,**kwargs):
            result=super().predict(*args,**kwargs)
            entry,data=image_record(self.canvas,result)
            if entry is not None:
                folder.mkdir(exist_ok=True)
                name=f'{len(exported):05d}.png'
                with (folder/name).open('xb') as f:
                    f.write(data)
            exported.append(entry)
            return result

    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                      TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',MPLBACKEND='Agg')
    with patch.object(base,'Trace',Observer):
        base.run(root,dest,scope)
    seal=json.loads((dest/'seal.json').read_bytes())
    raw=checked(dest/'traces.jsonl',seal['files']['traces.jsonl'])
    if len(exported)!=1039 or seal['n']!=len(exported):
        raise ValueError('unfinished')
    folder.mkdir(exist_ok=True)
    entries={}
    with ZipFile(folder/'images.zip','x') as z:
        for j,(row,entry) in enumerate(zip(map(json.loads,raw.splitlines()),exported,strict=True)):
            uid=row['uid']
            if uid in entries:
                raise ValueError('duplicate uid')
            if entry is not None:
                z.write(folder/f'{j:05d}.png',uid+'.png')
            entries[uid]=entry
    print(write(folder/'receipt.json',dict(script=sha(Path(__file__)),source=sha(dest/'seal.json'),
         images=sha(folder/'images.zip'),entries=write(folder/'index.json',entries),evidence_verified=False)))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
