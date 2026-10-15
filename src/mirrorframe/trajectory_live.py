"""Run learned decisions against the actual locator on demand, without replay.

Usage: python -m mirrorframe.trajectory_live --variant initial|policy|control
--image PATH --question TEXT. No gold or sample ID is accepted by the model
interface. Outputs a fresh immutable integration run and actual tool records.
This is a runtime integration check, not an additional scored dev experiment.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from .io import sha256,write_json
from .trajectory_evaluation import source_hashes,assert_no_other_gpu_job,VARIANTS
from .trajectory_policy import DialoguePolicy,evaluate_one
from .input_variants import render_views
from .expansion_diagnostic import run_id,versions
from .overlay_diagnostic import free_gpus
from .provenance import snapshot


class LiveLocator:
    """Lazy actual backend, receiving only current pixels and question."""
    def __init__(self,image,question,output,grounding_path,pose_path,factory=None,tool_identity=None):
        self.image=Path(image);self.question=question;self.output=Path(output)
        self.grounding_path=grounding_path;self.pose_path=pose_path
        self.factory=factory;self.record=None;self.invocations=0;self.tool_identity=tool_identity

    def __call__(self):
        if self.invocations:raise ValueError('locator invocation budget exhausted')
        self.invocations+=1
        from PIL import Image
        from .fixed_tools import AutomaticLocator
        started=time.perf_counter()
        try:
            if self.tool_identity is not None:
                if versions()!=self.tool_identity['packages']:raise ValueError('runtime tool dependency changed')
                for name,expected in self.tool_identity['tool_weight_stats'].items():
                    stat=Path(name).stat()
                    if dict(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)!=expected:
                        raise ValueError('runtime tool weights changed')
            locator=(self.factory or AutomaticLocator)(self.grounding_path,self.pose_path)
        except Exception as exc:
            loaded=time.perf_counter()
            row=dict(status='unavailable',observations={},calls=[],tool_calls=0,elapsed_seconds=0.,
                     is_gold=False,backend='Grounding DINO tiny + RTMW; initialization failed',
                     error=f'{type(exc).__name__}: {exc}')
        else:
            loaded=time.perf_counter()
            with Image.open(self.image) as source:row=locator(source.convert('RGB'),self.question)
        row.update(image_sha256=sha256(self.image),evidence_verified=False,execution_mode='actual_on_demand')
        rendering=time.perf_counter()
        if row['status']=='ok':
            overlay=self.output/'tool.png';crop=self.output/'crop.png'
            meta=render_views(self.image,row['observations'],overlay,crop)
            row.update(view_path=str(overlay),view_sha256=sha256(overlay),crop_path=str(crop),
                       crop_sha256=sha256(crop),crop_metadata=meta)
        else:
            if row['observations']:raise ValueError('unavailable tool must have empty observations')
            row.update(view_path=str(self.image),view_sha256=sha256(self.image),crop_path=str(self.image),
                       crop_sha256=sha256(self.image),crop_metadata=None)
        row.update(backend_load_seconds=loaded-started,render_seconds=time.perf_counter()-rendering,
                   dispatch_wall_seconds=time.perf_counter()-started)
        self.record=row;write_json(self.output/'actual_tool.json',row)
        return row


def runtime_configuration(variant):
    """Validate metadata/weights without reading gold, evaluation images or tools."""
    root=Path('artifacts/trajectory_sft_v1')
    p=json.loads((root/'evaluation_protocol.json').read_text())
    if source_hashes()!=p['source_sha256']:raise ValueError('frozen policy source changed')
    parent_path=Path('artifacts/input_search_v1/protocol.json')
    if sha256(parent_path)!=p['parent_protocol_sha256']:raise ValueError('parent protocol changed')
    parent=json.loads(parent_path.read_text());tool=parent['tool_parent']
    for name,digest in parent['source_sha256'].items():
        if sha256(Path(__file__).with_name(name))!=digest:raise ValueError('frozen parent source changed')
    import importlib.metadata
    for name,version in parent['packages'].items():
        if version is not None and importlib.metadata.version(name)!=version:raise ValueError('model dependency changed')
    if variant=='initial':
        directory=Path(p['initial_adapter']);identity=p['initial_adapter_sha256']
    else:
        training=json.loads((root/('training_'+variant+'_execution.json')).read_text())
        audit=json.loads((root/('training_'+variant)/'audit.json').read_text())
        if training['status']!='complete' or training['smoke'] or audit['status']!='passed':
            raise ValueError('complete audited adapter required')
        identity=training['adapter_sha256'];directory=Path(training['path'])/'adapter'
        if audit['adapter_sha256']!=identity:raise ValueError('audited adapter differs')
    for name,digest in identity.items():
        if sha256(directory.parent/name)!=digest:raise ValueError('adapter changed')
    if json.loads((Path(p['model'])/'.spatialframe-download.json').read_text())!=parent['model_download']:
        raise ValueError('base manifest changed')
    for weight in parent['weight_files']:
        stat=(Path(p['model'])/weight['name']).stat()
        if stat.st_size!=weight['bytes'] or stat.st_mtime_ns!=weight['mtime_ns']:raise ValueError('base weight metadata changed')
    return p,tool,str(directory),identity


def run(variant,image,question,output=None):
    p,tool,directory,identity=runtime_configuration(variant)
    image=Path(image).resolve()
    if not image.is_file() or not question.strip():raise ValueError('existing image and current question required')
    assert_no_other_gpu_job()
    output=Path(output) if output is not None else Path('artifacts/runs')/run_id('trajectory_live_'+variant)
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'status.json',dict(status='starting',pid=os.getpid()))
    try:
        began=time.monotonic()
        while True:
            available,raw=free_gpus()
            if available:break
            if time.monotonic()-began>=60:raise RuntimeError('GPU unavailable within60s; no waiter left')
            time.sleep(min(10,max(0,60-(time.monotonic()-began))))
        gpu,uuid=available[0];os.environ['CUDA_VISIBLE_DEVICES']=uuid
        write_json(output/'gpu.json',dict(index=gpu,uuid=uuid,before_load=raw))
        write_json(output/'config.json',dict(variant=variant,adapter=directory,adapter_sha256=identity,
            image=str(image),image_sha256=sha256(image),question=question,
            evaluation_protocol_sha256=sha256('artifacts/trajectory_sft_v1/evaluation_protocol.json'),
            source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            provenance=snapshot(output,p['model']),scope='Unscored on-demand integration check; not replay and not a latency benchmark.'))
        import torch
        from .model import HFPolicy
        torch.manual_seed(p['seed']);torch.set_num_threads(4)
        load_start=time.perf_counter()
        policy=DialoguePolicy(HFPolicy(p['model'],max_pixels=p['max_pixels_per_image'],max_new_tokens=256,adapter=directory))
        model_load=time.perf_counter()-load_start
        locator=LiveLocator(image,question,output,tool['grounding_path'],tool['pose_manifest']['path'],tool_identity=tool)
        started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        result=evaluate_one(policy,dict(image=str(image),question=question),'DYNAMIC',locator)
        result.update(actual_wall_seconds=time.perf_counter()-started,model_load_seconds=model_load,
            actual_locator_invocations=locator.invocations,execution_mode='actual_on_demand',evidence_verified=False)
        if result['tool_invocations']!=locator.invocations:raise ValueError('dispatch did not match actual backend')
        if bool(locator.invocations)!=(output/'actual_tool.json').exists():raise ValueError('actual tool record mismatch')
        write_json(output/'result.json',result)
        write_json(output/'status.json',dict(status='complete',pid=os.getpid(),actual_locator_invocations=locator.invocations))
        print(output,flush=True)
        return output
    except Exception as exc:
        write_json(output/'status.json',dict(status='failed',pid=os.getpid(),error=repr(exc)))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant',choices=VARIANTS,default='policy')
    parser.add_argument('--image',required=True);parser.add_argument('--question',required=True)
    parser.add_argument('--out',help='Optional new run directory; existing outputs are never overwritten')
    args=parser.parse_args();run(args.variant,args.image,args.question,args.out)
