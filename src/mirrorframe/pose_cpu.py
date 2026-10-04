"""CPU fallback for the frozen richer-pose experiment, without CUDA allocation.

Usage: python -m mirrorframe.pose_cpu. Reads pose protocol and cpu_protocol;
writes one independent 11-group run. Never mix GPU and CPU answers. Preserve
partial results if the separately registered complete-run selection stops it.
"""
import hashlib
import json
import os
from pathlib import Path
import resource
import socket
import subprocess
import time
import uuid

from .io import read_jsonl, write_json, sha256
from .paired_diagnostic import DATA, parse, select
from .pose_diagnostic import ROOT, GROUPS, prompt, verify, model_input
from .provenance import snapshot


def main():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    os.environ['OMP_NUM_THREADS']='16'
    os.environ['MKL_NUM_THREADS']='16'
    verify()
    protocol=json.loads((ROOT/'protocol.json').read_text())
    fallback=json.loads((ROOT/'cpu_protocol.json').read_text())
    if fallback['runner_sha256']!=sha256(__file__) or fallback['base_protocol_sha256']!=sha256(ROOT/'protocol.json'):
        raise ValueError('CPU fallback differs from registration')
    import torch
    from PIL import Image
    from transformers import AutoProcessor,AutoModelForImageTextToText
    torch.set_num_threads(16)
    torch.manual_seed(protocol['seed'])
    run_id=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_'+socket.gethostname()+'_pose_cpu_'+uuid.uuid4().hex[:8]
    out=Path('artifacts/runs')/run_id
    out.mkdir(parents=True,exist_ok=False)
    config=dict(protocol=protocol,protocol_sha256=sha256(ROOT/'protocol.json'),run_id=run_id,
                execution_backend='cpu',dtype='bfloat16',torch_threads=16,cpu_protocol=fallback,
                cpu_protocol_sha256=sha256(ROOT/'cpu_protocol.json'),provenance=snapshot(out,protocol['model']),
                git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    write_json(out/'config.json',config)
    write_json(ROOT/'execution_cpu.json',dict(path=str(out),status='running',pid=os.getpid(),config_sha256=sha256(out/'config.json')))
    write_json(out/'status.json',dict(status='loading_cpu',pid=os.getpid()))
    try:
        processor=AutoProcessor.from_pretrained(protocol['model'],local_files_only=True)
        processor.image_processor.max_pixels=protocol['max_pixels']
        processor.image_processor.size['longest_edge']=protocol['max_pixels']
        model=AutoModelForImageTextToText.from_pretrained(protocol['model'],dtype=torch.bfloat16,
            device_map={'':'cpu'},local_files_only=True,attn_implementation='sdpa').eval()
        rows=read_jsonl(DATA)
        inputs=json.loads((ROOT/'inputs.json').read_text())['samples']
        for split in ('smoke','dev'):
            selected=select(rows,split)
            for group,spec in GROUPS.items():
                failures=[]
                with (out/f'{split}_{group}.jsonl').open('x') as handle:
                    for index,row in enumerate(selected):
                        sid=row['sample_id']
                        image_spec=inputs[sid]['images'][spec['image']]
                        record=dict(sample_id=sid,group=group,model_input=model_input(row,group),
                                    prompt_sha256=inputs[sid]['groups'][group]['prompt_sha256'],image_sha256=image_spec['sha256'])
                        started=time.perf_counter()
                        write_json(out/'status.json',dict(status='running_cpu',split=split,group=group,records=index,pid=os.getpid(),sample_id=sid))
                        try:
                            with Image.open(image_spec['path']) as im:
                                content=[dict(type='image',image=im.convert('RGB')),dict(type='text',text=prompt(row,group))]
                            batch=processor.apply_chat_template([dict(role='user',content=content)],tokenize=True,
                                add_generation_prompt=True,enable_thinking=False,return_dict=True,return_tensors='pt')
                            tick=time.perf_counter()
                            with torch.inference_mode():
                                output=model.generate(**batch,max_new_tokens=protocol['max_new_tokens'],do_sample=False)
                            generation_seconds=time.perf_counter()-tick
                            new=output[:,batch['input_ids'].shape[1]:]
                            raw=dict(text=processor.batch_decode(new,skip_special_tokens=True)[0],
                                input_tokens=int(batch['input_ids'].shape[1]),generated_tokens=int(new.shape[1]),
                                elapsed_seconds=time.perf_counter()-started,generation_seconds=generation_seconds,
                                peak_gpu_bytes=None,peak_cpu_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                                visual_tokens=int(batch['image_grid_thw'].prod(-1).sum().item()//processor.image_processor.merge_size**2))
                            answer,reason=parse(raw['text'])
                            record.update(raw=raw,semantic_answer=answer,reason=reason)
                        except Exception as exc:
                            record.update(raw=dict(elapsed_seconds=time.perf_counter()-started),semantic_answer=None,
                                          reason=f'inference_failure: {type(exc).__name__}: {exc}')
                        handle.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
                        handle.flush()
                        print(split,group,index+1,'seconds',round(time.perf_counter()-started,2),'failure',bool(record['reason']),flush=True)
                        if record['reason']:
                            failures.append(record['reason'])
                        if (record['reason'] or '').startswith('inference_failure: OutOfMemoryError'):
                            raise RuntimeError('CPU OOM; preserve partial run')
                if split=='smoke' and any(f.startswith('inference_failure:') for f in failures):
                    raise RuntimeError('CPU smoke inference failure; no dev started')
        write_json(out/'status.json',dict(status='complete',smoke_records=4*len(GROUPS),dev_records=64*len(GROUPS)))
        write_json(ROOT/'execution_cpu.json',dict(path=str(out),status='complete',config_sha256=sha256(out/'config.json')))
        print('FINISHED',out,flush=True)
    except Exception as exc:
        previous=json.loads((out/'status.json').read_text())
        write_json(out/'status.json',dict(status='failed',error=repr(exc),last_state=previous))
        raise


if __name__=='__main__':
    main()
