"""Run fixed new-train observation/answer smoke with the accepted old adapter.

Usage: python -m mirrorframe.visual_question_smoke. Requires complete formal
question tool smoke. Writes immutable actual inputs, raw answers and on-demand
tool traces. No labels, evaluation questions, training or accuracy selection.
"""
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from PIL import Image
from .io import read_jsonl, write_json, sha256
from .visual_questions import ROOT, ART, load, runtime_input
from .visual_assistance import DenseLocator, render
from .visual_prep_smoke import answer_prompt
from .input_variants import parse
from .trajectory_dialogue import first_turn, parse_action
from .trajectory_policy import single_history
from .overlay_diagnostic import free_gpus
from .expansion_diagnostic import run_id


def main():
    index=ART/'smoke_model_execution.json'
    if index.exists():
        raise FileExistsError('preserve previous inference; no resume')
    frozen, rows=load()
    rows=[r for r in rows if r['pair_id'] in frozen['smoke_pair_ids']]
    assert len(rows)==20 and all(r['split']=='new_train' for r in rows)
    execution=json.loads((ART/'smoke_tools_execution.json').read_text())
    views_path=ART/'smoke_question_views.jsonl'
    if execution['status']!='complete' or sha256(views_path)!=execution['records_sha256']:
        raise ValueError('complete unchanged tools required')
    views={r['question_id']:r for r in read_jsonl(views_path)}
    previous=json.loads(Path('artifacts/visual_assistance_prep_v1/smoke_protocol.json').read_text())
    mapping=json.loads(Path('artifacts/visual_assistance_prep_v1/resource_map.json').read_text())
    protocol=dict(previous, scope='Fixed new-train functional smoke only; pending labels never read',
        question_manifest_sha256=sha256(ROOT/'manifest.json'), modes=['C0','T','V2','V3','DYNAMIC','FIXED_LIVE'],
        source_model_identity='Unchanged previously verified initial assisted adapter; not chosen on dev',
        resume_supported=False)
    write_json(ART/'smoke_model_protocol.json',protocol)
    began=time.monotonic()
    while True:
        available, raw=free_gpus()
        if available: break
        if time.monotonic()-began>=60:
            write_json(index,dict(status='blocked_no_free_gpu',host=socket.gethostname()))
            return
        time.sleep(5)
    gpu,uuid=available[0]; os.environ['CUDA_VISIBLE_DEVICES']=uuid
    out=Path('artifacts/runs')/run_id('formal_question_model')
    out.mkdir(parents=True)
    identity=dict(path=str(out),host=socket.gethostname(),pid=os.getpid(),
        gpu=dict(index=gpu,uuid=uuid,before_load=raw),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        runner_sha256=sha256(__file__))
    (out/'source.py').write_bytes(Path(__file__).read_bytes())
    write_json(out/'config.json',dict(identity,protocol=protocol))
    write_json(index,dict(identity,status='running'))
    try:
        from .model import HFPolicy
        from .trajectory_policy import DialoguePolicy
        import torch
        torch.set_num_threads(4);torch.manual_seed(previous['seed'])
        tick=time.perf_counter()
        policy=DialoguePolicy(HFPolicy(previous['model'],adapter=previous['adapter'],
                                      max_pixels=262144,max_new_tokens=256))
        loaded=time.perf_counter()-tick
        locator=None;completed=0
        with (out/'answers.jsonl').open('x') as stream:
            for row in rows:
                payload=runtime_input(row)
                for mode in protocol['modes']:
                    turns=[];actual=None;invocations=0;reason=None;answer=None
                    if mode in ('DYNAMIC','FIXED_LIVE'):
                        if mode=='DYNAMIC':
                            history=[first_turn(payload['image'],payload['question'])]
                            result=policy.generate(history,32)
                            turns.append(dict(kind='decision',history=history,raw=result))
                            action,reason=parse_action(result['text'])
                            budget=256-result['generated_tokens']
                        else:
                            action={'action':'locate'};budget=256
                        if action and action['action']=='answer':
                            answer=action['semantic_answer']
                        elif action and action['action']=='locate':
                            if locator is None:
                                (out/'gpu_before_cpu_load.txt').write_text(subprocess.check_output(['nvidia-smi'],text=True))
                                locator=DenseLocator(mapping['grounding'],mapping['pose']['path'])
                            tick=time.perf_counter()
                            with Image.open(payload['image']) as im:
                                im=im.convert('RGB');tool=locator(im,payload['question'])
                                view=render(im,tool,'V2',out/(row['question_id']+'_'+mode+'.png'))
                            actual=dict(tool=tool,view=view,dispatch_seconds=time.perf_counter()-tick)
                            invocations=1
                            history=single_history(dict(image=view['image'],
                                prompt=answer_prompt(payload['question'],view['coordinates'])))
                            result=policy.generate(history,budget)
                            turns.append(dict(kind='tool_answer',history=history,raw=result))
                            answer,reason=parse(result['text'],'C0')
                    else:
                        view=views[row['question_id']]['views'][mode]
                        history=single_history(dict(image=view['image'],prompt=view['prompt']))
                        result=policy.generate(history,256)
                        turns.append(dict(kind='cached_observation_answer',history=history,raw=result))
                        answer,reason=parse(result['text'],'C0')
                    for turn in turns:
                        turn['image_sha256']=[sha256(c['image']) for h in turn['history']
                            for c in (h['content'] if isinstance(h['content'],list) else []) if c['type']=='image']
                    record=dict(question_id=row['question_id'],question_version=row['question_version'],
                        mode=mode,turns=turns,semantic_answer=answer,parse_error=reason,
                        actual_on_demand_invocations=invocations,actual_tool=actual,
                        execution_mode='model_autonomous' if mode=='DYNAMIC' else
                            'specified_actual_on_demand' if mode=='FIXED_LIVE' else 'cached_actual_observation',
                        model_load_seconds=loaded,evidence_verified=False)
                    stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush()
                    completed+=1
                    write_json(out/'status.json',dict(status='running',completed=completed,total=120))
                    print(completed,mode,answer,reason,flush=True)
        (ART/'smoke_raw.jsonl').write_bytes((out/'answers.jsonl').read_bytes())
        final=dict(identity,status='complete',answers=completed,raw_sha256=sha256(out/'answers.jsonl'))
        write_json(index,final);write_json(out/'status.json',final)
    except BaseException as exc:
        failed=dict(identity,status='failed',error=repr(exc))
        write_json(index,failed);write_json(out/'status.json',failed)
        raise


if __name__=='__main__':
    main()
