"""Collect actual post-tool confidence while reusing bound real teacher answers.

Usage: python -m mirrorframe.posttool_collect --output RUN [--smoke]. One GPU,
no gold read and no new answer generation. Rebuilt pixels/input tokens and
frozen model identity bind confidence to the original D/T/O teacher records.
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path
import numpy as np
from PIL import Image
from .posttool_verifier import ART,SIDES,protocol,features
from . import decoupled_router as parent
from .io import read_jsonl,write_json,sha256
from .pipeline_resources import ROOT
from .pipeline_v1 import available_gpu,load_policy,FORCED_PREFIX
from .pipeline_training import named_hash
from .visual_training import claim_gpu


def image_parts(history):
    return [part['image'] for message in history for part in message['content'] if isinstance(message['content'],list) and part['type']=='image']


def extract(policy,history):
    import torch
    batch=policy.batch(history,FORCED_PREFIX).to(policy.model.device);ids=[policy.processor.tokenizer.encode(s,add_special_tokens=False) for s in SIDES]
    if any(len(v)!=1 for v in ids):raise ValueError('side tokenization changed')
    policy.model.eval();torch.cuda.synchronize();tick=time.perf_counter()
    with torch.no_grad():result=policy.model(**batch,use_cache=False,logits_to_keep=1)
    torch.cuda.synchronize();seconds=time.perf_counter()-tick;logits=result.logits[0,-1].float()
    return dict(input_ids=batch['input_ids'][0].tolist(),side_logits=logits[[v[0] for v in ids]].cpu().tolist(),side_token_ids=[v[0] for v in ids],
        log_normalizer=float(torch.logsumexp(logits,0)),global_argmax_token_id=int(logits.argmax()),seconds=seconds,
        input_tokens=len(batch['input_ids'][0]),visual_tokens=int(batch['image_grid_thw'].prod(-1).sum().item()//policy.processor.image_processor.merge_size**2),
        forward_mode='no_cache_single_position',forced_prefix=FORCED_PREFIX)


def run(output,smoke=False):
    p,f,c=protocol();cohort='smoke' if smoke else 'fit';source=c['teachers'][cohort];old_run=Path(source['run'])
    if sha256(old_run/'raw.jsonl')!=source['raw_sha256'] or sha256(old_run/'config.json')!=source['config_sha256']:raise ValueError('teacher changed')
    teacher={(r['question_id'],r['mode']):r for r in read_jsonl(old_run/'raw.jsonl')};old_config=json.loads((old_run/'config.json').read_text())
    gpu=claim_gpu(available_gpu());out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    from .provenance import snapshot
    config=dict(smoke=smoke,cohort=cohort,host=os.uname().nodename,pid=os.getpid(),gpu=gpu,protocol_sha256=sha256(ART/'protocol.json'),teacher=source,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),provenance=snapshot(out,p['model']),new_answer_generations=0,resume_supported=False)
    write_json(out/'config.json',config);count=0;mismatches=[]
    try:
        for name in ('torch','transformers','peft','tokenizers','Pillow'):
            if config['provenance']['packages'][name]!=old_config['provenance']['packages'][name]:raise ValueError('teacher package differs '+name)
        if config['provenance']['model_metadata_sha256']!=old_config['provenance']['model_metadata_sha256']:raise ValueError('base metadata changed')
        policy=load_policy(p,f['answer_adapter']['path']);actual=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
        if actual!=f['answer_lora_sha256'] or actual!=old_config['loaded_lora_sha256']:raise ValueError('answer adapter changed')
        config['loaded_lora_sha256']=actual;write_json(out/'config.json',config)
        items=read_jsonl(ART/(cohort+'.jsonl'))
        with (out/'raw.jsonl').open('x') as stream:
            for item in items:
                if sha256(item['image'])!=item['image_sha256']:raise ValueError('image changed')
                d=teacher[item['question_id'],'D'];df=d['feature'];direct=dict(side_logits=df['side_logits'],log_normalizer=df['log_normalizer'],semantic_answer=d['semantic_answer'])
                for mode in ('T','O'):
                    old=teacher[item['question_id'],mode];history=parent.make_history(item,mode,old['tool'],out)
                    current_images=image_parts(history);old_images=image_parts(old['history'])
                    if len(current_images)!=len(old_images):raise ValueError('image count changed')
                    bindings=[]
                    for current_path,old_path in zip(current_images,old_images):
                        with Image.open(current_path) as current,Image.open(old_path) as previous:
                            if not np.array_equal(np.asarray(current.convert('RGB')),np.asarray(previous.convert('RGB'))):raise ValueError('teacher pixels differ')
                        bindings.append(dict(path=current_path,sha256=sha256(current_path),teacher_path=old_path,teacher_sha256=sha256(old_path)))
                    feature=extract(policy,history)
                    if feature['input_ids']!=old['raw']['input_ids']:raise ValueError('teacher tokens differ')
                    feature['semantic_answer']=old['semantic_answer'];agreement=feature['global_argmax_token_id']==old['raw']['completion_ids'][0]
                    if not agreement:mismatches.append(dict(question_id=item['question_id'],mode=mode))
                    row=dict(question_id=item['question_id'],pair_id=item['pair_id'],source_group=item['source_group'],cohort=cohort,mode=mode,
                        history=history,image_bindings=bindings,tool=old['tool'],direct=direct,feature=feature,semantic_answer=old['semantic_answer'],
                        teacher_first_token=old['raw']['completion_ids'][0],teacher_argmax_agreement=agreement,
                        verifier_features=features(direct,feature,old['tool']['status'],item['question']),
                        teacher_answer_reused=True,teacher_source_raw_sha256=source['raw_sha256'],evidence_verified=False)
                    stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush();count+=1
                    write_json(out/'status.json',dict(status='running',completed=count,total=len(items)*2))
        final=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
        if actual!=final:raise ValueError('model mutated')
        result=dict(status='complete',completed=count,confidence_forwards=count,new_answer_generations=0,raw_sha256=sha256(out/'raw.jsonl'),final_lora_sha256=final,
            first_token_argmax_mismatches=mismatches,finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        write_json(out/'status.json',result);return result
    except BaseException as exc:write_json(out/'status.json',dict(status='failed',completed=count,error=repr(exc)));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    print(json.dumps(run(args.output,args.smoke),ensure_ascii=False))
