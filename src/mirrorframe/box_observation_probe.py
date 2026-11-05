"""Probe automatic boxes independently of optional pose-anchor availability.

Usage: python -m mirrorframe.box_observation_probe prepare|run|report
[--output RUN] [--smoke]. Inputs are frozen training images, actual historical
locator executions and the frozen Control adapter. Outputs bind raw generations,
rendered boxes, matched unmarked controls and train-only opportunity metrics.
"""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import subprocess
import time
from PIL import Image, ImageDraw
from . import decoupled_router as parent
from .conservative_router import COLLECT
from .io import read_jsonl,write_json,write_jsonl,sha256
from .pipeline_resources import ROOT,ART as INPUTS,exact_key
from .pipeline_v1 import available_gpu,load_policy,FORCED_PREFIX
from .pipeline_training import named_hash
from .relational_grounding import canvas
from .relational_tool_probe import history
from .trajectory_dialogue import parse_action
from .visual_training import claim_gpu

ART=ROOT/'artifacts/box_observation_probe_v1'


def geometry(tool,size):
    """Expose only valid actual predicted boxes; never recover query/detection failures."""
    fail=dict(status='unavailable',boxes=None,is_gold=False)
    if tool.get('is_gold') is not False:return dict(fail,reason='automatic provenance required')
    if tool.get('status')!='ok' and tool.get('error')!='ValueError: missing or low-confidence anchor':
        return dict(fail,reason='upstream failure')
    if tool.get('query_trace',{}).get('status')!='ok':return dict(fail,reason='query unavailable')
    boxes={}
    for field,key in [('selected_owner','subject_box'),('selected_target','target_box')]:
        obj=tool.get(field,{})
        b=obj.get('box');score=obj.get('score')
        if not isinstance(b,list) or len(b)!=4 or any(type(v) not in (float,int) or not math.isfinite(v) for v in b):return dict(fail,reason='invalid box')
        if type(score) not in (float,int) or not math.isfinite(score) or score<.25:return dict(fail,reason='low score')
        if not (0<=b[0]<b[2]<=size[0] and 0<=b[1]<b[3]<=size[1]):return dict(fail,reason='out of bounds')
        boxes[key]=b
    s=boxes['subject_box'];t=boxes['target_box'];x=(t[0]+t[2])/2;y=(t[1]+t[3])/2
    if not (s[0]-.1*(s[2]-s[0])<=x<=s[2]+.1*(s[2]-s[0]) and s[1]-.1*(s[3]-s[1])<=y<=s[3]+.1*(s[3]-s[1])):return dict(fail,reason='target outside subject')
    return dict(status='ok',boxes=boxes,is_gold=False,reason=None)


def render(image,obs,marked):
    im=image.convert('RGB').copy()
    if obs['status']!='ok':raise ValueError('no view for unavailable')
    if marked:
        d=ImageDraw.Draw(im);d.rectangle(obs['boxes']['subject_box'],outline='#2780e3',width=2);d.rectangle(obs['boxes']['target_box'],outline='#ffab00',width=3)
    return canvas(im)


def prepare():
    if (ART/'protocol.json').exists():raise FileExistsError('frozen')
    p,f=parent.protocol();fit=read_jsonl(parent.ART/'fit.jsonl')
    # Parent order has four frozen strata, each 64 complete source pairs.
    selected=[r for start in (0,128,256,384) for r in fit[start:start+32]]
    smoke=read_jsonl(parent.ART/'smoke.jsonl');ART.mkdir(exist_ok=True)
    manifest=json.loads((INPUTS/'replay_manifest.json').read_text());bindings=[]
    for row in selected+smoke:
        e=manifest[exact_key(row['image_sha256'],row['question'],p['backend'])]
        if sha256(e['path'])!=e['sha256'] or sha256(row['image'])!=row['image_sha256']:raise ValueError('changed input')
        saved=json.loads(Path(e['path']).read_text())
        if saved['image_sha256']!=row['image_sha256']:raise ValueError('pixels mismatch')
        with Image.open(row['image']) as im:obs=geometry(saved['tool'],im.size)
        bindings.append(dict(question_id=row['question_id'],execution=e,observation=obs,old_status=saved['tool']['status']))
    write_jsonl(ART/'fit.jsonl',selected);write_jsonl(ART/'smoke.jsonl',smoke);write_jsonl(ART/'bindings.jsonl',bindings)
    teachers={}
    for name,run in [('fit',COLLECT),('smoke',COLLECT.parent/'smoke')]:
        status=json.loads((run/'status.json').read_text())
        if status['status']!='complete' or status['raw_sha256']!=sha256(run/'raw.jsonl'):raise ValueError('teacher invalid')
        teachers[name]=dict(run=str(run),raw_sha256=sha256(run/'raw.jsonl'),config_sha256=sha256(run/'config.json'))
    write_json(ART/'protocol.json',dict(version='box_observation_probe_v1',parent_protocol_sha256=sha256(parent.ART/'protocol.json'),
        files={n:sha256(ART/n) for n in ('fit.jsonl','smoke.jsonl','bindings.jsonl')},sources={'box_observation_probe.py':sha256(__file__)},teachers=teachers,
        selection='first16 complete sources in each of four previously frozen fit strata;128 questions; separate8 smoke; no new label selection',
        candidate='BOX_ONLY: actual selected owner/target with valid query, scores>=.25, finite in-bounds geometry and target center in subject plus10%; permit only missing/low pose anchor failure, never repair coordinates or query/detection failure',
        modes=['B','O'],controls='original canonical D and V3 teachers; new availability-matched unmarked O; same canonical prompt and512 canvas',
        gate='fit B strictly more correct than D and O, paired>=D/O, >=4 strict available B-correct/D-and-O-wrong opportunities spanning both gold sides; fixed observation opportunity only, not autonomous agent or RL entry',
        budget=dict(smoke=16,fit=256,total_new_generations=272,max_new_tokens=256),held_evaluation=False,resume_supported=False,evidence_verified=False))
    return dict(status='frozen',protocol_sha256=sha256(ART/'protocol.json'),available=sum(b['observation']['status']=='ok' for b in bindings))


def protocol():
    p,f=parent.protocol();c=json.loads((ART/'protocol.json').read_text())
    if c['parent_protocol_sha256']!=sha256(parent.ART/'protocol.json'):raise ValueError('parent changed')
    for n,h in c['files'].items():
        if sha256(ART/n)!=h:raise ValueError('file changed '+n)
    for n,h in c['sources'].items():
        if sha256(ROOT/'src/mirrorframe'/n)!=h:raise ValueError('source changed '+n)
    return p,f,c


def run(output,smoke=False):
    p,f,c=protocol();cohort='smoke' if smoke else 'fit';gpu=claim_gpu(available_gpu());out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    from .provenance import snapshot
    cfg=dict(host=os.uname().nodename,pid=os.getpid(),gpu=gpu,cohort=cohort,protocol_sha256=sha256(ART/'protocol.json'),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),provenance=snapshot(out,p['model']))
    write_json(out/'config.json',cfg);count=0
    try:
        teacher=c['teachers'][cohort];old=Path(teacher['run']);oldcfg=json.loads((old/'config.json').read_text())
        if sha256(old/'config.json')!=teacher['config_sha256'] or sha256(old/'raw.jsonl')!=teacher['raw_sha256']:raise ValueError('teacher changed')
        for n in ('torch','transformers','peft','tokenizers','Pillow'):
            if cfg['provenance']['packages'][n]!=oldcfg['provenance']['packages'][n]:raise ValueError('environment changed')
        if cfg['provenance']['model_metadata_sha256']!=oldcfg['provenance']['model_metadata_sha256']:raise ValueError('base metadata changed')
        policy=load_policy(p,f['answer_adapter']['path']);actual=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
        if actual!=f['answer_lora_sha256']:raise ValueError('adapter changed')
        cfg['loaded_lora_sha256']=actual;write_json(out/'config.json',cfg)
        bindings={r['question_id']:r for r in read_jsonl(ART/'bindings.jsonl')};items=read_jsonl(ART/(cohort+'.jsonl'))
        with (out/'raw.jsonl').open('x') as stream:
            for item in items:
                b=bindings[item['question_id']];e=b['execution']
                if sha256(e['path'])!=e['sha256'] or sha256(item['image'])!=item['image_sha256']:raise ValueError('input changed')
                saved=json.loads(Path(e['path']).read_text())
                with Image.open(item['image']) as im:
                    obs=geometry(saved['tool'],im.size)
                    if obs!=b['observation']:raise ValueError('observation differs')
                    for mode in ('B','O'):
                        view=None
                        if obs['status']=='ok':
                            dest=out/'views'/(item['question_id']+'_'+mode+'.png');dest.parent.mkdir(exist_ok=True);render(im,obs,mode=='B').save(dest);view=str(dest)
                        h=history(item,'BOX' if mode=='B' else 'O',view,obs['status']);raw=policy.generate(h,256,FORCED_PREFIX);parsed,error=parse_action(raw['text'])
                        row=dict(question_id=item['question_id'],source_group=item['source_group'],mode=mode,observation=obs,execution_sha256=e['sha256'],history=h,raw=raw,semantic_answer=parsed.get('semantic_answer') if parsed else None,reason=error,view_sha256=sha256(view) if view else None,evidence_verified=False)
                        stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush();count+=1;write_json(out/'status.json',dict(status='running',completed=count,total=2*len(items)))
        final=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
        if final!=actual:raise ValueError('weights changed')
        result=dict(status='complete',completed=count,new_generations=count,raw_sha256=sha256(out/'raw.jsonl'),final_lora_sha256=final,finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));write_json(out/'status.json',result);return result
    except BaseException as exc:write_json(out/'status.json',dict(status='failed',completed=count,error=repr(exc)));raise


def report(output):
    p,f,c=protocol();run=Path(output);results={}
    labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])}
    for stage,cohort in [('smoke','smoke'),('collect','fit')]:
        out=run/stage;status=json.loads((out/'status.json').read_text())
        if status['status']!='complete' or status['raw_sha256']!=sha256(out/'raw.jsonl'):raise ValueError('incomplete')
        items=read_jsonl(ART/(cohort+'.jsonl'));rows=read_jsonl(out/'raw.jsonl');by={(r['question_id'],r['mode']):r for r in rows}
        if len(by)!=len(rows) or len(rows)!=2*len(items):raise ValueError('wrong denominator')
        teacher=c['teachers'][cohort];old=Path(teacher['run'])/'raw.jsonl'
        if sha256(old)!=teacher['raw_sha256']:raise ValueError('teacher changed')
        teachers={(r['question_id'],r['mode']):r for r in read_jsonl(old)};hits={};metrics={}
        for mode in ('D','T','B','O'):
            records=teachers if mode in ('D','T') else by
            hit=[records[r['question_id'],mode]['semantic_answer']==labels[r['question_id']] for r in items];hits[mode]=hit
            metrics[mode]=dict(correct=sum(hit),pairs=sum(all(hit[i:i+2]) for i in range(0,len(hit),2)),format_errors=sum(records[r['question_id'],mode]['semantic_answer'] not in ('left','right','unknown') for r in items))
        strict=[r['question_id'] for i,r in enumerate(items) if hits['B'][i] and not hits['D'][i] and not hits['O'][i] and by[r['question_id'],'B']['observation']['status']=='ok']
        gate=metrics['B']['correct']>max(metrics[m]['correct'] for m in ('D','O')) and metrics['B']['pairs']>=max(metrics[m]['pairs'] for m in ('D','O')) and len(strict)>=4 and {labels[q] for q in strict}=={'left','right'}
        results[cohort]=dict(questions=len(items),metrics=metrics,available=sum(by[r['question_id'],'B']['observation']['status']=='ok' for r in items),strict_opportunities=strict,strict_sides=sorted({labels[q] for q in strict}),opportunity_gate=gate,raw_sha256=status['raw_sha256'])
    result=dict(status='complete',results=results,selected='BOX_ONLY' if results['fit']['opportunity_gate'] else None,new_generations=272,autonomous_gain_proven=False,rl_entry=False,evidence_verified=False)
    write_json(ART/'results.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','run','report']);parser.add_argument('--output');parser.add_argument('--smoke',action='store_true');a=parser.parse_args()
    print(json.dumps(prepare() if a.action=='prepare' else run(a.output,a.smoke) if a.action=='run' else report(a.output),ensure_ascii=False))
