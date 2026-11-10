"""GPU detector alternative for the 271 V7 fallback observations.

Usage: PYTHONPATH=src python scripts/annotation/recover_remaining_tools_v8.py
prepare|candidates|select|render|audit|report --out RUN [--scope smoke|full].
Reuses real DINO/RTMW and API selection/audit. No labels in model inputs, no
historical edits or publication before final independent and visual checks.
"""
import argparse,json,subprocess,socket,random
from datetime import datetime,timezone
from pathlib import Path
from mirrorframe.io import read_jsonl,write_jsonl,write_json,sha256
from mirrorframe.vlm_review_api import load_config
import recover_pipeline_tools as base

SOURCE=Path('data/annotations/pipeline_1k_tool_recovery_v7_reviewed')

def prepare(a):
    out=Path(a.out).resolve();assert not out.exists()
    m=json.loads((SOURCE/'manifest.json').read_text());assert sha256(SOURCE/'observations.jsonl')==m['observations_sha256']
    inputs=Path(m['inputs']);assert sha256(inputs)==m['inputs_sha256']
    rows=read_jsonl(inputs);obs={r['question_id']:r for r in read_jsonl(SOURCE/'observations.jsonl')}
    failed=[r for r in rows if obs[r['question_id']]['observation']['status']!='ok'];assert len(failed)==271
    if a.scope=='smoke':failed=[r for r in failed if r['split']=='train'][:6]
    fields=('question_id','question_version','question','image','image_sha256','split','pair_id','source_group','frame')
    packet=[{k:r[k] for k in fields} for r in failed]
    for r in packet:base.parse_kind(r['question'])
    cfg=load_config(a.env);res=json.loads(Path('artifacts/visual_assistance_prep_v1/resource_map.json').read_text())
    out.mkdir(parents=True);write_jsonl(out/'packet.jsonl',packet)
    sources=list(dict.fromkeys(base.SOURCES+[str(Path(__file__).relative_to(Path.cwd()))])) if Path(__file__).is_absolute() else base.SOURCES+[str(Path(__file__))]
    paths=[Path(p) for p in sources]+[SOURCE/'manifest.json',SOURCE/'observations.jsonl',inputs,out/'packet.jsonl']
    for p in sources:(out/Path(p).name).write_bytes(Path(p).read_bytes())
    c=dict(version='tool_recovery_v8_gpu_remaining',scope=a.scope,queries=len(packet),created_utc=datetime.now(timezone.utc).isoformat(),host=socket.gethostname(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),bindings={str(p.resolve()):sha256(p) for p in paths},model=cfg['VLM_MODEL'],base_url=cfg['VLM_BASE_URL'],gpu=base.GPU,grounding=res['grounding'],pose=res['pose'],api_workers=4,api_attempts=2,selector_prompt=base.SELECT_PROMPT,audit_prompt=base.AUDIT_PROMPT,temperature=0,api_max_tokens=1800,evidence_verified=False,independent_final=False,labels_unchanged=True,parent_manifest=str((SOURCE/'manifest.json').resolve()),method='GPU DINO person/part and RTMW candidates; API ID selection and independent audit; no gold; one fixed pass per question')
    write_json(out/'config.json',c)
    rng=random.Random(20260920);groups=[]
    for start in range(0,len(packet),20):
        group=packet[start:start+20];groups.append(dict(group=len(groups)+1,members=[r['question_id'] for r in group],sample=rng.choice(group)['question_id']))
    write_json(out/'visual_check_plan.json',dict(seed=20260920,groups=groups,policy='one sample per 20 incl tail; any adopted error expands full group; assistant provenance'))
    base.status(out,'prepare','complete',records=len(packet));print(out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','candidates','select','render','audit','report']);p.add_argument('--out',required=True);p.add_argument('--scope',choices=['smoke','full'],default='full');p.add_argument('--env',default='/root/nas/spatialframe/.env');a=p.parse_args()
    if a.action=='prepare':prepare(a)
    else:
        out=Path(a.out).resolve();c,cfg=base.bound(out,a.env)
        try:
            base.status(out,a.action,'running',records=0)
            if a.action=='candidates':base.candidate_run(out,c)
            elif a.action in ('select','audit'):base.network(out,c,cfg,a.action)
            elif a.action=='render':base.rendering(out)
            else:base.report(out,c)
        except BaseException as e:base.status(out,a.action,'failed',error=type(e).__name__+': '+str(e));raise
