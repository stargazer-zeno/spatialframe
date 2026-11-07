"""Recover only missing v2 evaluation and once-only endpoint, without retraining.

Usage: python -m mirrorframe.answer_bandit_v2_recovery prepare|run|online
--output NEW_RUN [--gpu UUID --freeze FILE]. Inputs are immutable original v2
artifacts; output uses a separate recovery tree and cumulative GPU accounting.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from . import answer_bandit_v2 as old
from .io import write_json,sha256

ROOT=old.ROOT
ART=ROOT/'artifacts/answer_bandit_v2_recovery'
MISSING='dev_repeat_RL_20261122'


def prepare():
    old.protocol()
    if (ART/'recovery_protocol.json').exists():raise FileExistsError('recovery already frozen')
    parent=Path(json.loads((old.ART/'launch.json').read_text())['run'])
    state=json.loads((parent/'controller.json').read_text())
    if state['active'] or state['status']=='running':raise ValueError('old task active')
    if (parent/'endpoint').exists():raise ValueError('endpoint already opened')
    audit=json.loads((old.ART/'recovery_audit.json').read_text())
    if audit['status']!='passed' or audit['controller_sha256']!=sha256(parent/'controller.json'):raise ValueError('parent audit missing')
    ART.mkdir(exist_ok=True)
    for name in ('protocol.json','train.jsonl','dev.jsonl','endpoint.jsonl','router.json','routes.jsonl','distribution.json','candidates.json','selection.json'):
        shutil.copyfile(old.ART/name,ART/name)
    sources=list((ROOT/'src/mirrorframe').glob('answer_bandit_v2_recovery*.py'))+[ROOT/'scripts/audit_answer_bandit_v2_recovery.py']
    config=dict(parent_run=str(parent),parent_controller_sha256=sha256(parent/'controller.json'),parent_audit_sha256=sha256(old.ART/'recovery_audit.json'),
        parent_gpu_seconds=state['gpu_wall_seconds'],total_gpu_seconds=86400,selection_sha256=sha256(ART/'selection.json'),
        copied_files={p.name:sha256(p) for p in ART.glob('*.json*')},sources={str(p.relative_to(ROOT)):sha256(p) for p in sources},
        purpose='missing final RL dev/reload, then original endpoint; no retraining or candidate addition',
        missing=MISSING,old_failure_preserved=True,created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    write_json(ART/'recovery_protocol.json',config)
    return config


def protocol():
    _,_,c=old.protocol();r=json.loads((ART/'recovery_protocol.json').read_text());parent=Path(r['parent_run'])
    if sha256(parent/'controller.json')!=r['parent_controller_sha256']:raise ValueError('parent changed')
    for name,digest in r['sources'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('recovery source changed '+name)
    for name,digest in r['copied_files'].items():
        if sha256(ART/name)!=digest:raise ValueError('recovery input changed '+name)
    return r,c,parent


def helpers():
    spec=importlib.util.spec_from_file_location('v2_controller_helpers',ROOT/'scripts/run_answer_bandit_v2.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def freeze_models(run,c):
    models={'Init':dict(adapter=c['initial_adapter'],lora_sha256=c['initial_lora_sha256'])}
    for seed in old.SEEDS:
        for arm in ('RL','SFT'):
            name=f'repeat_{arm}_{seed}';train=run/name
            summary=json.loads((train/'training.json').read_text());final=summary['epochs'][-1]
            evaluation=run/('dev_'+name);ev=json.loads((evaluation/'status.json').read_text())
            if ev['status']!='complete' or len(ev['epochs'])!=1 or ev['epochs'][0]['reload_error']>1e-5:raise ValueError('six full reloads required')
            if ev['epochs'][0]['checkpoint']!=final['adapter'] or ev['epochs'][0]['metrics']['n']!=104:raise ValueError('checkpoint or dev denominator')
            models[f'{arm}_{seed}']=dict(adapter=final['adapter'],lora_sha256=final['final_lora_sha256'],training_sha256=sha256(train/'training.json'),evaluation_path=str(evaluation),evaluation_sha256=sha256(evaluation/'status.json'))
    return dict(models=models,selection_sha256=sha256(ART/'selection.json'),protocol_sha256=sha256(ART/'protocol.json'),all_six_reloads_complete=True,created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))


def run(output):
    r,c,parent=protocol();h=helpers()
    # Check once before creating a run; no hours-long polling and no GPU takeover.
    if not h.free_gpus():return dict(status='not_started_no_free_gpu',parent_gpu_seconds=r['parent_gpu_seconds'])
    controller=h.Runner(output);out=controller.out
    controller.done=json.loads((parent/'controller.json').read_text())['completed']
    # Immutable aliases allow scoring/audit to reuse completed evidence, not rerun it.
    for child in parent.iterdir():
        if child.name in ('controller.json',MISSING,MISSING+'.log','endpoint','endpoint.log'):continue
        (out/child.name).symlink_to(child, target_is_directory=child.is_dir())
    write_json(out/'recovery.json',dict(parent_run=str(parent),protocol_sha256=sha256(ART/'recovery_protocol.json'),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    write_json(ART/'launch.json',dict(run=str(out),host=os.uname().nodename,pid=os.getpid(),parent_run=str(parent)))
    job=h.job(MISSING,'evaluate',['--train-dir',str(parent/'repeat_RL_20261122'),'--final-only'],estimate=240)
    if not controller.phase_run('recovery_dev',[job],86400):
        controller.save('partial',reason='missing evaluation failed or no resources');return dict(status='partial',run=str(out))
    freeze=freeze_models(out,c);write_json(ART/'endpoint_freeze.json',freeze)
    # Original Runner hardcodes the frozen v2 entrypoint; endpoint uses an explicit
    # path adaptation instead. Inference arithmetic/tool code remains identical.
    free=h.free_gpus()
    if not free or sum(v['seconds'] for v in controller.done)+2400>86370:
        controller.save('partial',reason='endpoint resource or cumulative budget unavailable');return dict(status='partial',run=str(out))
    gpu=free[0];cmd=[sys.executable,'-m','mirrorframe.answer_bandit_v2_recovery','online','--output',str(out/'endpoint'),'--gpu',gpu,'--freeze',str(ART/'endpoint_freeze.json')]
    controller.phase='endpoint';log=(out/'endpoint.log').open('x');start=time.monotonic()
    proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    controller.active['endpoint']=dict(proc=proc,start=start,gpu=gpu,log=log,cmd=cmd,estimate=2400)
    try:
        while proc.poll() is None:
            controller.save()
            if h.used_seconds(controller.done,controller.active,time.monotonic())>=86370:h.stop_group(proc);break
            time.sleep(2)
    except BaseException:
        h.stop_group(proc);raise
    finally:
        controller.done.append(dict(stage='endpoint',phase='endpoint',seconds=time.monotonic()-start,exit_code=proc.returncode,status='complete' if proc.returncode==0 else 'failed',gpu=gpu,pid=proc.pid));controller.active.clear();log.close()
        controller.save('compute_complete' if proc.returncode==0 else 'partial',endpoint_opened=True,parent_run=str(parent))
    return dict(status='compute_complete' if proc.returncode==0 else 'partial',run=str(out))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['prepare','run','online','report']);ap.add_argument('--output');ap.add_argument('--gpu');ap.add_argument('--freeze');args=ap.parse_args()
    if args.action=='prepare':result=prepare()
    elif args.action=='run':result=run(args.output)
    elif args.action=='report':
        from .answer_bandit_v2_recovery_report import report
        result=report(args.output)
    else:
        protocol()
        from .answer_bandit_v2_recovery_online import run as online
        result=online(args)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
