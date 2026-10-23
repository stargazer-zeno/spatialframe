"""Supervise six frozen SFT groups and 19 evaluations in detached tmux.

Usage: python scripts/run_visual_sft_stage.py --config ABSOLUTE_JSON [--worker N].
The controller starts isolated checkout workers; each assigned GPU runs one
training/evaluation process at a time. Reads accepted data and verified smoke;
writes terminal status, per-group logs, outputs and the complete report. Failed
groups preserve raw files and do not prevent independent groups from running.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def execute(command,cwd,env,log):
    with Path(log).open('x') as stream:
        child=subprocess.Popen(command,cwd=cwd,env=env,stdout=stream,stderr=subprocess.STDOUT)
        save(str(log)+'.process.json',dict(pid=child.pid,command=command,cwd=cwd,host=os.uname().nodename))
        return child.wait()


def worker(c,index):
    w=c['workers'][index];out=Path(c['output']);cwd=w['checkout'];env=dict(os.environ)
    env['PYTHONPATH']=str(Path(cwd)/'src');env['PYTHONUNBUFFERED']='1'
    state=dict(status='running',host=os.uname().nodename,pid=os.getpid(),gpu=w['gpu'],groups={})
    status=out/f'worker_{index}.json';save(status,state)
    for group in w['groups']:
        train=out/group/'training';evaluation=out/group/'evaluation'
        train.parent.mkdir(parents=True,exist_ok=True)
        state['groups'][group]=dict(status='training');save(status,state)
        command=[c['python'],'-m','mirrorframe.visual_training','train','--group',group,
            '--dataset-dir',c['dataset'],'--protocol',c['protocol'],'--resource-root',c['resource_root'],
            '--output-dir',str(train),'--gpu',w['gpu']]
        code=execute(command,cwd,env,out/group/'train.log')
        if code:
            state['groups'][group]=dict(status='training_failed',exit_code=code);save(status,state);continue
        state['groups'][group]=dict(status='evaluating');save(status,state)
        command=[c['python'],'-m','mirrorframe.visual_sft_eval','--questions',c['questions'],
            '--views',c['views'],'--protocol',c['protocol'],'--adapter',str(train/'adapter'),
            '--group',group,'--output',str(evaluation),'--gpu-uuid',w['gpu'],'--resource-root',c['resource_root']]
        code=execute(command,cwd,env,out/group/'evaluation.log')
        state['groups'][group]=dict(status='complete' if code==0 else 'evaluation_failed',exit_code=code,
            training=str(train),evaluation=str(evaluation));save(status,state)
    state['status']='complete' if all(r['status']=='complete' for r in state['groups'].values()) else 'partial_failure'
    save(status,state);return state


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True)
    parser.add_argument('--worker',type=int);a=parser.parse_args();c=json.loads(Path(a.config).read_text());out=Path(c['output'])
    if a.worker is not None:
        worker(c,a.worker);return
    if json.loads(Path(c['smoke_verification']).read_text())['status']!='passed':raise ValueError('real smoke not verified')
    save(out/'stage_status.json',dict(status='running',pid=os.getpid(),host=os.uname().nodename,started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),config=str(Path(a.config).resolve())))
    # Separate subprocesses/cwds/PYTHONPATH preserve worker ownership and failures.
    def launch(index):
        return execute([c['python'],str(Path(__file__).resolve()),'--config',str(Path(a.config).resolve()),'--worker',str(index)],c['resource_root'],dict(os.environ),out/f'worker_{index}.log')
    with ThreadPoolExecutor(max_workers=len(c['workers'])) as pool:list(pool.map(launch,range(len(c['workers']))))
    states=[json.loads((out/f'worker_{i}.json').read_text()) for i in range(len(c['workers']))]
    if any(s['status']!='complete' for s in states):
        save(out/'stage_status.json',dict(status='partial_failure',workers=states,acceptance_pending=True));return
    training={g:json.loads((out/g/'training/training.json').read_text()) for w in c['workers'] for g in w['groups']}
    initial={r['initial_trainable_sha256'] for r in training.values()}
    if len(initial)!=1 or sum(r['micro_steps'] for r in training.values())!=14080 or sum(r['optimizer_steps'] for r in training.values())!=1760:
        save(out/'stage_status.json',dict(status='training_audit_failed',acceptance_pending=True));return
    save(out/'training_costs.json',dict(groups=training,total_micro_steps=14080,total_optimizer_steps=1760,
        actual_nonzero_lr_updates=sum(r['nonzero_lr_updates'] for r in training.values()),
        summed_training_gpu_seconds=sum(r['training_seconds'] for r in training.values()),
        supervised_tokens=sum(r['supervised_tokens'] for r in training.values()),
        common_initial_lora_sha256=next(iter(initial)),evidence_verified=False))
    runs=[str(out/g/'evaluation') for w in c['workers'] for g in w['groups']]
    env=dict(os.environ,PYTHONPATH=str(Path(c['resource_root'])/'src'))
    code=execute([c['python'],'-m','mirrorframe.visual_sft_report','--runs',*runs,'--output',str(out/'results')],c['resource_root'],env,out/'report.log')
    tests=None
    if code==0:
        tests=execute([c['python'],'-m','unittest','discover','-s','tests','-v'],c['resource_root'],env,out/'tests_delivery.log')
    save(out/'stage_status.json',dict(status='experiments_complete_pending_acceptance' if code==0 and tests==0 else 'report_or_checks_failed',report_exit_code=code,tests_exit_code=tests,workers=states,acceptance_pending=True))


if __name__=='__main__':
    try:
        main()
    except BaseException as exc:
        if '--config' in sys.argv:
            config=json.loads(Path(sys.argv[sys.argv.index('--config')+1]).read_text())
            name='controller_exception.json' if '--worker' not in sys.argv else 'worker_'+sys.argv[sys.argv.index('--worker')+1]+'_exception.json'
            save(Path(config['output'])/name,dict(status='failed',error=repr(exc),pid=os.getpid()))
        raise
