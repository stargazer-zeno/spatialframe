#!/usr/bin/env python
"""Warm-start refinement controller with inherited cumulative GPU budget.

Usage: PYTHONPATH=src python scripts/run_answer_refinement_v1.py --output NEW_RUN.
Launch once in tmux. Sequential phases, <=4 independent UUID workers. No retry,
no inference resume, no endpoint opening before all six repeat reloads pass.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from mirrorframe.answer_refinement_v1 import ART,ROOT,SEEDS,protocol
from mirrorframe.io import write_json,sha256


def free_gpus():
    busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    return [u for line in rows.splitlines() for u,m,v in [line.split(', ')] if float(m)<1000 and float(v)<10 and u not in busy]


def used_seconds(done,active,now):
    return sum(v['seconds'] for v in done)+sum(now-v['start'] for v in active.values())


def stop_group(proc):
    if proc.poll() is not None:return
    os.killpg(proc.pid,signal.SIGTERM)
    try:proc.wait(timeout=2)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()


def job(name,action,extra=(),deps=(),estimate=120.):
    return dict(name=name,action=action,extra=list(extra),deps=list(deps),estimate=estimate)


class Runner:
    def __init__(self,out):
        self.out=Path(out).resolve();self.out.mkdir(parents=True,exist_ok=False);self.done=[];self.active={};self.results={};self.started=time.monotonic();self.phase='starting'
    def save(self,status='running',**extra):
        write_json(self.out/'controller.json',dict(status=status,host=os.uname().nodename,pid=os.getpid(),phase=self.phase,completed=self.done,
            active={k:dict(pid=v['proc'].pid,gpu=v['gpu'],command=v['cmd'],elapsed=time.monotonic()-v['start']) for k,v in self.active.items()},
            gpu_wall_seconds=used_seconds(self.done,self.active,time.monotonic()),wall_seconds=time.monotonic()-self.started,**extra))
    def phase_run(self,name,jobs,cap):
        self.phase=name;pending=list(jobs);unavailable_since=None
        try:
            while pending or self.active:
                now=time.monotonic()
                for key,value in list(self.active.items()):
                    code=value['proc'].poll()
                    if code is None:continue
                    statuspath=self.out/key/'status.json';state=json.loads(statuspath.read_text()) if statuspath.exists() else {}
                    okay=code==0 and state.get('status')=='complete'
                    self.done.append(dict(stage=key,phase=name,status='complete' if okay else 'failed',exit_code=code,seconds=now-value['start'],gpu=value['gpu'],pid=value['proc'].pid))
                    self.results[key]=okay;value['log'].close();del self.active[key]
                current=used_seconds(self.done,self.active,time.monotonic())
                if current>=min(cap,86400)-30:
                    for key,value in list(self.active.items()):
                        stop_group(value['proc']);self.done.append(dict(stage=key,phase=name,status='budget_interrupted',exit_code=value['proc'].returncode,seconds=time.monotonic()-value['start'],gpu=value['gpu'],pid=value['proc'].pid));value['log'].close();self.results[key]=False;del self.active[key]
                    for task in pending:self.results[task['name']]=False
                    self.save('running',not_started=[t['name'] for t in pending],budget_reached=True);return False
                for task in list(pending):
                    if any(dep in self.results and not self.results[dep] for dep in task['deps']):
                        self.results[task['name']]=False;self.done.append(dict(stage=task['name'],phase=name,status='dependency_failed',seconds=0.));pending.remove(task)
                ready=[t for t in pending if all(self.results.get(d) for d in t['deps'])]
                free=[u for u in free_gpus() if u not in {v['gpu'] for v in self.active.values()}][:4-len(self.active)] if ready else []
                launched=False
                for task,gpu in zip(ready,free):
                    now=time.monotonic();reserve=sum(max(0.,v['estimate']-(now-v['start'])) for v in self.active.values())
                    if used_seconds(self.done,self.active,now)+reserve+task['estimate']>min(cap,86400)-30:break
                    cmd=[sys.executable,'-m','mirrorframe.answer_refinement_v1',task['action'],'--output',str(self.out/task['name']),'--gpu',gpu]+task['extra']
                    log=(self.out/(task['name']+'.log')).open('x');tick=time.monotonic()
                    proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    self.active[task['name']]=dict(proc=proc,start=tick,gpu=gpu,log=log,cmd=cmd,estimate=task['estimate']);pending.remove(task);launched=True
                if pending and not self.active and not launched:
                    if ready and not free:
                        if unavailable_since is None:unavailable_since=time.monotonic()
                        if time.monotonic()-unavailable_since<30:self.save();time.sleep(2);continue
                    for task in pending:
                        self.results[task['name']]=False;self.done.append(dict(stage=task['name'],phase=name,status='not_started_resource_or_budget',seconds=0.))
                    self.save();return False
                if launched or self.active:unavailable_since=None
                self.save()
                if self.active:time.sleep(2)
            return all(self.results.get(t['name'],False) for t in jobs)
        except BaseException:
            for key,v in list(self.active.items()):
                stop_group(v['proc']);self.done.append(dict(stage=key,phase=name,status='controller_interrupted',seconds=time.monotonic()-v['start'],exit_code=v['proc'].returncode,gpu=v['gpu']));v['log'].close()
            self.active.clear();self.save('failed');raise


def run(output):
    _,_,c=protocol();r=Runner(output);parent=json.loads((Path(c['parent_run'])/'controller.json').read_text())
    r.done=[dict(v,inherited=True,parent_run=c['parent_run']) for v in parent['completed']]
    write_json(ART/'launch.json',dict(run=str(r.out),host=os.uname().nodename,pid=os.getpid(),parent_run=c['parent_run']))
    smoke=[]
    for arm in ('RL','SFT'):
        name='smoke_'+arm;smoke += [job(name,'train',['--arm',arm,'--smoke'],estimate=180),job('reload_'+name,'evaluate',['--train-dir',str(r.out/name),'--smoke'],[name],180)]
    if not r.phase_run('refinement_smoke',smoke,86400):r.save('partial',reason='smoke failure');return str(r.out)
    jobs=[]
    for seed in SEEDS:
        for arm in ('RL','SFT'):
            name=f'repeat_{arm}_{seed}';jobs.append(job(name,'train',['--arm',arm,'--seed',str(seed)],estimate=1600))
        for arm in ('RL','SFT'):
            name=f'repeat_{arm}_{seed}';jobs.append(job('dev_'+name,'evaluate',['--train-dir',str(r.out/name),'--seed',str(seed),'--final-only'],[name],180))
    if not r.phase_run('refinement_train',jobs,84000):r.save('partial',reason='complete six-arm comparison required');return str(r.out)
    models={'Init':dict(adapter=c['initial_adapter'],lora_sha256=c['initial_lora_sha256'])}
    for seed in SEEDS:
        w=c['warm_starts'][str(seed)];models[f'W_{seed}']=dict(adapter=w['adapter'],lora_sha256=w['lora_sha256'])
        for arm in ('RL','SFT'):
            name=f'repeat_{arm}_{seed}';train=json.loads((r.out/name/'training.json').read_text());t=train['epochs'][-1]
            models[f'{arm}_{seed}']=dict(adapter=t['adapter'],lora_sha256=t['final_lora_sha256'],training_sha256=sha256(r.out/name/'training.json'),evaluation_path=str(r.out/('dev_'+name)),evaluation_sha256=sha256(r.out/('dev_'+name)/'status.json'))
    write_json(ART/'endpoint_freeze.json',dict(models=models,protocol_sha256=sha256(ART/'protocol.json'),all_six_reloads_complete=True,created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),adaptive_exposed_endpoint=True))
    okay=r.phase_run('refinement_endpoint',[job('endpoint','online',['--freeze',str(ART/'endpoint_freeze.json')],estimate=1800)],86400)
    r.save('compute_complete' if okay else 'partial',endpoint_opened=(r.out/'endpoint').exists(),inherited_gpu_seconds=c['parent_gpu_seconds']);return str(r.out)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);print(run(ap.parse_args().output),flush=True)
