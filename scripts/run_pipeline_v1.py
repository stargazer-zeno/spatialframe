#!/usr/bin/env python3
"""Persistent dependency controller for the single-V3 pipeline.

Run from task checkout under tmux: python scripts/run_pipeline_v1.py --phase smoke.
Writes host/PID/commands/logs/status in a new UTC run. Stops at first failure;
never retries experiments, resumes partial inference, or waits for occupied GPUs.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from mirrorframe.io import write_json,sha256
from mirrorframe.pipeline_resources import ROOT, ART, ENV, read_protocol
from mirrorframe.pipeline_v1 import utc_id,available_gpu


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['smoke','formal'],required=True)
    parser.add_argument('--smoke-run');parser.add_argument('--output')
    args=parser.parse_args();p=read_protocol()
    out=Path(args.output or ROOT/'artifacts/runs'/utc_id('pipeline_'+args.phase)).resolve()
    out.mkdir(parents=True,exist_ok=False)
    identity=dict(host=os.uname().nodename,pid=os.getpid(),command=sys.argv,phase=args.phase,
        python=sys.executable,output=str(out),protocol_sha256=sha256(ART/'protocol.json'),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    write_json(out/'identity.json',identity);completed=[]
    write_json(ART/('launch_'+args.phase+'.json'),identity)
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    def execute(name,action,extra=()):
        if args.phase=='formal':
            frozen=json.loads((ART/'formal_freeze.json').read_text())
            for name_,digest in frozen['core_sources'].items():
                if sha256(ROOT/name_)!=digest:raise ValueError('formal source changed: '+name_)
        gpu=available_gpu()
        command=[ENV,'-m','mirrorframe.pipeline_v1',action,'--output',str(out/name),'--gpu',gpu,*extra]
        tick=time.perf_counter()
        with (out/(name+'.log')).open('x') as log:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            write_json(out/'status.json',dict(status='running',stage=name,child_pid=child.pid,
                host=os.uname().nodename,command=command,gpu_uuid=gpu,completed=completed))
            code=child.wait()
        entry=dict(stage=name,command=command,exit_code=code,wall_seconds=time.perf_counter()-tick,gpu_uuid=gpu)
        completed.append(entry)
        if code:raise RuntimeError('stage failed: '+name)
        state=json.loads((out/name/'status.json').read_text())
        if state['status'] not in ('complete','smoke_complete','training_complete'):
            raise RuntimeError('stage not accepted: '+name)
        write_json(out/'status.json',dict(status='between_stages',completed=completed))
    try:
        if args.phase=='smoke':
            if args.smoke_run:
                previous=Path(args.smoke_run).resolve()/'interface_smoke'
                state=json.loads((previous/'status.json').read_text())
                if state['status']!='complete' or state['raw_sha256']!=sha256(previous/'raw.jsonl'):raise ValueError('invalid imported interface smoke')
                write_json(out/'dependency_paths.json',dict(interface_smoke=str(previous)))
            else:execute('interface_smoke','smoke')
            execute('rl_smoke','rl',['--smoke'])
            execute('sft_smoke','sft',['--smoke'])
            execute('rl_reload','smoke',['--checkpoint',str(out/'rl_smoke/adapter')])
            execute('sft_reload','smoke',['--checkpoint',str(out/'sft_smoke/adapter')])
        else:
            if not args.smoke_run:raise ValueError('formal requires completed reviewed smoke run')
            smoke=Path(args.smoke_run).resolve()
            gate=ART/'smoke_acceptance.json'
            acceptance=json.loads(gate.read_text())
            if acceptance['status']!='passed' or acceptance['run']!=str(smoke):raise ValueError('smoke gate mismatch')
            execute('rl','rl')
            result=json.loads((out/'rl/training.json').read_text())
            estimate=json.loads((smoke/'sft_smoke/training.json').read_text())['seconds_per_step']
            budget=dict(budget_seconds=result['workflow_seconds'],sft_smoke_seconds_per_step=estimate,
                rl_training_sha256=sha256(out/'rl/training.json'),before_formal_evaluation=True)
            write_json(out/'sft_budget.json',budget)
            execute('sft','sft',['--budget-from',str(out/'sft_budget.json')])
            execute('forced_V640','evaluate',['--checkpoint',p['v640']['path'],'--modes','C0_FORCED_ANSWER'])
            execute('forced_Agent','evaluate',['--modes','C0_FORCED_ANSWER'])
            execute('evaluation_RL','evaluate',['--checkpoint',str(out/'rl/adapter')])
            execute('evaluation_SFT','evaluate',['--checkpoint',str(out/'sft/adapter')])
            execute('live_Agent','live')
            execute('live_RL','live',['--checkpoint',str(out/'rl/adapter')])
            execute('live_SFT','live',['--checkpoint',str(out/'sft/adapter')])
        write_json(out/'status.json',dict(status='compute_complete_acceptance_pending',completed=completed))
    except BaseException as exc:
        write_json(out/'status.json',dict(status='failed',error=repr(exc),completed=completed,partial_preserved=True));raise


if __name__=='__main__':main()
