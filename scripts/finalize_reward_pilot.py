#!/usr/bin/env python
"""Finish a stopped pilot controller: test, inspect page, document and Git handoff.

Usage: python scripts/finalize_reward_pilot.py --run RUN. Called once after the
tmux controller exits. Preserves failed/partial evidence, never restarts compute,
commits only registered task paths and bounds network operations to120seconds.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mirrorframe.io import sha256,write_json
from mirrorframe.reward_pilot import PILOT,ART


def command(cmd,seconds=120):
    p=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,start_new_session=True)
    try:output,_=p.communicate(timeout=seconds)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid,signal.SIGTERM)
        try:output,_=p.communicate(timeout=5)
        except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);output,_=p.communicate()
        return dict(returncode=p.returncode,timeout=True,output=output[-6000:])
    return dict(returncode=p.returncode,output=output[-6000:])


def finalize(run):
    run=Path(run);state=json.loads((run/'status.json').read_text())
    if state['status']=='running' or state.get('child_pid'):raise ValueError('controller not finished')
    out=PILOT/'results';verification=json.loads((out/'verification.json').read_text()) if (out/'verification.json').exists() else {'status':'missing_report'}
    log=PILOT/'tests_delivery_full.log'
    with log.open('w') as f:
        check=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=300)
    tests_ok=check.returncode==0
    images_ok=False
    if (out/'review.html').exists():
        from html.parser import HTMLParser
        from urllib.parse import unquote
        from PIL import Image
        class Images(HTMLParser):
            def __init__(self):super().__init__();self.images=set();self.cards=0
            def handle_starttag(self,tag,attrs):
                if tag=='img':self.images.add(dict(attrs)['src'])
                if tag=='article':self.cards+=1
        parser=Images();parser.feed((out/'review.html').read_text())
        for path in parser.images:
            with Image.open(out/unquote(path)) as image:image.load()
        images_ok=parser.cards==106
        write_json(out/'page_asset_check.json',dict(status='passed' if images_ok else 'failed',cards=parser.cards,decoded_files=len(parser.images),browser_execution=False))
    report=(out/'report.md').read_text() if (out/'report.md').exists() else '# 奖励对照未完成\n\n用途：保留实际失败，未生成完整结果。\n'
    (ROOT/'docs/reward_pilot_v1_report.md').write_text(report+'\n\n完整来源、训练日志、bootstrap与逐题页面位于 `artifacts/reward_pilot_v1/`；完整run及权重位于 `'+str(run)+'`。\n')
    stage='已完成' if verification['status']=='complete' and tests_ok and images_ok else '部分完成／待检查'
    summary=f'''## 2026-10-30 准确率优先奖励对照：{stage}

本轮用户授权离线诊断及一次小规模R-cost/R-acc，不授权继续正式训练。controller已退出，阶段终态 `{state['status']}`；各组真实完成/失败见 `{run}/status.json`。报告见[奖励对照报告](reward_pilot_v1_report.md)。

- 任务分支 `research/visual-agent-rl-v1-20261024`；主机 `{os.uname().nodename}`；本轮源身份见冻结 `artifacts/reward_pilot_v1/protocol.json` 与各source_snapshot。
- 32源图64训练题，53源图106校准题；两组均从同一已验收Agent独立初始化。数据保持历史开发暴露及evidence_verified=false；未下载数据、未新增dev推理。
- 完成状态 `{verification['status']}`；完整unittest通过={tests_ok}；逐题图像可解码={images_ok}。模型/完整raw仅NAS；紧凑产物和来源按本任务索引保存。
- 本轮停止；下一项只建议、不自动执行。测试/资源/报告缺项必须先如实处理，未运行不计负结果，不续用部分训练权重。
- Git推送与远端SHA记录在 `artifacts/reward_pilot_v1/git_handoff.json`（本机运行后记录），不得把NAS可见当Git备份。

'''
    progress=ROOT/'docs/progress.md';text=progress.read_text();at=text.index('\n## ');progress.write_text(text[:at]+'\n'+summary+text[at:])
    write_json(PILOT/'delivery.json',dict(status=stage,run=str(run),controller=state,verification=verification,tests_passed=tests_ok,images_decoded=images_ok,
        log=str(log),log_sha256=sha256(log),host=os.uname().nodename,pid=os.getpid(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))
    paths=['docs/progress.md','docs/implementation_plan.md','docs/file_index.md','docs/reward_pilot_v1_report.md','docs/method_pipeline_v1.md','docs/pipeline_runbook.md',
        'src/mirrorframe/reward_pilot.py','src/mirrorframe/reward_pilot_training.py','src/mirrorframe/reward_pilot_eval.py','src/mirrorframe/reward_pilot_report.py',
        'tests/test_reward_pilot.py','scripts/audit_pipeline_formal.py','scripts/finalize_reward_pilot.py','artifacts/reward_pilot_v1','artifacts/visual_agent_rl_v1']
    if not tests_ok:raise RuntimeError('full tests failed; evidence saved, no completion commit')
    diff=command(['git','diff','--check'])
    if diff['returncode']:raise RuntimeError(diff['output'])
    added=command(['git','add','--']+paths)
    if added['returncode']:raise RuntimeError(added['output'])
    committed=command(['git','commit','-m','Deliver accuracy-first reward pilot and diagnostic evidence'])
    if committed['returncode']:raise RuntimeError(committed['output'])
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    local=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    push=command(['git','push','origin',branch]);remote=command(['git','ls-remote','origin','refs/heads/'+branch])
    verified=remote['returncode']==0 and remote['output'].split() and remote['output'].split()[0]==local
    write_json(PILOT/'git_handoff.json',dict(local_sha=local,branch=branch,push=push,remote=remote,remote_verified=bool(verified)))
    print(json.dumps(dict(status=stage,local_sha=local,remote_verified=bool(verified),run=str(run)),ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);args=parser.parse_args();finalize(args.run)
