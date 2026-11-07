#!/usr/bin/env python
"""One-shot CPU delivery after the v2 controller exits, including bounded Git.

Usage: PYTHONPATH=src python scripts/finish_answer_bandit_v2.py --run RUN.
Reports partial/negative results honestly; audits raw, runs full tests, verifies
review assets, updates handoff docs and pushes only explicitly scoped files.
Never launches a new experiment or retries failed scientific configurations.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from mirrorframe.answer_bandit_v2 import ART,ROOT
from mirrorframe.answer_bandit_v2_report import report
from mirrorframe.io import write_json,sha256


def bounded(cmd,timeout=120):
    proc=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,start_new_session=True)
    try:output,_=proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid,signal.SIGTERM)
        try:output,_=proc.communicate(timeout=3)
        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);output,_=proc.communicate()
        return dict(code=proc.returncode,timeout=True,output=output[-5000:])
    return dict(code=proc.returncode,output=output[-5000:])


def browser():
    from playwright.sync_api import sync_playwright
    os.environ['LD_LIBRARY_PATH']='/root/.cache/spatialframe-browser-deps/root/usr/lib/x86_64-linux-gnu'+(':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')
    sock=socket.socket();sock.bind(('127.0.0.1',0));port=sock.getsockname()[1];sock.close()
    server=subprocess.Popen([sys.executable,'-m','http.server',str(port),'--bind','127.0.0.1','--directory','/root/nas/spatialframe_tasks'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        time.sleep(.5);errors=[];url=f'http://127.0.0.1:{port}/visual-agent-rl-v1/artifacts/answer_bandit_v2/results/review.html'
        with sync_playwright() as pw:
            b=pw.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu']);page=b.new_page();page.on('pageerror',lambda e:errors.append(str(e)))
            assert page.goto(url,wait_until='domcontentloaded').status==200;assert page.locator('article').count()==72
            kinds=page.locator('article').evaluate_all('(xs)=>xs.map(x=>x.dataset.change)')
            for key in ('all','improve','harm','same'):
                page.select_option('#filter',key);assert page.locator('article:not([hidden])').count()==sum(key=='all' or x==key for x in kinds)
            urls=page.locator('img').evaluate_all('(xs)=>[...new Set(xs.map(x=>x.src))]')
            for begin in range(0,len(urls),30):
                good=page.evaluate('''async urls=>Promise.all(urls.map(src=>new Promise(resolve=>{let im=new Image();let t=setTimeout(()=>resolve(false),30000);im.onload=()=>{clearTimeout(t);resolve(im.naturalWidth>0)};im.onerror=()=>{clearTimeout(t);resolve(false)};im.src=src})))''',urls[begin:begin+30]);assert all(good)
            assert page.locator('article pre').count()==72;page.select_option('#filter','all');page.screenshot(path=str(ART/'results/review.png'));b.close()
        assert not errors
        return dict(status='passed',cards=72,images_decoded=len(urls),filter_checks=4,page_errors=errors,url=url,server_closed_after_audit=True)
    finally:server.terminate();server.wait(timeout=10)


def finish(run):
    run=Path(run);state=json.loads((run/'controller.json').read_text())
    if state.get('active') or state['status']=='running':raise RuntimeError('compute not finished')
    failures=[]
    try:result=report(run)
    except Exception as exc:result={'status':'report_failed'};failures.append('report: '+repr(exc))
    with (ART/'audit_console.log').open('w') as log:
        audit=subprocess.run([sys.executable,'scripts/audit_answer_bandit_v2.py','--run',str(run)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if audit.returncode:failures.append('independent audit failed; see audit_console.log')
    with (ART/'tests_full.log').open('w') as log:
        tests=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=300)
    if tests.returncode:failures.append('full unittest failed')
    if (ART/'results/review.html').exists():
        try:write_json(ART/'browser_verification.json',browser())
        except Exception as exc:failures.append('browser: '+repr(exc))
    done=state['status']=='compute_complete' and not failures
    status='完成，等待用户检查' if done else '部分完成或验收失败，保留证据'
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    summary=f'''## 2026-11-07 回答RL v2：{status}

用户授权固定路由、全408题RL/SFT六候选各3轮、独立三种子复验、一次72题现场终评，总24 GPU小时。当前计算终态 `{state['status']}`；GPU墙钟合计 {state['gpu_wall_seconds']/3600:.3f}小时。controller已退出，无本任务worker或GPU等待器；不自动追加实验。

- 工作区 `/root/nas/spatialframe_tasks/visual-agent-rl-v1`，分支research/visual-agent-rl-v1-20261024，主机{os.uname().nodename}；源码依据protocol.sources及各snapshot，当前交付前提交{source_commit}。
- 唯一run `{run}`；完整adapter和图像/hidden/源码快照保留NAS；紧凑压缩raw与来源SHA、协议和报告Git。Init未替换；复验每组从Init独立初始化。
- 报告见[answer_bandit_v2_report](answer_bandit_v2_report.md)；开发选型见artifacts/answer_bandit_v2/selection.json；终评如完成见results/results.json与review.html。未完整终评不报告部分准确率。
- 科学结论：观察到增益={result.get('observed_gain','未完整评价')}，可重复开发增益={result.get('repeatable_development_gain','未完整评价')}，区间更强支持={result.get('stronger_interval_evidence','未完整评价')}。三类受限回答/固定路由、历史暴露及72题右侧偏斜保留，非独立泛化。
- 验收失败项：{json.dumps(failures,ensure_ascii=False)}。完整测试及独立概率/奖励/输入/权重/原始计数审计实际日志在artifacts/answer_bandit_v2。无收益不改门槛、不追分重训。
- Git推送及远端核验结果在本机git_handoff.json；保留原reward两项dirty和controls，未纳入本轮提交。

'''
    progress=ROOT/'docs/progress.md';s=progress.read_text();at=s.index('\n## ');progress.write_text(s[:at]+'\n'+summary+s[at:])
    plan=ROOT/'docs/implementation_plan.md';s=plan.read_text();at=s.index('\n## ');plan.write_text(s[:at]+'\n## 2026-11-07 回答RL v2收尾\n\n当前有限矩阵已停止，实际完整/部分状态见progress及报告。不自动扩展搜索；先检查同Init和匹配SFT的三种子终评差异，所有失败和历史结论保留。\n'+s[at:])
    write_json(ART/'delivery.json',dict(status=status,run=str(run),failures=failures,compute_status=state['status'],tests_passed=tests.returncode==0,audit_passed=audit.returncode==0,source_commit=source_commit,host=os.uname().nodename,tests_sha256=sha256(ART/'tests_full.log')))
    paths=['src/mirrorframe/answer_bandit_v2.py','src/mirrorframe/answer_bandit_v2_train.py','src/mirrorframe/answer_bandit_v2_online.py','src/mirrorframe/answer_bandit_v2_report.py',
        'scripts/run_answer_bandit_v2.py','scripts/audit_answer_bandit_v2.py','scripts/finish_answer_bandit_v2.py','tests/test_answer_bandit_v2.py',
        'docs/progress.md','docs/implementation_plan.md','docs/file_index.md','docs/answer_bandit_v2_protocol.md','docs/method_pipeline_v1.md','artifacts/answer_bandit_v2']
    if (ROOT/'docs/answer_bandit_v2_report.md').exists():paths.append('docs/answer_bandit_v2_report.md')
    check=bounded(['git','diff','--check'])
    if check['code']:raise RuntimeError(check['output'])
    added=bounded(['git','add','--']+paths,300)
    if added['code']:raise RuntimeError(added['output'])
    commit=bounded(['git','commit','-m','Deliver bounded answer RL v2 results and actual verification status'],300)
    if commit['code']:raise RuntimeError(commit['output'])
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip();local=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    push=bounded(['git','push','origin',branch]);remote=bounded(['git','ls-remote','origin','refs/heads/'+branch]);verified=remote['code']==0 and bool(remote['output'].split()) and remote['output'].split()[0]==local
    write_json(ART/'git_handoff.json',dict(local_sha=local,push=push,remote=remote,remote_verified=verified))
    print(json.dumps(dict(status=status,failures=failures,local_sha=local,remote_verified=verified),ensure_ascii=False),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);finish(ap.parse_args().run)
