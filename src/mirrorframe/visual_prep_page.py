"""Build the local review page from real candidate and smoke artifacts.

Usage: python -m mirrorframe.visual_prep_page. Inputs are the compiled pending
packet, separate supervision, real tool views and immutable smoke trajectories.
Outputs one static HTML page; review overlays are never model observations.
"""
import html
import json
import os
from pathlib import Path
from .io import read_jsonl
from .visual_assistance import VARIANTS

ART=Path('artifacts/visual_assistance_prep_v1')
ROOT=Path('data/annotations/visual_assistance_prep_v1')

def esc(value):return html.escape(str(value),quote=True)
def href(path):return esc(os.path.relpath(path,ART))
def dump(value):return '<pre>'+esc(json.dumps(value,ensure_ascii=False,indent=2))+'</pre>'
def pic(path,label):return '<figure><figcaption>'+esc(label)+'</figcaption><img loading="lazy" src="'+href(path)+'" alt="'+esc(label)+'"></figure>'
def detail(label,value):return '<details><summary>'+esc(label)+'</summary>'+dump(value)+'</details>'

def main():
    rows=read_jsonl(ROOT/'pending_packet.jsonl')
    labels={r['sample_id']:r for r in read_jsonl(ROOT/'supervision.jsonl')}
    views={r['sample_id']:r for r in read_jsonl(ART/'candidate_views.jsonl')}
    overlays={r['sample_id']:r for r in json.loads((ART/'reviewed_images.json').read_text())}
    sample_path=ROOT/'delivery_spotcheck_plan.json'
    if not sample_path.exists():sample_path=ROOT/'processed_spotcheck_plan.json'
    sampled={g['sampled_id'] for g in json.loads(sample_path.read_text())['groups']}
    parts=['''<!doctype html><html lang="zh"><meta charset="utf-8"><title>视觉辅助准备 v1 核查</title>
<style>body{font:16px system-ui;max-width:1250px;margin:24px auto;background:#f3f5f7;color:#182332}article,section{background:white;padding:18px;margin:14px 0;border:1px solid #cdd5df}figure{display:inline-block;margin:8px;vertical-align:top}img{max-width:350px;max-height:340px}figcaption{max-width:350px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f8;padding:12px}summary{cursor:pointer;padding:8px}select,button{font:inherit;padding:7px}header{position:sticky;top:0;background:#f3f5f7;padding:12px;z-index:1}a{color:#1457aa}</style>
<h1>视觉辅助准备 v1：待人工抽检</h1><p>所有新增标签来自机器预标注与助手视觉核查，evidence_verified=false。人工回执0、正式接收0。助手修正与运行时自动预测分开，渲染不产生新证据。</p>
<p>英文原问题的实际自动工具不可用时，七表示如实回退原图。带编号的审核叠图仅供检查，绝不进入模型输入。此页不报告准确率提升。</p>
<header><select id="filter"><option value="all">全部新增候选</option><option value="sampled">抽检项</option><option value="valid">有效待接收</option><option value="problems">排除／缺参考／歧义</option><option value="smoke">旧 train 实际 smoke</option></select><span id="count"></span></header>''']
    for p,label in [(ROOT/'delivery_manifest.json','交付清单'),(sample_path,'冻结抽检计划'),(ART/'smoke_audit.json','真实smoke审计'),(ART/'candidate_audit.json','新增数据与视图审计'),(ART/'smoke_raw.jsonl','不可变smoke raw'),(ART/'smoke_reparsed.jsonl','修正解析副本')]:
        if p.exists():parts.append('<a href="'+href(p)+'">'+esc(label)+'</a> · ')
    parts.append(detail('候选状态汇总',json.loads((ROOT/'review_summary.json').read_text())))
    for i,r in enumerate(rows,1):
        sid=r['sample_id'];v=views[sid];d=r['assistant_geometry_review'];valid=r['valid_pending_pair']
        parts.append(f'<article class="candidate" data-sampled="{str(sid in sampled).lower()}" data-valid="{str(valid).lower()}"><h2>{i}. {esc(r["question"])}</h2><p>{esc(r["destination"])} · {esc(r["geometry_status"])} · 人工未检查 · 未接收'+(' · 抽检项' if sid in sampled else '')+'</p>')
        parts.append(pic(Path('data/mirrorqa_dedup_v1/images')/r['image'],'原图'))
        parts.append(pic(overlays[sid]['image'],'助手最终修正（仅审核用）' if d['status']=='verified' else '排除样本：无有效审核几何'))
        parts.append('<p>'+esc(d['notes'])+'</p><a href="'+href(d['review_sheet'])+'">实际复核证据图（可含审核标注）</a>')
        parts.append(detail('审核标签、缺失及来源（不是工具输入）',dict(supervision=labels.get(sid),review=d,processing_spotcheck=r['spotcheck'],delivery_sampled=sid in sampled)))
        parts.append('<details class="representations"><summary>实际自动工具与 C0 / T / V1 / V2 / V3 / V4 / VT</summary><p>'+esc(v['tool']['status'])+' / '+esc(v['tool']['failure_kind'])+'</p>')
        for variant in VARIANTS:
            rv=v['views'][variant];parts.append(pic(rv['image'],variant+(' · 原图回退' if rv['fallback'] else '')));parts.append(detail(variant+' 实际提示／坐标／成本',rv))
        parts.append(detail('实际自动调用轨迹（无审核几何）',v['tool'])+'</details></article>')
    reparsed={(r['sample_id'],r['mode']):r for r in read_jsonl(ART/'smoke_reparsed.jsonl')}
    tool_records=read_jsonl(ART/'smoke_tools_raw.jsonl')
    parts.append('<section><h2>旧 main train 小规模真实验证</h2><p>固定10源图/20题、180条回答。自主调用与指定动作分开，首次解析错误保留原raw；显示修正解析副本，不重跑模型。</p>'+detail('实际缓存工具调用',tool_records)+detail('指定实时调用',json.loads((ART/'smoke_live_tools.json').read_text()))+'</section>')
    for r in read_jsonl(ART/'smoke_raw.jsonl'):
        parts.append('<article class="smoke"><h2>'+esc(r['sample_id'])+' · '+esc(r['mode'])+'</h2><p>'+esc(r['execution_mode'])+' · 实时调用 '+esc(r['actual_on_demand_invocations'])+'</p>')
        seen=set()
        for turn in r['turns']:
            for message in turn['history']:
                for chunk in message.get('content',[]) if isinstance(message.get('content'),list) else []:
                    if chunk.get('type')=='image' and chunk['image'] not in seen:
                        seen.add(chunk['image']);parts.append(pic(chunk['image'],'实际模型输入'))
        parts.append(detail('实际输入、raw、工具轨迹、token及耗时',r))
        parts.append(detail('严格C0重新解析（原raw未修改）',reparsed[(r['sample_id'],r['mode'])])+'</article>')
    parts.append('''<script>const f=document.querySelector('#filter');function apply(){let n=0;for(const a of document.querySelectorAll('article')){const smoke=a.classList.contains('smoke');const show=f.value==='smoke'?smoke:!smoke&&(f.value==='all'||f.value==='sampled'&&a.dataset.sampled==='true'||f.value==='valid'&&a.dataset.valid==='true'||f.value==='problems'&&a.dataset.valid==='false');a.hidden=!show;if(show)n++;}document.querySelector('#count').textContent=' 显示 '+n+' 项';}f.onchange=apply;apply();</script></html>''')
    (ART/'review.html').write_text(''.join(parts));print('Built',len(rows),'candidates and 180 smoke records')

if __name__=='__main__':main()
