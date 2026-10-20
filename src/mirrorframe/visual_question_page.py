"""Build the formal-question review UI using the existing canvas/export workflow.

Usage: python -m mirrorframe.visual_question_page [--parent DIR].
Reads the frozen 21 groups and selected version's questions/labels/geometry.
Writes a local page with explicit human receipt export/import; no automatic
confirmation, acceptance, server mutation or model prediction occurs.
"""
import argparse
import html
import json
import os
from pathlib import Path
from .io import read_jsonl, sha256
from .visual_questions import ROOT, ART, digest, load
from .visual_question_review import snapshots


def build(parent=ROOT):
    parent=Path(parent)
    load(parent)
    out=ART if parent==ROOT else ART/'revisions'/parent.name
    out.mkdir(parents=True,exist_ok=True)
    rows=read_jsonl(parent/'inputs.jsonl');snaps=snapshots(parent)
    bodies={r['pair_id']:r for r in rows if r['frame']=='body'}
    by_id={r['question_id']:r for r in rows}
    plan=json.loads((ROOT/'spotcheck_plan.json').read_text())
    prior=json.loads((parent/'checks.json').read_text()) if (parent/'checks.json').exists() else {}
    mapping=out/'all_question_views.jsonl'
    if not mapping.exists():mapping=ART/'smoke_question_views.jsonl'
    views={r['question_id']:r for r in read_jsonl(mapping)
           if r['question_id'] in by_id and
           r['question_version']==by_id[r['question_id']]['question_version']} if mapping.exists() else {}
    payload=dict(parent_manifest_sha256=sha256(parent/'manifest.json'),
        plan_sha256=sha256(ROOT/'spotcheck_plan.json'),groups=plan['groups'],prior_checks=prior,
        rows=[dict(pair_id=sid,split=bodies[sid]['split'],snapshot=s,
            base_snapshot_sha256=digest(s),
            image=os.path.relpath(bodies[sid]['image'],out),
            questions=[dict(frame=f,question_id=sid+'_'+f,
                views={v:dict(meta,image=os.path.relpath(meta['image'],out))
                       for v,meta in views.get(sid+'_'+f,{}).get('views',{}).items()})
                for f in ('body','screen')]) for sid,s in snaps.items()])
    encoded=json.dumps(payload,ensure_ascii=False).replace('<','\\u003c')
    (out/'review.html').write_text(TEMPLATE.replace('__PAYLOAD__',encoded),encoding='utf-8')
    print(out/'review.html')
    build_observations(parent,out)


def build_observations(parent,out):
    """Read-only companion: every actual question mapping and smoke trajectory."""
    mapping=out/'all_question_views.jsonl'
    if not mapping.exists():mapping=out/'smoke_question_views.jsonl'
    records=read_jsonl(mapping) if mapping.exists() else []
    rows={r['question_id']:r for r in read_jsonl(parent/'inputs.jsonl')}
    esc=lambda x:html.escape(str(x),quote=True)
    href=lambda p:esc(os.path.relpath(p,out))
    parts=['''<!doctype html><html lang="zh"><meta charset="utf-8"><title>正式题实际自动观察</title>
<style>body{font:16px system-ui;max-width:1250px;margin:24px auto;background:#f4f6f8}article{background:white;padding:18px;margin:12px 0}img{max-width:350px;max-height:300px}figure{display:inline-block;vertical-align:top}pre{white-space:pre-wrap;overflow-wrap:anywhere}select{font:inherit;padding:8px}</style>
<h1>正式问题 · 实际自动观察与smoke</h1><p>此页所有自动框点来自真实工具；ok不等于定位正确，warning与失败原样保留。新增数据待人工接收，不报告准确率提升。</p>
<p><a href="review.html">21组人工回执入口</a></p><select id="filter"><option value="all">全部工具题</option>
<option>old_train</option><option>new_train</option><option>calibration</option><option>old_dev</option><option>new_eval</option>
<option value="smoke">实际回答smoke</option></select><span id="count"></span>''']
    for r in records:
        q=rows[r['question_id']]
        if q['question_version']!=r['question_version']:continue
        tool=json.loads(Path(r['execution_file']).read_text())['tool']
        parts.append('<article data-split="'+esc(q['split'])+'"><h2>'+esc(q['question'])+'</h2><p>'+
            esc(q['question_id'])+' · '+esc(tool['status'])+' · '+esc(tool['failure_kind'])+
            ' · '+('已接收' if q['accepted'] else '待接收')+'</p><p>warning：'+esc(tool['query_trace']['warnings'])+'</p>')
        parts.append('<details><summary>实际 C0/T/V1/V2/V3/V4/VT</summary>')
        for variant,v in r['views'].items():
            parts.append('<figure><figcaption>'+esc(variant)+(' · 原图回退' if v['fallback'] else '')+
                '</figcaption><img loading="lazy" src="'+href(v['image'])+'"></figure><details><summary>'+
                esc(variant)+' 实际提示</summary><pre>'+esc(v['prompt'])+'</pre></details>')
        parts.append('</details><details><summary>真实工具原始输出／成本</summary><pre>'+
            esc(json.dumps(tool,ensure_ascii=False,indent=2))+'</pre></details></article>')
    raw=ART/'smoke_raw.jsonl'
    if raw.exists():
        for r in read_jsonl(raw):
            q=rows[r['question_id']]
            parts.append('<article data-split="smoke"><h2>'+esc(q['question'])+' · '+esc(r['mode'])+'</h2>')
            seen=set()
            for t in r['turns']:
                for h in t['history']:
                    for c in h['content']:
                        if c['type']=='image' and c['image'] not in seen:
                            seen.add(c['image']);parts.append('<img loading="lazy" src="'+href(c['image'])+'">')
            parts.append('<details><summary>真实输入／raw／调用／成本</summary><pre>'+
                esc(json.dumps(r,ensure_ascii=False,indent=2))+'</pre></details></article>')
    parts.append('''<script>const f=document.getElementById('filter');function apply(){let n=0;for(const a of document.querySelectorAll('article')){a.hidden=f.value==='all'?a.dataset.split==='smoke':a.dataset.split!==f.value;if(!a.hidden)n++}document.getElementById('count').textContent=' 显示 '+n+' 题'}f.onchange=apply;apply()</script></html>''')
    (out/'observations.html').write_text(''.join(parts),encoding='utf-8')


# Canvas drawing and explicit browser persistence/export follow annotation_ui.
TEMPLATE=r'''<!doctype html><html lang="zh"><meta charset="utf-8">
<title>正式问题 v2 · 人工抽检回执</title>
<style>body{font:16px system-ui;max-width:1200px;margin:24px auto;background:#f4f6f8;color:#172a3b}
section{background:white;padding:18px;margin:12px 0}button,input,select,textarea{font:inherit;padding:6px;margin:4px}
textarea{width:95%;height:65px}canvas{max-width:100%;touch-action:none}img{max-width:340px;max-height:300px}
pre{white-space:pre-wrap;overflow-wrap:anywhere}#status{color:#155f75}figure{display:inline-block;margin:6px}</style>
<h1>正式中文问题与人工抽检</h1>
<p><a href="observations.html">查看全部实际自动观察与回答smoke</a></p>
<p>原412候选、21组、抽检项保持冻结。审核标注和自动观察分开。请实际检查后逐项保存；任何错误扩审原组。
机器与助手来源仍为 evidence_verified=false。本页不会自动批准或向服务器提交。</p>
<section>检查人 <input id="reviewer" placeholder="填写实际检查人">
<button id="export">导出已保存回执</button><label>导入回执 <input id="import" type="file" accept=".json"></label>
<p id="status"></p><p>导出后由接收入口验证并生成新版本；原文件保留。未实际检查的项不会导出。</p></section>
<section><label>组 <select id="group"></select></label><label>范围 <select id="filter">
<option value="required">本组待检查项</option><option value="all">本组全部</option></select></label>
<select id="item"></select><p id="groupstate"></p><p id="identity"></p>
<canvas id="canvas"></canvas><br>
<label>图上修改 <select id="mode"><option value="target_box">目标框</option><option value="owner_box">人物框</option><option value="point">关节点</option></select></label>
<select id="point"></select><button id="clear">置缺失</button><button id="restore">恢复本版本原标注</button>
<p>原图像素坐标；拖拽画框，点选关节点。缺失保持缺失，不为完整骨架补点。审核图仅供检查，不进入工具。</p>
<details><summary>当前几何</summary><pre id="geometry"></pre></details></section>
<section><label>body正式问题</label><textarea id="body"></textarea>
<label>body答案 <select id="answer_body"><option>left</option><option>right</option></select></label>
<label>screen正式问题</label><textarea id="screen"></textarea>
<label>screen答案 <select id="answer_screen"><option>left</option><option>right</option></select></label>
<p>修改问题会生成新问题版本并失效相关观察；只改标签不重复检测。问题和实际图像不能确认时选择无效，不勉强批准。</p>
<select id="decision"><option value="">请选择实际结论</option><option value="confirmed">确认本版本正确</option>
<option value="corrected">发现错误并已修改（扩审整组）</option><option value="invalid">无效／仍未解决（扩审整组）</option></select>
<textarea id="notes" placeholder="错误、修正或无法确认的原因"></textarea>
<button id="save">保存本项实际检查回执</button></section>
<section><h2>实际自动观察（与上方审核几何无关）</h2><div id="automatic"></div></section>
<script>
const data=__PAYLOAD__,$=id=>document.getElementById(id),rows=new Map(data.rows.map(r=>[r.pair_id,r]));
let receipts={},draft=null,current=null,start=null;const pic=new Image(),canvas=$('canvas'),ctx=canvas.getContext('2d');
const storage='visual_questions_v2_receipts_'+data.parent_manifest_sha256;
try{receipts=JSON.parse(localStorage.getItem(storage)||'{}')}catch(e){receipts={}}
function persist(){localStorage.setItem(storage,JSON.stringify(receipts))}
function errorIn(sid){return data.prior_checks[sid]?.significant_error||receipts[sid]&&receipts[sid].decision!=='confirmed'}
function resolved(sid){return receipts[sid]?receipts[sid].decision!=='invalid':data.prior_checks[sid]?.resolved}
for(const g of data.groups){const o=new Option('第 '+g.group+' 组',g.group);$('group').add(o)}
for(const k of Object.keys(data.rows[0].snapshot.keypoints))$('point').add(new Option(k,k));
function listing(){
 const g=data.groups.find(g=>g.group===Number($('group').value)),expanded=g.members.some(errorIn);
 const required=expanded?g.members:[g.sampled_id],passed=required.every(resolved);
 $('groupstate').textContent=`固定抽检：${g.sampled_id}；${expanded?'发现错误，须整组检查':'抽检模式'}；${passed?'浏览器记录已满足检查项，尚须导入验证':'尚未满足组接收'}。实际已查 ${g.members.filter(s=>receipts[s]||data.prior_checks[s]).length}/${g.members.length}`;
 const ids=$('filter').value==='all'?g.members:required;$('item').replaceChildren(...ids.map(s=>new Option(s+(s===g.sampled_id?' · 抽检':''),s)));
 show();
}
function show(){
 current=$('item').value;const row=rows.get(current);if(!row)return;
 draft=structuredClone(receipts[current]?.snapshot||row.snapshot);
 $('identity').textContent=current+' · '+row.split+' · '+(receipts[current]?'本地已有回执':'本地未保存检查');
 for(const f of ['body','screen']){$(f).value=draft.questions[f];$('answer_'+f).value=draft.answers[f]}
 $('decision').value=receipts[current]?.decision||'';$('notes').value=receipts[current]?.notes||'';
 pic.src=row.image;automatic(row);
}
function draw(){
 if(!draft||!pic.complete)return;ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(pic,0,0,canvas.width,canvas.height);
 const sx=canvas.width/pic.naturalWidth,sy=canvas.height/pic.naturalHeight;
 for(const [key,color] of [['target_box','#ffab00'],['owner_box','#2780e3']]){const b=draft[key];if(b){ctx.strokeStyle=color;ctx.lineWidth=2;ctx.strokeRect(b[0]*sx,b[1]*sy,(b[2]-b[0])*sx,(b[3]-b[1])*sy)}}
 for(const [key,p] of Object.entries(draft.keypoints)){if(p){ctx.fillStyle='#00aa78';ctx.beginPath();ctx.arc(p[0]*sx,p[1]*sy,3,0,2*Math.PI);ctx.fill();ctx.fillText(key,p[0]*sx+4,p[1]*sy)}}
 $('geometry').textContent=JSON.stringify({owner_box:draft.owner_box,target_box:draft.target_box,keypoints:draft.keypoints},null,2);
}
pic.onload=()=>{const scale=Math.min(1,1100/pic.naturalWidth,600/pic.naturalHeight);canvas.width=pic.naturalWidth*scale;canvas.height=pic.naturalHeight*scale;draw()};
function xy(e){const b=canvas.getBoundingClientRect();return [Math.max(0,Math.min(pic.naturalWidth,(e.clientX-b.left)/b.width*pic.naturalWidth)),Math.max(0,Math.min(pic.naturalHeight,(e.clientY-b.top)/b.height*pic.naturalHeight))]}
function dirty(){$('decision').value='';$('status').textContent='修改尚未保存为检查回执'}
canvas.onpointerdown=e=>{start=xy(e);canvas.setPointerCapture(e.pointerId)};
canvas.onpointerup=e=>{if(!start)return;const p=xy(e);if($('mode').value==='point')draft.keypoints[$('point').value]=p;
 else if(p[0]!==start[0]&&p[1]!==start[1])draft[$('mode').value]=[Math.min(p[0],start[0]),Math.min(p[1],start[1]),Math.max(p[0],start[0]),Math.max(p[1],start[1])];start=null;dirty();draw()};
$('clear').onclick=()=>{if($('mode').value==='point')draft.keypoints[$('point').value]=null;else draft[$('mode').value]=null;dirty();draw()};
$('restore').onclick=()=>{draft=structuredClone(rows.get(current).snapshot);for(const f of ['body','screen']){$(f).value=draft.questions[f];$('answer_'+f).value=draft.answers[f]}dirty();draw()};
for(const f of ['body','screen','answer_body','answer_screen'])$(f).oninput=dirty;
$('save').onclick=()=>{try{
 const reviewer=$('reviewer').value.trim(),decision=$('decision').value;if(!reviewer||!decision)throw Error('请填写实际检查人并明确结论');
 for(const f of ['body','screen']){draft.questions[f]=$(f).value;draft.answers[f]=$('answer_'+f).value}
 if(decision==='confirmed'&&JSON.stringify(draft)!==JSON.stringify(rows.get(current).snapshot))throw Error('有修改时请选择发现错误并已修改');
 if(decision==='invalid'&&!$('notes').value.trim())throw Error('请记录无效原因');
 const old=receipts[current],hadError=old&&old.decision!=='confirmed';
 receipts[current]={pair_id:current,base_snapshot_sha256:rows.get(current).base_snapshot_sha256,
 reviewer_id:reviewer,reviewed_at:new Date().toISOString(),decision:hadError&&decision==='confirmed'?'corrected':decision,snapshot:structuredClone(draft),notes:$('notes').value};
 persist();$('status').textContent='已保存实际检查 '+current+'；需导出后导入验证';const keep=current;listing();if([...$('item').options].some(o=>o.value===keep)){$('item').value=keep;show()}
 }catch(e){alert(e.message)}};
function bundle(){return {parent_manifest_sha256:data.parent_manifest_sha256,plan_sha256:data.plan_sha256,receipts:Object.values(receipts)}}
$('export').onclick=()=>{const b=bundle();if(!b.receipts.length)return alert('尚无实际保存回执');const url=URL.createObjectURL(new Blob([JSON.stringify(b,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='visual-question-receipts.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
$('import').onchange=async e=>{try{const b=JSON.parse(await e.target.files[0].text());if(b.parent_manifest_sha256!==data.parent_manifest_sha256||b.plan_sha256!==data.plan_sha256)throw Error('版本或抽检计划不匹配');
 for(const r of b.receipts){if(!rows.has(r.pair_id)||r.base_snapshot_sha256!==rows.get(r.pair_id).base_snapshot_sha256||!r.reviewer_id||!['confirmed','corrected','invalid'].includes(r.decision))throw Error('回执身份无效')}
 for(const r of b.receipts)receipts[r.pair_id]=r;persist();listing();$('status').textContent='已导入本地回执；尚未正式接收'}catch(e){alert(e.message)}};
function automatic(row){$('automatic').replaceChildren();for(const q of row.questions){const d=document.createElement('details'),s=document.createElement('summary');s.textContent=q.frame+' · 实际工具表示';d.append(s);
 for(const [variant,v] of Object.entries(q.views)){const f=document.createElement('figure'),cap=document.createElement('figcaption'),im=document.createElement('img'),p=document.createElement('pre');cap.textContent=variant+(v.fallback?' · 回退原图':'');im.loading='lazy';im.src=v.image;p.textContent=v.prompt;f.append(cap,im);d.append(f,p)}
 if(!Object.keys(q.views).length)d.append(document.createTextNode('当前无本题版本观察，不复用旧题缓存'));$('automatic').append(d)}}
$('group').onchange=listing;$('filter').onchange=listing;$('item').onchange=show;listing();
</script></html>'''


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',default=str(ROOT))
    build(p.parse_args().parent)
