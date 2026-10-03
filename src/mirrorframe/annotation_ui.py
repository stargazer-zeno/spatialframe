import html
import json
import os
from pathlib import Path

from .io import read_jsonl, safe_image


def build_ui(packet, images, output):
    rows = read_jsonl(packet)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for row in rows:
        if any(k in row for k in ("answer", "options", "semantic_answer")):
            raise ValueError("annotation packet contains gold/options")
    views = {r["sample_id"]: os.path.relpath(safe_image(images, r["image"]), output.resolve()) for r in rows}
    payload = json.dumps({"rows": rows, "views": views}, ensure_ascii=False).replace("<", "\\u003c")
    document = TEMPLATE.replace("__PAYLOAD__", payload)
    (output / "index.html").write_text(document, encoding="utf-8")
    return {"ui": str(output / "index.html"), "samples": len(rows), "gold_visible": False}


TEMPLATE = r'''<!doctype html><html lang="zh"><meta charset="utf-8">
<title>MirrorFrame 独立标注</title><style>
body{font:16px system-ui;margin:24px;max-width:1150px;background:#f5f7fb;color:#1c2938}
section{background:white;padding:18px;border-radius:10px;margin:12px 0}button,input,select,textarea{font:inherit;margin:5px;padding:7px}
canvas{max-width:100%;border:1px solid #cad3df;touch-action:none}textarea{width:95%;height:90px}
.note{color:#526171}label{display:inline-block}button{cursor:pointer}#status{color:#1e647a}
</style><h1>身体侧别 · 独立盲标注</h1>
<p class="note">先阅读 docs/annotation_protocol.md。此页面不显示旧答案。请使用独立标注者编号；数据保存在当前浏览器，并通过导出文件提交。左右均指主体自身。</p>
<section><label>标注者编号 <input id="who" placeholder="例如 rater_a"></label><button id="load">载入该标注者进度</button>
<button id="export">导出 JSONL</button><label>导入进度 <input type="file" id="import" accept=".jsonl"></label><p id="status"></p></section>
<section><button id="prev">上一张</button><span id="counter"></span><button id="next">下一张</button><p id="question"></p>
<label>操作 <select id="mode"><option value="target_box">画目标框</option><option value="owner_box">画所属主体框</option><option value="point">标关节点</option></select></label>
<select id="point"><option>left_shoulder</option><option>right_shoulder</option><option>left_elbow</option><option>right_elbow</option><option>left_wrist</option><option>right_wrist</option><option>left_hip</option><option>right_hip</option><option>left_knee</option><option>right_knee</option><option>left_ankle</option><option>right_ankle</option></select>
<button id="clear">清除当前框或关节点</button><br><canvas id="canvas"></canvas></section>
<section><label>可判定 <select id="answerable"><option value="">未标注</option><option value="true">是</option><option value="false">否</option></select></label>
<label>身体身份 <select id="identity"><option value="">未标注</option><option>left</option><option>right</option><option>unknown</option></select></label>
<label>可见性 <select id="visibility"><option value="">未标注</option><option>visible</option><option>partial</option><option>occluded</option><option>uncertain</option></select></label><br>
<label>目标描述 <input id="target_description" size="45"></label><label>主体描述 <input id="owner_description" size="45"></label><br>
<label>困难标签（逗号分隔）<input id="difficulty_tags" size="65" placeholder="crossed, side_back, multi_subject, small, occlusion"></label>
<p>备注／不可判定原因</p><textarea id="notes"></textarea>
<details><summary>坐标记录（原图像素）</summary><pre id="coords"></pre></details>
<button id="save">保存该题并标为已提交</button></section>
<script>
const data=__PAYLOAD__;let rows=structuredClone(data.rows),pos=0,annotator='',start=null;const $=id=>document.getElementById(id),canvas=$('canvas'),ctx=canvas.getContext('2d'),pic=new Image();
function key(){return 'mirrorframe_v1_'+annotator+'_'+rows[0].sample_id}
function persist(){if(annotator)localStorage.setItem(key(),JSON.stringify({rows,pos}))}
function fields(){let r=rows[pos];for(let f of ['identity','visibility','target_description','owner_description','notes'])r[f]=$(f).value||null;r.answerable=$('answerable').value===''?null:$('answerable').value==='true';r.difficulty_tags=$('difficulty_tags').value.split(',').map(x=>x.trim()).filter(Boolean);if(annotator)r.annotator_id=annotator;}
function show(){let r=rows[pos];$('counter').textContent=`${pos+1} / ${rows.length} · ${r.status}`;$('question').textContent=r.question;for(let f of ['identity','visibility','target_description','owner_description','notes'])$(f).value=r[f]||'';$('answerable').value=r.answerable===null?'':String(r.answerable);$('difficulty_tags').value=r.difficulty_tags.join(', ');pic.src=data.views[r.sample_id];}
pic.onload=()=>{let scale=Math.min(1,1000/pic.naturalWidth,600/pic.naturalHeight);canvas.width=Math.round(pic.naturalWidth*scale);canvas.height=Math.round(pic.naturalHeight*scale);draw()};
function draw(){ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(pic,0,0,canvas.width,canvas.height);let r=rows[pos],sx=canvas.width/r.image_width,sy=canvas.height/r.image_height;for(let [field,color] of [['target_box','#ed4d4d'],['owner_box','#2580df']]){let b=r[field];if(b){ctx.strokeStyle=color;ctx.lineWidth=2;ctx.strokeRect(b[0]*sx,b[1]*sy,(b[2]-b[0])*sx,(b[3]-b[1])*sy)}}ctx.fillStyle='#048452';for(let [name,p] of Object.entries(r.keypoints)){if(p){ctx.beginPath();ctx.arc(p[0]*sx,p[1]*sy,4,0,Math.PI*2);ctx.fill();ctx.fillText(name,p[0]*sx+5,p[1]*sy)}}$('coords').textContent=JSON.stringify({target_box:r.target_box,owner_box:r.owner_box,keypoints:r.keypoints},null,2)}
function xy(e){let b=canvas.getBoundingClientRect(),r=rows[pos];return [Math.max(0,Math.min(r.image_width,Math.round((e.clientX-b.left)/b.width*r.image_width))),Math.max(0,Math.min(r.image_height,Math.round((e.clientY-b.top)/b.height*r.image_height)))]}
canvas.onpointerdown=e=>{start=xy(e);canvas.setPointerCapture(e.pointerId)};canvas.onpointerup=e=>{if(!start)return;let p=xy(e),r=rows[pos];if($('mode').value==='point')r.keypoints[$('point').value]=p;else if(Math.abs(start[0]-p[0])>0&&Math.abs(start[1]-p[1])>0)r[$('mode').value]=[Math.min(start[0],p[0]),Math.min(start[1],p[1]),Math.max(start[0],p[0]),Math.max(start[1],p[1])];r.status='pending';start=null;draw();persist()};
$('clear').onclick=()=>{let r=rows[pos];if($('mode').value==='point')r.keypoints[$('point').value]=null;else r[$('mode').value]=null;r.status='pending';draw();persist()};
$('load').onclick=()=>{let id=$('who').value.trim();if(!id)return alert('请填写标注者编号');annotator=id;let saved=localStorage.getItem(key());rows=structuredClone(data.rows);pos=0;if(saved){let x=JSON.parse(saved);rows=x.rows;pos=x.pos}$('status').textContent='当前标注者：'+annotator;show()};
$('save').onclick=()=>{if(!annotator)return alert('先载入标注者');fields();let r=rows[pos];if(r.answerable===null||!r.visibility)return alert('填写可判定和可见性');if(r.answerable&&(!r.target_box||!r.owner_box||!['left','right'].includes(r.identity)||!r.target_description||!r.owner_description))return alert('补齐目标框、主体框、身体侧别和描述');if(!r.answerable&&!r.notes)return alert('填写不可判定原因');r.status='submitted';persist();show();$('status').textContent='已保存 '+r.sample_id};
function move(delta){fields();pos=Math.max(0,Math.min(rows.length-1,pos+delta));persist();show()}$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);
$('export').onclick=()=>{if(!annotator)return alert('先载入标注者');fields();persist();let blob=new Blob([rows.map(r=>JSON.stringify(r)).join('\n')+'\n'],{type:'application/x-ndjson'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=annotator+'.jsonl';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
$('import').onchange=async e=>{try{if(!annotator)throw Error('先载入标注者');let imported=(await e.target.files[0].text()).trim().split('\n').map(JSON.parse);if(imported.length!==data.rows.length||imported.some((r,i)=>r.sample_id!==data.rows[i].sample_id||(r.annotator_id&&r.annotator_id!==annotator)))throw Error('样本或标注者不匹配');rows=imported;pos=0;persist();show()}catch(e){alert(e.message)}};
for(let id of ['answerable','identity','visibility','target_description','owner_description','difficulty_tags','notes'])$(id).oninput=()=>{rows[pos].status='pending';fields();persist()};
show();
</script></html>'''
