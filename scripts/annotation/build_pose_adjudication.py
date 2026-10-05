"""Build an offline, two-case human adjudication form from existing review flags.

Usage: conda run -n spatialframe python scripts/annotation/build_pose_adjudication.py
       --out NEW_DIRECTORY
Inputs: accepted pairs, pose_review_v1 flags and original images. Outputs a
self-contained HTML form and packet manifest; human exports are downloaded to
the browser, never written back to accepted data by this generator.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path

from mirrorframe.io import read_jsonl, safe_image, sha256, write_json
from mirrorframe.paired_diagnostic import DATA, IMAGES


def build(output):
    review = Path('artifacts/pose_review_v1/audit.json')
    audit = json.loads(review.read_text())
    if sha256(DATA) != audit['source_sha256'][str(DATA)]:
        raise ValueError('accepted data differs from review')
    ids = [r['sample_id'] for r in audit['identity_checks'] if r['conflict']]
    if len(ids) != 2:
        raise ValueError('expected the two reviewed conflicts')
    indexed = {r['sample_id']: r for r in read_jsonl(DATA)}
    rows = []
    for sid in ids:
        row = indexed[sid]
        original = safe_image(IMAGES, row['image'])
        rows.append(dict(sample_id=sid, pair_id=row['pair_id'], image=row['image'],
            question=row['question'], original_answer=row['semantic_answer'],
            target_description=row['human_review']['confirmed_fields']['target_description'],
            owner_description=row['human_review']['confirmed_fields']['owner_description'],
            target_box=row['target_box'], owner_box=row['owner_box'], keypoints=row['keypoints'],
            image_sha256=sha256(original),
            image_data='data:image/jpeg;base64,'+base64.b64encode(original.read_bytes()).decode()))
    packet = dict(schema='pose_adjudication_v1', data_sha256=sha256(DATA),
                  review_sha256=sha256(review), rows=rows, evidence_verified=False)
    packet['packet_id'] = hashlib.sha256(json.dumps(packet, sort_keys=True).encode()).hexdigest()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(packet, ensure_ascii=False).replace('<', '\\u003c')
    (output/'index.html').write_text(TEMPLATE.replace('__PAYLOAD__', payload))
    write_json(output/'manifest.json', dict(schema=packet['schema'], packet_id=packet['packet_id'],
        data_sha256=packet['data_sha256'], review_sha256=packet['review_sha256'],
        sample_ids=ids, generator_sha256=sha256(__file__), html_sha256=sha256(output/'index.html'),
        self_contained=True, model_outputs_in_form=False, human_submission_received=False,
        outputs='Browser downloads JSON; original accepted data is never modified.'))


TEMPLATE = r'''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>两例身体侧别人工裁定</title>
<style>
body{font:17px system-ui,"WenQuanYi Micro Hei",sans-serif;margin:24px auto;padding:0 16px;max-width:1100px;color:#172c3c;background:#f4f6f8}
section{background:white;border:1px solid #d7dee5;border-radius:12px;padding:20px;margin:20px 0}
button,input,select,textarea{font:inherit;padding:8px;margin:5px 0;box-sizing:border-box}button{cursor:pointer;border:1px solid #94a4b1;border-radius:6px;background:#eef3f7}
label{display:block;margin:10px 0}textarea{display:block;width:100%;min-height:80px}canvas{width:100%;max-width:800px;height:auto;touch-action:none;border:1px solid #aaa;display:block}
.muted{color:#526575}.conflict{background:#fff3dc;padding:12px;border-left:4px solid #d58d25}.tools{display:flex;flex-wrap:wrap;gap:10px;align-items:center}.tools label{margin:0}#status{white-space:pre-wrap;font-weight:bold}.primary{background:#155c8b;color:white}details{margin:12px 0}input[type=checkbox]{width:20px;height:20px;vertical-align:middle}
</style>
<h1>两例身体侧别人工裁定</h1>
<p>请先辨认目标肢体，再分别确认身体左右、目标描述和关节点。左右指人物自身。原图已内嵌，下载本页后也能离线使用。</p>
<p class="muted">这是原标注的可编辑副本。页面不自动保存到服务器；完成后请导出裁定文件并交回。原图、原标签和实验结果不会被覆盖。无法确定可以如实选择“无法确定”。</p>
<section><label>审核人编号 <input id="reviewer" placeholder="填写你的编号，例如 001" autocomplete="off"></label><p>每例：① 查看原图／框点　② 选择裁定　③ 必要时修改坐标　④ 填理由并确认。</p></section>
<div id="cases"></div>
<section><button class="primary" id="export">导出两例裁定 JSON</button> <button id="summary">生成可复制的裁定摘要</button><p id="status" role="status" aria-live="polite"></p><textarea id="summaryText" hidden readonly aria-label="裁定摘要"></textarea></section>
<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
'use strict';
const packet=JSON.parse(document.getElementById('payload').textContent);
const drafts=packet.rows.map(r=>({sample_id:r.sample_id,body_answer:'',target_decision:'',keypoint_decision:'',
 target_description:r.target_description,target_box:structuredClone(r.target_box),owner_box:structuredClone(r.owner_box),
 keypoints:structuredClone(r.keypoints),notes:'',confirmed:false,confirmed_at:null}));
const images=[],canvases=[];
const el=id=>document.getElementById(id);
const choices=(items)=>'<option value="">请选择</option>'+items.map(([v,t])=>`<option value="${v}">${t}</option>`).join('');
packet.rows.forEach((r,i)=>{
 const s=document.createElement('section');s.id='case_'+i;
 s.innerHTML=`<h2>${i+1}. <span class="title"></span></h2><p class="question"></p><p class="conflict">现有身体答案：left（左）。目标框中命名为 right_ankle（右踝）的点，与该答案不一致。请判断是答案、点身份／位置，还是目标所指有误。</p>
 <div class="tools"><label><input type="checkbox" id="overlay_${i}" checked> 显示框点（取消即看原图）</label><label>编辑 <select id="mode_${i}"><option value="view">仅查看</option><option value="target_box">拖动画目标框</option><option value="owner_box">拖动画人物框</option><option value="point">点击标关节点</option></select></label><label>关节点 <select id="point_${i}"></select></label><button type="button" id="clear_${i}">清除所选关节点</button><button type="button" id="reset_${i}">恢复此例原坐标</button></div>
 <p class="muted">红框＝目标，蓝框＝人物；L-是身体左侧、R-是身体右侧。修改点时先选择对应关节，再点击图像。橙色线段仅连接同侧髋—膝—踝。</p>
 <canvas id="canvas_${i}" aria-label="病例${i+1}原图与可编辑框点"></canvas>
 <details><summary>查看原始坐标与样本编号</summary><pre class="original"></pre></details>
 <label>身体侧别裁定 <select id="body_${i}">${choices([['left','左侧 left'],['right','右侧 right'],['unknown','无法确定']])}</select></label>
 <label>目标框／人物框／目标描述 <select id="target_${i}">${choices([['keep','原目标及人物正确，保持'],['edited','已在图中或下方修正'],['unresolved','需要修改，但暂不能准确确定']])}</select></label>
 <label>目标描述 <input id="description_${i}" style="width:100%"></label>
 <label>关节点裁定 <select id="keypoints_${i}">${choices([['keep','原关节点身份与位置正确，保持'],['edited','已在图中修正／清除'],['unresolved','关节点有疑问，暂不能准确修正']])}</select></label>
 <label>裁定理由（必填，请说明冲突如何处理）<textarea id="notes_${i}"></textarea></label>
 <label><input type="checkbox" id="confirmed_${i}"> 我已核查本例，确认上述裁定；不确定处已明确标出。</label>`;
 s.querySelector('.title').textContent=r.owner_description;
 s.querySelector('.question').textContent=r.question;
 s.querySelector('.original').textContent=JSON.stringify({sample_id:r.sample_id,target_box:r.target_box,owner_box:r.owner_box,keypoints:r.keypoints},null,2);
 el('cases').appendChild(s);el('description_'+i).value=r.target_description;
 for(const name of Object.keys(r.keypoints)){let op=document.createElement('option');op.value=name;op.textContent=name.replace('left_','左 ').replace('right_','右 ').replace('shoulder','肩').replace('elbow','肘').replace('wrist','腕').replace('hip','髋').replace('knee','膝').replace('ankle','踝');el('point_'+i).appendChild(op)}
 el('point_'+i).value='right_ankle';
 for(const [id,key] of [['body','body_answer'],['target','target_decision'],['keypoints','keypoint_decision'],['description','target_description'],['notes','notes']])
  el(id+'_'+i).addEventListener('input',e=>{drafts[i][key]=e.target.value;invalidate(i)});
 el('confirmed_'+i).onchange=e=>{drafts[i].confirmed=e.target.checked;drafts[i].confirmed_at=e.target.checked?new Date().toISOString():null};
 el('overlay_'+i).onchange=()=>draw(i);
 el('clear_'+i).onclick=()=>{drafts[i].keypoints[el('point_'+i).value]=null;el('keypoints_'+i).value=drafts[i].keypoint_decision='edited';invalidate(i);draw(i)};
 el('reset_'+i).onclick=()=>{for(const k of ['target_box','owner_box','keypoints'])drafts[i][k]=structuredClone(r[k]);el('description_'+i).value=drafts[i].target_description=r.target_description;el('target_'+i).value=drafts[i].target_decision='';el('keypoints_'+i).value=drafts[i].keypoint_decision='';invalidate(i);draw(i)};
 const canvas=el('canvas_'+i);canvases[i]=canvas;const im=new Image();images[i]=im;im.onload=()=>{canvas.width=im.naturalWidth;canvas.height=im.naturalHeight;draw(i)};im.src=r.image_data;
 let start=null;
 const position=e=>{const b=canvas.getBoundingClientRect();return [Math.max(0,Math.min(canvas.width,(e.clientX-b.left)*canvas.width/b.width)),Math.max(0,Math.min(canvas.height,(e.clientY-b.top)*canvas.height/b.height))].map(x=>Math.round(x*100)/100)};
 canvas.onpointerdown=e=>{const mode=el('mode_'+i).value;if(mode==='view')return;canvas.setPointerCapture(e.pointerId);start=position(e);if(mode==='point'){drafts[i].keypoints[el('point_'+i).value]=start;el('keypoints_'+i).value=drafts[i].keypoint_decision='edited';start=null;invalidate(i);draw(i)}};
 canvas.onpointerup=e=>{if(!start)return;const mode=el('mode_'+i).value,p=position(e);if(['target_box','owner_box'].includes(mode)&&Math.abs(p[0]-start[0])>=1&&Math.abs(p[1]-start[1])>=1){drafts[i][mode]=[Math.min(p[0],start[0]),Math.min(p[1],start[1]),Math.max(p[0],start[0]),Math.max(p[1],start[1])];el('target_'+i).value=drafts[i].target_decision='edited';invalidate(i);draw(i)}start=null};
 canvas.onpointercancel=()=>{start=null};
});
function invalidate(i){drafts[i].confirmed=false;drafts[i].confirmed_at=null;el('confirmed_'+i).checked=false;el('status').textContent='有未导出的改动；请完成确认后导出。';el('summaryText').hidden=true}
function draw(i){const c=canvases[i],ctx=c.getContext('2d'),d=drafts[i];ctx.clearRect(0,0,c.width,c.height);ctx.drawImage(images[i],0,0);if(!el('overlay_'+i).checked)return;
 ctx.lineWidth=Math.max(1,c.width/300);for(const [key,color] of [['owner_box','#1982fa'],['target_box','#ef3030']]){let [a,b,x,y]=d[key];ctx.strokeStyle=color;ctx.strokeRect(a,b,x-a,y-b)}
 ctx.strokeStyle='#ffc04c';for(const side of ['left','right'])for(const [a,b] of [['hip','knee'],['knee','ankle']]){let x=d.keypoints[side+'_'+a],y=d.keypoints[side+'_'+b];if(x&&y){ctx.beginPath();ctx.moveTo(...x);ctx.lineTo(...y);ctx.stroke()}}
 ctx.font=`${Math.max(9,c.width/55)}px sans-serif`;for(const [k,p] of Object.entries(d.keypoints)){if(!p)continue;ctx.fillStyle=k.startsWith('left')?'#ffea00':'#53ffb1';ctx.beginPath();ctx.arc(...p,Math.max(2,c.width/180),0,2*Math.PI);ctx.fill();const label=k.replace('left_','L-').replace('right_','R-');ctx.strokeStyle='black';ctx.lineWidth=2;ctx.strokeText(label,p[0]+4,p[1]-4);ctx.fillStyle='white';ctx.fillText(label,p[0]+4,p[1]-4)}}
function submission(){
 const reviewer=el('reviewer').value.trim();if(!reviewer)throw Error('请填写审核人编号。');
 const rows=drafts.map((d,i)=>{const original=packet.rows[i],same=k=>JSON.stringify(d[k])===JSON.stringify(original[k]);
  if(!d.body_answer||!d.target_decision||!d.keypoint_decision||!d.notes.trim()||!d.target_description.trim()||!d.confirmed)throw Error(`第${i+1}例尚未填写完整并确认。`);
  const targetChanged=!same('target_box')||!same('owner_box')||!same('target_description'),pointsChanged=!same('keypoints');
  if((d.target_decision==='keep'&&targetChanged)||(d.target_decision==='edited'&&!targetChanged))throw Error(`第${i+1}例目标裁定与实际改动不一致。`);
  if((d.keypoint_decision==='keep'&&pointsChanged)||(d.keypoint_decision==='edited'&&!pointsChanged))throw Error(`第${i+1}例关节点裁定与实际改动不一致。`);
  const box=d.target_box,inside=Object.entries(d.keypoints).filter(([k,p])=>k.endsWith('_ankle')&&p&&p[0]>=box[0]&&p[0]<=box[2]&&p[1]>=box[1]&&p[1]<=box[3]);
  const conflict=inside.length===1&&d.body_answer!=='unknown'&&!inside[0][0].startsWith(d.body_answer+'_');
  const unresolved=d.body_answer==='unknown'||d.target_decision==='unresolved'||d.keypoint_decision==='unresolved'||conflict;
  return {...structuredClone(d),pair_id:original.pair_id,original_answer:original.original_answer,original_image_sha256:original.image_sha256,
   status:unresolved?'needs_followup':'adjudicated',endpoint_conflict_remaining:conflict,evidence_verified:false};
 });
 return {schema:'pose_adjudication_submission_v1',packet_id:packet.packet_id,source_data_sha256:packet.data_sha256,source_review_sha256:packet.review_sha256,
  reviewer_id:reviewer,exported_at:new Date().toISOString(),review_kind:'human_adjudication_of_assisted_labels',evidence_verified:false,decisions:rows};
}
el('export').onclick=()=>{try{const data=submission(),blob=new Blob([JSON.stringify(data,null,2)+'\n'],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='pose_adjudication_'+new Date().toISOString().replace(/[:.]/g,'-')+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);const pending=data.decisions.filter(d=>d.status==='needs_followup').length;el('status').textContent=`已导出2例裁定，${pending}例仍需跟进。请把下载的JSON文件交回；当前页面没有向服务器提交。`}catch(e){el('status').textContent=e.message}};
el('summary').onclick=()=>{try{const data=submission();el('summaryText').value=JSON.stringify(data,null,2);el('summaryText').hidden=false;el('summaryText').select();el('status').textContent='可复制下方完整裁定，粘贴回对话。'}catch(e){el('status').textContent=e.message}};
window.addEventListener('beforeunload',e=>{if(drafts.some(d=>d.body_answer||d.notes)){e.preventDefault();e.returnValue=''}});
</script></html>'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
