"""Build offline blind-review pages or import responses for v4 language contrasts.

Usage: CACHE RUN SPLIT OUTPUT [RESPONSE.json ...]. First run asks one item per
group. Subsequent runs compute pending/expanded checks and never alter labels.
Use actual independent human responses only. Store all forms outside Git.
"""
import base64
from pathlib import Path
import sys
from v4_s1_history import digest
from v4_s1_packet import read,save,dumps

HTML="""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SpatialFrame · 人工盲审</title><style>
body{margin:auto;max-width:875px;font:16px/1.5 system-ui;background:#f2f4f6;color:#182c36;padding:15px}
header,nav,footer{display:flex;gap:10px;flex-wrap:wrap;align-items:center;justify-content:space-between}
section{background:white;padding:20px;border-radius:15px;margin:15px 0}
img{display:block;max-width:100%;height:43vh;object-fit:contain;margin:auto}
h2{font-size:21px}button,select,input{font:inherit;border:1px solid #b1c1c8;border-radius:7px;padding:8px 13px;background:white}
button{cursor:pointer}button[aria-pressed=true],#export{background:#075e56;color:white}
button:disabled{opacity:.55}aside,small{color:#456070;font-size:14px}a{color:#096b67}
#choices{display:flex;gap:8px;flex-wrap:wrap}input{width:94%}
</style><header><strong>SpatialFrame · 参考系人工盲审</strong><span id="status"></span></header>
<aside>每题独立判断。身体左右按人物自身，画面左右按图像竖直中线。无法确定主体、关键点或题意时选「无法判定」，不要猜。作答后点下一题，可返回修订。关闭前请导出，刷新会清空当前记录。</aside>
<section><img id="photo" alt="待审核原图"><small><a target="_blank" rel="noreferrer" id="source">原图来源</a> · COCO 2017 · <a href="https://creativecommons.org/licenses/by/2.0/" target="_blank" rel="noreferrer">CC BY 2.0</a></small>
<h2 id="question" lang="en"></h2><div id="choices"></div>
<p><input id="note" placeholder="可选备注，如人物不唯一、关键点遮挡、图片异常"></p>
<nav><button id="prev">上一题</button><select id="goto"></select><button id="next">下一题</button></nav></section>
<footer><small>仅在本机处理。请把导出的 JSON 交给项目负责人。</small><button id="export">导出已审记录</button></footer>
<script>
const data=PAYLOAD, rows=data.items, byId=id=>document.getElementById(id), answers={};
let i=0;
rows.forEach((r,j)=>byId('goto').add(new Option(String(j+1),j)));
function paint(){
const r=rows[i];byId('status').textContent='第 '+(i+1)+' / '+rows.length+' 题 · 已审 '+Object.keys(answers).length;
byId('photo').src=r.image;byId('question').textContent=r.question;byId('source').href=r.source;
byId('prev').disabled=i===0;byId('next').disabled=i===rows.length-1;byId('goto').value=i;
byId('note').value=answers[r.id]?.note||'';
byId('choices').replaceChildren();
for(const [k,t] of [['left','Left · 左'],['right','Right · 右'],['uncertain','无法判定'],['invalid','无效题目']]){
 const b=document.createElement('button');b.textContent=t;b.setAttribute('aria-pressed',answers[r.id]?.choice===k);
 b.onclick=()=>{answers[r.id]={choice:k,note:byId('note').value};paint()};byId('choices').appendChild(b);
}}
byId('note').oninput=()=>{if(answers[rows[i].id])answers[rows[i].id].note=byId('note').value};
byId('goto').onchange=e=>{i=Number(e.target.value);paint()};
byId('prev').onclick=()=>{i--;paint()};byId('next').onclick=()=>{i++;paint()};
byId('export').onclick=()=>{const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([JSON.stringify({seal:data.seal,split:data.split,answers})],{type:'application/json'}));
a.download=data.split+'-review.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1500)};
paint();
</script></html>"""


def pending(groups,answers,labels):
    todo=[]
    expanded=[]
    issues=[]
    passed=[]
    for j,group in enumerate(groups):
        ids=group['group']
        checked=[k for k in ids if k in answers]
        wrong=[k for k in checked if answers[k]['choice']!=labels[k]]
        if wrong:
            expanded.append(j)
            issues.extend(wrong)
            todo.extend(k for k in ids if k not in answers)
        elif group['sample'] not in answers:
            todo.append(group['sample'])
        else:
            passed.append(j)
    return dict(reviewed=len(answers),checked_ids=sorted(answers),sample_passed_groups=passed,
                pending=todo,expanded=expanded,unresolved=issues,evidence_verified=False)


def merge_responses(groups,labels,seal,split,packets):
    # Import rounds in chronological order. Never accept checks outside the issued batch.
    answers={}
    for packet in packets:
        if packet['seal']!=seal or packet['split']!=split:
            raise ValueError('wrong batch')
        allowed=set(pending(groups,answers,labels)['pending'])
        for uid,entry in packet['answers'].items():
            if uid in answers:
                if answers[uid]!=entry:
                    raise ValueError('inconsistent responses')
                continue
            if uid not in allowed or entry['choice'] not in ('left','right','invalid','uncertain'):
                raise ValueError('unknown response')
            answers[uid]=entry
    return pending(groups,answers,labels)


def form(cache,run,split,dest,*responses):
    if split not in ('dev','reserved'):
        raise ValueError('bad split')
    cohort=run/'cohort'
    manifest=cohort/'manifest.json'
    seal=digest(manifest.read_bytes())
    def load(name):
        p=cohort/name
        if digest(p.read_bytes())!=read(manifest)['files'][name]:
            raise ValueError('unsealed '+name)
        return read(p)
    groups=load(split+'.review.json')
    sources=load('sources.json')
    pub={r['id']:r for r in load(split+'.public.json')}
    labels={}
    if responses:
        labels={r['id']:('left','right')[r['answer']] for r in load(split+'.private.json')}
    status=merge_responses(groups,labels,seal,split,map(read,responses))
    dest.mkdir(parents=True,exist_ok=False)
    save(dest/'status.json',status)
    if not status['pending']:
        return
    items=[]
    for uid in status['pending']:
        row=pub[uid]
        sha=row['image_sha256']
        r=sources[sha]
        image=(cache/'images'/f"{r['coco']}.jpg").read_bytes()
        if digest(image)!=sha or r['license_id']!=4:
            raise ValueError('asset changed')
        items.append(dict(id=uid,question=row['question'],source=f"https://www.flickr.com/photo.gne?id={r['flickr']}",
                          image='data:image/jpeg;base64,'+base64.b64encode(image).decode()))
    payload=dumps(dict(items=items,seal=seal,split=split)).replace('</','<\\/')
    (dest/(split+'.html')).write_text(HTML.replace('PAYLOAD',payload))


if __name__=='__main__':
    form(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]),*map(Path,sys.argv[5:]))
