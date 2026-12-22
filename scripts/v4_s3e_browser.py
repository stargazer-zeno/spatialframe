"""Export an offline readout viewer. Usage: S3A_RUN PRED_DIR NEW_HTML.

Bind the displayed RGB and rotated variants to the actual CLIP input digests.
Include no photos, gold answers or identity metadata beyond UID prefixes.
"""
from base64 import b64encode
from collections import defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from mirrorframe.canvas_pixels_v4 import VARIANTS,variants,read
from v4_s3_assets import sha
from v4_s3_population import checked
from v4_s3d_verify import verify
from v4_s3e_readout import PINS,PLAN,unpack

PAGE="""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SpatialFrame · 换色后模型改答案了吗？</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:30px 24px;max-width:1040px;background:#f3f5f4;color:#162330;font:16px/1.6 system-ui,sans-serif}
small{letter-spacing:.08em;color:#46605e}h1{font-size:clamp(23px,4.5vw,36px);line-height:1.3;margin:12px 0}
p{margin:7px 0 15px}.bar,section,.controls{display:flex;gap:14px;align-items:center}.bar{flex-wrap:wrap;border-block:1px solid #ccd4d1;padding:14px 0;margin:18px 0}
button,select,input{font:inherit;color:inherit;padding:6px 11px;border:1px solid #aebeba;border-radius:6px;background:white}
button{cursor:pointer}button:hover{background:#e1efeb}button[aria-pressed=true]{background:#185b54;color:white}
input{width:84px}section{align-items:stretch}article{width:50%;padding:16px 20px;background:#fff;border:1px solid #dce4e0;border-radius:10px}
h2{font-size:17px;margin:0 0 10px}img{display:block;width:min(100%,320px);height:auto;aspect-ratio:1;margin:auto;image-rendering:pixelated}
.turn img{transform:rotate(180deg)}.line{display:flex;justify-content:space-between;border-bottom:1px solid #edf1f0;padding:8px 0;gap:6px}
.ok{color:#006658}.miss{color:#a72c0e}.logit{font-variant-numeric:tabular-nums;font-size:14px}
#prompt{font-weight:600}footer{color:#45615f;font-size:14px;margin:16px 0}.controls{gap:6px;flex-wrap:wrap}
@media(max-width:620px){body{padding:16px 10px;font-size:14px}.bar,section{gap:6px}article{padding:9px 8px}.line{display:block}strong{display:block}
button,select,input{padding:6px 8px}.logit{font-size:13px}}
</style>
<small>SPATIALFRAME　 /　 S3e　·　开发诊断</small>
<h1>画布换色后，模型改答案了吗？</h1>
<p>991 组画布中，局部像素规则每组都跟随换色翻转答案。冻结的 CLIP 在每组都保持原选择。两项打分随像素变化，但领先项没有交换。</p>
<div class="bar">
<select aria-label="题型" id="type"><option value="all">全部 991 组</option><option value="one">单点 679 组</option><option value="two">双点 312 组</option></select>
<div class="controls"><button id="prev">上一组</button><input min="1" value="1" type="number" id="index" aria-label="序号"><span id="total"></span><button id="next">下一组</button></div>
<button aria-pressed="false" id="turn">同时旋转 180°</button>
</div>
<p id="prompt"></p>
<section id="view"></section>
<footer><div id="uid"></div>分数为图文匹配的原始 logits，越高越匹配。判定依据是渲染分区，与真实场景的正确答案分开计算。单点题交换黄黑背景，双点题交换红蓝圆点。旋转仅改变显示方向，分数来自实际旋转后重新输入模型的记录。原始图片和评测金标不在本页内。</footer>
<script>
const data=RECORDS;
const get=id=>document.getElementById(id);
let items=data,n=0,turn=false;
function show(i){
 n=(i%items.length+items.length)%items.length;
 const d=items[n],labels=d.two?['红点','蓝点']:['黄色','黑色'];
 get('prompt').textContent=d.two?'哪个点在黄色区域内？':'红点在哪种颜色的区域内？';
 get('uid').textContent='样本编号 '+d.id+'　·　CLIP ViT-B/32　·　仅供开发分析';
 get('index').value=n+1;get('index').max=items.length;get('total').textContent='/ '+items.length;
 get('turn').setAttribute('aria-pressed',String(turn));
 get('view').classList.toggle('turn',turn);
 const row=(a,b,c='')=>'<div class="line"><span>'+a+'</span><strong class="'+c+'">'+b+'</strong></div>';
 get('view').innerHTML=d.png.map((pic,j)=>{
   const [x,y,local]=d.v[2*j+Number(turn)],ans=d.ref^j,clip=x===y?null:Number(x<y);
   const name=j?'换色画布':'原始画布';
   return '<article><h2>'+name+'</h2><img width="320" height="320" alt="'+name+'" src="data:image/png;base64,'+pic+'">'+
   row('分区目标',labels[ans])+row('局部像素',labels[local]||'未决',local===ans?'ok':'miss')+
   row('CLIP 选择',labels[clip]||'未决',clip===ans?'ok':'miss')+
   '<div class="logit">'+row(labels[0]+' 分数',x.toFixed(4))+row(labels[1]+' 分数',y.toFixed(4))+'</div></article>';
 }).join('');
}
get('type').onchange=()=>{const t=get('type').value;items=data.filter(r=>t==='all'||r.two===(t==='two'));show(0)};
get('prev').onclick=()=>show(n-1);get('next').onclick=()=>show(n+1);
get('index').onchange=e=>show(Math.max(1,Math.min(items.length,parseInt(e.target.value)||1))-1);
get('turn').onclick=()=>{turn=!turn;show(n)};
show(0);
</script></html>"""


def export(scope,folder,out):
    receipt=verify(folder,['clip.jsonl','pixels.jsonl','batches.json'])
    p=receipt['protocol']
    if p['parents']!=PINS or p['plan']!=PLAN:
        raise ValueError('plan mismatch')
    src=scope/'reproject'
    parent=json.loads(checked(src/'seal.json',PINS['reproject']))
    traces=json.loads(checked(src/'traces.json',parent['traces']))
    if sha(src/'layouts.zip')!=parent['images']:
        raise ValueError('images')
    results=defaultdict(dict)
    for row in map(json.loads,(folder/'clip.jsonl').read_bytes().splitlines()):
        if row['mode'] in VARIANTS:
            name=row['mode']
            group=results[row['uid']]
            if name in group:
                raise ValueError('duplicate view')
            group[name]=row
    data=[]
    with ZipFile(src/'layouts.zip') as z:
        for uid,rows in sorted(results.items()):
            original=unpack(z.read(uid+'.png'))
            ref=traces[uid]['partition']
            entry=dict(id=uid[:12],two=read(original)['two'],ref=ref,png=[],v=[])
            for j,(mode,pic) in enumerate(zip(VARIANTS,variants(original),strict=True)):
                item=rows[mode]
                if item['source']!=sha256(pic.tobytes()).hexdigest() or item['local']!=read(pic)['answer']:
                    raise ValueError('incorrect view')
                if j%2==0:
                    buf=io.BytesIO()
                    pic.save(buf,format='PNG')
                    entry['png'].append(b64encode(buf.getvalue()).decode())
                entry['v'].append([*item['scores'],item['local']])
            data.append(entry)
    if (len(data)!=991 or sum(d['two'] for d in data)!=312 or
            len({d['id'] for d in data})!=991 or
            any(d['v'][j][2]!=(d['ref']^(j//2)) for d in data for j in range(4)) or
            any((x<y)!=d['two'] or x==y for d in data for x,y,_ in d['v'][:3])):
        raise ValueError('summary no longer matches the inspected run')
    with out.open('x') as f:
        f.write(PAGE.replace('RECORDS',json.dumps(data,separators=(',',':'),allow_nan=False)))
    print(sha(out))


if __name__=='__main__':
    export(*map(Path,sys.argv[1:]))
