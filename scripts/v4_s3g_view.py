"""Make a portable HTML comparison from S3g bounds. Usage: BOUNDS_JSON NEW_HTML.

Only embedded aggregates are used. Switch between native and circular scores
and the two parsing rules, with an explicit upper-bound segment for failures.
"""
import json
from pathlib import Path
import sys

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>选项轮换与解析失败 · SpatialFrame</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f6f1;color:#18343c;font:16px/1.65 system-ui,sans-serif}
main{max-width:980px;margin:auto;padding:34px 24px}h1{font-size:clamp(24px,4vw,38px);line-height:1.3;margin:8px 0}
h2{font-size:19px;margin:0 0 7px}p{margin:7px 0 14px}small,label{color:#456069;font-size:14px}
header{border-top:4px solid #165c62;padding:14px 0}header small{font-weight:700;letter-spacing:.08em}
.controls{display:flex;gap:16px;flex-wrap:wrap}label{flex:auto}select{display:block;width:100%;margin-top:4px;
padding:9px;background:white;color:#18343c;border:1px solid #809ba1;border-radius:5px;font:inherit}
section{padding:19px 22px;margin:20px 0;background:#fff;border:1px solid #d6dfdb;border-radius:10px}
.key{display:flex;flex-wrap:wrap;gap:5px 19px;margin:12px 0;color:#38515a;font-size:14px}
i{display:inline-block;height:11px;width:16px;margin-right:5px}.ok{background:#137469}
.unk{background:repeating-linear-gradient(125deg,#ffd39c 0 4px,#b76419 4px 6px)}
i.geom{width:3px;background:#402078}article{padding:10px 0;border-top:1px solid #dee4df}
.line{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:2px 13px}
strong{font-size:26px;color:#12685d}b{font-size:15px;overflow-wrap:anywhere}
span{font-size:14px;font-variant-numeric:tabular-nums}
.bar{margin:9px 0 6px;height:15px;background:#e9efed;position:relative;display:flex}
.geom{width:3px;height:23px;background:#402078;position:absolute;top:-4px;transform:translateX(-50%)}
#why{border-left:4px solid #b76419;padding-left:12px}
@media(max-width:560px){main{padding:17px 12px}section{padding:15px 12px}label{width:100%}.controls{gap:8px}}
</style><main><header><small id="ds"></small>
<h1>有多少失分可能来自答案格式？</h1>
<p>切换评分规则，查看同一批回答的变化。斜纹表示即使让所有无法解析的轮次都答对，最多还能增加的正确题数。它不能计入实测成绩。</p></header>
<div class="controls">
<label>答案解析<select id="mode"><option value="strict">冻结规则</option><option value="displayed">另接受完整选项 · 敏感性分析</option></select></label>
<label>正确条件<select id="metric"><option value="native">原序答对</option><option value="circular">所有轮换均答对</option></select></label>
</div>
<section aria-live="polite"><h2>整体结果</h2><div class="key"><span><i class="ok"></i>专用模型实测</span>
<span><i class="unk"></i>最多可补</span><span><i class="geom"></i>几何原序参照</span></div>
<div id="main"></div><p id="why"></p><small>几何方法不读取选项顺序。竖线只表示它在原题上的正确率。每行横轴均为 0% 至 100%。</small></section>
<section><h2>各题型的正确题数</h2><div id="rows"></div></section>
<section><h2>二选一题的位置变化</h2><p id="pos"></p><small>只看交换前后都能解析的题。区间由同一来源整组重采样 10,000 次得到。未做多重比较校正，仅用于开发诊断。</small></section>
<small>SpatialFrame v4 · S3g · 离线汇总，无需加载图像或模型。未作独立人工终评。</small>
</main><script>
const data=__PAYLOAD__, get=id=>document.getElementById(id);
const names={height_higher:'高度',location_above:'上下位置',location_closer_to_camera:'距相机更近',
location_next_to:'相邻关系',multi_object_closer_to:'多物体距离',multi_object_facing:'多物体朝向',
multi_object_parallel:'平行关系',multi_object_same_direction:'朝向相同',orientation_in_front_of:'前后关系',
orientation_on_the_left:'左右关系',orientation_viewpoint:'观察视角'};
function el(parent,tag,text,cls){
 const a=document.createElement(tag);a.textContent=text;if(cls)a.className=cls;parent.append(a);return a;
}
function draw(parent,title,v,key){
 const r=v[key],n=v.n,pct=k=>(100*k/n).toFixed(2)+'%';
 const a=el(parent,'article',''),line=el(a,'div','','line');
 el(line,title?'b':'strong',title||pct(r.observed));
 el(line,'span','答对 '+r.observed+' / '+n+'　最多可补 '+r.unresolved+'　几何 '+v.geometry);
 const bar=el(a,'div','','bar');
 el(bar,'div','','ok').style.width=pct(r.observed);
 el(bar,'div','','unk').style.width=pct(r.unresolved);
 el(bar,'div','','geom').style.left=pct(v.geometry);
 if(!title)el(a,'small','即使全部补对也只有 '+r.ceiling+' 题，仍有 '+r.certainly_wrong+' 题存在明确错误。');
}
function redraw(){
 const m=get('mode').value,k=get('metric').value,v=data.results.full[m],loss=v.native_to_circular_loss;
 get('ds').textContent=data.dataset+'  /  '+v.n+' 题  /  '+v.groups+' 个来源组';
 get('main').replaceChildren();get('rows').replaceChildren();draw(get('main'),'',v,k);
 get('why').textContent='原序答对、轮换未全对的 '+(v.native.observed-v.circular.observed)+' 题中，'+
 (loss.valid_error||0)+' 题另有可解析的错误，'+(loss.invalid_only||0)+' 题仅因回答无法解析而失分。';
 for(const [label,r] of Object.entries(data.results)){
  if(label.startsWith('subset/'))draw(get('rows'),names[label.slice(7)]||label.slice(7),r[m],k);
 }
 const p=v.positions['2'],d=p?.both_valid_A_minus_B;
 get('pos').textContent=d?'共同作答 '+p.all_valid+' 题。两次都选 A 的有 '+p.always_same_letter[0]+
 ' 题，两次都选 B 的有 '+p.always_same_letter[1]+' 题。正确选项放在 A 相对 B 的准确率差为 '+
 d.net_pp.toFixed(2)+' 个百分点，95% 区间为 ['+d.ci95_pp.map(x=>x.toFixed(2)).join(', ')+']。':'没有可比的二选一题。';
}
for(const id of ['mode','metric'])get(id).onchange=redraw;redraw();
</script></html>"""


def render(source, out):
    data = json.loads(source.read_bytes())
    if not data['posthoc'] or data['evidence_verified'] is not False:
        raise ValueError('development bounds required')
    with out.open('x',encoding='utf-8') as f:
        f.write(PAGE.replace('__PAYLOAD__',json.dumps(data).replace('<',r'\u003c')))


if __name__=='__main__':
    render(*map(Path,sys.argv[1:]))
