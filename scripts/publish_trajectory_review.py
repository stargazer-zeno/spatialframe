"""Publish both-stage navigation and the completed trajectory dev comparison.

Usage: conda run -n spatialframe python scripts/publish_trajectory_review.py
--out NEW_DIRECTORY. Requires all three audited dev packages. Outputs read-only
HTML, lazy image links and click-loaded raw details, reducing unnecessary traffic.
No synthetic preview, annotation edits or new evidence are published.
"""
import argparse
import html
import json
from pathlib import Path
from mirrorframe.io import read_jsonl,sha256,write_json
from mirrorframe.trajectory_evaluation import ROOT,VARIANTS,GROUPS,verify,parsed_record
from mirrorframe.input_search import gold_rows


def publish(output):
    _,items,tools=verify();gold={r['sample_id']:r for r in gold_rows('dev')}
    records={};reports={};selections={};evidence={}
    for variant in VARIANTS:
        folder=ROOT/('results_'+variant+'_dev')
        audit=json.loads((folder/'audit.json').read_text());checked=json.loads((folder/'verification.json').read_text())
        if audit['status']!='passed' or audit['metrics_sha256']!=sha256(folder/'metrics.json'):
            raise ValueError('audited metrics changed')
        if audit['raw_sha256']!=checked['raw_sha256']:raise ValueError('raw audit mismatch')
        report=json.loads((folder/'metrics.json').read_text());reports[variant]=report
        selection=json.loads((ROOT/('selection_'+variant+'.json')).read_text())
        if report['fixed_selection']!=selection:raise ValueError('selection changed')
        selections[variant]=selection['fixed_winner'];records[variant]={}
        for group in GROUPS:
            file=folder/(group+'.jsonl')
            if sha256(file)!=checked['raw_sha256'][group]:raise ValueError('audited raw changed')
            rows=read_jsonl(file)
            if len(rows)!=len(gold) or {r['sample_id'] for r in rows}!=set(gold):raise ValueError('dev coverage')
            for row in rows:parsed_record(row)
            records[variant][group]={row['sample_id']:row for row in rows}
        evidence[variant]=dict(metrics_sha256=audit['metrics_sha256'],raw_sha256=checked['raw_sha256'],
            selection_sha256=sha256(ROOT/('selection_'+variant+'.json')))
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    (output/'images').mkdir();(output/'details').mkdir()
    esc=lambda value:html.escape(str(value));images={};details={}
    labels=dict(initial='训练前',policy='轨迹 SFT',control='追加 SFT 对照')
    page=['<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>工具轨迹与动态策略结果核验</title>',
        '<style>body{font-family:sans-serif;max-width:1450px;margin:auto;padding:16px;color:#20242a}nav,header{background:#f3f5f7;padding:12px}article{border-top:2px solid #bbb;padding:18px 0}table{border-collapse:collapse;width:100%;margin:12px 0}th,td{border:1px solid #ccc;padding:6px;text-align:left}figure{display:inline-block;vertical-align:top;margin:8px}img{max-width:420px;max-height:500px;width:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}select,input,button{padding:6px;margin:5px}.ok{color:#126b32}.bad{color:#a82f23}[hidden]{display:none!important}.scroll{overflow-x:auto}</style>',
        '<h1>真实工具轨迹与动态策略：只读结果核验</h1>',
        '<nav><a href="../input-search/index.html">第一阶段：输入提示与退化核查</a> · <a href="../sft/index.html">前序辅助 SFT</a></nav>',
        '<p>原80对与新增20对开发题，同语料、机器辅助人工审核来源，非独立 final。这里展示已完成的三个检查点；状态预测不用于修正答案，也不等于工具定位正确。图片按需加载，原始输出仅展开时加载。</p>',
        '<p>C0：原图无工具；ST：原固定叠图／状态提示；FIXED：原图＋实际工具观察的固定流程；DYNAMIC：模型先决定直接回答或调用一次工具。每题总生成上限256 tokens。固定流程的选择只用53对备用训练样本。工具时间是实际历史调用成本，含失败；与回答时间相加不代表在线实测延迟。追加SFT对照匹配优化步数，不声称实际计算量完全相同。</p>',
        '<div class="scroll"><table id="summary"><tr><th>检查点</th><th>条件</th><th>总正确/200</th><th>原dev/160</th><th>新增dev/40</th><th>配对/100</th><th>body左召回</th><th>body右召回</th><th>工具底层调用</th></tr>']
    for variant in VARIANTS:
        report=reports[variant]
        for group in GROUPS:
            total=report['all']['groups'][group];left=report['all']['classes'][group]['body']['recall']['left'];right=report['all']['classes'][group]['body']['recall']['right']
            values=[labels[variant],group+('（校准选定固定）' if group==selections[variant] else ''),round(total['accuracy']*200),
                round(report['dev_old']['groups'][group]['accuracy']*160),round(report['dev_new']['groups'][group]['accuracy']*40),
                round(total['pair_accuracy']*100),f'{left:.1%}',f'{right:.1%}',total['pipeline_cost']['backend_calls']]
            page.append('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in values)+'</tr>')
    page.append('</table></div><header><label>检查点<select id="variant"><option value="policy">轨迹 SFT</option><option value="initial">训练前</option><option value="control">追加 SFT 对照</option></select></label><label>动态策略比较对象<select id="baseline"><option value="C0">同检查点原图 C0</option><option value="Fixed">校准选定固定流程</option></select></label><label>筛选<select id="filter"><option value="all">全部</option><option value="dev_old">原dev</option><option value="dev_new">新增dev</option><option value="body">身体左右</option><option value="screen">画面左右</option><option value="improved">改善</option><option value="harmed">退化</option><option value="called">动态策略调用了工具</option></select></label><label><input id="showall" type="checkbox">显示全部检查点回答</label><span id="count"></span></header>')
    counts={variant:dict(C0=CounterDict(),Fixed=CounterDict()) for variant in VARIANTS}
    for sid,truth in sorted(gold.items()):
        attributes=[]
        for variant in VARIANTS:
            after=records[variant]['DYNAMIC'][sid]['semantic_answer']==truth['semantic_answer']
            for name,baseline in [('C0','C0'),('Fixed',selections[variant])]:
                before=records[variant][baseline][sid]['semantic_answer']==truth['semantic_answer']
                change='improved' if after and not before else 'harmed' if before and not after else 'same'
                counts[variant][name][change]+=1;attributes.append(f'data-{variant}-{name.lower()}="{change}"')
            attributes.append(f'data-{variant}-called="{int(records[variant]["DYNAMIC"][sid]["tool_invocations"])}"')
        item=items[sid];tool=tools[sid]
        page.append(f'<article data-frame="{esc(truth["frame"])}" data-split="{esc(item["split"])}" '+ ' '.join(attributes)+f'><h2>{esc(sid)}</h2><p>{esc(truth["question"])} · {esc(item["split"])}</p><p>审核答案：{esc(truth["semantic_answer"])}；真实工具可用性：{esc(tool["status"])}</p>')
        views=[('原图',item['image'])]
        if tool['status']=='ok':views.append(('实际工具叠图（只在调用工具的条件中提供）',tool['view_path']))
        for label,path in views:
            source=Path(path).resolve();digest=sha256(source);name=digest+source.suffix
            if name not in images:
                (output/'images'/name).symlink_to(source);images[name]=dict(source=str(source),sha256=digest)
            page.append('<figure><figcaption>'+esc(label)+'</figcaption><img loading="lazy" src="images/'+esc(name)+'"></figure>')
        page.append('<div class="scroll"><table><tr><th>检查点</th><th>条件</th><th>答案</th><th>工具调用/底层次数</th><th>生成tokens</th><th>原始输出与输入</th></tr>')
        for variant in VARIANTS:
            for group in GROUPS:
                row=records[variant][group][sid];correct=row['semantic_answer']==truth['semantic_answer']
                name=f'{sid}_{variant}_{group}.json';path=output/'details'/name
                # Details are loaded on user expansion; preserve raw strings exactly.
                value=dict(checkpoint=variant,group=group,semantic_answer=row['semantic_answer'],reason=row['reason'],
                    action=row['action'],tool_status=row['tool_status'],backend_calls=row['tool_calls'],generated_tokens=row['generated_tokens'],
                    answer_seconds=row['answer_seconds'],recorded_tool_seconds=row['tool_seconds'],turns=row['turns'])
                write_json(path,value);details[name]=sha256(path)
                page.append(f'<tr data-variant="{variant}"><td>{esc(labels[variant])}</td><td>{esc(group)}</td><td class="'+('ok' if correct else 'bad')+'">'+esc(row['semantic_answer'] if row['semantic_answer'] is not None else '格式失败')+(' ✓' if correct else ' ✗')+'</td><td>'+esc(str(row['tool_invocations'])+'/'+str(row['tool_calls']))+'</td><td>'+esc(row['generated_tokens'])+'</td><td><details data-src="details/'+esc(name)+'"><summary>展开原始记录</summary><pre>展开后加载</pre></details></td></tr>')
        page.append('</table></div></article>')
    page.append('''<script>
function filterCards(){const v=document.getElementById('variant').value,b=document.getElementById('baseline').value,f=document.getElementById('filter').value,all=document.getElementById('showall').checked;let n=0;document.querySelectorAll('article').forEach(a=>{const show=f==='all'||a.dataset.frame===f||a.dataset.split===f||a.dataset[v+b]===f||(f==='called'&&a.dataset[v+'Called']==='1');a.hidden=!show;if(show)n++;a.querySelectorAll('tr[data-variant]').forEach(r=>r.hidden=!all&&r.dataset.variant!==v);});document.getElementById('count').textContent=n+'题';}
document.querySelectorAll('header select,header input').forEach(e=>e.addEventListener('change',filterCards));
document.querySelectorAll('details[data-src]').forEach(d=>d.addEventListener('toggle',async()=>{if(!d.open||d.dataset.loaded)return;d.dataset.loaded='loading';try{const r=await fetch(d.dataset.src);if(!r.ok)throw Error('HTTP '+r.status);const value=await r.json();d.querySelector('pre').textContent=JSON.stringify(value,null,2);d.dataset.loaded='yes';}catch(e){d.querySelector('pre').textContent='加载失败，可收起后重试：'+e.message;delete d.dataset.loaded;}}));filterCards();
</script></html>''')
    document='\n'.join(page);(output/'index.html').write_text(document)
    (ROOT/'review.html').write_text(document)
    write_json(ROOT/'online_review.json',dict(output=str(output/'index.html'),url='http://127.0.0.1:8766/trajectory/index.html',
        html_sha256=sha256(output/'index.html'),generator_sha256=sha256(__file__),evidence=evidence,
        cards=len(gold),images=images,details=details,changes=counts,read_only=True,
        access='Existing SSH8766forward required; images lazy, raw details fetched only on expansion.'))
    print(output/'index.html')


def CounterDict():
    return dict(improved=0,harmed=0,same=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',default='/tmp/spatialframe-online-review/trajectory')
    publish(parser.parse_args().out)
