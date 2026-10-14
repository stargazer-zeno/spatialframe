"""Publish verified SFT before/after predictions as a read-only online page.

Usage: python scripts/publish_assisted_sft_review.py --out NEW_DIRECTORY.
Inputs compact verified results, accepted dev labels and frozen image references;
outputs HTML and image symlinks for the existing port8766 server plus a manifest.
No annotation controls, model calls or embedded image downloads.
"""
import argparse
import html
import json
from pathlib import Path

from mirrorframe.assisted_sft import ROOT, DATA
from mirrorframe.io import read_jsonl, sha256, write_json
from mirrorframe.paired_report import unique


def publish(output):
    verification=json.loads((ROOT/'results_verification.json').read_text())
    records={name:unique(read_jsonl(ROOT/'results'/(name+'.jsonl'))) for name in verification['groups']}
    for name,item in verification['groups'].items():
        if sha256(ROOT/'results'/(name+'.jsonl'))!=item['sha256']:raise ValueError('verified predictions changed')
    inputs=json.loads((ROOT/'eval_inputs.json').read_text())
    gold=unique([r for r in read_jsonl(DATA) if r['split']=='dev'])
    if any(set(rows)!=set(gold) for rows in records.values()):raise ValueError('coverage differs')
    output=Path(output);output.mkdir(parents=True,exist_ok=False);(output/'images').mkdir()
    escape=html.escape;images={}
    page=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>SFT训练前后核验</title>',
          '<style>body{font-family:sans-serif;max-width:1500px;margin:auto;padding:20px}article{border-top:2px solid #bbb;padding:15px}.views{display:flex;overflow:auto}figure{margin:8px;flex:0 0 440px}img{width:440px}td,th{border:1px solid #aaa;padding:8px}table{border-collapse:collapse}pre{white-space:pre-wrap}button{margin:5px;padding:8px}</style>',
          '<h1>辅助标签SFT：同输入训练前后对照</h1><p>只读；80对开发题，非独立final。C0原图、CR审核叠图、CT自动工具叠图。每题独立推理，审核几何保留辅助来源。下列改善／退化筛选比较CT训练前后。</p>',
          ''.join('<button onclick="filter(\''+f+'\')">'+label+'</button>' for f,label in [('all','全部'),('body','身体左右'),('screen','画面左右'),('improved','CT改善'),('harmed','CT退化')]),'<span id="count"></span>']
    for sid,row in sorted(gold.items()):
        before=records['base_CT'][sid]['semantic_answer']==row['semantic_answer']
        after=records['sft_CT'][sid]['semantic_answer']==row['semantic_answer']
        change='improved' if after and not before else 'harmed' if before and not after else 'same'
        page.append(f'<article data-frame="{row["frame"]}" data-change="{change}"><h2>{escape(sid)}</h2><p>{escape(row["question"])}</p><p>审核答案：{row["semantic_answer"]}</p><div class="views">')
        for label,key,digest_key in [('原图','image','image_sha256'),('审核框点','review_image','review_sha256'),('自动工具／回退','tool_image','tool_sha256')]:
            image=Path(inputs[sid][key]).resolve();digest=sha256(image)
            if digest!=inputs[sid][digest_key]:raise ValueError('frozen pixels changed')
            name=digest+image.suffix;link=output/'images'/name
            if not link.exists():link.symlink_to(image)
            images[name]=dict(source=str(image),sha256=digest)
            page.append(f'<figure><figcaption>{label}</figcaption><img loading="lazy" src="images/{name}"></figure>')
        page.append('</div><table><tr><th>条件</th><th>训练前</th><th>训练后</th></tr>')
        for group in ('C0','CR','CT'):
            page.append('<tr><td>'+group+'</td>')
            for prefix in ('base_','sft_'):
                pred=records[prefix+group][sid];answer=pred['semantic_answer'];correct=answer==row['semantic_answer']
                page.append('<td>'+escape(str(answer))+(' ✓' if correct else ' ✗')+'<details><summary>原始输出</summary><pre>'+escape(pred['raw']['text'])+'</pre></details></td>')
            page.append('</tr>')
        page.append('</table></article>')
    page.append("<script>function filter(v){let n=0;document.querySelectorAll('article').forEach(a=>{let show=v==='all'||a.dataset.frame===v||a.dataset.change===v;a.hidden=!show;if(show)n++;});document.getElementById('count').textContent=n+'题';}filter('all');</script></html>")
    document='\n'.join(page);(output/'index.html').write_text(document)
    (ROOT/'results/review.html').write_text(document)
    write_json(ROOT/'online_review.json',dict(output=str(output/'index.html'),html_sha256=sha256(output/'index.html'),
        generator_sha256=sha256(__file__),url='http://127.0.0.1:8766/sft/index.html',
        access='Existing SSH port8766 forwarding required; client mapping may differ.',read_only=True,images=images,cards=len(gold)))
    print(str(output/'index.html'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',default='/tmp/spatialframe-online-review/sft')
    publish(parser.parse_args().out)
