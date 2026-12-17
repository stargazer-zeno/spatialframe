"""Verify source seals, independently check tables, rebuild exhibits and compile the ACL copy.

Run with spatialframe Python from the shared checkout. Publishes main.pdf and
paper_audit.json and 150 DPI page previews after the isolated rebuild, BibTeX and PDF checks succeed.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

from build_symguard_paper import (BAL, CE, DET, DIRECT, DIRS, DUAL, GEO, PAPER,
                                  ROOT, build, read)

BASE = '13b7a3058e9db85fe3ab9307a1b17cd54bcd65d4'
sys.path[:0] = [str(ROOT/'src'),str(ROOT/'scripts')]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        h=hashlib.sha256()
        for block in iter(lambda:stream.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def sources():
    from v3_s4_evaluate import preflight, verify, ASSETS, S2
    from v3_s5_latency_probe import sample_digest
    # The handoff tree pins the terminal receipts as well as post-seal reports.
    result={}
    for stage,directory in enumerate(DIRS):
        for file in sorted(directory.glob('*.json')):
            rel=file.relative_to(ROOT)
            previous=subprocess.check_output(['git','show',BASE+':'+str(rel)],cwd=ROOT)
            verify(file,hashlib.sha256(previous).hexdigest())
        result[f'S{stage}']=sha(directory/'seal.json')
    preflight()
    def check_map(root, mapping):
        for name,digest in mapping.items():
            verify(root/name,digest)
    zero=read(0,'seal')
    check_map(ASSETS,zero['manifests'])
    check_map(DIRS[0],zero['reports'])
    check_map(DIRS[1],read(1,'seal')['files'])
    for key,rec in read(2,'seal')['adapters'].items():
        folder=S2/'weights'/key
        verify(folder/'receipt.json',rec['receipt'])
        verify(folder/'adapter_model.safetensors',rec['weights'])
    four=read(4,'seal')
    check_map(Path(four['run']),four['derived'])
    check_map(ROOT,four['code'])
    check_map(DIRS[4],four['reports'])
    five=read(5,'seal')
    for name in ['device','protocol','trials']:
        verify(DIRS[5]/(name+('.jsonl' if name=='trials' else '.json')),five[name+'_sha256'])
    require(sample_digest(read(5,'sample')['rows'])==five['sample_sha256'],'Timing population changed')
    return result


def prose(source):
    require(not re.search(r'/root/|/home/|pengxingchen|efc06db748fc',source,re.I),'Anonymous text')
    source=re.sub(r'(?m)^%.*','',source)
    source=re.sub(r'\\(?:ref|input|label|exhibit|cite[tp]?)\{[^{}]+\}','',source)
    source=re.sub(r'fig[1-4]_\w+|tab[1-6]_\w+','',source)
    # Only identifiers and the literal constants in the published equations are exempt.
    terms=r'Qwen(?:2\.5-VL-7B(?:-Instruct)?|3\.5-(?:4B|9B))|RTX 4090|3DSRBench|P5-312|P5|Trajectory12|[47]B|[23]D|Proposition 1|staged\\_resident\\_24gib'
    source=re.sub(terms,'',source)
    source=source.replace('2q^2','q').replace('4\\sigma_z','\\sigma_z').replace('\\sqrt{2}','').replace('^2','')
    literal=re.search(r'\d',source)
    require(literal is None,'Unbound numeric literal: '+(source[max(0,literal.start()-18):literal.end()+24] if literal else ''))


def format_check(main):
    require(r'\documentclass[11pt]{article}' in main and r'\usepackage[review]{acl}' in main and
            r'\author{Anonymous ACL submission}' in main and r'\onecolumn' not in main,'Anonymous ACL double-column format')
    require(not re.search(r'\\(?:usepackage(?:\[[^]]*\])?\{geometry\}|setlength\{\\(?:textwidth|textheight|columnsep)\})',main),'ACL geometry override')


def bib_check(folder,source):
    audit=json.loads((folder/'bib_audit.json').read_text())
    entries=re.findall(r'@\w+\{(\w+),\n(.*?)\n\}',(folder/'custom.bib').read_text(),re.S)
    require(len(entries)==len(audit) and {k for k,_ in entries}==set(audit),'BibTeX inventory')
    for k,s in entries:
        r=audit[k]
        expected=[r['url'],r['year'],r['title'],' and '.join(r['authors'])]
        if 'venue' in r:
            expected.append(r['venue'])
        for field in expected:
            require(str(field).replace('&',r'\&').replace('_',r'\_') in s,'Metadata mismatch: '+k)
    for citation in re.findall(r'\\cite\w*\{([^{}]+)\}',source):
        require(set(map(str.strip,citation.split(',')))<=set(audit),'Unknown citation: '+citation)
    return len(entries)


def independent(out):
    # Parse printed scores without using the generator's slice/label-to-cell mapping.
    cohorts={'tab1_allocentric':['3DSRBench','3DSRBench/FlipEval','COMFORT','COMFORT/Trajectory12'],
             'tab2_body_p5':['MirrorQA/test/Human-2','MirrorQA/test/Animal-4','MirrorQA/test','P5-CrossConsensus/body',
                            'P5-CrossConsensus/screen','P5-CrossConsensus/Pair','P5-312','P5-312/Pair'],
             'tab3_ego_summary':['CV-Bench','CV-Bench/multi_instance_ambiguous','CV-Bench/single_instance_grounded',
                                'BLINK','BLINK/Multi-view_Reasoning','BLINK/Relative_Depth','BLINK/Spatial_Relation',
                                'Micro9349','Micro9096','macro'],
             'tab5_faults':['3D300/'+c for c in ['clean','azimuth_45','azimuth_90','azimuth_135','azimuth_180','depth_swap','wrong_box','remove']]}
    metrics=read(4,'metrics')
    count=0
    for table,keys in cohorts.items():
        rows=[l[:-2].split(' & ') for l in (out/'tables'/(table+'.tex')).read_text().splitlines() if l.endswith(r'\\')]
        methods=[DIRECT,DET,GEO,BAL] if table=='tab5_faults' else [DIRECT,DET,GEO,DUAL,CE,BAL]
        for key,row in zip(keys,rows,strict=True):
            for arm,cell in zip(methods,row[2:],strict=True):
                for model,printed in zip(metrics,map(float,cell.split(' / ')),strict=True):
                    m=metrics[model]
                    rec=(m['macro'] if key=='macro' else m['cells'][key])['methods'][arm]
                    require(abs(printed-100*sum(rec['per_seed'])/len(rec['per_seed']))<=.00501,'Score mismatch '+key)
                    require(int(row[1].replace(',',''))==rec.get('n',6),'Population mismatch')
                    count+=1
    return count


def check_layout(text_pages,aux):
    require(len(text_pages)>=9 and re.search(r'7\s+Conclusion\b',text_pages[7]) and
            'Limitations' in text_pages[8] and not any('Limitations' in p for p in text_pages[:8]),'Eight-page main text')
    for key,n in [('end:main',8),('sec:limits',9)]:
        require(re.search(r'\\newlabel\{'+key+r'\}\{\{7\}\{'+str(n)+r'\}',aux),'Wrong page for '+key)
    require('Anonymous ACL submission' in text_pages[0],'PDF identity')
    for i,page in enumerate(text_pages):
        require(len(page.split())>20,'Empty page '+str(i+1))
    require(not re.search(r'pengxingchen|/root/|/home/|efc06db748fc',' '.join(text_pages),re.I),'PDF disclosure')


def verify():
    seals=sources()
    with tempfile.TemporaryDirectory(prefix='symguard-paper-') as scratch:
        tmp=Path(scratch)
        output=tmp/'exhibits'
        build(output)
        from render_figures import render
        render(output)
        files=sorted(f.relative_to(output) for f in output.rglob('*') if f.is_file())
        for directory in ['figures','tables']:
            require({p.name for p in (PAPER/directory).iterdir()}=={p.name for p in (output/directory).iterdir()},'Exhibit inventory')
        for name in files:
            require(sha(output/name)==sha(PAPER/name),'Stale exhibit: '+str(name))
        cells=independent(PAPER)
        main=(PAPER/'main.tex').read_text()
        format_check(main)
        sections=[f.read_text() for f in sorted((PAPER/'sections').glob('*.tex'))]
        for section in sections:
            prose(section)
        prose(main.split(r'\maketitle'+'\n')[-1])
        source=main+'\n'+'\n'.join(sections)
        bindings=set(re.findall(r'\\sg([A-Za-z]+)',source))
        definitions=set(re.findall(r'\\newcommand\{\\sg(\w+)\}',(output/'numbers.tex').read_text()))
        require(bindings<=definitions,'Unknown macro')
        records=bib_check(PAPER,source)
        for file in ['acl.sty','acl_natbib.bst']:
            require(sha(PAPER/file)==sha(PAPER.parent/'acl_frameguard_v2'/file),'Changed ACL distribution')
        for file in ['main.tex','acl.sty','acl_natbib.bst','custom.bib']:
            shutil.copy2(PAPER/file,output/file)
        shutil.copytree(PAPER/'sections',output/'sections')
        env=dict(os.environ,SOURCE_DATE_EPOCH='1797465600',FORCE_SOURCE_DATE='1',TZ='UTC')
        def run(*args):
            result=subprocess.run(args,cwd=output,env=env,text=True,capture_output=True)
            require(result.returncode==0,result.stdout[-1800:]+result.stderr[-600:])
            return result.stdout
        def latex():
            run('pdflatex','-halt-on-error','-interaction=nonstopmode','main.tex')
        latex()
        run('bibtex','main')
        latex()
        latex()
        aux=(output/'main.aux').read_text()
        latex()
        require(aux==(output/'main.aux').read_text(),'Unstable page or line numbers')
        log=(output/'main.log').read_text()
        require(not re.search(r'Overfull \\[hv]box|undefined|multiply.defined|Rerun to get cross-references',log,re.I),'Compiler diagnostics')
        require('Warning--' not in (output/'main.blg').read_text(),'Bibliography warning')
        pages=run('pdftotext','-layout','main.pdf','-').rstrip('\f').split('\f')
        check_layout(pages,aux)
        require(len(pages) == 11, 'S6b page count')
        caption = ' '.join(pages[5].split()).partition('Figure 3:')[2].partition('posterior VLM call.')[0]
        require('projection margin and early-exit flag.' in caption, 'Page 6 Figure 3 caption')
        preview = Path('/tmp/acl_symguard_v3_preview')
        run('pdftoppm', '-png', '-r', '150', 'main.pdf', 'page')
        preview.mkdir(exist_ok=True)
        for number in range(1, len(pages) + 1):
            name = f'page-{number:02}.png'
            shutil.copyfile(output/name, preview/name)
        # Poppler can emit C0 glyph codes for TeX math delimiters inside word text.
        bbox=run('pdftotext','-bbox','main.pdf','-')
        tree=ET.fromstring(re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]','\ufffd',bbox))
        geometry=tree.findall('.//{*}page')
        for page in geometry:
            width,height=float(page.get('width')),float(page.get('height'))
            for word in page.findall('{*}word'):
                require(0<=float(word.get('xMin'))<=float(word.get('xMax'))<=width and
                        0<=float(word.get('yMin'))<float(word.get('yMax'))<=height,'Text outside page')
        page=geometry[7]
        column=[w for w in page.findall('{*}word') if float(w.get('xMin'))>float(page.get('width'))/2 and
                w.text and re.search('[a-zA-Z]',w.text)]
        end=max(float(w.get('yMax')) for w in column)/float(page.get('height'))
        require(.60<=end<=.95,'Conclusion position')
        shutil.copyfile(output/'main.pdf',PAPER/'main.pdf')
        audit_path = PAPER/'paper_audit.json'
        previous = json.loads(audit_path.read_text()) if audit_path.exists() else {}
        review = previous.get('human_visual_review')
        if not isinstance(review, dict) or review.get('reviewed_pdf_sha256') != sha(output/'main.pdf'):
            review = 'pending S6b'
        audit=dict(source_commit=BASE,source_seals=seals,main_pdf_sha256=sha(PAPER/'main.pdf'),
                   exhibits={str(f):sha(output/f) for f in files},bound_macros=sorted(bindings),independent_scores=cells,
                   bibliography_records=records,pages=len(pages),conclusion_page=8,conclusion_end_fraction=round(end,4),
                   limitations_page=9,overfull_boxes=0,undefined_references=0,undefined_citations=0,
                   compile_chain=['pdflatex','bibtex','pdflatex','pdflatex','pdflatex'],human_visual_review=review)
        (PAPER/'paper_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        print(f"Verified {len(pages)} pages, {cells} scores and {records} bibliography records.")


if __name__=='__main__':
    verify()
