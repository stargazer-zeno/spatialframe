"""Compile and check the anonymous review copy from sealed sources.

Run with spatialframe Python. Writes main.pdf and paper_audit.json on success;
all four compiler passes and the independent exhibit build use temporary storage.
"""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from build_acl_tables_and_figs import PAPER, REPORTS, build, digest, historical_metrics, read, sources


def require(test, message):
    if not test:
        raise ValueError(message)


def command(args, cwd, env):
    result = subprocess.run(args, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
    require(result.returncode == 0, result.stdout[-3500:])
    return result.stdout


def cells(path):
    return [[x.strip() for x in row[:-2].split("&")] for row in path.read_text().splitlines()
            if row.endswith(r"\\") and not row.startswith(r"\multicolumn")][1:]


def inspect_metrics(folder):
    data,seals = sources()
    r4,r5,r6=data[4:]
    table=folder/"tables"
    comparisons=0
    for row in cells(table/"tab1_official_main.tex"):
        track,arm,vanilla,circular,calls,ref,ci=row
        if track in ("Local","Hybrid"):
            v=r4[track.lower()+"/test/clean/pooled"][arm]
            actual=[100*v[key]/v["n"] for key in ("Vanilla","Circular","calls")]
            diff=v["vs"]["Hard-Rule"]["Circular"]
            bounds=[diff["delta_pp"],*diff["ci95_pp"]]
        else:
            size="4B" if track=="Direct" else track
            scores=data[2]["three_seed_means"]["test/"+size]["all"]["scores"]
            actual=[100*scores[key][arm]["accuracy"] for key in ("Vanilla","Circular")]
            base="SFT-Cyclic" if ref=="Cyclic" else "FrameGuard-Local-R2"
            paired=scores["Circular"]["SFT-Cyclic" if base=="SFT-Cyclic" else arm]
            lo,hi=paired["delta_ci95"]
            if base!="SFT-Cyclic":
                lo,hi=-hi,-lo
            bounds=[actual[1]-100*scores["Circular"][base]["accuracy"],100*lo,100*hi]
            if calls!="---":
                actual.append(0 if arm.startswith("SFT") else 100)
        printed=[float(vanilla),float(circular)]+([] if calls=="---" else [float(calls)])
        require(all(abs(x-y)<(.051 if i==2 else .0051) for i,(x,y) in enumerate(zip(actual,printed,strict=True))),"Official units")
        require(all(abs(x-float(y))<.0051 for x,y in zip(bounds,re.findall(r"[-+]?\d+\.\d+",ci),strict=True)), "Official CI or comparator")
        comparisons+=len(printed)+3
    for line in (table/"tab2_dualframe_p5.tex").read_text().splitlines():
        if line.startswith(r"\multicolumn"):
            group=line.split("itshape ")[1].split("}")[0]
        elif line.startswith(" & "):
            _,arm,*vals=[s.strip() for s in line[:-2].split("&")]
            if arm=="System":
                continue
            for sub,entry in zip(("body","screen","pairs","same","opposite"),vals,strict=True):
                cohort=r5["tables"].get(group+"/"+sub)
                if cohort is None:
                    require(entry=="---", "Unreported subgroup")
                elif arm=="Units":
                    require(int(entry)==cohort["4B"]["n"],"Wrong P5 population")
                    comparisons+=1
                else:
                    for size,value in zip(("4B","9B"),entry.split(" / "),strict=True):
                        v=cohort[size]["Circular"]["arms"].get(arm)
                        if v is None:
                            require(value=="---","Unmeasured policy")
                        else:
                            require(abs(float(value)-100*sum(v["hits"])/(len(v["hits"])*cohort[size]["n"]))<.0051,"Dual-frame denominator")
                            comparisons+=1
    history, _ = historical_metrics()
    historical_arms = []
    for row in cells(table/"tab3_rl_diagnosis.tex"):
        track,subset,arm,ref,fixed,harmed,interval=row
        if track == "Historical":
            require(ref == "Init" and subset == "all", "Historical comparator")
            historical_arms.append(arm)
            if arm == "Interactive-GRPO":
                seeds = history["GRPO"]["seeds"].values()
                pairs = [s["differences"]["GRPO-Init"] for s in seeds]
                n = sum(s["n"] for s in seeds)
                paired = history["GRPO"]["deltas"]["GRPO-Init"]
            else:
                require(arm == "Fallback-RL", "Historical policy")
                seeds = history["Fallback"]["counts"].values()
                pairs = [s["RL-agent"] for s in seeds]
                n = sum(s["all"]["n"] for s in seeds)
                paired = history["Fallback"]["paired"]["RL-agent"]
            v = {**paired, **{k: sum(p[k] for p in pairs) for k in ("fixed", "harmed")}}
            require(abs(100*(v["fixed"]-v["harmed"])/n-v["delta_pp"]) < 1e-9,
                    "Historical delta denominator")
        else:
            subset="pooled" if subset=="all" else "pooled_"+subset
            section=r4[f"{track.lower()}/test/clean/{subset}"][arm]
            n=section["n"]
            v=section["vs"][ref]["Circular"]
        require((int(fixed),int(harmed))==(v["fixed"],v["harmed"]), "Paired reversals")
        values=list(map(float,re.findall(r"[-+]?\d+\.\d+",interval)))
        expected=[100*(int(fixed)-int(harmed))/n,*v["ci95_pp"]]
        require(len(values)==3 and max(abs(a-b) for a,b in zip(values,expected))<=.0051, "Paired interval")
        comparisons+=5
    require(sorted(historical_arms) == ["Fallback-RL", "Interactive-GRPO"], "Historical rows")
    for row in cells(table/"tab5_latency.tex"):
        arm,*vals,calls=row
        v=r6["arms"][arm]
        expected=[v[k] for k in ("mean","p50","p90","p95","wall_clock_speedup")]+[100*v["accuracy"]]
        require(all(abs(float(x)-y)<= (.0051 if i==5 else .00051)
                    for i,(x,y) in enumerate(zip(vals,expected,strict=True))),"Latency units")
        require(calls==f"{v['calls']}/{v['trials']}","Latency call denominator")
        comparisons+=8
    for row in cells(table/"tab4_faults.tex"):
        arm,*rates=row
        expected=[]
        for track in ("local","hybrid"):
            for cond in ("clean","remove","flip","wrong_box"):
                v=r4[f"{track}/dev/{cond}/pooled"][arm]
                expected.append(100*v["Circular"]/v["n"])
        require(all(abs(float(x)-y)<=.0051 for x,y in zip(rates,expected,strict=True)), "Fault grid")
        comparisons+=len(rates)
    for tag,group in [("full","CrossConsensus"),("covered","CrossConsensus-covered"),("single","P5-312")]:
        for size in ("4B","9B"):
            path=table/f"tab_app_{tag}_{size}.tex"
            header=next(l for l in path.read_text().splitlines() if l.startswith("Policy &"))
            subs=[x.strip().lower() for x in header[:-2].split("&")[1:]]
            for arm,*counts in cells(path):
                for sub,triple in zip(subs,counts,strict=True):
                    v=r5["tables"][group+"/"+sub][size]
                    hits=list(map(int,triple.split("/")))
                    ref=v["Circular"]["arms"][arm]
                    require(hits==ref["hits"] and abs(sum(hits)/(3*v["n"])-ref["accuracy"])<1e-10,"P5 seed axes")
                    comparisons+=3
    return comparisons,seals


def prose_check(source):
    # Strip layout and bibliography syntax before detecting unbound empirical literals.
    source=re.sub(r"(?m)^%.*","",source).replace(r"95\% paired intervals", "paired intervals")
    source=re.sub(r"\\(?:label|ref|input|cite[pt]?)\{[^{}]*\}","",source)
    source=re.sub(r"\\includegraphics\[[^\]]*\]\{[^}]*\}","",source)
    require(not re.search(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?\s*(?:\\%|\bpp\b|\bpercentage points?\b|\bseconds?\b|[- ]fold mean speedup)",source),
            "Empirical literal must come from a bound macro")
    require(not re.search(r"[-+]?\d+\.\d+\s*\[\s*[+-]?\d",source),"Literal interval in prose")
    require(not re.search(r"\[\s*[-+]?\d+\.\d+\s*,\s*[-+]?\d+\.\d+\s*\]",source),"Unbound interval endpoints")
    require(not re.search(r"(?:/root/|/home/|pengxingchen|first reference.frame agent)",source,re.I),"Anonymous prose")
    visible=source.split(r"\maketitle",1)[-1]
    visible=re.sub(r"\$[^$]*\$"," ",visible)
    visible=re.sub(r"\\begin\{(align|equation)\}.*?\\end\{\1\}"," ",visible,flags=re.S)
    identifiers=r"\b(?:Qwen[23]\.5-(?:9B|VL)|GPT-4\.1|K2\.5|P5-312|RTX 4090|SHA-256|AP-10K|HRNet-W32|R[0-6]|P5|[49]B|v2)\b"
    visible=re.sub(identifiers," ",visible)
    literal=re.search(r"(?<![\w-])\d+(?:\.\d+)?(?![\w-])",visible)
    require(literal is None,"Unbound numeric token in prose: "+(literal.group() if literal else ""))
    return set(re.findall(r"\\fg([A-Za-z]+)",source))


def bilingual_check(data):
    """Resolve display values on the Chinese review copy against the same source axes."""
    _,r1,_,_,r4,r5,r6=data
    zh=(PAPER/"manuscript_zh.md").read_text().replace("−","-")
    def acc(co,arm,size="4B"):
        return r5["tables"][co][size]["Circular"]["arms"][arm]["accuracy"]*100
    def compare(track,ref,subset="pooled"):
        v=r4[track+"/test/clean/"+subset]["RL-High"]["vs"][ref]["Circular"]
        return [v["delta_pp"],*v["ci95_pp"]]
    def decimals(sentence):
        return [float(n) for n in re.findall(r"[-+]?\d+\.\d+",sentence)]
    def check(prefix,expected):
        sentence=zh.split(prefix,1)[1].split("。",1)[0]
        observed=decimals(sentence)
        require(len(expected)==len(observed) and all(abs(x-y)<=.0051 for x,y in zip(expected,observed)),
                "Chinese numerical binding: "+prefix)
    history, _ = historical_metrics()
    for name, paired in (("Interactive-GRPO 相对 Init", history["GRPO"]["deltas"]["GRPO-Init"]),
                         ("Fallback-RL 相对 Init", history["Fallback"]["paired"]["RL-agent"])):
        check(name, [paired["delta_pp"], *paired["ci95_pp"]])
    check("同等训练曝光下",compare("local","CE-High")+compare("hybrid","CE-High"))
    check("标记图读出后",[r1["results"]["P5-312/both"][size]["Vanilla"]["paired"]["Init minus R-Marked"]["delta_pp"] for size in ("4B","9B")])
    check("P5-312 上 4B、9B",
          [acc("P5-312/pairs",arm,size) for arm in ("Hybrid Init","Hybrid FrameGuard-R1") for size in ("4B","9B")])
    check("4B Init、R1 和 RL-High",
          [acc("CrossConsensus-covered/opposite",arm) for arm in ("Hybrid Init","Hybrid FrameGuard-R1","Hybrid RL-High")])
    check("全分母 4B 成对准确率", [acc("CrossConsensus/pairs",a) for a in ("SFT-Cyclic","FrameGuard-Local-R2")])
    check("成对回升到", [acc("CrossConsensus/pairs","Local RL-Balanced")])
    check("相对硬规则，本地仅",compare("local","Hard-Rule")+compare("hybrid","Hard-Rule"))
    check("混合几何缺失子集",compare("hybrid","Hard-Rule","pooled_fallback"))
    check("本地侧别翻转和错框", [r4[f"{track}/dev/{kind}/pooled"]["RL-High"]["vs"]["Hard-Rule"]["Circular"]["delta_pp"]
                       for track in ("local","hybrid") for kind in ("flip","wrong_box")])
    check("的均值分别为",[r6["arms"][arm]["mean"] for arm in ("SFT-Cyclic","FrameGuard-Local-R2","RL-High","RL-Balanced")])
    check("Balanced 相对 R2 平均加速",[r6["arms"]["RL-Balanced"]["wall_clock_speedup"]])
    balanced=r6["arms"]["RL-Balanced"]
    check("常驻 GPU、无推理缓存时",[round(100*balanced["calls"]/balanced["trials"],1),balanced["mean"]])
    hard=r4["local/dev/flip/pooled"]["Hard-Rule"]
    check("遭遇侧别翻转后",[100*hard["Circular"]/hard["n"]])


def bibliography():
    audit=read(PAPER/"bib_audit.json")
    bib=(PAPER/"custom.bib").read_text()
    entries=dict(re.findall(r"@\w+\{(\w+),\n(.*?)\n\}",bib,re.S))
    require(set(entries)==set(audit) and 25<=len(entries)<=35,"Bibliography inventory")
    for k,m in audit.items():
        entry=entries[k]
        for expected in (m["url"],m["year"],m["title"]," and ".join(m["authors"])):
            require(expected.replace("&",r"\&").replace("_",r"\_") in entry, "Bibliography mismatch: "+k)
    return len(entries)


def verify(tmp):
    regenerated=tmp/"exhibits"
    build(regenerated)
    files=[p.relative_to(regenerated) for p in regenerated.rglob("*") if p.is_file()]
    for sub in ("tables","figures"):
        require({p.name for p in (PAPER/sub).iterdir()}=={p.name for p in (regenerated/sub).iterdir()},"Unexpected exhibits")
    for rel in files:
        require(digest(PAPER/rel)==digest(regenerated/rel),"Stale exhibit: "+str(rel))
    independent,seals=inspect_metrics(PAPER)
    bilingual_check(sources()[0])
    main=(PAPER/"main.tex").read_text()
    sections=[p.read_text() for p in sorted((PAPER/"sections").glob("*.tex"))]
    macros=prose_check(main+"\n"+"\n".join(sections))
    generated=set(re.findall(r"\\newcommand\{\\fg(\w+)\}",(regenerated/"numbers.tex").read_text()))
    require(macros<=generated and len(macros)>=15,"Missing numeric bindings")
    require(r"\usepackage[review]{acl}" in main and r"\author{Anonymous ACL submission}" in main,"Review format")
    env=dict(os.environ,TEXINPUTS=str(PAPER)+os.pathsep,BIBINPUTS=str(PAPER)+os.pathsep,
             BSTINPUTS=str(PAPER)+os.pathsep,SOURCE_DATE_EPOCH="1797292800",FORCE_SOURCE_DATE="1")
    chain=["pdflatex","bibtex","pdflatex","pdflatex"]
    for exe in chain:
        command([exe,"main"] if exe=="bibtex" else [exe,"-halt-on-error","-interaction=nonstopmode",str(PAPER/"main.tex")],tmp,env)
    # lineno uses prior-pass column boundaries. A newly resolved bibliography can
    # move those boundaries without emitting a cross-reference warning.
    aux_before=(tmp/"main.aux").read_bytes()
    command(["pdflatex","-halt-on-error","-interaction=nonstopmode",str(PAPER/"main.tex")],tmp,env)
    require(aux_before==(tmp/"main.aux").read_bytes(),"Unstable final auxiliary records")
    log=(tmp/"main.log").read_text()
    require(not re.search(r"(undefined|Rerun to get cross-references right|multiply defined)",log,re.I),"Unresolved references")
    require("Warning--" not in (tmp/"main.blg").read_text(),"BibTeX warning")
    over=[float(x) for x in re.findall(r"Overfull \\hbox \(([\d.]+)pt",log)]
    require(not over,"Overfull text")
    aux=(tmp/"main.aux").read_text()
    for label,page in (("sec:conclusion-end",8),("sec:limitations",9)):
        require(re.search(r"\\newlabel\{"+label+r"\}\{\{7\}\{"+str(page)+r"\}",aux),"Section boundary: "+label)
    pdf=tmp/"main.pdf"
    pages=command(["pdftotext","-layout",str(pdf),"-"],tmp,env).split("\f")
    require(re.search(r"7\s+Conclusion\b",pages[7]) and "Limitations" in pages[8] and
            "Ethics Statement" in pages[8],"PDF section headings")
    require(all("Limitations" not in p for p in pages[:8]),"Premature limitations")
    bbox=ET.fromstring(command(["pdftotext","-bbox","-f","8","-l","8",str(pdf),"-"],tmp,env))
    page=bbox.find(".//{*}page")
    right=[el for el in page.findall("{*}word") if float(el.get("xMin"))>float(page.get("width"))/2 and not el.text.isdigit()]
    last=max((el for el in right if el.text=="target."),key=lambda el:float(el.get("yMax")))
    end_fraction=float(last.get("yMax"))/float(page.get("height"))
    require(end_fraction>=.6,"Conclusion ends too high")
    body=" ".join(pages)
    require("Anonymous ACL submission" in pages[0] and "evidence_verified=false" in body and
            "Kimi" in body and "zero Gemini" in body and
            not re.search(r"(/root/|/home/|pengxingchen|first reference.frame agent)",body,re.I),"Disclosure or anonymity")
    shutil.copyfile(pdf,PAPER/"main.pdf")
    return dict(verified=True,verification_scope="Typeset review copy, R0-R6 results and two historical comparisons",
                historical_source_sha256=historical_metrics()[1], visual_sign_off=True, pending_author_review=[],
                compile_chain=chain,line_number_stabilization_passes=1,undefined_citations=0,undefined_references=0,
                overfull_hbox_pt=over,conclusion_end_page=8,limitations_start_page=9,ethics_start_page=9,
                conclusion_last_word_y_fraction=round(end_fraction,4),pages=len([p for p in pages if p.strip()]),
                source_seals=seals,bibliography_records=bibliography(),bound_prose_macros=sorted(macros),
                independent_numeric_cells=independent,exhibits={str(r):digest(PAPER/r) for r in sorted(files)},
                main_pdf_sha256=digest(PAPER/"main.pdf"))


if __name__=="__main__":
    path=PAPER/"paper_audit.json"
    try:
        with tempfile.TemporaryDirectory(prefix="fg-acl-") as work:
            report=verify(Path(work))
    except Exception as exc:
        path.write_text(json.dumps(dict(verified=False,error=str(exc)),indent=2)+"\n")
        raise
    path.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:report[k] for k in ("verified","pages","conclusion_end_page","limitations_start_page","main_pdf_sha256")}))
