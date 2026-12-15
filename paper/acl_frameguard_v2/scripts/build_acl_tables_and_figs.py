"""Build review-copy tables, scalar macros and vector figures from the sealed reports.

Run with spatialframe Python. --output supports isolated byte-for-byte audit builds.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

PAPER = Path(__file__).resolve().parents[1]
REPORTS = PAPER.parents[1] / "reports"
BLUE, ORANGE, GREEN, PURPLE = "#0072B2", "#D55E00", "#008361", "#9D5687"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def sources():
    manifest = REPORTS / "v2_paper_final_bundle/seal.json"
    if digest(manifest) != "ee1276695d6ca6e2d4e017fb7d19a6a380bd69fc549d318b5af3530bd14a4349":
        raise ValueError("Bundle seal changed")
    hashes = read(manifest)["sources"]
    data, seals = [], []
    for stage in range(7):
        folder, = REPORTS.glob(f"v2_r{stage}_*")
        binding = hashes[folder.name if stage < 6 else "P6c-v2"]
        metric = {0:"R0_readiness.json", 6:"latency_metrics.json"}.get(stage,"metrics.json")
        paths = {"metrics":folder/metric, "seal":folder/"seal.json"}
        if stage < 6:
            paths["recount"] = folder/"independent_recount.json"
        for key, path in paths.items():
            if digest(path) != binding[key]:
                raise ValueError(f"R{stage} {key} digest mismatch")
        data.append(read(paths["metrics"]))
        seals.append(binding)
    return data, seals


def historical_metrics():
    audit = REPORTS / "v2_paper_final_bundle/bundle_audit.json"
    if digest(audit) != "a8609258a7208a0e9443c3f157b189386fe38b319a298781feb24fae0f562114":
        raise ValueError("Historical source audit changed")
    bindings = read(audit)["sources"]
    paths = {
        "GRPO": REPORTS / "interactive_grpo_v2/official_metrics.json",
        "Fallback": REPORTS.parent.parent / "native-joint-evidence-v1/artifacts/runs"
                    / "native_fallback_official_20261129T151141Z_pengxingchen-91/metrics.json",
    }
    records = {}
    for key, path in paths.items():
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != bindings[key]:
            raise ValueError(f"Historical {key} digest mismatch")
        records[key] = json.loads(payload)
    return records, {key: bindings[key] for key in paths}


def table(out, name, heads, rows, spec):
    lines = [r"\begin{tabular}{" + spec + "}", r"\toprule",
             " & ".join(heads) + r" \\", r"\midrule"]
    for row in rows:
        lines.append(" & ".join(map(str,row)) + r" \\" if row else r"\midrule")
    (out/"tables"/(name+".tex")).write_text("\n".join(lines+[r"\bottomrule",r"\end{tabular}",""]))


def delta(v):
    lo, hi = v["ci95_pp"]
    return f"{v['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def pct(x):
    return f"{100*x:.2f}"


def build(out):
    for sub in ("tables","figures"):
        (out/sub).mkdir(parents=True,exist_ok=True)
    (r0,r1,r2,r3,r4,r5,r6), seals = sources()
    recount = read(next(REPORTS.glob("v2_r4*/independent_recount.json")))
    rows = []
    for size in ("4B","9B"):
        scores = r2["three_seed_means"]["test/"+size]["all"]["scores"]
        for arm, v in scores["Circular"].items():
            cloud = arm.startswith(("GPT","Gemini"))
            if size=="9B" and cloud:
                continue
            ref = scores["Circular"]["SFT-Cyclic"] if arm=="FrameGuard-Local-R2" else v
            lo,hi = ref["delta_ci95"]
            sign = 1 if arm=="FrameGuard-Local-R2" else -1
            ends = sorted([100*sign*lo,100*sign*hi])
            rows.append(["Direct" if cloud else size,arm,pct(scores["Vanilla"][arm]["accuracy"]),pct(v["accuracy"]),
                         "---" if cloud else ("0" if arm.startswith("SFT") else "100"),
                         "Cyclic" if sign==1 else "Local R2",
                         f"{100*sign*ref['delta']:+.2f} [{ends[0]:+.2f}, {ends[1]:+.2f}]"])
        rows.append(None)
    diag, perseed, faults = [], [], []
    for track in ("local","hybrid"):
        clean = r4[track+"/test/clean/pooled"]
        for arm,v in clean.items():
            if arm in ("Hard-Rule","SFT-Cyclic"):
                continue
            ref = v["vs"]["Hard-Rule"]["Circular"]
            rows.append([track.title(),arm,pct(v["Vanilla"]/v["n"]),pct(v["Circular"]/v["n"]),
                         f"{100*v['calls']/v['n']:.1f}","Hard rule",delta(ref)])
        for arm, ref, subset in [
                ("RL-High","CE-High","pooled"),("RL-Balanced","CE-Budget-Aligned","pooled"),
                ("RL-High","Hard-Rule","pooled"),("R3-Pooled-Cyclic","R3-Single-Rotation","pooled"),
                ("RL-High","Hard-Rule","pooled_fallback"),("RL-High","Hard-Rule","pooled_guard")]:
            v = r4[track+"/test/clean/"+subset][arm]["vs"][ref]["Circular"]
            diag.append([track.title(), subset.replace("pooled_","").replace("pooled","all"),arm,ref,v["fixed"],v["harmed"],delta(v)])
        for arm in clean:
            perseed.append([track.title(),arm,*[r4[f"{track}/test/clean/{seed}"][arm]["Circular"] for seed in r5["seeds"]]])
            measures=[]
            for cond in ("clean","remove","flip","wrong_box"):
                v = r4[f"{track}/dev/{cond}/pooled"][arm]
                measures.append(pct(v["Circular"]/v["n"]))
            faults.append([track.title(),arm,*measures])
    table(out,"tab1_official_main",["Scale/track","System","Vanilla","Circular",r"Call \%","Reference",r"$\Delta$ pp [95\% CI]"],rows,"llrrrll")
    history, _ = historical_metrics()
    grpo, fallback = history["GRPO"], history["Fallback"]
    diag.append(None)
    for arm, paired, flips in (
        ("Interactive-GRPO", grpo["deltas"]["GRPO-Init"],
         [s["differences"]["GRPO-Init"] for s in grpo["seeds"].values()]),
        ("Fallback-RL", fallback["paired"]["RL-agent"],
         [s["RL-agent"] for s in fallback["counts"].values()]),
    ):
        diag.append(["Historical", "all", arm, "Init", sum(f["fixed"] for f in flips),
                     sum(f["harmed"] for f in flips), delta(paired)])
    table(out,"tab3_rl_diagnosis",["Track","Subset","Policy","Reference",r"W$\to$R",r"R$\to$W",r"$\Delta$ pp [95\% CI]"],diag,"llllrrl")
    half = len(faults)//2
    combined = [[a[1],*a[2:],*b[2:]] for a,b in zip(faults[:half],faults[half:],strict=True)]
    table(out,"tab4_faults",["Policy",*(["Clean","Remove","Flip","Box"]*2)],combined,"lrrrr|rrrr")
    table(out,"tab_app_seeds",["Track","Policy",*map(str,r5["seeds"])],perseed,"llrrr")
    rows=[]
    for group in ("CrossConsensus","CrossConsensus-covered","P5-312"):
        subs=["body","screen","pairs"]+([] if group=="P5-312" else ["same","opposite"])
        def cohort(sub,size):
            return r5["tables"][group+"/"+sub][size]
        rows.append([r"\multicolumn{7}{l}{\itshape "+group+"}",*([])] )
        rows.append(["","Units",*[cohort(s,"4B")["n"] for s in subs],*(["---","---"] if len(subs)==3 else [])])
        for arm in ("SFT-Cyclic","FrameGuard-Local-R2","Local RL-High","Local RL-Balanced","Hybrid Init","Hybrid FrameGuard-R1","Hybrid RL-High"):
            if arm not in cohort("pairs","4B")["Circular"]["arms"]:
                continue
            cells=[]
            for sub in subs:
                cells.append(" / ".join(pct(cohort(sub,size)["Circular"]["arms"][arm]["accuracy"])
                            if arm in cohort(sub,size)["Circular"]["arms"] else "---" for size in ("4B","9B")))
            rows.append(["",arm,*cells,*(["---","---"] if len(subs)==3 else [])])
    table(out,"tab2_dualframe_p5",["","System","Body","Screen","Pair","Same","Opp."],rows,"llrrrrr")
    rows=[]
    for arm,v in r6["arms"].items():
        rows.append([arm,*[f"{v[k]:.3f}" for k in ("mean","p50","p90","p95")],f"{v['wall_clock_speedup']:.3f}",pct(v["accuracy"]),f"{v['calls']}/{v['trials']}"])
    table(out,"tab5_latency",["Policy","Mean","P50","P90","P95",r"$\times$","Acc.","Calls"],rows,"lrrrrrrr")
    rows=[]
    for key,arms in recount["working_points"].items():
        for arm,v in arms.items():
            rows.append([*key.split("/"),arm,v["cost"],f"{v['cut']:.4f}",v["calls"],v["hits"]])
    table(out,"tab_app_oof",["Track","Seed","Point","Cost","Cut","Calls","Hits"],rows,"llrrrrr")
    rows=[[f"R{i}",kind,r"\texttt{"+v+"}"] for i,d in enumerate(seals) for kind,v in d.items()]
    table(out,"tab_app_hashes",["Stage","Record","SHA-256"],rows,"lll")
    values={}
    settings={}
    for stage,sha in [(2,"528c4b927ef71e878133d33304f688c2d3598cf53c03b117eebb1e8b4cc7e737"),
                      (3,"123857c4de5ef5e0aa5d2b3d8f6e7b393dd48183cf5a361af661d3f551027f3a"),
                      (4,"a942b5253fd1a1442c81d2f9f6c23c811684fbb917a4d83d8e6cd06a64bca99c"),
                      (5,"e9899148043cc75a29d3a250618f99ea33fad41886b6b51bf49e5d2ed60451ef")]:
        protocol,=REPORTS.glob(f"v2_r{stage}_*/protocol.json")
        if digest(protocol)!=sha:
            raise ValueError("Protocol binding: "+str(stage))
        settings[stage]=read(protocol)
    for key,n in settings[3]["counts"].items():
        values["Train"+key.title().replace("_","")]=f"{n:,}"
    for key in ("accept","gap"):
        values[key.title()+"Grid"]=",".join(map(str,settings[2][key]))
    values["Draws"]=f"{r5['draws']:,}"
    values["BootstrapSeed"]=str(r5["bootstrap_seed"])
    values["ExtraViews"]=settings[4]["faults"].split()[0]
    values["Batch"]=str(settings[4]["batch_size"])
    values["PolicyRate"]=settings[4]["optimizer"].split("=")[1].lstrip("0")
    values["Deadzone"]=str(settings[5]["local_screen_projection"]["deadzone_half_width"])
    values["Veto"]=str(settings[4]["veto_error_cost"])
    values["Beta"]=str(settings[4]["beta"])
    values["CropExpansion"]=str(settings[3]["expansion"])
    values["Costs"]=",".join(map(str,settings[4]["route_costs"]))
    if "zero_gemini" not in read(next(REPORTS.glob("v2_r0*/protocol.json")))["label_provenance"] or r5["evidence_verified"] is not False:
        raise ValueError("Consensus disclosure")
    for track in ("local","hybrid"):
        for cond,name in (("flip","Flip"),("wrong_box","Box")):
            v=r4[f"{track}/dev/{cond}/pooled"]["RL-High"]["vs"]["Hard-Rule"]["Circular"]
            values[track.title()+name]=f"{v['delta_pp']:+.2f}"
    values["FallbackGain"]=delta(r4["hybrid/test/clean/pooled_fallback"]["RL-High"]["vs"]["Hard-Rule"]["Circular"])
    values["TrialCount"]=f"{sum(v['trials'] for v in r6['arms'].values()):,}"
    values["SampleCount"]=str(r6["arms"]["SFT-Cyclic"]["trials"]//len(r5["seeds"]))
    values["TrainCount"]=f"{sum(r0['folds'].values()):,}"
    for split,name in (("dev","DevCount"),("test","TestCount")):
        values[name]=f"{r1['results'][split]['4B']['n']:,}"
    values["PairCount"]=str(r5["tables"]["P5-312/pairs"]["4B"]["n"])
    rows=[]
    for size in ("4B","9B"):
        byseed=[r2["results"][f"test/{size}/{seed}"]["all"]["scores"]["Circular"] for seed in r5["seeds"]]
        for arm in byseed[0]:
            rows.append([size,arm,*[stats[arm]["hits"] for stats in byseed]])
    table(out,"tab_app_official",["Reader","Policy",*map(str,r5["seeds"])],rows,"llrrr")
    for group,tag in (("CrossConsensus","full"),("CrossConsensus-covered","covered"),("P5-312","single")):
        for size in ("4B","9B"):
            cohorts=[(k.split("/")[-1],v[size]) for k,v in r5["tables"].items() if k.split("/")[0]==group]
            rows=[]
            for arm in cohorts[0][1]["Circular"]["arms"]:
                rows.append([arm,*["/".join(map(str,sec["Circular"]["arms"][arm]["hits"])) for _,sec in cohorts]])
            table(out,f"tab_app_{tag}_{size}",["Policy",*[k.title() for k,_ in cohorts]],rows,"l"+"r"*len(cohorts))
    for track in ("local","hybrid"):
        for short,ref in (("CE","CE-High"),("Hard","Hard-Rule")):
            v=r4[track+"/test/clean/pooled"]["RL-High"]["vs"][ref]["Circular"]
            values[track.title()+short]=delta(v)
    for size,short in (("4B","Four"),("9B","Nine")):
        v=r1["results"]["P5-312/both"][size]["Vanilla"]["paired"]["Init minus R-Marked"]
        values["Penalty"+short]=f"{v['delta_pp']:.2f}"
    v=r4["local/dev/flip/pooled"]["Hard-Rule"]
    values["FlipFloor"]=pct(v["Circular"]/v["n"])
    values["Violations"]=str(recount["guard_call_violations"])
    values["CallsBalanced"]=f"{100*r6['arms']['RL-Balanced']['calls']/r6['arms']['RL-Balanced']['trials']:.1f}"
    values["WallBalanced"]=f"{r6['arms']['RL-Balanced']['mean']:.3f}"
    values["SpeedBalanced"]=f"{r6['arms']['RL-Balanced']['wall_clock_speedup']:.2f}"
    values["RthreeGate"]=r3["decision"]
    (out/"numbers.tex").write_text("".join(r"\newcommand{\fg"+k+"}{"+v+"}\n" for k,v in values.items()))
    figures(out/"figures",r4,r5,r6)


def figures(folder,r4,r5,r6):
    plt.rcParams.update({"font.size":8,"font.family":"DejaVu Sans","pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False})
    def save(fig,name):
        fig.savefig(folder/(name+".pdf"),metadata={"CreationDate":None,"ModDate":None},bbox_inches="tight",pad_inches=.04)
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,2.35))
    ax.set(xlim=(0,10),ylim=(0,4.25),aspect="auto")
    ax.axis("off")
    ax.plot([.2,2.75,2.75,.2,.2],[1,1,3.35,3.35,1],color="#a8b1b8")
    ax.plot([1.42,1.42],[1.04,3.30],"--",color="#a8b1b8",lw=.8)
    ax.add_patch(Circle((1.42,2.85),.21,fc="#535e64"))
    for x,y in [([1.42,1.42],[2.62,1.77]),([.61,.85,1.42,1.93],[2.80,2.16,2.51,2.03]),([1.06,1.42,1.84],[1.18,1.77,1.18])]:
        ax.plot(x,y,lw=3,color="#535e64",solid_capstyle="round")
    ax.scatter([1.35,1.49],[2.89,2.89],s=2,color="white",zorder=4)
    ax.scatter(.61,2.80,s=55,color=ORANGE,zorder=4)
    ax.text(.2,.85,"Body: right hand\nScreen: left half\nFlipped tool: wrong side",va="top",fontsize=8)
    boxes=[(3.05,2,"1   Interpret the question","Frame f(q, O) + SFT-Cyclic\nAligned raw probabilities"),(6.65,2,"2   Decide whether to call","Cost-aware pre-call router\nRaw votes, frame and part cues"),(3.05,.16,"3   Acquire evidence","DINO + RTMW/AP-10K + 9B\nor hybrid cloud + pose\nBody / Screen geometry"),(6.65,.16,"4   Arbitrate after a call","Raw + pooled R3 votes\nConsensus lock / joint veto\nGeometry-anchored KL")]
    for x,y,h,b in boxes:
        ax.add_patch(FancyBboxPatch((x,y),3.3 if x==6.65 else 3.1,1.48,boxstyle="round,pad=.04",fc="#f4f8fa",ec=BLUE,lw=1))
        ax.text(x+.1,y+1.31,h,va="top",weight="bold",fontsize=8)
        ax.text(x+.1,y+.96,b,va="top",fontsize=7.4)
    for start,end in [((6.18,2.75),(6.6,2.75)),((8.2,1.98),(4.60,1.70)),((6.18,.88),(6.6,.88))]:
        ax.annotate("",xy=end,xytext=start,arrowprops={"arrowstyle":"->","color":GREEN})
    ax.text(5.8,1.85,"Call",ha="center",va="center",fontsize=7.4,color=GREEN,
            bbox={"facecolor":"white","edgecolor":"none","pad":.4})
    ax.annotate("",xy=(7.15,3.86),xytext=(7.15,3.51),
                arrowprops={"arrowstyle":"->","color":GREEN})
    ax.text(7.4,4.05,"Skip: return raw prediction (0 tool cost)",va="center",
            ha="center",fontsize=7.2,color=GREEN)
    save(fig,"fig1_framework")
    fig,ax=plt.subplots(figsize=(3.35,2.45))
    arms=r6["arms"]
    frontier=[]
    placements={"SFT-Cyclic":(0,22),"RL-Balanced":(-20,-49),"RL-High":(-56,17),"FrameGuard-Local-R2":(-98,-2)}
    for (arm,v),color in zip(sorted(arms.items(),key=lambda item:item[1]["mean"]),(BLUE,GREEN,ORANGE,PURPLE)):
        x,y=v["mean"],100*v["accuracy"]
        if not frontier or y>frontier[-1][1]:
            frontier.append((x,y))
        rate=100*v["calls"]/v["trials"]
        ax.scatter(x,y,s=16+rate*.6,edgecolors=color,facecolors="none",zorder=3)
        label=arm.replace("FrameGuard-","")+f"  {x:.3f}s\n{rate:.1f}% calls"
        if arm=="RL-Balanced": label+=f", {v['wall_clock_speedup']:.2f}×"
        ax.annotate(label,(x,y),xytext=placements[arm],textcoords="offset points",fontsize=6.7,bbox={"facecolor":"white","edgecolor":"none","pad":.8},arrowprops={"arrowstyle":"-","color":color,"lw":.7})
    ax.plot(*zip(*frontier),":",color="#777777",zorder=1)
    ax.set(xlabel="Mean wall-clock latency (s/question)",ylabel="Accuracy (%)",ylim=(60,77),xlim=(.2,1.86))
    ax.grid(axis="y",alpha=.18)
    save(fig,"fig2_pareto_latency")
    fig,(a,b)=plt.subplots(1,2,figsize=(7,2.5),layout="constrained")
    groups=[("P5-312/pairs","4B"),("P5-312/pairs","9B"),("CrossConsensus-covered/pairs","4B"),("CrossConsensus-covered/opposite","4B")]
    for i,(g,size) in enumerate(groups):
        arms=r5["tables"][g][size]["Circular"]["arms"]
        for j,(arm,color) in enumerate([("Hybrid Init",ORANGE),("Hybrid FrameGuard-R1",BLUE),("Hybrid RL-High",GREEN)]):
            if arm in arms:
                y=100*arms[arm]["accuracy"]
                a.bar(i+(j-1)*.23,y,.21,color=color,label=arm.replace("Hybrid ","") if i==0 else None)
                a.text(i+(j-1)*.23,y-1.4,f"{y:.2f}",ha="center",va="top",rotation=90,fontsize=6,color="white")
    a.set_xticks(range(4),["P5-312\n4B","P5-312\n9B","Covered\nall pairs","Covered\nopposite"])
    a.legend(fontsize=6.5,ncol=3,loc="upper left");a.set_ylim(0,76)
    for track,style in (("local","-"),("hybrid","--")):
        for arm,color in (("Hard-Rule",ORANGE),("RL-High",BLUE)):
            vs=[r4[f"{track}/dev/{c}/pooled"][arm] for c in ("clean","remove","flip","wrong_box")]
            b.plot(range(4),[100*v["Circular"]/v["n"] for v in vs],style,marker="o",ms=3,color=color,label=track.title()+" "+arm)
    b.set_xticks(range(4),["Clean","Remove","Flip","Wrong box"]);b.set_ylim(20,100)
    b.legend(fontsize=6,ncol=2,loc="upper right")
    for ax,title in [(a,"(a) Both answers correct"),(b,"(b) Fault interventions")]:
        ax.set_title(title,loc="left",fontsize=9,weight="bold");ax.set_ylabel("Circular accuracy (%)");ax.grid(axis="y",alpha=.16)
    save(fig,"fig3_dualframe_and_faults")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=PAPER)
    build(parser.parse_args().output)
