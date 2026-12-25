"""Render the MQ14 cluster-weighted diagnostic plot from two aggregate JSONs.

From root run mq14_plot.py REPORT_FOLDER NEW_SVG [--preview NEW_PNG].
REPORT_FOLDER contains dev.json and hold.json. No labels or models are read.
"""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

MODELS = ("Qwen3-VL-8B-Instruct", "Qwen3.5-4B")
METHODS = (
    ("direct","Direct answer"),
    ("clear","Clarified question"),
    ("mask_query","Mask query view"),
    ("route","Three-mask contrast"),
    ("neighbor","Neighboring questions"),
    ("neighbor_joint","Neighbor + matching"),
    ("single","Single-view lookup"),
    ("single_joint","Lookup + matching"),
)

def render(folder, svg, preview=None):
    if svg.exists() or (preview and preview.exists()):
        raise FileExistsError("Choose new output paths")
    mpl.rcParams.update({"font.family":"DejaVu Sans","svg.fonttype":"none",
                         "svg.hashsalt":"mq14","axes.spines.top":False,
                         "axes.spines.bottom":False,"axes.spines.left":False,
                         "axes.spines.right":False})
    fig, axes = plt.subplots(1,2,figsize=(12.4,5.85))
    fig.subplots_adjust(left=.205,right=.964,bottom=.145,top=.763,wspace=.16)
    dark, mute = "#172e43", "#506377"
    fig.text(.038,.917,"MindCube Among    /    Which view supplies the answer?",
             fontsize=17,weight="bold",color=dark)
    fig.text(.038,.855,"Accuracy (%) averaged equally across option clusters. Both splits use training questions.",
             fontsize=10.7,color=mute)
    for ax, split, count, title in zip(axes, ("dev","hold"),(16,10),
            ("Development   /   256 questions","Held-out clusters   /   136 questions")):
        data = json.loads((folder/(split+".json")).read_bytes())
        assert data["split"]==split and set(MODELS)==set(data["models"])
        ax.set_title(title,loc="left",fontsize=12.2,color=dark,weight="bold",pad=11)
        ax.set_xlim(-1,110)
        ax.set_ylim(7.6,-.6)
        ax.set_xticks(range(0,101,25))
        ax.set_yticks([])
        ax.tick_params(axis="x",length=0,labelsize=9.4,colors=mute,pad=5)
        ax.axhspan(2.54,3.46,color="#fff2d7",zorder=0)
        for x in (0,25,50,75,100):
            ax.axvline(x,color="#94a4af" if x==25 else "#dce4e9",
                       linewidth=.95,linestyle="--" if x==25 else "-",zorder=1)
        for i,(key,name) in enumerate(METHODS):
            if split=="dev":
                ax.text(-5,i,name,ha="right",va="center",color=dark,fontsize=10.4,
                        weight="bold" if key=="route" else "normal")
            for j,(model,color,shape,offset) in enumerate(zip(MODELS,
                    ("#00645f","#4848aa"),("o","D"),(-.178,.178))):
                record=data["models"][model]
                assert len(record["cluster_sizes"])==count
                rate=100*record["methods"]["full"][key]["cluster_acc"]
                assert 0<=rate<=100
                ax.scatter([rate],[i+offset],marker=shape,s=34 if j==0 else 26,
                           color=color,zorder=4,label=model if not i else None)
                ax.text(rate+2.2,i+offset,f"{rate:.1f}",fontsize=8.9,
                        va="center",color=color,weight="bold")
    axes[0].legend(loc="center left",bbox_to_anchor=(0,.04),bbox_transform=fig.transFigure,
                   frameon=False,ncol=2,fontsize=10.3,borderaxespad=2.5,handletextpad=.25)
    fig.text(.585,.03,"Dashed line = uniform guess (25%)",fontsize=9.5,color=mute)
    fig.savefig(svg,format="svg",metadata={"Date":None})
    # Matplotlib leaves trailing spaces inside multi-line path data.
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")
    if preview:
        fig.savefig(preview,format="png",dpi=115)
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("svg",type=Path)
    parser.add_argument("--preview",type=Path)
    args = parser.parse_args()
    render(args.folder,args.svg,args.preview)
