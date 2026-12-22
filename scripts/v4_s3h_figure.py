"""Render a two-panel development figure from S3h aggregate files.

Usage: REPORT_DIR NEW_FIGURE_DIR. Write paper-sized vector PDF and a PNG
preview. Cross-check the real-image comparison, pair table and intervals.
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from v4_s3_assets import sha
from v4_s3_population import checked


def figure(root, dest):
    audit=root/'matched/audit.json'
    item=json.loads((root/'pairs.json').read_bytes())
    if item['audit']!=sha(audit):
        raise ValueError('different runs')
    scores=json.loads(checked(root/'matched/results.json',json.loads(audit.read_bytes())['results']))
    r=item['results']['3DSRBench/all/sympl']
    refs=[('S2 posterior',r['posterior']),('SymPL',r['control'])]
    if any(row['both']+row['one']+row['neither']!=r['n'] for _,row in refs):
        raise ValueError('pair coverage')
    def single(tag):
        return scores['3DSRBench/'+tag]['posterior_minus']['sympl']['delta']
    rows=[('All questions',single('all')),('Left / right',single('orientation_on_the_left')),
          ('Front / back',single('orientation_in_front_of')),('Both correct',r['both']),
          ('Neither correct',r['neither'])]
    plt.rcParams.update({'font.size':8.6,'font.family':'DejaVu Sans','pdf.fonttype':42})
    fig, (a,b) = plt.subplots(1,2,figsize=(7.45,2.78),gridspec_kw={'width_ratios':[1.05,1]})
    fig.subplots_adjust(left=.132,right=.968,top=.79,bottom=.235,wspace=.69)
    ink,teal,gray,rust='#173341','#14685F','#D9E3E5','#A34427'
    colors=[teal,gray,rust]
    a.set_title(f'(a)  Mirror pairs  (n = {r["n"]})',loc='left',pad=11,fontsize=10,weight='bold',color=ink)
    for y,(name,row) in enumerate(refs):
        start=0
        for j,key in enumerate(('both','one','neither')):
            n=row[key]
            a.barh(1-y,n,left=start,height=.56,color=colors[j],edgecolor='white',linewidth=.65)
            a.text(start+n/2,1-y,str(n),ha='center',va='center',weight='bold',color=ink if j==1 else 'white')
            start+=n
    a.set_yticks([1,0],['S2 posterior','SymPL'])
    a.set_xticks([])
    a.set_ylim(-.53,1.53)
    a.set_xlim(0,r['n'])
    a.legend(handles=[Patch(facecolor=c,label=t) for c,t in zip(colors,['Both','One','Neither'])],
             ncol=3,loc='upper center',bbox_to_anchor=(.48,-.04),handlelength=.98,
             handletextpad=.4,columnspacing=1.05,frameon=False,fontsize=8)
    b.set_title('(b)  S2 posterior minus SymPL',loc='left',pad=11,fontsize=10,weight='bold',color=ink)
    b.axvline(0,lw=1,color='#627D89',ls='--',zorder=-1)
    b.axhline(1.5,lw=.6,color='#B8C7CD')
    for y,(name,v) in enumerate(reversed(rows)):
        lo,hi=v['ci95_pp']
        point=v['net_pp']
        if not lo<=point<=hi:
            raise ValueError('unexpected interval')
        color=rust if y==0 else teal if y==1 else ink
        b.errorbar(point,y,xerr=[[point-lo],[hi-point]],fmt='o',ms=4,lw=1.35,capsize=2.5,color=color)
    b.set_yticks(range(5),[m for m,_ in reversed(rows)])
    b.set_ylim(-.53,4.53)
    b.set_xlim(-12,13)
    b.set_xticks([-10,-5,0,5,10])
    b.set_xlabel('Difference (percentage points)',labelpad=3,fontsize=8)
    for ax in (a,b):
        ax.tick_params(length=0,pad=5,labelcolor=ink)
        for spine in ax.spines.values():
            spine.set_visible(False)
    dest.mkdir(parents=True)
    for ext in ('png','pdf'):
        fig.savefig(dest/('mirror.'+ext),dpi=220,bbox_inches='tight',pad_inches=.07,
                    metadata={'CreationDate':None} if ext=='pdf' else None)
    plt.close(fig)


if __name__=='__main__':
    figure(*map(Path,sys.argv[1:]))
