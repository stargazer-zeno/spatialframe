"""Render Figures 1–4 from indexed RGB, sealed predictions and metric geometry.

Run in spatialframe Python. PDF retains vector type and charts, PNG is sampled at 300 dpi.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

from build_symguard_paper import (PAPER, ROOT, DIRS, DIRECT, DET, GEO, DUAL, BAL,
                                 FULL, HIGH, SHORT, FAULTS, read)

NAVY, ORANGE, GREEN, RED, GREY = '#1F4E79','#D95F02','#1B9E77','#B2182B','#4B5563'
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':GREY})
os.environ['SOURCE_DATE_EPOCH']='1797465600'


def checked(path, digest):
    data=Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest()!=digest:
        raise ValueError(f'Asset fingerprint mismatch for {Path(path).name}')
    return data


def raster(case, key):
    if key=='rgb':
        images=[Image.open(io.BytesIO(checked(a['path'],a['sha256']))).convert('RGB') for a in case['assets']]
        if len(images)==1:
            return images[0]
        views=[im.resize((round(240*im.width/im.height),240)) for im in images]
        combined=Image.new('RGB',(sum(i.width for i in views)+4*(len(views)-1),240),'white')
        x=0
        for view in views:
            combined.paste(view,(x,0))
            x+=view.width+4
        return combined
    field,sha=('det_canvas','det_sha256') if key=='det' else ('canvas','canvas_sha256')
    return Image.open(io.BytesIO(checked(case[field],case[sha]))).convert('RGB')


def place(fig, rect, im):
    ax=fig.add_axes(rect)
    ax.imshow(im)
    ax.axis('off')
    return ax


def label(fig,x,y,s,color=GREY,size=11,bold=False,align='left'):
    return fig.text(x,y,s,fontsize=size,color=color,ha=align,va='center',
             weight='bold' if bold else 'normal')


def card(fig,x,y,width,height,fill='#F7F9FB'):
    fig.add_artist(FancyBboxPatch((x,y),width,height,transform=fig.transFigure,
                   boxstyle='round,pad=0.002,rounding_size=0.010',linewidth=.55,
                   edgecolor='#D7DFE5',facecolor=fill,zorder=-2))


def answer(case, arm):
    p=case['methods'][arm]['prediction'][0]
    correct=p==case['gold']
    return ('✓ ' if correct else '✗ ')+case['options'][p], GREEN if correct else RED


def teaser(cases,metrics):
    fig=plt.figure(figsize=(12,3.72))
    for j,(i,title,question) in enumerate([(5,'(a)  Grounding the boxed referent','Which object is closer to the red-boxed car?'),
                              (12,'(b)  Vetoing a reversed heading','Facing the water dispenser or the skateboard?')]):
        x=.012+.50*j
        c=cases[i]
        card(fig,x-.006,.085,.48,.90)
        label(fig,x,.95,title,NAVY,14,True)
        label(fig,x,.86,question)
        for k,(key,name) in enumerate([('rgb','RGB'),('det','Det'),('up','UP-SymPL')]):
            xx=x+.159*k
            place(fig,[xx,.37,.152,.42],raster(c,key))
            label(fig,xx+.076,.33,name,NAVY,10,True,'center')
        s,col=answer(c,DET)
        label(fig,x,.20,'Det   '+s,col,12,True)
        s,col=answer(c,BAL)
        label(fig,x+.19,.20,'Balanced   '+s,col,12,True)
        label(fig,x,.12,('Ambiguous instances → return RGB' if i==5 else
                         f"Azimuth +180°   ·   3D call   ·   margin {c['m_proj']:.3f}   ·   dual veto"),size=10)
    pieces=[]
    for model,m in metrics.items():
        u=m['cells']['Micro9349']
        pieces.append('{}   {:+.2f} / {:+.2f} pp   ·   {:.1f}% saved'.format('7B' if '7B' in model else '4B',
            *(100*u['differences'][BAL+' vs '+a]['delta'] for a in [DIRECT,DET]),100*u['methods'][BAL]['saved_per_tier2']))
    label(fig,.012,.035,'(c)  vs RGB / Det     '+ '       |       '.join(pieces),NAVY,12,True)
    return fig


def router(case):
    sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
    import torch
    from mirrorframe.symguard_rl_v3 import pre_observation,Policy
    from v3_s3_symguard_rl import inputs,kmaximum,S1
    run=Path(read(3,'seal')['run'])
    row=next(r for r in inputs('eval') if r['id']==case['id'])
    s1=read(1,'blind_seal')['files']
    file=next(k for k in s1 if k.startswith('blind/attempts/'+case['model']))
    raw=next(r for r in map(json.loads,checked(S1/file,s1[file]).splitlines()) if r['id']==case['parent'])
    pre=pre_observation(row,raw[DIRECT]['probabilities'],kmaximum())[-1]
    folder=run/'policies'/case['model']/str(case['selection_seed'])
    weights=torch.load(folder/('-1_'+BAL+'.pt'),map_location='cpu',weights_only=True)
    shape={k:np.empty((1,weights[v+'.0.weight'].shape[1])) for k,v in
           [('pre','route'),('post1','heads.0'),('post2','heads.1')]}
    net=Policy(shape)
    net.load_state_dict(weights)
    bias=json.loads((folder/'selection.json').read_bytes())['-1']['points'][BAL][-1]
    logits=net.route(torch.tensor(pre,dtype=torch.float32))-torch.tensor([0.,.25*bias,bias])
    probs=logits.softmax(0).detach().numpy()
    assert probs.argmax()==case['methods'][BAL]['action'][0]
    return probs


def architecture(cases):
    c=cases[1]
    img=raster(c,'rgb')
    h=c['assets'][0]['sha256']
    run=Path(read(1,'seal')['run'])
    stem=run/'geometry'/h[:2]/h
    hashes=json.loads((run/'geometry_seal.json').read_bytes())[h]
    obj=json.loads(checked(stem.with_suffix('.json'),hashes['objects']))['objects'][0]
    depth=np.load(io.BytesIO(checked(stem.with_suffix('.npz'),hashes['depth'])))['depth']
    fig=plt.figure(figsize=(12,6.1))
    for x,w in [(.004,.575),(.59,.405)]:
        card(fig,x,.485,w,.51)
        card(fig,x,.015,w,.45)
    label(fig,.01,.96,'1   Resolve the frame and select a tool',NAVY,15,True)
    rgb_ax=place(fig,[.012,.55,.18,.32],img)
    marks=np.asarray(obj['landmarks'])
    for left,right in [(5,6),(11,12)]:
        rgb_ax.plot(marks[[left,right],0],marks[[left,right],1],'-o',ms=2,lw=1,color=ORANGE)
    rgb_ax.set_xlim(0,img.width)
    rgb_ax.set_ylim(img.height,0)
    label(fig,.198,.80,'Camera  /  allocentric\nBody  /  cross-view',NAVY,12,True)
    label(fig,.195,.615,'Question + cyclic RGB')
    ax=fig.add_axes([.41,.62,.14,.23])
    probs=router(c)
    ax.bar(['skip','2D','3D'],probs,color=[GREY,ORANGE,GREEN])
    ax.set_ylim(0,1)
    ax.set_title('Pre-call policy',fontsize=11)
    label(fig,.596,.96,'2   Measure depth and heading',NAVY,15,True)
    ax=fig.add_axes([.604,.58,.15,.30])
    im=ax.imshow(depth,cmap='magma',vmax=np.nanpercentile(depth,97))
    ax.axis('off')
    fig.colorbar(im,ax=ax,fraction=.05,pad=.02).ax.set_title('m',fontsize=9)
    ax=fig.add_axes([.802,.58,.167,.29],projection='polar')
    p=np.asarray(obj['oa']['p_oa'])
    theta=np.linspace(0,2*np.pi,len(p),endpoint=False)
    ax.fill(theta,p,color=NAVY,alpha=.65)
    ax.plot([obj['fusion']['mu_fuse']]*2,[0,p.max()],color=ORANGE,lw=2)
    ax.set_yticks([])
    ax.set_xticks(np.arange(4)*np.pi/2,['0°','90°','180°','270°'])
    label(fig,.60,.515,'Depth Pro',size=10)
    label(fig,.80,.505,'OA + fused torso axis',size=10)
    label(fig,.01,.435,'3   Project the queried relation',NAVY,15,True)
    for j,(idx,name) in enumerate([(1,'Directional'),(12,'Facing / radial'),(9,'Articulated')]):
        x=.01+.185*j
        place(fig,[x,.10,.175,.27],raster(cases[idx],'up'))
        label(fig,x+.086,.056,f"{name}   m = {cases[idx]['m_proj']:.2f}",size=10,align='center')
    label(fig,.595,.435,'4   Restrict the answer set',NAVY,15,True)
    label(fig,.61,.315,'Singleton independent of posterior',GREEN,12,True)
    label(fig,.61,.25,'→  Skip dual VLM   ·   identical answer')
    label(fig,.61,.155,'Residual conflict or uncertain projection',ORANGE,12,True)
    label(fig,.61,.09,'→  RGB + layout   →   masked arbiter')
    return fig


def matrix(cases):
    fig=plt.figure(figsize=(12,6.4))
    cols=[(1,'3DSRBench','Is the sign ahead of\nthe man or behind him?'),(3,'COMFORT','Is the ball to the right\nfrom the dog’s viewpoint?'),
          (5,'CV-Bench','Which object is closer\nto the red-boxed car?'),(7,'BLINK','Does the camera move\nleft or right?'),
          (9,'P5 body','Which arm does the\nplayer use to shoot?')]
    for j,(idx,name,question) in enumerate(cols):
        x=.007+j*.2
        c=cases[idx]
        card(fig,x-.004,.014,.19,.97)
        label(fig,x+.095,.96,name,NAVY,14,True,'center')
        header=label(fig,x+.095,.875,question,size=10,align='center')
        box=header.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        if not x-.003<=box.x0<box.x1<=x+.188:
            raise ValueError('Question exceeds qualitative column: '+name)
        place(fig,[x,.61,.189,.205],raster(c,'rgb'))
        s,col=answer(c,DIRECT)
        label(fig,x+.095,.58,'RGB  '+s,col,11,True,'center')
        place(fig,[x,.365,.189,.18],raster(c,'det'))
        s,col=answer(c,DET)
        label(fig,x+.095,.337,'Det  '+s,col,11,True,'center')
        place(fig,[x,.12,.189,.18],raster(c,'up'))
        s,col=answer(c,BAL)
        label(fig,x+.095,.087,'Balanced  '+s,col,11,True,'center')
        a=c['methods'][BAL]
        label(fig,x+.095,.035,f"a{a['action'][0]}   m {c['m_proj']:.2f}   exit {a['early_exit'][0]}",size=10,align='center')
    return fig


def mechanisms(metrics,latency):
    fig,axes=plt.subplots(1,3,figsize=(14,4.15),gridspec_kw={'width_ratios':[1,1.35,1.15]})
    fig.subplots_adjust(left=.055,right=.99,top=.82,bottom=.25,wspace=.44)
    ax=axes[0]
    buckets=next(iter(metrics.values()))['error_buckets']
    names=['entity','heading','boundary','residual']
    x=np.arange(4)
    right=ax.twinx()
    for j,a in enumerate([DET,DUAL,BAL]):
        rec=[buckets[n]['methods'][a] for n in names]
        xx=x+(j-1)*.25
        rem=[r['remaining'] for r in rec]
        ax.bar(xx,rem,.23,color=[GREY,NAVY,GREEN][j],label=SHORT[a])
        ax.bar(xx,[r['new_errors'] for r in rec],.23,bottom=rem,color=ORANGE,label='New' if j==1 else None)
        if j:
            right.plot(xx,[100*r['reduction_on_original_errors'] for r in rec],':o',ms=3,color=[GREY,NAVY,GREEN][j])
    right.set_ylim(0,100)
    right.set_ylabel('Original errors repaired (%)',fontsize=9)
    ax.set_xticks(x,['Entity','Heading','Boundary','Residual'],rotation=20)
    ax.set_ylabel('Errors across seeds')
    ax.legend(loc='upper left',ncol=2,fontsize=8)
    ax.set_title('(a)  Error turnover · 7B',loc='left',fontweight='bold',color=NAVY)
    ax=axes[1]
    cells=list(metrics.values())[1]['cells']
    for j,(arm,color) in enumerate(zip([DIRECT,DET,GEO,BAL],[GREY,ORANGE,NAVY,GREEN])):
        vals=[100*cells['3D300/'+k]['methods'][arm]['accuracy'] for k in FAULTS]
        ax.plot(range(5),vals[:5],'-o',color=color,label=SHORT[arm],ms=4)
        ax.bar(np.arange(5,8)+(j-1.5)*.19,vals[5:],.17,color=color)
    ax.set_xticks(range(8),['0°','45°','90°','135°','180°','Depth','Box','Off'],rotation=28)
    ax.set_ylabel('Accuracy (%)')
    ax.legend(ncol=2,fontsize=8,loc='lower left')
    ax.set_title('(b)  Sensor interventions · 4B',loc='left',fontweight='bold',color=NAVY)
    ax=axes[2]
    trials=[json.loads(l) for l in (DIRS[5]/'trials.jsonl').read_bytes().splitlines()]
    pts=latency['pareto']
    for arm,color,offset in [(DIRECT,GREY,(3,6)),(DET,ORANGE,(-5,7)),(BAL,GREEN,(-50,7)),(FULL,RED,(3,6)),(HIGH,NAVY,(0,-14))]:
        rows=[r for r in trials if r['arm']==arm]
        groups=np.unique([r['source_group'] for r in rows])
        v=[[r['t_total_ms'] for r in rows if r['source_group']==g] for g in groups]
        draws=np.random.default_rng(20260920).integers(len(v),size=(2000,len(v)))
        lo,hi=np.quantile(np.array(list(map(sum,v)))[draws].sum(1)/np.array(list(map(len,v)))[draws].sum(1),[.025,.975])
        ms=pts[arm]['mean_ms']
        acc=100*pts[arm]['accuracy_9349']
        ax.errorbar(ms,acc,xerr=[[ms-lo],[hi-ms]],fmt='o',color=color,capsize=3)
        ax.annotate(SHORT[arm],(ms,acc),xytext=offset,textcoords='offset points',fontsize=9)
    ax.plot([pts[a]['mean_ms'] for a in [DIRECT,BAL]],[100*pts[a]['accuracy_9349'] for a in [DIRECT,BAL]],':',color=GREEN)
    ax.set_ylim(55,79)
    ax.set_ylabel('Union accuracy (%), first seed')
    ax.set_xlabel('Staged compute excl. load (ms)')
    ax.set_title('(c)  Accuracy and time · 4B',loc='left',fontweight='bold',color=NAVY)
    cam=latency['metrics']['F_CAM'][BAL]['compared_to'][DET]['speedup']
    overall=latency['metrics']['all'][BAL]['compared_to'][FULL]['speedup']
    gain=100*(pts[BAL]['accuracy_9349']-pts[DET]['accuracy_9349'])
    label(fig,.685,.055,f'CAM {cam:.2f}× vs Det   ·   {overall:.3f}× vs Full   ·   {gain:+.2f} pp vs Det',NAVY,9)
    for ax in axes:
        ax.grid(axis='y',alpha=.16)
    return fig


def render(out=PAPER):
    cases=read(4,'qualitative_cases')
    metrics=read(4,'metrics')
    lat=read(5,'latency_metrics')
    dest=out/'figures'
    dest.mkdir(parents=True,exist_ok=True)
    for name,fig in [('fig1_teaser',teaser(cases,metrics)),('fig2_architecture',architecture(cases)),
                     ('fig3_qualitative_matrix',matrix(cases)),('fig4_mechanisms',mechanisms(metrics,lat))]:
        fig.savefig(dest/(name+'.pdf'))
        fig.savefig(dest/(name+'.png'),dpi=300)
        plt.close(fig)


if __name__=='__main__':
    render(Path(sys.argv[1]) if len(sys.argv)>1 else PAPER)
