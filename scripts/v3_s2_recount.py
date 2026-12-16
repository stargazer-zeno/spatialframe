"""Validate adapter membership and raw cyclic scores, seal S2, then score dev.

Usage: v3_s2_recount.py RUN REPORT. Reads R0 folds, S1 public IDs and
attested S1 dev baselines. Only the dev-scoring function loads dev labels.
"""
import argparse
from collections import Counter,defaultdict
import json
import math
import hashlib
import struct
from pathlib import Path

import numpy as np

from v3_s1_extract_and_baseline import checked,digest,save_new
from v3_s1_recount import METHODS,file_hash,paired_interval,require
from v3_s2_build_corpus import Inputs,R0,REPORT,S1
from v3_s2_train_and_forward import MODELS,images


def prediction(matrix,n):
    if len(matrix)!=n or any(len(line)!=n for line in matrix):
        raise ValueError('wrong cyclic dimensions')
    totals=[0.]*n
    for shift,line in enumerate(matrix):
        if not all(map(math.isfinite,line)):
            raise ValueError('nonfinite logits')
        weights=[math.exp(v-max(line)) for v in line]
        for j,p in enumerate(weights):
            totals[(j+shift)%n]+=p/sum(weights)
    return max(range(n),key=totals.__getitem__)


def unique(rows):
    ids={r['id']:r for r in rows}
    require(len(ids)==len(rows),'duplicate row')
    return ids


def preflight(run):
    inp=Inputs()
    train=unique(json.loads((run/'train_release.json').read_bytes()))
    ev=unique(json.loads((run/'eval.json').read_bytes()))
    frozen=json.loads(checked(R0/'train_5fold.json','afdf0fbcf2550377bc2dea7593c2ec93a3fef4d4dc050e1cdde0a4ef3169a00e'))
    native=unique(frozen)
    train_pixels=defaultdict(set)
    parents={}
    for r in train.values():
        f=native[r['source_id']]
        require((f['source_group'],f['fold'],f['image_sha256'])==(r['source_group'],r['fold'],r['assets'][0]['image_sha256']),'frozen identity')
        require(r['parent']==digest(('MirrorQA|train|'+f['id']).encode()),'parent mismatch')
        for a in r['assets']:
            train_pixels[inp.pixels[a['image_sha256']]].add(r['fold'])
        if r['frame']=='F_BODY':
            require(r['parent'] not in parents,'duplicate native question')
            parents[r['parent']]=r['id']
    require(len(parents)==2247 and len(train_pixels)==2247 and all(len(v)==1 for v in train_pixels.values()),'pixel folds')
    expected={r['id']+'-'+kind for r in inp.eval for kind in
              (['clean','side_flip','azimuth_flip','remove','wrong_box'] if (r['benchmark'],r['subset'])==('MirrorQA','dev') else ['clean'])}
    require(set(ev)==expected and len(ev)==12129,'evaluation denominator')
    baseline=inp.read("layouts.json")
    for r in ev.values():
        if r["kind"]=="clean":
            require(r["canvas_sha256"]==baseline[r["parent"]]["UP-SymPL"]["sha256"],"S1 clean canvas mismatch")
        require(all(inp.pixels[a['image_sha256']] not in train_pixels for a in r['assets']),'evaluation pixel overlap')
    eval_pixels={inp.pixels[a['image_sha256']] for r in ev.values() for a in r['assets']}
    derived=defaultdict(set)
    for r in train.values():
        require(len(r['assets'])==1,'non-training frame in corpus')
        if r['crops']:
            scene,_=images(run,r)
            h=hashlib.sha256(struct.pack('>II',*scene.size))
            h.update(scene.tobytes())
            key=h.hexdigest()
            derived[key].add(r['fold'])
            require(key not in eval_pixels and len(derived[key]|train_pixels.get(key,set()))==1,
                    'derived RGB leakage')
    require(all(len(folds)==1 for folds in derived.values()),'cross-fold crop pixels')
    receipt=dict(train_examples=len(train),source_groups=len({r['source_group'] for r in train.values()}),
                 native_pixels=len(train_pixels),derived_composites=len(derived),pixel_overlap=0,
                 cross_fold_pixels=0,eval_clean_matches_s1=len(inp.eval),
                 frames=dict(Counter(r['frame'] for r in train.values())),
                 folds=dict(Counter(r['fold'] for r in train.values())),
                 kinds=dict(Counter(r['kind'] for r in train.values())),
                 files={k:file_hash(run/k) for k in ('train_release.json','labels_release.json','corpus_release.json','eval.json')})
    interventions=defaultdict(list)
    for r in ev.values():
        if r['kind']!='clean':
            clean=ev[r['parent']+'-clean']
            require(clean['assets']==r['assets'] and clean['question']==r['question'] and
                    clean['options']==r['options'],'dev intervention changed the original task')
            interventions[r['kind']].append((r['applicable'],r['proposal']!=clean['proposal']))
    receipt['dev_interventions']={k:dict(n=len(v),applied=sum(a for a,_ in v),
                 proposal_changed=sum(b for _,b in v)) for k,v in interventions.items()}
    save_new(run/'preflight.json',receipt)
    return inp,train,ev


def audit(run):
    inp,train,ev=preflight(run)
    weights={}
    proofs={}
    files={k:file_hash(run/k) for k in ('train_release.json','labels_release.json','eval.json','corpus_release.json','protocol.json','preflight.json')}
    for model,seeds in MODELS.items():
        chunks=[]
        for fold,seed in [*((f,20261125) for f in range(5)),*((None,s) for s in seeds)]:
            tag=f'fold_{fold}' if fold is not None else f'seed_{seed}'
            root=run/'weights'/model/tag
            receipt=json.loads((root/'receipt.json').read_bytes())
            trained={k for k,r in train.items() if fold is None or r['fold']!=fold}
            ids=receipt['ids']
            require(len(ids)==len(trained) and set(ids)==trained and receipt['steps']==math.ceil(len(ids)/16),'training membership')
            fp=receipt['reload_vocab_sha256']
            require(len(fp)==2 and len(fp[0])==64 and fp[0]==fp[1] and receipt['reload_max_abs']==0,'reload equivalence')
            with np.load(root/'reload_logits.npz') as arrays:
                before,after=arrays['before'],arrays['after']
                require(before.shape==after.shape and before.ndim==2 and before.shape[0]==1 and before.shape[1]>10000
                        and before.dtype==after.dtype==np.float32 and np.isfinite(before).all()
                        and np.array_equal(before,after) and digest(before.tobytes())==fp[0],'raw reload replay')
            for name,sha in receipt['files'].items():
                require(file_hash(root/name)==sha,'weights changed')
            weights[model+'/'+tag]=dict(receipt=file_hash(root/'receipt.json'),weights=receipt['files']['adapter_model.safetensors'])
            ident=receipt['identity']
            require(ident['inputs']=={k:files[k] for k in ('train_release.json','labels_release.json','eval.json','corpus_release.json','protocol.json','preflight.json')} and ident['model']==model and ident['tag']==tag and ident['seed']==seed,'adapter input identity')
            p=run/'blind'/(model+'_'+tag+'.jsonl')
            predrec=json.loads(p.with_suffix('.receipt.json').read_bytes())
            require(predrec['identity']==dict(**ident,adapter=weights[model+'/'+tag]['receipt']),'forward adapter')
            raw=checked(p,predrec['sha256'])
            records=unique(list(map(json.loads,raw.splitlines())))
            population=ev if fold is None else {k:r for k,r in train.items() if k not in trained}
            require(set(records)==set(population) and len(records)==predrec['count'],'forward population')
            for k,r in records.items():
                prediction(r['logits'],len(population[k]['options']))
            for path in (p,p.with_suffix('.receipt.json')):
                files[str(path.relative_to(run))]=file_hash(path)
            if fold is not None:
                chunks.append(raw)
            proofs[model+'/'+tag]=dict(train=len(ids),forward=len(records),steps=receipt['steps'],reload_max_abs=0)
        oof=run/'blind'/('oof_'+model+'.jsonl')
        require(oof.read_bytes()==b''.join(chunks),'OOF merge')
        files[str(oof.relative_to(run))]=file_hash(oof)
    seal=dict(files=files,adapters=weights,heldout_gold_opened=False,dev_gold_opened=False,
              evaluation_questions=9905,dev_interventions=2224,training_examples=len(train))
    save_new(run/'blind/seal.json',seal)
    return inp,train,ev,seal,proofs


def vector_choice(matrix):
    """Independent column reordering before normalization and mean pooling."""
    z=np.asarray(matrix,dtype=np.float64)
    k=len(z)
    if z.shape!=(k,k) or not np.isfinite(z).all():
        raise ValueError('invalid logit matrix')
    cols=(np.arange(k)[None,:]-np.arange(k)[:,None])%k
    aligned=np.take_along_axis(z,cols,axis=1)
    exp=np.exp(aligned-aligned.max(axis=1,keepdims=True))
    return int((exp/exp.sum(axis=1,keepdims=True)).mean(axis=0).argmax())


def repeat_metrics(run,inp,train,ev,labels,gold,groups,reported_oof,reported_dev):
    """Replay all counts and CI bounds with an independent vectorized reducer."""
    uids=sorted(gold)
    names=sorted(set(groups.values()))
    group_ids=np.asarray([names.index(groups[k]) for k in uids])
    group_sizes=np.bincount(group_ids)
    draws=np.random.default_rng(20260920).integers(len(names),size=(2000,len(names)))
    sizes=group_sizes[draws].sum(axis=1)
    truth=np.asarray([gold[k] for k in uids])
    endpoints=0
    intervals=0
    def compare(delta,cell):
        nonlocal intervals
        sums=np.bincount(group_ids,weights=delta,minlength=len(names))
        lo,hi=np.percentile(sums[draws].sum(axis=1)/sizes,[2.5,97.5])
        require(np.allclose([delta.mean(),lo,hi],[cell['delta'],cell['lower'],cell['upper']],
                            atol=1e-12,rtol=0),'independent CI disagreement')
        intervals+=1
    for model,seeds in MODELS.items():
        folds=defaultdict(list)
        lines=(run/'blind'/('oof_'+model+'.jsonl')).read_bytes().splitlines()
        for z in map(json.loads,lines):
            r=train[z['id']]
            correct=int(vector_choice(z['logits'])==labels[r['id']])
            cells=['all','fold_'+str(r['fold']),r['frame'],r['kind'],
                   r['frame']+('/clean' if r['kind']=='clean' else '/fault')]
            for key in cells:
                folds[key].append(correct)
        for key,values in folds.items():
            cell=reported_oof[model][key]
            require((cell['correct'],cell['n'])==(sum(values),len(values)),'independent OOF cell')
            endpoints+=1
        name=inp.read('blind/'+model+'.receipt.json')['path']
        base={}
        for z in map(json.loads,checked(S1/name,inp.seals[name]).splitlines()):
            if z['id'] in gold:
                base[z['id']]=[np.asarray(z[m]['probabilities']).mean(axis=0).argmax() for m in METHODS]
        baseline={m:(np.asarray([base[k][j] for k in uids])==truth).astype(float) for j,m in enumerate(METHODS)}
        all_seeds=defaultdict(list)
        for seed in seeds:
            answers=defaultdict(dict)
            path=run/'blind'/f'{model}_seed_{seed}.jsonl'
            for z in map(json.loads,path.read_bytes().splitlines()):
                r=ev[z['id']]
                if r['parent'] in gold:
                    answers[r['kind']][r['parent']]=vector_choice(z['logits'])
            hit={kind:(np.asarray([pred[k] for k in uids])==truth).astype(float) for kind,pred in answers.items()}
            for kind,vec in hit.items():
                cell=reported_dev[model]['by_seed'][seed][kind]
                require((cell['correct'],cell['n'])==(int(vec.sum()),len(uids)),'independent dev count')
                endpoints+=1
                compare(vec-hit['clean'],cell['paired_vs_own_clean'])
                for m,baseline_hits in baseline.items():
                    compare(vec-baseline_hits,cell['paired_vs_clean_S1'][m])
                all_seeds[kind].append(vec)
        means={kind:np.mean(matrix,axis=0) for kind,matrix in all_seeds.items()}
        for kind,vec in means.items():
            cell=reported_dev[model]['mean_over_seeds'][kind]
            require(abs(cell['mean_accuracy']-vec.mean())<1e-12,'seed-mean dev accuracy')
            compare(vec-means['clean'],cell['paired']['own_clean'])
            for m,baseline_hits in baseline.items():
                compare(vec-baseline_hits,cell['paired'][m])
            endpoints+=1
    return dict(accuracy_cells=endpoints,paired_intervals=intervals,
                ci_absolute_tolerance=1e-12,bootstrap_groups=len(names))


def write_summary(report,train,oof,dev):
    lines=['','## 实测结果','',
           f'两个基座各覆盖 {len(train):,} 条折外记录。下表为对齐循环概率后的池化准确率。','',
           '| 基座 | OOF 全部 | Body | Camera | Allo | XView |',
           '|---|---:|---:|---:|---:|---:|']
    for model in MODELS:
        cells=[oof[model][k] for k in ('all','F_BODY','F_CAM','F_ALLO','F_XVIEW')]
        lines.append('| '+model+' | '+' | '.join(f"{c['correct']}/{c['n']} ({c['accuracy']:.2%})" for c in cells)+' |')
    lines+=['','开发集每个条件均保留 556 道。同一来源和全部部署种子一起重采样，区间为配对 95% bootstrap CI。','',
            '| 基座 | 条件 | 双流准确率 | 对清洁 Direct 差值 [95% CI]，百分点 | 对本模型清洁差值 [95% CI]，百分点 |',
            '|---|---|---:|---:|---:|']
    def interval(c):
        return f"{100*c['delta']:+.2f} [{100*c['lower']:+.2f}, {100*c['upper']:+.2f}]"
    for model in MODELS:
        for kind in ('clean','remove','side_flip','azimuth_flip','wrong_box'):
            cell=dev[model]['mean_over_seeds'][kind]
            lines.append(f"| {model} | {kind} | {cell['mean_accuracy']:.2%} | "+
                         interval(cell['paired']['Direct-Cyclic'])+' | '+interval(cell['paired']['own_clean'])+' |')
    lines+=['','各基座按种子对 S1 纯画布与 SymPL-Det 的配对差值见 [dev_metrics.json](dev_metrics.json)。',
            '分折、分参考系与故障准确率见 [training_audit.json](training_audit.json)。',
            '实际权重和前向文件摘要见 [seal.json](seal.json)，独立重算覆盖见 [independent_recount.json](independent_recount.json)。','']
    path=report/'README.md'
    before=path.read_text()
    suffix='\n'.join(lines)
    if '## 实测结果' in before:
        require(before.endswith(suffix),'existing report differs')
    else:
        path.write_text(before+suffix)


def score(run,report):
    require(file_hash(run/'protocol.json')==file_hash(report/'protocol.json'),'protocol identity')
    inp,train,ev,seal,proofs=audit(run)
    save_new(report/'seal.json',seal)
    labels=json.loads(checked(run/'labels_release.json',seal['files']['labels_release.json']))
    require(set(labels)==set(train),'training label coverage')
    dev={r['id']:r for r in inp.eval if (r['benchmark'],r['subset'])==('MirrorQA','dev')}
    groups={k:r['source_group'] for k,r in dev.items()}
    path=REPORT.parents[1]/'data/annotations/native_official_v3'
    native=(path/'manifest.json')
    gold={digest(('MirrorQA|dev|'+r['id']).encode()):ord(r['answer'])-65 for r in map(json.loads,
          checked(path/'val_gold.jsonl',json.loads(native.read_bytes())['outputs']['val_gold.jsonl']).splitlines())}
    require(set(gold)==set(dev) and len(gold)==556,'dev label identity')
    def fraction(x):
        return dict(correct=sum(x),n=len(x),accuracy=sum(x)/len(x))
    out={}
    oof={}
    for model,seeds in MODELS.items():
        cells=defaultdict(list)
        for line in (run/'blind'/('oof_'+model+'.jsonl')).open():
            rec=json.loads(line)
            r=train[rec['id']]
            hit=prediction(rec['logits'],len(r['options']))==labels[r['id']]
            for cell in ('all','fold_'+str(r['fold']),r['frame'],r['kind'],
                         r['frame']+'/'+('clean' if r['kind']=='clean' else 'fault')):
                cells[cell].append(hit)
        oof[model]={k:fraction(v) for k,v in cells.items()}
        p=inp.read('blind/'+model+'.receipt.json')['path']
        base={r['id']:{m:r[m]['prediction'] for m in METHODS} for r in map(json.loads,checked(S1/p,inp.seals[p]).splitlines()) if r['id'] in dev}
        by_seed={}
        seed_hits=defaultdict(list)
        for seed in seeds:
            preds=defaultdict(dict)
            for line in (run/'blind'/f'{model}_seed_{seed}.jsonl').open():
                z=json.loads(line)
                r=ev[z['id']]
                if r['parent'] in dev:
                    preds[r['kind']][r['parent']]=prediction(z['logits'],len(r['options']))
            by_seed[seed]={}
            for kind,pred in preds.items():
                require(set(pred)==set(gold),'dev view coverage')
                hits={k:int(v==gold[k]) for k,v in pred.items()}
                seed_hits[kind].append(hits)
                ci={}
                for m in METHODS:
                    diff={k:x-int(base[k][m]==gold[k]) for k,x in hits.items()}
                    ci[m]=paired_interval(diff,groups)
                clean_delta={k:value-int(preds['clean'][k]==gold[k]) for k,value in hits.items()}
                by_seed[seed][kind]=dict(paired_vs_own_clean=paired_interval(clean_delta,groups),**fraction(list(hits.values())),paired_vs_clean_S1=ci,
                     applied=sum(ev[k+'-'+kind]['applicable'] for k in gold))
        averages={kind:{uid:sum(h[uid] for h in records)/len(records) for uid in gold}
                  for kind,records in seed_hits.items()}
        combined={}
        for kind,hits in averages.items():
            differences={m:{uid:value-int(base[uid][m]==gold[uid]) for uid,value in hits.items()} for m in METHODS}
            differences['own_clean']={uid:value-averages['clean'][uid] for uid,value in hits.items()}
            combined[kind]=dict(questions=len(gold),seeds=len(seeds),mean_accuracy=sum(hits.values())/len(gold),
                                paired={k:paired_interval(v,groups) for k,v in differences.items()})
        out[model]=dict(by_seed=by_seed,mean_over_seeds=combined)
    save_new(report/'training_audit.json',dict(adapters=proofs,oof=oof))
    save_new(report/'dev_metrics.json',out)
    checked_metrics=repeat_metrics(run,inp,train,ev,labels,gold,groups,oof,out)
    save_new(report/'independent_recount.json',dict(replayed=checked_metrics,source_groups=len({r['source_group'] for r in train.values()}),
             train_pixels=2247,overlap=0,fold_crossings=0,adapters=len(proofs),oof_rows=len(train),
             dev=556,seal_sha256=file_hash(run/'blind/seal.json'),outputs={k:file_hash(report/k) for k in
             ('training_audit.json','dev_metrics.json')}))
    write_summary(report,train,oof,out)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('report',type=Path)
    parser.add_argument('--preflight',action='store_true')
    args=parser.parse_args()
    if args.preflight:
        preflight(args.run)
    else:
        score(args.run,args.report)
