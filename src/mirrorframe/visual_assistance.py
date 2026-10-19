"""Versioned dense observation adapter and seven same-geometry representations.

Runtime callers supply only PIL pixels and the current question to DenseLocator.
The unchanged v3 selection executes once; RTMW output is captured without a
second prediction. render consumes automatic records, never reviewed fields.
"""
import math
import time
from pathlib import Path
from PIL import ImageDraw
from .query_repair_v3 import AutomaticLocatorV3
from .fixed_tools import RULES
from .io import sha256

VARIANTS=('C0','T','V1','V2','V3','V4','VT')
EDGES=((5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16))


class DenseLocator(AutomaticLocatorV3):
    """Keep legacy choices exactly; retain real pose arrays outside model inputs."""
    def __call__(self,image,question):
        original=self.pose
        captured=[]
        def capture(*args,**kwargs):
            result=original(*args,**kwargs)
            captured.append(result)
            return result
        self.pose=capture
        try:record=super().__call__(image,question)
        finally:self.pose=original
        record.update(version='visual_assistance_v1',evidence_verified=False,dense_points=[],edges=[])
        if captured:
            points,scores=captured[0]
            record['raw_pose']=dict(points=points.tolist(),scores=scores.tolist())
            w,h=image.size
            for j in range(5,17):
                pos=[float(v) for v in points[0,j]];score=float(scores[0,j])
                valid=all(math.isfinite(v) for v in pos+[score]) and score>=RULES['joint_threshold'] and 0<=pos[0]<=w and 0<=pos[1]<=h
                record['dense_points'].append(dict(index=j,position=pos if valid else None,score=score if math.isfinite(score) else None,available=valid))
            available={p['index'] for p in record['dense_points'] if p['available']}
            record['edges']=[list(edge) for edge in EDGES if set(edge)<=available]
        if record['status']=='ok':failure=None
        elif record.get('query_trace',{}).get('status')!='ok':failure='query_unavailable'
        elif captured or any(c['tool']=='pose_anchors' for c in record['calls']):failure='pose_missing'
        else:failure='detection_failed'
        record['failure_kind']=failure
        return record


def geometry(record):
    if record.get('version')!='visual_assistance_v1' or record.get('is_gold') is not False:
        raise ValueError('versioned automatic record required')
    if record['status']!='ok':return None
    obs=record['observations']
    return dict(target_box=obs['target_box'],subject_box=obs['subject_box'],anonymous_anchors=obs['anonymous_anchors'])


def coordinate_text(g):
    import json
    return '像素坐标，原点在图像左上，x向右、y向下：'+json.dumps(g,ensure_ascii=False,sort_keys=True,separators=(',',':'))


def render(image,record,variant,output):
    """Require full sparse geometry for assistance; extra dense joints may be absent."""
    if variant not in VARIANTS:raise ValueError('unknown representation')
    started=time.perf_counter();g=geometry(record);im=image.copy();fallback=variant!='C0' and g is None
    meta=dict(variant=variant,fallback=fallback,coordinates='',point_positions=[],edges=[],failure_kind=record.get('failure_kind') if fallback else None)
    try:
        if g and variant!='C0':
            if variant in ('T','VT'):meta['coordinates']=coordinate_text(g)
            if variant not in ('T',):
                draw=ImageDraw.Draw(im)
                draw.rectangle(g['subject_box'],outline='#2780e3',width=2)
                draw.rectangle(g['target_box'],outline='#ffab00',width=3)
                points=[]
                if variant in ('V2','V3','V4','VT'):points=list(g['anonymous_anchors'])
                if variant in ('V3','V4'):
                    for p in record['dense_points']:
                        if p['available'] and p['position'] not in points:points.append(p['position'])
                if variant=='V4':
                    by_id={p['index']:p['position'] for p in record['dense_points'] if p['available']}
                    for a,b in record['edges']:
                        draw.line([tuple(by_id[a]),tuple(by_id[b])],fill='#00c898',width=2)
                        meta['edges'].append([by_id[a],by_id[b]])
                for x,y in points:draw.ellipse((x-3,y-3,x+3,y+3),fill='#00c898')
                meta['point_positions']=points
        Path(output).parent.mkdir(parents=True,exist_ok=True)
        im.save(output)
    except Exception as exc:
        image.save(output)
        meta.update(fallback=True,failure_kind='render_failed',error=repr(exc),coordinates='',point_positions=[],edges=[])
    meta.update(image=str(output),image_sha256=sha256(output),render_seconds=time.perf_counter()-started)
    return meta
