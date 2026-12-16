"""Ground additional public BLINK predicates and marked points against the existing full-image depth.

Called after the image cache is sealed. The sparse overlay contains only new
object records and term bindings. It never recomputes a full depth map.
"""
from collections import defaultdict
from functools import lru_cache
import io
import json

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from mirrorframe.depth_3d_local import project_box
from mirrorframe.spatial_grammar_v3 import parse_spatial_query
from mirrorframe.tool_recovery_v5 import nms
from v3_s1_baselines import population,rgb
from v3_s1_extract_and_baseline import checked,save_new
from v3_s1_perception import stack,object_observation,pose_category,pose_observation


def normalize(mask):
    y,x = np.where(mask)
    if not len(x):
        return None
    glyph = mask[y.min():y.max()+1,x.min():x.max()+1].astype('uint8')
    return cv2.resize(glyph,(15,20),interpolation=cv2.INTER_NEAREST).astype(bool)


@lru_cache(maxsize=1)
def templates():
    result = defaultdict(list)
    for name in ('DejaVuSans.ttf','DejaVuSans-Bold.ttf','LiberationSans-Regular.ttf'):
        for size in (9,12,15,18):
            try:
                font = ImageFont.truetype(name,size)
            except OSError:
                continue
            for letter in 'AB':
                im = Image.new('L',(32,32))
                ImageDraw.Draw(im).text((2,1),letter,font=font,fill=255)
                result[letter].append(normalize(np.array(im)>112))
    return result


def read_markers(image):
    """Match printed A/B glyphs above red rings; ambiguous identities abstain."""
    cols = np.array(image,dtype=np.int16)
    gray = cv2.cvtColor(cols.astype('uint8'),cv2.COLOR_RGB2GRAY)
    red = (cols[:,:,0]>150)&(cols[:,:,0]-cols[:,:,1]>65)&(cols[:,:,0]-cols[:,:,2]>65)
    _,_,stats,centers = cv2.connectedComponentsWithStats(red.astype('uint8'))
    found = defaultdict(list)
    for (_,_,w,h,area),(x,y) in zip(stats[1:],centers[1:]):
        if min(w,h)<7 or max(w,h)>45 or not .75<w/h<1.33 or not .27<area/(w*h)<.88:
            continue
        left,right = max(0,round(x-.7*w)),min(image.width,round(x+.7*w)+1)
        top,bottom = max(0,round(y-2.6*h)),max(0,round(y-.55*h))
        crop = gray[top:bottom,left:right]
        if crop.size==0:
            continue
        _,_,chars,_ = cv2.connectedComponentsWithStats((crop>155).astype('uint8'))
        for u,v,cw,ch,_ in chars[1:]:
            if not (.25*w<cw<=w and .35*h<ch<=1.2*h) or abs(left+u+cw/2-x)>.28*w:
                continue
            block = crop[max(0,v-2):v+ch+2,max(0,u-2):u+cw+2]
            if np.mean(block<75)<.45:
                continue
            glyph = normalize(crop[v:v+ch,u:u+cw]>155)
            scores = sorted((min(np.mean(glyph!=t) for t in variants),l) for l,variants in templates().items())
            if scores[0][0]>.27 or scores[1][0]-scores[0][0]<.025:
                continue
            found[scores[0][1]].append((scores[0][0],float(x),float(y)))
    points = {}
    for letter in 'AB':
        items = sorted(found[letter])
        if items and (len(items)==1 or items[1][0]-items[0][0]>.035):
            points['point '+letter] = items[0][1:]
    return points


def supplement(run,report):
    from v3_s1_recount import index_depth
    depth_aliases = index_depth(run,report)['interchangeable_depth']
    seal = json.loads((run/'geometry_seal.json').read_bytes())
    folder = run/'supplement'
    folder.mkdir()
    models = None
    receipt = {}
    by_image = defaultdict(list)
    image_refs = {}
    for r in population(report):
        if not r['benchmark'].startswith(('MirrorQA','P5')):
            for asset in [r,*r['extra_images']]:
                by_image[asset['image_sha256']].append(r)
                image_refs[asset['image_sha256']] = asset
    for key,rows in sorted(by_image.items()):
        base = seal[key].get('key',key)
        cache = json.loads(checked(run/'geometry'/base[:2]/(base+'.json'),seal[key]['objects']))
        terms = set()
        for r in rows:
            spec = parse_spatial_query(r)
            terms.update(n for n in [spec.ref_entity,*spec.target_entities] if n and n!='camera')
        needs = terms-cache['detections'].keys()
        points = any(r['subset']=='Relative_Depth' for r in rows)
        changed = {i:pose_category(obj['label']) for i,obj in enumerate(cache['objects'])
                   if pose_category(obj['label'])!=obj['category']}
        if not needs and not points and not changed:
            continue
        image = rgb(image_refs[key])
        depth_key = depth_aliases.get(key,key)
        source = seal[depth_key].get('key',depth_key)
        path = run/'geometry'/source[:2]/(source+'.npz')
        with np.load(io.BytesIO(checked(path,seal[depth_key]['depth']))) as data:
            depth,focal = data['depth'],float(data['f_px'])
        posture = {}
        for i,category in changed.items():
            obj = cache['objects'][i]
            if models is None and category!='object':
                models = stack()
            locator,animal = models[2:] if models else (None,None)
            owner = dict(box=obj['box'],label=obj['label'])
            posture[str(i)] = pose_observation(image,depth,focal,owner,obj,obj['oa'],locator,animal)
        objects, detections = [],{}
        for name in sorted(needs-{'point A','point B'}):
            if models is None:
                models = stack()
            detections[name] = []
            for owner in nms(models[2].detect(image,name+'.'),*image.size):
                obj = object_observation(image,depth,focal,owner,models)
                if obj is not None:
                    detections[name].append(len(cache['objects'])+len(objects))
                    objects.append(obj)
        if points:
            markers = read_markers(image)
            for name in ('point A','point B'):
                detections[name] = []
                if name in markers:
                    x,y = markers[name]
                    box = [x-2,y-2,x+3,y+3]
                    pos = project_box(depth,focal,box)
                    if pos:
                        detections[name].append(len(cache['objects'])+len(objects))
                        objects.append(dict(**pos,label=name,box=box,category='printed_point',score=1.))
        receipt[key] = save_new(folder/(key+'.json'),dict(objects=objects,detections=detections,posture=posture,base=seal[key]['objects']))
    save_new(run/'supplement_seal.json',receipt)
