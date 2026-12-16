"""Build S1 symbolic-only model views from public questions and per-image observations.

render_layout returns a 512px PIL image, localization prompt, public option
mapping and propagated margin. Positions use metres and angles use radians.
"""
from dataclasses import dataclass
import math
import re

import numpy as np
from PIL import Image, ImageDraw

from mirrorframe.spatial_grammar_v3 import parse_spatial_query

DOTS = ('red','blue','green','purple')
COLORS = ('#E52F38','#2774EF','#25AE64','#9B47CB')
POS, NEG = '#FFD60A','#14181F'
SCALE = 2
SIZE = 512


@dataclass
class Layout:
    image: Image.Image
    question: str
    options: tuple
    m_proj: float
    flags: tuple
    geometric_index: int | None = None


def margin(distance, sigma):
    """Central Gaussian mass between the boundary and its reflection about the estimate."""
    return math.erf(abs(distance)/max(math.sqrt(2)*sigma,1e-10))


def clean_option(s):
    return re.sub(r'^\s*[A-D][.)]\s*','',s).lower().strip()


def resolve(cache,name,flags):
    ids = cache['detections'].get(name,[])
    if len(ids)>1 and cache['objects'][ids[0]]['score'] - cache['objects'][ids[1]]['score'] < .1:
        flags.add('multi_instance_ambiguous')
    if not ids:
        flags.add('missing_entity')
        return None
    return cache['objects'][ids[0]]


def ellipse(draw,x,y,r,fill,outline=None):
    draw.ellipse(tuple(round(v*SCALE) for v in (x-r,y-r,x+r,y+r)),fill=fill,
                 outline=outline,width=SCALE*2)


def canvas(field,buffer,up):
    pos,neg = (POS,NEG) if up else ('#FFEE00','#000000')
    from PIL import ImageColor
    rgb = np.where((field>=0)[:,:,None],ImageColor.getrgb(pos),ImageColor.getrgb(neg)).astype('uint8')
    if up:
        yy,xx = np.indices(field.shape)
        mask = abs(field)<=1.28*buffer
        rgb[mask] = (97,91,63)
        rgb[mask & (((xx+yy) % 9)<2)] = (224,210,155)
    im = Image.fromarray(rgb).resize((SIZE*SCALE,)*2,Image.Resampling.NEAREST)
    im.info['uncertainty_canvas'] = up
    return im


def finish(im,prompt,options,m,flags,index=None):
    resample = Image.Resampling.LANCZOS if im.info.get('uncertainty_canvas') else Image.Resampling.NEAREST
    return Layout(im.resize((SIZE,SIZE),resample),prompt,tuple(options),
                  float(m) if not flags.intersection({'missing_entity','multi_instance_ambiguous'}) else 0.,
                  tuple(sorted(flags)) or ('clean',),index)


def unavailable(row,up,flags):
    im = Image.new('RGB',(SIZE*SCALE,)*2,NEG if up else 'black')
    return finish(im,'The symbolic observation is unavailable. '+row['question'],
                  row['options'],0.,flags|{'missing_entity'})


def body_layout(row,cache,up):
    flags = set()
    loc = cache['legacy'].get(row['id'],{})
    ids = [i for i in loc.get('owners',[]) if i is not None]
    if not ids:
        return unavailable(row,up,flags)
    if not up:
        # No selector, pose joint or fused orientation is consulted in rigid mode.
        owner = cache['objects'][max(ids,key=lambda i:cache['objects'][i]['score'])]
        xx = np.indices((SIZE,SIZE))[1]
        im = canvas(256-xx,0,False)
        if row['subset']=='screen':
            x = 256 + SIZE*owner['p'][0]*cache['f_px']/(owner['p'][2]*cache['size'][0])
        else:
            x = 256
        ellipse(ImageDraw.Draw(im),x,256,12,'red')
        return finish(im,'The subject is the red dot. '+row['question'],row['options'],0.,flags)
    scores = loc['scores']
    best = int(np.argmax(scores)) if scores else None
    cand = loc['candidates'][best] if best is not None else {}
    if best is not None and any(other['owner_index']!=cand['owner_index'] and scores[best]-score<.25
                                for other,score in zip(loc['candidates'],scores)):
        flags.add('multi_instance_ambiguous')
    owner = loc['owners'][cand.get('owner_index',0)]
    if owner is None:
        return unavailable(row,up,flags)
    obj = cache['objects'][owner]
    pts = obj['landmarks']
    if not pts:
        return unavailable(row,up,flags)
    box = obj['box']
    screen = row['subset']=='screen'
    image_w,image_h = cache['size']
    scale = 465/max(image_w,image_h) if screen else 397/max(box[2]-box[0],box[3]-box[1],1)
    cx,cy = ((image_w/2,image_h/2) if screen else ((box[0]+box[2])/2,(box[1]+box[3])/2))
    lateral = np.array([1.,0.])
    torso = (5,8,11,14) if obj['category']=='animal' else (5,6,11,12)
    if not screen and all(pts[i][2]>=.3 for i in torso):
        locations = np.array([pts[i][:2] for i in torso])
        cx,cy = locations.mean(axis=0)
        axis = locations[:2].mean(axis=0)-locations[2:].mean(axis=0)
        if np.linalg.norm(axis)>1:
            lateral = np.array([-axis[1],axis[0]])/np.linalg.norm(axis)
            if lateral[0]<0:
                lateral = -lateral
    mu = obj['fusion']['mu_fuse']
    theta = obj['fusion']['sigma_theta']
    if theta is None:
        theta = math.pi
    px,py,z = obj['p']
    jacobian = cache['f_px']/z*np.array([lateral[0],-lateral[1],
                                        (-lateral[0]*px+lateral[1]*py)/z])
    sigma_x = float(np.linalg.norm(jacobian*obj['sigma_p']))
    yy,xx = np.indices((SIZE,SIZE))
    coord = (xx-256)*lateral[0]+(yy-256)*lateral[1]
    if screen:
        field,band = -coord,scale*sigma_x
    elif mu is not None:
        field = coord*math.cos(mu)
        band = np.hypot(scale*sigma_x*math.cos(mu),coord*math.sin(mu)*theta)
    else:
        field,band = coord, np.full_like(coord, SIZE)
    im = canvas(field,band,True)
    draw = ImageDraw.Draw(im)
    def xy(pt):
        return (256+scale*(pt[0]-cx),256+scale*(pt[1]-cy))
    def line(a,b,color,width):
        draw.line(tuple(round(k*SCALE) for k in (*a,*b)),fill=color,width=width*SCALE)
    animal = obj['category']=='animal'
    edges = ((0,2),(1,2),(2,3),(3,4),(3,5),(3,8),(5,6),(6,7),(8,9),(9,10),(4,11),(4,14),
             (11,12),(12,13),(14,15),(15,16)) if animal else (
             (0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),
             (11,12),(11,13),(13,15),(12,14),(14,16))
    for a,b in edges:
        if min(pts[a][2],pts[b][2])>=.2:
            line(xy(pts[a]),xy(pts[b]),'#252D39',6)
            line(xy(pts[a]),xy(pts[b]),'#E4EAF2',3)
    for i in sorted({i for e in edges for i in e}):
        if pts[i][2]>=.2:
            ellipse(draw,*xy(pts[i]),4,'#80ACDB','#23303F')
    if cand:
        a,b,c,d = cand['box']
        for i in cand.get('joints',[]):
            if i<len(pts) and pts[i][2]>=.2:
                ellipse(draw,*xy(pts[i]),5,'#FFA557','#623A20')
        ellipse(draw,*xy(((a+c)/2,(b+d)/2)),10,COLORS[0],'white')
    mu = obj['fusion']['mu_fuse']
    if mu is not None and not screen:
        center = math.degrees(-mu)-90
        width = min(160,math.degrees(1.28*theta))
        draw.pieslice((221*SCALE,221*SCALE,291*SCALE,291*SCALE),center-width,center+width,
                      fill='#687C90',outline='#CFD7DF',width=SCALE)
        line((256,256),(256-36*math.sin(mu),256-36*math.cos(mu)),'#FF8235',4)
    value = cand.get('screen_side' if row['subset']=='screen' else 'anatomy') or ''
    value = value.lower().replace('_',' ').replace(' eye','')
    opts = [clean_option(o) for o in row['options']]
    idx = opts.index(value) if value in opts else None
    if theta>1:
        flags.add('high_orient_entropy')
    if not cand:
        return finish(im,row['question'],row['options'],0,flags|{'missing_entity'})
    # Project the candidate onto its local transverse anatomical axis.
    x,y = (a+c)/2,(b+d)/2
    dx = (x-cx)*lateral[0]+(y-cy)*lateral[1]
    transverse,sigma = dx,sigma_x
    if row['subset']!='screen' and mu is not None:
        transverse = dx*math.cos(mu)
        sigma = math.hypot(sigma_x*math.cos(mu),dx*math.sin(mu)*theta)
        if idx is None and set(opts)=={'left','right'}:
            idx = opts.index('left' if transverse>=0 else 'right')
    if idx is None:
        flags.add('missing_entity')
    m = margin(transverse,sigma)
    if animal and len(opts)==4 and any('hind' in option for option in opts):
        # The four-way endpoint also has a front/hind boundary. Differentiate
        # the difference of distances to the nearest visible limb in each pair.
        delta = []
        for branch in (range(5,11),range(11,17)):
            vectors = [np.array([x-pts[i][0],y-pts[i][1]]) for i in branch if pts[i][2]>=.2]
            if not vectors:
                break
            delta.append(min(vectors,key=np.linalg.norm))
        if len(delta)==2:
            distances = np.linalg.norm(delta,axis=1)
            units = delta/np.maximum(distances[:,None],1e-9)
            diff_sd = max(.5,sigma_x)*math.sqrt(2+np.linalg.norm(units[0]-units[1])**2)
            m = min(m,margin(distances[1]-distances[0],diff_sd))
        else:
            m = 0.
            flags.add('missing_entity')
    if m<.5:
        flags.add('narrow_wedge')
    return finish(im,row['question']+' The highlighted joint marks the selected candidate.',
                  row['options'],m,flags,idx)


def xview_layout(row,frames,up):
    flags = set()
    if len(frames)<2:
        return unavailable(row,up,flags)
    a,b = frames[0],frames[-1]
    pairs = []
    for name in sorted(a['detections'].keys() & b['detections'].keys()):
        aa,bb = a['detections'][name],b['detections'][name]
        if len(aa)==len(bb)==1:
            u,v = a['objects'][aa[0]],b['objects'][bb[0]]
            pairs.append((min(u['score'],v['score']),name,u,v))
    if not pairs:
        if any(a['detections'][n] and b['detections'][n] for n in a['detections'].keys() & b['detections'].keys()):
            flags.add('multi_instance_ambiguous')
        return unavailable(row,up,flags)
    _,_,u,v = max(pairs,key=lambda pair:pair[:2])
    angles = [o['oa']['mu_oa'] if up else math.radians(o['oa']['azimuth_deg']) for o in (u,v)]
    if None in angles:
        return unavailable(row,up,flags)
    delta = math.remainder(angles[1]-angles[0],2*math.pi)
    sig = (math.sqrt(sum((o['oa']['sigma_theta_oa'] if o['oa']['sigma_theta_oa'] is not None else math.pi)**2+
                  (math.hypot(o['sigma_p'][0],o['sigma_p'][2])/max(.001,o['p'][2]))**2 for o in (u,v))) if up else 0.)
    yy,xx = np.indices((SIZE,SIZE))
    field = xx-256
    im = canvas(field,abs(yy-256)*sig,up)
    draw = ImageDraw.Draw(im)
    if up:
        deg = math.degrees(delta)
        draw.arc((112*SCALE,112*SCALE,400*SCALE,400*SCALE),min(-90,-90+deg),max(-90,-90+deg),
                 fill='#EFF3F8',width=4*SCALE)
    for i,t in enumerate((0,delta)):
        ellipse(draw,256+144*math.sin(t),256-144*math.cos(t),9,COLORS[i],'white' if up else None)
    m = margin(min(abs(delta),math.pi-abs(delta)),sig)
    if m<.5:
        flags.add('narrow_wedge')
    if sig>1:
        flags.add('high_orient_entropy')
    opts = [clean_option(o) for o in row['options']]
    direction = 'right' if delta>0 else 'left'
    return finish(im,'The red dot marks the first view and the blue dot the second. '+row['question'],
                  row['options'],m,flags,opts.index(direction) if direction in opts else None)


def orientation_control(row, viewer, targets, up, flags):
    """Compare orientation axes or the bearing to a target against sector boundaries."""
    sub = row['subset'].lower()
    options = tuple(clean_option(o) for o in row['options'])
    target = targets[0]
    def orientation(obj):
        return obj['fusion']['mu_fuse'] if up else math.radians(obj['oa']['azimuth_deg'])
    angle = orientation(viewer)
    if angle is None:
        return unavailable(row,up,flags)
    noise = viewer['fusion']['sigma_theta'] if up else 0.
    noise = math.pi if noise is None else noise
    mutual = 'parallel' in sub or 'same_direction' in sub or any(
        w in row['question'].lower() for w in ('parallel','perpendicular','opposite to'))
    if mutual:
        other = orientation(target)
        if other is None:
            return unavailable(row,up,flags)
        target_sigma = target['fusion']['sigma_theta'] if up else 0.
        noise = math.hypot(noise,math.pi if target_sigma is None else target_sigma)
        delta = math.remainder(other-angle,2*math.pi)
    else:
        vec = np.array(target['p'])-viewer['p']
        x,z = vec[0],vec[2]
        radius2 = x*x+z*z
        if radius2<1e-12:
            return unavailable(row,up,flags)
        delta = math.remainder(math.atan2(-x,-z)-angle,2*math.pi)
        var = np.square(target['sigma_p'])+np.square(viewer['sigma_p'])
        noise = math.sqrt(noise**2+(z*z*var[0]+x*x*var[2])/radius2**2)
    if len(options)==4 and set(options)=={'front','back','left','right'}:
        # In OA coordinates positive yaw is toward image-left, i.e. anatomical right
        # for a frontal observer; the target bearing has the opposite relative sign.
        sectors = {'front':0.,'left':-math.pi/2,'back':math.pi,'right':math.pi/2}
        centers = np.asarray([sectors[o] for o in options])
        errors = abs(np.angle(np.exp(1j*(delta-centers))))
        idx = int(errors.argmin())
        distance = math.pi/4-errors[idx]
        positions = [(math.sin(a),math.cos(a)) for a in centers]
        focus = (math.sin(delta),math.cos(delta))
        threshold = 2*math.sin(math.pi/8)
        prompt = 'Which dot lies inside the yellow region?'
        out_opts = tuple(n+' dot' for n in DOTS)
    else:
        folds = 'parallel' in sub or 'parallel' in row['question'].lower() or 'perpendicular' in row['question'].lower()
        if folds:
            delta = math.remainder(delta,math.pi)
        threshold_angle = math.pi/4 if folds or not mutual else math.pi/2
        distance = threshold_angle-abs(delta)
        invert = any(w in row['question'].lower() for w in ('facing away','opposite to')) or (
            options==('yes','no') and 'perpendicular' in row['question'].lower())
        idx = int((distance<0) != invert)
        focus = (0.,1.)
        threshold = 2*math.sin(threshold_angle/2)
        positions = [(math.sin(delta),math.cos(delta))]
        prompt = 'Is the red dot in the yellow area?' if options==('yes','no') else 'Which area contains the red dot?'
        out_opts = options if options==('yes','no') else ('yellow area','black area')
    yy,xx = np.indices((SIZE,SIZE))
    field = threshold-np.hypot((xx-256)/155-focus[0],(256-yy)/155-focus[1])
    if len(options)==2 and invert:
        field = -field
    im = canvas(field,noise,up)
    draw = ImageDraw.Draw(im)
    for i,(x,y) in enumerate(positions):
        ellipse(draw,256+155*x,256-155*y,10,COLORS[i] if up else DOTS[i],'white' if up else None)
    m = margin(distance,noise)
    if m<.5:
        flags.add('narrow_wedge')
    if noise>1:
        flags.add('high_orient_entropy')
    return finish(im,prompt,out_opts,m,flags,idx)


def separate_radii(points,focus,offset,scale):
    """Keep the Det radial ordering legible with the authors' 30 px minimum gap."""
    radii = np.linalg.norm(points-focus,axis=1)
    if len(radii)!=2 or abs(radii[0]-radii[1])*scale>=30:
        return points
    directions = (points-focus)/np.maximum(radii[:,None],1e-12)
    directions[radii<1e-12] = (0,1)
    near,far = np.argsort(radii,kind='stable')
    remaining = 30/scale-(radii[far]-radii[near])
    inward = min(remaining,max(0,radii[near]-12/scale))
    radii[near] -= inward
    # Distance from the circle focus to the visible canvas edge on the far ray.
    room = (SIZE/2-12)/scale
    bounds = [(math.copysign(room,d)-origin)/d for origin,d in
              zip(focus+offset,directions[far]) if abs(d)>1e-10]
    outward = max(0,min(bounds)-radii[far])
    radii[far] += min(outward,remaining-inward)
    return focus+directions*radii[:,None]


def render_layout(row,frames,mode='UP-SymPL',*,spec=None):
    """Project an ordered list of per-image caches; both modes return only symbolic pixels."""
    if mode not in ('UP-SymPL','SymPL-Det'):
        raise ValueError(mode)
    up = mode=='UP-SymPL'
    if spec is None:
        spec = parse_spatial_query(row)
    if spec.frame=='F_XVIEW':
        return xview_layout(row,frames,up)
    cache = frames[0]
    if not spec.geometry_supported:
        return unavailable(row,up,{'unsupported_predicate'})
    if row['id'] in cache['legacy']:
        return body_layout(row,cache,up)
    flags = set()
    targets = [resolve(cache,n,flags) for n in spec.target_entities]
    viewer = None
    if spec.ref_entity and spec.ref_entity!='camera':
        viewer = resolve(cache,spec.ref_entity,flags)
    if viewer and spec.target_entities==(spec.ref_entity,):
        matches = cache['detections'][spec.ref_entity]
        if len(matches)>=2:
            targets = [cache['objects'][matches[1]]]
        else:
            flags.add('missing_entity')
    if 'missing_entity' in flags or not targets:
        return unavailable(row,up,flags)
    if viewer and spec.relation=='REL_FACING' and len(targets)==1:
        return orientation_control(row,viewer,targets,up,flags)
    orig = np.array(viewer['p'] if viewer else [0,0,0])
    observer_origin = orig.copy() if spec.frame=='F_ALLO' else np.zeros(3)
    sd = np.array(viewer['sigma_p'] if viewer else [0,0,0])
    theta,noise = math.pi,0.
    if viewer and (spec.frame=='F_ALLO' or spec.relation=='REL_FACING'):
        theta = viewer['fusion']['mu_fuse'] if up else math.radians(viewer['oa']['azimuth_deg'])
        noise = viewer['fusion']['sigma_theta'] if up else 0.
        if theta is None or noise is None:
            return unavailable(row,up,flags)
    if noise>1:
        flags.add('high_orient_entropy')
    s,c = math.sin(theta),math.cos(theta)
    lateral = np.array([-c,0,s])
    forward = np.array([-s,0,-c])
    vertical = spec.relation=='REL_UD'
    opts = tuple(clean_option(o) for o in row['options'])
    choose = len(targets)==len(opts) and (tuple(spec.target_entities)==opts or row['subset']=='Relative_Depth')
    if len(targets)==2 and not choose:
        # COMFORT addressee/camera tests target position relative to a second object.
        orig = np.asarray(targets[1]['p'])
        sd = np.asarray(targets[1]['sigma_p'])
        targets = targets[:1]
    plane = np.stack((lateral,np.array([0,1,0]) if vertical else forward))
    if not up and spec.frame=='F_CAM':
        # Author implementation uses T=10 for camera-referenced depth.
        plane[:,2] *= 10.
    points = np.array([plane@(np.array(t['p'])-orig) for t in targets])
    cov = [plane @ np.diag(np.square(t['sigma_p'])+sd**2) @ plane.T for t in targets]
    # For a comparison the separating radius or height lies halfway between candidates.
    offset = plane@(orig-observer_origin)
    radius_max = max(.1,float(np.max(np.linalg.norm(points+offset,axis=1))),float(np.linalg.norm(offset)))
    scale = .4*SIZE/radius_max
    draw_points = points.copy()
    yy,xx = np.indices((SIZE,SIZE))
    x,y = (xx-256)/scale-offset[0],(256-yy)/scale-offset[1]
    relation = spec.relation
    if relation in ('REL_CLOSER','REL_FACING'):
        facing = relation=='REL_FACING'
        ring = SIZE/(3*scale) if facing else 0.
        center = np.array([0.,ring])
        jac = np.repeat(np.eye(2)[None],len(points),axis=0)
        if facing:
            norms = np.linalg.norm(points,axis=1)
            if np.min(norms)<1e-9:
                return unavailable(row,up,flags)
            unit = points/norms[:,None]
            draw_points = ring*unit
            jac = np.array([ring*(np.eye(2)-np.outer(u,u))/r for u,r in zip(unit,norms)])
        if not up:
            draw_points = separate_radii(draw_points,center,offset,scale)
        vec = draw_points-center
        ds = np.linalg.norm(vec,axis=1)
        radius = float(np.mean(ds))
        if not up and not facing:
            radius = min(radius,(SIZE/2-11.5)/scale)
        field = radius-np.hypot(x-center[0],y-center[1])
        signed = radius-ds
        radial = vec/np.maximum(ds[:,None],1e-9)
        grad = np.einsum('ni,nij->nj',radial,jac)
        rotation_grad = ring*radial[:,0]
        errors = np.array([math.sqrt(max(0,g@v@g)+(d*noise)**2)
                           for g,v,d in zip(grad,cov,rotation_grad)])
        degenerate = ds<1e-9
        for j in np.flatnonzero(degenerate):
            transformed = jac[j]@cov[j]@jac[j].T
            errors[j] = math.hypot(math.sqrt(max(0,np.linalg.eigvalsh(transformed)[-1])),ring*noise)
        # Propagate the observed radius uncertainty and the independent
        # rotation of the forward-axis circle center at each canvas pixel.
        band = np.hypot(max(math.sqrt(max(0,g@v@g)) for g,v in zip(grad,cov)),
                        ring*noise*x/np.maximum(np.hypot(x,y-ring),1e-6))
    else:
        axis = 0 if relation=='REL_LR' else 1
        projected = points[:,axis]
        mid = np.mean(projected) if choose and len(projected)>1 else 0.
        sign = -1 if axis==0 else 1
        signed = sign*(projected-mid)
        field = sign*((x if axis==0 else y)-mid)
        angular = 0 if vertical else points[:,1-axis]*noise
        errors = np.sqrt([v[axis,axis] for v in cov]+np.square(angular))
        position_sd = max(math.sqrt(v[axis,axis]) for v in cov)
        if vertical or noise==0:
            band = position_sd
        elif 1.28*noise>=math.pi/2:
            band = np.inf
        else:
            band = np.hypot(position_sd,(y if axis==0 else x)*math.tan(1.28*noise)/1.28)
    q = row['question'].lower()
    invert = (choose and any(w in q for w in ('further','farther','lower location'))) or (
              'yes' in opts and re.search(r'\b(right (?:side )?of|behind|at the back of|below|beneath|underneath|under)\b',q))
    if invert:
        field,signed = -field,-signed
    if choose and len(errors)==2:
        # Differentiate the signed distance to the midpoint. Reference
        # translation is shared, so its variance cancels for a linear cut.
        if relation in ('REL_CLOSER','REL_FACING'):
            gradients = grad @ plane
            a = rotation_grad[0]-rotation_grad[1]
        else:
            gradients = np.stack((plane[axis],plane[axis]))
            a = 0. if vertical else points[0,1-axis]-points[1,1-axis]
        var = sum(np.dot(g*t['sigma_p'],g*t['sigma_p']) for g,t in zip(gradients,targets))
        shared = (gradients[0]-gradients[1])*sd
        pair_sd = math.sqrt(var+np.dot(shared,shared)+(a*noise)**2)/2
        if relation in ('REL_CLOSER','REL_FACING') and np.any(degenerate):
            # At a circle focus the norm has no unique derivative.
            pair_sd = max(pair_sd,sum(errors)/2)
        errors = np.full(2,pair_sd)
    m = min(margin(v,e) for v,e in zip(signed,errors))
    if m<.5:
        flags.add('narrow_wedge')
    im = canvas(field,band,up)
    draw = ImageDraw.Draw(im)
    if up:
        spread = max(3,min(100,math.degrees(1.28*noise)))
        draw.pieslice((218*SCALE,218*SCALE,294*SCALE,294*SCALE),-90-spread,-90+spread,
                      fill='#9DB6C8',outline='#F3F7FA',width=2*SCALE)
        ellipse(draw,256,256,6,'#E7EBF0','#3C5166')
    # Keep the color-to-object assignment independent of the provided answer order.
    colors = {i:j for j,i in enumerate(sorted(range(len(points)),key=lambda k:spec.target_entities[k]))}
    if not choose and np.any(offset):
        ellipse(draw,256+scale*offset[0],256-scale*offset[1],8,COLORS[1] if up else 'blue','white' if up else None)
    for i,(px,py) in enumerate(draw_points+offset):
        col = colors[i]
        ellipse(draw,256+px*scale,256-py*scale,10,COLORS[col] if up else DOTS[col],'white' if up else None)
    if up:
        for i in range(len(points)):
            col = colors[i]
            ellipse(draw,20,20+19*col,5,COLORS[col],'white')
            draw.text((32*SCALE,(11+19*col)*SCALE),DOTS[col],fill='white',stroke_width=2,stroke_fill=NEG,
                      font_size=15*SCALE)
    if choose:
        options = tuple(DOTS[colors[i]]+' dot' for i in range(len(opts)))
        prompt = 'In the image, which dot is located in the yellow area, '+ ' or '.join('the '+o for o in options)+'?'
        idx = int(np.argmax(signed))
    elif opts==('yes','no'):
        options = opts
        prompt = 'In the image, is the red dot located in the yellow area?'
        idx = int(signed[0]<0)
    else:
        options = tuple('yellow area' if o in ('left','on the left','above','in front of') else
                        'black area' if o in ('right','on the right','below','behind') else o for o in opts)
        prompt = 'In the image, in which area is the red dot located?'
        answer = 'yellow area' if signed[0]>=0 else 'black area'
        idx = options.index(answer) if answer in options else None
    return finish(im,prompt,options,m,flags,idx)
