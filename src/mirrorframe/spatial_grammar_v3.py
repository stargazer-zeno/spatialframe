"""Parse public question text into frame, relation and detector noun phrases for S1 inference."""
from dataclasses import dataclass
import re

from mirrorframe.frame_geometry_v2 import IMAGE, parse_reference_frame


@dataclass(frozen=True)
class SpatialQuerySpec:
    frame: str
    relation: str
    ref_entity: str | None
    target_entities: tuple[str, ...]
    predicate: str = ""
    geometry_supported: bool = True


PART = r'(?:hands?|forearms?|arms?|feet|foot|legs?|(?:fore|hind)?paws?|ears?|eyes?|hooves|hoofs?|claws?|limbs?|wrists?|ankles?|antlers?|forelegs?|hindlegs?|horns?|knees?|elbows?)'
REL = r'(?:to the (?:left|right) of|on (?:the )?(?:left|right)(?: side)? of|in front of|behind|on top of|above|beneath|below|underneath|under|over)'
DIRECTION = {'yes','no','left','right','above','below','front','back','behind','on the left','on the right','in front of'}


def noun(text):
    return re.sub(r'^(?:the|a|an)\s+', '', text.strip(' .,?')).strip()


def parse_spatial_query(row):
    q = row['question'].lower().replace('’', "'")
    q = re.sub(r'\s*\([^)]*box[^)]*\)', '', q)
    q = ' '.join(q.split())
    opts = tuple(re.sub(r'^\s*[a-d][.)]\s*','',o.lower().strip()) for o in row['options'])
    bench, sub = row['benchmark'].lower(), row['subset'].lower()
    viewer = re.search(r"(?:from (.+?)'s (?:perspective|viewpoint)|(?:standing|stand) at (.+?)'s position)", q)
    ref = noun(next(x for x in viewer.groups() if x)) if viewer else None
    if ref in ('viewer','observer','photographer','image','screen','photo'):
        ref = 'camera'
    if sub == 'multi-view_reasoning' or ('camera moving' in q and 'video' in q):
        return SpatialQuerySpec('F_XVIEW','REL_XVIEW',None,())
    if bench=='blink' and sub=='spatial_relation':
        # Contact, containment and part/whole predicates have no identifiable
        # boundary given only rigid centroids. Keep both nouns for detection.
        m = re.fullmatch(r"(?:is|does) the (.+?) (at the (?:right|left) side of|on the (?:right|left) side of|(?:right|left) of|in front of|at the back of|behind|beneath|under|below|above|over|on top of|on|facing away from|facing|parallel to|perpendicular to|opposite to|far away from|far from|away from|next to|alongside|beside|by|touching|surrounding|outside|inside|in|contain|consist of|a part of|with) the (.+?)\?", q)
        if m:
            obj,pred,anchor = m.groups()
            if 'left' in pred or 'right' in pred:
                rel = 'REL_LR'
            elif pred in ('beneath','under','below','above','over','on top of','on'):
                rel = 'REL_UD'
            elif pred in ('behind','in front of','at the back of'):
                rel = 'REL_VIS'
            elif pred.startswith(('facing','parallel','perpendicular','opposite')):
                return SpatialQuerySpec('F_CAM','REL_FACING',obj,(anchor,),pred)
            else:
                return SpatialQuerySpec('F_CAM','REL_CLOSER',anchor,(obj,),pred,False)
            return SpatialQuerySpec('F_CAM',rel,anchor,(obj,),pred)
    part = re.search(r'\b('+PART+r')\b', q)
    if sub=='screen' or (part and not viewer and sub!='body' and parse_reference_frame(q,list(opts))==IMAGE):
        return SpatialQuerySpec('F_CAM','REL_LR','image centerline',(part[1],) if part else ())
    if (bench=='mirrorqa' or sub=='body' or (sub!='screen' and part and re.search(r'\bwhich\b',q)
            and not viewer and bench not in ('cv-bench','3dsrbench','blink'))):
        owner = re.search(r"(?:\bof (?:the )?([\w -]+?)(?: in the picture| in the image| is | has |'s)|\bthe ([\w -]+?)'s )",q)
        ref = noun(next(x for x in owner.groups() if x)) if owner else None
        if ref is None:
            subject = re.search(r"(?:does|is|of|on) the (.+?) (?:in the (?:picture|image)|wear|rais|lift|hold|point|stand|step|doing|at the|most)",q)
            if subject:
                ref = noun(subject[1])
        if not ref and part:
            if re.fullmatch(r'(?:hands?|forearms?|arms?|wrists?)',part[1]):
                ref = 'person'
            elif re.fullmatch(r'(?:(?:fore|hind)?paws?|hoofs?|hooves|horns?|antlers?|claws?)',part[1]):
                ref = 'animal'
        return SpatialQuerySpec('F_BODY','REL_CHIRALITY',ref,(part[1],) if part else ())
    allo = ((ref and ref!='camera') or sub.startswith(('orientation_', 'multi_object_', 'sympl_allocentric'))
            or sub in ('addressee','intrinsic'))
    frame = 'F_ALLO' if allo else 'F_CAM'
    last = q.split('. ')[-1]
    targets = ()
    if sub=='multi_object_facing' or re.search(r'which object is .+? facing (?:toward|towards)',q):
        m = re.search(r'is (.+?) facing',last)
        ref, targets = noun(m[1]) if m else ref, opts
        relation = 'REL_FACING'
    elif 'closer' in q or 'further away' in q or sub in ('depth','distance','relative_depth'):
        m = re.search(r'(?:closer to|further away from) (.+?)[,?]', last)
        ref = noun(m[1]) if m else ref
        if ref and ref.startswith('camera'):
            ref = 'camera'
        targets = ('point A','point B') if sub=='relative_depth' else opts
        relation = 'REL_CLOSER'
    elif sub=='relation' and 'with respect to' in q:
        m = re.search(r'where is (.+?) located with respect to (.+?)\?',last)
        if m:
            targets,ref = (noun(m[1]),),noun(m[2])
        relation = 'REL_UD' if 'above' in opts or 'below' in opts else 'REL_LR'
    elif sub=='height_higher':
        relation,targets = 'REL_UD',opts
    elif sub.startswith('multi_object_') or sub=='orientation_viewpoint':
        relation = 'REL_FACING'
        m = re.search(r'which side of (.+?) is facing (.+?)\?',last)
        if m:
            ref,targets = noun(m[1]),(noun(m[2]),)
        else:
            m = re.search(r'(?:orientations of|are) (.+?) and (.+?)(?:,| facing)',last)
            if m:
                ref,targets = noun(m[1]),(noun(m[2]),)
            else:
                group = re.search(r'(?:orientations of|are) (.+?)(?:,| all facing)',last)
                if group:
                    ref = noun(group[1])
                    targets = (ref,)
    else:
        relation = ('REL_UD' if re.search(r'\b(above|below|beneath|under|underneath|top|higher|lower)\b',last)
                    else 'REL_VIS' if re.search(r'\b(front|behind|visible|visibility)\b',last) else 'REL_LR')
        m = re.search(r'(?:^is |, is )(.+?) (?:directly )?('+REL+r'|on the left or right of) (.+?)\?',last)
        if m:
            obj,anchor = noun(m[1]),noun(m[3])
            targets = (obj,)
            if 'me' not in anchor.split() and anchor != ref:
                if ref:
                    targets += (anchor,)
                else:
                    ref = anchor
        elif not set(opts).intersection(DIRECTION):
            targets = opts
    return SpatialQuerySpec(frame,relation,ref or ('camera' if frame=='F_CAM' else None),targets)
