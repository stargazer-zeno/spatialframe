"""Public input boundary for v4 pilot inference. Call predict with only pixels and language.

The paired-limb parser is deliberately narrow. Never impute a reference frame or
part from a sample index, path, hidden task identifier, or another question.
"""
from dataclasses import dataclass
import re

import numpy as np


@dataclass(frozen=True)
class LimbQuery:
    part: str
    upper: bool
    body: bool


def parse_limb(question):
    q = question.casefold()
    parts = set(re.findall(r'\b(elbow|wrist|ankle|knee)s?\b', q))
    levels = set(re.findall(r'\b(higher|lower)\b', q))
    body = 'anatomical' in q
    screen = bool(re.search(r'(?:half of the image|vertical centerline)', q))
    if len(parts)!=1 or len(levels)!=1 or body==screen:
        return None
    return LimbQuery(parts.pop(), levels.pop()=='higher', body)


def scores(query, points, width):
    first = {'wrist':9,'elbow':7,'knee':13,'ankle':15}[query.part]
    a,b = points[first:first+2]
    index = 0 if (a[1]<b[1])==query.upper else 1
    x = (a,b)[index][0]
    if a[1]==b[1] or not np.isfinite([*a,*b]).all():
        return None
    return dict(body=index,screen=int(x>width/2) if x!=width/2 else None)


def predict(*, pixels, question, options, observe):
    if type(pixels) is not np.ndarray or pixels.ndim!=3 or pixels.shape[-1]!=3 or pixels.dtype!=np.uint8:
        raise ValueError('expected unannotated RGB bytes')
    choices = [s.casefold().strip() for s in options]
    if sorted(choices)!=['left','right']:
        raise ValueError('requires left and right choices')
    query = parse_limb(question)
    if query is None:
        return None
    points = observe(pixels)
    values = scores(query,points,pixels.shape[1])
    if not values:
        return None
    def slot(index):
        return None if index is None else choices.index(('left','right')[index])
    return dict(aware=slot(values['body' if query.body else 'screen']),
                screen_only=slot(values['screen']),body_only=slot(values['body']))
