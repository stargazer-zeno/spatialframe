"""Parse S3d literal spatial questions for v4_s3d_detect and geometric decisions.

Accept only language and an unordered choice set. Keep entity roles separate
from the canonical sorted noun vocabulary used by the visual detector.
"""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Scene:
    task: str
    actors: tuple
    condition: str = ''

    @property
    def vocabulary(self):
        return tuple(sorted(set(self.actors)))


def parse(question, choices):
    text = ' '.join(question.lower().replace('’', "'").split())
    q = re.sub(r'^consider the real-world 3d [^.]+?\. ', '', text)
    choices = tuple(sorted(set(' '.join(c.lower().split()) for c in choices)))
    if m := re.fullmatch(r'which object has a (higher|lower) location\?', q):
        return Scene('height', choices, m[1])
    if m := re.fullmatch(r'which object is (closer to|further away from) the camera\?', q):
        return Scene('depth', choices, m[1])
    if m := re.fullmatch(r'is the (.+?) directly (above|underneath) the (.+?)\?', q):
        return Scene('vertical', (m[1], m[3]), m[2])
    if m := re.fullmatch(r'which is closer to the (.+?), the .+? or the .+?\?', q):
        return Scene('distance', (m[1], *choices))
    if m := re.fullmatch(r'which object is the (.+?) facing towards?, the .+? or the .+?\?', q):
        return Scene('facing', (m[1], *choices))
    if m := re.fullmatch(r'which side of the (.+?) is facing the (.+?)\?', q):
        return Scene('view', (m[1],)) if m[2] == 'camera' else Scene('side', m.groups())
    if m := re.fullmatch(r"if i stand at the (.+?)'s position facing where it is facing, is the "
                        r"(.+?) (on the left or right of me|in front of me or behind me)\?", q):
        return Scene('lateral' if m[3].startswith('on') else 'front', (m[1], m[2]))
    for task, pattern in [
        ('near', r'are the (.+?) next to each other or far away from each other\?'),
        ('parallel', r'what is the relationship between the orientations of the (.+?), '
                     r'parallel (?:of|or) perpendicular to each other\?'),
        ('similar', r'are the (.+?) (?:all )?facing same or similar directions, or very different directions\?')
    ]:
        if m := re.fullmatch(pattern, q):
            names = m[1].split(' and the ', 1)
            return Scene(task, tuple(names if len(names) == 2 else names*2))
    raise ValueError(q)
