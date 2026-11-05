"""Versioned person-type filtering before the unchanged V3 owner selector.

Called by owner_repair_probe and future live tools with PIL pixels and the
current question only. Detector proposals are retained verbatim for audit;
only person-denoting labels enter owner NMS/ranking. Target detection, pose,
thresholds, failure handling and rendering retain their historical behavior.
"""
import re
from .visual_assistance import DenseLocator

PERSON_WORDS=frozenset(('person','people','man','woman','boy','girl','baby','child','athlete','player','batter','pitcher','climber','skater'))


def person_candidate(candidate):
    return bool(set(re.findall(r'[a-z]+',str(candidate.get('label','')).lower())) & PERSON_WORDS)


class PersonOwnerLocator(DenseLocator):
    """Single-call scoped detector adapter; no global selector monkeypatch."""
    def __call__(self,image,question):
        original=self.detect;seen=[]
        def detect(pixels,text):
            candidates=original(pixels,text)
            if not seen:
                filtered=[c for c in candidates if person_candidate(c)]
                seen.append(dict(query=text,all_candidates=candidates,person_candidates=filtered))
                return filtered
            return candidates
        self.detect=detect
        try:record=super().__call__(image,question)
        finally:self.detect=original
        record['owner_filter']=dict(version='person_owner_v1',person_words=sorted(PERSON_WORDS),trace=seen)
        return record
