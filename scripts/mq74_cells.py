"""Source-aware support for paired positions, used by the MQ74 audits.

Rows are (photo, owner, noun, action position, position of anatomical left).
Identity and position are binary. The four cells are 00, 01, 10, 11.
"""
from collections import Counter, defaultdict


def distinct(slots):
    """Return a maximum matching of cells to unique images."""
    owner = {}
    def extend(key, seen):
        for photo in sorted(slots[key]):
            if photo in seen:
                continue
            seen.add(photo)
            if photo not in owner or extend(owner[photo], seen):
                owner[photo] = key
                return True
        return False
    for key in sorted(slots, key=lambda k: (len(slots[k]), k)):
        extend(key, set())
    return owner


def cells(rows):
    slots, by_image, persons = defaultdict(set), defaultdict(set), defaultdict(list)
    hist = Counter()
    for photo, person, noun, a, h in rows:
        if a not in (0, 1) or h not in (0, 1):
            raise ValueError("binary positions required")
        k = noun, 2*a+h
        hist[k[1]] += 1
        slots[k].add(photo)
        by_image[photo].add(k)
        persons[photo, person].append((noun, a))
    nouns = sorted({k[0] for k in slots})
    q = {n: min(len(slots[n, j]) for j in range(4)) for n in nouns}
    guaranteed = Counter()
    for keys in by_image.values():
        if len(keys) == 1:
            guaranteed[next(iter(keys))] += 1
    lo = {n: min(guaranteed[n, j] for j in range(4)) for n in nouns}
    full = [n for n in nouns if q[n]]
    individual = [n for n in full if len(distinct({j: slots[n, j] for j in range(4)})) == 4]
    keys = {(n, j): slots[n, j] for n in individual for j in range(4)}
    matched = distinct(keys)
    dual = [(p, i) for (p, i), r in persons.items()
            if any(a != b and u != v for u, a in r for v, b in r)]
    return dict(rows=len(rows), photos=len(by_image), persons=len(persons), nouns=len(nouns),
                cells=[hist[j] for j in range(4)], minority_order=min(hist[0]+hist[2], hist[1]+hist[3]),
                four=len(full), four_distinct=len(individual),
                simultaneous_slots=len(matched), needed_slots=len(keys),
                quartets_lower=sum(lo.values()), quartets_upper=sum(q.values()),
                dual_people=len(dual), dual_images=len({p for p, _ in dual}))
