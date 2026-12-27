"""Pure symbolic sufficiency diagnostic for candidate sets in MQ97.

Call decide(pool, sides, task), where sides lists one allowed set per possible
anchor. No model, true anchor identity, target answer or program is read.
Passed object IDs must be hashable. The caller must establish coverage.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    status: str
    value: object
    low: int | None
    high: int | None
    anchors: int
    feasible: int
    chain: bool


def decide(pool, sides, task):
    """Resolve a count, existence or unique target if all legal anchors agree.

    A nonempty list of empty sides means no match. No sides means no anchor.
    For 'unique', the question must guarantee a singleton. Bounds describe
    the precondition-free counts, never a claim that every integer is feasible.
    Non-nested inputs use exact enumeration, not the extremum shortcut.
    """
    if task not in {"count", "exist", "unique"}:
        raise ValueError("unknown task")
    candidates = frozenset(pool)
    if None in candidates:
        raise ValueError("None is reserved for unresolved decisions")
    sets = sorted((candidates.intersection(s) for s in sides), key=len)
    n = len(sets)
    if n == 0:
        return Decision("conflict", None, None, None, 0, 0, False)
    chain = all(a <= b for a, b in zip(sets, sets[1:]))
    lo, hi = len(sets[0]), len(sets[-1])
    k, answer = n, None
    if task == "count":
        if lo == hi:
            answer = lo
    elif task == "exist":
        if lo or not hi:
            answer = bool(lo)
    else:
        legal = [s for s in sets if len(s) == 1]
        k = len(legal)
        if k and (chain or len(set(legal)) == 1):
            answer = next(iter(legal[0]))
    status = "conflict" if not k else ("ambiguous" if answer is None else "resolved")
    return Decision(status, answer, lo, hi, n, k, chain)
