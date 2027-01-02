"""Render matched MQ177 controls for the roster, capture and audit.

Each model call receives a marked RGB pair and a single instruction.
Switching the instruction never redraws the pair.
"""
from mq176_views import inputs
from mq77_policy import require

CELLS = ("QO", "WO", "QM", "WM")
N = 198


def crossed(original, moved):
    require(len(set(original["rgb"]+moved["rgb"])) == 4, "repeated image")
    require(len(set(original["texts"].values()) | set(moved["texts"].values())) == 6,
            "repeated instruction")
    return {c:dict(rgb=(original if c[1] == "O" else moved)["rgb"],
                   texts=(moved if c[0] == "Q" else original)["texts"]) for c in CELLS}


def render(row):
    require(set(row) == {"original", "question", "translated"}, "request layout")
    base = row["original"]
    im0, wrong, wo = inputs(dict(base, question=row["question"]))
    im1, right, qm = inputs(dict(base, xy=row["translated"]))
    return {"O":im0, "M":im1}, {"Q":right, "W":wrong}, crossed(wo, qm)


def schedule(i):
    """Rotate cells and arms, cycling each first arm for each cell."""
    from mq176_capture import rotate
    cells = CELLS[1:]
    k = i % len(cells)
    return {cell:rotate(i+j+i//3) for j, cell in enumerate(cells[k:]+cells[:k])}
