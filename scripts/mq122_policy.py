"""Single-question MQ122 executor. Called by mq122_inputs and mq122_replay.

Inputs are one question, one frame pose and on-demand tools, then optionally
two aligned margins per model. No row indices, target labels or peer examples.
"""
import numpy as np
from mq8_data import candidate, pair
from mq31_chains import endpoints, extract, select
from mq32_subject import route
from mq33_routing import choose, regions
from mq72_agent import execute, parse
from mq72_observe import measurements
from mq77_policy import require, sign
from mq79_prepare import parse as axis
from mq79_axis import distance, stable

PAID = ("original", "restored", "direct")
FREE = ("geometry", "depth", "single")


def centers(pts, size, part):
    if part == "hand":
        return pair(pts, *size)[0]
    selected = select(extract(pts, size, "coco133"), size, part, "middle")
    return [list(p) for p in sorted(selected[0])] if selected else []


def only_side(pts, size, part):
    if part == "hand":
        ready = [candidate(pts, k, *size) is not None for k in (0, 1)]
    else:
        a, b = endpoints(extract(pts, size, "coco133"), part)
        ready = [bool(a[k] and b[k]) for k in (0, 1)]
    return int(ready[1]) - int(ready[0])


def dispatch(question, part, size, pts, depth, detect, crop):
    """Return action, side multiplier, rule vote, marks and actual tool use."""
    require(question.lower().split()[1] == part, "part")
    h, obs = measurements(pts, size, part)
    code = parse(question)
    use = dict(depth=0, detector=0, crop=0)
    def emit(kind, vote=0, order=1, xy=None):
        return dict(kind=kind, vote=int(vote), order=int(order), h=int(h), xy=xy or [],
                    code=code, use=use, support=bool(execute(code, obs)))
    if h:
        value = execute(code, obs, strict=True)
        if value:
            return emit("geometry", value*h)
        xy = centers(pts, size, part)
        if code == "depth" and part != "hand":
            polarity = axis(question)[1]
            if polarity:
                maps = depth()
                use["depth"] = 2
                require(maps.shape == (2, *reversed(size)), "map dimensions")
                value = int(stable(*distance(maps, xy)))
                if value:
                    return emit("depth", value*polarity*h)
        return emit("original", order=h, xy=xy)
    side = only_side(pts, size, part)
    if side:
        return emit("single", side)
    if part != "hand":
        cue, noun = route(question)
        req = dict(cue=cue, noun=noun)
        use["detector"] = 1 + int(bool(noun))
        boxes, info = regions(req, detect(req), size)
        j, _ = choose("question", question, req, boxes, info)
        if j is not None:
            require(j > 0, "new person")
            use["crop"] = 1
            sub = crop(j, boxes[j])
            alt, _ = measurements(sub, size, part)
            if alt:
                return emit("restored", order=alt, xy=centers(sub, size, part))
    return emit("direct")


def predict(kind, vote, order, request):
    """Positive votes mean anatomical right. Ties abstain with no more calls."""
    if kind in FREE:
        require(vote in (-1, 1) and order == 1, "invalid rule")
        return np.full(3, vote, int)
    require(kind in PAID and vote == 0 and order in (-1, 1)
            and (kind != "direct" or order == 1), "invalid request")
    x = np.asarray(request(kind), float)
    require(x.shape == (3, 2) and np.isfinite(x).all(), "response")
    return sign(x.mean(1))*order
