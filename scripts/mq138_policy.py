"""Per-question integration of the frozen pose policies, called by mq138_select.

dispatch needs a question, a frame pose and three on-demand callbacks. It returns
a body-side vote or a model request, together with all charged observations.
"""
from mq32_subject import route
from mq33_routing import regions, choose, MAX_PEOPLE
from mq72_agent import RULES
from mq72_observe import measurements
from mq77_policy import require
from mq79_prepare import parse
from mq79_axis import distance, stable
from mq122_policy import centers, only_side, PAID
from mq124_policy import observe
from mq137_select import measure, resolve

BASELINES = ("D", "L", "X")
DROPS = ("no_G", "no_E", "no_S", "no_geometry", "no_depth", "no_single", "no_restored")
ARMS = (*BASELINES, "M", "Full", "Max", "Consensus", "Anonymous", *DROPS)
NEW = ("local", "projection", "supplement")


def dispatch(q, part, size, pts, depth, detect, crop, arm="Full"):
    """Use the same thresholds on every supported image, including all fallbacks."""
    require(arm in ARMS and part in ("hand", "foot", "leg") and q.lower().split()[1] == part,
            "unsupported question or policy")
    use = dict(frame=int(arm != "D"), depth=0, detector=0, boxes=[])

    def emit(kind, vote=0, order=1, xy=None):
        require((kind in PAID and vote == 0) or (kind not in PAID and vote in (-1, 1)), "vote")
        return dict(kind=kind, vote=int(vote), order=int(order), xy=xy or [], use=use)

    if arm == "D":
        return emit("direct")
    h, _ = measurements(pts, size, part)

    def ordinary():
        return emit("original", order=h, xy=centers(pts, size, part)) if h else emit("direct")

    if arm in ("L", "X"):
        return ordinary()
    code, _, _, _, votes = observe(q, pts, size)
    if votes[0]:
        return ordinary() if arm == "no_geometry" else emit("geometry", votes[0])
    pol = parse(q)[1] if code == "depth" and part != "hand" else 0
    if h:
        if pol and arm != "no_depth":
            use["depth"] = 2
            v = int(stable(*distance(depth(), centers(pts, size, part))))
            if v:
                return emit("depth", v*pol*h)
        return ordinary()

    side = only_side(pts, size, part)
    local = arm not in ("M", "no_G") and code in RULES
    project = arm not in ("M", "no_E") and bool(pol)
    extra = arm not in ("M", "no_S") and bool(pol)
    restore = not side and arm != "no_restored"
    if part != "hand" and (local or project or extra or restore):
        cue, noun = route(q)
        req = dict(cue=cue, noun=noun)
        use["detector"] = 1+int(bool(noun))
        boxes, info = regions(req, detect(req), size)
        j, _ = choose("question", q, req, boxes, info)
        cache = {}

        def pose(k):
            require(0 < k < len(boxes), "person index")
            if k not in cache:
                cache[k] = crop(k, boxes[k])
                use["boxes"].append(int(k))
            return cache[k]

        if j is not None:
            if local:
                value = observe(q, pose(j), size)[4][0]
                if value:
                    return emit("local", value)
            if project:
                value, _ = measure(q, pose(j), size, part, pol)
                if value:
                    return emit("projection", value)
            if restore:
                alt, _ = measurements(pose(j), size, part)
                if alt:
                    return emit("restored", order=alt, xy=centers(pose(j), size, part))
        elif extra and 1 <= info["people"] <= MAX_PEOPLE:
            choice = {"Max": "A", "Consensus": "C"}.get(arm, "S")
            largest, _ = choose("largest", q, req, boxes, info)
            v, _ = resolve(choice, info["people"], largest or -1,
                           lambda k: measure(q, pose(k), size, part, pol)[0])
            if v:
                return emit("supplement", v)
    if side and arm != "no_single":
        return emit("single", side)
    return emit("direct")
