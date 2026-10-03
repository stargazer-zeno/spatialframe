"""Read a relation from a predicted state. Provenance is not correctness."""
import math

from .geometry import box_valid, screen_relation
from .semantics import canonical


def read_relation(state, image_size):
    frame = state.get("frame")
    if frame == "body":
        if not box_valid(state.get("target_box"), *image_size) or not box_valid(state.get("owner_box"), *image_size):
            return "unknown"
        return canonical(state.get("body_identity", "unknown"))
    if frame == "screen":
        box, owner, anchor = state.get("target_box"), state.get("owner_box"), state.get("anchor")
        if not box_valid(box, *image_size) or not box_valid(owner, *image_size):
            return "unknown"
        if not isinstance(anchor, list) or len(anchor) != 2:
            return "unknown"
        if any(isinstance(v, bool) or not isinstance(v,(float,int)) or not math.isfinite(v) or not 0 <= v <= bound for v,bound in zip(anchor,image_size)):
            return "unknown"
        return screen_relation(box, anchor, max(2,0.02*(owner[2]-owner[0])))
    return "unknown"
