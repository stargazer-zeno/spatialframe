import math


def box_valid(box, width, height):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in box):
        return False
    x1, y1, x2, y2 = box
    return 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height


def iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.0


def point_to_original(point, crop_box):
    return [point[0] + crop_box[0], point[1] + crop_box[1]]


def screen_relation(target_box, anchor, tolerance):
    dx = (target_box[0] + target_box[2]) / 2 - anchor[0]
    return "unknown" if abs(dx) <= tolerance else "left" if dx < 0 else "right"

