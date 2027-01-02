"""Render MQ178 paired HICO views for preparation and inference.

Only the RGB gray-box view and a question reach the model. Keep the old
person rectangle, sorted wrists, original question and two palettes.
"""
from hashlib import sha256
import numpy as np
from mq57_capture import SUFFIX
from mq58_capture import inputs
from mq77_policy import require
from mq176_views import prompts

N = 128


def render(row):
    require(set(row) == {"image","name","person","points","sha","size"}, "image fields")
    points = np.asarray(row["points"])
    require(points.shape == (2,2) and np.isfinite(points).all() and points[0,0] < points[1,0]
            and (points >= 0).all() and (points < row["size"]).all(), "wrists")
    pairs, old = inputs(row)
    question = pairs[0][1]
    require(len(pairs) == 2 and pairs[1][1] == question and question.endswith(SUFFIX), "L source")
    text = prompts(question[:-len(SUFFIX)], "hand")
    require(text["L"] == question, "changed question")
    stamp = dict(rgb=[a for a,_ in old], texts={k:sha256(v.encode()).hexdigest()
                                               for k,v in text.items()})
    require(len(set(stamp["rgb"])) == 2 and len(set(stamp["texts"].values())) == 3 and
            all(s[1] == stamp["texts"]["L"] for s in old), "view identity")
    return [im for im,_ in pairs],text,stamp
