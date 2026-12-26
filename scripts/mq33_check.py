"""MQ33 offline integration check. No model forward, no detector metrics.

python -B scripts/mq33_check.py MQ31_RUN MQ32_RUN MODELS NEW.json
Verifies training images, processor layouts, all routing/serialization paths
with deliberately synthetic inputs. Cannot write capture files or seals.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from mq8_data import dump
from mq31_chains import views
from mq33_capture import encode, measure
from mq33_inputs import ensure, image, rows, verify_models
from mq33_interfaces import check
from mq33_routing import analyze, summary


class Fixtures:
    def __init__(self, i):
        self.i = i
        self.calls = []

    def detect(self, im, name):
        self.calls.append(name)
        w, h = im.size
        n = (0, 1, 2, 1, 2, 1)[self.i % 6] if name == "person" else self.i % 3
        return [dict(label=name.replace("_", " "), score=.9,
                     box=[(.1+.5*j)*w, 0, (.4+.5*j)*w, h]) for j in range(n)]

    def joints(self, im, boxes):
        result = []
        for x, y, a, b in boxes:
            pose = [[0., 0., 0.]] * 133
            for side in (0, 1):
                col = x+(.2+.6*side)*(a-x)
                for idx in (13+side, 15+side, 17+3*side, 18+3*side, 19+3*side):
                    pose[idx] = [col, (y+b)*.6, 0. if self.i % 5 == 0 else .8]
            result.append(pose)
        return result


def run(first, second, models, out):
    verify_models(models)
    items = rows(first, second, "full")
    pilot = rows(first, second, "smoke")
    names = sorted({"person"} | {r[3]["noun"] for r in items if r[3]["noun"]})
    with image(items[0][1]) as im:
        env = check(models, im, names)
    ensure(len(pilot) == len({(a["part"], q["cue"], q["noun"]) for _, _, a, q in items}),
           "smoke strata")
    diagnostics = []
    shapes, rendered = Counter(), 0
    for row in items:
        i, info, job, req = row
        tools = Fixtures(i)
        with image(info) as im:
            shapes[im.size] += 1
            rec = measure(row, im, tools)
            ensure(tools.calls == ["person"]+([req["noun"]] if req["noun"] else []), "extra calls")
            public, private = analyze(row, rec)
            serial = encode((public, private))
            ensure(serial == encode(analyze(row, json.loads(encode(rec)))), "round trip")
            ensure(all(x not in encode(public) for x in ("left_index", "candidate", "question_id",
                                                        "reason", "sha", "order")), "metadata leak")
            for method in ("question", "frame"):
                for marked, _, _ in views(im, job["question"], job["part"], public[method]["middle"]):
                    ensure(marked.size == im.size, "rendering")
                    rendered += 1
            diagnostics.append(private)
    result = summary(items, diagnostics)
    ensure(result["all"]["detector_calls"] == 428 and result["all"]["n"] == 369, "budget")
    def budget(batch):
        return dict(rows=len(batch), calls=len(batch)+sum(int(bool(r["noun"])) for _,_,_,r in batch),
                    max_crops=9*len(batch), distinct_images=len({m["sha"] for _,m,_,_ in batch}))
    output = dict(kind="integration-only", forward=False, images_checked=sum(shapes.values()),
                  image_sizes=len(shapes), full=budget(items), smoke=budget(pilot),
                  synthetic_replays=len(diagnostics), synthetic_renders=rendered, interface=env)
    dump(out, output)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "second", "models", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
