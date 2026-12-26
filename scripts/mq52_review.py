"""Verify a sealed answer-blind MQ52 pilot and summarize contrast diagnostics.

python -B scripts/mq52_review.py q4|q8 ARCHIVE INPUTS PILOT OUTPUT.json
Does not consume labels, individual answers or the second model's outputs.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq34_vlm import settings
from mq52_pilot import rows_for, code, INPUT, NAMES


def diagnostics(slots):
    require(slots.ndim == 3 and slots.shape[:2] == (4, 2) and np.isfinite(slots).all(), "slots")
    q, n, w, s = slots[:, 1]-slots[:, 0]
    norm = np.linalg.norm
    scale = max(norm(q), 1e-12)
    # Compare change directions relative to matched null; descriptive only.
    drift, placebo = q-n, w-n
    angle = np.dot(drift, placebo)/max(norm(drift)*norm(placebo), 1e-12)
    return dict(query_null=float(norm(q-n)/scale), query_wrong=float(norm(q-w)/scale),
                suffix_null=float(norm(s-n)/scale), response_cos=float(angle))


def summarize(rows):
    require(len(rows) == 14 and np.isfinite([list(r.values()) for r in rows]).all(), "pilot size")
    count = sum(r["query_null"] > .001 and r["query_wrong"] > .001 for r in rows)
    stats = {}
    for k in rows[0]:
        x = [r[k] for r in rows]
        stats[k] = dict(min=min(x), median=float(np.median(x)), max=max(x))
    return dict(joint=count, ratios=stats, passed=bool(count >= 12 and stats["suffix_null"]["max"] <= .0001))


def run(key, archive, inputs, pilot, output):
    seal = load(pilot/"seal.json")
    expected = {"config.json"} | {f"row{n:02}.json" for n in range(14)} | {
        f"slot{n:02}.npy" for n in range(14)}
    require(set(seal["files"]) == expected and seal["rows"] == 14, "incomplete capture")
    verify(pilot, seal["files"])
    config = load(pilot/"config.json")
    cfg = settings(archive, key)
    rows = rows_for(inputs, key)
    cuda = config["device"] == "cuda"
    require(config["code"] == code() and config["source"] == INPUT and
            config["modes"] == list(NAMES) and config["device"] in ("cpu", "cuda") and
            config["dtype"] == ("torch.bfloat16" if cuda else "torch.float32") and
            config["processor"] == digest(archive/key/"config.json") and
            all(config[k] == cfg[k] for k in ("model", "revision", "seed", "attention", "transformers", "torch"))
            and config["fallback"] == [r["i"] for r in rows if not r["uv"]], "config")
    chosen = [r for r in rows if r["uv"]]
    meta, metrics = [], []
    for n, r in enumerate(chosen):
        item = load(pilot/f"row{n:02}.json")
        require(item["i"] == r["i"] and item["cells"] == np.prod(r["grid"]) and
                (n == 0) == (item["standard_error"] is not None) and item["seconds"] > 0, "record")
        feat = np.load(pilot/f"slot{n:02}.npy", allow_pickle=False)
        require(feat.shape == (4, 2, 2560 if key == "q4" else 4096), "slot shape")
        meta.append(item)
        metrics.append(diagnostics(feat))
    counts = load(inputs/"summary.json")[key]["pilot"]
    err = meta[0]["standard_error"]
    require(0 <= err <= (.05 if cuda else .001) and sum(m["cells"] for m in meta) == counts["cells"]
            and sum(m["length"] for m in meta)*4 == counts["tokens"]
            and max(m["length"] for m in meta) == counts["longest"], "alignment")
    result = dict(key=key, device=config["device"], dtype=config["dtype"], standard_error=err,
                  counts=counts, raw_seconds=sum(r["seconds"] for r in meta),
                  extra_standard_tokens=4*meta[0]["length"], **summarize(metrics))
    result.update({k: seal[k] for k in ("total_seconds", "peak_rss_kib", "peak_gpu_bytes")})
    print(result)
    dump(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=["q4", "q8"])
    for name in ("archive", "inputs", "pilot", "output"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
