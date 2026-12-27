"""Verify MQ99 blinded inputs and test a zero-contrast recoding control on CPU.

python -B scripts/mq99_prepare.py MQ91_RUN MODEL_DIR NEW_DIR
Writes a private request ledger and a shareable coverage/cost report. No gold.
"""
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import numpy as np

from mq8_data import digest, dump, read
from mq33_inputs import image
from mq34_views import render
from mq77_inputs import load, seal
from mq77_policy import require
from mq91_backend import tokenizer, verify, text_ids, message, REVISION, CONTEXT
from mq91_capture import INPUTS
from mq91_decode import decisions
from mq91_views import layout, pictures, specifications_for
from mq99_design import RAW, PREV, PLAN, code, population, specs, control, fingerprint


def template(iv):
    verify(iv)
    s = spec_from_file_location("mq99_pinned_dialog", iv/"conversation.py")
    mod = module_from_spec(s)
    sys.modules[s.name] = mod
    s.loader.exec_module(mod)
    return mod.get_conv_template("internvl2_5")


def count_tokens(tok, conv, jobs, n, pilot):
    """Check the two specific substitutions, including the response boundary."""
    pairs = [{tok.encode(" "+t, add_special_tokens=False)[0] for t in words}
             for words in (("Red", "Blue"), ("Left", "Right"))]
    seqs = []
    for _, _, (_, text, _, _) in jobs:
        seq = text_ids(tok, conv, text, n)
        require(len(seq) < 4096 and seq.count(CONTEXT) == n*256, "context")
        full = message(conv, text, n if pilot else 1)
        if not pilot:
            full = full.replace("<IMG_CONTEXT>"*256, "<IMG_CONTEXT>")
        base = seq if pilot else text_ids(tok, conv, text, 1)
        if not pilot:
            pos = base.index(CONTEXT)
            base = base[:pos]+base[pos+255:]
        require(all(tok.encode(full+s) == base+[j] for s, j in (("A", 32), ("B", 33))),
                "AB prefix")
        seqs.append(seq)
    require(len(set(map(len, seqs))) == 1, "length mismatch")
    for x, m in zip(seqs[::2], seqs[1::2], strict=True):
        diff = [(i, j) for i, j in zip(x, m, strict=True) if i != j]
        require(len(diff) == 2 and [set(u) for u in zip(*diff)] == pairs, "unmatched prompts")
    return len(seqs[0])


def historical(root, rows):
    cap = (root/"train.path").read_text().strip()
    capture = Path(cap)/"data"
    require(capture.resolve().parent.parent == root.resolve(), "upstream path")
    sealed = seal(capture, RAW)
    old = seal(root/"decode", PREV)
    require(old["inputs"] == sealed["inputs"] == INPUTS and old["capture"] == RAW
            and sealed["metrics"]["model"] == REVISION, "previous run")
    raw = read(capture/"raw.jsonl")
    old = load(root/"decode/decisions.json")
    for j, (r, z, d) in enumerate(zip(rows, raw, old, strict=True)):
        require(z["j"] == j and decisions(r, z) == d, "MQ91 replay")
    return old, raw


def preflight(root, iv, out):
    rows, full, small = population(root)
    pins = code(())
    past, raw = historical(root, rows)
    out.mkdir()
    conv = template(iv)
    tok = tokenizer(iv)
    tasks = []
    cost, pairs = Counter(), Counter()
    for j in full:
        r = rows[j]
        jobs = specs(r)
        rgb = image(r["photo"])
        views = pictures(rgb, jobs)
        old = [sp for k, _, sp in specifications_for(r) if k == "EQ"]
        for sp, im in zip(old, views, strict=True):
            require(render(rgb, sp).tobytes() == im.tobytes(), "changed pixels")
            for key, s, req in jobs:
                if s == sp[3]:
                    require(req[1].split("\nSelect the label")[0] ==
                            sp[1].split("\nIdentify the ")[0], "changed prompt")
        cols, h = layout(rgb.size)
        n = cols*h+int(cols*h > 1)
        length = count_tokens(tok, conv, jobs, n, j in small)
        pairs[(r["part"], r["h"])] += 1
        raw_eq = np.array([z for z, k in zip(raw[j]["logits"], raw[j]["keys"]) if k == "EQ"])
        blue = np.logaddexp(*raw_eq[:, 8:10].T)-np.logaddexp(*raw_eq[:, 6:8].T)
        z = control(r, jobs, blue)
        require(z["vote"] == [past[j]["pred"]["EQ"]]*2, "old EQ sign")
        side = np.asarray(past[j]["strength"]["EQ"])
        np.testing.assert_allclose(z["margin"], np.tile(side[None, :, None], (2, 1, 2)),
                                   rtol=0, atol=1e-12)
        cost.update(inputs=8, paired_prompts=4, tokens_per_arm=4*length,
                    rendered_views=2, tiles=2*n, same_geometry=2,
                    neutral_exact=1, stable_color=int(np.prod(past[j]["votes"]["EQ"]) == 1),
                    visual_per_arm=4*n*256, prompt_changes=8)
        tasks.append(dict(j=j, length=length, tiles=n, key=fingerprint(jobs, views)))
        if len(tasks) % 50 == 0:
            print("checked", len(tasks), flush=True)
    fallback = [d for r, d in zip(rows, past) if not r["xy"]]
    require(len(fallback) == 174 and all(d["pred"]["D"] == d["pred"]["EQ"] for d in fallback),
            "shared fallback")
    require(max(t["tiles"] for t in tasks if t["j"] in small) ==
            max(t["tiles"] for t in tasks) == 13, "pilot coverage")
    summary = dict(plan=PLAN, model=REVISION, questions=len(rows), paired=len(tasks),
                   fallback=len(fallback), direct_logits_checked=len(past)*2,
                   fallback_inputs=len(fallback)*2, protocol_groups=len({r["linked"] for r in rows}),
                   source_groups=len({r["group"] for r in rows}), pilot_questions=len(small),
                   fallback_tokens=sum(sum(d["costs"]["D"]) for d in fallback),
                   arms_equal=True, model_calls_run=0, audit=dict(cost),
                   coverage={f"{k}/{h}": v for (k, h), v in pairs.items()})
    require(code(()) == pins, "code drift")
    dump(out/"tasks.json", tasks)
    dump(out/"summary.json", summary)
    dump(out/"seal.json", dict(code=pins, plan=PLAN, inputs=INPUTS, mq91=PREV,
                               files={k:digest(out/k) for k in ("tasks.json", "summary.json")}))
    print(summary, digest(out/"seal.json"), flush=True)


if __name__ == "__main__":
    preflight(*map(Path, sys.argv[1:]))
