"""Audit answer-dependent coverage separately from all MQ95 predictions.

Called by mq95_score with the projected training shard paths. Returns
aggregate population counts, not a feature set.
"""
from collections import Counter, defaultdict
import json
from mq94_stream import require
from mq95_frame import MODES
from mq95_model import read


def sign(code):
    return 1 if code == "l" else -1 if code == "r" else 0


def ratio(x, n):
    return x/n if n else None


def summarize(tab):
    result = {}
    for mode in MODES:
        v = tab[mode]
        rows = {k: dict(sorted(x.items())) for k, x in v.items()}
        for main in ("raw", "dual", "strict", "paired"):
            n = v[main]
            rows[main] = dict(total=sum(n.values()), pos=n[1], neg=n[-1], unknown=n[0],
                              positive=ratio(n[1], sum(n.values())))
        fractions = [ratio(v["dual"][i], v["raw"][i]) for i in (1, -1)]
        require(None not in fractions, "missing answer class")
        result[mode] = dict(table=rows, retain_pos=fractions[0], retain_neg=fractions[1],
                            gap=abs(fractions[0]-fractions[1]))
    return result


def audit(root):
    population = Counter()
    tab = {m: defaultdict(Counter) for m in MODES}
    for i in range(10):
        d = root/str(i)
        population.update(json.loads((d/"seal.json").read_bytes())["counts"])
        for risk, gold in zip(read(d/"risk.gz"), read(d/"gold.gz"), strict=True):
            uid, mode, flags, paired, cue, role, code, kind = risk
            require(uid == gold[0] and (not paired or uid >= 0 and flags & 7 == 7), "label match")
            y, t = gold[1], tab[mode]
            t["raw"][y] += 1
            t["by_type_"+kind][y] += 1
            t["by_role_"+role][y] += 1
            t["by_word_order_"+cue][y] += 1
            levels = ["raw"]
            if uid >= 0:
                levels.append("dual")
                t["dual"][y] += 1
                t["dual_role_"+role][y] += 1
            if uid >= 0 and flags & 7 == 7:
                levels.append("strict")
                t["strict"][y] += 1
            if paired:
                levels.append("paired")
                t["paired"][y] += 1
            for level in levels:
                hits = t[level+"_diagnostics"]
                hits["word_present"] += int(bool(cue))
                if mode == "verify":
                    hits["type_match"] += int((1 if kind == "relVerify" else -1) == y and y != 0)
                    hits["o_yes_s_no"] += int((1 if role == "o" else -1 if role == "s" else 0) == y and y != 0)
                    hits["word_program_agree"] += int(cue == code and cue in ("l", "r"))
                else:
                    for name, s in (("program", code), ("question", cue)):
                        valid = s in ("lr", "rl")
                        hits[name+"_parsed"] += int(valid)
                        hits[name+"_first"] += int(valid and sign(s[0]) == y)
    require(population["source_rows"] == 14305356 and population["grounded"] == 338156 and
            population["direct_verify"] == 706559 and population["direct_choose"] == 77097,
            "population")
    return dict(population=dict(population), modes=summarize(tab))
