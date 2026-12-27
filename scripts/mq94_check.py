"""Recount MQ94 from local projected rows via SQL, independently of the pair code.

python -BI scripts/mq94_check.py GRAPH SHARDS COVERAGE NEW_JSON
Checks grouped denominators, keyword scores, unseen templates, strict boxes
and the fixed-template anchor test. Does not re-download or reparse raw GQA.
"""
from collections import Counter
import gzip
import hashlib
import json
from math import ceil, isclose
from pathlib import Path
import sqlite3
import sys

CREATE = """
CREATE TABLE q(
  im TEXT, a TEXT, b TEXT, ask TEXT, op TEXT, ordered INT, templ TEXT, rule TEXT,
  strict INT, flip INT, h INT, dx INT, dy INT);
"""
MATCH = """
CREATE TEMP TABLE p AS
 SELECT l.im im,l.a a,l.b b,l.ask ask,l.h h,l.templ t,r.templ u,l.strict good,l.flip flip,
        l.ordered=r.ordered same,l.op=l.rule AND r.op=r.rule correct
 FROM q l JOIN q r USING(im,a,b,ask)
 WHERE {condition}
"""
COHORTS = {
    "XY": "l.op='X' AND r.op='Y'",
    "depth": "l.op IN ('X','Y') AND r.op='Z'",
    "interaction": "l.op IN ('X','Y') AND r.op='H'",
    "other": "l.op IN ('X','Y') AND r.op IN ('H','Z')",
}


def validate(v, expected, tag):
    if v != expected:
        raise ValueError((tag, v, expected))


def rows(shards, graph, counts):
    for i in range(10):
        with gzip.open(shards/f"{i}.jsonl.gz", "rt") as f:
            for im, a, b, ask, op, flags, order, _, template, rule in map(json.loads, f):
                counts["op_"+ask+"_"+op] += 1
                if ask not in {"choose", "verify"}:
                    continue
                w, h, d = graph[im]
                x1, y1, ok1, u1 = d[a]
                x2, y2, ok2, u2 = d[b]
                dx, dy = x2-x1, y2-y1
                valid = ok1*ok2
                single = u1*u2
                far_x = abs(dx) >= ceil(w*35/1000)
                far_y = abs(dy) >= ceil(h*35/1000)
                flip = dx*dy > 0
                strict = int(valid and single and far_x and far_y)
                validate(flags, valid+2*single+4*far_x+8*far_y+16*flip, "flags")
                held = int(hashlib.sha256(b"mq94/"+im.encode()).hexdigest()[:16], 16) % 10 > 6
                yield (im, a, b, ask, op, order, template, rule, strict, flip, held,
                       dx if valid and single and far_x else 0, dy if valid and single and far_y else 0)


def check_panel(db, target, condition):
    db.execute(MATCH.format(condition=condition))
    db.execute("CREATE TEMP TABLE seen AS SELECT t FROM p WHERE h=0 UNION SELECT u FROM p WHERE h=0")
    db.execute("CREATE INDEX known ON seen(t)")
    for split, name in enumerate(("fit", "hold")):
        table = target[name]
        values = db.execute("""
            SELECT count(*),count(distinct im),count(distinct CASE WHEN good THEN im END),
                   count(distinct CASE WHEN good AND flip THEN im END),
                   count(distinct CASE WHEN good AND same THEN im END), coalesce(sum(correct),0),
                   count(distinct CASE WHEN t NOT IN seen AND u NOT IN seen THEN im END)
            FROM p WHERE h=?""", (split,)).fetchone()
        keys = ["pairs", "images", "images_strict", "images_opposed", "images_axis_order_strict",
                "rule", "images_both_new"]
        for k, v in zip(keys, values):
            validate(v, table.get(k, 0), name+k)
        groups, = db.execute("SELECT count(*) FROM (SELECT DISTINCT im,a,b,ask FROM p WHERE h=?)",
                             (split,)).fetchone()
        validate(groups, table["groups"], "groups")
        avg, = db.execute("SELECT avg(frac) FROM (SELECT avg(correct) frac FROM p WHERE h=? GROUP BY im)",
                          (split,)).fetchone()
        if avg is None:
            validate(avg, table["rule_macro"], "macro")
        elif not isclose(avg, table["rule_macro"], abs_tol=1e-9):
            raise ValueError("macro")
    db.executescript("DROP TABLE seen; DROP TABLE p;")


def check_anchor(db, extra):
    db.executescript("""
        CREATE TEMP TABLE anchors AS
        SELECT im,a focal,b change,ask,op,ordered pos,templ,h,CASE op WHEN 'X' THEN dx ELSE dy END gap
        FROM q WHERE op IN ('X','Y')
        UNION ALL SELECT im,b,a,ask,op,1-ordered,templ,h,CASE op WHEN 'X' THEN -dx ELSE -dy END
        FROM q WHERE op IN ('X','Y');
        CREATE INDEX fixed ON anchors(im,focal,ask,op,pos,templ);
        CREATE TEMP TABLE switches AS
        SELECT l.im im,l.h h,l.focal focal,l.ask ask,l.op op,l.pos pos,l.change v,r.change w,
               l.gap*r.gap delta,l.templ templ
        FROM anchors l JOIN anchors r USING(im,focal,ask,op,pos,templ) WHERE l.change<r.change;
        CREATE INDEX keys ON switches(im,focal,ask,pos,v,w);
        """)
    for split, name in enumerate(("fit", "hold")):
        for op in ("X", "Y"):
            counts = db.execute("""
                SELECT count(distinct im), count(distinct CASE WHEN delta<>0 THEN im END),
                       count(distinct CASE WHEN delta<0 THEN im END),
                       count(distinct CASE WHEN delta<>0 AND templ NOT IN
                            (SELECT templ FROM q WHERE h=0) THEN im END)
                FROM switches WHERE h=? AND op=?""", (split, op)).fetchone()
            for k, v in zip(("shared_", "strict_", "bracket_", "new_strict_"), counts):
                validate(v, extra[name][k+op], name+k+op)
        raw, strict = db.execute("""
            SELECT count(distinct l.im), count(distinct CASE WHEN l.delta<>0 AND r.delta<>0 THEN l.im END)
            FROM switches l JOIN switches r USING(im,focal,ask,pos,v,w)
            WHERE l.h=? AND l.op='X' AND r.op='Y'""", (split,)).fetchone()
        validate((raw, strict), (extra[name]["four"], extra[name]["strict_four"]), "four")


def run(graph, shards, coverage, out):
    result = json.loads(coverage.read_bytes())
    with gzip.open(graph/"centers.jsonl.gz", "rt") as f:
        boxes = {k: v for k, *v in map(json.loads, f)}
    db = sqlite3.connect(":memory:")
    db.execute("PRAGMA temp_store=MEMORY")
    db.execute(CREATE)
    counts = Counter()
    db.executemany("INSERT INTO q VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", rows(shards, boxes, counts))
    validate(sum(counts.values()), result["counts"]["stored"], "stored")
    for k, v in counts.items():
        validate(v, result["counts"][k], k)
    db.execute("CREATE INDEX cand ON q(im,a,b,ask)")
    for name, expr in COHORTS.items():
        check_panel(db, result["panels"][name], expr)
    check_anchor(db, result["extra"])
    n, = db.execute("SELECT count(*) FROM q").fetchone()
    db.close()
    data = dict(projected=sum(counts.values()), direct=n, cohorts=sorted(COHORTS), anchor=True,
                coverage=hashlib.sha256(coverage.read_bytes()).hexdigest(), sqlite=sqlite3.sqlite_version)
    with out.open("x") as f:
        print(json.dumps(data, indent=2, sort_keys=True), file=f)
    print(out.resolve(), data)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
