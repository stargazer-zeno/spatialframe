"""Measure hand-specific action support on a fixed KIT training fold.

Usage: python -B scripts/mq27_kit.py ACTIONS.zip MQ16_PLAN NEW.json.
Checksums precede parsing. No video, detector labels, held subject data
or MirrorQA answers are needed. Results are aggregate diagnostics.
"""
import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
from pathlib import Path
import re
from zipfile import ZipFile

from mq8_data import checked, digest, dump
from mq16_fit import load, require
from mq22_contact import PLAN

PIN = "0624c16ffe733ad57cea43620545801bba91881ec1e6a10b4118aee37c6ce0e0"
NAME = re.compile(r"bimacs_rgbd_data_ground_truth/subject_([1-6])/task_([1-9])_[a-z0-9_]+/take_([0-9])\.json")
ACTIONS = ("idle", "approach", "retreat", "lift", "place", "hold", "pour", "cut", "hammer",
           "saw", "stir", "screw", "drink", "wipe")
TRAIN = tuple(range(1, 6))
VERBS = ("hold holds holding held", "pour pours poured pouring", "cut cuts cutting",
         "hammer hammers hammered hammering", "saw saws sawed sawn sawing", "stir stirs stirred stirring",
         "screw screws screwed screwing", "drink drinks drank drunk drinking", "wipe wipes wiped wiping")


def members(names):
    """Whitelist by subject before any annotation member is opened."""
    accepted = {}
    for path in names:
        if path.endswith("/"):
            continue
        match = NAME.fullmatch(path)
        require(match is not None, "unexpected archive structure")
        key = tuple(map(int, match.groups()))
        if key[0] not in TRAIN:
            continue
        require(key not in accepted, "duplicate recording")
        accepted[key] = path
    return accepted


def decode(track):
    require(len(track) >= 3 and len(track) % 2 == 1 and track[0] == 0, "bad boundaries")
    result = []
    for start, label, end in zip(track[::2], track[1::2], track[2::2]):
        require(type(start) is int and type(end) is int and 0 <= start < end <= 100000,
                "invalid interval")
        require(label is None or (type(label) is int and label in range(len(ACTIONS))), "invalid label")
        result.extend([label]*(end-start))
    return result


def joint(record):
    left, right = [decode(record[k+"_hand"]) for k in ("left", "right")]
    require(len(left) == len(right), "different time bases")
    runs = []
    at = 0
    for (a, b), frames in groupby(zip(left, right)):
        end = at + sum(1 for _ in frames)
        runs.append((at, end, a, b))
        at = end
    return runs


def select(runs, length=15, broad=False):
    accepted = []
    for start, end, a, b in runs:
        if None in (a, b) or a == b or end-start < length:
            continue
        if (min(a, b) >= 3 if broad else min(a, b) == 5):
            accepted.append((end-start, start, min(a, b), max(a, b), int(b > a)))
    return sorted(accepted, key=lambda r: (-r[0], r[1]))


def support(records, fields):
    """An item contains person, task, ordered action IDs and the larger action's side."""
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row[i] for i in fields)].append(row)
    people, pairs, stable, mixed = set(), 0, 0, 0
    for group in groups.values():
        sides = [[v[0] for v in group if v[4] == j] for j in (0, 1)]
        if all(sides):
            mixed += 1
            people.update(sides[0]+sides[1])
            pairs += min(map(len, sides))
        if all(len(set(s)) >= 2 for s in sides):
            stable += 1
    return dict(keys=len(groups), both=mixed, two_people_each=stable, pairs=pairs, people=len(people))


def prior(rows, fields):
    def key(r):
        return tuple(r[i] for i in fields)
    correct, ties, unseen, macro = 0., 0, 0, []
    for sub in TRAIN:
        counts = defaultdict(Counter)
        for r in rows:
            if r[0] != sub:
                counts[key(r)][r[4]] += 1
        scores = []
        for row in rows:
            if row[0] != sub:
                continue
            vote = counts[key(row)]
            if not vote:
                unseen += 1
            if vote[1] == vote[0]:
                scores.append(.5)
                ties += 1
            else:
                scores.append(float((vote[1] > vote[0]) == row[4]))
        if scores:
            macro.append(sum(scores)/len(scores))
            correct += sum(scores)
    return dict(hits=correct, ties=ties, unseen=unseen, subjects=len(macro),
                macro=sum(macro)/len(macro) if macro else None)


def summarize(data, length=15, broad=False):
    rows = []
    switches, switches_by_actor = 0, set()
    total = 0
    for (subject, task, _), segments in data.items():
        choices = select(segments, length, broad)
        if not choices:
            continue
        total += len(choices)
        rows.append((subject, task, *choices[0][2:]))
        seen = {(a, b, side) for _, _, a, b, side in choices}
        if any((a, b, 1-side) in seen for a, b, side in seen):
            switches += 1
            switches_by_actor.add(subject)
    larger_right = sum(r[4] for r in rows)
    return dict(records=len(rows), segments=total, people=len({r[0] for r in rows}),
                switches=switches, switch_people=len(switches_by_actor),
                fixed_right=larger_right, fixed_left=len(rows)-larger_right,
                actions={ACTIONS[k]: sum(r[3] == k for r in rows) for k in range(4, 14)},
                support={k: support(rows, v) for k, v in dict(same=(0, 1, 2, 3), task=(1, 2, 3),
                                                          person=(0, 2, 3), pair=(2, 3)).items()},
                priors={k: prior(rows, v) for k, v in dict(global_vote=(), task=(1,),
                                                           pair=(2, 3), joint=(1, 2, 3)).items()})


def lexical(plan):
    require(load(plan/"seal.json")["files"] == PLAN, "MirrorQA version")
    inputs, index = [checked(plan, key, "seal.json") for key in PLAN]
    tokens = [set(re.findall(r"[a-z0-9]+", r["question"].casefold()))
              for r, meta in zip(inputs, index) if meta["part"] == "hand"]
    require(len(tokens) == 324 and len(inputs) == len(index) == 1072, "training questions")
    matches = [{i for i, words in enumerate(tokens) if words.intersection(forms.split())}
               for forms in VERBS]
    other = set().union(*matches[1:])
    return dict(n=len(tokens), counts={k: len(m) for k, m in zip(ACTIONS[5:], matches)},
                other=len(other), both=len(other & matches[0]), any=len(other | matches[0]))


def run(path, plan, out):
    require(digest(path) == PIN, "KIT archive drift")
    with ZipFile(path) as archive:
        names = members(archive.namelist())
        require(len(names) == 450, "training grid")
        data = {k: joint(json.loads(archive.read(name))) for k, name in names.items()}
    counts = Counter()
    for runs in data.values():
        for start, end, a, b in runs:
            reason = ("missing" if None in (a, b) else "same" if a == b else
                      "other" if min(a, b) != 5 else "short" if end-start < 15 else "eligible")
            counts[reason] += 1
    main = summarize(data)
    fixed = main["support"]["same"]
    criteria = dict(same_subject=fixed["pairs"] >= 20 and fixed["people"] >= 3,
                    diverse=main["support"]["task"]["two_people_each"] >= 2)
    dump(out, dict(protocol=digest(Path("reports/mq27_source/protocol.md")), code=digest(Path(__file__)),
                   kit=PIN, mirror_plan=PLAN, mirror_words=lexical(plan), recordings=len(data),
                   segment_reasons=counts, frames=sum(runs[-1][1] for runs in data.values()),
                   main=main, short_allowed=summarize(data, 1), broad=summarize(data, broad=True),
                   action_criteria=criteria, frame_alignment_verified=False))
    print("records", main["records"], "fixed task and person", fixed, "action criteria", criteria)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("path", "plan", "out"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
