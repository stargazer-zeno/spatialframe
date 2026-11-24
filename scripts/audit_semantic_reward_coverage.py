"""Recount training rewards by question from a frozen semantic-gain run.

Run with RUN TRAIN_GOLD as arguments. Emits JSON to stdout with training-only
coverage by family and initial correctness, verified against the freeze receipts.
"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def reward_coverage(run, gold_file):
    freeze = read(run / "heads_freeze.json")
    protocol = read(run / "protocol.json")
    protocol_hash = checksum(run / "protocol.json")
    check(freeze["protocol"] == protocol_hash, "Protocol changed after freezing")
    inputs = run / "train_inputs.json"
    rows = read(inputs)
    gold_rows = [json.loads(line) for line in gold_file.read_text().splitlines() if line.strip()]
    gold = {row["id"]: row for row in gold_rows}
    ids = [row["id"] for row in rows]
    check(len(ids) == len(set(ids)) == len(gold_rows) and set(ids) == set(gold), "Training ID mismatch")
    result = dict(n=len(rows), train_inputs_sha256=checksum(inputs),
                  train_gold_sha256=checksum(gold_file), protocol_sha256=protocol_hash, seeds={})
    indices = defaultdict(list)
    labels, parent_p = [], []
    for i, row in enumerate(rows):
        truth = gold[row["id"]]
        label = "ABCD".index(truth["answer"])
        logits = row["base_logits"]
        check(0 <= label < len(logits) == truth["n"] == row["n"], "Invalid option axis")
        exp = [math.exp(v - max(logits)) for v in logits]
        parent_p.append(exp[label] / sum(exp))
        labels.append(label)
        kind = "wrong" if row["parent"] != label else "correct"
        indices[kind].append(i)
        indices[truth["family"] + "_" + kind].append(i)
    for seed in protocol["seeds"]:
        arm = f"RL_{seed}"
        folder = run / arm
        hashes = {k: checksum(folder / name) for k, name in (
            ("head_sha256", "head.json"), ("raw_sha256", "trace.jsonl.gz"), ("replay_sha256", "replay.json"))}
        check(hashes == freeze["heads"][arm], f"Receipt changed for {arm}")
        head = read(folder / "head.json")
        training, deps = head["training"], head["inputs"]
        check(deps["train_inputs"] == result["train_inputs_sha256"] and deps["gold"] == result["train_gold_sha256"]
              and deps["protocol"] == protocol_hash, "Input binding mismatch")
        draws = training["draws_per_question"]
        visits = [set() for _ in rows]
        first = [None] * len(rows)
        total = [0] * len(rows)
        mixed = [0] * len(rows)
        steps = 0
        with gzip.open(folder / "trace.jsonl.gz", "rt") as stream:
            for line in stream:
                step = json.loads(line)
                steps += 1
                for i, actions, saved in zip(step["rows"], step["actions"], step["reward_bits"], strict=True):
                    check(0 <= i < len(rows) and step["epoch"] not in visits[i], "Duplicate or invalid visit")
                    check(len(actions) == draws and all(0 <= a < rows[i]["n"] for a in actions), "Invalid draw")
                    wins = [int(a == labels[i]) for a in actions]
                    check(wins == saved, "Saved reward disagrees with the sampled option")
                    n_correct = sum(wins)
                    if not visits[i]:
                        first[i] = n_correct
                    visits[i].add(step["epoch"])
                    total[i] += n_correct
                    mixed[i] += int(0 < n_correct < draws)
        epochs = training["epochs"]
        replay = dict(steps=steps, samples=len(rows) * epochs * draws, rewarded=sum(total))
        check(all(len(x) == epochs for x in visits) and replay == read(folder / "replay.json"), "Incomplete replay")
        groups = {}
        for key, ix in indices.items():
            groups[key] = dict(questions=len(ix), parent_median_gold_probability=round(median(parent_p[i] for i in ix), 5),
                               parent_gold_probability_under_005=sum(parent_p[i] < .05 for i in ix),
                               first_visit_without_success=sum(first[i] == 0 for i in ix),
                               no_correct_draw_in_training=sum(total[i] == 0 for i in ix),
                               visits_with_both_rewards=sum(mixed[i] for i in ix), total_visits=len(ix) * epochs)
        result["seeds"][seed] = dict(replay=replay, hashes=hashes, groups=groups)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("train_gold", type=Path)
    args = parser.parse_args()
    print(json.dumps(reward_coverage(args.run, args.train_gold), indent=2, ensure_ascii=False))
