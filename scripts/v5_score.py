"""Score V5 paired scenes offline and write results.json, README.md and summary.svg.

Usage: python scripts/v5_score.py --gold dev.jsonl --pred base=base.jsonl
       --pred swap=swap.jsonl --out audit
Gold stores id, group, roles, d, f and y; predictions store id and pred.
Each answer matrix is [front, right] by [AA, AB, BA, BB]. No model is run.
"""
import argparse
import hashlib
import json
import math
import re
from html import escape
from pathlib import Path

import numpy as np


AXES = ("front", "right")
EDGES = {"heading": ((0, 1), (2, 3)), "position": ((0, 2), (1, 3)),
         "diagonal": ((0, 3), (1, 2))}
CONTROLS = {
    "constant_0": "固定 0",
    "constant_1": "固定 1",
    "oracle_camera": "真位移，固定相机朝向",
    "oracle_self": "真位移，固定为站位车的真实朝向",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_fields(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, f"duplicate field {k}")
        result[k] = v
    return result


def answers(matrix, nullable):
    require(isinstance(matrix, list) and len(matrix) == 2, "expected front/right")
    out = []
    for axis in matrix:
        require(isinstance(axis, list) and len(axis) == 4, "expected AA AB BA BB")
        require(all((nullable and v is None) or (type(v) is int and v in (0, 1))
                    for v in axis), "expected binary answers or prediction null")
        out.append([-1 if v is None else v for v in axis])
    return out


def vector_pair(value):
    require(isinstance(value, list) and len(value) == 2, "expected two vectors")
    for v in value:
        require(isinstance(v, list) and len(v) == 2 and
                all(type(x) in (float, int) and math.isfinite(x) for x in v)
                and math.hypot(*v) > 0, "invalid direction")


def identifier(v):
    return (isinstance(v, str) and bool(v.strip())) or type(v) is int


def read_rows(path, gold=False):
    raw = Path(path).read_bytes()
    rows = {}
    for line, text in enumerate(raw.splitlines(), 1):
        try:
            r = json.loads(text, object_pairs_hook=unique_fields)
            require(isinstance(r, dict) and identifier(r.get("id")), "invalid id")
            uid = r["id"]
            require(uid not in rows, f"duplicate id {uid}")
            if gold:
                require(identifier(r["group"]), "invalid group")
                roles = r["roles"]
                require(isinstance(roles, list) and len(roles) == 3 and
                        all(identifier(v) for v in roles) and len(set(roles)) == 3,
                        "expected three distinct roles")
                for key in ("d", "f"):
                    vector_pair(r[key])
                answers(r["y"], False)
                rows[uid] = r
            else:
                rows[uid] = answers(r["pred"], True)
        except (KeyError, ValueError, OverflowError) as exc:
            raise ValueError(f"{path}:{line}: {exc}") from exc
    require(not gold or rows, "empty gold")
    return rows, hashlib.sha256(raw).hexdigest()


def controls(gold):
    """Camera faces +z. For forward (fx, fz), the right vector is (fz, -fx)."""
    d = np.asarray([r["d"] for r in gold], dtype=float)
    f = np.asarray([r["f"] for r in gold], dtype=float)
    out = {f"constant_{v}": np.full((len(gold), 2, 4), v) for v in (0, 1)}
    for name, heading in (("oracle_camera", np.broadcast_to([0., 1.], f.shape)),
                          ("oracle_self", f)):
        front = (d * heading).sum(-1)
        right = d[:, :, 0] * heading[:, :, 1] - d[:, :, 1] * heading[:, :, 0]
        out[name] = np.repeat((np.stack((front, right), 1) > 0).astype(int), 2, axis=2)
    return out


def events(y, predictions):
    """Yield name, hit matrix (methods x scenes x units) and common inclusion mask."""
    valid = predictions >= 0
    correct = predictions == y
    four = correct.all(axis=-1)
    for key, hits in (("axis_four", four), ("question", correct), ("coverage", valid),
                      ("scene_eight", four.all(axis=2)), ("both_axes_fail", ~four.any(axis=2))):
        yield key, hits, None
    # Exploratory diagnostics: keep denominators common even when models solve
    # different within-object questions. Conditioning would break paired deltas.
    own = correct[:, :, :, (0,3)].all(axis=-1)
    cross = correct[:, :, :, (1,2)].all(axis=-1)
    yield "own_pair", own, None
    yield "cross_pair", cross, None
    yield "own_only", own & ~cross, None
    yield "constant_valid", valid.all(-1) & (predictions == predictions[..., :1]).all(-1), None
    for axis, label in enumerate(AXES):
        yield label + "_four", four[:, :, axis], None
        yield label + "_question", correct[:, :, axis], None
        yield label + "_coverage", valid[:, :, axis], None

    # Each edge changes exactly one role. Never compare AA to BB as a single switch.
    left, right = np.array(EDGES["heading"] + EDGES["position"] + EDGES["diagonal"]).T
    change = y[:, :, left] != y[:, :, right]
    pair_ok = correct[:, :, :, left] & correct[:, :, :, right]
    pair_bad = ~(correct[:, :, :, left] | correct[:, :, :, right])
    both_valid = valid[:, :, :, left] & valid[:, :, :, right]
    for label, a in (("all", slice(None)), ("front", slice(0, 1)), ("right", slice(1, 2))):
        for factor, e in (("both", slice(0, 4)), ("heading", slice(0, 2)),
                          ("position", slice(2, 4)), ("diagonal", slice(4, 6))):
            for bucket, mask in (("change", change), ("keep", ~change)):
                for kind, hits in (("both_correct", pair_ok), ("both_fail", pair_bad),
                                   ("both_wrong_valid", pair_bad & both_valid)):
                    name = f"{label}_{factor}_{bucket}_{kind}"
                    yield name, hits[:, :, a, e], mask[:, a, e]


def summarize(y, predictions, groups, names, draws, seed):
    """Paired ratio bootstrap with unequal cluster sizes and variable slice counts."""
    group_index = {}
    g = [group_index.setdefault(s, len(group_index)) for s in groups]
    n = len(group_index)
    cells, counts = {}, []
    for key, hit, mask in events(y, predictions):
        hit = hit.reshape(len(names), len(y), -1)
        mask = (np.ones(hit.shape[1:], dtype=bool) if mask is None
                else mask.reshape(len(y), -1))
        hit = hit & mask
        denom = mask.sum(1)
        k = int(denom.sum())
        active = len({g[i] for i in np.flatnonzero(denom)})
        scores = {}
        for j, name in enumerate(names):
            a = int(hit[j].sum())
            s = {"count": a, "rate": a / k if k else None}
            if j:
                win = int((hit[j] & ~hit[0]).sum())
                loss = int((hit[0] & ~hit[j]).sum())
                s.update(only_method=win, only_reference=loss, net=win-loss,
                         delta_pp=100*(win-loss)/k if k else None, ci95_pp=None)
            scores[name] = s
        cells[key] = {"n": k, "groups": active, "scores": scores, "valid_draws": 0}
        # First column is support. Other columns are paired event-count differences.
        block = np.zeros((n, len(names)), dtype=float)
        total = hit.sum(axis=2)
        np.add.at(block, g, np.column_stack((denom, (total[1:] - total[0]).T)))
        counts.append(block)
    if n < 2:
        return cells
    rng = np.random.default_rng(seed)
    blocks = np.concatenate(counts, axis=1)
    # Keep the resampling unit intact across axes, interventions and methods.
    width = max(1, min(256, 500000 // n))
    samples = np.empty((draws, len(cells), len(names)-1), dtype=float)
    for start in range(0, draws, width):
        m = min(width, draws - start)
        idx = rng.integers(n, size=(m, n))
        w = np.bincount((idx + n*np.arange(m)[:, None]).ravel(),
                        minlength=m*n).reshape(m, n)
        sums = (w @ blocks).reshape(m, len(cells), len(names))
        with np.errstate(invalid="ignore"):
            samples[start:start+m] = 100*sums[:, :, 1:] / sums[:, :, :1]
    for j, cell in enumerate(cells.values()):
        if cell["groups"] < 2:
            continue
        values = samples[:, j]
        values = values[np.isfinite(values[:, 0])]
        cell["valid_draws"] = len(values)
        if len(values):
            ci = np.quantile(values, (.025, .975), axis=0)
            for name, interval in zip(names[1:], ci.T):
                cell["scores"][name]["ci95_pp"] = interval.tolist()
    return cells


def score(gold, specs, seed=20261224, bootstrap=10000):
    require(bootstrap > 0 and seed >= 0 and specs, "need predictions, positive draws and nonnegative seed")
    rows, gold_sha = read_rows(gold, True)
    predictions, sources = {}, {}
    for spec in specs:
        name, sep, path = spec.partition("=")
        require(bool(sep and path and re.fullmatch(r"[\w.-]{1,48}", name)), "use name=pred.jsonl")
        require(name not in predictions and name not in CONTROLS, f"duplicate/reserved method {name}")
        supplied, digest = read_rows(path)
        unknown = supplied.keys() - rows.keys()
        require(not unknown, f"unknown prediction ids ({len(unknown)})")
        missing = len(rows) - len(supplied)
        predictions[name] = [supplied.get(uid, [[-1]*4]*2) for uid in rows]
        sources[name] = {"sha256": digest, "missing_rows": missing}
    items = list(rows.values())
    groups = [r["group"] for r in items]
    y = np.asarray([r["y"] for r in items], dtype=int)
    predictions.update(controls(items))
    names = list(predictions)
    metrics = summarize(y, np.asarray(list(predictions.values())), groups, names, bootstrap, seed)
    return dict(version=1, scenes=len(rows), groups=len(set(groups)), seed=seed,
                bootstrap=bootstrap, numpy=np.__version__, reference=names[0], methods=names,
                primary="axis_four", gold_sha256=gold_sha, predictions=sources,
                controls=CONTROLS, metrics=metrics)


def rate(s):
    return "—" if s["rate"] is None else f'{100*s["rate"]:.2f}%'


def difference(s):
    if s.get("delta_pp") is None:
        return "—"
    bounds = s["ci95_pp"]
    ci = "区间不可估" if not bounds else f"[{bounds[0]:+.2f}, {bounds[1]:+.2f}]"
    return f'{s["delta_pp"]:+.2f} {ci}'


def markdown(report):
    metrics = report["metrics"]
    primary = metrics["axis_four"]["scores"]
    lines = [
        "# V5 交叉参考系评分",
        "",
        "用于核查每个场景内更换站位车或朝向车时的判断。先读四题全对率，再看单轴、逐题和成对结果。",
        "",
        f'共 {report["scenes"]} 个场景、{report["groups"]} 个来源组。首方法 {report["reference"]} 为对照。',
        "AA、AB、BA、BB 的首字母是站位车，次字母是朝向车。前后与左右两轴分别以“前”和“右”为 1。",
        "缺行按整场缺答处理，所有缺答均计错。有效作答率分母为全部问题。",
        "",
        "![四题全对率](summary.svg)",
        "",
        "## 主指标",
        "",
        "每个场景在每条轴上贡献一个四题单元。仅四题全对记一次成功。",
        "净纠错为仅本方法成功的单元数减仅对照成功的单元数，差值为本方法减对照，单位为百分点。",
        "",
        "|方法|四题全对|比例|仅本方法|仅对照|净纠错|差值及 95% 区间|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in primary.items():
        lines.append(f'|{name}|{s["count"]}/{metrics["axis_four"]["n"]}|{rate(s)}|'
                     f' {s.get("only_method", "—")} | {s.get("only_reference", "—")} |'
                     f' {s.get("net", "—")} | {difference(s)} |')
    lines.extend([
        "",
        "## 诊断",
        "",
        "双轴均失表示同场景两轴均未四题全对。逐题净纠错以题为单位。",
        "",
        "|方法|前后四题全对|左右四题全对|八题全对|双轴均失 ↓|逐题正确|逐题净纠错|有效作答|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name in primary:
        keys = ("front_four", "right_four", "scene_eight", "both_axes_fail", "question")
        values = "|".join(rate(metrics[key]["scores"][name]) for key in keys)
        net = metrics["question"]["scores"][name].get("net", "—")
        lines.append(f'|{name}|{values}|{net}|{rate(metrics["coverage"]["scores"][name])}|')
    lines.extend([
        "",
        "## 自身视角与交叉视角（探索性）",
        "",
        "每项分母均为场景数乘二。固定回答要求同轴四题均有效且回答相同，并不意味着四题都错。",
        "",
        "|方法|AA 和 BB 都对|AB 和 BA 都对|自身都对但交叉未全对|同轴固定回答|",
        "|---|---:|---:|---:|---:|",
    ])
    for name in primary:
        cols = ("own_pair", "cross_pair", "own_only", "constant_valid")
        lines.append("|"+name+"|"+"|".join(str(metrics[k]["scores"][name]["count"]) for k in cols)+"|")
    lines.extend([
        "",
        "## 应变与保持",
        "",
        "以同轴金标是否改变划分应变与保持。各格报告两题都对率 / 两题都错率，后者含缺答。",
        "单因素合计含换朝向 AA–AB、BA–BB 和换站位 AA–BA、AB–BB。对角 AA–BB、AB–BA 同时换两项，单列。",
        "",
        "|干预|金标|题对数|方法|双对 / 双错 ↓|双对差值及 95% 区间|",
        "|---|---|---:|---|---:|---:|",
    ])
    for factor, title in (("both", "单因素合计"), ("heading", "换朝向"),
                          ("position", "换站位"), ("diagonal", "对角")):
        for bucket, kind in (("change", "应变"), ("keep", "保持")):
            prefix = f"all_{factor}_{bucket}_both_"
            ok, bad = metrics[prefix+"correct"], metrics[prefix+"fail"]
            for name, s in ok["scores"].items():
                lines.append(f'|{title}|{kind}|{ok["n"]}|{name}|{rate(s)} / '
                             f'{rate(bad["scores"][name])}|{difference(s)}|')
    lines.extend([
        "",
        "## 对照与统计口径",
        "",
        "- constant_0 与 constant_1 始终选同一答案。oracle_camera 使用真实位移和相机正向 +z，"
        "oracle_self 使用真实位移和站位车自身真实朝向。两者均读取特权几何信息，仅用于诊断，无法据此估计部署性能。",
        "- 相机坐标 x 向右、z 向远，朝向 (fx, fz) 对应右向 (fz, −fx)，投影严格大于零取 1。",
        f'- 按来源组有放回配对抽样 {report["bootstrap"]} 次，种子 {report["seed"]}。'
        "每次汇总抽中组的全部单元计算率差，取 2.5% 和 97.5% 分位点。"
        "切片少于两组时不估区间，零分母抽样不计。小样本区间需谨慎解释，诊断切片未校正多重比较。",
        "- [机器可读结果](results.json) 含输入摘要、缺行数、按轴与干预拆分、有效抽样数及各指标配对差值。"
        "both_wrong_valid 表示两题均作答且均错误占该切片全部题对的比例。",
    ])
    return "\n".join(lines) + "\n"


def svg(report):
    scores = report["metrics"]["axis_four"]["scores"]
    width, h = 900, 68 + 36*len(scores)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {h}" role="img">',
        '<title>All four answers correct per scene and axis, 0–100%</title>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="14" fill="#142942">',
        '<text x="16" y="26" font-weight="bold">Scene × axis · 4/4</text>',
        '<text x="350" y="26">0%</text><text x="750" y="26">100%</text>',
    ]
    for i, (name, s) in enumerate(scores.items()):
        y = 44 + i*36
        fill = "#637489" if name in CONTROLS else ("#20578b" if i == 0 else "#008271")
        fit = ' textLength="315" lengthAdjust="spacingAndGlyphs"' if len(name) > 21 else ""
        lines.extend([
            f'<text x="16" y="{y+15}"{fit}>{escape(name)}</text>',
            f'<rect x="350" y="{y}" width="430" height="20" fill="#e8eef3"/>',
            f'<rect x="350" y="{y}" width="{430*s["rate"]:.3f}" height="20" fill="{fill}"/>',
            f'<text x="798" y="{y+15}">{rate(s)}</text>',
        ])
    return "\n".join(lines + ["</g></svg>", ""])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--pred", action="append", required=True, metavar="NAME=FILE")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args(argv)
    paths = [args.out / name for name in ("results.json", "README.md", "summary.svg")]
    try:
        require(not any(p.exists() for p in paths), "existing outputs, use a new folder")
        report = score(args.gold, args.pred, args.seed, args.bootstrap)
        files = (json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                 markdown(report), svg(report))
        args.out.mkdir(parents=True, exist_ok=True)
        for path, body in zip(paths, files):
            with path.open("x", encoding="utf-8") as f:
                f.write(body)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
