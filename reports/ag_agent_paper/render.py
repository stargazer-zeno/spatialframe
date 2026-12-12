"""Rebuild manuscript tables or Figure 2 from the archived JSON reports; see appendix.md."""
import argparse
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
SIZES = ("4B", "9B")


def read(stage, filename="metrics"):
    return json.loads((REPORTS / stage / (filename + ".json")).read_text())


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, rows)])


def main_table():
    src = read("paper_p5_final", "main_table")
    methods = {}
    for row in src["rows"]:
        methods.setdefault(row["method"], {})[row["size"]] = row
    rows = []
    for method, sizes in methods.items():
        cells = []
        for dataset in ("official", "p5"):
            for size in SIZES:
                entry = sizes[size][dataset]
                cells.append(f"{100*entry['vanilla']:.2f} / {100*entry['circular']:.2f}")
        rows.append([method, *cells])
    gpt = read("paper_p1_baselines")["test"]["arms"]["GPT-4.1 (exact option)"]
    direct = " / ".join(f"{100*gpt[m]['mean']:.2f}" for m in ("vanilla", "circular"))
    rows.append(["GPT-4.1（exact option）", direct, direct, "未评测", "未评测"])
    return table(["方法", "历史 4B", "历史 9B", "新来源 4B", "新来源 9B"], rows)


def ablation():
    scale = read("paper_p4_scale_9b")["test"]["scale"]
    rows = []
    for name in ("SFT-Single minus Zero-shot", "SFT-Cyclic minus SFT-Single",
                 "RO minus SFT-Cyclic", "R-Marked minus RO", "Init minus R-Marked",
                 "Always-Call minus Init"):
        metric = "circular" if name.startswith("SFT-Cyclic") else "vanilla"
        cells = [name.replace(" minus ", " − "), metric.title()]
        for size in ("four", "nine"):
            s = scale[name][metric][size]
            cells.extend([f"{100*s['mean']:+.2f}", f"{int(sum(s['fixed']))} / {int(sum(s['harmed']))}"])
        rows.append(cells)
    return table(["相邻分支", "指标", "4B Δ pp", "4B 纠错 / 致错", "9B Δ pp", "9B 纠错 / 致错"], rows)


def grpo():
    seeds = read("interactive_grpo_v2", "official_metrics")["seeds"]
    rows = []
    for key, label in [("Init", "原路由、原回答器"), ("new_route", "GRPO 路由、原回答器"),
                       ("old_route", "原路由、GRPO 回答器"), ("GRPO", "GRPO 路由及回答器"),
                       ("CE", "同输入追加监督")]:
        counts = [seeds[s]["counts"][key] for s in sorted(seeds)]
        accuracy = mean(seeds[s]["counts"][key] / seeds[s]["n"] for s in seeds)
        rows.append([label, *counts, f"{accuracy:.2%}"])
    return table(["组合", *sorted(seeds), "历史测试原序"], rows)


def frame_tables(metrics):
    rows = []
    for size in SIZES:
        for arm in ("R-Marked", "Init"):
            scores = metrics["frames"]["results"][size]["Vanilla"][arm]
            rows.append([size, arm, *(f"{scores[k]['accuracy']:.2%}" for k in ("body", "screen", "both"))])
    frames = table(["骨干", "读出", "身体题", "画面题", "同图两题均对"], rows)
    conditions = metrics["interventions"]["results"]
    rows = []
    for key, label in [("clean", "原观察"), ("remove", "移除观察"), ("flip", "翻转符号"), ("wrong", "错框")]:
        data = conditions["agent"]["vanilla"][key]
        rows.append([label, f"{conditions['overlay']['vanilla'][key]['acc']:.2%}", f"{data['acc']:.2%}",
                     " / ".join(map(str, data["exposed"])), f"{sum(data['fixed'])} / {sum(data['harmed'])}"])
    intervention = table(["条件", "标记图对照", "AG-Agent", "干预覆盖数（逐种子）", "AG-Agent 纠错 / 致错"], rows)
    return frames, intervention


def costs(metrics):
    rows = []
    for name, s in metrics["systems"]["arms"].items():
        t = s["totals"]
        rows.append([name, f"{sum(s['correct_by_seed'])}/{s['measured_runs']}", t["call"],
                     *(f"{s[k]:.2f}" for k in ("mean_seconds", "p50_seconds", "p95_seconds")),
                     t["attempts"], f"{t['prompt_tokens']:,} / {t['completion_tokens']:,}",
                     f"{t['visual_tokens']/s['measured_runs']:.1f}", f"{s['device_peak_bytes']/2**30:.2f}"])
    return table(["策略", "答对", "工具调用", "均值 s", "P50 s", "P95 s", "HTTP 尝试",
                  "API 输入 / 输出 token", "本地视觉 token/题", "峰值 GiB"], rows)


def local_costs():
    rows = []
    for seed, record in sorted(read("paper_p1_baselines", "dev_pipeline_latency").items()):
        cells = [seed]
        for arm in ("local", "hybrid"):
            cells.append(" / ".join(f"{record[arm][key]:.2f}" for key in ("mean_s", "p50_s", "p95_s")))
        rows.append(cells)
    return table(["种子", "纯本地（均值 / P50 / P95 秒）", "混合 API（均值 / P50 / P95 秒）"], rows)


def render_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = read("paper_p3a_routing")["test"]
    fronts = read("paper_p3a_routing", "pareto_points")["test"]["call_rate"]
    live = read("paper_p6_mechanisms")["systems"]["arms"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.4), layout="constrained")
    for family, color, style in [("RL", "#176d75", "-"), ("Entropy", "#bd5c27", "--"),
                                 ("Margin", "#7657a0", ":"), ("CE-budget", "#444951", "-.")]:
        points = sorted((100*data[k]["call_rate"], 100*data[k]["vanilla"]["mean"]) for k in fronts[family])
        x, y = zip(*points)
        a.plot(x, y, linestyle=style, color=color, label=family, linewidth=1.9)
    for key, marker, short in [("RL:0.090", "o", "B"), ("RL:0.010", "s", "H")]:
        r = data[key]
        x, y = 100*r["call_rate"], 100*r["vanilla"]["mean"]
        a.scatter(x, y, marker=marker, c="#111111", s=26, zorder=5)
        a.annotate(short, (x, y), xytext=(-9, 7), textcoords="offset points")
    a.set(xlabel="Tool call rate (%)", ylabel="Vanilla accuracy (%)",
          title="A   Historical test · 1,107 questions")
    a.legend(loc="lower right", frameon=False)
    for name, s in live.items():
        vals = [100*c/(s["measured_runs"]/len(s["correct_by_seed"])) for c in s["correct_by_seed"]]
        x, y = s["mean_seconds"], mean(vals)
        b.errorbar(x, y, yerr=[[y-min(vals)], [max(vals)-y]], fmt="o", color="#176d75", capsize=4)
        offset = (6, -13) if name == "Always-Skip" else (-7, 7)
        b.annotate(name, (x,y), xytext=offset, textcoords="offset points",
                   ha="left" if name == "Always-Skip" else "right", fontsize=9)
    b.set(xlabel="Measured mean latency (seconds / question)", ylabel="Vanilla accuracy (%)",
          title="B   Live dev subset · 100 questions", xlim=(-2, 42), ylim=(66, 87))
    for ax in (a,b):
        ax.grid(axis="y", color="#d7dce1", lw=0.6)
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(HERE / "figure2.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="update only the numbered table blocks")
    parser.add_argument("--figure", action="store_true", help="also regenerate the PNG using Matplotlib")
    args = parser.parse_args()
    path = HERE / "README.md"
    original = path.read_text()
    rendered = original
    metrics = read("paper_p6_mechanisms")
    blocks = [main_table(), ablation(), grpo(), *frame_tables(metrics), costs(metrics), local_costs()]
    for label, block in zip(("1","2","3","4a","4b","5","5b"), blocks):
        start, end = f"<!-- table-{label} -->", f"<!-- /table-{label} -->"
        if rendered.count(start) != 1 or rendered.count(end) != 1:
            raise ValueError(f"Missing or repeated table marker {label}")
        before, rest = rendered.split(start)
        _, after = rest.split(end)
        rendered = before + start + "\n\n" + block + "\n\n" + end + after
    if args.write:
        path.write_text(rendered)
    elif original != rendered:
        raise SystemExit("The manuscript differs from the archived tables")
    if args.figure:
        render_figure()
    print("Verified all seven blocks in Tables 1–5.")


if __name__ == "__main__":
    main()
