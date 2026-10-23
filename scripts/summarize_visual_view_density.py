"""Summarize actual rendered points/edges without inference or answer labels.

Usage: python scripts/summarize_visual_view_density.py --views JSONL --output
NEW_DIR [--plot]. Optional matplotlib is used only by the reporting process;
inputs are immutable view metadata, outputs are counts, figures and hashes.
"""
import argparse
from collections import Counter, defaultdict
import importlib.metadata
import json
from pathlib import Path

from mirrorframe.io import read_jsonl, sha256, write_json

VARIANTS = ('V2', 'V3', 'V4')
SPLITS = ('old_train', 'new_train', 'calibration', 'old_dev', 'new_eval')


def summarize(rows):
    """Count source executions once; failed views contain zero visible points."""
    unique = {}
    for row in rows:
        key = row['split'], row['execution_key']
        geometry = {v: dict(fallback=row['views'][v]['fallback'],
                            points=[] if row['views'][v]['fallback'] else row['views'][v]['point_positions'],
                            edges=[] if row['views'][v]['fallback'] else row['views'][v]['edges'])
                    for v in VARIANTS}
        if key in unique and unique[key] != geometry:
            raise ValueError('conflicting visible geometry for shared execution')
        unique[key] = geometry
    grouped = defaultdict(list)
    for (split, _), geometry in unique.items():
        if geometry['V3']['points'] != geometry['V4']['points']:
            raise ValueError('V4 must preserve V3 points')
        grouped[split].append(geometry)
    result = {}
    for split, items in grouped.items():
        result[split] = {}
        for variant in VARIANTS:
            point_hist = Counter(len(item[variant]['points']) for item in items)
            edge_hist = Counter(len(item[variant]['edges']) for item in items)
            result[split][variant] = dict(
                n=len(items), fallbacks=sum(item[variant]['fallback'] for item in items),
                point_count_hist=dict(sorted(point_hist.items())),
                edge_count_hist=dict(sorted(edge_hist.items())),
                mean_rendered_points=sum(k*v for k, v in point_hist.items())/len(items))
    return dict(question_rows=len(rows), unique_executions=len(unique), by_split=result,
                unit='One cached source execution per split; paired questions deduplicated',
                scope='Visible rendered metadata, not geometry accuracy or new evidence',
                fallback='Zero displayed points and edges; all failures retained', evidence_verified=False)


def plot(summary, output):
    """Export a standalone plot using optional process-local matplotlib."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    splits = [s for s in SPLITS if s in summary['by_split']]
    figure, axes = plt.subplots(2, len(splits), figsize=(3.2*len(splits), 6), squeeze=False)
    for col, split in enumerate(splits):
        values = summary['by_split'][split]
        maximum = max(int(k) for v in VARIANTS for k in values[v]['point_count_hist'])
        xs = list(range(maximum+1))
        for variant, offset, color in [('V2', -.2, '#377eb8'), ('V3', .2, '#ff7f00')]:
            item = values[variant]
            heights = [100*item['point_count_hist'].get(x, 0)/item['n'] for x in xs]
            axes[0, col].bar([x+offset for x in xs], heights, width=.4, label=variant, color=color)
        axes[0, col].set_title(f"{split} (n={values['V2']['n']})")
        axes[0, col].set_xlabel('Rendered point positions')
        item = values['V4'];maximum_edges = max(int(k) for k in item['edge_count_hist'])
        edges = list(range(maximum_edges+1))
        axes[1, col].bar(edges, [100*item['edge_count_hist'].get(x, 0)/item['n'] for x in edges], color='#4daf4a')
        axes[1, col].set_xlabel('Rendered edges (V4)')
        for ax in axes[:, col]:
            ax.set_ylim(0, 100);ax.set_ylabel('Executions (%)');ax.grid(axis='y', alpha=.2)
        axes[0, col].legend()
    figure.suptitle('Actual displayed geometry; zero includes fallback. Locations may be incorrect.')
    figure.tight_layout(rect=(0, 0, 1, .95))
    for suffix in ('svg', 'png'):
        figure.savefig(output/('rendered_geometry_distribution.'+suffix), dpi=160)
    plt.close(figure)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--views', required=True);parser.add_argument('--output', required=True)
    parser.add_argument('--plot', action='store_true');args=parser.parse_args()
    views=Path(args.views).resolve();out=Path(args.output).resolve();out.mkdir(parents=True, exist_ok=False)
    summary=summarize(read_jsonl(views));write_json(out/'counts.json', summary)
    if args.plot:plot(summary, out)
    manifest=dict(input=str(views), input_sha256=sha256(views), generator_sha256=sha256(Path(__file__)),
                  packages={name:importlib.metadata.version(name) for name in ('matplotlib', 'numpy')} if args.plot else {},
                  files={p.name:sha256(p) for p in out.iterdir() if p.is_file()},
                  no_model_inference=True, evidence_verified=False)
    write_json(out/'manifest.json', manifest)
    print('Source executions:', summary['unique_executions'])


if __name__=='__main__':main()
