"""Retrieve remaining v5 source crop/mirror candidates against all prior images.

Usage: PYTHONPATH=src python scripts/annotation/audit_pipeline_1k_final_duplicates.py --out RUN
Inputs: audited old corpus, successful acquired images, current inputs/exposure. Outputs: hashed
inventory, SIFT geometric matches and contact sheets for actual visual review.
This is a retrieval audit, not a proof of exhaustive visual independence.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from mirrorframe.io import read_jsonl, write_json, write_jsonl, sha256


# Reuse the already tested feature and geometric verification implementation.
from audit_pipeline_1k_duplicates import features, geometric_match


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(20260920)
    start = time.monotonic()
    root = Path('data/annotations/pipeline_1k_v1')
    corpus_path = Path('artifacts/audit/manifest.jsonl')
    old = read_jsonl(corpus_path)
    downloads = Path('data/annotations/pipeline_1k_sources_v5/downloads.jsonl')
    topup_downloads = Path('data/annotations/pipeline_1k_sources_v4/downloads.jsonl')
    intermediate_downloads = Path('data/annotations/pipeline_1k_sources_v3/downloads.jsonl')
    previous_downloads = Path('data/annotations/pipeline_1k_sources_v2/downloads.jsonl')
    query_rows = [r for r in read_jsonl(downloads) if r['status'] == 'downloaded']
    previous = [r for r in read_jsonl(previous_downloads) if r['status'] == 'downloaded']
    previous += [r for r in read_jsonl(intermediate_downloads) if r['status'] == 'downloaded']
    previous += [r for r in read_jsonl(topup_downloads) if r['status'] == 'downloaded']
    new = previous + query_rows
    corpus = [dict(r, path=str((Path('data/mirrorqa_dedup_v1/images') / r['image']).resolve()), origin='historical_corpus') for r in old]
    corpus += [dict(sample_id=r['sample_id'], image=Path(r['path']).name, path=r['path'], sha256=r['sha256'], origin='acquired', candidate_rank=r['candidate_rank']) for r in new]
    if len({r['sample_id'] for r in corpus}) != len(corpus):
        raise ValueError('duplicate source IDs in inventory')
    write_jsonl(out / 'inventory.jsonl', corpus)
    inputs = read_jsonl(root / 'inputs.jsonl')
    splits = {r['pair_id']: r['split'] for r in inputs}
    active = {r['sample_id'] for r in query_rows}
    exposure = {r['pair_id']: r for r in read_jsonl(root / 'exposure.jsonl')}
    config = dict(host=socket.gethostname(), pid=__import__('os').getpid(),
                  utc=datetime.now(timezone.utc).isoformat(), script_sha256=sha256(__file__),
                  helper_sha256=sha256(Path(__file__).with_name('audit_pipeline_1k_duplicates.py')),
                  exposure_sha256=sha256(root / 'exposure.jsonl'),
                  inputs_sha256=sha256(root / 'inputs.jsonl'), corpus_sha256=sha256(corpus_path),
                  topup_downloads_sha256=sha256(topup_downloads), downloads_sha256=sha256(downloads), previous_downloads_sha256=sha256(previous_downloads), intermediate_downloads_sha256=sha256(intermediate_downloads), inventory_sha256=sha256(out / 'inventory.jsonl'), seed=20260920,
                  max_side=512, sift_features=250, retrieval_k=8, retrieval_checks=32,
                  minimum_votes=5, ratio=.7, ransac_pixels=3, minimum_inliers=8,
                  scope='All 36 successful v5 images queried against 5470 historical plus 160 v2, 54 v3, 80 v4 and 36 v5 images, direct and mirrored',
                  limitation='Approximate local feature retrieval can miss texture-poor or heavily transformed duplicates; visual adjudication required.')
    write_json(out / 'config.json', config)
    (out / 'source.py').write_bytes(Path(__file__).read_bytes())
    (out / 'helper.py').write_bytes(Path(__file__).with_name('audit_pipeline_1k_duplicates.py').read_bytes())
    feats, owners, descriptors = [], [], []
    for i, row in enumerate(corpus):
        path = Path(row['path'])
        if sha256(path) != row['sha256']:
            raise ValueError('image changed: ' + row['sample_id'])
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError('unreadable image: ' + str(path))
        f = features(gray)
        feats.append(f)
        descriptors.append(f[1])
        owners.extend([i] * len(f[1]))
        if (i + 1) % 500 == 0:
            print('FEATURES', i + 1, len(corpus), flush=True)
    owners = np.asarray(owners, dtype=np.int32)
    all_desc = np.concatenate(descriptors)
    index = cv2.flann_Index(all_desc, dict(algorithm=1, trees=4))
    edges, seen, queried = [], set(), 0
    for i, row in enumerate(corpus):
        if row['sample_id'] not in active:
            continue
        for mirrored in (False, True):
            query = feats[i]
            if mirrored:
                gray = cv2.imread(row['path'], 0)
                query = features(cv2.flip(gray, 1))
            if not len(query[1]):
                continue
            neighbors, distances = index.knnSearch(query[1], 8, params=dict(checks=32))
            votes = Counter()
            for ns in neighbors:
                votes.update(set(int(x) for x in owners[ns] if x != i))
            for j, count in sorted(votes.items()):
                key = (min(i, j), max(i, j), mirrored)
                if count < 5 or key in seen:
                    continue
                seen.add(key)
                match = geometric_match(query, feats[j])
                if match is None:
                    continue
                other = corpus[j]
                edge = dict(a=row['sample_id'], b=other['sample_id'], a_image=row['image'],
                            b_image=other['image'], a_path=row['path'], b_path=other['path'], a_sha256=row['sha256'], b_sha256=other['sha256'],
                            a_origin=row['origin'], b_origin=other['origin'],
                            mirrored=mirrored, votes=count, a_split=splits.get(row['sample_id']),
                            b_split=splits.get(other['sample_id']), b_exposure=exposure.get(other['sample_id']),
                            disposition='pending_visual_review_not_proven_duplicate', **match)
                edges.append(edge)
            queried += 1
        if queried % 100 == 0:
            print('QUERIES', queried, 'EDGES', len(edges), flush=True)
            write_jsonl(out / 'partial_edges.jsonl', edges)
    edges.sort(key=lambda e: (-e['inliers'], e['a'], e['b'], e['mirrored']))
    write_jsonl(out / 'edges.jsonl', edges)
    for start_idx in range(0, len(edges), 8):
        sheet = Image.new('RGB', (1000, 8 * 290), 'white')
        draw = ImageDraw.Draw(sheet)
        for offset, edge in enumerate(edges[start_idx:start_idx + 8]):
            y = offset * 290
            draw.text((5, y), f"{start_idx + offset + 1}: inliers={edge['inliers']} mirror={edge['mirrored']} {edge['a_split']} / {edge['b_split']}", fill='black')
            for col, key in enumerate(('a_path', 'b_path')):
                with Image.open(edge[key]) as im:
                    thumb = ImageOps.contain(im.convert('RGB'), (480, 245))
                    sheet.paste(thumb, (col * 500, y + 40))
                draw.text((col * 500, y + 20), Path(edge[key]).name, fill='black')
        sheet.save(out / f'pairs_{start_idx + 1:04d}.jpg')
    write_json(out / 'summary.json', dict(status='retrieval_complete_visual_review_pending',
               corpus_images=len(corpus), active_sources=len(active), query_variants=queried,
               candidates=len(edges), seconds=time.monotonic() - start,
               edges_sha256=sha256(out / 'edges.jsonl'), config=config))
    print('COMPLETE', len(edges), flush=True)


if __name__ == '__main__':
    main()
