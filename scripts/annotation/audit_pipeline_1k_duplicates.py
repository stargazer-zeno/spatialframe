"""Retrieve crop/mirror duplicate candidates; never silently change labels/splits.

Usage: PYTHONPATH=src python scripts/annotation/audit_pipeline_1k_duplicates.py --out RUN
Inputs: audited corpus, current inputs and verified receipts. Outputs: hashed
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


def features(gray):
    height, width = gray.shape
    scale = min(1., 512 / max(height, width))
    gray = cv2.resize(gray, (round(width * scale), round(height * scale)))
    kp, desc = cv2.SIFT_create(nfeatures=250).detectAndCompute(gray, None)
    xy = np.asarray([p.pt for p in kp], dtype=np.float32).reshape(-1, 2)
    return xy, desc if desc is not None else np.empty((0, 128), np.float32)


def geometric_match(first, second):
    """Check distinct keypoint correspondences under a RANSAC homography."""
    ax, ad = first
    bx, bd = second
    if min(len(ad), len(bd)) < 8:
        return None
    matches = cv2.BFMatcher().knnMatch(ad, bd, k=2)
    good = [a for a, b in matches if a.distance < .7 * b.distance]
    # One destination cannot masquerade as several independent correspondences.
    unique = {}
    for match in sorted(good, key=lambda m: m.distance):
        unique.setdefault(match.trainIdx, match)
    good = list(unique.values())
    if len(good) < 8:
        return None
    src = np.float32([ax[m.queryIdx] for m in good])
    dst = np.float32([bx[m.trainIdx] for m in good])
    h, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.)
    if h is None or mask is None or not np.isfinite(h).all():
        return None
    count = int(mask.sum())
    if count < 8 or count / len(good) < .4:
        return None
    return dict(inliers=count, ratio_matches=len(good), inlier_ratio=count / len(good),
                homography=h.tolist())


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
    corpus = read_jsonl(corpus_path)
    inputs = read_jsonl(root / 'inputs.jsonl')
    splits = {r['pair_id']: r['split'] for r in inputs}
    active = set(splits) | {r['sample_id'] for r in read_jsonl(root / 'assistant_reviews.jsonl')
                            if r['status'] == 'verified'}
    exposure = {r['pair_id']: r for r in read_jsonl(root / 'exposure.jsonl')}
    config = dict(host=socket.gethostname(), pid=__import__('os').getpid(),
                  utc=datetime.now(timezone.utc).isoformat(), script_sha256=sha256(__file__),
                  inputs_sha256=sha256(root / 'inputs.jsonl'), corpus_sha256=sha256(corpus_path),
                  receipts_sha256=sha256(root / 'assistant_reviews.jsonl'), seed=20260920,
                  max_side=512, sift_features=250, retrieval_k=8, retrieval_checks=32,
                  minimum_votes=5, ratio=.7, ransac_pixels=3, minimum_inliers=8,
                  scope='All current and quota-reserve sources queried against all corpus images, direct and mirrored',
                  limitation='Approximate local feature retrieval can miss texture-poor or heavily transformed duplicates; visual adjudication required.')
    write_json(out / 'config.json', config)
    feats, owners, descriptors = [], [], []
    for i, row in enumerate(corpus):
        path = Path('data/mirrorqa_dedup_v1/images') / row['image']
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
                gray = cv2.imread(str(Path('data/mirrorqa_dedup_v1/images') / row['image']), 0)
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
                            b_image=other['image'], a_sha256=row['sha256'], b_sha256=other['sha256'],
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
            for col, key in enumerate(('a_image', 'b_image')):
                with Image.open(Path('data/mirrorqa_dedup_v1/images') / edge[key]) as im:
                    thumb = ImageOps.contain(im.convert('RGB'), (480, 245))
                    sheet.paste(thumb, (col * 500, y + 40))
                draw.text((col * 500, y + 20), edge[key], fill='black')
        sheet.save(out / f'pairs_{start_idx + 1:04d}.jpg')
    write_json(out / 'summary.json', dict(status='retrieval_complete_visual_review_pending',
               corpus_images=len(corpus), active_sources=len(active), query_variants=queried,
               candidates=len(edges), seconds=time.monotonic() - start,
               edges_sha256=sha256(out / 'edges.jsonl'), config=config))
    print('COMPLETE', len(edges), flush=True)


if __name__ == '__main__':
    main()
