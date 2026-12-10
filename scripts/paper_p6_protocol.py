"""Freeze P6 comparison populations, interventions and systems profile before P5 scoring.

Usage: RUN P5_RUN. The profiling sample is drawn by question-ID hash from the
frozen public dev projection. This preparation opens no answer key.
"""
import argparse
import hashlib
from pathlib import Path
from mirrorframe.io import sha256
from paper_p1_direct import INPUT
from paper_p5_final_run import COLLECTION, ROOT
from paper_p5_sources import load, store


def prepare(run, final):
    method = load(COLLECTION/'method_freeze.json')
    dev = INPUT/'dev.json'
    expected = load(ROOT/'reports/paper_p0_readiness/P0_readiness.json')['splits']['dev']
    if sha256(dev)!=expected['sha256']:
        raise ValueError('dev input digest differs')
    items = load(dev)
    if len({r['id'] for r in items})!=len(items) or len(items)!=556:
        raise ValueError('dev denominator')
    keys = sorted((r['id'] for r in items),key=lambda s:hashlib.sha256(('20260920/'+s).encode()).digest())
    sample = run/'profile_ids.json'
    store(sample,keys[:100])
    store(run/'protocol.json',dict(
        p5_release=sha256(final/'protocol.json'), method=sha256(COLLECTION/'method_freeze.json'),
        dev=sha256(dev), sample=sha256(sample), code=sha256(Path(__file__)), seeds=method['sft_seeds'],
        ci=dict(unit='source_group',draws=2000,seed=20260920),
        p6a=dict(population='all 312 released P5 same-target pairs; 233 metadata clusters; Gemini-only labels',
                 arms=['SFT-Cyclic','R-Marked','Init'],backbones=method['backbones'],
                 endpoints=['body','screen','both frames correct','body only','screen only','neither'],
                 metrics=['Vanilla','Circular']),
        p6b=dict(population='entire frozen dev556',backbone='4B',seeds=method['sft_seeds'],
                 arms=['SFT+Overlay','AG-Agent'],conditions=['clean','remove','flip laterality','wrong target'],
                 remove='drop geometry and marked pixels; cyclic raw only',
                 flip='invert left/right reported by the tool, preserve front/hind and target location; unchanged visual scores for symbol-only perturbation',
                 wrong='replace localization with a nonoverlapping distractor, re-render on original and physically forward all cyclic orders; drop original target-specific symbols and use distractor evidence where available',
                 outcomes=['overall and exposed counts','correct to wrong','wrong to correct','paired source CI']),
        p6c=dict(population='100 dev questions selected by sorted SHA256(20260920/id)',backbone='4B',
                 arms=['Always-Skip','Always-Call','Balanced-Pareto'],router=method['routes']['4B']['picks']['Balanced-Pareto'],
                 path='real raw -> pre-call router -> conditional detector/pose/API -> conditional marked forward -> frozen geometric readout',
                 caching='fresh per-policy/seed/item observations and scores; model weights resident; record startup separately',
                 metrics=['wall_seconds','p50','p95','detector/pose seconds','visual/text tokens','peak GPU memory',
                          'API attempts and actual usage; dollar charges only if independently metered'])))
    store(run/'source_freeze.json',dict(protocol=sha256(run/'protocol.json'), assets=method['assets']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('p5',type=Path)
    args=parser.parse_args()
    prepare(args.run,args.p5)
