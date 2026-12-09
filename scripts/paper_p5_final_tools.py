"""Prepare the public P5 tool packet and collect the original geometry observations.

Usage: RUN prepare|animals|candidates|api. Subject domain comes from public
collection provenance. Candidate extraction uses the original detector and pose.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re

from mirrorframe.io import sha256
from native_answer_rl import native_tool, tools_stage
from paper_p5_final_run import COLLECTION, ROOT, bound_inputs
from paper_p5_sources import load, store

HISTORICAL = ROOT.parent / 'visual-agent-rl-v1'


def prepare(run):
    audit, corpus = bound_inputs()
    if load(run/'protocol.json')['inputs'] != audit['inputs']:
        raise ValueError('release mismatch')
    meta = {r['sha256']: r['family'] for r in load(COLLECTION/'review_packets/provenance.json')}
    detector = native_tool()
    packet = []
    for items in corpus.values():
        for item in items:
            category = 'human' if meta[item['image_sha256']] == 'human2' else 'animal'
            match = re.search(r'\b(hand|foot|arm|leg|knee|wrist|shoulder|elbow|ankle|eye|ear)\b', item['question'], re.I)
            part = match[1].lower() if match else None
            route = ('animal' if category == 'animal' else 'face_pixel_api' if part in ('eye', 'ear')
                     else 'limb_v3' if part in detector.QUERIES else 'unsupported')
            packet.append(dict(item, category=category, part=part, route=route))
    pool = run/'tools'
    pool.mkdir()
    with (pool/'packet.jsonl').open('x') as stream:
        for row in packet:
            stream.write(json.dumps(row)+'\n')
    store(pool/'protocol.json',dict(packet=sha256(pool/'packet.jsonl'), model='gemini-3.8-flash',
                                    base_url='https://api.mixrouter.com/v1', release=sha256(run/'protocol.json'),
                                    worker=sha256(Path(__file__))))
    store(run/'inputs.json',[dict(row, source_group=row['id']) for row in packet])


def collect(run, mode):
    pool = run/'tools'
    binding = load(pool/'protocol.json')
    if binding['packet'] != sha256(pool/'packet.jsonl') or binding['worker'] != sha256(Path(__file__)):
        raise ValueError('tool packet binding')
    os.chdir(HISTORICAL)
    if mode != 'animals':
        tools_stage(pool, mode)
        return
    tool = native_tool()
    cfg = tool.core.load_config(tool.core.ENV)
    if (cfg['VLM_MODEL'], cfg['VLM_BASE_URL']) != (binding['model'],binding['base_url']):
        raise ValueError('tool provider mismatch')
    api = tool.CachedTransport(cfg, pool)
    def work(row):
        if api.stop.is_set():
            return
        dest = pool/'results'/(row['id']+'.json')
        if not dest.exists():
            obs = tool.repair.tool(api,row)
            tool.core.atom(dest,dict(id=row['id'],observation=obs))
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(work,(r for r in load(run/'inputs.json') if r['route']=='animal')))
    if api.stop.is_set():
        raise RuntimeError('geometry API circuit open')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('mode', choices=('prepare','animals','candidates','api'))
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare(args.run.resolve())
    else:
        collect(args.run.resolve(),args.mode)
