"""Register, continue and assemble the P6c final seed under the approved question-level amendment.

Usage: RUN {prepare,run,assemble}. The measured worker runs in one gpuq allocation.
Only consecutive whole questions from the registered prefix and subsequent segments advance recovery.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile
from datetime import datetime, timezone

from mirrorframe.io import sha256
from paper_p5_sources import load, store
from paper_p6_live import profile

SEED = 20261127
STATE = 'question_resume_v1'
PREFIX = 'live/20261127/queue_20261210T234722Z-91-f0d3ad49'
PREFIX_SIZE = 78
CHECKPOINT = Path(__file__).resolve().parents[1] / 'reports/paper_p6_mechanisms/checkpoint_20261211/live_status.json'
WORKER = Path(__file__).with_name('paper_p6_live.py')


def complete_lines(path):
    """A killed process can leave one uncommitted final line. Reject malformed committed lines."""
    if not path.exists():
        return []
    with path.open('rb') as stream:
        return [json.loads(line) for line in stream if line.endswith(b'\n')]


def validate_sequence(data, ids, arms, start, actions):
    expected = [(key, arm) for i, key in enumerate(ids[start:], start)
                for arm in arms[i % len(arms):] + arms[:i % len(arms)]]
    if [(r['id'], r['arm']) for r in data] != expected[:len(data)]:
        raise ValueError('source does not match the registered question/strategy order')
    for row in data:
        choice = actions[row['id']] if row['arm'] == 'Balanced-Pareto' else row['arm'] == 'Always-Call'
        if row['call'] != choice:
            raise ValueError('action differs from frozen routing decision')
    return len(data) // len(arms)


def attempts_manifest(folder, data):
    """Bind every accepted item's exact HTTP attempts and recount its timing-row usage."""
    from paper_p6_publish import verify_request_cost
    files = {}
    for row in data:
        item = folder / row['arm'] / row['id']
        if not item.is_dir():
            raise ValueError(f'missing measured item directory: {item}')
        verify_request_cost(item, row)
        for receipt in sorted(item.rglob('*_attempts/*.json')):
            files[str(receipt.relative_to(folder))] = sha256(receipt)
    return files


def prepare(run):
    state = run / STATE
    plan = load(run / 'protocol.json')
    checkpoint = load(CHECKPOINT)
    anchor = run / PREFIX
    data = complete_lines(anchor / 'measurements.jsonl')
    expected_digest = checkpoint['excluded'][str(anchor.relative_to(run / 'live'))]['rows_sha256']
    if sha256(anchor / 'measurements.jsonl') != expected_digest:
        raise ValueError('historical prefix no longer matches the audited attempt')
    ids = load(run / 'profile_ids.json')
    arms = plan['p6c']['arms']
    actions = load(run / 'live_router_preflight.json')['results'][str(SEED)]['actions']
    if validate_sequence(data, ids, arms, 0, actions) != PREFIX_SIZE or len(data) != 235:
        raise ValueError('expected 78 complete questions and one discarded measurement')
    binding = load(anchor / 'binding.json')
    if not (binding['protocol'] == checkpoint['protocol_sha256'] == sha256(run / 'protocol.json')
            and binding['sample'] == plan['sample'] == sha256(run / 'profile_ids.json')
            and binding['seed'] == SEED):
        raise ValueError('original protocol, sample or seed mismatch')
    for seed, rec in checkpoint['sealed'].items():
        folder = run / 'live' / seed / rec['attempt']
        if sha256(folder / 'seal.json') != rec['seal'] or sha256(folder/'measurements.jsonl') != rec['rows_sha256']:
            raise ValueError('prior complete seed changed')
    receipts = attempts_manifest(anchor, data[:PREFIX_SIZE * len(arms)])
    receipt_file = state / 'prefix_receipts.json'
    if not receipt_file.exists():
        store(receipt_file, receipts)
    if load(receipt_file) != receipts:
        raise ValueError('previously bound prefix receipts changed')
    value = dict(schema=1, registered_utc=datetime.now(timezone.utc).isoformat(), seed=SEED,
                 original_protocol=binding['protocol'], sample=binding['sample'], adapter=binding['adapter'],
                 original_worker=binding['worker'], worker=sha256(WORKER), runner=sha256(Path(__file__)),
                 preflight=sha256(run / 'live_router_preflight.json'), source_freeze=sha256(run / 'source_freeze.json'),
                 gpu=binding['gpu'], host=platform.node(), prefix=PREFIX, prefix_count=PREFIX_SIZE,
                 prefix_rows_file=expected_digest, prefix_binding=sha256(anchor / 'binding.json'),
                 prefix_receipts=sha256(receipt_file), original_seals={s:r['seal'] for s,r in checkpoint['sealed'].items()},
                 selection='Keep questions 1–78 from the specified longest historical prefix. Discard its partial question 79. Resume at the first missing whole question in frozen order; choose by completeness only.',
                 checkpoint='Three newline-terminated measurement rows in the original rotated order; flush and fsync after each new question. Every restart gets fresh item directories.',
                 timing='Retrospectively amended after prior interruptions. Report the third seed as segmented, with each contributing startup and all repeat/unfinished HTTP costs separate from scored item latency.')
    store(state / 'amendment.json', value)


def sources(run):
    """Return accepted per-process spans. New attempts may only start at the next missing index."""
    state = run / STATE
    amend = load(state / 'amendment.json')
    anchor = run / amend['prefix']
    fingerprints = [(run/'protocol.json', 'original_protocol'), (run/'profile_ids.json', 'sample'),
                    (run/'source_freeze.json', 'source_freeze'), (run/'live_router_preflight.json', 'preflight'),
                    (anchor/'measurements.jsonl', 'prefix_rows_file'), (anchor/'binding.json', 'prefix_binding'),
                    (state/'prefix_receipts.json', 'prefix_receipts'), (WORKER, 'worker'), (Path(__file__), 'runner')]
    if any(sha256(p) != amend[k] for p,k in fingerprints):
        raise ValueError('registered input or implementation changed')
    ids = load(run / 'profile_ids.json')
    arms = load(run / 'protocol.json')['p6c']['arms']
    actions = load(run / 'live_router_preflight.json')['results'][str(SEED)]['actions']
    data = complete_lines(anchor / 'measurements.jsonl')
    stop = validate_sequence(data, ids, arms, 0, actions)
    if stop != amend['prefix_count']:
        raise ValueError('historical prefix coverage mismatch')
    spans = [(anchor, 0, data[:stop * len(arms)])]
    for registration in sorted((state/'attempts').glob('*/start.json')):
        reg = load(registration)
        folder = registration.parent / 'raw'
        if reg['first_index'] != stop or reg['amendment'] != sha256(state/'amendment.json'):
            raise ValueError('overlapping or unregistered attempt')
        data = complete_lines(folder/'measurements.jsonl')
        if not (folder/'binding.json').exists():
            if data:
                raise ValueError('rows without model binding')
            continue
        bound = load(folder/'binding.json')
        if any(bound[k] != v for k,v in dict(worker=amend['worker'],gpu=amend['gpu'],adapter=amend['adapter'],
                seed=SEED,sample=amend['sample'],protocol=amend['original_protocol'],first_index=stop,
                amendment=reg['amendment']).items()):
            raise ValueError('attempt model, sample, device or offset changed')
        count = validate_sequence(data, ids, arms, stop, actions)
        spans.append((folder, stop, data[:count * len(arms)]))
        stop += count
    return amend, spans, stop


def measure(run):
    state = run / STATE
    amend, spans, start = sources(run)
    if start == len(load(run/'profile_ids.json')):
        print('All questions already committed', flush=True)
        return
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    if gpu != amend['gpu'] or platform.node() != amend['host']:
        raise ValueError('resume on the original prefix device and host')
    job = os.environ['GPUQ_JOB_ID']
    number = 1 + len(list((state/'attempts').glob('*/start.json')))
    attempt = state/'attempts'/f'{number:04d}_{job}'
    checksum = sha256(state/'amendment.json')
    store(attempt/'start.json',dict(first_index=start,job=job,amendment=checksum,pid=os.getpid(),
                                    started_utc=datetime.now(timezone.utc).isoformat(),gpu=gpu))
    print(f'Starting question {start + 1}, GPU {gpu}, PID {os.getpid()}', flush=True)
    profile(run, SEED, job, '1', segment_dir=attempt/'raw', first_index=start, amendment=checksum)


def assemble(run):
    amend, spans, stop = sources(run)
    if stop != len(load(run/'profile_ids.json')):
        raise ValueError(f'only {stop} whole questions are complete')
    target = run/'live'/str(SEED)/STATE
    if target.exists():
        raise FileExistsError(target)
    if list(target.parent.glob('*/seal.json')):
        raise ValueError('final seed already sealed')
    parts, all_rows = [], []
    for folder, index, data in spans:
        rec = load(folder/'binding.json')
        receipts = attempts_manifest(folder, data)
        if index == 0 and receipts != load(run/STATE/'prefix_receipts.json'):
            raise ValueError('prefix HTTP evidence changed')
        parts.append(dict(source=str(folder.relative_to(run)),first_index=index,questions=len(data)//3,
                          binding=sha256(folder/'binding.json'),rows=sha256(folder/'measurements.jsonl'),
                          startup_seconds=rec['startup_seconds'],http_sha256=receipts))
        all_rows.extend(data)
    temp = Path(tempfile.mkdtemp(prefix='.assembling-',dir=run/STATE))
    try:
        with (temp/'measurements.jsonl').open('x') as f:
            for row in all_rows:
                f.write(json.dumps(row,ensure_ascii=False)+'\n')
        store(temp/'segments.json',parts)
        store(temp/'binding.json',dict(mode='segmented',seed=SEED,gpu=amend['gpu'],adapter=amend['adapter'],
              protocol=amend['original_protocol'],sample=amend['sample'],amendment=sha256(run/STATE/'amendment.json'),
              segments=sha256(temp/'segments.json'),startup_seconds=sum(p['startup_seconds'] for p in parts)))
        store(temp/'seal.json',dict(mode='segmented',rows=sha256(temp/'measurements.jsonl'),
                                    binding=sha256(temp/'binding.json'),segments=sha256(temp/'segments.json')))
        temp.rename(target)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('command',choices=('prepare','run','assemble'))
    args = parser.parse_args()
    run = args.run.resolve()
    state = run / STATE
    state.mkdir(exist_ok=True)
    with (state/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        {'prepare':prepare,'run':measure,'assemble':assemble}[args.command](run)
