"""Execute frozen formal questions and persist content-addressed real observations.

Usage: python -m mirrorframe.visual_question_tools smoke|all.
Reads only question inputs and frozen backend metadata. Each atomic cache entry
is a complete actual execution; partial runs remain separate. Rendering and
question mapping never duplicate charged detector costs.
"""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from PIL import Image
from .io import read_jsonl, write_json, write_jsonl, sha256
from .visual_questions import ROOT, ART, load, execution_key, runtime_input
from .visual_assistance import DenseLocator, render, VARIANTS
from .visual_prep_smoke import answer_prompt
from .expansion_diagnostic import run_id

CACHE = ART/'executions'
VIEWS = Path('artifacts/tool_views/visual_questions_v2')


def old_cache(rows, backend):
    """Reuse only the old dense adapter's verified identical question executions."""
    inputs = json.loads(Path('artifacts/visual_assistance_prep_v1/smoke_inputs.json').read_text())
    items = {r['sample_id']: r for r in inputs}
    path = Path('artifacts/visual_assistance_prep_v1/smoke_tools_raw.jsonl')
    old_protocol = json.loads(Path('artifacts/visual_assistance_prep_v1/smoke_tools_execution.json').read_text())
    if sha256(path) != old_protocol['records_sha256']:
        raise ValueError('old raw changed')
    current = {r['question_id']: r for r in rows}
    result = {}
    for record in read_jsonl(path):
        item = items[record['sample_id']]
        row = current.get(record['sample_id'])
        if row is None or row['question'] != item['question'] or row['image_sha256'] != record['image_sha256']:
            continue
        # Old execution source tree must contain these exact backend bytes.
        commit = old_protocol['source_commit']
        import hashlib
        for name, digest in backend['source_sha256'].items():
            content = subprocess.check_output(['git', 'show', commit+':src/mirrorframe/'+name])
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError('old backend identity differs')
        if record['tool']['query_trace'] != __import__('mirrorframe.query_repair_v3', fromlist=['adapt']).adapt(row['question']):
            raise ValueError('old query identity differs')
        result[execution_key(row, backend)] = dict(tool=record['tool'], source=str(path),
            source_sha256=sha256(path), source_question_id=row['question_id'],
            original_execution=old_protocol, historical_cost_not_recharged=True)
    return result


def run(scope, questions=ROOT):
    questions=Path(questions)
    art=ART if questions==ROOT else ART/'revisions'/questions.name
    protocol, rows = load(questions)
    if scope == 'smoke':
        rows = [r for r in rows if r['pair_id'] in protocol['smoke_pair_ids']]
    else:
        if not (ART/'smoke_visual_review.json').exists() or json.loads((ART/'smoke_audit.json').read_text())['status']!='passed':
            raise ValueError('fixed smoke must be inspected and audited before full cache')
        answer_state=json.loads((ART/'smoke_model_execution.json').read_text())['status']
        if answer_state!='blocked_no_free_gpu' and json.loads((ART/'smoke_model_audit.json').read_text())['status']!='passed':
            raise ValueError('model smoke audit missing')
        order={s:i for i,s in enumerate(('old_train','new_train','calibration','old_dev','new_eval'))}
        rows=sorted(rows,key=lambda r:order[r['split']])
    out = Path('artifacts/runs')/run_id('formal_question_tools_'+scope)
    out.mkdir(parents=True)
    identity = dict(path=str(out), host=socket.gethostname(), pid=os.getpid(),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        module_sha256=sha256(__file__), protocol_sha256=sha256(questions/'manifest.json'),
        started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), scope=scope)
    (out/'source.py').write_bytes(Path(__file__).read_bytes())
    write_json(out/'identity.json', identity)
    index = art/(scope+'_tools_execution.json')
    write_json(index, dict(identity, status='running'))
    reused = old_cache(rows, protocol['backend'])
    locator = None
    mapped = []
    new_executions = []
    try:
        for number, row in enumerate(rows, 1):
            key = execution_key(row, protocol['backend'])
            cache = CACHE/(key+'.json')
            if cache.exists():
                saved = json.loads(cache.read_text())
                if saved['key'] != key or saved['backend'] != protocol['backend']:
                    raise ValueError('cache identity mismatch')
                for v in saved['views'].values():
                    if sha256(v['image']) != v['image_sha256']:
                        raise ValueError('cached image changed')
            else:
                payload = runtime_input(row)
                if sha256(payload['image']) != row['image_sha256']:
                    raise ValueError('source pixels changed')
                tick = time.perf_counter()
                with Image.open(payload['image']) as source:
                    image = source.convert('RGB')
                    if key in reused:
                        actual = reused[key]['tool']
                        origin = reused[key]
                    else:
                        if locator is None:
                            (out/'gpu_before_cpu_load.txt').write_text(subprocess.check_output(['nvidia-smi'],text=True))
                            mapping = json.loads(Path('artifacts/visual_assistance_prep_v1/resource_map.json').read_text())
                            locator = DenseLocator(mapping['grounding'], mapping['pose']['path'])
                        actual = locator(image, payload['question'])
                        origin = dict(execution=identity, historical_cost_not_recharged=False)
                    views = {v: render(image, actual, v, VIEWS/key/(v+'.png')) for v in VARIANTS}
                saved = dict(key=key, backend=protocol['backend'], image_sha256=row['image_sha256'],
                    executed_question=payload['question'], tool=actual, views=views, origin=origin,
                    dispatch_and_render_seconds=time.perf_counter()-tick, evidence_verified=False)
                write_json(cache, saved)
                new_executions.append(key)
            mapped.append(dict(question_id=row['question_id'], question_version=row['question_version'],
                question=row['question'], split=row['split'], accepted=row['accepted'],
                execution_key=key, execution_file=str(cache), execution_sha256=sha256(cache),
                views={v:dict(meta, prompt=answer_prompt(row['question'],meta['coordinates']))
                       for v, meta in saved['views'].items()}, evidence_verified=False))
            write_json(out/'status.json', dict(status='running', completed=number, total=len(rows)))
            print(number, len(rows), row['split'], saved['tool']['status'], saved['tool']['failure_kind'], flush=True)
        write_jsonl(out/'question_views.jsonl', mapped)
        write_jsonl(art/(scope+'_question_views.jsonl'), mapped)
        final = dict(identity, status='complete', questions=len(rows),
                     unique_executions=len({r['execution_key'] for r in mapped}),
                     newly_materialized=new_executions, records_sha256=sha256(out/'question_views.jsonl'))
        write_json(out/'status.json', final); write_json(index, final)
    except BaseException as exc:
        write_jsonl(out/'partial_question_views.jsonl', mapped)
        write_json(out/'status.json', dict(identity,status='failed',completed=len(mapped),error=repr(exc)))
        write_json(index, dict(identity,status='failed',completed=len(mapped),error=repr(exc)))
        raise


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scope', choices=['smoke','all'])
    p.add_argument('--questions',default=str(ROOT))
    a=p.parse_args();run(a.scope,a.questions)
