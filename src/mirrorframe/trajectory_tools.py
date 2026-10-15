"""Collect answer-free main-train tool observations for trajectory SFT.

Usage: python -m mirrorframe.trajectory_tools prepare|run|verify.
Inputs: accepted main train images/questions and frozen input-search tool backend.
Outputs: versioned preparation protocol and fresh real CPU tool run; no labels
are passed to the locator. Training/action-label protocols are frozen separately.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from .io import read_jsonl, write_json, sha256, safe_image
from .input_search import MAIN, RESERVE
from .paired_diagnostic import IMAGES
from .input_variants import render_views
from .expansion_diagnostic import run_id, versions
from .provenance import snapshot

ROOT = Path('artifacts/trajectory_sft_v1')
PARENT = Path('artifacts/input_search_v1/protocol.json')


def train_rows(main, reserve):
    """Reject source overlap and duplicate IDs before projecting train inputs."""
    rows = main + reserve
    if len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('duplicate sample ID')
    if {r['source_group'] for r in main} & {r['source_group'] for r in reserve}:
        raise ValueError('main/reserve source overlap')
    groups = {}
    for row in rows:
        groups.setdefault(row['source_group'], set()).add(row['split'])
    if any(len(splits) != 1 for splits in groups.values()):
        raise ValueError('cross-split source')
    return sorted((r for r in main if r['split'] == 'train'), key=lambda r: r['sample_id'])


def source_hashes():
    # Include transitive renderer imports; later trainer modules are separate.
    names = ('trajectory_tools', 'fixed_tools', 'geometry', 'input_variants',
             'input_search', 'assisted_sft', 'expansion_diagnostic',
             'overlay_diagnostic', 'pose_diagnostic', 'paired_diagnostic', 'io', 'provenance')
    return {n: sha256(Path(__file__).with_name(n + '.py')) for n in names}


def prepare():
    if ROOT.exists():
        raise FileExistsError('preserve existing trajectory preparation')
    parent = json.loads(PARENT.read_text())
    if sha256(MAIN) != parent['main_sha256'] or sha256(RESERVE) != parent['reserve_sha256']:
        raise ValueError('accepted data changed')
    rows = train_rows(read_jsonl(MAIN), read_jsonl(RESERVE))
    if len(rows) != 640 or len({r['source_group'] for r in rows}) != 320:
        raise ValueError('expected 640 main-train questions / 320 sources')
    items = []
    for row in rows:
        if row['evidence_verified'] is not False:
            raise ValueError('unexpected evidence provenance')
        image = safe_image(IMAGES, row['image'])
        items.append(dict(sample_id=row['sample_id'], question=row['question'],
                          image=str(image), image_sha256=sha256(image)))
    ROOT.mkdir()
    write_json(ROOT/'train_inputs.json', items)
    write_json(ROOT/'tool_protocol.json', dict(
        name='trajectory_sft_v1_tool_preparation', created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        source_sha256=source_hashes(), parent_sha256=sha256(PARENT),
        main_sha256=sha256(MAIN), reserve_sha256=sha256(RESERVE),
        inputs_sha256=sha256(ROOT/'train_inputs.json'), questions=640,
        scope='Main train only. No calibration/dev action labels. Actual tool results, not reviewed geometry.',
        evidence_verified=False, resume_supported=False,
        execution='Fresh independent current-question calls; CPU backend and rules unchanged; no GPU or LLM inference.',
        model=parent['model'], tool_parent=parent['tool_parent']))
    return verify()


def verify():
    p = json.loads((ROOT/'tool_protocol.json').read_text())
    for path, digest in ((PARENT,p['parent_sha256']), (MAIN,p['main_sha256']),
                         (RESERVE,p['reserve_sha256']), (ROOT/'train_inputs.json',p['inputs_sha256'])):
        if sha256(path) != digest:
            raise ValueError('frozen preparation input changed: '+str(path))
    if source_hashes() != p['source_sha256']:
        raise ValueError('frozen preparation code changed')
    if versions() != p['tool_parent']['packages']:
        raise ValueError('tool dependencies changed')
    for name, expected in p['tool_parent']['tool_weight_stats'].items():
        stat = Path(name).stat()
        if dict(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns) != expected:
            raise ValueError('tool weights changed')
    for item in json.loads((ROOT/'train_inputs.json').read_text()):
        if set(item) != {'sample_id','question','image','image_sha256'}:
            raise ValueError('input whitelist violation')
        if sha256(item['image']) != item['image_sha256']:
            raise ValueError('source image changed')
    return p


def run():
    p = verify()
    index = ROOT/'tools_execution.json'
    if index.exists():
        raise FileExistsError('preserve prior run; inspect before versioned retry')
    output = Path('artifacts/runs')/run_id('trajectory_tools')
    output.mkdir(parents=True)
    identity = dict(path=str(output), host=socket.gethostname(), pid=os.getpid())
    write_json(index, dict(identity,status='running'))
    write_json(output/'config.json', dict(protocol_sha256=sha256(ROOT/'tool_protocol.json'),
        provenance=snapshot(output,p['model']), **identity))
    try:
        from .fixed_tools import AutomaticLocator
        from PIL import Image
        parent = p['tool_parent']
        locator = AutomaticLocator(parent['grounding_path'], parent['pose_manifest']['path'])
        counts = Counter()
        with (output/'tools.jsonl').open('x') as stream:
            for number,item in enumerate(json.loads((ROOT/'train_inputs.json').read_text()),1):
                with Image.open(item['image']) as image:
                    row = locator(image.convert('RGB'),item['question'])
                sid = item['sample_id']
                row.update(sample_id=sid,image_sha256=item['image_sha256'],evidence_verified=False)
                if row['status']=='ok':
                    overlay=output/(sid+'_tool.png');crop=output/(sid+'_crop.png')
                    meta=render_views(item['image'],row['observations'],overlay,crop)
                    row.update(view_path=str(overlay),view_sha256=sha256(overlay),
                               crop_path=str(crop),crop_sha256=sha256(crop),crop_metadata=meta)
                else:
                    if row['observations']:
                        raise ValueError('unavailable observation must be empty')
                    row.update(view_path=item['image'],view_sha256=item['image_sha256'],
                               crop_path=item['image'],crop_sha256=item['image_sha256'],crop_metadata=None)
                stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
                counts[row['status']]+=1
                write_json(output/'status.json',dict(status='running',records=number,counts=dict(counts)))
                print('TOOL',number,row['status'],flush=True)
        result=dict(identity,status='complete',records=number,counts=dict(counts),tools_sha256=sha256(output/'tools.jsonl'))
        write_json(output/'status.json',result);write_json(index,result)
    except Exception as exc:
        result=dict(identity,status='failed',error=repr(exc))
        write_json(output/'status.json',result);write_json(index,result)
        raise


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('prepare','verify','run'))
    args=parser.parse_args()
    result=globals()[args.command]()
    if result is not None:
        print(json.dumps(dict(name=result['name'],questions=result['questions']),ensure_ascii=False))
