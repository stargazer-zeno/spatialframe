"""Verify a published P5 public release and collect sealed Strong API Direct predictions.

From the project root use RUN PUBLIC_DIR ISSUED_SEAL_SHA256 check|api. The
independent custodian supplies the release hash. Both frames use the frozen P1
prompt and rotation order. No private labels or paired questions enter a request.
"""
import argparse
import base64
import fcntl
import io
import re
import time
from pathlib import Path

import requests
from PIL import Image

from mirrorframe.io import sha256
from mirrorframe.vlm_review_api import load_config
from paper_p1_direct import ENV, PROMPT
from paper_p5_sources import load, rows, store
from score_native_gain_gate import rotations


def public_inputs(run, public, issued):
    manifest = public / 'seal.json'
    if not re.fullmatch('[0-9a-f]{64}', issued) or sha256(manifest) != issued:
        raise ValueError('published release digest does not match')
    seal = load(manifest)
    method_path = run / 'method_freeze.json'
    method_hash = sha256(method_path)
    if (seal.get('approved_by_custodian_protocol') is not True
            or seal.get('method_freeze') != method_hash
            or load(run / 'source_freeze.json')['upstream_model_protocol'] != method_hash):
        raise ValueError('final release or method binding missing')
    size = seal['body']
    if type(size) is not int or not 300 <= size <= 500 or seal['screen'] != size:
        raise ValueError('expected 300–500 complete independent pairs')
    corpus = {}
    image_sets = []
    all_ids = set()
    for frame in ('body', 'screen'):
        path = public / (frame + '_inputs.jsonl')
        if sha256(path) != seal['inputs'][path.name]:
            raise ValueError('public questions changed')
        items = rows(path)
        images = set()
        if len(items) != size:
            raise ValueError('incomplete public inputs')
        for item in items:
            if set(item) != {'id', 'image', 'image_sha256', 'question', 'options'}:
                raise ValueError('final inference requires public fields only')
            uid = item['id']
            if not re.fullmatch('[0-9a-f]{24}', uid) or uid in all_ids:
                raise ValueError('invalid or duplicate blinded question ID')
            all_ids.add(uid)
            image = Path(item['image'])
            if sha256(image) != item['image_sha256'] or item['image_sha256'] in images:
                raise ValueError('final image mismatch or repetition')
            images.add(item['image_sha256'])
            opts = item['options']
            if (not item['question'].strip() or len(opts) not in ((2,) if frame == 'screen' else (2, 4))
                    or not all(o.startswith(chr(65 + i) + '. ') for i, o in enumerate(opts))):
                raise ValueError('invalid public question or labeled options')
        image_sets.append(images)
        corpus[frame] = items
    if image_sets[0] != image_sets[1]:
        raise ValueError('frames cover different photographs')
    return corpus


def query_slot(cfg, method, image, question, options):
    message = [{'type': 'image_url', 'image_url': {'url': image}},
               {'type': 'text', 'text': '\n'.join([question, *options, method['prompt']])}]
    payload = dict(model=method['model'], temperature=method['temperature'], max_tokens=method['max_tokens'],
                   messages=[dict(role='user', content=message)])
    attempts = []
    for retry in range(5):
        start = time.monotonic()
        info = {}
        attempts.append(info)
        try:
            response = requests.post(cfg['VLM_CHAT_COMPLETIONS_URL'],
                    headers={'Authorization': 'Bearer ' + cfg['VLM_API_KEY']}, json=payload,
                    timeout=(15, 120), allow_redirects=False)
            info['http_status'] = response.status_code
            if response.status_code == 200:
                obj = response.json()
                choice = obj['choices'][0]
                info.update(model=obj.get('model'), request_id=obj.get('id'), usage=obj.get('usage'),
                            finish=choice.get('finish_reason'), text=choice['message'].get('content') or '')
                return dict(status='returned', attempts=attempts)
            if response.status_code not in (429, 500, 502, 503, 504):
                return dict(status='gateway_rejected', attempts=attempts)
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
            info['error'] = type(exc).__name__
            if info.get('http_status') == 200:
                return dict(status='invalid_envelope', attempts=attempts)
        finally:
            info['seconds'] = time.monotonic() - start
        if retry < 4:
            time.sleep(2 ** retry)
    return dict(status='transport_unresolved', attempts=attempts)


def collect(run, public_directory, release_digest):
    corpus = public_inputs(run, public_directory, release_digest)
    collect_verified(run, corpus, release_digest, run / ('final_api_' + release_digest))


def collect_verified(run, corpus, release_digest, out):
    """Collect frozen cyclic predictions from an already verified public release."""
    plan = load(run / 'method_freeze.json')
    method = plan['strong_api']
    for path, expected in plan['assets'].items():
        if sha256(path) != expected:
            raise ValueError('preregistered method asset changed: ' + path)
    cfg = load_config(ENV)
    if cfg['VLM_MODEL'] != method['model'] or method['prompt'] != PROMPT:
        raise ValueError('strong API identity or direct prompt differs from the protocol')
    out.mkdir(exist_ok=True)
    with (out / 'writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / 'seal.json').exists():
            raise FileExistsError('this public release already has sealed predictions')
        bind = dict(release=release_digest, method=sha256(run / 'method_freeze.json'),
                    worker=sha256(__file__), rotations=sha256(Path(__file__).with_name('score_native_gain_gate.py')))
        if not (out / 'binding.json').exists():
            store(out / 'binding.json', bind)
        if load(out / 'binding.json') != bind:
            raise ValueError('partial run does not match inputs or code')
        receipts = {}
        for frame, items in corpus.items():
            for item in items:
                encoded = None
                for shift, order, options in rotations(item['options']):
                    path = out / frame / item['id'] / (str(shift) + '.json')
                    if not path.exists():
                        if encoded is None:
                            with Image.open(item['image']) as image:
                                stream = io.BytesIO()
                                image.convert('RGB').save(stream, format='PNG')
                            encoded = 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode()
                        result = query_slot(cfg, method, encoded, item['question'], options)
                        store(path, dict(id=item['id'], frame=frame, shift=shift, order=order, **result))
                        if result['attempts'][-1].get('http_status') in (401, 403, 404):
                            raise RuntimeError('gateway rejected the configured service; current rotation recorded as failed')
                    receipt = load(path)
                    if (receipt['id'], receipt['frame'], receipt['shift'], receipt['order']) != (item['id'], frame, shift, list(order)):
                        raise ValueError('a previous rotation receipt has an incorrect binding')
                    receipts[str(path.relative_to(out))] = sha256(path)
        store(out / 'seal.json', dict(binding=sha256(out / 'binding.json'), receipts=receipts))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('public_directory', type=Path)
    p.add_argument('issued_sha256')
    p.add_argument('action', choices=('check', 'api'))
    args = p.parse_args()
    if args.action == 'api':
        collect(args.run, args.public_directory, args.issued_sha256)
    else:
        public = public_inputs(args.run, args.public_directory, args.issued_sha256)
        print({frame: len(items) for frame, items in public.items()})
