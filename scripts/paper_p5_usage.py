"""Count P5 API attempts, returned model identifiers and tokens from original receipts.

Usage: RUN. Includes transport retries, tool/audit requests and blind foot pose.
The direct endpoint and other tool requests have separate receipt formats.
"""
import hashlib
from collections import Counter
from pathlib import Path
import sys

from mirrorframe.io import sha256
from paper_p5_sources import load,store


def new_totals():
    return dict(requests=0,http_200=0,failed_http_or_transport=0,usage_receipts=0,prompt_tokens=0,
                completion_tokens=0,total_tokens=0,image_tokens=0,thinking_tokens=0,requests_with_provider_details=0,
                statuses=Counter(),returned_models=Counter(),request_seconds=0.)


def include(totals, status, http_status, body, elapsed):
    totals['requests']+=1
    totals['http_200']+=int(http_status==200)
    totals['failed_http_or_transport']+=int(http_status!=200)
    totals['statuses'][status]+=1
    totals['request_seconds']+=elapsed
    if body.get('model'):totals['returned_models'][body['model']]+=1
    usage=body.get('usage') or {}
    if usage:
        totals['usage_receipts']+=1
        for k in ('prompt_tokens','completion_tokens','total_tokens'):
            totals[k]+=usage.get(k,0)
        raw=(usage.get('billing_usage') or {}).get('gemini_usage_metadata') or {}
        if raw:
            totals['requests_with_provider_details']+=1
            totals['thinking_tokens']+=raw.get('thoughtsTokenCount',0)
            totals['image_tokens']+=sum(v.get('tokenCount',0) for v in raw.get('promptTokensDetails',[]) if v.get('modality')=='IMAGE')


def recount(run):
    direct=run/'direct'
    seal=load(direct/'seal.json')
    totals={'Strong API Direct':new_totals()}
    digests=hashlib.sha256()
    direct_dispositions=Counter()
    for name,h in sorted(seal['receipts'].items()):
        path=direct/name
        if sha256(path)!=h:raise ValueError(name)
        receipt=load(path)
        direct_dispositions[receipt['status']]+=1
        for attempt in receipt['attempts']:
            status=attempt.get('finish') or attempt.get('error') or str(attempt.get('http_status','transport'))
            include(totals['Strong API Direct'],status,attempt.get('http_status'),attempt,attempt['seconds'])
    for location in ('tools/items','blind_pose/items'):
        for path in sorted((run/location).glob('*/*_attempts/*.json')):
            stage=path.parent.name.removesuffix('_attempts')
            totals.setdefault(stage,new_totals())
            rec=load(path)
            include(totals[stage],rec['status'],rec.get('http_status'),rec.get('raw') or {},rec.get('seconds',0))
            digests.update(f'{path.relative_to(run)} {sha256(path)}\n'.encode())
    if len(seal['receipts'])!=1392 or not (run/'evidence_seal.json').exists():
        raise ValueError('incomplete P5 resource population')
    store(run/'api_resources.json',dict(stages=totals,direct_dispositions=direct_dispositions,
          original_direct_seal=sha256(direct/'seal.json'),tool_attempt_inventory_sha256=digests.hexdigest(),
          upstream_evidence_seal=sha256(run/'evidence_seal.json'),worker=sha256(Path(__file__)),
          usd=None,scope='Final predictions and tool observation requests only; annotation paid and reported separately.'))


if __name__=='__main__':recount(Path(sys.argv[1]).resolve())
