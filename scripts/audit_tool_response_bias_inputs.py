"""Reconstruct actual processor tokens and verify factorial input isolation.

Usage: PYTHONPATH=src python scripts/audit_tool_response_bias_inputs.py RUN.
Reads exact run raw and frozen public inputs; outputs CPU audit evidence in RUN.
No model inference or detector calls; labels never passed to processor.
"""
import json
import sys
from pathlib import Path
from mirrorframe.io import read_jsonl,write_json,sha256
from mirrorframe.tool_response_bias_v1 import ART,CONDITIONS,history
from mirrorframe.pipeline_v1 import Policy,FORCED_PREFIX
from mirrorframe.agent_teacher_v2 import read_protocol
from mirrorframe.visual_agent_dialogue import answer
from transformers import AutoProcessor


def audit(run):
    run=Path(run);config=json.loads((run/'config.json').read_text());p=read_protocol()
    import torch
    torch.set_num_threads(4)
    items=read_jsonl(ART/('smoke.jsonl' if config['smoke'] else 'selection.jsonl'))
    bindings={r['question_id']:r for r in read_jsonl(ART/'bindings.jsonl')}
    rows=read_jsonl(run/'raw.jsonl');cells={(r['question_id'],r['condition']):r for r in rows}
    assert len(cells)==len(rows)==len(items)*5
    processor=AutoProcessor.from_pretrained(p['model'],local_files_only=True)
    processor.image_processor.max_pixels=262144
    processor.image_processor.size['longest_edge']=262144
    policy=Policy(None,processor);image_count=0
    for item in items:
        q=item['question_id'];binding=bindings[q];tool=binding['tool'];control=binding['control']
        for c in CONDITIONS:
            r=cells[q,c];h=history(item,tool,c,control['path'] if control else None)
            assert r['history']==h and r['tool']==tool
            for image in r['images']:assert sha256(image['path'])==image['sha256']
            batch=policy.batch(h,FORCED_PREFIX if c=='D' else '')
            assert batch['input_ids'][0].tolist()==r['raw']['input_ids']
            n=int(batch['image_grid_thw'].shape[0]);image_count+=n
            assert n==(1 if c=='D' or tool['status']=='unavailable' else 2)
            assert r['raw']['images_per_pass']==n and r['raw']['vision_forward_calls']>0
            visual=int(batch['image_grid_thw'].prod(-1).sum().item()//processor.image_processor.merge_size**2)
            assert visual==r['raw']['visual_tokens_per_pass']
            assert processor.tokenizer.decode(r['raw']['completion_ids'],skip_special_tokens=True)==r['raw']['generated_text']
            assert answer(r['raw']['text'])==(r['semantic_answer'],r['reason'])
        for suffix in ('old','neutral'):
            t=cells[q,'T-'+suffix];o=cells[q,'O-'+suffix]
            assert t['raw']['visual_tokens_per_pass']==o['raw']['visual_tokens_per_pass']
            if tool['status']=='unavailable':assert t['raw']==o['raw'] and o['reuse_of']=='T-'+suffix
    result=dict(status='passed',records=len(rows),images=image_count,raw_sha256=sha256(run/'raw.jsonl'),processor_input_ids_exact=True,visual_token_matching=True)
    write_json(run/'input_audit.json',result);print(json.dumps(result))

if __name__=='__main__':audit(sys.argv[1])
