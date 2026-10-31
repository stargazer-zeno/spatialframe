"""Generated CPU preflight: reconstruct eight already-produced train turns.

Executed in tmux; reads existing teacher raw and processor, no model weights or
predictions created. Outputs scoped preflight evidence, not full final audit.
"""
import json
from pathlib import Path
import torch
from transformers import AutoProcessor
from mirrorframe.agent_teacher_v2 import ART, read_protocol
from mirrorframe.pipeline_v1 import Policy
from mirrorframe.io import write_json,sha256
p=read_protocol();torch.set_num_threads(4)
processor=AutoProcessor.from_pretrained(p['model'],local_files_only=True)
processor.image_processor.max_pixels=p['max_pixels'];processor.image_processor.size['longest_edge']=p['max_pixels']
policy=Policy(None,processor)
source=Path('artifacts/runs/20261031T023535Z_pengxingchen-91_agent_teacher_v2_teacher/teacher/raw.jsonl')
with source.open() as stream:rows=[json.loads(next(stream)) for _ in range(8)]
for row in rows:
    for turn in row['turns']:
        raw=turn['raw'];batch=policy.batch(turn['history'],raw['forced_prefix'])
        assert batch['input_ids'][0].tolist()==raw['input_ids']
        text=processor.tokenizer.decode(raw['completion_ids'],skip_special_tokens=True)
        assert text==raw['generated_text'] and raw['text']==raw['forced_prefix']+text
        assert int(batch['image_grid_thw'].prod(-1).sum().item()//processor.image_processor.merge_size**2)==raw['visual_tokens_per_pass']
result=dict(status='passed',scope='first8_teacher_train_records_only',records=8,input_reconstructed=True,generated_text_redecoded=True,full_audit=False,model_inference=False,script_sha256=sha256(__file__))
write_json(ART/'token_smoke/result.json',result)
print(json.dumps(result),flush=True)
