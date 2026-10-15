"""Probe actual local multimodal chat-template loss masks without loading weights.

Usage: conda run -n spatialframe python scripts/check_trajectory_mask.py --out NEW_JSON.
Inputs: pinned processor, first main-train image and synthetic success/failure tool
messages. Outputs: mask/pixel counts and decoded targets; no model predictions.
"""
import argparse
import json
from pathlib import Path
from mirrorframe.io import write_json,sha256
from mirrorframe.trajectory_dialogue import first_turn,tool_history,masked_batch,dumps


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True)
    args=parser.parse_args();out=Path(args.out)
    if out.exists():raise FileExistsError(out)
    from transformers import AutoProcessor
    import torch
    torch.set_num_threads(4)
    parent=json.loads(Path('artifacts/input_search_v1/protocol.json').read_text())
    processor=AutoProcessor.from_pretrained(parent['model'],local_files_only=True)
    processor.image_processor.max_pixels=262144
    processor.image_processor.size['longest_edge']=262144
    item=json.loads(Path('artifacts/trajectory_sft_v1/train_inputs.json').read_text())[0]
    # Synthetic observations are exclusively for a processor test, never dataset output.
    tool=dict(status='ok',observations=dict(target_box=[1,2,3,4],subject_box=[0,0,10,10],
        anonymous_anchors=[[1,1],[2,2]]),selected_owner=dict(score=.7),selected_target=dict(score=.8),
        view_path=item['image'])
    failed=dict(status='unavailable',observations={})
    cases=[('decision',[first_turn(item['image'],item['question'])],dict(action='locate'),1),
           ('decision_answer',[first_turn(item['image'],item['question'])],dict(action='answer',semantic_answer='left'),1),
           ('tool_success',tool_history(item['image'],item['question'],tool),dict(semantic_answer='left'),2),
           ('tool_failure',tool_history(item['image'],item['question'],failed),dict(semantic_answer='unknown'),1),
           ('tool_state',tool_history(item['image'],item['question'],tool),dict(state=dict(frame='body',
               target_box=[1,2,3,4],owner_box=[0,0,10,10],body_identity='left'),semantic_answer='left'),2)]
    results=[]
    for name,history,target,images in cases:
        batch,meta=masked_batch(processor,history,target)
        labels=batch['labels'][0];supervised=labels[labels!=-100]
        text=processor.tokenizer.decode(supervised,skip_special_tokens=True).strip()
        if text!=dumps(target):raise ValueError('non-assistant tokens supervised')
        expected=processor.tokenizer.encode(dumps(target)+'<|im_end|>\n',add_special_tokens=False)
        if supervised.tolist()!=expected:raise ValueError('independent target token boundary differs')
        if batch['image_grid_thw'].shape[0]!=images:raise ValueError('wrong image count')
        if not torch.all(labels[:meta['prefix_tokens']]==-100):raise ValueError('history loss leak')
        results.append(dict(case=name,**meta,images=images,decoded_target=text,
            total_tokens=int(labels.shape[0]),visual_tokens=int(batch['image_grid_thw'].prod(-1).sum()//processor.image_processor.merge_size**2)))
    write_json(out,dict(status='passed',synthetic_processor_test_only=True,cases=results,independent_target_tokens_verified=True,
        checker_sha256=sha256(__file__),
        template_sha256=sha256(Path(parent['model'])/'chat_template.jinja'),
        dialogue_source_sha256=sha256('src/mirrorframe/trajectory_dialogue.py')))
    print(json.dumps(results))


if __name__=='__main__':main()
