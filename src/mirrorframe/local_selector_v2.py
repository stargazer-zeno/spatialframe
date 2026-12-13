"""Render anonymous owner/part crops and score them for the R2 public collector."""
import math
from PIL import ImageDraw
import torch

PROMPT = ("The first image is the whole scene. In the second, blue outlines the subject "
          "and orange outlines one proposed body part. Does orange precisely identify "
          "the particular subject's part described by the question? Ignore its final "
          "left/right answer. Answer Yes or No. Question: ")


def view(image, owner, target):
    x, y = min(owner[0], target[0]), min(owner[1], target[1])
    r, b = max(owner[2], target[2]), max(owner[3], target[3])
    dx, dy = (r-x)*.25, (b-y)*.25
    bounds = (max(0, math.floor(x-dx)), max(0, math.floor(y-dy)),
              min(image.width, math.ceil(r+dx)), min(image.height, math.ceil(b+dy)))
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    for box, color in ((owner, '#2780e3'), (target, '#ff9900')):
        draw.rectangle(box, outline=color, width=max(2, round(min(bounds[2]-bounds[0], bounds[3]-bounds[1])/150)))
    return marked.crop(bounds)


def choose(scores, accept, gap):
    if not scores or not all(map(math.isfinite, scores)):
        return None
    ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    best = scores[ranked[0]]
    if best < accept or (len(ranked)>1 and best-scores[ranked[1]] < gap):
        return None
    return ranked[0]


class Selector:
    def __init__(self, path):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.model = AutoModelForImageTextToText.from_pretrained(path, local_files_only=True,
            dtype=torch.bfloat16, device_map={'':0}, attn_implementation='sdpa').eval()
        self.proc = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.proc.tokenizer.padding_side = 'left'
        self.proc.image_processor.size['longest_edge'] = 262144
        self.proc.image_processor.max_pixels = 262144
        ids = [self.proc.tokenizer.encode(word, add_special_tokens=False) for word in ('Yes','No')]
        if any(len(v)!=1 for v in ids) or ids[0]==ids[1]:
            raise ValueError('Binary labels must be distinct single tokens')
        self.yes, self.no = (v[0] for v in ids)

    @torch.inference_mode()
    def score(self, image, question, crops):
        messages = [[dict(role='user', content=[dict(type='image', image=image),
            dict(type='image', image=crop), dict(type='text', text=PROMPT+question)])] for crop in crops]
        if not messages:
            return []
        batch = self.proc.apply_chat_template(messages, tokenize=True, enable_thinking=False,
            add_generation_prompt=True, return_dict=True, return_tensors='pt', padding=True).to(self.model.device)
        z = self.model(**batch, use_cache=False, logits_to_keep=1).logits[:,-1].float()
        scores = (z[:,self.yes]-z[:,self.no]).tolist()
        if not all(map(math.isfinite, scores)):
            raise ValueError('Nonfinite binary logits')
        return scores
