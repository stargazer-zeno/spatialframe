"""MQ92 inference with two additional color-linked patches for mq92_capture.

Six visual views per question. All treatments of one prompt share a batch.
No annotation or file metadata is included in a model input.
"""
import numpy as np

from mq8_vlm import CLASSES
from mq77_policy import require
from mq91_backend import CONTEXT, TOKENS, tensors, read_last, message
from mq92_slots import MISMATCH, assign, grids


def expanded(template, prompt, n):
    base = message(template, prompt, n)
    unit = "<img>"+"<IMG_CONTEXT>"*9+"</img>"
    text = base.replace("</img>\n", "</img>\nRed region "+unit+"\nBlue region "+unit+"\n")
    require(text.count("<img>") == text.count("</img>") == 3, "region placeholders")
    return text


def tokens(tok, template, prompt, n, check):
    txt = expanded(template, prompt, n)
    count = n*256
    short = txt.replace("<IMG_CONTEXT>"*count, "<IMG_CONTEXT>", 1)
    ids = tok.encode(short)
    start = ids.index(CONTEXT)
    ids[start:start+1] = [CONTEXT]*count
    require(ids.count(CONTEXT) == count+18 and len(ids) < 4096 and tok.pad_token_id not in ids, "slots")
    if check:
        require(tok.encode(txt) == ids, "expansion")
        for s, idx in zip(CLASSES, TOKENS):
            require(tok.encode(txt+s) == ids+[idx], "prefix")
    return ids


def pack(vis, arm, swap, w, t):
    import torch
    full, local, blocks = assign(arm, swap, w, t)
    regions = vis[local][blocks[0]+blocks[1]]
    if arm == "M":
        avg = ((regions[:9].float()+regions[9:].float())/2).to(vis.dtype)
        regions = torch.cat((avg, avg))
    return torch.cat((vis[full], regions))


def check_sample(model, pixels, ids, w, n, observed):
    """Recompute C using single-view encodings and contiguous prompt slices."""
    import torch
    one = torch.ones_like(ids)
    px = [model.extract_feature(pixels[i*n:(1+i)*n]).reshape(n*256, -1) for i in (0, 1)]
    lm = model.language_model
    embeddings = lm.get_input_embeddings()(ids).clone()
    positions = torch.where(ids[0] == CONTEXT)[0].tolist()
    at = [positions[0], positions[-18], positions[-9]]
    for a, v in zip(at, (px[1], px[0][w[0]], px[0][w[1]])):
        require((ids[0, a:a+len(v)] == CONTEXT).all().item(), "interleaving")
        embeddings[0, a:a+len(v)] = v
    value = lm(inputs_embeds=embeddings, attention_mask=one, position_ids=one.cumsum(1)-1,
               use_cache=False, return_dict=True, logits_to_keep=1).logits[0, -1, TOKENS].float()
    drift = float((value-observed).abs().max())
    require(drift <= 1., "batch drift "+str(drift))
    return drift


def forward(model, tok, images, jobs, row, check=False):
    import torch
    require(model.ps_version == "v2" and len(images) == 6, "tile order or views")
    px = tensors(images)
    n = len(px)//6
    vis = model.extract_feature(px)
    require(1 <= n <= 13 and tuple(vis.shape) == (6*n, 256, 4096), "visual shape")
    vis = vis.reshape(6, n*256, 4096)
    w, t = grids(row)
    keys = list(dict.fromkeys((int(k in MISMATCH), s) for k, s, _ in jobs))
    res, lengths = [None]*len(jobs), [0]*len(jobs)
    drift = None
    for wrong, swap in keys:
        indexes = [j for j, (k, s, _) in enumerate(jobs) if swap == s and (k in MISMATCH) == wrong]
        texts = {jobs[j][2] for j in indexes}
        require(len(texts) == 1, "treatment confounded")
        seq = tokens(tok, model.conv_template, texts.pop(), n, check and not wrong and not swap)
        ids = torch.tensor([seq]*len(indexes), device="cuda")
        mask = torch.ones_like(ids)
        bundle = torch.stack([pack(vis, jobs[j][0], swap, w, t) for j in indexes])
        out = read_last(model, ids, mask, mask.cumsum(1)-1, list(range(len(indexes))), bundle)
        if check and not wrong and not swap:
            require(jobs[indexes[0]][0] == "C", "pilot order")
            drift = check_sample(model, px, ids[:1], w, n, out[0])
        for j, v in zip(indexes, out):
            res[j], lengths[j] = v, len(seq)
    z = torch.stack(res).cpu().numpy()
    require(z.shape == (len(jobs), 10) and np.isfinite(z).all(), "output")
    return dict(logits=z.tolist(), tokens=lengths, tiles=n, calls=len(keys), views=6,
                padded=sum(lengths), drift=drift)
