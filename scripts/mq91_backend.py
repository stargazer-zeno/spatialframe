"""Local InternVL adapter for mq91_capture. Verified code and safetensors only.

Renders model-card tiles and returns ten selected next-token logits. Reuses
embeddings only for byte-identical images within the current question.
"""
from importlib import import_module
from pathlib import Path
import sys
import types

import numpy as np
from mq8_data import digest
from mq8_vlm import CLASSES
from mq77_policy import require
from mq91_views import tiles

REVISION = "9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79"
PINS = {
    "configuration_intern_vit.py": "6530df52748e4f7766568825e1d11f55dfa6cc421990020a640c548dc6cd2646",
    "configuration_internvl_chat.py": "e9fdff47225fd380d940a4a2b6818b303fd2a5fdddf44fce0a75b05a4beb1539",
    "conversation.py": "b1b9f280e9cb9211e519e2b8071002b57cc742aadb2f49b05fa674ee3c7d83ee",
    "modeling_intern_vit.py": "a33ec11c517041c7fcbaaff3d736d846498468efaf4a64400a89d55132d5f638",
    "modeling_internvl_chat.py": "ec972dd3d1c7f5da06455034d5cfe54968a9555dff60804edee9a7fb5759db34",
    "config.json": "e849152d81a9eb158475d493d6c5ba1fc935d35ed01429bbd0182582416bb963",
    "tokenizer_config.json": "01fa09d7bd718d09a7d795aec4fb310f2be928b5273fd16faf64037f0e3993d5",
    "model.safetensors.index.json": "96c2010f8ba2a6b1687753a52fe797667ab8a8de958104e409e7e65439074af5",
    "tokenizer.json": "6581c44164d273d4222df982905a7e0450dcf3a4a7ebe98f9ec53e4de05beffe",
    "preprocessor_config.json": "af09ffbe57900d5ae07f93f4c20693559a272e32fa6c5f816132cb71985aac98",
}
SHARDS = (4982437672, 3848612416, 4999903176, 3225776168)
TOKENS = [32, 33, 5415, 2359, 5979, 1291, 6033, 1151, 10331, 12203]
CONTEXT = 151671
SEED = 20261227


def verify(root):
    for file, ref in PINS.items():
        require(digest(root/file) == ref, "changed model component "+file)
    for j, size in enumerate(SHARDS, 1):
        require((root/f"model-{j:05}-of-00004.safetensors").stat().st_size == size, "shard size")


def local_model(root):
    import torch
    verify(root)
    require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "one BF16 GPU")
    pkg = types.ModuleType("mq91_pinned_ivl")
    pkg.__path__ = [str(root.resolve())]
    sys.modules[pkg.__name__] = pkg
    cls = import_module(pkg.__name__+".modeling_internvl_chat").InternVLChatModel
    model, status = cls.from_pretrained(str(root), local_files_only=True, use_safetensors=True,
                                        dtype=torch.bfloat16, device_map={"": 0}, use_flash_attn=False,
                                        output_loading_info=True)
    for field in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        require(not status.get(field), field+" "+str(status.get(field))[:150])
    model.eval()
    model.language_model.config._attn_implementation = "sdpa"
    require(model.num_image_token == 256 and model.template == "internvl2_5"
            and model.language_model.model.config._attn_implementation == "sdpa", "architecture")
    model.img_context_token_id = CONTEXT
    return model


def tensors(images):
    import torch
    rgb = np.stack([np.asarray(tile) for im in images for tile in tiles(im)])
    x = torch.from_numpy(rgb).permute(0, 3, 1, 2).float()/255
    mu = torch.tensor([.485, .456, .406])[None, :, None, None]
    sigma = torch.tensor([.229, .224, .225])[None, :, None, None]
    return ((x-mu)/sigma).to(device="cuda", dtype=torch.bfloat16).contiguous()


def message(template, text, n):
    require("<" not in text and ">" not in text, "special token in user message")
    c = template.copy()
    c.append_message(c.roles[0], "<image>\n"+text)
    c.append_message(c.roles[1], None)
    chat = c.get_prompt()
    require(chat.count("<image>") == 1 and chat.endswith("assistant\n"), "template prefix")
    return chat.replace("<image>", "<img>"+"<IMG_CONTEXT>"*(n*256)+"</img>")


def tokenizer(root):
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained(str(root), local_files_only=True, use_fast=False,
                                       trust_remote_code=False)
    t.padding_side = "left"
    require([t.encode(s, add_special_tokens=False) for s in CLASSES] == [[i] for i in TOKENS]
            and t.pad_token_id == 151643 and t.convert_tokens_to_ids("<IMG_CONTEXT>") == CONTEXT,
            "tokenizer revision")
    return t


def text_ids(tok, template, prompt, n):
    """Expand a single dedicated placeholder instead of tokenizing thousands of repeats."""
    ids = tok.encode(message(template, prompt, 1).replace("<IMG_CONTEXT>"*256, "<IMG_CONTEXT>"))
    require(ids.count(CONTEXT) == 1, "image slot")
    a = ids.index(CONTEXT)
    return ids[:a]+[CONTEXT]*(n*256)+ids[a+1:]


def read_last(model, ids, mask, pos, slots, vis):
    """Image evidence remains separate for each input. No cross-question contexts."""
    lm = model.language_model
    embedded = lm.get_input_embeddings()(ids).clone()
    embedded[ids == CONTEXT] = vis[slots].reshape(-1, embedded.shape[-1])
    return lm(inputs_embeds=embedded, attention_mask=mask, position_ids=pos, use_cache=False,
              return_dict=True, logits_to_keep=1).logits[:, -1, TOKENS].float()


def forward(model, tok, images, specs, check=False):
    import torch
    pixels = tensors(images)
    n = len(pixels)//len(images)
    template = model.conv_template
    ids = [text_ids(tok, template, sp[1], n) for _, _, sp in specs]
    lengths = list(map(len, ids))
    require(1 <= n <= 13 and max(lengths) < 4096 and
            all(line.count(CONTEXT) == n*256 for line in ids), "token count")
    if check:
        for j in {0, len(ids)-1}:
            text = message(template, specs[j][2][1], n)
            require(tok.encode(text) == ids[j], "image expansion")
            for s, i in zip(CLASSES, TOKENS):
                require(tok.encode(text+s) == ids[j]+[i], "prefix "+s)
    vis = model.extract_feature(pixels)
    require(tuple(vis.shape) == (n*len(images), 256, 4096), "visual tensor")
    vis = vis.reshape(len(images), n*256, 4096)
    batch = max(1, 16384//max(lengths))
    outputs, diff = [], None
    padded = 0
    for j in range(0, len(ids), batch):
        group = ids[j:j+batch]
        pad = max(map(len, group))
        padded += pad*len(group)
        tokens = torch.tensor([[tok.pad_token_id]*(pad-len(line))+line for line in group], device="cuda")
        mask = (tokens != tok.pad_token_id).long()
        pos = (mask.cumsum(1)-1).clamp_min(0)
        slots = [k for _, k, _ in specs[j:j+batch]]
        out = read_last(model, tokens, mask, pos, slots, vis)
        outputs.append(out)
        if check and j == 0:
            # Use one marked image when present. Run exactly the same unpadded
            # single sequence via both paths, then check batch drift separately.
            at = min(len(group)-1, 2)
            k = slots[at]
            single = torch.tensor([group[at]], device="cuda")
            one = torch.ones_like(single)
            indexes = (one.cumsum(1)-1)
            px = pixels[k*n:(k+1)*n]
            ref = model(pixel_values=px, input_ids=single, attention_mask=one,
                        position_ids=indexes, image_flags=one.new_ones((n, 1)), use_cache=False,
                        return_dict=True).logits[:, -1, TOKENS].float()
            alone = read_last(model, single, one, indexes, [0], model.extract_feature(px).reshape(1, n*256, 4096))
            diff = [float((alone-ref).abs().max()), float((out[at]-ref).abs().max())]
            require(diff[0] <= .25 and diff[1] <= 1., "native drift "+str(diff))
    z = torch.cat(outputs).cpu().numpy()
    require(z.shape == (len(specs), 10) and np.isfinite(z).all(), "selected logits")
    return dict(logits=z.tolist(), tokens=lengths, tiles=n, calls=len(outputs),
                views=len(images), padded=padded, drift=diff)
