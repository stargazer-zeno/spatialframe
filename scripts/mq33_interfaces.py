"""Offline MQ33 adapter tests using real processors and synthetic outputs only.

Called by mq33_check. No neural model is created and no inference is run.
"""
from types import SimpleNamespace

import numpy as np

from mq33_backends import prepare, processor, decode, pose_batch, versions
from mq33_inputs import ensure


def check(models, im, names):
    import torch
    from rtmlib import RTMPose
    from transformers import AutoConfig, AutoModelForZeroShotObjectDetection
    from mq33_inputs import DETECTOR
    from safetensors import safe_open
    torch.set_num_threads(1)
    cfg = AutoConfig.from_pretrained(models/DETECTOR, local_files_only=True, trust_remote_code=False)
    arch = AutoModelForZeroShotObjectDetection._model_mapping[type(cfg)].__name__
    ensure(arch in cfg.architectures, "unexpected model class")
    with safe_open(str(models/DETECTOR/"model.safetensors"), framework="pt", device="cpu") as f:
        n = len(f.keys())
    proc = processor(models)
    im = im.resize((256, 128))
    lengths = {}
    for name in names:
        batch = prepare(proc, im, name)
        ids = batch["input_ids"]
        tokens = proc.tokenizer.convert_ids_to_tokens(ids[0].tolist())
        ensure(tokens[-2] == "." and tokens[0] == "[CLS]" and tokens[-1] == "[SEP]", "tokens")
        logits = torch.full((1, 2, cfg.max_text_len), -float("inf"))
        logits[:, :, :len(tokens)] = -12.
        logits[0, 0, 1:len(tokens)-2] = 12.
        boxes = torch.tensor([[[.5, .5, .5, .5], [.2, .2, .3, .3]]])
        det, = decode(proc, SimpleNamespace(logits=logits, pred_boxes=boxes), ids, im.size)
        ensure(det["label"] == name.replace("_", " ") and det["box"] == [64., 32., 192., 96.],
               "text or size mismatch for "+name)
        lengths[name] = len(tokens)-3

    class Fake(RTMPose):
        def __init__(self):
            self.model_input_size = (192, 256)
            self.mean = (123.675, 116.28, 103.53)
            self.std = (58.395, 57.12, 57.375)
            self.to_openpose = False
            self.calls = 0

        def inference(self, crop):
            ensure(crop.shape == (256, 192, 3), "crop shape")
            self.calls += 1
            sx = np.zeros((1, 133, 384), np.float32)
            sy = np.zeros((1, 133, 512), np.float32)
            sx[:, :, 192] = sy[:, :, 256] = .875
            return sx, sy

    fake = Fake()
    poses = pose_batch(fake, im, ((0, 0, 256, 128), (4, 10, 60, 70), (130, 6, 254, 110)))
    for keypoints, pair in zip(poses, [(128, 64), (32, 40), (192, 58)]):
        ensure(np.allclose(keypoints, [*pair, .875], atol=1e-5, rtol=0), "pose remapping")
    ensure(fake.calls == 3, "missing pose call")
    return dict(versions=versions(), architecture=arch, tensors=n,
                synthetic_classes=lengths, synthetic_pose_crops=fake.calls,
                processor=type(proc).__name__, model_forward=False)
