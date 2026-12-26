"""Real tool adapters for mq33_capture. Local models only, one visible GPU.

The processor and coordinate adapters can be exercised with synthetic outputs
by mq33_check. Loading weights or forwarding is reserved for the compute node.
"""
from importlib.metadata import version
from unittest.mock import patch

import numpy as np
from mq33_inputs import DETECTOR, POSE, ensure


def versions():
    return {k: version(k) for k in ("torch", "torchvision", "transformers", "rtmlib",
                                     "onnxruntime", "numpy", "pillow", "safetensors")}


def processor(models):
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(str(models/DETECTOR), local_files_only=True,
                                         trust_remote_code=False)


def prepare(proc, im, name):
    return proc(images=im, text=name.replace("_", " ")+".", return_tensors="pt")


def decode(proc, raw, ids, size):
    # DINO pads unused logits with -inf. Reject NaNs and any nonfinite box.
    import torch
    ensure(not torch.isnan(raw.logits).any() and not torch.isposinf(raw.logits).any()
           and torch.isfinite(raw.logits).any(-1).all()
           and torch.isfinite(raw.pred_boxes).all(), "bad detector output")
    result, = proc.post_process_grounded_object_detection(
        raw, input_ids=ids, threshold=.25, text_threshold=.25, target_sizes=[size[::-1]])
    boxes = result["boxes"].tolist()
    labels = result["text_labels"]
    scores = result["scores"].tolist()
    # Transformers 5.14.1 batch_decode([]) produces [""] on zero detections.
    # Confirm against raw logits before accepting this exact placeholder.
    if not boxes and not scores and labels == [""]:
        ensure(not (torch.sigmoid(raw.logits) > .25).any(), "missing retained detection")
        return []
    ensure(len(labels) == len(scores) == len(boxes), "detector length")
    return [dict(box=b, label=l, score=s) for b, l, s in zip(boxes, labels, scores)]


def pose_batch(tool, im, boxes):
    ensure(len(boxes) > 0, "no pose requests")
    pixels = np.asarray(im.convert("RGB"))[:, :, ::-1].copy()
    xy, scores = tool(pixels, bboxes=[list(b) for b in boxes])
    ensure(xy.shape == (len(boxes), 133, 2) and scores.shape == (len(boxes), 133)
           and np.isfinite(xy).all() and np.isfinite(scores).all(), "bad pose batch")
    return np.concatenate((xy, scores[:, :, None]), axis=2).tolist()


class Instruments:
    def __init__(self, models):
        import torch
        import cv2
        import onnxruntime as ort
        from rtmlib import RTMPose
        from transformers import AutoModelForZeroShotObjectDetection
        ensure(torch.cuda.is_available() and torch.cuda.device_count() == 1,
               "expose one assigned CUDA device")
        torch.set_num_threads(2)
        torch.manual_seed(20261226)
        torch.backends.cuda.matmul.allow_tf32 = False
        cv2.setNumThreads(1)
        self.proc = processor(models)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            str(models/DETECTOR), local_files_only=True, trust_remote_code=False,
            use_safetensors=True, dtype=torch.float32).eval().to("cuda:0")
        session = ort.InferenceSession

        def limited(*args, **kwargs):
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            kwargs["sess_options"] = options
            return session(*args, **kwargs)

        with patch.object(ort, "InferenceSession", limited):
            self.pose = RTMPose(str(models/POSE), model_input_size=(192, 256),
                                to_openpose=False, backend="onnxruntime", device="cpu")
        self.device = torch.cuda.get_device_name(0)

    def detect(self, im, name):
        import torch
        batch = prepare(self.proc, im, name).to("cuda:0")
        with torch.inference_mode():
            result = decode(self.proc, self.detector(**batch), batch["input_ids"], im.size)
        torch.cuda.synchronize()
        return result

    def joints(self, im, boxes):
        return pose_batch(self.pose, im, boxes)
