"""Input-only MQ33 manifest and model fingerprints.

Called by mq33_capture and mq33_check. Never reads QA labels or owner boxes.
"""
from collections import Counter
import hashlib
from pathlib import Path

from mq8_data import checked, digest, IMAGES, POSE, POSE_SHA
from mq31_chains import prompt
from mq32_subject import route

UPSTREAM = ("eef51fc5ec7ff6fe2b0f0b77a47f1961eb79439a5f51a16687b4fa212727ece9",
            "f9edfc434c62a559741189ce3230605b45cfc79dda9d9a374df14c803c8fb55c")
DETECTOR = "grounding-dino-tiny"
REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
WEIGHTS = {
    DETECTOR + "/config.json": "eec82c5ab66e16df12a9a212e68ac011779927c2536cf9078658e35d85f0c67a",
    DETECTOR + "/preprocessor_config.json": "8454179ba95e2ad22947835aad7b45862a601fc0055ab88bf1ee70892d3aea60",
    DETECTOR + "/special_tokens_map.json": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
    DETECTOR + "/tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    DETECTOR + "/tokenizer_config.json": "d40ab645b68211910b9170d22433d43186a6ec8ee6fd10ba170524b25bf4fb56",
    DETECTOR + "/vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    DETECTOR + "/added_tokens.json": "909e96cb32d92ce728a01bc99850cbba26196d74115c17ebeb019275412588f2",
    DETECTOR + "/model.safetensors": "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3",
    POSE: POSE_SHA,
}
IMPORTS = ("mq8_data", "mq8_vlm", "mq23_join", "mq23_arms", "mq31_chains", "mq32_subject",
           "mq33_inputs", "mq33_backends", "mq33_routing", "mq33_capture")


def ensure(ok, message):
    if not ok:
        raise ValueError(message)


def sources():
    d = Path(__file__).parent
    return {k: digest(d/(k+".py")) for k in IMPORTS} | {
        "protocol": digest(d.parent/"reports/mq33_capture/protocol.md")}


def verify_models(models):
    for path, expected in WEIGHTS.items():
        h = hashlib.sha256()
        with (models/path).open("rb") as f:
            for part in iter(lambda: f.read(1 << 22), b""):
                h.update(part)
        ensure(h.hexdigest() == expected, "model changed: "+path)


def rows(first, second, mode):
    for p, ref in zip((first, second), UPSTREAM):
        ensure(digest(p/"seal.json") == ref, "wrong training seal")
    images, actions = [checked(first, f+".jsonl", "seal.json") for f in ("images", "actions")]
    requests = checked(second, "requests.jsonl", "seal.json")
    ensure(len(images) == len(actions) == len(requests) == 369 and
           len({x["index"] for x in images}) == 369 and
           Counter(x["part"] for x in actions) == {"foot": 245, "leg": 124}, "cohort")
    seen, result = set(), []
    ensure(mode in ("smoke", "full"), "unknown mode")
    for i, (im, act, req) in enumerate(zip(images, actions, requests)):
        ensure(set(im) == {"name", "size", "sha", "index"} and Path(im["name"]).name == im["name"]
               and set(act) == {"question", "part"}, "unexpected fields")
        cue, noun = route(act["question"])
        prompt(act["question"], act["part"])
        ensure(req == {"cue": cue, "noun": noun}, "cue mismatch")
        key = act["part"], cue, noun
        if mode == "full" or key not in seen:
            result.append((i, im, act, req))
        seen.add(key)
    return result


def image(record):
    from PIL import Image
    path = IMAGES/"images"/record["name"]
    ensure(digest(path) == record["sha"], "image hash mismatch")
    with Image.open(path) as im:
        ensure(list(im.size) == record["size"], "size mismatch")
        return im.convert("RGB")
