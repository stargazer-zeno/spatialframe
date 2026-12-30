"""MQ169 public Relative Depth LSP index projection. No reference fields decoded.

python -B scripts/mq169_source.py OUTPUT.json [--archive LOCAL.zip] [--sha256 PIN]
Read the official v1 release into memory and emit only de-identified pair indices.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

URL = "https://www.vision.caltech.edu/archive/ronchi_matteo/projects/RelativePose/Dataset/relative_depth_lsp_v1.json.zip"
LIMIT = 16 << 20
PAIR = {"kp0": int, "kp1": int}
IMAGE = {"im_file": str, "is_train": bool, "anns": [PAIR]}
SCHEMA = {"images": [IMAGE], "joint_names": [str]}
TOKEN = re.compile(r'"(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*"'
                   r'|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?'
                   r'|true|false|null|[{}\[\]:,]|\s+')
BILATERAL = ("ankle", "knee", "wrist", "hip", "elbow", "shoulder")
TARGET = BILATERAL[:3]
JOINTS = {"neck", "head"} | {s+"_"+j for j in BILATERAL for s in ("left", "right")}


def check(ok, what):
    if not ok:
        raise ValueError(what)


def digest(data):
    return sha256(data).hexdigest()


def write(path, data):
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, indent=2, sort_keys=True)
        out.write("\n")


def tokens(text):
    """Lex JSON without converting values. Never log input tokens."""
    end = 0
    for token in TOKEN.finditer(text):
        check(token.start() == end, "invalid token")
        end = token.end()
        if not token[0].isspace():
            yield token[0]
    check(end == len(text), "invalid trailing input")


def project(text):
    """Only parse the whitelisted scalar values. Skip all other payloads."""
    stream = iter(tokens(text))

    def take():
        t = next(stream, None)
        check(t is not None, "truncated")
        return t

    def parse(t, wanted, level):
        check(level < 40, "excessive nesting")
        if t in ("{", "["):
            obj = t == "{"
            check(wanted is None or isinstance(wanted, dict if obj else list), "container")
            close = "}" if obj else "]"
            out = {} if obj else []
            keys = set()
            t = take()
            if t != close:
                while True:
                    if obj:
                        check(t.startswith('"') and take() == ":", "object key")
                        key = json.loads(t)
                        check(key not in keys, "duplicate key")
                        keys.add(key)
                        sub = wanted.get(key) if wanted else None
                        v = parse(take(), sub, level+1)
                        if sub is not None:
                            out[key] = v
                    else:
                        v = parse(t, wanted[0] if wanted else None, level+1)
                        if wanted:
                            out.append(v)
                    t = take()
                    if t == close:
                        break
                    check(t == ",", "separator")
                    t = take()
            if obj and wanted:
                check(out.keys() == wanted.keys(), "missing required fields")
            return out if wanted is not None else None
        check(t not in (":", ",", "}", "]"), "scalar")
        if wanted is None:
            return None
        check(wanted in (bool, str, int), "shape")
        v = json.loads(t)
        if wanted is bool and type(v) is int and v in (0, 1):
            return bool(v)
        check(type(v) is wanted, "wrong scalar type")
        return v

    output = parse(take(), SCHEMA, 0)
    check(next(stream, None) is None, "multiple documents")
    return output


def extract(raw, pin):
    sha = digest(raw)
    check(len(raw) <= LIMIT and (pin is None or pin == sha), "archive size or hash")
    with ZipFile(BytesIO(raw)) as z:
        info, = [i for i in z.infolist() if i.filename.endswith(".json") and
                 not i.filename.startswith("__MACOSX/")]
        check(0 < info.file_size <= LIMIT, "json size")
        body = z.read(info)
    obj = project(body.decode("utf-8-sig"))
    names = obj["joint_names"]
    check(len(names) == 14 and set(names) == JOINTS, "unexpected joint names")
    records = []
    for row in obj["images"]:
        file_id = row["im_file"]
        check(bool(file_id.strip()), "image id")
        pairs = [[p["kp0"], p["kp1"]] for p in row["anns"]]
        check(all(0 <= i < 14 and 0 <= j < 14 and i != j for i,j in pairs), "pair bounds")
        records.append([digest(file_id.encode()), row["is_train"], pairs])
    meta = dict(source=URL, archive=sha, bytes=len(raw), body=digest(body))
    return dict(meta=meta, joints=names, records=records)


def download():
    import requests
    with requests.get(URL, stream=True, timeout=(30, 45), allow_redirects=False) as response:
        check(response.status_code == 200, "expected Caltech zip")
        raw = response.raw.read(LIMIT+1)
    return raw


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--sha256")
    args = p.parse_args()
    check(not args.output.exists(), "new output required")
    data = extract(args.archive.read_bytes() if args.archive else download(), args.sha256)
    print(data["meta"], data["joints"], len(data["records"]))
    write(args.output, data)
