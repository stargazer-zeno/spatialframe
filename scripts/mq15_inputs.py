"""Build MQ15 model inputs from the answer-free plan for mq15_infer.

Each public row has question, options, frames and donor. Around also
specifies query slot. Video provides time-stamped frames and the 16-frame
subselection. The scorer uses only the deterministic letter remapping here.
"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import io
import re

COMMON = ("full","text","options","wrong","first","roll","repeat")
ARMS = {"around": COMMON+("query","shuffle","template"),
        "video": COMMON+("bbox","shuffle","dense","swap","text_no_box")}
LETTERS = "ABCD"
OPPOSITE = {"Left":"Right", "Front":"Behind", "Above":"Below"}
OPPOSITE.update({b:a for a,b in OPPOSITE.items()})
BOX = r"\[\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\]"
OBJECT = r"(.+? with initial bounding box coordinates "+BOX+r")"
SWAP = re.compile(r"(.+?how does the direction of )"+OBJECT+" to "+OBJECT+r"( change\?)$")


def opposite(text):
    def invert(m):
        return OPPOSITE[m[0]]
    return re.sub(r"[A-Za-z]+",invert,text)


def exchange(question, options):
    match = SWAP.fullmatch(question)
    if match is None:
        raise ValueError("Unsupported direction template")
    start, a, b, suffix = match.groups()
    return start+b+" to "+a+suffix, [opposite(x) for x in options]


def order(mode):
    return (1,2,3,0) if mode=="roll" else (0,1,2,3)


def prompt(row, mode):
    q,opts = row["question"],row["options"]
    assert len(opts)==4 and len(set(opts))==4
    if mode=="swap":
        q, opts = exchange(q,opts)
    elif mode=="template":
        q, n = re.subn(r"(will I get closer to |relative position to ).+\?$",
                       r"\1the target?", q)
        assert n==1
    elif mode=="text_no_box":
        q, n = re.subn(r" with initial bounding box coordinates "+BOX,"",q)
        assert n==2
    words = " ".join(c+". "+opts[i] for c,i in zip(LETTERS,order(mode)))
    return (words if mode=="options" else q+" "+words)+"\nAnswer with the option letter only."


@lru_cache(maxsize=256)
def load(root, name, digest):
    from PIL import Image
    rel = Path(name)
    assert not rel.is_absolute() and ".." not in rel.parts
    buf = (root/rel).read_bytes()
    if sha256(buf).hexdigest()!=digest:
        raise ValueError("Changed frame")
    with Image.open(io.BytesIO(buf)) as im:
        return im.convert("RGB")


def diagram(question):
    from PIL import Image, ImageDraw
    im = Image.new("RGB",(640,360),(128,128,128))
    boxes = re.findall(BOX,question)
    assert len(boxes)==2
    for box,color in zip(boxes, ("yellow","cyan")):
        coords = tuple(map(int,re.findall(r"\d+",box)))
        ImageDraw.Draw(im).rectangle(coords,outline=color,width=3)
    return im


def sample(task, root, rows, i, mode):
    """Keep chronological time labels fixed in wrong/sequence controls."""
    from PIL import Image
    row = rows[i]
    text = prompt(row,mode)
    if mode in ("text","options","text_no_box","template"):
        return [], text
    if mode=="bbox":
        prefix = "Initial boxes only. Yellow denotes the first object, cyan the second.\n"
        return [diagram(row["question"])], prefix+text
    donor = rows[row["donor"]] if mode=="wrong" else row
    if task=="around":
        idx = list(range(3))
        if mode=="shuffle":
            a,b = sorted(set(idx)-{row["query"]})
            idx[a],idx[b] = idx[b],idx[a]
        items = [donor["frames"][j] for j in idx]
    else:
        assert len(row["frames"])==32 and len(row["indices"])==16
        idx = list(range(32)) if mode=="dense" else row["indices"]
        if mode=="first":
            idx = [0]
        times = [row["frames"][j]["time"] for j in idx]
        text = ("Frames in order at seconds: "+", ".join(f"{x:.3f}" for x in times)+".\n"+text)
        ids = donor["indices"] if mode=="wrong" else idx
        items = [donor["frames"][j] for j in ids]
        if mode=="shuffle":
            # Preserve the start frame that grounds the two object identities.
            # Keep the reference frame in place when a fixed time is specified.
            fixed = re.search(r"perspective of camera at ([\d.]+)s",row["question"])
            keep = {0}
            if fixed:
                keep.add(min(range(len(times)),key=lambda k:abs(times[k]-float(fixed[1]))))
            seq = [k for k in range(len(items)) if k not in keep]
            for a,b in zip(seq,seq[::-1]):
                if a<b:
                    items[a],items[b] = items[b],items[a]
    images = []
    for j,ref in enumerate(items):
        pic = load(root,ref["path"],ref["sha"])
        if task=="around" and mode in ("first","query"):
            if j!=(0 if mode=="first" else row["query"]):
                pic = Image.new("RGB",pic.size,(128,128,128))
        images.append(pic)
    return images,text
