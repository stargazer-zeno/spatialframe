"""Generate six MQ179 cells from one HICO request and a sealed pair of masks.

Use the old O views unchanged. Only the object noun or mask location changes.
"""
from base64 import b64decode, b64encode
from hashlib import sha256
import zlib
import numpy as np
from PIL import Image
from mq77_policy import require
from mq178_views import render as original

N = 76
CELLS = ("QO", "GO", "QC", "QT", "GC", "GT")


def encode(masks):
    return b64encode(zlib.compress(np.packbits(masks).tobytes())).decode("ascii")


def decode(code, size):
    w,h = size
    n = w*h*2
    data = zlib.decompress(b64decode(code, validate=True))
    require(len(data) == (n+7)//8, "mask size")
    masks = np.unpackbits(np.frombuffer(data,np.uint8),count=n).reshape(2,h,w).astype(bool)
    require(encode(masks) == code, "mask encoding")
    return masks


def mask_views(images, masks):
    require(len(images)==2 and masks.dtype==bool and masks.shape==(2,*images[0].size[::-1]),
            "image dimensions")
    t,c = masks
    require(t.any() and t.sum()==c.sum() and not (t & c).any(), "paired areas")
    shift = np.argwhere(c)-np.argwhere(t)
    require((shift==shift[0]).all(), "matching shape")
    a,b = [np.asarray(im) for im in images]
    require(not ((a!=b).any(axis=2) & (t | c)).any(), "wrist colors")
    out = dict(O=images)
    for k,mask in zip("TC",masks,strict=True):
        out[k] = [Image.fromarray(np.where(mask[:,:,None],np.uint8(128),x)) for x in (a,b)]
    return out


def generic(text,name):
    suffix = " holding the "+name.replace("_"," ")+"?"
    result = {}
    for k,t in text.items():
        question, instruction = t.split("\n",1)
        require(question.endswith(suffix) and name!="object", "noun substitution")
        result[k] = question[:-len(suffix)]+" holding the object?\n"+instruction
    return result


def render(row):
    require(set(row)=={"request","pair"}, "request fields")
    r = row["request"]
    original_images, text, old = original(r)
    ims = mask_views(original_images,decode(row["pair"],r["size"]))
    words = dict(Q=text,G=generic(text,r["name"]))
    rgb = {k:[sha256(im.tobytes()).hexdigest() for im in views] for k,views in ims.items()}
    texts = {k:{a:sha256(t.encode()).hexdigest() for a,t in v.items()} for k,v in words.items()}
    require(len(set(sum(rgb.values(),[])))==6 and
            len({s for z in texts.values() for s in z.values()})==6,"cell collision")
    stamp = {cell:dict(rgb=rgb[cell[1]],texts=texts[cell[0]]) for cell in CELLS}
    require(stamp["QO"]==old, "original changed")
    return ims,words,stamp


def schedule(i):
    from mq176_capture import rotate
    cells = CELLS[1:]
    k = i%len(cells)
    return {cell:rotate(i+j) for j,cell in enumerate(cells[k:]+cells[:k])}
