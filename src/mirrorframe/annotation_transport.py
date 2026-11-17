"""Bounded image transport for annotation APIs; called by repair runners.

Input immutable source image; output original or versioned JPEG plus dimensions.
No crops, overlays, labels or geometric guesses. Provenance sidecars bind bytes.
"""
from io import BytesIO
import json
import os
from pathlib import Path
import threading
from PIL import Image
from .io import sha256


def transport_image(source, directory, max_edge=1600, max_bytes=3*1024*1024):
    source=Path(source);directory=Path(directory)
    with Image.open(source) as im:
        width,height=im.size
        if max(width,height)<=max_edge and source.stat().st_size<=max_bytes and im.getexif().get(274,1)==1:
            return str(source),width,height
        original=im.convert('RGB')
    key=sha256(source);directory.mkdir(parents=True,exist_ok=True)
    dest=directory/f'{key}_{max_edge}_{max_bytes}.jpg';meta=dest.with_suffix('.json')
    if dest.exists() and meta.exists():
        record=json.loads(meta.read_text());assert sha256(dest)==record['transport_sha256']
        return str(dest),*record['transport_size']
    original.thumbnail((max_edge,max_edge),Image.Resampling.LANCZOS)
    for quality in (90,80,65):
        buf=BytesIO();original.save(buf,format='JPEG',quality=quality,optimize=True)
        if buf.tell()<=max_bytes:break
    assert buf.tell()<=max_bytes,'transport still too large'
    suffix=f'.{os.getpid()}.{threading.get_ident()}.tmp'
    temp=Path(str(dest)+suffix);temp.write_bytes(buf.getvalue());os.replace(temp,dest)
    record=dict(source=str(source.resolve()),source_sha256=key,source_size=[width,height],transport_sha256=sha256(dest),transport_size=list(original.size),encoding='JPEG',quality=quality,operation='uniform resize without crop; preserve decoded pixel orientation; remove EXIF',max_edge=max_edge,max_bytes=max_bytes)
    temp=Path(str(meta)+suffix);temp.write_text(json.dumps(record,indent=2));os.replace(temp,meta)
    return str(dest),*original.size
