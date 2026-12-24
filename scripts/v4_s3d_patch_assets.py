"""Pin and verify CLIP image/text weights for the MirrorQA patch control.

Usage: OUTPUT_JSON [--fetch]. Verify a local snapshot against the pinned
Hub commit. With --fetch, retrieve only tokenizer, configs and safetensors.
"""
import argparse
from hashlib import sha1
import os
from pathlib import Path

from v3_s0_fetch import download
from v4_s3_assets import sha
from v4_s3_population import write

REPO = 'laion/CLIP-ViT-B-32-laion2B-s34B-b79K'
REV = '1a25a446712ba5ee05982a381eed697ef9b435cf'
BASE = Path(os.environ.get('SPATIALFRAME_CLIP', '/root/nas/model/clip-vit-b-32-laion2b-1a25a446'))
PINS = {
    'config.json': (4355, 'd26170f0026871b515cf2bd1107a3143f0530a65'),
    'merges.txt': (524618, '80954e3a66452c700b68842dcebc85e08dd3306a'),
    'model.safetensors': (605157884, '74813fbcdc750f235c9784c367ca1394d2a5c25eb0aac92761752ac239db7cff'),
    'preprocessor_config.json': (316, '5a12a1eb250987a4eee0e3e7d7338c4b22724be1'),
    'special_tokens_map.json': (389, '9bfb42aa97dcd61e89f279ccaee988bccb4fabae'),
    'tokenizer.json': (2224041, '564c0ebd5ce29c4ee4864004aee693deadd3128c'),
    'tokenizer_config.json': (904, 'e3e138b103e00cb9cfb2ab6ef11d96b47ddd9e04'),
    'vocab.json': (862328, '182766ce89b439768edadda342519f33802f5364'),
}


def verify(fetch=False):
    if fetch:
        BASE.mkdir(exist_ok=True)
    result = {}
    for name,(size,pin) in PINS.items():
        dst = BASE/name
        path = dst
        if not dst.exists() and fetch:
            path = BASE/(name+'.part')
            download(f'https://huggingface.co/{REPO}/resolve/{REV}/{name}?download=true',path,size)
        digest = sha(path)
        check = digest if len(pin)==64 else sha1(f'blob {size}\0'.encode()+path.read_bytes()).hexdigest()
        if path.stat().st_size != size or pin != check:
            raise ValueError(f'snapshot mismatch {path}')
        if dst != path:
            path.rename(dst)
        result[name] = digest
    return dict(repo=REPO, revision=REV, files=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--fetch',action='store_true')
    args = parser.parse_args()
    print(write(args.output,verify(args.fetch)))
