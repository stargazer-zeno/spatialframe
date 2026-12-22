"""Verify pinned upstream SymPL sources and perception weights, never import checkpoints.

Usage: ASSET_ROOT OUTPUT_JSON [--fetch]. Downloads use resumable .part files.
Only completed files with the pinned SHA-256 are published. S3 CPU layout
requires only the two source archives checked separately by its loader.
"""
import argparse
import hashlib
from pathlib import Path
import subprocess

from v4_s3_population import write

# The public project doesn't pin every dependency. Record the chosen snapshots.
SOURCES = {
    'SymPL': ('AIRLABkhu/SymPL', '384c75d0219dfaaf33280e01ebe5f0d2e19eeed3',
        '0f6e67ff65169564530dfaf6111776533435eed14f6e8c900801d4d0ebdaa1f1'),
    'Orient-Anything': ('SpatialVision/Orient-Anything', '759282c26e924988c952d6d33212c48349dc9aff',
        '3a23295da2d9d1b81bf9b5857d050177eeadea805f9628b240b076a985f25f5b'),
    'ml-depth-pro': ('apple/ml-depth-pro', '9e65e4dbe9568d23c546fcec53302b10445e109e',
        '12371b8026598bc64594c07595935945778a17f9af1909f19c481d58aa95318e'),
    'segment-anything': ('facebookresearch/segment-anything', 'dca509fe793f601edb92606367a655c15ac00fdf',
        '775a9fa2ea5441a7f532c77a9a193fec21764ef59e008bbdd595fee84e3aaab6'),
    'GroundingDINO': ('IDEA-Research/GroundingDINO', '856dde20aee659246248e20734ef9ba5214f5e44',
        'd1045d1113de0acff91b6328672d4c3f168c4a8e4115b52cb4bbf19fcbe4e4c0'),
    'pytorch3d': ('facebookresearch/pytorch3d', '47f40e388a0273756371c9b70838f54061d59177',
        '164b9b931d638c7e56b19102fe44ac809a2a43494316fa2767891741e0556acd'),
}
WEIGHTS = {
    'dino_weight.pt': (
        'https://huggingface.co/Viglong/Orient-Anything/resolve/ecfa089828d9fab521d47133bedbdbfdef151cd4/croplargeEX2/dino_weight.pt',
        'ffa7d35172303c22a9b1f259b47ee6796a14a000532a84212b53f91a3e9a2e71'),
    'depth_pro.pt': (
        'https://huggingface.co/apple/DepthPro/resolve/ccd1350a774eb2248bcdfb3be430e38f1d3087ef/depth_pro.pt',
        '3eb35ca68168ad3d14cb150f8947a4edf85589941661fdb2686259c80685c0ce'),
    'groundingdino_swint_ogc.pth': (
        'https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth',
        '3b3ca2563c77c69f651d7bd133e97139c186df06231157a64c507099c52bc799'),
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def verify(root, fetch):
    files = {f'repos/{key}.zip': (f'https://codeload.github.com/{repo}/zip/{rev}', digest)
             for key, (repo, rev, digest) in SOURCES.items()}
    files.update(WEIGHTS)
    verified = {}
    for name, (url, expected) in files.items():
        path = root/name
        download = fetch and not path.exists()
        candidate = Path(str(path)+'.part') if download else path
        if download:
            path.parent.mkdir(exist_ok=True, parents=True)
            subprocess.run(['curl', '-fsSL', '--retry', '4', '--connect-timeout', '20',
                            '--speed-limit', '8192', '--speed-time', '45',
                            '-C', '-', '-o', str(candidate), url], check=True)
        if sha(candidate) != expected:
            raise ValueError(f'unexpected SHA-256 for {candidate}')
        if download:
            if path.exists():
                raise FileExistsError(path)
            candidate.rename(path)
        verified[name] = dict(sha256=expected, url=url, size=path.stat().st_size)
    return verified


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('asset_root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--fetch', action='store_true')
    args = parser.parse_args()
    print(write(args.output, verify(args.asset_root, args.fetch)))
