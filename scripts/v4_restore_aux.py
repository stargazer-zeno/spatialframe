"""Check local S3d and S3b auxiliary assets without inference or network by default.

Usage: source scripts/v4_local_env.sh, then python scripts/v4_restore_aux.py [--fetch]
Reuses Grounding DINO Tiny read-only, exporting the tracked receipt to the private
work directory. Optional fetch restores missing pose, CLIP, relative depth and
BERT files using the original pins. Does not execute upstream model code.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from zipfile import ZipFile

from v4_restore_downloads import transfer, publish_verified
from v4_restore_mirrorqa import publish
from v4_s3_assets import sha

ROOT = Path(__file__).resolve().parents[1]


def detector(protocol):
    from v4_s3d_detect import DETECTOR, PIN
    manifest = protocol['grounding_manifest']
    raw = json.dumps(manifest, indent=2).encode()
    if sha256(raw).hexdigest() != PIN:
        raise ValueError('detector receipt differs from the frozen detector')
    for item in manifest['files']:
        if sha(DETECTOR / item['file']) != item['sha256']:
            raise ValueError('detector file mismatch')
    publish(Path(os.environ['SPATIALFRAME_DETECTOR_MANIFEST']), raw)
    print('detector', PIN)


def poses(protocol, models, fetch):
    import v2_r2_download_animal_pose as animal
    from v4_s3d_pose import WEIGHTS
    for name, pin in WEIGHTS.items():
        path = models / name
        if not path.exists() and fetch:
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(path.suffix + '.part')
            if path.name == Path(animal.URL).name:
                transfer(animal.URL, part, animal.SIZE, 2)
                animal.verify(part)
            else:
                pose = protocol['pose_manifest']
                if pose['sha256'] != pin or Path(pose['path']).name != path.name:
                    raise ValueError('unexpected pose identity')
                archive = path.with_suffix('.zip')
                if not archive.exists():
                    archive = path.with_suffix('.zip.part')
                    transfer(pose['url'], archive, 212739469, 2)
                with ZipFile(archive) as z:
                    member, = [n for n in z.namelist() if n.endswith('.onnx')]
                    if z.getinfo(member).file_size != 228708578:
                        raise ValueError('unexpected ONNX length')
                    data = z.read(member)
                    if sha256(data).hexdigest() != pin:
                        raise ValueError('unexpected pose weights')
                    publish(part, data)
                if archive.suffix == '.part':
                    publish_verified(archive, path.with_suffix('.zip'), True)
            publish_verified(part, path, sha(part) == pin)
        if sha(path) != pin:
            raise ValueError(f'pose mismatch {name}')
        print(name, pin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch', action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    keys = ('SPATIALFRAME_MODEL_ROOT', 'SPATIALFRAME_DETECTOR', 'SPATIALFRAME_DETECTOR_MANIFEST',
            'SPATIALFRAME_CLIP', 'SPATIALFRAME_REL_DEPTH', 'SYMPL_ROOT')
    if not all(os.environ.get(k) for k in keys):
        parser.error('source scripts/v4_local_env.sh first')
    from v4_s3b_prepare import prepare
    import v4_s3d_depth as depth
    import v4_s3d_patch_assets as clip
    protocol = json.loads((ROOT / 'artifacts/fixed_tool_v1/protocol.json').read_bytes())
    detector(protocol)
    poses(protocol, Path(os.environ['SPATIALFRAME_MODEL_ROOT']), args.fetch)
    if args.fetch:
        for folder in (depth.ROOT, clip.BASE):
            folder.mkdir(parents=True, exist_ok=True)
    depth.weights(args.fetch)
    print('relative depth', depth.REVISION)
    print('CLIP', clip.verify(args.fetch)['revision'])
    prepare(Path(os.environ['SYMPL_ROOT']), args.fetch)


if __name__ == '__main__':
    main()
