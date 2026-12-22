"""Isolate the author's box-depth unprojection using the same observations.

Usage: RUN ASSET_ROOT. Verify RUN/layout and v3 depth and image hashes. Run
the published bounding-box method on the Open3D CPU extension. Write a second
trace and layouts under RUN/reproject. No labels, new detections or model calls.
"""
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
import importlib.util
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image

from v4_s3_assets import SOURCES, sha
from v4_s3_layout import load_kernels
from v4_s3_population import ASSETS, checked, write
from v4_s3_replay import SCOPE_SHA, diagnose, inputs


def unprojector(root):
    dist = importlib.metadata.distribution('open3d-cpu')
    if dist.version != '0.19.0':
        raise ValueError(dist.version)
    so, = Path(dist.locate_file('open3d/cpu')).glob('pybind*.so')
    spec = importlib.util.spec_from_file_location('open3d.cpu.pybind', so)
    o3d = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(o3d)
    _, rev, digest = SOURCES['SymPL']
    path = f'SymPL-{rev}/sympl/vision_modules/depth.py'
    with ZipFile(io.BytesIO(checked(root/'repos/SymPL.zip', digest))) as archive:
        tree = ast.parse(archive.read(path))
    cls, = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'DepthModule']
    method, = [node for node in cls.body if isinstance(node, ast.FunctionDef)
               and node.name == 'unproject_to_3D_from_bbox']
    namespace = dict(np=np, Image=Image, o3d=o3d)
    exec(compile(ast.Module(body=[method], type_ignores=[]), path, 'exec'), namespace)
    return namespace[method.name]


def reproject(run, root):
    from v4_s0_geometry import Inputs
    src = run/'layout'
    seal = json.loads((src/'seal.json').read_bytes())
    if seal['scope'] != SCOPE_SHA:
        raise ValueError('scope mismatch')
    base = json.loads(checked(src/'traces.json', seal['traces']))
    data = Inputs()
    index = inputs(run, 'index.json')
    k = load_kernels(root)
    apply = unprojector(root)
    dest = run/'reproject'
    dest.mkdir()

    def process(uid):
        row = base[uid]
        if row['failure']:
            return uid, row, None
        asset, = index[uid]['assets']
        key = asset['image_sha256']
        with Image.open(io.BytesIO(checked(ASSETS/asset['image'], key))) as f:
            image = f.convert('RGB')
        cache = data.geometry(asset)
        depth, focal = data.depth(key)
        w, h = image.size
        if depth.shape != (h, w) or not np.isclose(focal, cache['f_px']):
            raise ValueError('unaligned depth')
        intrinsic = np.array([[focal, 0., w/2], [0., focal, h/2], [0., 0., 1.]])
        for i in row['ids']:
            obj = cache['objects'][i]
            point = apply(None, image, depth, obj['box'], intrinsic)
            if not np.isfinite(point).all():
                return uid, dict(failure='invalid_author_position'), None
            obj['p'] = (point * [1., -1., 1.]).tolist()
        out, img = diagnose(k, row['category'], row['names'], cache)
        if out['ids'] != tuple(row['ids']):
            raise ValueError('entity drift')
        out['positions_y_up'] = [cache['objects'][i]['p'] for i in row['ids']]
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        return uid, out, buf.getvalue()

    traces = {}
    with ZipFile(dest/'layouts.zip', 'x') as images, ThreadPoolExecutor(4) as pool:
        for uid, result, png in pool.map(process, sorted(base)):
            traces[uid] = result
            if png:
                images.writestr(uid+'.png', png)
    digest = write(dest/'traces.json', traces)
    print(digest, Counter(r['failure'] for r in traces.values()))
    print(write(dest/'seal.json', dict(traces=digest, images=sha(dest/'layouts.zip'),
                                      scope=SCOPE_SHA, parent=seal['traces'])))


if __name__ == '__main__':
    reproject(Path(sys.argv[1]), Path(sys.argv[2]))
