"""CPU adapter for the published SymPL projection, abstraction and rendering.

Called by v4_s3_replay with a verified source directory and fixed observations.
No learned parser, learned image reader, or detector is executed here. Read
the partition under each dot and compare with a continuous geometric decision.
"""
import ast
import hashlib
import io
import math
from types import SimpleNamespace
import zipfile

import numpy as np
from PIL import Image, ImageDraw
import torch

from v4_s3_assets import SOURCES
from v4_s3_population import checked


# Select upstream Python bodies without loading optional GUI/CUDA extensions.
# Every executable byte is from one of the two pinned source archives.
KERNELS = {
    'pytorch3d': {
        'common/datatypes': 'make_device',
        'renderer/utils': 'format_tensor convert_to_tensors_and_broadcast',
        'renderer/cameras': 'camera_position_from_spherical_angles look_at_rotation look_at_view_transform',
    },
    'SymPL': {
        'utils': 'sympl_stage vec_S_to_T _line_rect_intersections _fill_halfplane move_along_direction_T',
        'vision_modules/vision_utils': 'transform_src_to_tgt calc_Rt transform_tgt_to_top',
        'vision_modules/orientation': 'OrientationModule',
        'projection': 'top_view_position do_perspective_change calculate_2d_coordinates do_projection_2d',
        'abstraction': 'do_abstraction',
        'bipartition': 'get_bipartition_parameter do_bipartition',
        'localization': 'render_final_image do_localization',
    }
}


def load_kernels(root):
    namespace = dict(torch=torch, F=torch.nn.functional, math=math, Image=Image,
                     ImageDraw=ImageDraw, np=np, __name__='pinned_sympl_cpu')
    for repo, files in KERNELS.items():
        _, rev, sha = SOURCES[repo]
        raw = checked(root/'repos'/(repo+'.zip'), sha)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            for module, names in files.items():
                path = f'{repo}-{rev}/{repo.lower()}/{module}.py'
                tree = ast.parse('from __future__ import annotations\n'+archive.read(path).decode())
                selected = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                            and n.name in names.split()]
                if len(selected) != len(names.split()):
                    raise ValueError(f'incomplete upstream kernel: {path}')
                tree.body = [tree.body[0], *selected]
                exec(compile(tree, path, 'exec'), namespace)
    k = SimpleNamespace(**namespace)
    # The orientation conversion only uses the input angles and math functions.
    k.orientation = object.__new__(k.OrientationModule)
    return k


def analytic(category, points, direction):
    """Use the same forward and right vectors, with no rounding or rendering."""
    right = np.cross(direction, [0., -1., 0.])
    right /= np.linalg.norm(right)
    delta = np.subtract(points[1:], points[0])
    x, z = delta @ right, delta @ direction
    if category == 'left_right':
        margin = -x[0]
    elif category == 'visibility':
        margin = z[0]
    elif category == 'facing':
        radius = np.hypot(x, z)
        if min(radius) < 1e-10:
            return None
        cosines = z / radius
        margin = cosines[0] - cosines[1]
    else:
        raise ValueError(category)
    return int(margin < 0) if abs(margin) > 1e-10 else None


def decode(category, inside):
    if category == 'facing':
        return inside.index(True) if len(inside) == 2 and sum(inside) == 1 else None
    if category not in ('left_right', 'visibility') or len(inside) != 1:
        raise ValueError('layout arity')
    return int(not inside[0])


def render(k, category, observations, focal):
    """Return traces and the actual rendered PIL image. Entity 0 is the viewer."""
    if len(observations) != (3 if category == 'facing' else 2):
        raise ValueError('object count')
    points = np.asarray([o['p'] for o in observations]) * [1., -1., 1.]
    az, polar = (observations[0]['oa'][a+'_deg'] for a in ('azimuth', 'polar'))
    direction = k.orientation.orientation_to_front_direction(az, polar)
    if not np.isfinite(points).all() or np.hypot(direction[0], direction[2]) < 1e-10:
        raise ValueError('degenerate scene')
    # do_projection_2d treats a matrix as centered on the 512x512 canvas.
    camera = dict(position=np.zeros(3), orientation=np.array([0, 0, 1]),
                  intrinsic=np.diag([focal, focal, 1.]))
    scene = dict(camera=camera, viewer=dict(position=points[0], orientation=direction))
    scene.update({f't{i}': dict(position=p, orientation=None)
                  for i, p in enumerate(points[1:])})
    scene['top_view'] = k.top_view_position(scene, 'viewer')
    top = k.do_perspective_change('cpu', scene, 'viewer')
    project = k.do_projection_2d(dict(camera=scene, top_view=top), 'viewer', category)
    u, v, meta, _, rgb, names, palette, _, valid = k.do_abstraction(*project)
    if not valid or names != [f't{i}' for i in range(len(points)-1)]:
        raise ValueError('lost entity')
    specs, u, v = k.do_bipartition(u, v, rgb, meta, category, palette['ref'])
    img = k.do_localization(u, v, rgb, specs)
    bg = k.render_final_image(u[:0], v[:0], rgb[:0], specs)
    positions = [(int(round(x)), int(round(y))) for x, y in zip(u, v)]
    visible = all(0 <= x < img.width and 0 <= y < img.height and
                  img.getpixel((x, y)) == tuple(color)
                  for (x, y), color in zip(positions, rgb))
    inside = [bg.getpixel(p) == (255, 255, 0) for p in positions] if visible else []
    result = dict(continuous=analytic(category, points, direction),
                  partition=decode(category, inside) if visible else None,
                  dots=positions, yellow=inside, category=category,
                  rgb_sha256=hashlib.sha256(img.tobytes()).hexdigest())
    return result, img
