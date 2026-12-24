"""Offline SymPL runtime used by v4_s3b_run. Load pinned upstream Python code
and local weights, retaining the original six-stage controller and inference
functions. CPU float32 is for an integration check only. No labels or caches
of previous answers enter this module.
"""
import ast
import bisect
from contextlib import contextmanager
from functools import partial
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
import yaml

from v4_s3_assets import SOURCES, WEIGHTS, sha
from v4_s3_layout import load_kernels
from v4_s3_population import checked
from v4_s3_reproject import unprojector
from v4_s3_visual import MODEL, SNAPSHOT, upstream

DINO = Path(os.environ.get('SPATIALFRAME_DINOV2', '/root/nas/model/orient_anything/dinov2-large'))
DINO_PIN = '42dea827871ec35b587dfe245f7d4e815f713199cf217491f9f4a6279f53ce61'
BERT_REV = '86b5e0934494bd15c9632b12f734a8a67f723594'
BERT = {
    'config.json': '7160e1553ad2ca51d8c1cb066be533db31826e12d173824c1bb0cb1a4f187d20',
    'tokenizer_config.json': 'a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10',
    'tokenizer.json': 'ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98',
    'vocab.txt': '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3',
}


def validate(root):
    for path, pin in [(MODEL, SNAPSHOT), (DINO, DINO_PIN)]:
        manifest = json.loads(checked(path/'symguard_snapshot.json', pin))
        for name, digest in manifest['files'].items():
            if not name.startswith('.') and not name.endswith('.md') and sha(path/name) != digest:
                raise ValueError('snapshot drift: '+name)
    for name, (_, digest) in WEIGHTS.items():
        if sha(root/name) != digest:
            raise ValueError('checkpoint drift: '+name)
    for name, digest in BERT.items():
        checked(root/'bert'/name, digest)


def archive(root, repo):
    _, _, digest = SOURCES[repo]
    return ZipFile(io.BytesIO(checked(root/'repos'/(repo+'.zip'), digest)))


@contextmanager
def sources(root):
    """Unpack verified Python sources into a process-private temporary path."""
    with tempfile.TemporaryDirectory(prefix='sympl-') as tmp:
        dirs = []
        for repo, sub in [('GroundingDINO', ''), ('Orient-Anything', ''), ('ml-depth-pro', 'src')]:
            rev = SOURCES[repo][1]
            with archive(root, repo) as z:
                for name in z.namelist():
                    if not name.endswith('.py'):
                        continue
                    rel = Path(name).relative_to(repo+'-'+rev)
                    if '..' in rel.parts:
                        raise ValueError(name)
                    dest = Path(tmp)/repo/rel
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    dest.write_bytes(z.read(name))
            dirs.append(str(Path(tmp)/repo/sub))
        sys.path[:0] = dirs
        try:
            yield Path(tmp)
        finally:
            for directory in dirs:
                sys.path.remove(directory)


def definitions(source, filename, names, env):
    tree = ast.parse('from __future__ import annotations\n'+source)
    selected = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                and n.name in names.split()]
    if len(selected) != len(names.split()):
        raise ValueError('missing definition: '+filename)
    tree.body = [tree.body[0], *selected]
    exec(compile(tree, filename, 'exec'), env)


def controller(root):
    """Load intact author bodies without importing unused rendering or SAM modules."""
    import matplotlib.pyplot as plt
    import groundingdino.datasets.transforms as gt
    import depth_pro
    from box import Box
    k = load_kernels(root)
    env = dict(vars(k), io=io, re=re, os=os, plt=plt, GT=gt, depth_pro=depth_pro)
    # Keep only the depth methods used at inference. The bbox method comes
    # from the same source via the tested Open3D adapter.
    prefix = 'SymPL-'+SOURCES['SymPL'][1]+'/sympl/'
    with archive(root, 'SymPL') as z:
        config = Box(yaml.safe_load(z.read(prefix+'configs/qwenvl2_5_7b_instruct.yaml')))
        for module, names in [
            ('utils', 'add_message adjust_depth_scale_inplace symbolic_layout_prompting'),
            ('vision_modules/vision_utils', 'cxcywh_to_xyxy sort_by_scores visualize_crops'),
            ('vision_modules/detection', 'DetectionModule'),
            ('prompt_extraction', 'get_objects_of_interest get_reference_viewer select_category_from_question'),
            ('projection', 'estimate_scene_geometry'),
            ('sympl_pipeline', 'SymPL'),
        ]:
            path = prefix+module+'.py'
            text = z.read(path).decode()
            if module == 'vision_modules/detection':
                # Upstream 384c75d has an unmatched triple quote after the
                # first prompt. Only remove that token. The next prompt wins.
                lines = text.splitlines(keepends=True)
                if lines[366].strip() != "'"*3 or 'prompt_refinement = ' not in lines[369]:
                    raise ValueError('unexpected detection source')
                lines[366] = '\n'
                text = ''.join(lines)
            definitions(text, path, names, env)
        depth_path = prefix+'vision_modules/depth.py'
        tree = ast.parse('from __future__ import annotations\n'+z.read(depth_path).decode())
        cls, = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'DepthModule']
        cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef)
                    and n.name in ('depth_process_image', 'run_depth_intrinsic_estimation')]
        tree.body = [tree.body[0], cls]
        exec(compile(tree, depth_path, 'exec'), env)
    env['DepthModule'].unproject_to_3D_from_bbox = unprojector(root)
    obj = object.__new__(env['SymPL'])
    obj.config = config
    obj.prompt_parser = upstream(root, 'prompts').PromptParser(config)
    return obj, env


def detector(root, tmp, device, config, env):
    from groundingdino.models import build_model
    from groundingdino.util import get_tokenlizer
    from groundingdino.util.misc import clean_state_dict
    from groundingdino.util.slconfig import SLConfig
    from groundingdino.util.utils import get_phrases_from_posmap
    from transformers import BertConfig, BertModel, AutoTokenizer
    from unittest.mock import patch
    folder = tmp/'GroundingDINO/groundingdino'
    args = SLConfig.fromfile(str(folder/'config/GroundingDINO_SwinT_OGC.py'))
    args.device = device
    # The release already contains the complete BERT encoder. Never accept a
    # missing model parameter after initializing it from the local BERT config.
    tokenizer = AutoTokenizer.from_pretrained(root/'bert', local_files_only=True)
    bert = BertModel(BertConfig.from_pretrained(root/'bert', local_files_only=True))
    with patch.object(get_tokenlizer, 'get_tokenlizer', return_value=tokenizer), \
            patch.object(get_tokenlizer, 'get_pretrained_language_model', return_value=bert):
        model = build_model(args)
    weights = torch.load(root/'groundingdino_swint_ogc.pth', map_location='cpu', weights_only=True)
    missing, extra = model.load_state_dict(clean_state_dict(weights['model']), strict=False)
    if missing or set(extra) - {'bert.embeddings.position_ids', 'label_enc.weight'}:
        raise ValueError((missing, extra))
    if device.startswith('cuda'):
        # This archive has no compiled ops. Use the repository's PyTorch kernel
        # also on GPU, with the same samples, offsets and attention weights.
        import groundingdino.models.GroundingDINO.ms_deform_attn as attention
        def apply(value, shapes, starts, locations, weights, step):
            return attention.multi_scale_deformable_attn_pytorch(value, shapes, locations, weights)
        attention.MultiScaleDeformableAttnFunction.apply = staticmethod(apply)
    ns = dict(torch=torch, bisect=bisect, get_phrases_from_posmap=get_phrases_from_posmap)
    source = folder/'util/inference.py'
    definitions(source.read_text(), str(source), 'preprocess_caption predict', ns)
    env['predict'] = partial(ns['predict'], device=device)
    obj = object.__new__(env['DetectionModule'])
    obj.device, obj.config = device, config
    obj.num_candidates = config.detection.num_candidates
    obj.box_threshold = config.detection.box_threshold
    obj.text_threshold = config.detection.text_threshold
    obj.detection_model = model.eval().to(device)
    # Disable unconditional writes to filenames derived from generated text.
    refine = obj.run_detection_refinement
    def no_files(*args, **kwargs):
        kwargs['trace_save_dir'] = None
        return refine(*args, **kwargs)
    obj.run_detection_refinement = no_files
    return obj


def depth_model(root, device, env):
    import depth_pro
    from depth_pro.depth_pro import DepthProConfig
    preset = 'dinov2l16_384'
    config = DepthProConfig(patch_encoder_preset=preset, image_encoder_preset=preset,
                            checkpoint_uri=str(root/'depth_pro.pt'), decoder_features=256,
                            use_fov_head=True, fov_encoder_preset=preset)
    obj = object.__new__(env['DepthModule'])
    obj.depth_model, obj.depth_transform = depth_pro.create_model_and_transforms(
        config=config, device=torch.device(device),
        precision=torch.float32 if device == 'cpu' else torch.float16)
    obj.depth_model.eval()
    return obj


def orientation(root, device, env):
    import vision_tower
    from transformers import AutoImageProcessor
    vision_tower.DINO_LARGE = str(DINO)
    obj = env['orientation']
    obj.device = device
    model = vision_tower.DINOv2_MLP(dino_mode='large', in_dim=1024, out_dim=722,
                                   evaluate=True, mask_dino=False, frozen_back=False).eval()
    model.load_state_dict(torch.load(root/'dino_weight.pt', map_location='cpu', weights_only=True))
    obj.orientation_model = model.to(device)
    obj.orientation_processor = AutoImageProcessor.from_pretrained(DINO, local_files_only=True)
    return obj


def qwen(root, device):
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    factory = upstream(root, 'vlms/vlm_qwenvl2_5').ModelQwenVL2_5
    if device != 'cpu':
        return factory(SimpleNamespace(pretrained_model=str(MODEL)), device)
    obj = object.__new__(factory)
    torch.nn.Module.__init__(obj)
    obj.device = device
    obj.vlm_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL, torch_dtype=torch.float32, device_map='cpu', local_files_only=True)
    obj.processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    return obj


def build(root, tmp, device):
    pipeline, env = controller(root)
    pipeline.device_vlm = pipeline.device_vision = device
    print('loading GroundingDINO', flush=True)
    pipeline.detection_module = detector(root, tmp, device, pipeline.config, env)
    print('loading Depth Pro', flush=True)
    pipeline.depth_module = depth_model(root, device, env)
    print('loading Orient Anything', flush=True)
    pipeline.orientation_module = orientation(root, device, env)
    print('loading Qwen2.5-VL', flush=True)
    pipeline.vlm_model = qwen(root, device)
    return pipeline, env
