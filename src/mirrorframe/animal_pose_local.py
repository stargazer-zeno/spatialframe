"""Infer AP-10K heatmaps for R2 animal owner crops and return pixel-space landmarks.

AnimalPose consumes an official HRNet-W32 checkpoint and RGB PIL images. Model
outputs stay in original-image coordinates, with heatmap peaks as confidences.
"""
import numpy as np
import torch
from torch import nn
from torchvision.models.resnet import BasicBlock, Bottleneck
from PIL import Image

FLIP = (1, 0, 2, 3, 4, 8, 9, 10, 5, 6, 7, 14, 15, 16, 11, 12, 13)
LIMBS = dict(left_front=(5, 6, 7), right_front=(8, 9, 10),
             left_hind=(11, 12, 13), right_hind=(14, 15, 16))


def conv(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, 3, stride, padding=1, bias=False)


class Fusion(nn.Module):
    def __init__(self, channels, last):
        super().__init__()
        self.branches = nn.ModuleList(nn.Sequential(*(BasicBlock(c, c) for _ in range(4)))
                                      for c in channels)
        self.fuse_layers = nn.ModuleList()
        for i, cout in enumerate(channels[:1] if last else channels):
            row = nn.ModuleList()
            for j, cin in enumerate(channels):
                if i == j:
                    layer = nn.Identity()
                elif i < j:
                    layer = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False),
                                          nn.BatchNorm2d(cout), nn.Upsample(scale_factor=2**(j-i)))
                else:
                    steps = []
                    for k in range(i-j):
                        end = k == i-j-1
                        width = cout if end else cin
                        ops = [conv(cin, width, 2), nn.BatchNorm2d(width)]
                        if not end:
                            ops.append(nn.ReLU())
                        steps.append(nn.Sequential(*ops))
                    layer = nn.Sequential(*steps)
                row.append(layer)
            self.fuse_layers.append(row)

    def forward(self, xs):
        ys = [branch(x) for branch, x in zip(self.branches, xs)]
        return [torch.relu(sum(op(y) for op, y in zip(row, ys))) for row in self.fuse_layers]


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1, self.bn1 = conv(3, 64, 2), nn.BatchNorm2d(64)
        self.conv2, self.bn2 = conv(64, 64, 2), nn.BatchNorm2d(64)
        down = nn.Sequential(nn.Conv2d(64, 256, 1, bias=False), nn.BatchNorm2d(256))
        self.layer1 = nn.Sequential(Bottleneck(64, 64, downsample=down),
                                    *(Bottleneck(256, 64) for _ in range(3)))
        channels = [32, 64, 128, 256]
        self.transition1 = nn.ModuleList([nn.Sequential(conv(256, 32), nn.BatchNorm2d(32), nn.ReLU()),
            nn.Sequential(nn.Sequential(conv(256, 64, 2), nn.BatchNorm2d(64), nn.ReLU()))])
        for n in (3, 4):
            c = channels[n-1]
            ops = [nn.Identity() for _ in range(n-1)]
            ops.append(nn.Sequential(nn.Sequential(conv(c//2, c, 2), nn.BatchNorm2d(c), nn.ReLU())))
            setattr(self, f'transition{n-1}', nn.ModuleList(ops))
        for n, count in ((2, 1), (3, 4), (4, 3)):
            setattr(self, f'stage{n}', nn.Sequential(*(Fusion(channels[:n], n == 4 and i == count-1)
                                                      for i in range(count))))

    def forward(self, x):
        x = self.layer1(self.bn2(self.conv2(self.bn1(self.conv1(x)).relu())).relu())
        xs = [x]
        for n in (2, 3, 4):
            xs = [op(xs[min(i, len(xs)-1)]) for i, op in enumerate(getattr(self, f'transition{n-1}'))]
            xs = getattr(self, f'stage{n}')(xs)
        return xs[0]


class AnimalPose(nn.Module):
    def __init__(self, path, device):
        super().__init__()
        self.backbone = Backbone()
        self.keypoint_head = nn.Module()
        self.keypoint_head.final_layer = nn.Conv2d(32, 17, 1)
        state = torch.load(path, map_location='cpu', weights_only=True)['state_dict']
        self.load_state_dict(state, strict=True)
        self.eval().to(device)

    @torch.inference_mode()
    def landmarks(self, image, owner):
        x, y, r, b = owner
        side = 1.25 * max(r-x, b-y)
        left, top = (x+r-side)/2, (y+b-side)/2
        crop = image.transform((256, 256), Image.Transform.AFFINE,
            (side/256, 0, left, 0, side/256, top), Image.Resampling.BILINEAR)
        rgb = np.asarray(crop, dtype=np.float32)/255
        rgb = (rgb - np.float32([.485,.456,.406])) / np.float32([.229,.224,.225])
        t = torch.from_numpy(rgb).permute(2,0,1).to(next(self.parameters()).device)
        heat = self.keypoint_head.final_layer(self.backbone(torch.stack((t,t.flip([-1])))))
        flipped = heat[1,list(FLIP)].flip([-1])
        flipped[...,1:] = flipped[...,:-1].clone()
        maps = ((heat[0]+flipped)*.5).cpu().numpy()
        points = []
        for m in maps:
            iy, ix = np.unravel_index(m.argmax(), m.shape)
            dx = .25*np.sign(m[iy,ix+1]-m[iy,ix-1]) if 0 < ix < 63 else 0
            dy = .25*np.sign(m[iy+1,ix]-m[iy-1,ix]) if 0 < iy < 63 else 0
            points.append([left+(ix+dx)*side/64, top+(iy+dy)*side/64, float(m[iy,ix])])
        return points


def annotate_candidates(candidates, part, owners=()):
    """Associate DINO proposals with overlapping measured joints of the same owner."""
    from .geometry import iou
    from .tool_recovery_v5 import JOINTS
    for c in candidates:
        if c['origin']=='rtmw_joint_envelope':
            for name, indices in zip(('left','right'), JOINTS[part]):
                if set(c['joints']).issubset(indices):
                    c['anatomy'] = name
    poses = [c for c in candidates if c.get('anatomy')]
    for c in candidates:
        if c['origin']!='dino_part':
            continue
        hits = sorted(((iou(p['box'],c['box']),p) for p in poses if p['owner_index']==c['owner_index']),
                      key=lambda pair:-pair[0])
        if hits and hits[0][0]>=.3 and (len(hits)==1 or hits[0][0]-hits[1][0]>=.1):
            c.update(anatomy=hits[0][1]['anatomy'],joint_confidence=hits[0][1]['score'])

            continue
        if not owners:
            continue
        owner = owners[c['owner_index']]
        if owner.get('raw_pose'):
            from native_human_pose_policy import pose_features
            margin = float(pose_features(dict(raw_pose=owner['raw_pose'],
                observations=dict(target_box=c['box'])), part)[0])
            if np.isfinite(margin) and margin:
                c.update(anatomy='left' if margin > 0 else 'right', margin=abs(margin))
            continue
        points = owner.get('landmarks')
        if not points or part not in ('eye','ear','leg','foot','hand'):
            continue
        groups = {'left': (0,), 'right': (1,)} if part in ('eye','ear') else LIMBS
        box = np.asarray(c['box'])
        center = (box[:2]+box[2:])/2
        scale = max(1., np.linalg.norm(box[:2]-box[2:]))
        distances = []
        for label, joints in groups.items():
            indices = joints[-1:] if part in ('hand','foot') else joints
            visible = [points[j][:2] for j in indices if points[j][2] >= .2]
            if visible:
                distances.append((min(np.linalg.norm(center-p) for p in visible)/scale,label))
        if len(distances) == len(groups):
            distances.sort()
            margin = distances[1][0]-distances[0][0]
            if margin >= .1:
                c.update(anatomy=distances[0][1], margin=float(margin))
