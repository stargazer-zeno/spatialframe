"""Local 902-bin Orient Anything inference and torso fusion for SymGuard crops. Circular outputs are radians."""
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn


def circular_stats(prob):
    """First circular moment and moment-matched von Mises concentration."""
    prob = np.asarray(prob, dtype=float)
    if prob.shape != (360,) or not np.isfinite(prob).all() or np.min(prob) < 0 or prob.sum() <= 0:
        raise ValueError('expected 360 finite nonnegative azimuth weights')
    moment = np.dot(prob/prob.sum(), np.exp(1j*np.deg2rad(np.arange(360))))
    r = min(abs(moment), 1.)
    if r < 1e-12:
        return dict(mu_oa=None, kappa_oa=0., sigma_theta_oa=float('inf'))
    if r < .53:
        k = 2*r + r**3 + 5*r**5/6
    elif r < .85:
        k = -.4 + 1.39*r + .43/(1-r)
    else:
        k = 1/max(1e-15, r*(1-r)*(3-r))
    return dict(mu_oa=float(np.angle(moment) % (2*np.pi)), kappa_oa=float(k),
                sigma_theta_oa=float(np.sqrt(-2*np.log(r))))


class Orient3DEstimator:
    def __init__(self, path=None, device='cpu', *, backbone=None):
        if path is None:
            path = os.environ.get('SPATIALFRAME_ORIENT', '/root/nas/model/orient_anything')
            if backbone is None:
                backbone = os.environ.get('SPATIALFRAME_DINOV2')
        from transformers import AutoImageProcessor, Dinov2Config, Dinov2Model
        backbone = Path(backbone) if backbone is not None else Path(path)/'dinov2-large'
        self.processor = AutoImageProcessor.from_pretrained(backbone, local_files_only=True)
        self.model = nn.Module()
        self.model.dinov2 = Dinov2Model(Dinov2Config.from_pretrained(backbone, local_files_only=True))
        head = nn.Module()
        head.net1 = nn.Sequential(nn.Linear(1024, 902), nn.BatchNorm1d(902), nn.ReLU(inplace=True))
        head.net2 = nn.Sequential(nn.Linear(902, 902), nn.BatchNorm1d(902))
        self.model.down_sampler = head
        state = torch.load(Path(path)/'ronormsigma1/dino_weight.pt', map_location='cpu', weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, image):
        inputs = self.processor(images=image.convert('RGB'), return_tensors='pt').to(self.device)
        cls = self.model.dinov2(**inputs).last_hidden_state[:, 0]
        head = self.model.down_sampler
        out = head.net2(head.net1(cls))[0].float().cpu()
        prob = out[:360].softmax(0).numpy()
        return dict(p_oa=prob.tolist(), azimuth_deg=int(prob.argmax()),
                    polar_deg=int(out[360:540].argmax())-90, rotation_deg=int(out[540:900].argmax())-180,
                    confidence=float(out[900:].softmax(0)[0]), **circular_stats(prob))


def fuse_pose_orientation(oa_out, pose_keypoints, category, sigma_z=None):
    """Use named shoulder/hip entries with camera x,z (metres) and score in [0,1].

    OA zero faces the camera, +90 points image-left. A frontal subject's
    anatomical left appears on image-right. Score-weighted unit vectors allow
    conflicting shoulder/hip cues to cancel. Concentration scale is heuristic.
    """
    vector = oa_out['kappa_oa'] * np.exp(1j*(oa_out['mu_oa'] or 0))
    if sigma_z is not None and (not np.isfinite(sigma_z) or sigma_z < 0):
        raise ValueError('sigma_z must be a nonnegative finite distance')
    cues = []
    hemispheres = []
    if category in ('human', 'animal') and pose_keypoints:
        for joint in ('shoulder', 'hip'):
            left = pose_keypoints.get('left_'+joint, {})
            right = pose_keypoints.get('right_'+joint, {})
            if not all(all(k in p for k in ('x','z','score')) for p in (left,right)):
                continue
            dx = left['x'] - right['x']
            dz = right['z'] - left['z']
            span2 = dx*dx + dz*dz
            if not np.isfinite(span2) or span2 < 1e-12:
                continue
            noise = sigma_z if sigma_z is not None else .015 * (left['z'] + right['z'])
            w_z = span2 / (span2 + 4*noise**2)
            delta = complex(dx, w_z*dz)
            score = min(left['score'],right['score'])
            if np.isfinite(delta) and abs(delta)>1e-6 and np.isfinite(score) and .3 <= score <= 1:
                # Attenuate unreliable pairs before normalizing their direction.
                cues.append(2*score**2*delta/abs(delta))
                if score >= .75 and abs(dx) >= .08:
                    hemispheres.append(np.sign(dx))
    if not cues:
        return dict(mu_fuse=oa_out['mu_oa'], kappa_fuse=oa_out['kappa_oa'],
                    sigma_theta=oa_out['sigma_theta_oa'], pose_joints=0)
    if hemispheres and len(set(hemispheres)) == 1 and vector.real * hemispheres[0] < 0:
        # A well-resolved anatomical ordering disambiguates OA's antipodal mode.
        vector = -vector
    vector += sum(cues)
    k = float(abs(vector))
    if k <= 1e-12:
        return dict(mu_fuse=None, kappa_fuse=0., sigma_theta=float('inf'), pose_joints=len(cues))
    return dict(mu_fuse=float(np.angle(vector) % (2*np.pi)), kappa_fuse=k,
                sigma_theta=float(k**-.5), pose_joints=len(cues))
