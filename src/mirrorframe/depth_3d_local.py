"""Local Depth Pro inference for SymGuard. Estimate metric depth and box positions from RGB and pixel xyxy boxes."""
import os

import numpy as np
import torch


def project_box(depth, focal, box):
    """Return robust XYZ and Gaussian-equivalent IQR spread in metres (+Y up)."""
    height, width = depth.shape
    if not np.isfinite(focal) or focal <= 0:
        raise ValueError('expected positive focal length in pixels')
    x0, y0, x1, y1 = box
    left, right = max(0, int(np.ceil(x0))), min(width, int(np.ceil(x1)))
    top, bottom = max(0, int(np.ceil(y0))), min(height, int(np.ceil(y1)))
    if right <= left or bottom <= top:
        return None
    zz = depth[top:bottom, left:right]
    v, u = np.nonzero(np.isfinite(zz) & (zz > 0))
    if not len(u):
        return None
    z = zz[v, u]
    # Center-weighted histogram in log depth favors dense foreground layers.
    weights = np.exp(-8 * (((u+.5)/(right-left)-.5)**2 + ((v+.5)/(bottom-top)-.5)**2))
    logz = np.log(z)
    counts, edges = np.histogram(logz, bins=min(64, max(1, int(np.sqrt(len(z))))), weights=weights)
    peak = int(np.argmax(counts))
    keep = (logz >= edges[max(0, peak-1)]) & (logz <= edges[min(len(counts), peak+2)])
    z = z[keep]
    points = np.column_stack(((u[keep]+left-(width-1)/2)*z/focal,
                              ((height-1)/2-v[keep]-top)*z/focal, z))
    q1, median, q3 = np.percentile(points, [25, 50, 75], axis=0)
    sigma = (q3-q1)/1.3489795
    return dict(p=median.tolist(), sigma_p=sigma.tolist(), cov_p=np.diag(sigma**2).tolist(), n_inliers=len(z))


class Depth3DEstimator:
    def __init__(self, path=None, device='cpu'):
        if path is None:
            path = os.environ.get('SPATIALFRAME_DEPTH_PRO', '/root/nas/model/depth_pro')
        from transformers import AutoImageProcessor, DepthProForDepthEstimation
        self.processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)
        self.model = DepthProForDepthEstimation.from_pretrained(path, local_files_only=True).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, image, boxes):
        inputs = self.processor(images=image.convert('RGB'), return_tensors='pt').to(self.device)
        output = self.model(**inputs)
        result = self.processor.post_process_depth_estimation(output, target_sizes=[image.size[::-1]])[0]
        depth = result['predicted_depth'].float().cpu().numpy()
        focal = result['focal_length'].item()
        return dict(depth=depth, f_px=focal, objects=[project_box(depth, focal, b) for b in boxes])
