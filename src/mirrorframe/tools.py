import math
import time
from pathlib import Path

from PIL import Image, ImageDraw

from .geometry import box_valid
from .io import sha256, write_json


class VisualTools:
    """Real local tools; the optional locator must return predictions, never gold."""
    def __init__(self, image_path, output, locator=None):
        self.image_path = Path(image_path)
        self.image = Image.open(image_path).convert("RGB")
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.locator = locator
        self.used = set()
        self.observations = []

    def execute(self, action, arguments):
        if action not in {"crop_view", "locate_parts", "render_frame"}:
            raise ValueError("unknown tool")
        if action in self.used:
            raise ValueError("tool budget exhausted")
        self.used.add(action)  # Failed attempts also consume budget.
        started = time.perf_counter()
        observation = {"observation_id": f"obs_{len(self.observations)+1}", "tool": action,
            "arguments": arguments, "status": "ok", "image_sha256": sha256(self.image_path)}
        try:
            observation.update(getattr(self, action)(**arguments))
        except (ValueError, TypeError, RuntimeError) as exc:
            observation.update(status="error", error=str(exc))
        observation["elapsed_seconds"] = time.perf_counter() - started
        self.observations.append(observation)
        write_json(self.output / (observation["observation_id"] + ".json"), observation)
        return observation

    def crop_view(self, box, context=0.25):
        w, h = self.image.size
        if not box_valid(box, w, h) or not isinstance(context, (int, float)) or not 0 <= context <= 2:
            raise ValueError("invalid crop box/context")
        x1,y1,x2,y2 = box
        dx,dy = (x2-x1)*context, (y2-y1)*context
        crop = [max(0,math.floor(x1-dx)), max(0,math.floor(y1-dy)), min(w,math.ceil(x2+dx)), min(h,math.ceil(y2+dy))]
        path = self.output / "crop.png"
        self.image.crop(crop).save(path)
        return {"view_path": str(path.resolve()), "crop_box_original": crop,
            "local_to_original": [[1,0,crop[0]],[0,1,crop[1]],[0,0,1]],
            "view_sha256": sha256(path), "coordinate_space": "original_pixels"}

    def locate_parts(self, owner_box=None):
        if owner_box is not None and not box_valid(owner_box, *self.image.size):
            raise ValueError("invalid owner_box")
        if self.locator is None:
            raise RuntimeError("locator_unavailable: no calibrated prediction backend configured")
        result = self.locator(self.image.copy(), owner_box)
        if not isinstance(result, dict) or not result.get("model_id") or "keypoints" not in result:
            raise ValueError("locator must return model_id and keypoints")
        return {"prediction": result, "coordinate_space": "original_pixels", "is_gold": False}

    def render_frame(self, observation_ids):
        if not isinstance(observation_ids, list) or not observation_ids:
            raise ValueError("existing observation IDs required")
        known = {x["observation_id"]: x for x in self.observations if x["status"] == "ok"}
        if any(x not in known for x in observation_ids):
            raise ValueError("cannot render nonexistent/failed observations")
        image = self.image.copy()
        draw = ImageDraw.Draw(image)
        for oid in observation_ids:
            obs = known[oid]
            if "crop_box_original" in obs:
                draw.rectangle(obs["crop_box_original"], outline="yellow", width=3)
            for name, point in obs.get("prediction", {}).get("keypoints", {}).items():
                if point is not None:
                    x,y = point[:2]
                    draw.ellipse((x-3,y-3,x+3,y+3), fill="cyan")
                    draw.text((x+4,y), name, fill="cyan")
        path = self.output / "overlay.png"
        image.save(path)
        return {"view_path": str(path.resolve()), "view_sha256": sha256(path),
            "derived_from": observation_ids, "new_evidence": False}

