"""Snapshot inference/training source, dependencies and model metadata.

Called by experiment runners via snapshot(output, model_path). Inputs: local
source, installed environment and weights; outputs: copied source and provenance
dictionary. Weight content hashes are supplied separately by download manifests.
"""
import importlib.metadata
import os
import platform
import shutil
import time
from pathlib import Path

from .io import sha256


def snapshot(output, model_path):
    source = Path(__file__).parent
    shutil.copytree(source, Path(output) / "source_snapshot", ignore=shutil.ignore_patterns("__pycache__"))
    package_versions = {}
    for name in ("torch", "torchvision", "transformers", "Pillow", "peft", "accelerate",
                 "huggingface-hub", "tokenizers", "safetensors", "qwen-vl-utils"):
        try: package_versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: package_versions[name] = None
    model_path = Path(model_path)
    artifacts = {}
    for name in ("config.json", "generation_config.json", "model.safetensors.index.json", "preprocessor_config.json", "tokenizer_config.json"):
        file = model_path / name
        if file.exists(): artifacts[name] = sha256(file)
    return {"python": platform.python_version(), "packages": package_versions,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "model_metadata_sha256": artifacts,
        "weight_files": [{"name": p.name, "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in sorted(model_path.glob("*.safetensors"))],
        "source_sha256": {p.name: sha256(p) for p in sorted(source.glob("*.py"))},
        "weight_content_sha256_recorded": False}
