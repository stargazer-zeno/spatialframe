"""Resolve portable model locations for inference, training and readiness.

Usage: resolve_model_path(explicit_path); precedence is CLI, environment, default.
Input: optional path / SPATIALFRAME_MODEL_DIR. Output: expanded filesystem Path.
"""
import os
from pathlib import Path

DEFAULT_MODEL_DIR = Path('artifacts/model_cache/Qwen3.5-4B')


def resolve_model_path(explicit=None):
    path = Path(explicit or os.environ.get('SPATIALFRAME_MODEL_DIR') or DEFAULT_MODEL_DIR).expanduser()
    # A model collection may contain other projects; never reinterpret a model.
    if not (path / 'config.json').exists() and (path / 'Qwen3.5-4B').is_dir():
        return path / 'Qwen3.5-4B'
    return path


def model_files_present(path):
    """Cheap presence screen; managed downloads must have completed successfully."""
    import json
    path = Path(path)
    marker = path / '.spatialframe-download.json'
    if marker.exists():
        try:
            state = json.loads(marker.read_text())
            if state['status'] != 'complete' or not state['files']:
                return False
            if any(not (path / f['name']).is_file() or (path / f['name']).stat().st_size != f['bytes']
                   for f in state['files']):
                return False
        except (OSError, ValueError, KeyError, TypeError):
            return False
    return (path / 'config.json').is_file() and bool(list(path.glob('*.safetensors')))
