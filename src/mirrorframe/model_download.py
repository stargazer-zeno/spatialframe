"""Download a pinned official model snapshot, recording resumable provenance.

Usage: called by scripts/download_model.py (see --help); no model/GPU is loaded.
Input: Hub repository (default Qwen3.5-4B), revision and output directory. Output: snapshot and local manifest.
"""
import json
from pathlib import Path

from .io import sha256
from .model_paths import DEFAULT_MODEL_DIR

REPO_ID = 'Qwen/Qwen3.5-4B'
MARKER = '.spatialframe-download.json'


def _save(path, state):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def download_model(out=DEFAULT_MODEL_DIR, revision=None, api=None, downloader=None, repo_id=REPO_ID):
    """Pin once before downloading; reruns retain that commit and reuse Hub cache."""
    root = Path(out).expanduser()
    marker = root / MARKER
    if marker.exists():
        state = json.loads(marker.read_text())
        if state['repo_id'] != repo_id:
            raise ValueError('output belongs to another model; use a new directory')
        if revision and revision not in (state['requested_revision'], state['resolved_revision']):
            raise ValueError('revision differs from recorded snapshot; use a new directory')
    else:
        if root.exists() and any(root.iterdir()):
            raise ValueError('nonempty unmanaged directory; choose a new download directory')
        if api is None:
            from huggingface_hub import HfApi
            api = HfApi()
        info = api.model_info(repo_id, revision=revision or 'main')
        expected = [f.rfilename for f in info.siblings]
        if not info.sha or not expected:
            raise ValueError('Hub returned no immutable revision or file list')
        if any(Path(name).is_absolute() or '..' in Path(name).parts for name in expected):
            raise ValueError('unsafe snapshot filename')
        root.mkdir(parents=True, exist_ok=True)
        state = {'repo_id': repo_id, 'requested_revision': revision or 'main',
                 'resolved_revision': info.sha, 'expected_files': expected, 'status': 'pending', 'files': []}
        _save(marker, state)
    if state['status'] == 'complete' and state['files'] and all(
            (root / f['name']).is_file() and (root / f['name']).stat().st_size == f['bytes'] for f in state['files']):
        return state
    state.update(status='downloading', files=[])
    state.pop('error', None)
    _save(marker, state)
    try:
        if downloader is None:
            from huggingface_hub import snapshot_download
            downloader = snapshot_download
        downloader(repo_id=repo_id, revision=state['resolved_revision'], local_dir=str(root))
        files = []
        for name in state['expected_files']:
            p = root / name
            if not p.is_file():
                raise ValueError('incomplete snapshot: ' + name)
            files.append({'name': name, 'bytes': p.stat().st_size, 'sha256': sha256(p)})
        names = {f['name'] for f in files}
        if not {'config.json', 'tokenizer_config.json', 'preprocessor_config.json'} <= names or not any(
                n.endswith('.safetensors') for n in names):
            raise ValueError('snapshot lacks model/processor/tokenizer files')
        state.update(status='complete', files=files)
        _save(marker, state)
    except Exception as exc:
        state.update(status='failed', error=str(exc))
        _save(marker, state)
        raise
    return state
