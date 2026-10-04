"""Download Qwen3.5-4B without loading it or using a GPU.

Usage: python scripts/download_model.py [--revision COMMIT] [--out DIRECTORY]
Install the project first. Writes weights and a pinned provenance manifest into
an ignored model directory. Repeating the same command resumes the pinned download.
"""
import argparse
import json
from mirrorframe.model_download import download_model
from mirrorframe.model_paths import resolve_model_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', help='Hub revision; first invocation defaults to main and records its commit')
    parser.add_argument('--out', help='Model collection or Qwen3.5-4B directory; defaults to environment or project cache')
    args = parser.parse_args()
    output = resolve_model_path(args.out)
    # Preserve managed flat downloads; new collections receive a named child.
    if output.name != 'Qwen3.5-4B' and not (output / '.spatialframe-download.json').exists():
        output = output / 'Qwen3.5-4B'
    state = download_model(output, args.revision)
    print(json.dumps({k: state[k] for k in ('repo_id', 'resolved_revision', 'status')}, indent=2))


if __name__ == '__main__':
    main()
