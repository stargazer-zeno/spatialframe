"""Prepare the pinned local BERT tokenizer for GroundingDINO.

Usage: ROOT [--fetch]. Read local tokenizer/config or retrieve the four missing
files from a fixed upstream commit and validate hashes before publication.
Encoder weights are already in the detector checkpoint. No BERT weights needed.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess

from v4_s3_population import checked
from v4_s3b_runtime import BERT, BERT_REV


def prepare(root, fetch):
    for name, digest in BERT.items():
        file = root/'bert'/name
        if not file.exists() and fetch:
            url = 'https://huggingface.co/google-bert/bert-base-uncased/resolve/'+BERT_REV+'/'+name
            data = subprocess.check_output(['curl', '--retry', '3', '--max-time', '40', '-fsSL', url])
            if sha256(data).hexdigest() != digest:
                raise ValueError('unexpected upstream file: '+name)
            file.parent.mkdir(exist_ok=True, parents=True)
            with file.open('xb') as f:
                f.write(data)
        checked(file, digest)
        print(name, digest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--fetch', action='store_true')
    args = parser.parse_args()
    prepare(args.root, args.fetch)
