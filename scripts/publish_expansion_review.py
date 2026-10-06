"""Publish a completed read-only result page through the existing review server.

Usage: python scripts/publish_expansion_review.py --out /tmp/spatialframe-online-review/results
Reads verified expansion results and their image references; writes a small HTML
page, links only its referenced images, and records a reproducible publication
manifest. No model inference, annotation edits, or whole-repository exposure.
"""
import argparse
import html
from pathlib import Path
import re

from mirrorframe.io import sha256, write_json


def publish(output):
    source=Path('artifacts/expansion_eval_v1/results/review.html')
    if not Path('artifacts/expansion_eval_v1/results_verification.json').is_file():
        raise ValueError('result verification required before publication')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    (output/'images').mkdir()
    roots=[Path('data/mirrorqa_dedup_v1/images').resolve(),Path('artifacts/tool_views/expansion_eval_v1').resolve()]
    document=source.read_text();references={}
    for reference in set(re.findall(r'<img[^>]+src="([^"]+)"',document)):
        image=(source.parent/html.unescape(reference)).resolve()
        if not image.is_file() or not any(image.is_relative_to(root) for root in roots):
            raise ValueError('unexpected image reference')
        digest=sha256(image);name=digest[:16]+image.suffix
        target=output/'images'/name
        if not target.exists():target.symlink_to(image)
        references[reference]=dict(source=str(image),sha256=digest,published='images/'+name)
        document=document.replace('src="'+reference+'"','src="images/'+name+'"')
    (output/'index.html').write_text(document)
    manifest=dict(source=str(source),source_sha256=sha256(source),output=str(output/'index.html'),
        html_sha256=sha256(output/'index.html'),generator_sha256=sha256(__file__),references=references,
        read_only=True,images_loaded_on_demand=True,url='http://127.0.0.1:8766/results/index.html',
        access='Forward server port8766 through the existing SSH connection; client port may differ.')
    write_json('artifacts/expansion_eval_v1/online_review.json',manifest)
    return manifest['url']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default='/tmp/spatialframe-online-review/results')
    print(publish(parser.parse_args().out))
