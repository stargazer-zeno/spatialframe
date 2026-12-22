"""Render or update a blind observer-swap development review packet.

Usage: AV2_RUN SCORED_RUN REPORT NEW_OUTPUT [HUMAN_EXPORT ...]. Link only
verified dev inputs inside a temporary workspace for the existing AV2
review tool. Real reviewer exports must be provided in chronological order.
Images © 2021 Argo AI, LLC, CC BY-NC-SA 4.0, marked and JPEG-compressed.
"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from v4_av2_review import page
from v4_s3_population import checked
from v4_s3i_observe import PUBLIC,PLAN


def render(av,run,report,dest,*responses):
    audit=json.loads((report/'audit.json').read_bytes())
    if audit['protocol']!=PLAN or audit['evidence_verified'] is not False:
        raise ValueError('unexpected batch')
    source=run/'cohort'
    manifest=json.loads(checked(source/'manifest.json',audit['review_manifest']))
    dev=json.loads(checked(Path('reports/v4_av2_pilot/predictions.json'),PUBLIC))
    allowed={row['image_sha256'] for row in json.loads(checked(av/'cohort/dev.public.json',dev['input']))}
    with TemporaryDirectory() as tmp:
        cohort=Path(tmp)/'cohort'
        marked=cohort/'marked'
        marked.mkdir(parents=True)
        (cohort/'manifest.json').symlink_to((source/'manifest.json').resolve())
        for name in ('dev.public.json','dev.review.json','dev.private.json'):
            if name=='dev.private.json' and not responses:
                continue
            checked(source/name,manifest['files'][name])
            (cohort/name).symlink_to((source/name).resolve())
        for row in json.loads((cohort/'dev.public.json').read_bytes()):
            key=row['image_sha256']
            if key not in allowed:
                raise ValueError('outside dev')
            target=marked/(key+'.png')
            if not target.exists():
                target.symlink_to((av/'cohort/marked'/target.name).resolve())
        page(Path(tmp),'dev',dest,*responses)
    view=dest/'dev.html'
    if view.exists():
        html=view.read_text().replace("a.download='av2-'+data.split","a.download='av2-swaps-'+data.split")
        html=html.replace('SpatialFrame AV2 ·','SpatialFrame AV2 · 观察车替换 ·')
        view.write_text(html)
    print('pending',len(json.loads((dest/'status.json').read_bytes())['pending']))


if __name__=='__main__':
    render(*map(Path,sys.argv[1:]))
