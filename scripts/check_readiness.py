"""Report stage prerequisites; never synthesize human annotations."""
from pathlib import Path
from mirrorframe.io import read_jsonl, write_json


def main():
    expected=['data/annotations/submissions/rater_a.jsonl','data/annotations/submissions/rater_b.jsonl',
        'data/annotations/adjudicated_v1.jsonl','data/annotations/pairs_v1.jsonl']
    report={'p0_artifacts_present':all(Path(p).exists() for p in [
        'artifacts/audit/audit.json','artifacts/audit/manifest.jsonl','artifacts/environment.json',
        'data/pilot_v1/blind_packet.jsonl','artifacts/annotation/index.html',
        'artifacts/runs/p0_lora_smoke/training.json','artifacts/runs/p0_adapter_reload/predictions.jsonl']),
        'pending_inputs':[p for p in expected if not Path(p).exists()],
        'formal_evidence_training_ready':False,'final_ready':False,
        'note':'File presence is insufficient; annotation and adjudication validation must also pass.'}
    assisted = Path('data/annotations/assisted_pilot_v1/review_packet.jsonl')
    report['assisted_review'] = {'packet_present': assisted.exists(),
        'protocol': 'assisted_single_human_v1', 'independent_evidence': False,
        'submission_files': [str(p) for p in Path('data/annotations/assisted_pilot_v1/submissions').glob('*.jsonl')],
        'note': 'Presence does not validate review. Run mirrorframe.assisted review on each submission.'}
    report['active_protocol'] = 'assisted_single_human_v1'
    report['independent_evidence_pending_inputs'] = report.pop('pending_inputs')
    report['pending_inputs'] = ([] if assisted.exists() else [str(assisted)])
    checked = []
    if assisted.exists():
        from mirrorframe.annotations import index_unique
        from mirrorframe.assisted import validate_review
        base = index_unique(read_jsonl(assisted))
        for filename in report['assisted_review']['submission_files']:
            try:
                submitted = index_unique(read_jsonl(filename))
                if set(submitted) != set(base):
                    raise ValueError('submission IDs do not match packet')
                valid = sum(not validate_review(row, base[sid]) for sid, row in submitted.items())
                checked.append({'file': filename, 'valid_reviewed': valid, 'total': len(base)})
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                checked.append({'file': filename, 'error': str(exc)})
    report['assisted_review']['validated_submissions'] = checked
    report['assisted_review']['all_reviewed'] = any(x.get('total', 0) > 0 and x.get('valid_reviewed') == x['total'] for x in checked)
    if not report['assisted_review']['all_reviewed']:
        report['pending_inputs'].append('120张逐张人工审核后的JSONL；放入 data/annotations/assisted_pilot_v1/submissions/')
    write_json('artifacts/readiness.json',report)
    print(__import__('json').dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
