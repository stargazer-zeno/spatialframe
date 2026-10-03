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
    write_json('artifacts/readiness.json',report)
    print(__import__('json').dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
