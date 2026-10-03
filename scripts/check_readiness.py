"""Read-only by default; use --out to save this machine's readiness report."""
import argparse
import json
from mirrorframe.io import write_json
from mirrorframe.readiness import check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='.')
    parser.add_argument('--model', help='Local model path on this machine')
    parser.add_argument('--out', help='Optional report path; existing files are not overwritten')
    args = parser.parse_args()
    if args.out:
        from pathlib import Path
        if Path(args.out).exists():
            parser.error('output exists; choose a new report path')
    report = check(args.root, args.model)
    if args.out:
        write_json(args.out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
