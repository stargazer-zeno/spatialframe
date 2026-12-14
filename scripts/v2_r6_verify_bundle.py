"""Audit a generated final bundle against sealed inputs and each serialized table.

Run with the latency RUN and optional --output bundle directory. A passing audit
is written only after checking all source chains, cells and asset hashes.
"""
import csv
import math
import os
from tempfile import NamedTemporaryFile
import json

from v2_r6_build_paper_bundle import (FIGURES, HEAD, NAMES, OUTPUT, ROOT, arguments, check_files,
                                      digest, latex, load, require, sources, tables)


def read_table(path):
    if path.suffix=='.csv':
        with path.open(newline='') as stream:
            return list(csv.reader(stream))
    lines = path.read_text().splitlines()
    if path.suffix=='.md':
        require(lines[1]=='|---|---|---|---|---:|','Markdown header')
        return [[s.strip() for s in line[1:-1].split('|')] for line in [lines[0],*lines[2:]]]
    require(lines[0]==r'\begin{longtable}{llllr}' and lines[2]==r'\hline'
            and lines[-1]==r'\end{longtable}', 'LaTeX table structure')
    rows = [lines[1],*lines[3:-1]]
    require(all(line.endswith(r' \\') for line in rows),'LaTeX row boundary')
    return [line[:-3].split(' & ') for line in rows]


def verify(latency, output=OUTPUT, reports=ROOT/'reports'):
    (output/'bundle_audit.json').unlink(missing_ok=True)
    data, hashes = sources(latency,reports)
    seal = load(output/'seal.json')
    require(hashes==seal['sources'],'source chain changed')
    files = {f'{n}.{fmt}' for n in NAMES for fmt in ('md','tex','csv')} | set(FIGURES) | {'README.md'}
    require(set(seal['files'])==files,'bundle inventory')
    count = 0
    for name,expected in tables(data).items():
        for fmt in ('csv','md','tex'):
            rows = read_table(output/f'{name}.{fmt}')
            require(rows[0]==list(HEAD) and len(rows)==len(expected)+1, f'{name}.{fmt} axes')
            for i,(cells,ref) in enumerate(zip(rows[1:],expected,strict=True),1):
                keys = list(map(latex,ref[:-1])) if fmt=='tex' else list(ref[:-1])
                require(cells[:-1]==keys and math.isclose(float(cells[-1]),ref[-1],abs_tol=1e-6,rel_tol=0),
                        f'{name}.{fmt} row {i} differs from source')
                count += 1
    check_files(output,seal['files'])
    audit = dict(verified=True,numeric_cells=count,tables=len(NAMES),figures=len(FIGURES),
                 bundle_sha256=digest(output/'seal.json'),sources=hashes)
    with NamedTemporaryFile('w',dir=output,delete=False) as out:
        json.dump(audit,out,indent=2)
    os.replace(out.name,output/'bundle_audit.json')
    return audit


if __name__=='__main__':
    args = arguments()
    verify(args.latency_run,args.output)
