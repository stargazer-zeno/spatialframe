#!/bin/bash
# Continue a prepared training-only run after its smoke. Costs and per-item records stay on NAS.
# Usage: bash scripts/run_native_agent_trajectories.sh RUN; use a dedicated tmux on the owning host.
set -eu
run=$1
py=/opt/conda/envs/spatialframe/bin/python
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export NO_PROXY=api.mixrouter.com no_proxy=api.mixrouter.com
"$py" scripts/audit_native_agent_trajectories.py "$run" smoke "$run/smoke_delivery"
"$py" - "$run" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); report=json.loads((p/'smoke_delivery/audit.json').read_text())
groups=report['groups']
assert len(groups)==3 and all(g['teacher_valid']>0 for g in groups.values())
assert sum(g['available'] for g in groups.values())>0
PY
"$py" scripts/native_agent_trajectories.py "$run" full
"$py" scripts/audit_native_agent_trajectories.py "$run" full "$run/full_delivery"
