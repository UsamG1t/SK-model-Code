#!/bin/bash
# Local only: validate GPU fields received from Polus, then render eight GIFs.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-$ROOT/.skmodel/bin/python}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/skmodel-cuda-vis-mpl}
[[ $# == 1 || ( $# == 2 && "$2" == --check-only ) ]] || { echo "usage: $0 LOCAL_BATCH [--check-only]" >&2; exit 1; }
BATCH=$(realpath -- "$1")
rc=0
"$PYTHON" "$ROOT/polus/cuda_vis/collect.py" "$BATCH" || rc=$?
(( rc==0 || rc==2 )) || exit "$rc"
[[ "${2:-}" != --check-only ]] || exit "$rc"
mkdir -p "$ROOT/data"
"$PYTHON" - "$BATCH" "$ROOT/data" <<'PY'
from pathlib import Path
import csv,subprocess,sys
batch,destination=map(Path,sys.argv[1:])
records=[]
with (batch/'experiments.tsv').open() as f:cases=list(csv.DictReader(f,delimiter='\t'))
for case in cases:
    name=case['case_id'];prefix=destination/('vis_'+name+'_'+batch.name.rsplit('_',1)[-1])
    subprocess.run([sys.executable,str(batch/'visualize.py'),str(batch/'data'/name),str(prefix)],check=True)
    records.append(dict(case=name,u_gif=str(prefix)+'_u.gif',error_gif=str(prefix)+'_err.gif'))
with (batch/'visualization_rendered.tsv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(records[0]),delimiter='\t');writer.writeheader();writer.writerows(records)
print('Eight GIFs saved under',destination)
PY
