#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
gcc -O2 -Wall -Werror -o "$scratch/oracle" "$here/oracle.c"
for n in 3 4 5; do
  "$scratch/oracle" exhaustive "$n" 1 "$scratch/n$n.txt" > "$scratch/n$n.json"
  if [ "$n" -le 4 ]; then
    python "$here/check_production.py" file "$n" "$scratch/n$n.txt" > "$scratch/p$n.json"
  fi
done
python - "$scratch" "$here" <<'END'
import json,sys
from pathlib import Path
root,here=map(Path,sys.argv[1:])
def load(name):
    row=json.loads((root/name).read_text())
    row.pop('seconds',None)
    return row
rows=[load(f'n{n}.json') for n in (3,4,5)]
baseline=json.loads((here.parent/'2026-12-support/results/exhaustive.json').read_text())['enumerations']
for row,ref in zip(rows,baseline):
    for key,value in ref.items():
        if row['appendix_a_mismatches' if key=='mismatches' else key]!=value:
            raise ValueError((key,row))
    if row['theorem2_violations'] or row['appendix_a_mismatches']: raise ValueError(row)
result=dict(exhaustive=rows,production=[load(f'p{n}.json') for n in (3,4)])
print(json.dumps(result,indent=2))
expected=here/'results/theory_checks.json'
if expected.exists() and json.loads(expected.read_text())!=result: raise ValueError('Record mismatch')
END
