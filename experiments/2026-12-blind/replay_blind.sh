#!/usr/bin/env bash
# Replay the blind test of Section 6.3 from a clean copy and compare every output with the committed
# records. Added on 11 December 2026 for verification; not one of the frozen files in FREEZE.txt.
#
# What it shows: the committed code, run on the pinned upstream files, reproduces the committed
# prediction manifest, the sealed caps and decisions, and the unsealed results.
# What it cannot show: that the decisions were sealed before the references were read in the
# original run. That order is recorded only by the authors' local commits (see FREEZE_RECORD.txt).
#
# Usage (from the repository root, inside a git clone):  bash experiments/2026-12-blind/replay_blind.sh [WORK_DIR]
# Needs Python 3.12 with requirements.txt, internet access to raw.githubusercontent.com, and, for
# byte-identical OmniTemp predictions, an x86-64 CPU with AVX-512 (OPENBLAS_CORETYPE=SkylakeX).
set -euo pipefail
root=$(git rev-parse --show-toplevel)
work=$(mktemp -d "${1:-${TMPDIR:-/tmp}}/replay.XXXXXXXX"); work=$(realpath "$work"); echo "Replay directory: $work"
PY=${PYTHON:-python3}
# The frozen predictions used SkylakeX. An OPENBLAS_CORETYPE already set in the shell is overridden on
# purpose; set BLIND_OPENBLAS_CORETYPE to test another kernel (labels stay, weights may drift).
export OPENBLAS_CORETYPE=${BLIND_OPENBLAS_CORETYPE:-SkylakeX} OPENBLAS_NUM_THREADS=1
echo "== OpenBLAS kernel: $OPENBLAS_CORETYPE"

# 1. A clean clone, with the two frozen files that differ from the current public versions restored.
git clone -q "$root" "$work/repo"; cd "$work/repo"
b=experiments/2026-12-blind
cp $b/frozen/experiments/2026-12-support/inputs.py experiments/2026-12-support/inputs.py
cp $b/frozen/priority_one/validate.py priority_one/validate.py
echo "== Frozen code: SHA-256 of the 13 files listed in FREEZE.txt"
grep -E '^[0-9a-f]{64}  ' $b/FREEZE.txt | sha256sum -c -

# 2. Upstream files, checked against the committed source hashes.
echo "== Upstream files"
"$PY" $b/fetch_blind_inputs.py --raw "$work/raw"

# 3. Prediction-only stage (reads no reference label).
echo "== Predictions and prediction-only caps"
"$PY" $b/blind_inputs.py --raw "$work/raw" --scratch "$work/cache" > /dev/null
"$PY" experiments/2026-12-support/unlabelled_ceiling.py --predictions "$work/cache/predictions.json" --out "$work/unlabelled_ceiling_blind.json" > /dev/null

# Independently recompute both decisions before reading evaluation labels.
"$PY" - "$work" "$b" <<'END'
import hashlib,json,sys,math
from pathlib import Path
work,b=map(Path,sys.argv[1:])
seal=json.loads((b/'SEALED_DECISIONS.json').read_text())
caps=json.loads((work/'unlabelled_ceiling_blind.json').read_text())['corpora']
if hashlib.sha256((work/'cache/predictions.json').read_bytes()).hexdigest()!=seal['prediction_sha256']:
    sys.exit('Prediction hash differs from the sealed run. Check the pinned BLAS environment.')
if set(caps)!=set(seal['corpora']): sys.exit('Corpus mismatch')
for name,row in caps.items():
    p,u=row['P'],row['partially_enumerated_cap']
    decision='ruled out' if 101*u<2*p else 'not ruled out'
    z=seal['corpora'][name]
    if (p,u,decision)!=(z['P'],z['refined_cap_edits'],z['decision']) or not math.isclose(100*u/(2*p-u),z['refined_cap_points'],rel_tol=0,abs_tol=1e-12):
        sys.exit('Decision mismatch: '+name)
    print('Verified before unsealing:',name,p,u,decision)
END
# 4. Unseal (uses the committed SEALED_DECISIONS.json).
echo "== Unseal"
"$PY" $b/blind_unseal.py --raw "$work/raw" --scratch "$work/cache" --out "$work/blind_results.json" > /dev/null

# 5. Compare with the committed records (timing fields ignored).
echo "== Comparison with committed records"
"$PY" - "$work" "$b" <<'EOF'
import json, sys
from pathlib import Path
work, b = Path(sys.argv[1]), Path(sys.argv[2])
TIMING = {'seconds', 'wall_seconds', 'elapsed', 'time', 'runtime_seconds', 'unsealed_at_utc'}
def strip(x):
    if isinstance(x, dict): return {k: strip(v) for k, v in x.items() if k not in TIMING}
    if isinstance(x, list): return [strip(v) for v in x]
    return x
def same(name, a, c):
    ok = strip(json.loads(a.read_text())) == strip(json.loads(c.read_text()))
    print(('IDENTICAL ' if ok else 'DIFFERENT ') + name); return ok
ok = same('blind_input_manifest.json', work / 'cache/blind_input_manifest.json', b / 'blind_input_manifest.json')
ok &= same('unlabelled_ceiling_blind.json', work / 'unlabelled_ceiling_blind.json', b / 'unlabelled_ceiling_blind.json')
for tag, z in json.loads((b / 'SEALED_DECISIONS.json').read_text())['corpora'].items():
    print(f'  sealed {tag}: refined cap {z["refined_cap_points"]:.4f} points, decision "{z["decision"]}"')
ok &= same('results/blind_results.json', work / 'blind_results.json', b / 'results/blind_results.json')
sys.exit(0 if ok else 1)
EOF
echo "== Replay matches the committed blind-test records."
