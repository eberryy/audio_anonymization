#!/usr/bin/env bash
# Run after extracting the real runtime bundle and configuring model environments.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3.10}
"$PYTHON" -m submission_app verify-demo
"$PYTHON" -m submission_app doctor --probe
out=$(mktemp -d "${TMPDIR:-/tmp}/f3va-seca-smoke.XXXXXX")
"$PYTHON" -m submission_app infer \
  --audio examples/tumulty-savage/01_ground_truth.wav \
  --text "Failing to secure this, she went daily to mr Tumulty's office asking if he himself would not intercede for her." \
  --mode all --output "$out"
"$PYTHON" - "$out" <<'PY'
import json,sys,wave
from pathlib import Path
p=Path(sys.argv[1]);r=json.loads((p/'result.json').read_text())
assert set(r['conditions'])=={'original','f3va','seca','f3va_seca'}
assert r['edits'], 'This sample should produce an entity edit; inspect the NER assets and actual output.'
assert r['text']!=r['edited_text']
for v in r['conditions']:
    with wave.open(str(p/(v+'.wav')),'rb') as w: assert w.getnframes()>0 and w.getframerate()==24000
print('Four outputs present. Listen and check the actual edited words before accepting GPU validation:',p)
PY
