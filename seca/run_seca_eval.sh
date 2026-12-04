#!/usr/bin/env bash
set -euo pipefail
if (( $# != 5 )); then
    echo "Usage: bash run_seca_eval.sh INPUT_JSONL AUDIO_ROOT OUTPUT_DIR LIMIT gt|asr" >&2
    exit 2
fi
manifest=$1 audio=$2 output=$3 limit=$4 mode=$5
[[ "$limit" == all ]] && limit=0
[[ "$limit" =~ ^[0-9]+$ ]] || { echo "LIMIT must be all or a nonnegative integer" >&2; exit 2; }
[[ -f "$manifest" && -d "$audio" ]] || { echo "Input manifest or audio root missing" >&2; exit 2; }
python_bin=${SECA_PYTHON:-.venv/bin/python}
export HF_HOME="${HF_HOME:-$PWD/models/hf}" TORCH_HOME="${TORCH_HOME:-$PWD/models/torch}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
extra=()
case "$mode" in
    gt) ;;
    asr) extra+=(--asr-audio-root "$audio") ;;
    *) echo "Expected gt or asr" >&2; exit 2 ;;
esac
for asset in "${SECA_WIKIANN:-datasets/wikiann/en-train.parquet}" \
             "${SECA_NER:-models/seca/flair-ner-english-large.bin}" \
             "${SECA_F5:-models/seca/f5-base.safetensors}"; do
    [[ -f "$asset" ]] || { echo "Missing asset: $asset. Run bash setup_seca.sh first." >&2; exit 2; }
done
mkdir -p "$(dirname "$output")"
mkdir "$output"
"$python_bin" - "$output" "$manifest" "$audio" "$mode" "$limit" <<'PY'
import json, os, sys
from pathlib import Path
out, manifest, audio, mode, limit = sys.argv[1:]
data = dict(manifest=str(Path(manifest).resolve()), audio_root=str(Path(audio).resolve()),
            mode=mode, limit=int(limit), profile="wikiann",
            seed=int(os.environ.get("SECA_SEED", "20261125")),
            render_seed=int(os.environ.get("SECA_RENDER_SEED", "2026")),
            margin_ms=0, waveform_splice=False, preferred_pool=None)
assets = Path("models/seca/assets.json")
data["downloaded_assets"] = json.loads(assets.read_text()) if assets.is_file() else None
Path(out, "run_config.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
PY
"$python_bin" -u seca_plan.py "$manifest" "$output/plans.jsonl" \
    --seed "${SECA_SEED:-20261125}" --limit "$limit" --include-unedited \
    --wikiann-parquet "${SECA_WIKIANN:-datasets/wikiann/en-train.parquet}" \
    --ner-model "${SECA_NER:-models/seca/flair-ner-english-large.bin}" "${extra[@]}"
"$python_bin" -u seca_render.py "$output/plans.jsonl" "$audio" "$output/audio" --limit "$limit" \
    --seed "${SECA_RENDER_SEED:-2026}" --checkpoint "${SECA_F5:-models/seca/f5-base.safetensors}"
"$python_bin" -u seca_check.py "$output/audio/results.jsonl" "$audio" "$output/wer.json" --allow-no-edits
"$python_bin" -u seca_summarize.py "$output/audio/results.jsonl" "$output/wer.json" "$output/summary.json"
"$python_bin" - "$output/audio/results.jsonl" <<'PY'
import json, sys
from pathlib import Path
rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
failed = [r["id"] for r in rows if r["status"] not in {"edited", "no_entity", "no_supported_replacement"}]
if failed:
    raise SystemExit(f"Incomplete run: {len(failed)} failed/empty inputs; inspect results.jsonl")
PY
