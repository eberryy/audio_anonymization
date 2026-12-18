# Fill the SECA / F3-VA→SECA TTS training-data privacy columns

`bash research/scripts/run_tts_privacy4.sh all` extends the **existing** Original/F3-VA LibriTTS
privacy evaluation. It does not train TTS, retrain BERT, resample trials, render
new training speech, download models, or score held-out synthesized test clips.

## Frozen comparison

| Component | Reused asset |
| --- | --- |
| Baseline privacy reports | `$ROOT/runs/tts100-probe-anonymized-200k.VlxVl1/table3-metrics` |
| A-EER enrollment/probes/trials | Exact existing `aeer/protocol.json` and original enrollment |
| A-EER speaker model/cache | Same pinned SpeechBrain ECAPA, runtime packages and `cache/tts100-ecapa-aeer-v1.sqlite3` |
| C-EER cohort, split, trials | Exact existing `content/protocol.json`; no PII or speaker reselection |
| BERT attacker | Existing LibriTTS `content/attacker/best.pt` selected by disjoint dev loss; exact config/checkpoint hash |
| Original/F3-VA probe text | Existing `content/readback.json`, verified against the actual waveform identities and decoding settings |
| New treatment audio/labels | `datasets/tts100-seca-f5` and `datasets/tts100-f3va-seca-f5`, validated against their training manifests and the completed full TTS evaluation plan |
| Shared edited text | `datasets/tts100-seca-work/tts-plans.jsonl`, including prior replacement spelling repairs |

The current Original/F3-VA baselines are A-EER 0.22%/56.71% and C-EER
22.17%/23.48% (rounded). The code does not hardcode or copy these percentages
into the new conditions. It recomputes frozen-trial verification scores for
the original conditions using caches/unchanged transcripts and refuses to merge
the new conditions if baseline trial scores or EERs no longer match.

SECA and F3-VA→SECA share the same edited text plan. They still require separate
actual-audio probe evaluation; equal content EERs must not be assumed in advance.

## Work performed

1. Validate the four prepared training datasets, original GT/PII cohort, exact
   treatment label/source routing and 24 kHz paired audio lengths. Check that
   these are the datasets fingerprinted in the four completed TTS models.
2. Retain the original acoustic enrollment; reuse existing ECAPA embeddings and
   compute the two new conditions' probe embeddings on the same A-EER trials.
3. Use local robust Whisper large-v3 only for the added conditions' actual
   content probe audio, with per-utterance durable SQLite caching. Unchanged
   bypass audio can reuse a cached original/F3-VA transcript. Preserve the two
   prior conditions' transcripts exactly.
4. Compute ASR quality against **edited reference text** for the added groups,
   rather than penalizing intentional entity substitutions against old labels.
5. Use the existing frozen BERT attacker for the same original GT enrollment and
   all four conditions' actual-audio probe transcripts; verify baseline scores.
6. Produce a four-condition privacy table and join it to the already completed
   1,127-pair WER/SECS/UTMOS results in a new Table III-style report.

BERT is run in eval/inference mode. Its classifier warning during base-model
construction is followed by strict loading of the already trained best state;
there is no optimizer or training loop in this entry point.

## Server command and recovery

Run from the submission repository root inside tmux.

```bash
cd ~/src/audio_anonymization
export ROOT=/data/liaolinghan/audio_anonymization
export CUDA_VISIBLE_DEVICES=1
bash research/scripts/run_tts_privacy4.sh all
```

Default output is `$ROOT/runs/tts100-privacy-four`; existing two-condition
privacy reports, full utility results, checkpoints and datasets are read only.

| Output | Contents |
| --- | --- |
| `summary.json`, `summary.md` | Four-condition A-EER/C-EER and trial counts |
| `table3-complete.json`, `table3-complete.md` | Full-list WER/SECS/UTMOS plus matched training-data A-EER/C-EER |
| `a-eer.json` | All four conditions' acoustic trial scores, protocol and baseline check |
| `c-eer.json` | All four conditions' content trial scores, frozen BERT identity and ASR quality |
| `readback.json` | Unchanged prior transcripts plus new SECA/combined transcripts and per-condition quality |
| `aeer-protocol.json`, `content-protocol.json` | Exact frozen baseline protocols, copied without resampling |
| `config.json`, `records.json`, `logs/` | Dataset/report identities, routing, edited references and execution logs |

Rerun `all` after interruption. ECAPA and Whisper caches retain completed work;
neither BERT nor TTS is retrained. Individual phases are `prepare`, `aeer`,
`readback`, `ceer`, `summary`. Default GPU1 is used sequentially. Overrides:
`TTS_PRIVACY_OUT`, `TTS_PRIVACY_BASE`, `TTS_METRICS_BASE`, `TTS_FULL_OUT`,
`TTS_PRIVACY_PLANS`, `WHISPER_MODEL`. Do not set the new output to either old
metrics directory; the command rejects that to preserve completed evidence.

## Interpretation

These privacy metrics describe the **LibriTTS training resource**, whereas the
utility columns describe downstream synthesis on held-out original prompts.
This remains the selected LibriTTS-100 subset, reconstructed trials and one
training/inference seed, not full paper training/trials. Content EER also depends
on the Whisper readback quality, which is reported alongside the scores. Do not
attribute all content EER increases to entity replacement if intelligibility
has deteriorated substantially.

CPU validation covers exact cohort/PII/label/source matching, frozen disjoint
protocols, baseline reproduction safeguards, unchanged transcript merging and
four-condition table assembly. New CUDA inference runs on the server.

### Recovery from the first readback configuration error

The initial adapter compared a live Whisper temperature tuple directly with the
list restored from JSON, causing an equivalent configuration to fail. The fix
compares canonical JSON identities, retaining strict weight, package, decoder,
seed and option checks; a real mismatch names the changed fields.

Only the exact published buggy LF/CRLF source hashes are accepted for compatible
resume, and only when every non-code input config field is unchanged. The old
input config is kept byte-for-byte, so completed A-EER and its input hash remain
valid. `code-compatibility.json` records the executed implementation. No general
code/config mismatch bypass is provided.

After pulling the fix, run `bash research/scripts/run_tts_privacy4.sh resume-content` to execute
`readback`, `ceer`, `summary` in order with one preflight and no A-EER rerun.
Existing acoustic results stay usable; Whisper resumes added probes from its
per-audio cache.
