# Original vs F3-VA-only TTS: paired quality and training-data privacy

Run `bash research/scripts/run_tts_table3_metrics.sh all` on the now-free GPU1. Default inputs:

| Condition | Existing 200k probe |
| --- | --- |
| Original-data-trained TTS (`original`, Ground Truth training control) | `runs/tts100-probe-original-200k.wx8BuQ` |
| F3-VA-data-trained TTS (`f3va`) | `runs/tts100-probe-anonymized-200k.VlxVl1` |
| Real held-out recordings (`real_audio`, quality reference only) | Targets recorded in those probe manifests |

The original-data-trained model has WER 16.94% (41/242), the F3-VA-trained model
19.01% (46/242), and the real recordings 0.83% (2/242), as supplied in the
completed robust-Whisper reports. The script reads the reports; it does not
hardcode these scores or transcribe the 16-example quality probe again.

## Different metric populations

| Metric | Population / protocol |
| --- | --- |
| SECS | The same held-out pairs as WER; cosine of each generated utterance versus its original same-speaker, different-sentence prompt; real target vs prompt is reported separately |
| UTMOS | Whole utterances in each of those three quality conditions, same existing SpeechMOS v1.2.0 `utmos22_strong`, mono/16k, no gain or trimming |
| A-EER | Existing **LibriTTS train-clean-100** original/F3-VA WAVs that trained the models; original enrollment, 5–15 s candidates, 2 target + male/female impostor trials per eligible speaker |
| C-EER | The same training corpus; only Flair-detected PII utterances for verification, disjoint BERT fit/dev/enrollment/probe IDs; original GT enrollment, robust Whisper transcripts of actual original/F3-VA probe audio |

The A/C-EER columns measure privacy of the training resource. They must not be
computed on the 16 generated held-out clips and described as training-corpus
anonymization. A high SECS is compatible with high training-data A-EER: the former
tests cloning a new original test prompt, the latter conceals training speakers.

Ground Truth in the model comparison means **TTS trained on original data**.
The real recordings are an additional quality upper-bound reference, not a
replacement for the original-trained TTS control. Their privacy cells are left
blank rather than combining LibriSpeech test-clean and LibriTTS training trials.

This remains a small fixed quality probe. Full paper Table III used full
LibriTTS-554 training, the standard full TTS test procedure and five inference
seeds. This implementation uses the selected 100 subset (about 53.7 h), 200k
updates, one seed and 16 held-out pairs; the reports preserve those deviations.
Privacy uses its own larger trials drawn from the 33,188 training utterances.

## Official SECS model assets

SECS uses the pinned F5-TTS official `ECAPA_TDNN_SMALL` wrapper with WavLM-large
features, **not** the SpeechBrain ECAPA model used for A-EER. Its checkpoint is
the UniSpeech WavLM large **Fix pre-train=No** release linked by official F5-TTS.
Two large files are needed initially (pretrained WavLM and fine-tuned speaker
model, approximately 2.5 GB total); cached files are reused. Downloads use pinned
Hugging Face files via hf-mirror.com with a huggingface.co fallback and curl
range resume. `research/prepare_tts_secs.py` accepts the same
local directory again for recovery. No training environment packages change.

Only five necessary upstream Python files are downloaded from s3prl commit
`7ab62aaf2606d83da6c71ee74e7d16e0979edbc3`, as linked by Microsoft's verification
recipe. Every file is checked against its Git blob hash. The official F5 wrapper
receives that same local upstream via a scoped constructor factory, avoiding a
mutable torch.hub main branch and the upstream's expired Azure URL. Both weight
SHA256 values and source revisions are recorded. Model parameter load failures
stop SECS; there is no silent ECAPA substitution.

Assets default to `$ROOT/models/tts-secs`. They can also be supplied locally as
`wavlm_large.pt` and `wavlm_large_finetune.pth` before running the assets stage.
New downloads require exact size and SHA256, regardless of Torch serialization
format. The s3prl-hosted pretrained file has SHA256
`6fb4b3c3e6aa567f0a997b30855859cb81528ee8078802af439f7b2da0bf100f`;
the verbatim UniSpeech finetune mirror has SHA256
`51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b`.
The finetune checksum is published by the mirror maintainer, not independently
signed by Microsoft. Existing valid Google Drive/manual files remain usable.

An incomplete previous Google Drive `.part` is retained. HF downloads use a
separate `.hf.part`, so streams are never mixed unless the old file is already
complete and valid. A complete HF partial is promoted before making a new
request (avoiding a redundant range request/HTTP 416); a full checksum failure
is preserved as `.invalid-*` before restarting. The old ZIP-only validation
could reject valid legacy Torch checkpoints; exact pinned hashes now accept
those files directly. Existing completed metric configuration is unchanged.

To recover only missing SECS and combine the already completed other metrics:

```bash
bash research/scripts/run_tts_table3_metrics.sh assets
bash research/scripts/run_tts_table3_metrics.sh secs
bash research/scripts/run_tts_table3_metrics.sh summary
```

The endpoint can be selected with `HF_ENDPOINT=https://hf-mirror.com` (default).

## Run / recovery

```bash
cd ~/src/audio_anonymization
export ROOT=/data/liaolinghan/audio_anonymization
export CUDA_VISIBLE_DEVICES=1
bash research/scripts/run_tts_table3_metrics.sh all
```

Use tmux for the command. GPU0/GPU2 TTS training is not touched. Existing models,
audio and quality WER reports are read only. A new three-epoch BERT content
attacker is trained **for LibriTTS speakers**, using already cached base-BERT
assets. Do not reuse the ASR100 content-attacker score or its speaker labels.
If shared TTS SECA plans already exist, NER is not rerun. Otherwise only the
shared input/NER stages run; no SECA rendering or TTS training is launched.

Independent UTMOS, A-EER and content stages can finish even if WavLM downloading
fails. The wrapper exits nonzero and lists incomplete stages. Rerun `all`, or
one of `assets`, `secs`, `utmos`, `aeer`, `content`, `bert`, `readback`, `ceer`.
`summary` combines existing complete reports. Completed BERT training, waveform
embeddings, UTMOS scores and privacy readback are cached for recovery.

Default reports under the F3-VA probe's `table3-metrics/`:

| File | Contents |
| --- | --- |
| `summary.json` / `logs/summary.log` | Combined metrics with separate quality/privacy scopes |
| `secs.json` | WavLM model identity, reference policy and per-pair cosine |
| `utmos/utmos.json` | UTMOS per audio and means |
| `aeer/a-eer.json` | Training-corpus acoustic trials and both EERs |
| `content/protocol.json` | Speaker/utterance split and PII policy |
| `content/readback.json` | Actual-audio transcripts and privacy-subset ASR quality |
| `content/attacker/best.pt` | LibriTTS-specific BERT content attacker |
| `c-eer.json` | Content trials and both EERs |

Overrides: `TTS_ORIGINAL_PROBE`, `TTS_F3VA_PROBE`, `TTS_METRICS_OUT`,
`TTS_METRICS_BASE`, `TTS_PRIVACY_PLANS`, `TTS_SECS_ASSETS`, `UTMOS_HUB_DIR`.

Sources: [paper V-A/V-B, Table III](https://arxiv.org/html/2604.17000v1),
[pinned F5 evaluation](https://github.com/SWivid/F5-TTS/tree/e37d1844d5f9d0aa3e8f83bdea4ca84728afe3ac/src/f5_tts/eval),
[UniSpeech speaker verification](https://github.com/microsoft/UniSpeech/tree/main/downstreams/speaker_verification).
Download identities: [s3prl WavLM checkpoint](https://huggingface.co/s3prl/converted_ckpts/blob/7bc66ae/wavlm_large.pt),
[UniSpeech finetune mirror and published SHA256](https://huggingface.co/bezzam/wavlm_large_finetune_seed_tts_eval/blob/f127f69/README.md).

Validation is CPU-only for manifests, protocol separation and summary assembly.
No CUDA inference or server-side asset download is claimed by local tests.
