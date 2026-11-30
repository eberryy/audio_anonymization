"""Align SECA plans to speech and inpaint the aligned regions with F5-TTS."""

import argparse
import json
import re
from importlib.resources import files
from pathlib import Path

import torch
import torchaudio
from huggingface_hub import hf_hub_download

WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")


class Aligner:
    def __init__(self, device):
        self.device = device
        self.bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        self.model = self.bundle.get_model().eval().to(device)
        self.labels = {label: index for index, label in enumerate(self.bundle.get_labels())}

    @torch.inference_mode()
    def align(self, waveform, sample_rate, text, edits):
        words = list(WORD.finditer(text))
        if not words:
            raise ValueError("Transcript has no alignable words")
        target_text = "|".join(word.group().upper() for word in words)
        targets = torch.tensor([[self.labels[char] for char in target_text]], device=self.device)
        audio = torchaudio.functional.resample(waveform, sample_rate, self.bundle.sample_rate)
        emissions, _ = self.model(audio.to(self.device))
        tokens, scores = torchaudio.functional.forced_align(emissions.log_softmax(-1), targets)
        spans = torchaudio.functional.merge_tokens(tokens[0], scores[0].exp())
        seconds_per_frame = audio.shape[-1] / self.bundle.sample_rate / emissions.shape[1]
        timestamps = []
        cursor = 0
        for word in words:
            end = cursor + len(word.group()) - 1
            timestamps.append((spans[cursor].start * seconds_per_frame,
                               spans[end].end * seconds_per_frame))
            cursor = end + 2

        aligned = []
        for edit in edits:
            matches = [i for i, word in enumerate(words)
                       if word.start() < edit["end"] and edit["start"] < word.end()]
            if not matches:
                raise ValueError(f"No word alignment for {edit['original']!r}")
            aligned.append({
                **edit, "start_sec": timestamps[matches[0]][0],
                "end_sec": timestamps[matches[-1]][1],
            })
        return aligned


class Editor:
    def __init__(self, device, checkpoint=None):
        from hydra.utils import get_class
        from omegaconf import OmegaConf
        from f5_tts.infer.utils_infer import load_model, load_vocoder
        from f5_tts.model.utils import convert_char_to_pinyin

        self.device = device
        self.tokenize = convert_char_to_pinyin
        model_name = "F5TTS_v1_Base"
        config = OmegaConf.load(str(files("f5_tts").joinpath(f"configs/{model_name}.yaml")))
        spec = config.model.mel_spec
        self.sample_rate = spec.target_sample_rate
        self.hop_length = spec.hop_length
        checkpoint = checkpoint or hf_hub_download("SWivid/F5-TTS", f"{model_name}/model_1250000.safetensors")
        self.model = load_model(get_class(f"f5_tts.model.{config.model.backbone}"),
                                config.model.arch, str(checkpoint), mel_spec_type=spec.mel_spec_type,
                                device=device).eval()
        local_vocoder = Path("models/vocos")
        self.vocoder = load_vocoder(
            vocoder_name=spec.mel_spec_type, device=device,
            is_local=(local_vocoder / "config.yaml").is_file(),
            local_path=str(local_vocoder),
        ).eval()

    @torch.inference_mode()
    def render(self, waveform, sample_rate, text, edits, seed):
        audio = torchaudio.functional.resample(waveform, sample_rate, self.sample_rate).to(self.device)
        rms = audio.square().mean().sqrt().item()
        if rms < 1e-6:
            raise ValueError("Audio is silent")
        gain = max(1.0, 0.1 / rms)
        mel = self.model.mel_spec(audio * gain).transpose(1, 2)
        keep = torch.ones(mel.shape[:2], dtype=torch.bool, device=self.device)
        for edit in edits:
            start = round(edit["start_sec"] * self.sample_rate / self.hop_length)
            end = round(edit["end_sec"] * self.sample_rate / self.hop_length)
            if not 0 <= start < end <= mel.shape[1]:
                raise ValueError(f"Invalid mel frame range: {start}:{end}")
            keep[:, start:end] = False

        sampled, _ = self.model.sample(
            cond=mel.masked_fill(~keep.unsqueeze(-1), 0),
            text=self.tokenize([text.lower()]), duration=mel.shape[1], steps=32,
            cfg_strength=2.0, sway_sampling_coef=-1.0, seed=seed, edit_mask=keep,
        )
        return (self.vocoder.decode(sampled.float().transpose(1, 2)) / gain).cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", type=Path)
    parser.add_argument("audio_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=0, help="Maximum records; 0 processes all plans")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--align-only", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("limit must be nonnegative")
    records = [json.loads(line) for line in args.plans.read_text(encoding="utf-8").splitlines()]
    if not records:
        parser.error("empty edit plan")
    ids = [record["id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Plan IDs must be unique")
    if any(not isinstance(key, str) or key in {"", ".", ".."} or "/" in key or "\\" in key for key in ids):
        raise ValueError("Plan IDs must be safe single file names")
    if args.output.exists():
        raise FileExistsError(f"Output directory already exists: {args.output}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    selected = records[:args.limit or None]
    has_edits = any(record["edits"] for record in selected)
    aligner = Aligner(device) if has_edits else None
    editor = None if args.align_only or not has_edits else Editor(device, args.checkpoint)
    args.output.mkdir(parents=True, exist_ok=False)
    succeeded = 0
    with (args.output / "results.jsonl").open("w", encoding="utf-8") as results:
        for record in selected:
            if not record["edits"]:
                status = record.get("plan_status", "no_entity")
                result = {**record, "status": status, "output_audio": None}
                results.write(json.dumps(result, ensure_ascii=False) + "\n")
                results.flush()
                print(record["id"], status, flush=True)
                continue
            try:
                audio, sample_rate = torchaudio.load(args.audio_root / record["audio"])
                audio = audio.mean(dim=0, keepdim=True)
                edits = aligner.align(audio, sample_rate, record["text"], record["edits"])
                result = {**record, "edits": edits, "status": "aligned"}
                if editor is not None:
                    path = args.output / f"{record['id']}.wav"
                    output_audio = editor.render(audio, sample_rate, record["edited_text"], edits, args.seed)
                    torchaudio.save(path, output_audio.reshape(1, -1), editor.sample_rate)
                    result.update(status="edited", output_audio=path.name,
                                  edit_margin_ms=0, mask_edits=edits)
                succeeded += 1
            except (RuntimeError, ValueError, KeyError) as error:
                result = {**record, "status": "failed", "error": str(error)}
            results.write(json.dumps(result, ensure_ascii=False) + "\n")
            results.flush()
            print(record["id"], result["status"], result.get("error", ""), flush=True)
    if has_edits and not succeeded:
        raise SystemExit("No successful samples; inspect results.jsonl")


if __name__ == "__main__":
    main()
