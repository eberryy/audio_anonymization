"""Independent Table III inference jobs. No training dependencies in the web server."""
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import zipfile

from .core import CONDITIONS, REPO, load_config, read_json, resolve_under, sha256, wav_info, write_json


def words(text):
    return re.findall(r"[A-Z0-9]+(?:'[A-Z0-9]+)*", text.upper().replace("’", "'"))


def compare(reference, transcript):
    ref, hyp = words(reference), words(transcript)
    if not ref:
        return None
    # Record the minimum-edit path for the per-word display, including omissions.
    matrix = [list(range(len(hyp) + 1))]
    for i, a in enumerate(ref, 1):
        row = [i]
        for j, b in enumerate(hyp, 1):
            row.append(min(matrix[-1][j-1] + (a != b), matrix[-1][j]+1, row[-1]+1))
        matrix.append(row)
    i, j = len(ref), len(hyp)
    alignment = []
    while i or j:
        if i and j and matrix[i][j] == matrix[i-1][j-1] + (ref[i-1] != hyp[j-1]):
            i, j = i-1, j-1
            alignment.append(["ok" if ref[i] == hyp[j] else "sub", ref[i], hyp[j]])
        elif i and matrix[i][j] == matrix[i-1][j] + 1:
            i -= 1
            alignment.append(["del", ref[i], ""])
        else:
            j -= 1
            alignment.append(["ins", "", hyp[j]])
    edits = matrix[-1][-1]
    return dict(edits=edits, words=len(ref), wer=100*edits/len(ref), alignment=alignment[::-1])


def inputs(task, text, target, duration_scale=1.0):
    if task not in ("asr", "tts"):
        raise ValueError("Unknown downstream task")
    if not all(isinstance(s, str) and len(s) <= 600 for s in (text, target)):
        raise ValueError("每段文字最多 600 个字符。")
    def clean(s):
        return " ".join(s.replace("’", "'").replace("“", '"').replace("”", '"').split())
    text, target = clean(text), clean(target)
    if task == "tts":
        if not words(text) or not words(target):
            raise ValueError("请填写提示音的英文原文和要合成的英文句子。")
        if re.search(r"[^A-Za-z !\"'(),./:;?\[\]{}-]", text + target):
            raise ValueError("请使用英文和常用标点，数字请拼写成英文。")
        if type(duration_scale) not in (int, float) or duration_scale not in (1, 1.2, 1.4):
            raise ValueError("合成时长倍率应为 1、1.2 或 1.4。")
        return {"task": task, "text": text, "target": target, "duration_scale": duration_scale}
    if text and not words(text):
        raise ValueError("请填写英文参考文本，或留空仅识别。")
    return {"task": task, "text": text, "target": ""}


def run_job(job, config_path, request, notify, *, cpu_only=False):
    cfg = load_config(config_path)
    if cpu_only:
        cfg["device"] = "cpu"
    root = Path(cfg["asset_root"]).parent / "downstream"
    if not (root / "manifest.json").is_file():
        raise ValueError("未找到下游权重，请将 downstream 放在 runtime 同级目录。")
    wav_info(job / "input.wav", cfg["max_seconds"], allow_stereo=True)
    write_json(job / "request.json", request)
    cpu = cfg["device"] == "cpu"
    threads = str(cfg["cpu_threads"] if cpu else 2)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1" if cpu else str(cfg["gpu"]),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               DO_NOT_TRACK="1", WANDB_MODE="disabled", OTEL_SDK_DISABLED="true",
               OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
               PYTHONIOENCODING="utf-8")
    start = time.monotonic()
    cmd = [cfg["seca_python"], "-u", "-X", "faulthandler", "-m", "submission_app.downstream",
           str(job), str(root), cfg["device"]]
    history = []
    log_path = job / "pipeline.log"
    for attempt in (1, 2):
        prefix = "" if attempt == 1 else "retry:"
        stage = "loading"
        notify(prefix + stage)
        write_json(job / "stage.json", {"stage": stage})
        with log_path.open("ab", buffering=0) as log:
            log.write(f"--- attempt={attempt} task={request['task']} device={cfg['device']} ---\n".encode())
            offset = log.tell()
            with subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT) as proc:
                try:
                    while proc.poll() is None:
                        if time.monotonic() - start > cfg["timeout_seconds"]:
                            log.write(b"Worker timed out.\n")
                            raise TimeoutError("推理超时，请缩短输入。")
                        stage = read_json(job / "stage.json")["stage"]
                        notify(prefix + stage)
                        time.sleep(0.25)
                finally:
                    if proc.poll() is None:
                        proc.kill()
            stage = read_json(job / "stage.json")["stage"]
            code = proc.returncode & 0xffffffff
            hx = f"0x{code:08X}"
            history.append(dict(attempt=attempt, stage=stage, exit_code=hx))
            log.write(f"\n[exit] stage={stage} returncode={proc.returncode} {hx}\n".encode())
            if not code:
                break
            if attempt == 1 and request["task"] == "tts" and not cpu and code == 0xC0000409:
                # A Windows native fail-fast cannot be caught in the CUDA worker.
                # Start a clean process, retaining all inputs, weights and the seed.
                log.write(b"Native fast-fail. Retrying once in a new CUDA process with synchronous launches.\n")
                env = dict(env, CUDA_LAUNCH_BLOCKING="1")
                continue
        lines = log_path.read_bytes()[offset:].decode("utf-8", errors="replace").splitlines()
        detail = next((line for line in reversed(lines) if re.match(r"^[\w.]+(?:Error|Exception):", line)), "")
        if not detail:
            detail = "子进程异常退出，未捕获 Python 异常。"
            if code == 0xC0000409 and not cpu:
                detail = "Windows 进程异常终止。可勾选仅用 CPU 后重试。"
        raise RuntimeError(f"{request['task'].upper()} / {stage} · 第 {attempt} 次执行 · {hx} · {detail[:500]}")
    report = read_json(job / "result.json")
    report["attempts"] = history
    report["seconds"] = round(time.monotonic()-start, 2)
    write_json(job / "result.json", report)
    with zipfile.ZipFile(job / "result.zip", "w") as archive:
        archive.write(job / "result.json", "result.json")
        if request["task"] == "tts":
            for name in CONDITIONS:
                archive.write(job / (name + ".wav"), name + ".wav")
    notify("completed")
    return report


def verify(root, manifest, name):
    path = resolve_under(root, name)
    spec = manifest["files"][name]
    if not path.is_file() or path.stat().st_size != spec["bytes"] or sha256(path) != spec["sha256"]:
        raise ValueError(f"权重或词表缺失或校验失败：{name}")
    return path


def synthesis_plan(text, target, frames, duration_scale=1.0):
    # The research CLI uses sibling imports. Keep its path local to the import.
    sys.path.insert(0, str(REPO / "research"))
    try:
        from evaluate_f3va_tts import prompt_plan
    finally:
        sys.path.pop(0)

    combined, base = prompt_plan(text, target, frames)
    # Allocate extra mel frames to the new utterance only, before F5 sampling.
    total = frames + round((base - frames) * duration_scale)
    if total > 40 * 24000 // 256:
        raise ValueError("提示音与合成语音合计超过 40 秒，请降低时长倍率或缩短句子。")
    return combined, total


def synthesize(root, spec, audio, text, target, device, vocoder, duration_scale=1.0):
    import torch
    print("[tts] importing F5-TTS")
    from f5_tts.model import CFM, DiT
    from f5_tts.model.utils import get_tokenizer

    vocab, size = get_tokenizer(str(root / spec["vocab"]), "custom")
    if size != spec["vocab_size"] or spec["params"]["update"] != 200000:
        raise ValueError("Unexpected TTS vocabulary or model update")
    arch = dict(spec["arch"], checkpoint_activations=False)
    print("[tts] constructing model", spec["file"])
    model = CFM(transformer=DiT(**arch, text_num_embeds=size, mel_dim=spec["mel"]["n_mel_channels"]),
                mel_spec_kwargs=spec["mel"], vocab_char_map=vocab, odeint_kwargs={"method": "euler"})
    print("[tts] loading state dictionary")
    model.load_state_dict(torch.load(root / spec["file"], weights_only=True, map_location="cpu", mmap=True))
    print("[tts] moving model to", device)
    model.to(device).eval()
    rms = audio.square().mean().sqrt().item()
    gain = max(1., 0.1/rms)
    mel = model.mel_spec((audio * gain).to(device)).transpose(1, 2)
    frames = mel.shape[1]
    combined, total = synthesis_plan(text, target, frames, duration_scale)
    if set(combined) - set(vocab):
        raise ValueError("文本包含训练词表以外的字符。")
    gen = spec["generation"]
    print(f"[tts] sampling: prompt_frames={frames} total_frames={total} steps={gen['steps']} "
          f"duration_scale={duration_scale} generated_frames={total - frames}")
    sampled, trajectory = model.sample(cond=mel, text=[combined], duration=total,
        lens=torch.tensor([frames], device=device), steps=gen["steps"], cfg_strength=gen["cfg_strength"],
        sway_sampling_coef=gen["sway_sampling_coef"], seed=gen["seed"])
    del trajectory
    print("[tts] decoding with Vocos")
    return vocoder.decode(sampled[:, frames:total].transpose(1, 2).float()).reshape(1, -1).cpu()/gain


def execute(job, root, device):
    import torch
    import torchaudio
    if (device == "cuda") != torch.cuda.is_available():
        raise RuntimeError("推理设备不可用，请检查 configs/local.json。")
    req = read_json(job / "request.json")
    task = req["task"]
    manifest = read_json(root / "manifest.json")
    wave, rate = torchaudio.load(job / "input.wav")
    print(f"[input] channels={wave.shape[0]} rate={rate} seconds={wave.shape[-1]/rate:.3f}")
    if device == "cuda":
        print(f"[cuda] torch={torch.__version__} gpu={torch.cuda.get_device_name()} free_mib={torch.cuda.mem_get_info()[0]//2**20}")
    audio = torchaudio.functional.resample(wave.mean(0, keepdim=True), rate, 16000 if task == "asr" else 24000)
    if not torch.isfinite(audio).all() or audio.square().mean().sqrt() < 1e-6:
        raise ValueError("录音静音或音频值异常。")
    if task == "tts":
        from vocos import Vocos
        config = verify(root, manifest, "vocos-config.yaml")
        weights = verify(root, manifest, "vocos-pytorch_model.bin")
        vocoder = Vocos.from_hparams(str(config))
        vocoder.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        vocoder.to(device).eval()
    else:
        from .asr import recognize
    rows = {}
    with torch.inference_mode():
        for name in CONDITIONS:
            print(task, name, device)
            write_json(job / "stage.json", {"stage": name})
            spec = manifest["models"][task + "-" + name]
            verify(root, manifest, spec["file"])
            verify(root, manifest, spec["vocab"])
            if task == "asr":
                hyp = recognize(root, spec, audio, device)
                row = dict(transcript=hyp, score=compare(req["text"], hyp))
            else:
                y = synthesize(root, spec, audio, req["text"], req["target"], device, vocoder,
                               req.get("duration_scale", 1.0))
                if not y.numel() or not torch.isfinite(y).all() or y.abs().max() < 1e-6:
                    raise ValueError("无有效合成输出。")
                path = job / (name + ".wav")
                torchaudio.save(path, y.clamp(-1, 1), 24000, encoding="PCM_S", bits_per_sample=16)
                print(f"[tts] wrote {path.name} frames={y.shape[-1]}")
                row = dict(file=path.name, seconds=round(y.shape[-1]/24000, 3))
            row["weights_sha256"] = manifest["files"][spec["file"]]["sha256"]
            rows[name] = row
    settings = dict(beam=4, sample_rate=16000) if task == "asr" else dict(steps=32, seed=2026, sample_rate=24000, update=200000)
    write_json(job / "result.json", dict(req, device=device, conditions=rows, settings=settings))


if __name__ == "__main__":
    execute(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
