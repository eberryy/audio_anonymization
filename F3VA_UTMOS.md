# 补测已有音频的 UTMOS

脚本随 `f3va/full-training` 分支提交，通过服务器现有 SSH 配置拉取：
脚本独立运行，不依赖之前的 Python 评估脚本，也不需要重新生成语音或运行 Whisper。

```bash
cd ~/src/audio_anonymization
git switch f3va/full-training
git -c core.sshCommand="ssh -i /home/liaolinghan/.ssh/github_audio_anonymization -o IdentitiesOnly=yes -o HostName=ssh.github.com -p 443" \
  pull --ff-only git@github.com:eberryy/audio_anonymization.git f3va/full-training
bash run_f3va_utmos.sh --discover
CUDA_VISIBLE_DEVICES=1 bash run_f3va_utmos.sh --all-existing
```

`--discover` 只打印服务器实际存在的评估清单。`--all-existing` 自动查找并分别补测
`$ROOT/runs/tts100-probe-*` 以及
`$ROOT/runs/dit-600-joint-vq-500k/eval-full-anonymizer-*`。
不需要手填随机目录后缀，不自动挑选“最新”结果，不合并不同运行的数据。
只处理已有生成清单或 WER 清单的目录；所有选中目录先校验，再加载模型。
不自动包含 inpainting 诊断，需要时用完整路径显式指定。

GPU 默认为物理 GPU1；沿用
`/data/liaolinghan/envs/f3va/bin/python`。可用 `F3_PY` 覆盖 Python 路径，
用 `UTMOS_DEVICE=cpu` 改为 CPU。此脚本无需训练权重。

支持的输入：

| 输入 | 比较条件 |
| --- | --- |
| TTS probe 目录或 `generated.json`，旁边需有 `config.json` | original / generated |
| TTS 诊断目录或 `diagnostic.json` | original / vocos / ema_inpaint / online_inpaint，train/dev 分别统计 |
| F3-VA 的 `wer-robust.json` 或 `wer.json` | 该文件记录的全部音频条件，例如 original / oracle_mel / original_speaker / anonymized |

目录内同时存在多个清单时，优先 generated.json，其次 diagnostic.json，
最后 wer-robust.json / wer.json。也可直接指定需要的 JSON。
对于 F3-VA，输入已有 WER JSON；单独的 render.json 尚不能定位原音频。
绝对音频路径必须在运行机器上存在，相对路径按 JSON 所在目录解析。

指定单个目录的例子（历史记录中的 LibriSpeech test-clean 全量匿名器评估）：

```bash
EVAL_DIR=/data/liaolinghan/audio_anonymization/runs/dit-600-joint-vq-500k/eval-full-anonymizer-test-clean.QWW4hC
bash run_f3va_utmos.sh "$EVAL_DIR"
```

此历史路径是否仍然存在，以服务器 `--discover` 的实际输出为准。

使用固定的 `tarepan/SpeechMOS:v1.2.0` / `utmos22_strong` 接口：
https://github.com/tarepan/SpeechMOS 。首次执行需要联网下载模型代码和权重，
缓存到 `$ROOT/cache/torch-utmos`，后续重复使用。已有 f3va 环境需可导入
torch、匹配版本的 torchaudio、numpy、soundfile；缺少 soundfile 时可执行：

```bash
/data/liaolinghan/envs/f3va/bin/python -m pip install soundfile
```

逐条整句评分：多通道取均值，重采样到 16 kHz，不裁剪、不补零、不做响度归一化。
不会自动降级为其他模型。文件缺失、生成哈希不符、配对不全、空音频、
NaN/Inf 或模型加载错误均停止执行，不会跳过样本后仍给出成功结果。

结果默认写入评估目录下的 `utmos22/`：

- `utmos.json`：逐条分数、各条件均值/样本标准差/中位数、与同 ID 原音的平均分差。
- `utmos.csv`：逐音频明细，含 ID、条件、分数、时长、采样率、音频哈希。
- `config.json` / `progress.json`：配置和已完成记录。中断后执行同一命令继续。

更换音频、设备、软件版本、脚本或种子时，使用新的输出目录，例如：

```bash
UTMOS_OUTPUT="$EVAL_DIR/utmos22-new" bash run_f3va_utmos.sh "$EVAL_DIR"
```

仅核对文件、配对与已有生成哈希，不加载模型、不写结果：

```bash
python evaluate_f3va_utmos.py --input "$EVAL_DIR" --dry-run
```

UTMOS 是自动预测的自然度分数，不等同于人工 MOS，也不直接评估匿名强度。
诊断 inpainting 的分数包含复制的真实前缀；不能当作完整 TTS 生成质量。
本次交付仅验证数据适配、统计、断点恢复等脚本逻辑；当前环境没有服务器音频、
PyTorch 或 UTMOS 权重，尚未实际运行 UTMOS 模型推理。
