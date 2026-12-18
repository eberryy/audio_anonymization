# SECA / F3-VA + SECA 的下游 ASR 对照

接口审核基于队友 `seca/reproduction` 的 `7f8584387b8a23a30faa398f73b9e9fb67939644`。该版本只新增 `seca/`，与训练分支没有同文件冲突。本次保留该目录的原始源码及 SOURCE_HASHES，不改队友的算法实现；新增运行、断点恢复和 ASR 数据适配入口。

## 已确认的接口

| 阶段 | 输入 | 输出及注意事项 |
|---|---|---|
| `prepare_librispeech.py` | LibriSpeech split | JSONL：唯一 `id`、相对根目录的 `audio`、`text`、`speaker` |
| `seca_plan.py` | 清单、WikiAnn、Flair | `text` 是底稿，`edited_text` 是替换后的文本；`edits` 包含字符位置、原词和替换词 |
| `seca_render.Aligner.align` | 波形、采样率、底稿、edits | 原句对应音频中的时间边界，必须在实际待处理波形上重新对齐 |
| `seca_render.Editor.render` | 波形、采样率、目标文本、时间边界、seed | F5-TTS 编辑后 24kHz 波形；不假定与输入采样率一致 |
| 原生 `seca_export.py` | 处理 results、音频根目录 | 音频 + manifest.jsonl + export.json；训练必须使用导出 `text`，不能继续用旧转写 |
| `prepare_seca_from_f3.py` | 原始清单、平铺 F3 WAV | 只导出目录里已存在的 WAV，允许子集；因此不能单独证明全量覆盖 |

原生结果中的 `no_entity`、`no_supported_replacement` 是正常直通，应保留原音和原转写。`failed` 等状态不能当作正常直通，更不能静默删句。MISC 及无可用候选的实体保留在计划的 unreplaced_entities 中，因此有计划不等于全部 PII 已脱敏。

## 本轮实验口径

仍使用完整 LibriSpeech train-clean-100 的 28,539 个 ID，不使用正在下载的 LibriTTS。新增两组均从随机初始化训练 Zipformer，复用现有 ASR 的原始 dev/test、500 BPE、seed=2026、FP32、LR=0.015、30 epochs、3 倍速扰、SpecAugment 和无 MUSAN 配置。

本轮采用 **GT-text SECA** 控制实验：只在原始人工转写上做一次 NER/替换规划，两个条件共用相同计划和目标文本。组合顺序明确为 **F3-VA → SECA**，用已经生成的原生速率 F3-VA WAV 作为编辑输入，再对齐并编辑。它复用了队友提供的组合接口，不把相反顺序或 fully-cascaded ASR→NER 实验当作已经验证。

与 F3-VA 原文相比仍是 100h 缩小规模实验；文中的组合名称不构成本文已经核验其完整执行顺序和所有超参的证据。若研究 SECA→F3-VA，需要从编辑后音频重新提取 HuBERT/F0/CAM++，不能复用编辑前语音的内容特征。

## 服务器准备

从 `submission` 仓库根目录运行，使用随附的 `seca/`。SECA 依赖安装在独立 `f3va-seca` 环境，F5 编辑器使用队友指定的 `600e5fdf...`，与 TTS 从零训练源码分开。

```bash
cd ~/src/audio_anonymization
bash research/scripts/run_seca_asr.sh setup
bash research/scripts/run_seca_asr.sh inputs
bash research/scripts/run_seca_asr.sh plan
bash research/scripts/run_seca_asr.sh labels
```

setup 会下载 F5-TTS Base 预训练编辑器、Flair、WikiAnn、Vocos 与 CTC 模型；这些权重不在 Git 分支中，也与从零训练 TTS 的数据准备不同。若队友能提供现有权重，按 `seca/README.md` 对应布局放置并保留 assets.json，可复用资产。setup 对 Torch/torchaudio 加版本约束，避免 SECA 新依赖升级已工作的 F3/ASR 环境。实际安装及 GPU 导入还需服务器验证。

inputs 严格核对已有 F3-VA export 完成标记和全量 ID；plan 调用队友原生规划器。规划中断只重做 NER 阶段，保留中断文件；不把半截 plans.jsonl 当作完整计划。

labels 在生成前把目标转为现有 ASR 所用的大写字符形式，统一弯引号、分解拉丁重音、将非词标点转为空格，保留原始替换目标以便追溯，并检查同一 BPE 的 `<unk>`。数字或无法自动规范的非拉丁名字需要核对，不会直接删字再当真值。问题写入 `$ROOT/datasets/asr100-seca-work/label-review.json`，存在问题就暂停，不进入 GPU 编辑阶段。这里不训练新词表，以保持与已有原始/F3-VA ASR 对照的词表一致。

若检查失败源于替换候选的数字、文字形式或词表覆盖，在 **尚未开始编辑音频** 时可执行：

```bash
bash research/scripts/run_seca_asr.sh repair-labels
```

该入口从最初使用的本地 WikiAnn Parquet 导出候选池，不重新下载或重跑 NER。只对不兼容的替换词重新选择 **同实体类别、同原始词数** 且 ASR 可覆盖的候选，固定种子；同句其他合法替换、全部输入 ID、原始转写和 NER 字符边界保持。它不会保留原 PII 冒充成功，也不将数字随意转成猜测的发音。

这里对候选池增加了下游词表兼容约束，是明确的实现选择，可能改变少量替换词的分布。原计划完整备份为 `plans.before-label-repair-<hash>.jsonl`，逐条变更、前后 SHA、WikiAnn/词表/适配器摘要记入 `label-repair.json`；两组使用相同的新计划。若存在原始转写、计划一致性问题或无兼容候选，整批修改不应用，原因记入 `label-repair-attempt.json`。已有渲染进度时拒绝修改计划，以防混用标签与音频。

## 先少量编辑，再完整导出

先各做 8 条真正包含实体替换的样本，输出即保留在后续正式导出目录：

```bash
bash research/scripts/run_seca_asr.sh render-seca --limit 8
bash research/scripts/run_seca_asr.sh render-f3va-seca --limit 8
```

检查计划、目标文本和音频后，不带 limit 继续全量：

```bash
bash research/scripts/run_seca_asr.sh render-seca
bash research/scripts/run_seca_asr.sh render-f3va-seca
bash research/scripts/run_seca_asr.sh prepare-seca
bash research/scripts/run_seca_asr.sh prepare-f3va-seca
```

render 直接使用队友的 Aligner/Editor；重启或 tmux 中断后重跑同一命令，会复用成功记录和 WAV，只处理剩余记录。最后一个 JSONL 写到一半时会保留备份并恢复已完成行。遇到对齐/生成失败立即停止，失败原因在 progress.jsonl，不用假原音补齐失败的编辑。

全量完成才写 manifest.jsonl/complete.json；未编辑句子引用现有原音或 F3 WAV，避免复制整份语料。prepare 把需要的 24kHz 编辑音频另存为 16kHz PCM16，然后提取完整三倍速扰 Fbank；它不会只选编辑过的句子训练。BPE 与原始 dev/test 直接只读链接到已有 `asr100-zipformer`。

## 独立训练

```bash
bash research/scripts/run_seca_asr.sh train-seca
# 上一组结束后再启动，默认都使用 GPU 2：
bash research/scripts/run_seca_asr.sh train-f3va-seca
```

每条命令创建新的运行目录，训练器沿用已通过原始/F3-VA 实验的审计入口；在第 12k 更新检查声学利用，若检查未过会保留 checkpoint 并暂停。最佳完整原始 dev loss 对应 `best-valid-exact.pt`，最终正式解码仍是原始完整 test-clean/test-other。不要用 SECA 的 Wav2Vec2 快速诊断 WER 代替这个下游结果，也不要用已有原始 ASR 权重初始化新组。

为了复用原训练器的续训和解码接口，新数据目录内采用名为 `original/` 的兼容目录；实际处理条件明确记录在 `data.json.condition`，`original` 这个目录名不表示其音频未经处理。训练进程的 manifest-dir 指向对应新数据目录。

若训练中断，使用之前输出的训练目录内 `last.pt` 或原生 checkpoint 续跑，选择新的输出目录。例：

```bash
ASR_PY=/data/liaolinghan/envs/f3va-asr/bin/python
CUDA_LIB_DIRS=$("$ASR_PY" research/f3va_asr_runtime.py)
export LD_LIBRARY_PATH="${CUDA_LIB_DIRS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDA_VISIBLE_DEVICES=2 "$ASR_PY" -u research/audit_f3va_asr_training.py continue \
  --variant original --icefall "$ROOT/tools/icefall" \
  --data-dir "$ROOT/datasets/asr100-seca" \
  --resume /absolute/path/to/previous/train/last.pt \
  --out-dir /absolute/path/to/new/continuation \
  --base-lr 0.015 --num-epochs 30 --seed 2026
```

对应组合组把 data-dir 改为 `asr100-f3va-seca`。实际模型、优化器、scheduler、sampler 与数据指纹由既有训练器校验；不能把别组 checkpoint 混入。

## 输出位置与验证范围

| 路径（相对 `$ROOT`） | 内容 |
|---|---|
| `datasets/asr100-seca-work` | 输入、共享替换计划、标签检查 |
| `datasets/asr100-seca-work/seca`、`f3va_seca` | 两组编辑 WAV、逐句状态、完整训练清单 |
| `datasets/asr100-seca`、`asr100-f3va-seca` | 两组独立 ASR 数据、Fbank、配置与完成标记 |
| `seca-assets` | SECA 权重/数据资产，源码中的 models/datasets 链接到这里 |
| `runs/seca-asr-logs` | 每阶段追加日志 |
| `runs/asr100-seca.*`、`asr100-f3va-seca.*` | 新训练结果 |

当前做了静态接口核对、SECA 原始源码校验、CPU 标签/ID/中断恢复测试及已有相关回归测试。没有在本地运行 Flair/F5-TTS CUDA、实际 Fbank 导出或新组 ASR 训练；服务器输出才构成运行证据。组合后仍需补测自己的 A-EER/C-EER，不能沿用 F3-VA-only 的隐私数值。
