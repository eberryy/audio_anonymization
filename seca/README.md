# SECA 论文方法复现

流程：英文音频／转写 → Flair 实体检测 → WikiAnn 同类型、同词数替换 → CTC 强制对齐 → F5-TTS 局部编辑。支持人工转写与 ASR 级联路径，可独立运行，不需要 F3-VA 权重。配置见 CONFIG.json，实现对照见 PAPER_ALIGNMENT.md。

## 安装

Ubuntu 22.04、Python 3.10、CUDA GPU。先安装 git、python3-venv、libsndfile1、ffmpeg，然后运行：

    cd seca
    bash setup_seca.sh

脚本准备推理依赖、固定提交的 F5-TTS、Flair、Vocos、WikiAnn 和 Wav2Vec2。资源版本记录在 models/seca/assets.json。F5-TTS 使用 --no-deps 安装，仅准备本流程需要的推理依赖，不安装其 Web 界面和训练工具。

## 运行

输入 JSONL 每行包含唯一 id、audio、text，可选 speaker。audio 为相对音频根目录的路径，text 为英文转写。LibriSpeech 可直接生成清单：

    .venv/bin/python prepare_librispeech.py /path/to/LibriSpeech/test-clean input.jsonl
    bash run_seca_eval.sh input.jsonl /path/to/LibriSpeech/test-clean runs/seca-gt all gt
    bash run_seca_eval.sh input.jsonl /path/to/LibriSpeech/test-clean runs/seca-asr all asr

all 或 0 处理完整清单，正整数限定输入条数。每次使用新的输出目录。实体选择种子 SECA_SEED 默认 20261125，语音生成种子 SECA_RENDER_SEED 默认 2026，均记录于 run_config.json。

生成音频与处理清单位于 audio/；未编辑记录通过清单引用原音。plans.jsonl 保存实体计划。wer.json 和 summary.json 是 Wav2Vec2 快速诊断，正式 WER 使用 Whisper 评估。

## 正式评估

    .venv/bin/python -m pip install -r requirements-eval.txt

准备 Whisper-large-v3、SpeechMOS v1.2.0 源码和 UTMOS22 Strong 缓存权重，然后运行：

    .venv/bin/python seca_compare.py /path/to/LibriSpeech/test-clean runs/seca-gt/audio/results.jsonl runs/seca-asr/audio/results.jsonl runs/whisper-utmos.jsonl --whisper /path/to/large-v3.pt --utmos-repo /path/to/SpeechMOS-1.2.0

输出逐条预测及汇总 JSON。ASR 与人工转写无法自动对齐的记录，可通过 seca_rescore_review.py 输入核对参考文本重算。seca_content_privacy.py 提供 BERT 内容验证。

## 导出给下游训练

    .venv/bin/python seca_export.py runs/seca-gt/audio/results.jsonl /path/to/LibriSpeech/test-clean exported-asr

导出包含音频、manifest.jsonl 和 export.json。文本对应编辑后的音频，路径相对导出目录。失败或待核对转写记录列入 exclusions；退出码 2 表示不完整。ASR 路径可用 --review-references reviewed.json 传入核对文本。

队友生成的 F3-VA WAV 可用 prepare_seca_from_f3.py 与同 ID 转写配对，再输入本流程。SECA 本身不训练 F3-VA 或下游 ASR。

## 验证结果与来源

本轮 WikiAnn 配置在 test-clean 的 480 条输入上，Whisper-large-v3 WER 为 GT 3.40%、ASR 3.48%，UTMOS 为 4.007／4.006。详细结果见 results/README.md。

论文：Anonymization, Not Elimination: Utility-Preserved Speech Anonymization，arXiv:2604.17000v1。LibriSpeech：https://www.openslr.org/12 ，CC BY 4.0。F5-TTS 源码提交：600e5fdfbf319f84735557aca80a7aaf60d487e6。
