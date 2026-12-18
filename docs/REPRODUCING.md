# 复运行与完整实验索引

## 核心推理与网页

`python -m submission_app verify-demo` 可检查随附的四份匿名化对照音频。该命令和 `serve` 不导入 PyTorch。`infer` 使用独立配置的 F3／SECA Python，顺序运行，日志写入本次输出目录。每次使用新目录，不静默覆盖历史结果。

默认接受 0.5–30 秒、8–96 kHz 的单声道或双声道 PCM16 WAV，网页上传上限为 12 MiB。预处理对左右声道取均值并重采样为 24 kHz 单声道。GT-text SECA 需要匹配的英语转写。特征提取使用 HuBERT hidden layer 24、RMVPE voiced semitone median normalization、原始尺度 192 维 CAM++。重建使用两个 best、midpoint 16、weight −0.5 和本地 Vocos。

## 研究脚本索引

[返回 README](../README.md) · [推理权重](ASSETS.md) · [验证记录](VALIDATION.md)

以下命令和研究文档都以仓库根目录为工作目录。Python 入口集中在 [research/](../research/)，Bash 启动脚本在 [research/scripts/](../research/scripts/)。例如，运行 `python research/train_dit_joint_vq.py --help` 可查看训练参数。

| 任务 | 实验说明 | 主要入口 |
| --- | --- | --- |
| F3-VA 声学模型与匿名器 | [试训、模型配置与推理](research/F3VA_REPRODUCTION.md) | [全量特征](../research/prepare_f3va_full.py) · [Joint VQ](../research/train_dit_joint_vq.py) · [声纹匿名器](../research/train_speaker_anonymizer.py) |
| 录音直接评估 | [Table IV 音质](research/F3VA_UTMOS.md) | [A-EER](../research/evaluate_f3va_aeer.py) · [WER](../research/evaluate_f3va_wer.py) · [UTMOS](../research/scripts/run_f3va_utmos.sh) |
| ASR 训练 | [原始与匿名数据](research/F3VA_ASR.md) · [加入 SECA](research/F3VA_SECA_ASR.md) · [四组汇总](research/TABLE3_COMPLETION.md) | [F3-VA](../research/scripts/run_f3va_asr.sh) · [SECA](../research/scripts/run_seca_asr.sh) · [汇总](../research/complete_table3_asr.py) |
| ASR 评估 | [声纹验证](research/F3VA_ASR_AEER.md) · [四组 WER 与隐私](research/F3VA_SECA_ASR_EVAL.md) | [评估脚本](../research/scripts/run_seca_asr_eval.sh) |
| ASR 排查 | [稳定性](research/F3VA_ASR_STABILITY.md) · [训练诊断](research/F3VA_ASR_DIAGNOSTICS.md) | [诊断脚本](../research/scripts/run_f3va_asr_diagnostics.sh) |
| TTS 训练 | [F5-TTS Small](research/F3VA_TTS.md) · [加入 SECA](research/F3VA_SECA_TTS.md) | [F3-VA](../research/scripts/run_f3va_tts.sh) · [SECA](../research/scripts/run_seca_tts.sh) |
| TTS 小样本检查 | [生成检查](research/F3VA_TTS_PROBE.md) · [诊断](research/F3VA_TTS_DIAGNOSTICS.md) · [两组指标](research/F3VA_TTS_TABLE3_METRICS.md) | [生成](../research/scripts/run_f3va_tts_probe.sh) · [诊断](../research/scripts/run_f3va_tts_diagnostics.sh) · [打分](../research/scripts/run_tts_table3_metrics.sh) |
| TTS 四组评估 | [完整测试列表](research/F3VA_TTS_FULL_EVAL.md) · [训练数据隐私](research/F3VA_TTS_PRIVACY4.md) | [效用](../research/scripts/run_tts_full.sh) · [隐私](../research/scripts/run_tts_privacy4.sh) |
| SECA 独立分析 | [方法与运行](../seca/README.md) · [结果](../seca/results/README.md) | [级联评估](../seca/run_seca_eval.sh) |

研究脚本沿用 Linux 实验环境。文档中的服务器路径、GPU 编号和运行记录为原实验配置。部分脚本会检查代码版本和输入清单，旧任务若提示配置已改变，请保留原输出并使用新目录。

历史脚本有 `ROOT`、`F3_PY`、`SECA_PY` 等服务器默认值；在新服务器运行前按各脚本的环境变量覆盖。交付版单句入口通过 `configs/local.json` 配置，避免依赖原服务器用户名和目录。

部分早期 pilot／全量数据准备脚本依赖历史的 `features/` 基线，此目录未放入干净交付树。如需试训，请在没有同名 `features/` 目录的独立副本中取回研究分支的特征。

```bash
git fetch --depth 1 origin f3va/full-training
git restore --source FETCH_HEAD -- features
```

核心推理和网页不依赖这些 pilot 特征；上传音频的特征会按需提取。

## 网页推理说明

下游页面共用 `seca_python`。四组 TTS 使用相同的生成帧数。提示音和生成段合计须在 3–40 秒内。延长时长可能引入停顿或重复，正式评估使用默认估算。

Windows 上若 CUDA 合成进程以 `0xC0000409` 退出，服务会在新进程中用相同输入和种子重试一次。两次记录均写入 `pipeline.log`。识别或合成时可勾选「仅用 CPU」，只对本次请求生效。

## 评估复运行的资产范围

核心包用于匿名化，`downstream` 包提供下游推理权重。重算 WER 还需固定 Whisper large-v3，UTMOS 需 SpeechMOS v1.2.0；SECS 需官方 WavLM-large speaker-verification 权重，A-EER 需 SpeechBrain ECAPA，C-EER 需该语料的 BERT attacker 与冻结协议。

完整 TTS 下游复评还需要保留训练状态的四个 200k EMA checkpoint 和官方 1127-pair 固定测试列表。完整训练需要另外准备原始数据，并按研究文档安装 F5／icefall 环境。

可先在原服务器使用既有完整数据／权重重算，导出整个结果目录；保留 config、protocol、per-utterance 与模型哈希。网页读取 `results/published.json`，更新它必须对应实际完成的报告，不应通过调整展示数值模拟重算。

## 结果解释

- Table III 的 Original/Ground Truth 是原始语料训练的模型；真实录音另列参考。
- A/C-EER 评价训练语料的可链接性，SECS 则评价生成语音跟随新的同说话人 prompt。
- Table IV 使用各测试子集的固定抽样队列，不代表完整子集。
- bootstrap 的区间以说话人为聚类，单 checkpoint／单合成 seed，不覆盖重训方差；未做多重比较校正。
- 不将固定方向下超过 50% 的 EER 解读为普适匿名保证；不将 NER 无实体／无候选解释为所有 PII 均已消除。
