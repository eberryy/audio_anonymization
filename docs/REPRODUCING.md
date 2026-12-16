# 复运行与完整实验索引

## 核心推理与网页

README 的 `verify-demo`／`serve` 不导入 PyTorch。`infer` 使用独立配置的 F3／SECA Python，顺序运行，日志写入本次输出目录。每次使用新目录，不静默覆盖历史结果。

输入限制为 0.5–30 秒、单声道 PCM16 WAV，GT-text SECA 需要匹配的英语转写。采用原始提取变换：HuBERT hidden layer 24、RMVPE voiced semitone median normalization、原始尺度 192 维 CAM++。重建使用两个 best、midpoint 16、weight −0.5 和本地 Vocos。新的单句 UI 包装不重新训练模型。

## 保留的研究入口

| 实验 | 文档与入口 |
| --- | --- |
| F3-VA 全量训练 | `F3VA_REPRODUCTION.md`、`prepare_f3va_full.py`、`train_dit_joint_vq.py`、`train_speaker_anonymizer.py` |
| 直接录音评估 / Table IV | `evaluate_f3va_aeer.py`、`evaluate_f3va_wer.py`、`evaluate_f3va_utmos.py`、`F3VA_UTMOS.md` |
| ASR 四条件训练 | `F3VA_ASR.md`、`F3VA_SECA_ASR.md`、`complete_table3_asr.py` |
| ASR 隐私 | `F3VA_ASR_AEER.md`、`F3VA_SECA_ASR_EVAL.md`、`evaluate_seca_ceer.py` |
| TTS 四条件训练 | `F3VA_TTS.md`、`F3VA_SECA_TTS.md` |
| TTS 全测试列表 | `F3VA_TTS_FULL_EVAL.md`、`evaluate_tts_full.py`、`run_tts_full.sh` |
| TTS 四条件隐私 | `F3VA_TTS_PRIVACY4.md`、`evaluate_tts_privacy4.py`、`run_tts_privacy4.sh` |
| SECA 独立级联分析 | `seca/README.md`、`seca/run_seca_eval.sh`、`seca/results/` |

历史脚本有 `ROOT`、`F3_PY`、`SECA_PY` 等服务器默认值；在新服务器运行前按各脚本的环境变量覆盖。交付版单句入口通过 `configs/local.json` 配置，避免依赖原服务器用户名和目录。

部分早期 pilot／全量数据准备脚本依赖历史的 `features/` 基线，此目录未放入干净交付树。需要复运行这些旧入口时，可在独立训练目录取回研究分支中的特征：

```bash
git fetch --depth 1 origin f3va/full-training
git restore --source FETCH_HEAD -- features
```

核心推理和网页不依赖这些 pilot 特征；上传音频的特征会按需提取。

## 评估复运行的资产范围

runtime 包仅覆盖核心匿名化，不包含所有评估模型。重算 WER 还需固定 Whisper large-v3，UTMOS 需 SpeechMOS v1.2.0；SECS 需官方 WavLM-large speaker-verification 权重，A-EER 需 SpeechBrain ECAPA，C-EER 需该语料的 BERT attacker 与冻结协议。

完整 TTS 下游复评还需要四个 200k EMA checkpoint 和官方 1127-pair 固定测试列表。完整训练需要另外准备原始数据，并按研究文档安装 F5／icefall 环境。不要把“核心推理资产包”描述成“包含全部训练与评估资产”。

可先在原服务器使用既有完整数据／权重重算，导出整个结果目录；保留 config、protocol、per-utterance 与模型哈希。网页读取 `results/published.json`，更新它必须对应实际完成的报告，不应通过调整展示数值模拟重算。

## 结果解释

- Table III 的 Original/Ground Truth 是原始语料训练的模型；真实录音另列参考。
- A/C-EER 评价训练语料的可链接性，SECS 则评价生成语音跟随新的同说话人 prompt。
- Table IV 使用各测试子集的固定抽样队列，不代表完整子集；样本数见 JSON。
- bootstrap 的区间以说话人为聚类，单 checkpoint／单合成 seed，不覆盖重训方差；未做多重比较校正。
- 不将固定方向下超过 50% 的 EER 解读为普适匿名保证；不将 NER 无实体／无候选解释为所有 PII 均已消除。
