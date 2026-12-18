# 下游推理示例

两段输入均来自 [LibriSpeech ASR corpus](https://www.openslr.org/12/) 的 test-clean，© 2014 Vassil Panayotov，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。将 FLAC 转为单声道 16 kHz PCM16 WAV，英文原文补充了大小写与标点。

- `6930-75918-0009.wav` 是识别输入。`asr.json` 记录四份转写及逐词对齐，选择这条样本用于观察人名等词的识别差异。
- `6930-75918-0002.wav` 是提示音。`tts.json` 记录提示音原文、另拟的目标句、权重指纹和参数。其余四个 WAV 均由各组 F5-TTS Small 合成，已移除提示部分，不能当作真实说话人的录音。

两个案例用于交互展示，不计入原研究报告的汇总结果。
