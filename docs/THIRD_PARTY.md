# 来源、引用与许可

本项目为课程论文复现；未获得原论文作者的闭源代码。F3-VA 是依据论文与公开组件实现，SECA 使用队友提供的复现版本。当前源码基础为训练分支 `f64c34a73a92c8b07ec49e93cbb32ffe85088957`。

| 组件 | 上游与固定来源 |
| --- | --- |
| 论文 | https://arxiv.org/abs/2604.17000v1 |
| SECA 编辑器 F5-TTS | https://github.com/SWivid/F5-TTS ，commit `600e5fdfbf319f84735557aca80a7aaf60d487e6` |
| 下游 F5-TTS | 同上，commit `e37d1844d5f9d0aa3e8f83bdea4ca84728afe3ac` |
| HuBERT | https://huggingface.co/facebook/hubert-large-ll60k |
| RMVPE 上游代码 | https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI ，`81eed5e8f68b6bed1789f682fe78cdd324495afc` |
| CAM++ 上游代码 | https://github.com/modelscope/3D-Speaker ，`065629c313eaf1a01c65c640c46d77e61e9607b4` |
| Vocos | https://huggingface.co/charactr/vocos-mel-24khz ，F3-VA 使用 revision `e7e2fcf` |
| NER | https://huggingface.co/flair/ner-english-large |
| WikiAnn | https://huggingface.co/datasets/unimelb-nlp/wikiann |
| CTC 对齐 | Torchaudio `WAV2VEC2_ASR_BASE_960H` |
| ASR | https://github.com/k2-fsa/icefall |
| 试听案例来源 | LibriTTS train-clean-100，https://www.openslr.org/60/ ，utterance `3259_158083_000092_000001` |

[下游案例来源](../examples/downstream/README.md)列出了 LibriSpeech 音频的来源、授权与改动。Zipformer 推理组件保留 [icefall 许可](../submission_app/zipformer/LICENSE)。

四个匿名化对照案例 WAV 是该句的原始及本课程处理结果；对应文字、SHA256 和已记录 Whisper 转写见 `examples/catalog.json`。使用者应遵守原始数据与各模型的许可和使用条件。上游源码包中的 LICENSE／COPYING 由资产导出脚本保留。`tests/experiments/fixtures/LICENSE` 仅适用于对应测试夹具，不自动覆盖整个项目。

本交付没有替第三方代码或模型重新指定许可证，也没有承诺所有模型都可无限制再分发。自训练权重、第三方预训练模型和原始语料应分别标注来源，确认授权后再发布资产包。
