# F3-VA 下游 TTS：LibriTTS train-clean-100 成对实验

目的：分别用原始、匿名训练音频，从随机初始化训练两个 F5-TTS，比较生成语音的可懂度、音色相似度和质量。真实 normalized 转写不变，不用 Whisper 生成训练标签。两个模型独立训练，不相互迁移权重。

这是缩小规模的实验，不是论文 554h 全量复现。用户选择 LibriTTS `train-clean-100`；名称沿用源 LibriSpeech 划分，不代表有 100 小时 LibriTTS。脚本读取 33,236 条原始记录，按官方条件保留 0.4–30 秒，打印实际条数和小时数。LibriTTS 与 LibriSpeech 切句不同，不能用 ASR 的 28,539 句或其特征代替。

## 固定实现和配置

- 官方实现：SWivid/F5-TTS，commit `e37d1844d5f9d0aa3e8f83bdea4ca84728afe3ac`；不修改其跟踪文件。
- 官方 `F5TTS_v1_Small.yaml`：DiT dim=768、18 层、12 heads、text_dim=512、ff_mult=2、4 个文本 ConvNeXt 层；从零初始化，不下载 F5-TTS 预训练权重。
- 选择 Small 是单卡实验配置。F3-VA 原文没有公布 F5-TTS 的版本、模型大小及全部超参，因此不能宣称与原文逐项一致。
- 单张 4090，默认物理 GPU 1（按当前卡分配，SECA/ASR 用 GPU 2）；BF16、激活重计算；24kHz、100 mel、hop=256、FFT/window=1024。混合精度使用官方 Accelerate，不改 CFM 目标、mask/CFG dropout、AdamW 或 EMA。
- 单次前向预算 6,000 mel 帧，最多 16 句，梯度累积 8 次，有效预算约 48,000 帧/更新。这里的 frame 不是音频采样点。
- LR=7.5e-5，warmup=2,000 更新，之后按官方线性衰减。**目标 686 epochs**，来自官方 LibriTTS Small 配置；缩小数据、有效 batch 和 warmup 是明确的实验差异。总更新数由实际动态批次计算，写入配置，启动前检查 warmup 小于总更新。
- 每 500 更新保存 `model_last.pt`，每 2,000 更新额外保留 checkpoint，滚动保留最近 3 个。每次 last 保存时，用固定 16 条原始 dev-clean 音频监控 CFM loss。
- 两组同一训练 ID、转写、精确时长、词表、模型初始 seed、batch/schedule；词表仅由训练转写产生。原始 dev-clean 说话人与训练说话人不重叠。

686 epochs 只是固定学习率计划的终点，不意味着建议现在连续跑完。先执行下文同一训练的 1,000 更新暂停命令，用实际速度评估预算；这 1,000 更新保留全部训练状态，不是丢弃后重跑的测速。更换学习率、目标 epoch、batch 等配置要用新实验目录。

## 服务器准备

在现有 repo 的 `f3va/full-training` 分支运行，不重新 clone 本项目。建议在 tmux 中执行。

```bash
cd ~/src/audio_anonymization
git switch f3va/full-training
git -c core.sshCommand="ssh -i /home/liaolinghan/.ssh/github_audio_anonymization -o IdentitiesOnly=yes -o HostName=ssh.github.com -p 443" \
  pull --ff-only git@github.com:eberryy/audio_anonymization.git f3va/full-training

bash run_f3va_tts.sh audio
bash run_f3va_tts.sh setup
bash run_f3va_tts.sh features
bash run_f3va_tts.sh vocos
bash run_f3va_tts.sh export
bash run_f3va_tts.sh prepare
```

`audio` 下载 SLR60 的 train-clean-100（约 7.7GB 压缩包）与 dev-clean（约 1.2GB），按 OpenSLR MD5 验证。默认使用官方列出的中国镜像；断网重跑同一命令，从 `.part` 续传；支持旧 curl，TLS 错误 35 也会重试。不关闭证书验证。切换镜像：

```bash
bash run_f3va_tts.sh audio --mirror https://openslr.elda.org/resources/60
```

`setup` 固定官方代码版本，单独创建 `f3va-tts` 环境，继承现有 Torch/CUDA，不改 F3-VA/ASR 环境。只装训练依赖，不安装 Gradio、torchcodec 或 bitsandbytes。训练导入检查通过后保存 `tts-freeze.txt`。本地没有可用 CUDA 训练环境，服务器上的依赖和显存实测仍需由本阶段确认。

`features` 复用现有 HuBERT/RMVPE/CAM++ 和完全相同的特征提取方法，但为 LibriTTS 新切句重新提取。该步骤和 `export` 占 GPU。特征约为数十 GB 量级，另需原始音频、匿名 WAV 和多个训练 checkpoint 的空间；实际占用以运行结果为准。

`export` 用已选定的 DiT best（379k）和全量 speaker best（470900），w=-0.5、midpoint 16 步、FP32、seed=2026、固定 Vocos revision。直接输出 24kHz mono PCM16；只允许最多 40ms 的帧尾补齐/裁剪，逐句匹配原始长度。与 ASR 的 16kHz 导出分开存储。完成的 WAV 会校验并复用，未完成的文件原子替换。

export 强制离线加载 Vocos，因此首次运行前需执行 `vocos` 阶段。该阶段先检查当前 Hugging Face 缓存，缺失时联网解析固定 revision `e7e2fcf` 并缓存 config.yaml / pytorch_model.bin，再验证同一短 revision 能离线查到这两个文件。仅有另一个 HF_HOME、main 或完整 SHA 对应的缓存不保证短 revision 查找成功。可在同一 shell 中设置 `HF_ENDPOINT=https://hf-mirror.com` 后运行；`vocos` 与 `export` 必须使用相同 HF_HOME/HF_HUB_CACHE。它不改变特征、checkpoint 或生成配置；若已经停在 Vocos 缓存错误，只需 `vocos`、`export`、`prepare`，无需重跑 features。

`prepare` 校验所有成对 WAV，写官方 `raw.arrow`、`duration.json` 和共用字符词表，保留大小写及 normalized 标点。会记录选样、源音频、权重、代码及输出清单摘要，防止续跑混用资产。

## 训练与续跑

先启动原始组的同一正式计划，保存后在第 1,000 更新暂停：

```bash
bash run_f3va_tts.sh train-original --stop-after-updates 1000
```

检查终端中的实际 ETA、`status.json`、`loss.jsonl` 和 `dev-loss.jsonl`。CFM dev loss 只监控优化和泛化，不代表已经能生成可懂语音。后续还要用生成音频和独立识别器确认质量。

增大绝对暂停位置即可续跑，例如：

```bash
bash run_f3va_tts.sh train-original --stop-after-updates 10000
# 已决定跑完整计划时：
bash run_f3va_tts.sh train-original
```

不要同时启动上述两条命令。命令自动从对应组的 `model_last.pt` 恢复；恢复模型、AdamW、学习率调度、EMA、已完成 update 及 Python/NumPy/Torch/CUDA RNG 状态，官方 sampler 跳过已完成批次。DataLoader 多进程预取可能影响随机数消耗顺序，不保证跨中断逐位一致。

原始组验证配置可用后，匿名组从随机初始化单独启动，使用相同总目标和暂停位置：

```bash
bash run_f3va_tts.sh train-anonymized --stop-after-updates 1000
# 相同配置下继续：
bash run_f3va_tts.sh train-anonymized --stop-after-updates 10000
```

不能把原始组 checkpoint 复制进匿名组。两组独立目录的锁可阻止误启动同组，但不会自动排队不同组；同一张卡请顺序执行。

## 资产位置

以下均相对 `$ROOT`，默认根目录沿用已有服务器配置：

| 资产 | 路径 | 功能 |
|---|---|---|
| 原始语料/转写 | `datasets/LibriTTS/train-clean-100`、`dev-clean` | 训练、固定原始 dev 监控 |
| 新提取特征 | `datasets/f3-libritts100/features` | 仅用于生成匿名训练音频 |
| 匿名语料 | `datasets/tts100-anonymized/wav` | 24kHz，逐句成对 |
| F5 数据 | `datasets/tts100-f5` | 两组 Arrow/duration、共用词表、清单 |
| 官方源码 | `tools/F5-TTS` | 固定版本，不修改 |
| 训练输出 | `runs/tts100-f5-small/{original,anonymized}` | 权重、配置、训练/dev loss、状态 |
| 完整日志 | `runs/tts100-logs/<phase>.log` | tee 追加，tmux 上滑丢失也可读取 |

可用 `TTS_EXP_DIR` 指定新实验父目录，`F5` 指定官方代码目录；训练阶段 `--epochs` 等选项必须两组一致。配置不同会拒绝写入已有实验。`model_last.pt` 通过临时文件原子替换，检测到非有限损失/梯度时停止，不继续污染权重。

梯度裁剪沿用 Accelerate 1.2.1 自己的反缩放/裁剪接口，再检查返回的总梯度范数是否有限；不能向该接口传入 Torch 的 `error_if_nonfinite` 关键字。非有限范数仍会在 optimizer.step 之前停止。

早期脚本因这个关键字在首次更新前退出。修复版只对该已知旧代码 SHA、配置其余字段完全相同、且目录中没有 checkpoint/loss/status 等训练记录的实验自动迁移配置，保留 `config.before-accelerate-clip-fix.json` 和 `config-migration.json`，可直接在原目录重新执行 1,000 更新命令。已有训练记录、未知脚本版本或参数变化仍拒绝自动迁移，不需要删掉准备好的数据。

## 后续正式评估接口

按 F5-TTS 官方评估流程，给两个模型相同的**原始**参考音频、参考转写和待合成文本，生成语音后比较 WER、SECS/SIM、UTMOS。不能用匿名参考音频评估一组、原始参考音频评估另一组。

官方库提供 LibriSpeech-PC test-clean cross-sentence 固定清单，现有原始 LibriSpeech test-clean 可复用。官方 SIM 使用 WavLM speaker model，与我们 A-EER 的 ECAPA 是不同评估器；WER 使用 faster-whisper large-v3，现有 OpenAI Whisper `.pt` 不能直接当成 CTranslate2 权重。UTMOS 也有独立模型依赖。这些生成及评分入口在官方 `src/f5_tts/eval/README.md`；当前提交准备的是训练闭环，没有把未运行的生成评测报告成结果。

TTS 训练语料 A-EER 要在这批 LibriTTS 原始/匿名音频上另建配对试验，不能沿用 ASR100 的 58.17%。F3-VA-only 不编辑文本，也不把未测的 C-EER 填成论文数值。

## 验证范围与来源

已做 Python 编译、CLI 参数检查与 CPU 协议测试，覆盖 24k/16k 区分、成对时长/文本、截断 WAV、curl35 断点续传与校验、配置/模型状态恢复约束、更新预算、训练音频变更检测。没有在本地实际跑 CUDA、服务器依赖安装或 F5-TTS 收敛测试。

- 原论文：https://arxiv.org/html/2604.17000v1 （训练规模、从零训练、评估目标）
- 官方训练与 LibriTTS 配置：https://github.com/SWivid/F5-TTS/tree/e37d1844d5f9d0aa3e8f83bdea4ca84728afe3ac/src/f5_tts
- 官方数据与 MD5：https://www.openslr.org/60/

