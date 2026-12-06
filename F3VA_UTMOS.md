# F3-VA 表 IV：补测 UTMOS

只评测已有 F3-VA 表 IV 音频：LibriSpeech test-clean / test-other、LibriTTS test-clean / test-other。
复用 DiT best（379k）和全量匿名器 best（470900）的既有渲染。脚本不重新生成音频，也不重新运行 Whisper。

服务器拉取后执行：

```bash
cd ~/src/audio_anonymization
git switch f3va/full-training
git -c core.sshCommand="ssh -i /home/liaolinghan/.ssh/github_audio_anonymization -o IdentitiesOnly=yes -o HostName=ssh.github.com -p 443" \
  pull --ff-only git@github.com:eberryy/audio_anonymization.git f3va/full-training
CUDA_VISIBLE_DEVICES=1 bash run_f3va_utmos.sh --all-existing
```

默认 ROOT 为 `/data/liaolinghan/audio_anonymization`。仅搜索其下：

| 数据子集 | 相对 ROOT 的目录匹配 |
| --- | --- |
| LibriSpeech test-clean | `runs/dit-600-joint-vq-500k/eval-full-anonymizer-test-clean.*` |
| LibriSpeech test-other | `runs/dit-600-joint-vq-500k/eval-full-anonymizer-test-other.*` |
| LibriTTS test-clean | `runs/dit-600-joint-vq-500k/eval-full-anonymizer-libritts-test-clean.*` |
| LibriTTS test-other | `runs/dit-600-joint-vq-500k/eval-full-anonymizer-libritts-test-other.*` |

每个目录优先选 wer-robust.json，缺少时选 wer.json。复用清单中的 ID 和音频路径，读取 original / oracle_mel / original_speaker / anonymized 条件。
每句至少需要 original 和 anonymized，其余条件须在同一子集中完整配对。不自动选择最新目录，不合并不同运行，终端会打印实际路径。
这些仍是原先的固定 probe 子集，不代表整个测试集。

仅列出找到的清单：

```bash
bash run_f3va_utmos.sh --discover
```

也可指定单个 F3-VA 目录或 WER JSON（下面是历史记录中的 test-clean 路径，是否仍存在以服务器为准）：

```bash
bash run_f3va_utmos.sh /data/liaolinghan/audio_anonymization/runs/dit-600-joint-vq-500k/eval-full-anonymizer-test-clean.QWW4hC
```

沿用 `/data/liaolinghan/envs/f3va/bin/python`，F3_PY 可覆盖。UTMOS_DEVICE=cpu 可选 CPU；CUDA_VISIBLE_DEVICES 按当前卡占用设置。
首次运行需联网下载模型代码和权重，缓存到 `$ROOT/cache/torch-utmos`。需匹配版本的 torch / torchaudio，以及 numpy / soundfile。

固定 `tarepan/SpeechMOS:v1.2.0` 的 `utmos22_strong`，接口来源：https://github.com/tarepan/SpeechMOS 。
逐条整句评分，多通道取均值后重采样到 16 kHz；不裁剪、不补零、不做响度归一化。
文件缺失、配对不全、空音频或非有限数据均停止，不跳过失败样本后报告成功。

结果写入各评估目录的 utmos22/：

- utmos.json：逐条分数、各条件均值/样本标准差/中位数、相对同 ID 原音的平均分差。
- utmos.csv：逐音频明细，含 ID、条件、分数、时长、采样率、哈希。
- config.json / progress.json：配置和断点，原命令可继续。

更换输入、设备、软件版本或脚本后，已有结果会拒绝混用。
指定新输出目录需搭配单个输入：`UTMOS_OUTPUT=/新输出目录 bash run_f3va_utmos.sh /单个评估目录`。

UTMOS 是自动预测的自然度分数，不等于人工 MOS，也不评估匿名强度。
本地验证覆盖目录筛选、配对、统计和续跑；真实模型推理仍需服务器执行。
