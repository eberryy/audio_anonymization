# F3-VA 单卡复现

## 在 4090 上运行

以下命令从仓库根目录运行。请先按[复现实验指南](../REPRODUCING.md)恢复试训用的 `features/`，推理包不含这些 NPZ。下面的命令使用 Python 3.10 或 3.11 和 PyTorch 2.5.1 CUDA 11.8。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements/training.txt
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.is_bf16_supported())"

# 两个模型独立训练。DiT 使用原始 CAM++ embedding 作条件。
CUDA_VISIBLE_DEVICES=0 python -u research/train_dit.py \
  --steps 2000 --eval-every 100 --out-dir runs/dit-pilot

CUDA_VISIBLE_DEVICES=0 python -u research/train_speaker_anonymizer.py \
  --epochs 5000 --eval-every 100 --out-dir runs/speaker-pilot
```

要先试跑几步，可在对应命令上追加 `--stop-after 4` 并改用空的输出目录。该选项保留原定 OneCycleLR 计划，在第 4 步额外验证和保存。DiT 默认每次送入两句，累积四个 microbatch 后更新参数。若遇到显存不足，可改为 `--batch-size 1 --grad-accum 8 --activation-checkpointing`，有效 batch 仍为 8。改变 microbatch 会改变随机噪声和时间采样的顺序。每次运行使用独立输出目录。

| 输出 | 内容 |
| --- | --- |
| `loss.png` | train/dev 损失曲线。DiT 分别显示总损失、flow MSE 和 VQ MSE |
| `metrics.csv` | 每次更新的训练损失、实际学习率和定期开发损失，DiT 额外记录开发集占用的码字数 |
| `config.json` | 运行参数、模型规模、数据量和 PyTorch 版本 |
| `last.pt` / `best.pt` | 最近一次验证和验证损失最低时的模型权重，可直接用于导出音频 |

DiT 两份 checkpoint 约占 0.91 GiB，原子替换时还会临时多出一份。DiT 默认计划是论文的 500,000 次更新，上面的试训命令明确缩到 2,000 步。Speaker anonymizer 按论文用 batch 128、5,000 epochs，交接训练集刚好 128 句，所以每个 epoch 只有一次更新。

## 与论文一致的配置

论文以 [arXiv v1](https://arxiv.org/abs/2604.17000v1) 为准，主要对应 §III-A/B、图 2/3 和 §IV-B。

| 部分 | 实现 |
| --- | --- |
| DiT | 768 hidden、14 层、12 heads。FFN 由 ConvNeXtV2 更新替代，隐藏宽度为 2×。保留长跳连 |
| 声学条件 | 原速率 HuBERT 先做 VQ（1024 个 1024 维码字），再对齐到 Mel。语义 512 维，半音 F0 256 维，两路均经 ConvNeXtV2。局部特征与 noisy Mel 拼接，每个 DiT block 通过 AdaLN-Zero 接收时间和原 CAM++ embedding |
| DiT 训练目标 | 标准高斯至真实 Mel 的直线路径，速度目标是 `x1 - x0`。总损失为 flow MSE + VQ MSE，VQ 权重为 1 |
| Speaker anonymizer | 独立训练。输入和输出都是 192 维 CAM++ embedding。U 形宽度是 192→96→48→24→48→96→192。时间条件 192 维，MLP 替代注意力，图 3 所示每块两段带 RMSNorm 和时间调制的残差 MLP |
| 优化器 | 两边均为 AdamW 和 OneCycleLR，每次优化器更新后走一次调度，`pct_start=0.1`，其余可选的 AdamW 和 OneCycle 参数使用 PyTorch 默认值 |
| 推理 | 按式 (4)–(7) 做声纹逆向映射、归一化高斯混合、声纹前向映射及 Mel 前向生成 |

## 论文留白与本次实现决定

| 项目 | 决定与可能影响 |
| --- | --- |
| 特征来源 | 复用交接 NPZ，训练 128 句/18 人，开发 8 句/8 人，ID 和说话人均无交集。HuBERT 第 24 层、RMVPE 半音减有声帧中位数、无声帧为 0、CAM++ 192 维和 Vocos 24 kHz/100 维 log-Mel 均沿用交接提取配置。论文只明确了提取器家族和 F0 变换，未给 HuBERT 层、无声帧处理和 Mel 参数。Mel、HuBERT 和 F0 在 NPZ 中是 FP16，CAM++ 是 FP32，训练读入时均转 FP32。保留原始 Mel 和 CAM++ 数值尺度 |
| 数据规模 | 交接训练集是 LibriSpeech train-clean-100 的固定子集，开发集是 dev-clean 的 8 句。论文 DiT 使用 LibriSpeech-600。小样本覆盖和短训步数会直接影响可懂度与声纹分布 |
| 码本 | 欧氏最近邻用 FP32；码字从至多 128 条训练语音的原速率 HuBERT 帧中按 seed 采样初始化。码本由有效 HuBERT 帧上的 MSE 更新。HuBERT 已冻结，flow 梯度更新后续投影及 DiT，码字只由 VQ 项更新。未加入 EMA 或死码重启 |
| 对齐与 RoPE | 先在 50 Hz HuBERT 帧上量化，再在各自原速率上投影、卷积，最后对语义和 pitch 做线性插值。按帧中心计算时间戳，HuBERT stride 320、中心偏移 199.5 样点，RMVPE hop 160、中心偏移 0，两者均按 16 kHz 计时；Mel hop 256、中心偏移 0，按 24 kHz。两端用最近有效帧。RoPE 放在对齐后 DiT 的 Q/K 上，论文图 2 未明确旋转所作用的张量 |
| 卷积和残差 | 1D 深度卷积 kernel 7、同长零填充、LayerNorm、2× 扩张、GELU、GRN。语义和 F0 分支各一块，长跳连拼接 DiT 输入与第 14 层输出后线性投影。每句保留完整时长，mask 同时用于注意力、卷积统计、插值和损失 |
| 时间调制 | 每条样本独立采 `t ~ Uniform(0,1)` 和标准高斯噪声，使用频率基数 10,000、时间乘 1,000 的正弦编码，再经 SiLU MLP。DiT 将时间条件与投影后的 CAM++ 相加，调制层零初始化，Mel 输出头为 LayerNorm 加线性层 |
| Speaker U-Net 细节 | 每次换维用线性投影，镜像跳连相加。每段 MLP 的隐藏宽度取当前维度的 2×，激活 SiLU，时间调制为零初始化。直接学习交接 CAM++ 向量的分布，样本按 utterance 计数 |
| 参数量 | 此实现 DiT 为 122,049,124 参数，speaker flow 为 1,748,952 参数。论文表 II 对 F3-VA 报告 180M，但未分解统计范围或逐层参数。即使宏观尺寸一致，仍应把这一差异记入复现记录 |
| 单卡训练 | 峰值 LR 两边都用 1e-4，沿用交接值。论文未给峰值 LR 和 DiT batch size。DiT 为 microbatch 2、累积 4、BF16 autocast，权重、优化器状态和损失计算保持 FP32。Speaker 为 batch 128、FP32。未加入梯度裁剪或模型权重 EMA |
| Loss 和选点 | DiT 分别按有效 Mel 帧和 HuBERT 帧做全组平均，speaker flow 按 embedding 平均。默认 seed 2026。验证默认每句做 4 次独立 flow 采样并在每次验证重复同一组随机数。DiT 的 best 根据 dev 总损失，speaker 的 best 根据 dev flow MSE。Loss 选出的 checkpoint 仍需用 WER 验证 |
| ODE 和声码器 | 论文报告 16 步推理，未细分各段的步数，也未给求解器或声码器 checkpoint。这里每段各做 16 个固定步长 midpoint 步（每步 2 次速度评估）。声码器选与交接 Mel 参数相符的 `charactr/vocos-mel-24khz`，revision `e7e2fcf`。默认固定 `w=-0.5`，也可用 `--weight 0` 做纯随机声纹对照 |

## 导出语音并比较 WER

```bash
python -m pip install torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install vocos==0.1.0

CUDA_VISIBLE_DEVICES=0 python -u research/render_f3va.py \
  --dit runs/dit-pilot/best.pt \
  --speaker runs/speaker-pilot/best.pt \
  --weight -0.5 --out-dir runs/wer-pilot
```

导出目录包含 `oracle_mel/`（真实 Mel → Vocos）、`original_speaker/`（原 CAM++ → DiT → Vocos）和 `anonymized/`（替换 CAM++ → 同一个 DiT → Vocos）。只验原声纹重建时，可省略 `--speaker`。同一 utterance 的两种 DiT 生成共用初始 Mel 噪声。导出以 FP32 积分，将 24 kHz 单声道波形写成 PCM16，并打印超出 PCM 范围的样点数。

现有 8 条开发 NPZ 没有原音或参考文本。可以按文件名从 LibriSpeech dev-clean 找到对应 FLAC 和每章 `*.trans.txt`。用同一个 ASR（论文信号级 WER 用 Whisper-large-v3）、同一套文本规范化和同一批参考，逐项比较原音、真实 Mel 重合成、原声纹重建和匿名重建。全组 WER 用编辑总数除以参考总词数。前两项用于量化声码器及预提取 Mel 的影响，原声纹重建和匿名重建的差值才反映更换声纹后的额外影响。8 句用于定位试训问题，论文 WER 对照需要相同的数据规模和评估协议。

在渲染环境中安装 WER 评估依赖后运行。`--dev-clean` 指向解压后的 `LibriSpeech/dev-clean`，里面直接包含说话人子目录。若服务器没有该目录，可从 [OpenSLR 的 LibriSpeech 页面](https://www.openslr.org/12/) 下载 `dev-clean.tar.gz`。

```bash
python -m pip install openai-whisper==20250625 soundfile==0.13.1

CUDA_VISIBLE_DEVICES=0 python -u research/evaluate_f3va_wer.py \
  --renders runs/wer-pilot \
  --dev-clean /path/to/LibriSpeech/dev-clean \
  --model large-v3
```

脚本按 `render.json` 的 utterance ID 检查完整配对，然后把所有音频转换为 16 kHz 单声道，用 Whisper 英语转写和 Whisper 英文文本规范化打分。默认写入 `runs/wer-pilot/wer.json`，其中包含各路的整体 WER、逐条参考和识别文本。首次运行会下载模型权重，`--download-root` 可指向已有缓存，`--model` 也可指定本地 Whisper 权重。
