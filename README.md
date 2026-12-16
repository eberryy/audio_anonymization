# F3-VA + SECA：语音匿名化复现与实验台

课程项目：复现声纹匿名化 F3-VA、内容匿名化 SECA，并验证处理后的语料能否用于训练 ASR 与 TTS。

**助教快速检查：先打开案例和结果页，再配置权重执行实际推理。无需重新训练即可验证核心输入输出。**

## 1. 无 GPU 快速浏览（Windows / Linux）

需要 Python 3.10 或更新版本（本地展示端已在 3.13.2 验证）；展示端只使用标准库，无需安装 PyTorch 或前端构建工具。模型环境固定使用 Python 3.10。

```bash
git clone --branch submission https://github.com/eberryy/audio_anonymization.git
cd audio_anonymization
python -m submission_app verify-demo
python -m submission_app serve
```

浏览器打开 **http://127.0.0.1:7860**：

- **案例试听**：同一条 LibriTTS 音频的 Original、F3-VA、SECA、组合四版本，实体高亮、波形、实际 Whisper 转写和下载。
- **实际推理**：上传新的英语 PCM16 单声道 WAV、填写匹配转写，运行模型；需完成下一节配置。
- **结果与分析**：Table III／IV／V、隐私与效用图、配对置信区间、Zipformer 真实／全零输入诊断。

示例中的 **Tumulty → Savage** 是原始实验已完成的输出。案例浏览不会运行模型；实际推理不会用这个案例冒充新输出。

## 2. GPU 核心复运行（Ubuntu 22.04 / Python 3.10 / CUDA）

原始实验在 RTX 4090 上完成。交付入口已在 Windows / RTX 4060 Laptop 8GB 上实际跑通四路推理：6.33 秒样例总耗时约 83 秒，整卡峰值占用约 2.23 GiB。更长音频的资源需求尚未测定，详见 [验证记录](docs/VALIDATION.md)。Windows 安装与启动见 [Windows 指南](docs/WINDOWS.md)；以下是 Linux 安装方式。

```bash
sudo apt-get update
sudo apt-get install -y python3.10-venv git ffmpeg libsndfile1
bash scripts/setup_submission.sh
```

F3-VA 与 SECA 使用两个独立 Python 环境、顺序运行，避免破坏原训练环境。安装命令需要网络；实际推理使用本地资产并开启离线模式。

### 下载或导出权重

**云盘链接／提取码：待项目负责人上传后填写。目前不能依靠此仓库单独下载自训练权重。**

现有服务器可先使用 [资产导出说明](docs/ASSETS.md) 生成 runtime 包。包内包括两个自训练 best 权重、特征提取器、SECA 预训练编辑器、NER／WikiAnn／对齐器和 Vocos；不包括大规模训练语料。

获得 `runtime.tar.gz` 后：

```bash
mkdir -p assets
tar -xzf /path/to/runtime.tar.gz -C assets
cp configs/inference.example.json configs/local.json
# 编辑 configs/local.json：Python 路径、asset_root、GPU 编号
python -m submission_app verify-assets assets/runtime
python -m submission_app doctor --probe
```

### 对同一条输入实际生成四组结果

```bash
python -m submission_app infer \
  --audio examples/tumulty-savage/01_ground_truth.wav \
  --text "Failing to secure this, she went daily to mr Tumulty's office asking if he himself would not intercede for her." \
  --mode all --output runs/review-first
```

也可以在网页的“实际推理”页上传音频并执行。四组共享输入和实体计划；组合路径为 **F3-VA → SECA**，分别对各自波形强制对齐。

输出包含 `original.wav`、`f3va.wav`、`seca.wav`、`f3va_seca.wav`、`result.json`、`result.zip` 和阶段日志。新入口不保证复用语料 ID 时完全相同的随机替换词：单句推理 ID 为 `input`；已保存案例保留原实验结果。

SECA 默认使用用户提供的准确英语转写（GT-text）。没有可替换实体时，明确返回 `no_entity` 或 `no_supported_replacement`；不得将这种情况写成“所有隐私已消除”。只运行音色匿名化时选择 `--mode f3va`。

## 3. 实验结果与评估

| TTS 训练语料 | WER (%) ↓ | SECS ↑ | UTMOS ↑ | 训练语料 A-EER (%) ↑ | 训练语料 C-EER (%) ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 16.81 | 0.3255 | 4.0231 | 0.22 | 22.17 |
| F3-VA | 19.24 | 0.4876 | 3.6773 | 56.71 | 23.48 |
| SECA | 18.44 | 0.3208 | 3.9814 | 0.22 | 27.39 |
| F3-VA→SECA | 16.20 | 0.4840 | 3.7223 | 57.14 | 29.13 |

TTS 训练使用选定的 LibriTTS train-clean-100，33,188 条、约 53.7h；四组 F5TTS v1 Small 均独立初始化，采用 200k EMA。效用测试使用完整固定 LibriSpeech-PC cross-sentence 列表，1,127 对／39 人。A/C-EER 是独立训练语料验证协议，并非合成测试音频上的隐私分数。

组合组相对 Original 的 WER 差值为 −0.61 个百分点，95% 区间 [−1.75, 0.45] 跨零。不能据此宣称优于原始数据。单训练实例／单合成 seed、较小训练规模与攻击器范围都是本复现的限制。

完整数值、结果来源路径和限制保存在 [results/published.json](results/published.json)。它是根据已完成报告整理的可追溯汇总，不是打开网页时实时重算的指标。原始逐句报告／大规模资产需从服务器归档获取。

评估复运行、完整训练、模型设置见 [复运行指南](docs/REPRODUCING.md)。单条上传音频不计算 EER；EER 需要 enrollment／probe 和正负验证试验。

## 4. 仓库导航

| 路径 | 功能 |
| --- | --- |
| `submission_app/` | 无 GPU 展示端、命令行、隔离的推理适配层 |
| `configs/` | 可移植配置模板；个人 `local.json` 不提交 |
| `examples/` | 实际配对音频、文字与 SHA256 |
| `results/` | 已完成实验的汇总数据；网页直接读取 |
| `scripts/` | 环境安装、服务器资产打包 |
| `docs/` | 资产、复运行、部署、验证记录 |
| `seca/` | 队友提供的 SECA 实现与原始来源记录 |
| 根目录 `train_*`／`prepare_*`／`evaluate_*` | 保留的研究训练与评估入口，依赖关系不因整理而更改 |

`main` 和 `f3va/full-training` 保留实验历史；此 `submission` 分支增加交付入口，并把训练特征等大文件从当前发布目录移出。既有 Git 历史仍可能较大，可用 `--depth 1 --single-branch` 浅克隆。

```bash
python -m unittest discover -s tests_submission -v
```

## 5. 云部署与来源

[华为云部署步骤](docs/DEPLOYMENT.md) 使用同一套入口，GPU 推理与案例浏览明确区分。仓库不包含虚构的线上访问地址或部署完成声明。

论文：[Anonymization, Not Elimination: Utility-Preserved Speech Anonymization](https://arxiv.org/abs/2604.17000v1)。复现规模和部分实现／超参与原论文不同，应按 [复运行指南](docs/REPRODUCING.md) 的边界解释。

第三方代码、模型、数据的来源和许可说明见 [THIRD_PARTY.md](THIRD_PARTY.md)。仓库不转移第三方模型／数据的许可；原始来源记录与许可证随相应模块保留。
