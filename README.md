# F3-VA + SECA 语音匿名化实验台

本项目复现论文 [Anonymization, Not Elimination](https://arxiv.org/abs/2604.17000v1) 中的两种语音处理方法。F3-VA 改变说话人的声纹，SECA 替换英文录音中的人名等实体。我们用原始语料、两种方法单独处理的语料和先做 F3-VA 再做 SECA 的语料分别训练模型，比较语音识别（ASR）和语音合成（TTS）的表现。

**试听案例** · 下载 [demo.html](demo.html) 后双击打开。单个文件即可离线试听四组音频、查看波形、对照转写和浏览实验结果，无需 Python、GPU 或权重。

**下载权重** · [夸克网盘「1382_2069_Anonymization Not Elimination」](https://pan.quark.cn/s/5c6c5593d4a2?pwd=8AE9)　提取码 **`8AE9`**　[文件清单与校验值](docs/ASSETS.md)

| 想做什么 | 需要下载 | 入口 |
| --- | --- | --- |
| 听样例、看结果 | 仅 `demo.html` | 双击文件，打开「案例试听」或「结果与分析」 |
| 给新录音换声纹、替换实体 | `runtime.tar.gz`（4.72 GB） | 本地服务 →「实际推理」 |
| 体验全部功能，包括 4 个 Zipformer 和 4 个 F5-TTS Small | 再加 `downstream.tar.gz`（3.63 GB） | 本地服务 →「ASR 识别」和「TTS 合成」 |

## 运行本地服务

使用 `submission` 分支。已有项目副本时，直接在包含本 README 的目录执行命令。

```bash
git clone --depth 1 --single-branch --branch submission https://github.com/eberryy/audio_anonymization.git
cd audio_anonymization
```

仅浏览已保存的案例时，用 Python 3.10 或更高版本运行 `python -m submission_app serve`，打开 [http://127.0.0.1:7860](http://127.0.0.1:7860)。处理新输入需要先完成下面三步。

### 1. 安装模型环境

使用 Python 3.10。安装时需要联网，推理时从本地读取模型。F3-VA 和 SECA 分别使用独立的 Python 环境。

**Windows + NVIDIA GPU**　安装 Git、Python 3.10 和 Python 启动器 `py` 后，在 PowerShell 中执行以下命令。脚本会创建 `configs/local.json`，保留已有配置。详见 [Windows 指南](docs/WINDOWS.md)。

```powershell
$python310 = py -3.10 -c "import sys; print(sys.executable)"
powershell -ExecutionPolicy Bypass -File scripts/setup_submission.ps1 -Python $python310
```

**Ubuntu 22.04**　默认安装 CUDA 11.8 版。仅用 CPU 时，把安装命令换成 `DEVICE=cpu bash scripts/setup_submission.sh`，并在配置文件中将 `device` 设为 `cpu`。

```bash
sudo apt-get update
sudo apt-get install -y python3.10-venv python-is-python3 git ffmpeg libsndfile1
bash scripts/setup_submission.sh
cp -n configs/inference.example.json configs/local.json
```

### 2. 解压权重

打开分享文件夹时，夸克可能要求登录。以下命令假设压缩包已下载到仓库根目录。解压后应能直接看到 `assets/runtime/manifest.json`。如需运行下游模型，再解压第二个包，使 `assets/downstream/` 和 `assets/runtime/` 并列。

```bash
python -c "from pathlib import Path; Path('assets').mkdir(exist_ok=True)"
tar -xzf runtime.tar.gz -C assets
```

```bash
# 可选，启用 ASR 和 TTS
tar -xzf downstream.tar.gz -C assets
python -m submission_app verify-assets assets/downstream
```

### 3. 检查并启动

```bash
python -m submission_app doctor --probe
python -m submission_app serve
```

确认检查结果中的 `inference_ready` 为 `true`。保持终端运行，打开 [本地实验台](http://127.0.0.1:7860)。如果检查失败，先核对 `configs/local.json` 中的 `f3_python`、`seca_python` 和 `asset_root`。相对路径以 `configs/` 为起点。

## 用自己的录音做对照

上传已获授权的英文 PCM16 WAV，支持单声道或双声道、8–96 kHz、0.5–30 秒，网页上传上限为 12 MiB。默认工作目录 `runs/submission/` 会保留录音、结果和日志，演示结束后请按需清理。

| 页面 | 输入 | 如何看结果 |
| --- | --- | --- |
| 实际推理 | 录音。使用 SECA 时填写与录音匹配的英文原文 | 比较原音、F3-VA、SECA、F3-VA → SECA。没有可替换实体时，SECA 保留输入，并说明原因 |
| ASR 识别 | 同一条录音，可选填参考文本 | 比较四份转写。提供参考文本后可查看单句词错率（WER）和逐词差异 |
| TTS 合成 | 提示音、提示音原文、目标英文句子 | 听四个模型朗读同一句话。输出仅含新句子，若句尾截断可尝试延长 20% 或 40% |

ASR 和 TTS 页的分组指**训练语料的处理方式**。四个模型收到相同的新输入，便于直接比较。

<details>
<summary>用命令行生成四组匿名化对照音频</summary>

在 Bash 中运行以下命令，每次指定一个新输出目录。

```bash
python -m submission_app infer \
  --audio examples/tumulty-savage/01_ground_truth.wav \
  --text "Failing to secure this, she went daily to mr Tumulty's office asking if he himself would not intercede for her." \
  --mode all --output runs/review-first
```

打开 `runs/review-first/result.zip` 可获取四份 WAV 和 `result.json`。离线案例中 Tumulty 被替换为 Savage。单句推理使用固定输入 ID `input`，与原实验的语料 ID 不同，选出的替换词可能不同。可以在 `result.json` 的 `edits` 中核对。只做声纹匿名化时使用 `--mode f3va`，可省略 `--text`。

</details>

## 实验结果

### Table III · 匿名语料训练的下游 ASR 与 TTS 模型

| 训练语料 | ASR WER · clean ↓ | ASR WER · other ↓ | TTS WER ↓ | TTS SECS ↑ | TTS UTMOS ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 7.92% | 20.31% | 16.81% | 0.3255 | 4.0231 |
| F3-VA | 8.90% | 20.96% | 19.24% | 0.4876 | 3.6773 |
| SECA | 8.16% | 21.03% | 18.44% | 0.3208 | 3.9814 |
| F3-VA → SECA | 9.74% | 22.19% | 16.20% | 0.4840 | 3.7223 |

ASR 使用 LibriSpeech train-clean-100 训练，在完整原始 test-clean 和 test-other 上评估。TTS 使用 LibriTTS train-clean-100 中的 33,188 句（约 53.7 小时）训练，使用 200k 步 EMA 权重，在 39 位说话人的 1,127 对样本上评估。SECS 衡量合成音与提示音的说话人相似度，UTMOS 估计音质。

**隐私与效用的取舍**　与原始语料相比，组合处理后 TTS 训练语料的声纹验证等错误率（A-EER）从 0.22% 升至 57.14%，内容验证等错误率（C-EER）从 22.17% 升至 29.13%。这些结果只反映指定验证协议下的身份关联难度。组合组相对 Original 的 TTS WER 低 0.61 个百分点，95% 配对区间为 [−1.75, 0.45]，跨过零，尚不能断言组合组更好。区间按说话人聚类计算，每组只使用一个训练实例和一个合成种子。

### Table IV · F3-VA 匿名录音的质量与声纹隐私

我们用 Whisper large-v3 直接识别匿名录音并计算词错率（WER）。UTMOS 估计音质，声纹验证等错误率（A-EER）反映通过声纹识别说话人身份的难度。复现使用四个测试集中的固定子集，共 568 条录音。表中条数仅指本次复现。

| 测试集 | 条数 | 论文 A-EER ↑ | **复现 A-EER ↑** | 论文 WER ↓ | **复现 WER ↓** | 论文 UTMOS ↑ | **复现 UTMOS ↑** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LibriSpeech test-clean | 160 | 63.13% | **63.12%** | 3.01% | **3.25%** | 3.72 | **3.462** |
| LibriSpeech test-other | 132 | 55.30% | **50.76%** | 7.54% | **7.16%** | 3.68 | **3.372** |
| LibriTTS test-clean | 144 | 64.58% | **62.50%** | 2.78% | **2.59%** | 3.68 | **3.383** |
| LibriTTS test-other | 132 | 61.36% | **58.33%** | 6.36% | **5.94%** | 3.66 | **3.358** |

四组复现的 WER 与论文值相差最多 0.42 个百分点，UTMOS 均低于论文值。相同录音在匿名化前后的 UTMOS 可在[结果汇总](results/published.json)中对照。

### Table V · SECA 级联误差与内容隐私

GT-Text 使用人工转写定位待替换实体，Fully Cascaded 先用 ASR 生成转写，再定位并替换实体。两条路径都用 Whisper large-v3 识别处理后的录音，并按替换后的参考文本计算 WER。

| 处理方式 | 论文 WER ↓ | **复现 WER ↓** | 论文 UTMOS ↑ | **复现 UTMOS ↑** | 论文 C-EER ↑ | **复现 C-EER ↑** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原音（Ground Truth） | 2.48% | **2.21%** | 4.10 | **4.084** | 24.75% | **19.44%** |
| SECA（GT-Text） | 4.27% | **3.40%** | 4.06 | **4.007** | 27.03% | **24.44%** |
| SECA（Fully Cascaded） | 4.80% | **3.48%** | 4.05 | **4.006** | 26.80% | **20.00%** |

WER 和 UTMOS 覆盖 LibriSpeech test-clean 的 480 条输入，包含未发生编辑的录音。内容验证等错误率（C-EER）使用其中符合条件的 9 位说话人的 75 条探测录音。该子集与 Table III 的训练语料不同，C-EER 数值不宜跨表直接比较。

相较于 GT-Text，全级联路径的 WER 高 0.08 个百分点，UTMOS 相差 0.001。相较于原音，GT-Text 的 C-EER 提高 5.00 个百分点，全级联路径提高 0.56 个百分点。[SECA 评估明细](seca/results/README.md)另列了两条路径共同编辑的 69 条录音的结果。

[完整结果与来源](results/published.json) · [复现实验与评估协议](docs/REPRODUCING.md) · [本机验证记录](docs/VALIDATION.md)

## 代码与文档

| 目录 | 内容 |
| --- | --- |
| [submission_app/](submission_app/) · [configs/](configs/) | 网页、命令行、推理进程与配置模板 |
| [examples/](examples/) · [results/](results/) | 配对音频、[下游样例](examples/downstream/README.md)、转写与实验汇总 |
| [scripts/](scripts/) · [requirements/](requirements/) | 环境安装、打包、离线页面导出与依赖 |
| [research/](research/) · [research/scripts/](research/scripts/) | 数据准备、训练、评估、诊断与 Bash 入口 |
| [seca/](seca/README.md) | 独立的 SECA 实现与实验说明 |
| [tests/](tests/) · [docs/](docs/REPRODUCING.md) | 应用与研究测试、[部署说明](docs/DEPLOYMENT.md)、[第三方来源与许可](docs/THIRD_PARTY.md) |

在仓库根目录运行 `python -m unittest discover -s tests -q` 执行测试（需要 NumPy）。更新案例、结果或网页后，用 `python scripts/export_demo.py` 重新生成离线页面。
