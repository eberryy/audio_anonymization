# Windows GPU 推理指南

模型可以直接在 Windows 上运行，无需安装 WSL。如果只想试听已有案例和查看实验结果，双击仓库根目录的 [demo.html](../demo.html) 即可。以下步骤用于处理新录音，或在网页上运行 ASR 识别和 TTS 合成。

## 1. 安装推理环境

准备好 Git、Python 3.10 和带有可用驱动的 NVIDIA 显卡。安装时需要联网。打开 PowerShell，切换到包含 `README.md` 的仓库根目录，依次执行以下命令。

```powershell
$python310 = py -3.10 -c "import sys; print(sys.executable)"
powershell -ExecutionPolicy Bypass -File .\scripts\setup_submission.ps1 -Python $python310
```

如果没有安装 Python 启动器 `py`，可将第一行换成 `$python310 = 'C:\path\to\python310\python.exe'`，把路径改为本机 Python 3.10 的实际位置。

安装脚本会创建两个独立环境 `.venv-f3-win` 和 `.venv-seca-win`，安装适配 CUDA 12.1 的 PyTorch 和 TorchAudio 2.5.1，并获取与 Linux 安装脚本相同版本的 F5-TTS 源码。脚本会在首次安装时生成 `configs/local.json`，已有配置会保留。

如果指定的 Python 环境已装好支持 CUDA 的 PyTorch 和 TorchAudio 2.5.1，可以在安装命令末尾加上 `-ReuseTorch`。两个子环境会复用现有软件包，其他依赖仍安装在各自的子环境中。

## 2. 下载并解压权重

从[权重下载页](ASSETS.md)获取所需压缩包。以下命令假设压缩包放在仓库根目录。已经解压过的包可以跳过。

**录音匿名化**需要核心包。解压后应能看到 `assets\runtime\manifest.json`。

```powershell
New-Item -ItemType Directory -Force -Path .\assets | Out-Null
tar -xzf .\runtime.tar.gz -C .\assets
```

**ASR 识别与 TTS 合成**还需要下游模型包。解压后，`assets\downstream\` 与 `assets\runtime\` 应在同一级目录。

```powershell
tar -xzf .\downstream.tar.gz -C .\assets
.\.venv-f3-win\Scripts\python.exe -m submission_app verify-assets assets/downstream
```

## 3. 检查环境并启动网页

```powershell
.\.venv-f3-win\Scripts\python.exe -m submission_app doctor --probe
```

确认输出中的 `inference_ready` 为 `true`，再启动本地服务。如果检查失败，请先查看失败项，并核对 `configs/local.json` 中的 `f3_python`、`seca_python` 和 `asset_root`。相对路径以 `configs\` 为起点。

```powershell
.\.venv-f3-win\Scripts\python.exe -m submission_app serve
```

保持 PowerShell 窗口运行，在浏览器打开 [http://127.0.0.1:7860](http://127.0.0.1:7860)。在「实际推理」页上传英文 WAV。使用 SECA 时，还需填写与录音匹配的英文原文。结束演示后，在终端按 `Ctrl+C` 停止服务。

## 4. 用命令行生成四组对照音频

也可以直接运行仓库自带的英文示例。如果网页服务仍在运行，请另开一个 PowerShell 窗口并切换到仓库根目录。

```powershell
.\.venv-f3-win\Scripts\python.exe -m submission_app infer `
  --audio examples/tumulty-savage/01_ground_truth.wav `
  --text "Failing to secure this, she went daily to mr Tumulty's office asking if he himself would not intercede for her." `
  --mode all --output runs/windows-first
```

每次运行请使用新的输出目录。打开 `runs\windows-first\result.zip`，即可取得原音、F3-VA、SECA、F3-VA → SECA 四份 WAV 和 `result.json`。可在 `edits` 字段查看实体替换记录。

各模型阶段在独立进程中依次运行，离线读取权重包中的模型。数据集和 Flair 的临时缓存写入任务目录旁的 `.model-cache` 目录。

## 兼容性与验证范围

- F3-VA 固定使用 Transformers 4.51.3。已用 `output_loading_info=True` 核对，未发现缺失、多余或形状不匹配的参数。
- 已在 Windows 上测试 TorchAudio 的原生 CUDA 强制对齐操作 `torchaudio.functional.forced_align`。
- 在已测试的 PCM16 WAV 流程中，pydub 提示缺少 ffmpeg 不影响运行。如果其他工具或音频格式依赖 ffmpeg，请另行安装。
- 本机实测使用已有的 Python 3.10 和 CUDA 版 PyTorch，两个子环境复用这些依赖。安装脚本已通过 PowerShell 语法检查，全新 Windows 系统上的从零安装尚未独立验证。

[查看实测耗时、显存与验证范围](VALIDATION.md) · [返回 README](../README.md)
