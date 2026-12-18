# 华为云部署与验收

本文件是操作说明，不表示云端已经部署或已提供访问地址。

## 部署

1. 使用 Ubuntu 22.04 实例。GPU 环境需安装兼容 PyTorch CUDA 11.8 wheel 的 NVIDIA 驱动。CPU 环境可用 `DEVICE=cpu bash scripts/setup_submission.sh` 安装。两者复用同一份 runtime 包。
2. 浅克隆 `submission`，按 README 安装两个模型环境；从[夸克网盘](ASSETS.md)取得 runtime 包并核验。如需 ASR 与 TTS，同时下载 downstream 包。
3. 在 `configs/local.json` 中设置 `device` 为 `cuda` 或 `cpu`。CPU 默认使用 4 个线程。执行 `python -m submission_app doctor --probe` 检查两个环境的 PyTorch、设备可见性和资产。
4. 先用 CLI 的 `--mode all` 完成一次真实输入输出，检查实体替换和四个 WAV，再启动网页。

```bash
python -m submission_app serve --host 127.0.0.1 --port 7860
```

默认仅本机访问，助教可以通过 SSH 转发：`ssh -L 7860:127.0.0.1:7860 user@server`，再访问本地 7860。该标准库服务器用于课程展示，不含用户认证；不要直接无限制暴露上传推理端口到公网。若课程需要公共 URL，使用带 HTTPS／访问控制的反向代理，并限制允许访问的来源。

CPU 部署仍需验证 SECA 与组合推理。用含可替换人名的样本，检查 `result.json` 中的设备、各阶段耗时和非空 `edits`，试听两份含替换的输出。仅检查文件数无法排除无实体时复制原音的情况。记录整次请求的耗时，包含启动和权重校验开销。

可用 `python scripts/benchmark_cpu.py --threads 4` 在已有环境中测量仓库示例。脚本单独创建 CPU 配置，不修改网页默认设备。在输出目录检查 `profile.json`，其中总时间包含资产校验。启动环境装有 `psutil` 时，每 0.2 秒取进程树 RSS 之和，报告采样峰值。共享内存可能重复计入，短时峰值也可能漏采。

## 部署范围

runtime 覆盖 F3-VA、SECA 和串联处理。SECA 使用 Wav2Vec2 做强制对齐，使用预训练 F5-TTS Base 编辑音频，要求输入与音频匹配的英文转写。

在 runtime 同级解压 downstream，运行 `python -m submission_app verify-assets assets/downstream`。在 ASR 页换一条录音、TTS 页改一句目标文本，分别运行四组，确认显示「本次推理」，下载两份 ZIP 并检查 `result.json` 中的权重哈希与输出。页面初始显示的已保存样例只能验证浏览功能。

## 发布前记录

- 实际实例类型、CPU 线程数或 GPU／驱动、Python／Torch 版本、启动命令和访问方式。
- 云端 `doctor --probe` 输出、一次新输入的 `result.json`、四个输出与日志。
- 典型输入耗时、内存及适用时的显存测量。
- 在助教验收期间保留服务或可重复启动入口，完成后按需停止实例，避免持续计费。
