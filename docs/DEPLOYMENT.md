# 华为云部署与验收

本文件是操作说明，不表示云端已经部署或已提供访问地址。

## 部署

1. 使用 Ubuntu 22.04 NVIDIA GPU 实例，安装兼容 PyTorch CUDA 11.8 wheel 的驱动。复用训练好的 runtime 包，无需在云上重训。
2. 浅克隆 `submission`，按 README 安装两个模型环境；从已发布的云盘取得 runtime 包并核验。
3. 配置 `configs/local.json`，执行 `python -m submission_app doctor --probe`，确认 CUDA、依赖和资产均通过。
4. 先用 CLI 的 `--mode all` 完成一次真实输入输出，检查实体替换和四个 WAV，再启动网页。

```bash
python -m submission_app serve --host 127.0.0.1 --port 7860
```

默认仅本机访问，助教可以通过 SSH 转发：`ssh -L 7860:127.0.0.1:7860 user@server`，再访问本地 7860。该标准库服务器用于课程展示，不含用户认证；不要直接无限制暴露上传推理端口到公网。若课程需要公共 URL，使用带 HTTPS／访问控制的反向代理，并限制允许访问的来源。

CPU 实例只能演示保存的案例和结果；“整套模型部署”应实际配置 GPU 推理，不应以静态页面替代。

## 发布前记录

- 实际实例类型、GPU／驱动、Python／Torch 版本、启动命令和访问方式。
- 云端 `doctor --probe` 输出、一次新输入的 `result.json`、四个输出与日志。
- 典型输入耗时及显存测量；从实际运行获取，不预估写成实测。
- 在助教验收期间保留服务或可重复启动入口，完成后按需停止实例，避免持续计费。
