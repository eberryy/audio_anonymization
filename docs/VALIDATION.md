# 交付验证记录

## 本次可执行的检查

本地 Windows 环境没有 PyTorch／模型权重／CUDA 推理依赖。该环境可以验证：标准库 CLI、案例哈希与 WAV、网页接口、结果汇总与渲染数据、路径及输入校验、任务状态和模型阶段编排。

2026-12-16 已完成：

- `python -m unittest discover -s tests_submission -v`：12 项通过，覆盖真实案例哈希／标签、资产损坏、WAV 时长与截断、路径边界、HTML 转义、无配置状态、共用编辑计划与阶段顺序、HTTP 路由、跨来源请求、失败时不替换成示例。
- `python -m submission_app verify-demo`：4 个实际 WAV 校验通过，均为 24 kHz、151919 帧（约 6.33 秒）。
- `node --check submission_app/web/app.js`：语法检查通过。
- 本地浏览器实际打开案例页和结果页，核对播放器／实体高亮、ASR/TTS 切换、A/C-EER 切换和两个图表的布局与数值。

模型阶段编排测试使用替身进程，不能据此声称 GPU 模型推理通过。不要将保存案例试听描述为新包装 GPU 链已实测通过。

## 仍需原 GPU 服务器执行

1. 导出 runtime 并核验两个 best 的 step。
2. 用新环境运行 `doctor --probe`。
3. CLI `infer --mode all` 和网页上传各执行一次，核对音频、转写目标与实体位置。
4. 在全新浅克隆目录重复安装和推理，记录依赖 freeze、耗时与资源。
5. 填写实际云盘链接，完成华为云部署验证记录。

这几项依赖未提供的服务器资产与云账号；当前不会伪造通过记录。

## 服务器首次冒烟反馈

runtime 导出成功，5.58 GiB、459 个文件；资产与 Torch／Torchaudio 2.5.1 CUDA 检查通过。实际执行到 F3-VA 阶段失败，尚需阶段日志定位；因此不标记完整 GPU 链通过。

同时发现解释器配置解析跟随 venv 符号链接，将 SECA 环境折叠为基础 F3 环境。已改为保留解释器的调用路径，并在 probe 中报告 `sys.executable`／`sys.prefix`。增加相应回归检查与子进程 traceback 透传检查后，交付测试共 14 项通过。此修复尚未确认是首次 F3-VA 失败的根因。
