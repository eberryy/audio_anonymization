# 发布前清单

已完成：统一 README、CPU 案例浏览、四组真实样例、结果分析页面、CLI/GPU 适配入口、资产打包／SHA256、部署说明和本地验证。

尚未完成，不能在最终报告中隐去：

- [ ] 服务器运行 `scripts/package_runtime_assets.py`，上传资产包及 `.sha256`。
- [ ] 将真实 URL／提取码填入 README 和 docs/ASSETS.md。
- [ ] 全新 GPU 环境安装后运行 `bash scripts/smoke_inference.sh`，试听新生成的四组音频，归档日志。
- [ ] 网页上传同一输入实际运行一遍；验证无实体和失败两种提示。
- [ ] 若提交要求云端整套模型，按 docs/DEPLOYMENT.md 完成部署并记录访问方式和一次真实推理。
- [ ] 将 GPU 验证记录补入 docs/VALIDATION.md，再把 submission 合并为默认分支交付。

研究分支和原服务器实验资产均保留；合并前不改变默认分支。
