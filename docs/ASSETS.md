# 推理权重与校验

[打开夸克网盘「1382_2069_Anonymization Not Elimination」](https://pan.quark.cn/s/5c6c5593d4a2?pwd=8AE9)　提取码 **`8AE9`**　[返回安装步骤](../README.md)

| 压缩包 | 字节数 | 解压后的清单 | 内容 |
| --- | ---: | --- | --- |
| `runtime.tar.gz` | 4,720,139,486 | `assets/runtime/manifest.json` | F3-VA、SECA 和两者串联所需的模型与资源 |
| `downstream.tar.gz` | 3,632,825,631 | `assets/downstream/manifest.json` | 四个 Zipformer、四个 F5-TTS Small 及配套词表、声码器等 |

两个压缩包合计约 8.35 GB（7.78 GiB，夸克页面显示为 7.8G），解压后文件合计约 9.63 GB。若保留下载文件，请为两者预留至少 18 GB，Python 环境、缓存和运行输出需要额外空间。

## 下载后如何核对

以下 SHA256 来自打包时保存的同名 `.sha256` 文件。可用它们检查下载是否完整。

```text
2cb6c58fb3bb6803099b94526c95dedcf3e84e0a349e78df11e7e976f6de8c4b  runtime.tar.gz
46dcbed291b070d6d2d7fc822aa638a6e1d09731b8bccc257d37a806ad903d95  downstream.tar.gz
```

在下载目录执行 Linux 命令 `sha256sum runtime.tar.gz downstream.tar.gz` 或 PowerShell 命令 `Get-FileHash runtime.tar.gz,downstream.tar.gz -Algorithm SHA256`。只下载核心包时，去掉第二个文件名及分隔符即可。

解压到仓库的 `assets/` 后，从仓库根目录执行以下命令。第二条仅在安装下游模型时需要。

```bash
python -m submission_app verify-assets assets/runtime
python -m submission_app verify-assets assets/downstream
```

若找不到清单，检查是否多了一层目录，例如 `assets/runtime/runtime/`。使用自定义路径时，`configs/local.json` 的 `asset_root` 应指向包含核心清单的 `runtime/` 目录。下游模型固定从它旁边的 `downstream/` 读取。两个包均用于推理，完整训练和评估还需准备[语料与评估模型](REPRODUCING.md)。

## 核心包目录

| 路径 | 用途 |
| --- | --- |
| `checkpoints/dit-best.pt` | 联合 VQ＋DiT，自训练，step 379000 |
| `checkpoints/speaker-best.pt` | 自训练 embedding anonymizer，step 470900 |
| `models/f3/{hubert,rmvpe,campplus}/` | 内容、音高、声纹特征提取 |
| `models/upstream/{rvc,3D-Speaker}/` | 对应特征提取器的固定源码与许可；不带 `.git` |
| `seca/models/seca/` | 预训练 F5 编辑器、Flair NER |
| `seca/models/vocos/` | 两条推理链使用的本地 Vocos |
| `seca/datasets/wikiann/` | 英语实体候选池 |
| `torch/hub/checkpoints/` | 预下载的 Wav2Vec2 CTC 对齐模型 |
