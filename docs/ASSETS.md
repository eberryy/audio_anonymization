# 推理资产：导出、传输、校验

下载入口尚待上传填写；不要把“缺少下载入口”误写成助教可以直接完成 GPU 推理。

## 在现有服务器导出

先拉取 `submission` 分支（可放独立目录）。执行以下命令读取原资产并生成新包，不改变原实验目录：

```bash
/data/liaolinghan/envs/f3va/bin/python scripts/package_runtime_assets.py \
  --root /data/liaolinghan/audio_anonymization \
  --output /data/liaolinghan/audio_anonymization/delivery/runtime \
  --archive
```

输出 `delivery/runtime/`、`delivery/runtime.tar.gz` 和对应 `.sha256`。目录已存在时会停止，恢复导出时应检查已有包或使用新的输出目录。

脚本先检查所有必需文件和 checkpoint，再开始复制。DiT 必须为 step 379000，speaker 必须为 step 470900。两个 checkpoint 仍保留其原始内容，未自动删减训练状态；因此体积可能偏大。包内 `manifest.json` 对每个文件记录大小和 SHA256。

如果 CTC 缓存在其他位置，用 `--torch-home /actual/torch/cache`；该目录中应有 `hub/checkpoints/wav2vec2_fairseq_base_ls960_asr_ls960.pth`。如果权重不在默认实验路径，用 `--dit` 和 `--speaker` 指向正确 best。

## 包内布局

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

上传 runtime 包前核对各上游模型的再分发许可。需要限制分发的资产应按上游授权方式单独取得，manifest 保留相同布局与校验规则。

## 助教获取后

将压缩包和 `.sha256` 放在同一目录，Linux 可先执行 `sha256sum -c runtime.tar.gz.sha256`；Windows 可用 `Get-FileHash` 比对。然后解压到仓库 `assets/` 并运行：

```bash
python -m submission_app verify-assets assets/runtime
```

**发布前仍需填写：云盘 URL、提取码、压缩包大小、压缩包 SHA256、上传日期。**这些值必须来自实际导出结果。
