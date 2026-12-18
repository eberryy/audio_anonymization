# F3-VA 下游 ASR：LibriSpeech 100h 原始／匿名训练对照

这是 Table III 的缩小规模对照：训练集为完整 `train-clean-100`（28,539 句），
不是原论文的 960h。只包含 F3-VA，不包含 SECA 内容编辑。
两份 Zipformer 均从随机初始化训练；测试是完整原始 test-clean/test-other，
使用 Zipformer 的识别结果计算 WER，不使用 Whisper 给训练数据生成标签。

固定 DiT `runs/dit-600-joint-vq-500k/best.pt`（已记录为 step 379000），
speaker `runs/speaker-600-epochs2000/best.pt`（已记录为 step 470900），
`w=-0.5`、midpoint 16 步、FP32、seed 2026、Vocos revision e7e2fcf。
分词器只从 train-clean-100 的真实转写训练，两组共用同一份。
验证集为完整原始 dev-clean + dev-other；不对验证／测试音频匿名化。

## 1. 在已有服务器 checkout 内开始导出

在 tmux 中执行；所有命令中的 ROOT 默认是 `/data/liaolinghan/audio_anonymization`，
GPU 默认物理编号 2。日志自动追加到 `$ROOT/runs/asr100-logs/`。

```bash
cd ~/src/audio_anonymization
bash research/scripts/run_f3va_asr.sh export
```

按 train-clean-100 的音频 ID，从现有 600h NPZ 池选特征，绝不取排序前 28,539 条。
仅生成匿名分支，保存 16kHz mono PCM16 WAV；不生成 oracle/reconstruction。
先以 Vocos 原生 24kHz 合成，再重采样到 16kHz，与原始音频匹配样本数。
只允许最多 40ms 的尾部裁剪／补零，超过则报错。输出约 11.6GB PCM 数据。
前 10 句及每 100 句打印实际耗时和 ETA，不会为了测速重训模型或重新生成已完成音频。

导出会保存权重 SHA256、代码 SHA256、源文件路径／大小／mtime、数据选择摘要、
依赖版本。相同命令可续跑，已完成且长度正确的 WAV 会跳过；单句通过临时文件原子写入。
改变参数、权重、源文件或生成代码必须换输出目录，避免混入不同条件的训练数据。
不要同时启动两个 export；脚本使用进程锁防止重复写入。

## 2. 准备原始验证／测试集和单独的 ASR 环境

导出结束后执行：

```bash
bash research/scripts/run_f3va_asr.sh audio
bash research/scripts/run_f3va_asr.sh setup
bash research/scripts/run_f3va_asr.sh prepare
```

`audio` 检查五个 split 的完整音频／转写，已有数据不重复下载。
通常只缺 dev-other；下载断开后保留 `.part`，包括 curl 35 在内重试，
下载后按 OpenSLR 官方 MD5 检查，再解压对应 split。
可改镜像：`bash research/scripts/run_f3va_asr.sh audio --mirror https://openslr.elda.org/resources/12`。

`setup` 在 `/data/liaolinghan/envs/f3va-asr` 建立独立 venv，继承现有 F3-VA
环境的 torch 2.5.1+cu118，但依赖安装写入新环境。若现有 Python／Torch／CUDA
版本不匹配，会先报错，不修改旧环境。k2 使用官方 CUDA wheel，不能直接安装 PyPI
上与 Torch 不匹配的旧版本。环境安装清单写入该 venv 的 `asr-freeze.txt`。
安装脚本会补上匹配 CUDA 11.8 的 `nvidia-cuda-nvrtc-cu11==11.8.89`，
并在启动 k2 之前加入实际 Python 环境里的 NVIDIA／Torch 库目录。
prepare、train、decode 每次启动都会重新设置动态库搜索路径，新的 tmux 会话也适用。
若旧版本 setup 报 `libnvrtc.so.11.2` 找不到，拉取更新后重新执行 setup 即可，
无需重做数据下载或匿名音频导出。
icefall 依赖放到 `$ROOT/tools/icefall`，固定 commit
`ed16de9534d79252cac51f1729fdcee5699e9758`；这不是重新 clone 本项目。

`prepare` 使用 Lhotse 生成两套训练 cuts 和一套共享的原始验证／测试 cuts。
两组均采用原速、0.9 倍速、1.1 倍速扩增；预计算 80 维 Fbank，Lilcom 压缩存储。
这一步会使用 CPU 和额外磁盘。两组训练会保留每个 epoch 的 checkpoint，
建议额外预留约 150GB，并根据实际文件大小检查剩余空间。
原始／匿名音频长度一致，因此官方配方的 1–20s 和 token/frame 过滤规则也一致。

## 3. 两组使用同一配置训练

```bash
bash research/scripts/run_f3va_asr.sh train-original
bash research/scripts/run_f3va_asr.sh train-anonymized
```

默认完整 Zipformer2 transducer 架构，单卡 FP16、30 epoch、每批最大音频时长 200 秒，
沿用固定 icefall 版本的优化器、学习率计划和 SpecAugment。
两组均关闭 MUSAN，避免新增噪声库的下载和准备；这也是与完整官方配方的显式差异。
实际速度／显存须在服务器实测，不能把论文四卡耗时直接当作本机耗时。
不要同时在 GPU2 上跑两组。

训练每 epoch 和每 2000 batch 保存 checkpoint。相同命令自动从最后完整 epoch 续跑；
如果要从某个周期 checkpoint 续跑，可以传 `--start-batch 12345`，其中 12345
应替换为实际存在的 `checkpoint-12345.pt` 编号。继续使用同一目标 epoch 和配置。
若首批显存检查 OOM，可在两组都尚未正式训练时更换实验目录并统一减小 max-duration；
不要仅给一组改变批大小。实验配置文件会拒绝两组参数不一致。

### 出现 `grad_scale is too small` 时

这表示 FP16 GradScaler 在反复遇到非有限梯度后降到了配方的退出阈值，
不能仅凭该异常认定输入数据损坏或确定唯一根因。
固定的 icefall `icefall/err.py` 建议首先把 base_lr 从 0.045 降到 0.04。
启动器现在支持 `--base-lr`，默认仍为原配方 0.045；实际数值会写入
`experiment.json` 并强制两组一致。
此前的配置没有记录 LR，新版本不会把旧实验目录直接当作同配置续跑。

对两组进行新的 0.04 对照，保留所有已准备数据和失败实验：

```bash
export ASR_EXP_DIR=/data/liaolinghan/audio_anonymization/runs/asr100-zipformer-lr004
export ASR_LOG_DIR=/data/liaolinghan/audio_anonymization/runs/asr100-logs-lr004
bash research/scripts/run_f3va_asr.sh train-original --base-lr 0.04
bash research/scripts/run_f3va_asr.sh train-anonymized --base-lr 0.04
bash research/scripts/run_f3va_asr.sh decode-original
bash research/scripts/run_f3va_asr.sh decode-anonymized
```

新目录从随机初始化开始；不加载 `bad-model-0.pt`。
只改学习率，保持模型、精度、批时长、数据和总 epoch 不变。
这是依据官方建议的稳定性调整，是否足以解决当前数值问题仍需实测。
以后续训或解码此实验时，也要设置相同的 `ASR_EXP_DIR`。

## 4. 原始完整测试集上解码

```bash
bash research/scripts/run_f3va_asr.sh decode-original
bash research/scripts/run_f3va_asr.sh decode-anonymized
```

每组根据原始验证集 loss 选择 `best-valid-loss.pt` 对应 epoch，
调用官方 decode.py：modified_beam_search、beam 4、单 checkpoint、关闭参数平均。
不根据 test WER 选择 checkpoint；两组采用同样规则。
官方解码报告和逐句转写在 `$ROOT/runs/asr100-zipformer/<variant>/` 下，
终端完整日志在 `$ROOT/runs/asr100-logs/decode-<variant>.log`。

本地可验证输入配对、损坏文件识别、配置保护、训练续跑和命令生成：
`python -m unittest tests.experiments.test_f3va_asr`。
本地没有 CUDA/k2 运行环境；真实音频导出、Fbank 计算和 Zipformer 训练须在服务器验证。

## 上游来源

- 论文：https://arxiv.org/html/2604.17000v1
- 官方 Zipformer：https://github.com/k2-fsa/icefall/tree/ed16de9534d79252cac51f1729fdcee5699e9758/egs/librispeech/ASR/zipformer
- 官方数据准备：https://github.com/k2-fsa/icefall/blob/ed16de9534d79252cac51f1729fdcee5699e9758/egs/librispeech/ASR/local/compute_fbank_librispeech.py
- k2 对应 Torch 的 CUDA wheels：https://k2-fsa.github.io/k2/installation/pre-compiled-cuda-wheels-linux/2.5.1.html
- OpenSLR 校验值：https://www.openslr.org/resources/12/md5sum.txt
