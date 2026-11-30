# SECA 实现与论文核对

核对依据为 Anonymization, Not Elimination: Utility-Preserved Speech Anonymization，arXiv:2604.17000v1 的 III-C、V、VI-C、表 I 和表 V。论文网址为 https://arxiv.org/abs/2604.17000 。以下结论对应当前代码，可用于课程报告和代码审查。

## 与论文方法一致的部分

使用 Flair ner-english-large 检测实体，CTC 强制对齐定位音频，F5-TTS 做条件语音编辑。提供人工转写和 ASR 级联两个入口。WikiAnn 模式按实体类别与词数选择替换内容。语音生成阶段调用预训练模型。SECA 输出与修改后的目标文本共同导出，供下游训练。

## 实现差异和公开信息不足

| 项目 | 论文描述 | 当前实现及影响 |
| --- | --- | --- |
| 实体类别 | PER、LOC、ORG、MISC | Flair 可检测四类，但 WikiAnn 候选只有 PER/LOC/ORG，MISC 未替换。计划保留 detected_entities 与 unreplaced_entities，明确记录 unsupported_type。 |
| 候选来源 | WikiAnn | 仅使用 WikiAnn。 |
| 长度匹配 | 同类型、同长度，未明确长度单位 | 当前长度按英文词数计算，没有按字符、音素或发音时长匹配。属于实现选择。 |
| 文本大小写 | 没有说明大小写恢复方法 | 当前对全大写 LibriSpeech 转写使用 sentence case。它会影响人名识别，已观察到漏检。 |
| ASR/对齐器 | ASR 和 CTC 对齐，未完全指定前端模型 | 当前使用 TorchAudio Wav2Vec2 base 960h。该模型既用于级联识别，也用于快速诊断 WER，二者可能产生相关误差。 |
| F5-TTS 与声码器 | F5-TTS 局部编辑 | 使用固定源码提交、F5TTS_v1_Base 权重及 Vocos 24kHz，32 步、CFG 2、固定时长。论文未披露完整版本与采样配置。 |
| 编辑边界 | 对齐敏感片段并编辑 | 使用原 CTC 对齐边界，不扩展窗口。 |
| 波形拼接 | 描述局部编辑，未明确波形拼接算法 | 把包含原音上下文与编辑片段的整段 Mel 经 Vocos 合成，不做原音波形拼接。 |
| 候选一致性 | 未公开逐实体选择策略 | 按种子、语句 ID 和实体位置选择替换；不建立跨句固定匿名身份映射。 |
| 补充 NER 与地点传播 | 论文使用 Flair | 仅使用 Flair；无补充 NER 或重复地点传播。 |

当前仅提供 WikiAnn 候选与原始边界的流程配置。

## 评估差异

| 项目 | 论文 | 当前证据 |
| --- | --- | --- |
| 数据和覆盖范围 | 表 V 为 LibriSpeech test-clean | 固定 480 条输入。GT 实际编辑 75 条，级联 73 条。69 条共同编辑样本用于配对汇总，未覆盖完整 test-clean。 |
| WER 评测器 | Whisper-large-v3 | seca_compare 使用同款模型及英文 normalizer，beam 5、temperature 0。论文未明确所有解码参数。seca_check 的 Wav2Vec2 得分只作快速诊断。 |
| 参考文本 | 编辑策略下的可懂度评估 | 以人工转写为底稿应用实体替换。ASR 误识别导致 24 条参考无法自动映射，已有单人核对文本。排除版和人工复核版都保留。 |
| 音质 | UTMOS | 使用 SpeechMOS v1.2.0 UTMOS22 Strong，逐条评分。论文未公开足够模型细节确认完全相同。全 480 条含大量原样通过样本，应优先报告共同编辑子集。 |
| 重复实验 | 五个推理随机种子并平均 | 当前音频只做一轮。五次 C-EER 重采样复用同一生成音频与训练后的 BERT，它们不是五次匿名化实验。 |
| 内容攻击者 | BERT 说话人分类器，LibriSpeech/LibriTTS 文本 | 缩减训练，seen 为 2140 条/40 人，unseen 为 4742 条/59 人，使用 pooled embedding 余弦评分。训练规模、特征选择和超参不等同论文。 |
| 内容验证协议 | 含 PII 样本，按说话人 enrollment，正负配对含性别平衡 | 已检测并编辑的 75 条中构建 9 人、每次 36 对、5 个重采样种子的协议。enrollment 与 probe 语句互斥。当前使用 ROC 上最近 FAR/FRR 交点的均值近似 EER。样本少、同源章节相关性及选样偏差限制结论。 |
| 实体隐私 | PII 处理与 C-EER | 精确文本命中不等于听觉残留。Whisper 读回和单人转写标注仍需更大规模人工审查。 |
| 下游可利用性 | Zipformer/F5-TTS/Emotion2Vec 训练 | 本分支交付数据接口和导出，不包含已经完成的下游训练结果。ASR 训练由队友执行。 |

## Git 交付范围

SECA 在 seca/ 子目录独立使用。保留父分支历史和原有 F3 文件，提交只包含 SECA 新增目录。所有模型、录音、特征、密钥和个人配置排除出提交。模型下载版本由 models/seca/assets.json 记录。新建空白云机的安装尚未完成从零验收，真实音频回归复用现有 V100 依赖。
