# F3-VA ���� ASR��LibriSpeech 100h ԭʼ������ѵ������

���� Table III ����С��ģ���գ�ѵ����Ϊ���� `train-clean-100`��28,539 �䣩��
����ԭ���ĵ� 960h��ֻ���� F3-VA�������� SECA ���ݱ༭��
���� Zipformer ���������ʼ��ѵ��������������ԭʼ test-clean/test-other��
ʹ�� Zipformer ��ʶ�������� WER����ʹ�� Whisper ��ѵ���������ɱ�ǩ��

�̶� DiT `runs/dit-600-joint-vq-500k/best.pt`���Ѽ�¼Ϊ step 379000����
speaker `runs/speaker-600-epochs2000/best.pt`���Ѽ�¼Ϊ step 470900����
`w=-0.5`��midpoint 16 ����FP32��seed 2026��Vocos revision e7e2fcf��
�ִ���ֻ�� train-clean-100 ����ʵתдѵ�������鹲��ͬһ�ݡ�
��֤��Ϊ����ԭʼ dev-clean + dev-other��������֤��������Ƶ��������

## 1. �����з����� checkout �ڿ�ʼ����

�� tmux ��ִ�У����������е� ROOT Ĭ���� `/data/liaolinghan/audio_anonymization`��
GPU Ĭ��������� 2����־�Զ�׷�ӵ� `$ROOT/runs/asr100-logs/`��

```bash
cd ~/src/audio_anonymization
git switch f3va/full-training
git pull --ff-only origin f3va/full-training
bash run_f3va_asr.sh export
```

�� train-clean-100 ����Ƶ ID�������� 600h NPZ ��ѡ����������ȡ����ǰ 28,539 ����
������������֧������ 16kHz mono PCM16 WAV�������� oracle/reconstruction��
���� Vocos ԭ�� 24kHz �ϳɣ����ز����� 16kHz����ԭʼ��Ƶƥ����������
ֻ������� 40ms ��β���ü������㣬�����򱨴������Լ 11.6GB PCM ���ݡ�
ǰ 10 �估ÿ 100 ���ӡʵ�ʺ�ʱ�� ETA������Ϊ�˲�����ѵģ�ͻ����������������Ƶ��

�����ᱣ��Ȩ�� SHA256������ SHA256��Դ�ļ�·������С��mtime������ѡ��ժҪ��
�����汾����ͬ��������ܣ�������ҳ�����ȷ�� WAV ������������ͨ����ʱ�ļ�ԭ��д�롣
�ı������Ȩ�ء�Դ�ļ������ɴ�����뻻���Ŀ¼��������벻ͬ������ѵ�����ݡ�
��Ҫͬʱ�������� export���ű�ʹ�ý�������ֹ�ظ�д�롣

## 2. ׼��ԭʼ��֤�����Լ��͵����� ASR ����

����������ִ�У�

```bash
bash run_f3va_asr.sh audio
bash run_f3va_asr.sh setup
bash run_f3va_asr.sh prepare
```

`audio` ������ split ��������Ƶ��תд���������ݲ��ظ����ء�
ͨ��ֻȱ dev-other�����ضϿ����� `.part`������ curl 35 �������ԣ�
���غ� OpenSLR �ٷ� MD5 ��飬�ٽ�ѹ��Ӧ split��
�ɸľ���`bash run_f3va_asr.sh audio --mirror https://openslr.elda.org/resources/12`��

`setup` �� `/data/liaolinghan/envs/f3va-asr` �������� venv���̳����� F3-VA
������ torch 2.5.1+cu118����������װд���»����������� Python��Torch��CUDA
�汾��ƥ�䣬���ȱ��������޸ľɻ�����k2 ʹ�ùٷ� CUDA wheel������ֱ�Ӱ�װ PyPI
���� Torch ��ƥ��ľɰ汾��������װ�嵥д��� venv �� `asr-freeze.txt`��
��װ�ű��Ჹ��ƥ�� CUDA 11.8 �� `nvidia-cuda-nvrtc-cu11==11.8.89`��
�������� k2 ֮ǰ����ʵ�� Python ������� NVIDIA��Torch ��Ŀ¼��
prepare��train��decode ÿ�����������������ö�̬������·�����µ� tmux �ỰҲ���á�
���ɰ汾 setup �� `libnvrtc.so.11.2` �Ҳ�������ȡ���º�����ִ�� setup ���ɣ�
���������������ػ�������Ƶ������
icefall �����ŵ� `$ROOT/tools/icefall`���̶� commit
`ed16de9534d79252cac51f1729fdcee5699e9758`���ⲻ������ clone ����Ŀ��

`prepare` ʹ�� Lhotse ��������ѵ�� cuts ��һ�׹�����ԭʼ��֤������ cuts��
���������ԭ�١�0.9 ���١�1.1 ����������Ԥ���� 80 ά Fbank��Lilcom ѹ���洢��
��һ����ʹ�� CPU �Ͷ�����̡�����ѵ���ᱣ��ÿ�� epoch �� checkpoint��
�������Ԥ��Լ 150GB��������ʵ���ļ���С���ʣ��ռ䡣
ԭʼ��������Ƶ����һ�£���˹ٷ��䷽�� 1�C20s �� token/frame ���˹���Ҳһ�¡�

## 3. ����ʹ��ͬһ����ѵ��

```bash
bash run_f3va_asr.sh train-original
bash run_f3va_asr.sh train-anonymized
```

Ĭ������ Zipformer2 transducer �ܹ������� FP16��30 epoch��ÿ�������Ƶʱ�� 200 �룬
���ù̶� icefall �汾���Ż�����ѧϰ�ʼƻ��� SpecAugment��
������ر� MUSAN��������������������غ�׼������Ҳ���������ٷ��䷽����ʽ���졣
ʵ���ٶȣ��Դ����ڷ�����ʵ�⣬���ܰ������Ŀ���ʱֱ�ӵ���������ʱ��
��Ҫͬʱ�� GPU2 �������顣

ѵ��ÿ epoch ��ÿ 2000 batch ���� checkpoint����ͬ�����Զ���������� epoch ���ܣ�
���Ҫ��ĳ������ checkpoint ���ܣ����Դ� `--start-batch 12345`������ 12345
Ӧ�滻Ϊʵ�ʴ��ڵ� `checkpoint-12345.pt` ��š�����ʹ��ͬһĿ�� epoch �����á�
�������Դ��� OOM���������鶼��δ��ʽѵ��ʱ����ʵ��Ŀ¼��ͳһ��С max-duration��
��Ҫ����һ��ı�����С��ʵ�������ļ���ܾ����������һ�¡�

### ���� `grad_scale is too small` ʱ

���ʾ FP16 GradScaler �ڷ��������������ݶȺ󽵵����䷽���˳���ֵ��
���ܽ�ƾ���쳣�϶����������𻵻�ȷ��Ψһ����
�̶��� icefall `icefall/err.py` �������Ȱ� base_lr �� 0.045 ���� 0.04��
����������֧�� `--base-lr`��Ĭ����Ϊԭ�䷽ 0.045��ʵ����ֵ��д��
`experiment.json` ��ǿ������һ�¡�
��ǰ������û�м�¼ LR���°汾����Ѿ�ʵ��Ŀ¼ֱ�ӵ���ͬ�������ܡ�

����������µ� 0.04 ���գ�����������׼�����ݺ�ʧ��ʵ�飺

```bash
export ASR_EXP_DIR=/data/liaolinghan/audio_anonymization/runs/asr100-zipformer-lr004
export ASR_LOG_DIR=/data/liaolinghan/audio_anonymization/runs/asr100-logs-lr004
bash run_f3va_asr.sh train-original --base-lr 0.04
bash run_f3va_asr.sh train-anonymized --base-lr 0.04
bash run_f3va_asr.sh decode-original
bash run_f3va_asr.sh decode-anonymized
```

��Ŀ¼�������ʼ����ʼ�������� `bad-model-0.pt`��
ֻ��ѧϰ�ʣ�����ģ�͡����ȡ���ʱ�������ݺ��� epoch ���䡣
�������ݹٷ�������ȶ��Ե������Ƿ����Խ����ǰ��ֵ��������ʵ�⡣
�Ժ���ѵ������ʵ��ʱ��ҲҪ������ͬ�� `ASR_EXP_DIR`��

## 4. ԭʼ�������Լ��Ͻ���

```bash
bash run_f3va_asr.sh decode-original
bash run_f3va_asr.sh decode-anonymized
```

ÿ�����ԭʼ��֤�� loss ѡ�� `best-valid-loss.pt` ��Ӧ epoch��
���ùٷ� decode.py��modified_beam_search��beam 4���� checkpoint���رղ���ƽ����
������ test WER ѡ�� checkpoint���������ͬ������
�ٷ����뱨������תд�� `$ROOT/runs/asr100-zipformer/<variant>/` �£�
�ն�������־�� `$ROOT/runs/asr100-logs/decode-<variant>.log`��

���ؿ���֤������ԡ����ļ�ʶ�����ñ�����ѵ�����ܺ��������ɣ�
`python -m unittest test_f3va_asr`��
����û�� CUDA/k2 ���л�������ʵ��Ƶ������Fbank ����� Zipformer ѵ�����ڷ�������֤��

## ������Դ

- ���ģ�https://arxiv.org/html/2604.17000v1
- �ٷ� Zipformer��https://github.com/k2-fsa/icefall/tree/ed16de9534d79252cac51f1729fdcee5699e9758/egs/librispeech/ASR/zipformer
- �ٷ�����׼����https://github.com/k2-fsa/icefall/blob/ed16de9534d79252cac51f1729fdcee5699e9758/egs/librispeech/ASR/local/compute_fbank_librispeech.py
- k2 ��Ӧ Torch �� CUDA wheels��https://k2-fsa.github.io/k2/installation/pre-compiled-cuda-wheels-linux/2.5.1.html
- OpenSLR У��ֵ��https://www.openslr.org/resources/12/md5sum.txt
