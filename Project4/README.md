# 实验四：Multi30k 德英 Seq2Seq

按《当代人工智能作业四》实现基础 RNN Encoder–Decoder 与 Transformer，并围绕注意力、架构设计、正则化、子词和束搜索进行扩展。原始数据保持官方 29000/1014/1000 划分，方向为德语→英语。

已完成 **27 次独立训练、1016 条逐轮记录及全部测试评估**。基础与扩展模型均从零训练；五个关键配置各运行三个随机种子。完整结果见 `results/results.md`，正式报告使用 Overleaf 原模板，保留导言区、格式和所有原小标题。

## 文件

- `code/data.py`：固定版本数据下载、训练集词表与 BPE、动态填充。
- `code/models.py`：GRU/LSTM、可选加性/乘性注意力、PyTorch/手写 Transformer。
- `code/train.py`：逐轮训练、完整验证集自由生成、验证 BLEU-4 选择权重、断点续训。
- `code/generation.py`：自回归贪心与束搜索、长度归一化。
- `code/metrics.py`、`code/evaluate.py`：统一测试指标与逐句预测。
- `experiments/plan.json`、`experiments/configs/`：训练前固定的实验设计和全部运行配置。
- `experiments/run_suite.py`：空闲 GPU 调度，先完成全部训练再执行测试。
- `experiments/verify_models.py`：因果遮罩、padding、不变性、小样本拟合、两版 Transformer 数值一致性检查。
- `experiments/references.json`：扩展方法对应的原始文献。
- `results/runs/<name>/`：配置、环境、逐轮记录、验证选择、测试评估及预测。
- `data/`、`artifacts/`：本地数据与评估模型缓存，不打包提交。

## 环境

本机使用 Python 3.12 隔离环境和系统 PyTorch，具体版本见 `results/environment-lock.txt`。在 Project4 目录下：

```bash
python3.12 -m venv --system-site-packages .venv312
source .venv312/bin/activate
pip install -r requirements.txt
export HF_HOME="$PWD/artifacts/huggingface"
export HF_HUB_DISABLE_XET=1
export MPLCONFIGDIR=/tmp/cai-p4-mpl
```

普通机器也可新建不继承系统包的环境，再安装匹配本机 CUDA 的 PyTorch。无需八卡才能复现，单卡可依次运行全部配置。

## 下载与训练

```bash
python code/data.py
python experiments/make_configs.py
CUDA_VISIBLE_DEVICES='' python experiments/verify_models.py

CUDA_VISIBLE_DEVICES=0 python code/train.py \
  --config experiments/configs/gru_base_s42.json \
  --output results/reproduce/gru_base_s42 --resume

CUDA_VISIBLE_DEVICES=1 python code/train.py \
  --config experiments/configs/tf_base_s42.json \
  --output results/reproduce/tf_base_s42 --resume
```

`data/manifest.json` 记录上游 revision 和每份原始划分的 SHA256。word 模式使用小写 Moses 分词，最低训练词频 2，德英独立词表；BPE 模式用训练集德英文本拟合 8000 项共享字节级子词表，两个语言的 embedding 不共享。均加入 PAD/BOS/EOS/UNK，不过滤或截短原始样本。

基础 GRU：embedding=256、hidden=384、2 层、无注意力，9,062,049 参数。基础 Transformer：dim=256、3 层编码器与3层解码器、4 头、FFN=512、Post-LN，9,005,601 参数。两者参数量相差约 0.63%。

训练默认 batch=128、Adam(lr=0.0008, betas=(0.9,0.98), eps=1e-9)、2 轮线性 warm-up 后 inverse-square-root 调度、dropout=0.2、梯度裁剪=1、上限40轮，验证 BLEU-4 连续10轮无严格改善则早停。基础模型不加标签平滑；扩展组的 smoothing=0.1 单独标明。所有运行从零训练，使用 float32，允许 TF32。每轮遍历全部训练样本，不丢尾批。

已有原始记录保留在 `results/runs/`；单项复现示例使用新的 `results/reproduce/` 目录。全量重跑前先将旧 `results/runs/` 改名备份，避免把既有完成标记当作新训练。完整训练分配在各空闲 GPU 上，每卡同时只运行一项：

```bash
python experiments/run_suite.py --not-before 2026-12-05T18:03:18+00:00
```

若设备被占用，调度器等待30分钟后再检查该设备，不停止或修改其他任务。训练和验证时间分别计量；保存 `best.pt` 与完整续训状态 `last.pt`。已完成目录不会重复训练。

## 评估

完成训练后，针对冻结的验证最优权重：

```bash
CUDA_VISIBLE_DEVICES=0 python code/evaluate.py \
  --run results/reproduce/gru_base_s42 --beam-search
```

统一采用原始英文参考文本的小写版本，不将参考词表外词替换成 UNK。测试自由生成，不使用参考前缀；最多生成80个token。所有模型均报告贪心结果，指定组另在验证集比较 beam=1 与 beam=4、alpha=0/0.6/1，选择验证 BLEU-4 最高配置后再测试。

指标口径：SacreBLEU 2.4.3 的 corpus BLEU-1/2/4，保留默认13a分词、exp平滑等选项，逐项保存 signature；ROUGE-L 使用 `rouge-score` 默认参数、句级 F1 的算术平均×100；BERTScore 使用 `microsoft/deberta-large-mnli` 和 `lang='en'`，保留默认层数、batch=64、无IDF、无baseline rescaling，报告平均句级F1（0–1）。

训练曲线中的 `train_loss` 含该配置的标签平滑，`train_nll` 和 `val_nll` 为不含平滑的 token 平均交叉熵，同一分词配置间比较用后两者；BPE按子词计量，不与词级NLL直接比较。PPL=exp(val_nll)。生成时间不包括 BERTScore 的计算时间。

## 文献与扩展

加性注意力参考 Bahdanau et al.；乘性 general score 参考 Luong et al.，本实现用前一解码状态先计算上下文，属于对应注意力分数的变体。手写 Transformer 参考 Vaswani et al.，自行实现 Q/K/V、多头重排、遮罩、FFN、残差及 LN；注意力内核调用 PyTorch scaled_dot_product_attention。Pre-LN 对照参考 Xiong et al.。BPE 对照参考 Sennrich et al.，使用字节级 BPE 实现。完整出处见 `experiments/references.json`。

所有比较的参数量、配置差别与随机种子都会在结果表中标明。学习率只依据验证集选择，测试不参与训练或配置选择。关键组使用42/43/44三个随机种子，报告均值和样本标准差。

## 结果概览

以下为三随机种子、贪心解码的均值±样本标准差；完整BLEU-1/2、ROUGE-L和BERTScore见结果记录。

| 配置 | 参数量 | 测试BLEU-4 |
| --- | ---: | ---: |
| 基础GRU | 9.062M | 22.33±0.36 |
| 基础Transformer | 9.006M | 39.43±0.28 |
| GRU+加性注意力 | 12.073M | 33.23±0.70 |
| 手写Pre-LN+标签平滑Transformer | 9.006M | 38.60±0.50 |
| 再加BPE | 10.107M | 41.26±0.33 |

固定seed42依据验证BLEU-4选择的最终系统为41.724M BPE Transformer，beam=4、alpha=1；测试BLEU-1/2/4=72.13/59.88/42.27，ROUGE-L=69.67，BERTScore平均F1=0.8710。小BPE模型在相同seed与解码下BLEU-4=42.23，较大模型的测试增益有限。

## 分析、图表与报告

```bash
python experiments/analyze_results.py
python experiments/build_figures.py
CUDA_VISIBLE_DEVICES='' python experiments/attention_maps.py
python experiments/build_report.py
```

图表主题为 #050C12、#B5D5DA、#58C0DB、#166DA6、#063467。注意力图使用实际生成前缀，固定测试索引42和137，原始矩阵见 `results/attention_examples.json`。配对bootstrap使用2000次句级重采样，报告固定seed42权重的指标差值区间。

正式报告源码为 `report/report.tex`，PDF为 `report/report.pdf`。`experiments/audit_template.py` 核对原模板导言区和全部小标题；`experiments/check_completion.py` 从原始预测重算词面指标、核对checkpoint选模、最终PDF页数与Overleaf源码一致性。

## 模型下载与 CPU 使用

27 次训练的权重、续训状态和 CPU 使用命令见 [MODELS.md](MODELS.md)。CPU 已通过全部27个最优检查点的加载、生成及前向/反向检查；检查记录见 `results/cpu_check.json`。
