# 27 次训练的模型权重与复现文件

## 下载权重

全部54个检查点、配套分词器、代码、数据和训练记录见 [project4-models-v1 Release](https://github.com/Qiuxulan/Contemporary-Artificial-Intelligence_26Fall/releases/tag/project4-models-v1)。下载三个 `Project4_models_27runs.zip.part01`、`part02`、`part03` 分卷和 SHA256 文件，在同一目录执行：

```bash
cat Project4_models_27runs.zip.part01 Project4_models_27runs.zip.part02 Project4_models_27runs.zip.part03 > Project4_models_27runs.zip
sha256sum -c Project4_models_27runs.zip.sha256
unzip Project4_models_27runs.zip
```

校验值：`96944d4235db687173000f57e09694ef2ebe81b17a3384d48a351f6405081631`。
Release 包内的 `MODEL_MANIFEST.json` 列出逐文件校验值；CPU 检查另存于仓库 `results/cpu_check.json`。


解压后进入 Project4 目录。包含全部 27 个运行的 best.pt 和 last.pt（共54个检查点），对应配置、完整训练和评估记录、模型源码、原始划分数据、两类训练集分词器、依赖清单。没有打包虚拟环境或用于 BERTScore 的第三方 DeBERTa 模型缓存。

- best.pt：按验证集 BLEU-4 选择的模型参数、配置、轮次；用于推理。
- last.pt：最后一轮模型、Adam优化器、学习率调度、历史与随机状态；用于续训。早停后的最后一轮不一定是验证集最优轮。
- data/tokenizer_word.json、data/tokenizer_bpe.json：与权重配套的分词器，不要重新拟合或更换。
- MODEL_MANIFEST.json：每个打包文件的原始字节数和SHA256。
- CPU_CHECK.json：27个最优检查点在CPU上加载、生成、前向和反向计算的实测检查。

安装 Python 3.12 和 requirements.txt 所列依赖。无需GPU时可安装CPU版PyTorch。运行下面命令前先进入解压出的 Project4。

## CPU翻译

```bash
CUDA_VISIBLE_DEVICES='' python code/infer.py \
  --run results/runs/tf_large_bpe_s42 \
  --text 'Ein Mann geht auf der Straße.' --device cpu
```

此脚本直接生成译文，不计算BERTScore。可改为任意运行目录，或加 --beam 4 --alpha 1.0。CPU支持所有模型；束搜索与较长句子会增加推理时间。

## CPU重新训练

```bash
CUDA_VISIBLE_DEVICES='' REQUIRE_CUDA=0 python code/train.py \
  --config experiments/configs/gru_base_s42.json \
  --output results/cpu_reproduce/gru_base_s42
```

要完整重新训练请使用新的输出目录；已有 finished.json 的目录会被训练程序跳过。CPU可执行同样训练算法，但全量耗时需要在目标CPU上实测，原实验A800计时不能套用于CPU。CPU训练结果也不保证与GPU逐位相同。

## 断点续训

先把所选运行的文件复制到新目录，删除新目录中的 finished.json，再用该新目录作为 --output 并加 --resume。默认上限40轮；需要额外训练时先复制配置并提高epochs。保留原始运行记录，不要覆盖。GPU切换为CPU可加载last.pt；反向从CPU续训切换为GPU时，原代码的CUDA随机状态恢复需要兼容空cuda_rng，不能保证跨设备随机序列一致。

完整测试评估可用 code/evaluate.py --run ... --no-bertscore；已有评估JSON会复用缓存。重新计时需使用独立目录并移除该副本的eval_*.json。BERTScore需要另行下载DeBERTa模型；它也能在CPU计算，但比只生成译文耗时、占内存。
