# 实验四：完整结果记录

本文件按实验组整理 Multi30k 德语→英语序列生成结果。配置、逐轮记录、验证选模、逐句预测和测试指标保留在 `runs/<name>/`；运行命令见 `../README.md`。

**统计范围：27 次完整训练，1016 条逐 epoch 记录；五个关键配置各使用三个随机种子。**

## 1 数据、指标口径与共同配置

指定数据集 `bentrevett/multi30k`，revision=`4589883f3d09d4ef6361784e03f0ead219836469`。官方训练/验证/测试划分为29000/1014/1000，未重新划分、过滤或截短。原始校验值见 `dataset_manifest.json`。

word采用小写Moses分词、训练词频≥2，德英词表7865/5921；BPE仅用训练集拟合8000项共享字节级词表，词嵌入仍分语言。所有模型用相同的小写英文原始参考句评估，保留参考中的词表外词。

逐轮训练遍历全部样本；batch=128，Adam(β1=0.9, β2=0.98, eps=1e-9)，warm-up=2轮后inverse-square-root调度，梯度裁剪=1，dropout=0.2，上限40轮，patience=10。基础lr=0.0008，基础label smoothing=0；变更见配置表。FP32允许TF32，每卡一项独立运行。

每轮验证同时记录teacher-forced NLL和完整验证集自由生成BLEU。`best.pt`为验证贪心BLEU-4第一次严格达到最大值的epoch；测试只读取该权重。学习率与束搜索配置均在验证集选择。`train_loss`包含配置对应的标签平滑，同一分词配置间使用不含平滑的`train_nll`与`val_nll`比较损失；BPE按子词计量，不与词级NLL直接比较。

BLEU-1/2/4为SacreBLEU语料级分数，默认13a分词、exp平滑，signature保存于eval文件；ROUGE-L为默认无词干化句级F1均值×100；BERTScore按指定DeBERTa-large-MNLI默认配置，报告平均句级F1（0–1）。BLEU、ROUGE均为0–100。

训练时间只统计同步后的训练循环，验证时间单列；生成时间不含BERTScore，计入编码、自由解码及文本解码。多种子±为样本标准差，配对bootstrap区间针对固定seed42权重的测试句重采样，二者统计对象不同。

## 2 全部训练配置与原始记录索引

| 运行目录 | 组别 | 参数M | 模型与主要配置 | lr | 标签平滑 | 分词 |
| --- | --- | ---: | --- | ---: | ---: | --- |
| `gru_base_s42` | matched_baselines | 9.0620 | gru, H=384, L=2, attn=none, bidir=False | 0.0008 | 0.0 | word |
| `tf_base_s42` | matched_baselines | 9.0056 | torch, d=256, L=3, heads=4, FF=512, Post-LN | 0.0008 | 0.0 | word |
| `gru_base_s43` | matched_baselines | 9.0620 | gru, H=384, L=2, attn=none, bidir=False | 0.0008 | 0.0 | word |
| `tf_base_s43` | matched_baselines | 9.0056 | torch, d=256, L=3, heads=4, FF=512, Post-LN | 0.0008 | 0.0 | word |
| `gru_base_s44` | matched_baselines | 9.0620 | gru, H=384, L=2, attn=none, bidir=False | 0.0008 | 0.0 | word |
| `tf_base_s44` | matched_baselines | 9.0056 | torch, d=256, L=3, heads=4, FF=512, Post-LN | 0.0008 | 0.0 | word |
| `gru_additive_s42` | rnn_attention | 12.0734 | gru, H=384, L=2, attn=additive, bidir=False | 0.0008 | 0.0 | word |
| `gru_additive_s43` | rnn_attention | 12.0734 | gru, H=384, L=2, attn=additive, bidir=False | 0.0008 | 0.0 | word |
| `gru_additive_s44` | rnn_attention | 12.0734 | gru, H=384, L=2, attn=additive, bidir=False | 0.0008 | 0.0 | word |
| `gru_wide_fixed_s42` | attention_capacity_control | 12.0840 | gru, H=512, L=2, attn=none, bidir=False | 0.0008 | 0.0 | word |
| `gru_additive_ls_s42` | regularization | 12.0734 | gru, H=384, L=2, attn=additive, bidir=False | 0.0008 | 0.1 | word |
| `lstm_fixed_s42` | rnn_variants | 10.1465 | lstm, H=384, L=2, attn=none, bidir=False | 0.0008 | 0.0 | word |
| `gru_general_s42` | rnn_attention | 11.9255 | gru, H=384, L=2, attn=general, bidir=False | 0.0008 | 0.0 | word |
| `bigru_additive_s42` | rnn_variants | 17.7435 | gru, H=384, L=2, attn=additive, bidir=True | 0.0008 | 0.0 | word |
| `tf_custom_post_s42` | transformer_design | 9.0056 | custom, d=256, L=3, heads=4, FF=512, Post-LN | 0.0008 | 0.0 | word |
| `tf_custom_pre_s42` | transformer_design | 9.0056 | custom, d=256, L=3, heads=4, FF=512, Pre-LN | 0.0008 | 0.0 | word |
| `tf_pre_ls_s42` | regularization | 9.0056 | custom, d=256, L=3, heads=4, FF=512, Pre-LN | 0.0008 | 0.1 | word |
| `tf_pre_ls_s43` | regularization | 9.0056 | custom, d=256, L=3, heads=4, FF=512, Pre-LN | 0.0008 | 0.1 | word |
| `tf_pre_ls_s44` | regularization | 9.0056 | custom, d=256, L=3, heads=4, FF=512, Pre-LN | 0.0008 | 0.1 | word |
| `tf_bpe_s42` | subword | 10.1067 | custom, d=256, L=3, heads=4, FF=512, Pre-LN | 0.0008 | 0.1 | bpe |
| `tf_bpe_s43` | subword | 10.1067 | custom, d=256, L=3, heads=4, FF=512, Pre-LN | 0.0008 | 0.1 | bpe |
| `tf_bpe_s44` | subword | 10.1067 | custom, d=256, L=3, heads=4, FF=512, Pre-LN | 0.0008 | 0.1 | bpe |
| `gru_lr_low_s42` | learning_rate | 9.0620 | gru, H=384, L=2, attn=none, bidir=False | 0.0004 | 0.0 | word |
| `gru_lr_high_s42` | learning_rate | 9.0620 | gru, H=384, L=2, attn=none, bidir=False | 0.0016 | 0.0 | word |
| `tf_lr_low_s42` | learning_rate | 9.0056 | torch, d=256, L=3, heads=4, FF=512, Post-LN | 0.0004 | 0.0 | word |
| `tf_lr_high_s42` | learning_rate | 9.0056 | torch, d=256, L=3, heads=4, FF=512, Post-LN | 0.0016 | 0.0 | word |
| `tf_large_bpe_s42` | capacity | 41.7237 | custom, d=512, L=4, heads=8, FF=2048, Pre-LN | 0.0004 | 0.1 | bpe |

## 3 全部测试结果：统一贪心解码

| 运行 | 最佳轮 / 实际轮 | 验证BLEU-4 | BLEU-1 | BLEU-2 | BLEU-4 | ROUGE-L | BERTScore F1 | 训练min | 验证min | 生成句/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gru_base_s42 | 37/40 | 21.28 | 54.39 | 38.77 | 22.04 | 52.12 | 0.7563 | 1.48 | 0.32 | 4771.6 |
| tf_base_s42 | 26/36 | 38.99 | 70.06 | 57.59 | 39.66 | 67.64 | 0.8523 | 2.43 | 0.62 | 1516.5 |
| gru_base_s43 | 36/40 | 21.58 | 55.36 | 39.76 | 22.74 | 52.62 | 0.7592 | 1.44 | 0.31 | 4968.1 |
| tf_base_s43 | 40/40 | 38.74 | 69.73 | 57.14 | 39.12 | 67.47 | 0.8483 | 2.66 | 0.65 | 1488.4 |
| gru_base_s44 | 33/40 | 21.65 | 54.99 | 39.38 | 22.22 | 52.67 | 0.7575 | 1.50 | 0.32 | 4713.3 |
| tf_base_s44 | 26/36 | 38.61 | 69.85 | 57.32 | 39.52 | 67.84 | 0.8512 | 2.35 | 0.61 | 1429.5 |
| gru_additive_s42 | 18/28 | 32.27 | 63.11 | 49.73 | 32.48 | 62.30 | 0.7975 | 6.45 | 0.29 | 4184.3 |
| gru_additive_s43 | 30/40 | 32.55 | 64.69 | 51.47 | 33.85 | 63.59 | 0.8084 | 8.46 | 0.39 | 3849.8 |
| gru_additive_s44 | 32/40 | 32.46 | 64.36 | 51.02 | 33.38 | 63.03 | 0.8056 | 8.72 | 0.40 | 4235.4 |
| gru_wide_fixed_s42 | 35/40 | 22.14 | 55.19 | 39.41 | 22.49 | 52.60 | 0.7588 | 1.53 | 0.32 | 1724.7 |
| gru_additive_ls_s42 | 37/40 | 32.94 | 63.61 | 50.43 | 33.08 | 63.43 | 0.8054 | 8.74 | 0.40 | 3406.9 |
| lstm_fixed_s42 | 36/40 | 22.04 | 54.88 | 39.34 | 22.45 | 53.11 | 0.7542 | 1.51 | 0.31 | 1668.2 |
| gru_general_s42 | 38/40 | 30.88 | 62.81 | 49.02 | 31.56 | 61.03 | 0.7984 | 7.75 | 0.38 | 4236.5 |
| bigru_additive_s42 | 20/30 | 34.96 | 66.08 | 52.93 | 35.14 | 64.35 | 0.8188 | 6.99 | 0.31 | 3715.4 |
| tf_custom_post_s42 | 33/40 | 38.04 | 69.15 | 56.39 | 38.48 | 66.66 | 0.8464 | 2.43 | 0.65 | 998.3 |
| tf_custom_pre_s42 | 26/36 | 37.98 | 69.00 | 56.33 | 38.27 | 66.71 | 0.8471 | 2.23 | 0.59 | 1029.1 |
| tf_pre_ls_s42 | 35/40 | 38.07 | 69.40 | 56.73 | 38.82 | 67.61 | 0.8476 | 2.54 | 0.68 | 1728.4 |
| tf_pre_ls_s43 | 37/40 | 37.73 | 68.83 | 56.40 | 38.95 | 67.56 | 0.8458 | 2.49 | 0.62 | 1718.0 |
| tf_pre_ls_s44 | 18/28 | 37.70 | 68.79 | 56.08 | 38.03 | 67.13 | 0.8377 | 1.77 | 0.48 | 1687.3 |
| tf_bpe_s42 | 38/40 | 41.59 | 71.18 | 58.71 | 41.03 | 68.60 | 0.8651 | 2.78 | 0.69 | 1541.3 |
| tf_bpe_s43 | 32/40 | 41.34 | 71.73 | 59.35 | 41.64 | 68.91 | 0.8642 | 2.59 | 0.70 | 1460.5 |
| tf_bpe_s44 | 35/40 | 41.31 | 71.18 | 58.92 | 41.10 | 68.96 | 0.8637 | 2.56 | 0.68 | 1432.1 |
| gru_lr_low_s42 | 40/40 | 17.98 | 50.78 | 34.78 | 18.39 | 49.15 | 0.7336 | 1.46 | 0.33 | 1655.6 |
| gru_lr_high_s42 | 39/40 | 22.62 | 56.32 | 40.81 | 23.82 | 53.67 | 0.7622 | 1.56 | 0.33 | 1732.2 |
| tf_lr_low_s42 | 33/40 | 37.57 | 69.05 | 56.18 | 38.00 | 66.88 | 0.8407 | 2.71 | 0.66 | 689.1 |
| tf_lr_high_s42 | 18/28 | 38.74 | 69.78 | 57.11 | 39.24 | 67.23 | 0.8484 | 1.86 | 0.48 | 720.7 |
| tf_large_bpe_s42 | 24/34 | 41.93 | 71.34 | 58.92 | 41.15 | 68.60 | 0.8625 | 3.40 | 0.77 | 1207.3 |

## 4 关键配置的三随机种子统计

| 配置 | BLEU-1 | BLEU-2 | BLEU-4 | ROUGE-L | BERTScore F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| gru_base | 54.91±0.49 | 39.30±0.50 | 22.33±0.36 | 52.47±0.31 | 0.7577±0.0015 |
| tf_base | 69.88±0.17 | 57.35±0.22 | 39.43±0.28 | 67.65±0.18 | 0.8506±0.0021 |
| gru_additive | 64.05±0.83 | 50.74±0.90 | 33.23±0.70 | 62.97±0.65 | 0.8038±0.0057 |
| tf_pre_ls | 69.01±0.34 | 56.40±0.32 | 38.60±0.50 | 67.43±0.27 | 0.8437±0.0053 |
| tf_bpe | 71.36±0.32 | 58.99±0.33 | 41.26±0.33 | 68.82±0.20 | 0.8643±0.0007 |

- 相近参数量基线：Transformer相对GRU的三种子平均BLEU-4差为+17.10，BERTScore F1差为+0.0929。
- 注意力：加性注意力GRU相对基础GRU的三种子平均BLEU-4差为+10.90；seed42下与12.084M宽GRU相比，参数量相近的12.073M注意力GRU差为+9.99。
- 手写Transformer：seed42从Post-LN到Pre-LN的BLEU-4差为-0.21，Pre-LN加入0.1标签平滑后差为+0.56。
- 子词：BPE相对词级Pre-LN+平滑的三种子平均BLEU-4差为+2.65。两组分词粒度和词表规模不同，参数量分别10.107M和9.006M。
- 较大Transformer：41.724M BPE模型相对seed42的10.107M BPE模型，BLEU-4差为+0.12；同时改变宽度、深度、FFN和学习率，具体配置见第2节。

## 5 验证集学习率选择

三组学习率保持其他设置一致；全部训练完成后、首次测试前固定选择，完整候选记录见 `validation_selection.json`。

- gru：选中 `gru_lr_high_s42`。候选验证BLEU-4：gru_base_s42=21.28；gru_lr_low_s42=17.98；gru_lr_high_s42=22.62。
- tf：选中 `tf_base_s42`。候选验证BLEU-4：tf_base_s42=38.99；tf_lr_low_s42=37.57；tf_lr_high_s42=38.74。

## 6 验证集束搜索选择与测试结果

| 运行 | 选定beam / alpha | 验证BLEU-4 | 测试BLEU-4 | ROUGE-L | BERTScore F1 | 相对贪心BLEU-4变化 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| gru_base_s42 | 4 / 0.0 | 23.17 | 23.75 | 52.99 | 0.7673 | +1.71 |
| tf_base_s42 | 4 / 0.6 | 40.45 | 39.95 | 68.20 | 0.8562 | +0.29 |
| gru_base_s43 | 4 / 0.0 | 23.53 | 23.90 | 53.46 | 0.7706 | +1.16 |
| tf_base_s43 | 4 / 0.6 | 39.48 | 39.93 | 68.09 | 0.8528 | +0.82 |
| gru_base_s44 | 4 / 0.0 | 23.30 | 24.15 | 53.91 | 0.7711 | +1.92 |
| tf_base_s44 | 4 / 1.0 | 39.99 | 40.08 | 68.31 | 0.8558 | +0.56 |
| gru_additive_s42 | 4 / 0.0 | 34.23 | 34.72 | 63.71 | 0.8099 | +2.25 |
| gru_additive_s43 | 4 / 0.6 | 34.67 | 35.63 | 64.92 | 0.8177 | +1.78 |
| gru_additive_s44 | 4 / 0.0 | 34.19 | 35.85 | 64.58 | 0.8160 | +2.47 |
| gru_additive_ls_s42 | 4 / 0.0 | 35.41 | 35.32 | 64.82 | 0.8163 | +2.24 |
| gru_general_s42 | 4 / 0.0 | 33.45 | 33.17 | 62.47 | 0.8084 | +1.61 |
| bigru_additive_s42 | 4 / 0.6 | 36.71 | 36.97 | 65.83 | 0.8281 | +1.82 |
| tf_pre_ls_s42 | 4 / 0.6 | 39.33 | 40.01 | 68.32 | 0.8530 | +1.19 |
| tf_pre_ls_s43 | 4 / 0.0 | 39.45 | 40.25 | 68.25 | 0.8516 | +1.30 |
| tf_pre_ls_s44 | 4 / 0.0 | 39.52 | 38.58 | 67.60 | 0.8433 | +0.55 |
| tf_bpe_s42 | 4 / 1.0 | 42.56 | 42.23 | 69.72 | 0.8725 | +1.20 |
| tf_bpe_s43 | 4 / 1.0 | 42.61 | 42.06 | 69.54 | 0.8724 | +0.42 |
| tf_bpe_s44 | 4 / 1.0 | 42.45 | 42.55 | 70.04 | 0.8725 | +1.45 |
| tf_large_bpe_s42 | 4 / 1.0 | 42.79 | 42.27 | 69.67 | 0.8710 | +1.12 |

### 按验证集选择的最终系统

固定seed42比较各系统的最佳验证结果（含对应验证选定的解码）。选中 `tf_large_bpe_s42` / `beam_selected`，验证BLEU-4=42.79。

测试指标：bleu1=72.13，bleu2=59.88，bleu4=42.27，rougeL=69.67，bertscore_f1=0.8710。

## 7 句长与源端未登录词分层

以相同Moses源句分词长度和word词表的源端UNK数划分测试样本。各模型在相同子集上重新计算语料BLEU；分层性能见 `error_analysis.json`。

| 模型 | 子集 | 样本数 | BLEU-4 | ROUGE-L | BERTScore F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| gru_base_s42 | length_1_10 | 397 | 25.11 | 55.77 | 0.7783 |
| gru_base_s42 | length_11_15 | 431 | 22.60 | 52.27 | 0.7587 |
| gru_base_s42 | length_16_20 | 131 | 19.81 | 45.73 | 0.7159 |
| gru_base_s42 | length_21_plus | 41 | 12.62 | 35.60 | 0.6456 |
| gru_base_s42 | src_oov_0 | 658 | 26.13 | 56.12 | 0.7953 |
| gru_base_s42 | src_oov_1 | 253 | 18.03 | 47.02 | 0.7042 |
| gru_base_s42 | src_oov_2_plus | 89 | 10.57 | 36.99 | 0.6158 |
| gru_wide_fixed_s42 | length_1_10 | 397 | 26.06 | 55.65 | 0.7779 |
| gru_wide_fixed_s42 | length_11_15 | 431 | 23.39 | 53.04 | 0.7644 |
| gru_wide_fixed_s42 | length_16_20 | 131 | 19.13 | 46.90 | 0.7184 |
| gru_wide_fixed_s42 | length_21_plus | 41 | 12.40 | 36.68 | 0.6439 |
| gru_wide_fixed_s42 | src_oov_0 | 658 | 26.68 | 56.64 | 0.7947 |
| gru_wide_fixed_s42 | src_oov_1 | 253 | 18.17 | 47.21 | 0.7119 |
| gru_wide_fixed_s42 | src_oov_2_plus | 89 | 9.99 | 38.01 | 0.6269 |
| gru_additive_s42 | length_1_10 | 397 | 34.33 | 63.90 | 0.8094 |
| gru_additive_s42 | length_11_15 | 431 | 33.72 | 62.85 | 0.8042 |
| gru_additive_s42 | length_16_20 | 131 | 31.58 | 60.05 | 0.7715 |
| gru_additive_s42 | length_21_plus | 41 | 20.05 | 48.10 | 0.6949 |
| gru_additive_s42 | src_oov_0 | 658 | 39.08 | 67.34 | 0.8484 |
| gru_additive_s42 | src_oov_1 | 253 | 25.44 | 55.24 | 0.7256 |
| gru_additive_s42 | src_oov_2_plus | 89 | 14.93 | 45.08 | 0.6252 |
| tf_base_s42 | length_1_10 | 397 | 41.61 | 69.09 | 0.8627 |
| tf_base_s42 | length_11_15 | 431 | 39.82 | 68.00 | 0.8587 |
| tf_base_s42 | length_16_20 | 131 | 40.34 | 65.63 | 0.8322 |
| tf_base_s42 | length_21_plus | 41 | 29.14 | 56.22 | 0.7491 |
| tf_base_s42 | src_oov_0 | 658 | 45.87 | 73.05 | 0.8993 |
| tf_base_s42 | src_oov_1 | 253 | 32.24 | 60.40 | 0.7854 |
| tf_base_s42 | src_oov_2_plus | 89 | 19.97 | 48.24 | 0.6946 |
| tf_pre_ls_s42 | length_1_10 | 397 | 39.10 | 68.54 | 0.8556 |
| tf_pre_ls_s42 | length_11_15 | 431 | 40.04 | 68.25 | 0.8556 |
| tf_pre_ls_s42 | length_16_20 | 131 | 40.17 | 66.65 | 0.8281 |
| tf_pre_ls_s42 | length_21_plus | 41 | 27.35 | 54.90 | 0.7491 |
| tf_pre_ls_s42 | src_oov_0 | 658 | 45.10 | 72.69 | 0.8964 |
| tf_pre_ls_s42 | src_oov_1 | 253 | 31.76 | 60.64 | 0.7784 |
| tf_pre_ls_s42 | src_oov_2_plus | 89 | 20.18 | 49.80 | 0.6838 |
| tf_bpe_s42 | length_1_10 | 397 | 44.05 | 71.12 | 0.8818 |
| tf_bpe_s42 | length_11_15 | 431 | 40.70 | 67.97 | 0.8652 |
| tf_bpe_s42 | length_16_20 | 131 | 42.16 | 66.97 | 0.8438 |
| tf_bpe_s42 | length_21_plus | 41 | 28.77 | 56.00 | 0.7705 |
| tf_bpe_s42 | src_oov_0 | 658 | 46.65 | 73.19 | 0.9003 |
| tf_bpe_s42 | src_oov_1 | 253 | 35.88 | 62.92 | 0.8223 |
| tf_bpe_s42 | src_oov_2_plus | 89 | 20.21 | 50.81 | 0.7268 |
| tf_large_bpe_s42 | length_1_10 | 397 | 44.21 | 71.15 | 0.8777 |
| tf_large_bpe_s42 | length_11_15 | 431 | 40.92 | 68.19 | 0.8645 |
| tf_large_bpe_s42 | length_16_20 | 131 | 41.64 | 66.20 | 0.8406 |
| tf_large_bpe_s42 | length_21_plus | 41 | 29.62 | 55.83 | 0.7649 |
| tf_large_bpe_s42 | src_oov_0 | 658 | 46.48 | 73.25 | 0.8958 |
| tf_large_bpe_s42 | src_oov_1 | 253 | 36.37 | 63.13 | 0.8236 |
| tf_large_bpe_s42 | src_oov_2_plus | 89 | 21.42 | 49.74 | 0.7272 |

## 8 配对bootstrap：差值的95%区间

2000次配对测试句重采样，seed=20261205；BLEU每次按重采样语料的匹配计数重新计算。差值方向为后者减前者。

| 对比 | BLEU-4差值区间 | ROUGE-L差值区间 | BERTScore F1差值区间 |
| --- | --- | --- | --- |
| gru_base_s42 → tf_base_s42 | [16.37, 18.89] | [14.53, 16.49] | [0.0905, 0.1016] |
| gru_base_s42 → gru_additive_s42 | [9.33, 11.50] | [9.31, 10.98] | [0.0359, 0.0463] |
| gru_wide_fixed_s42 → gru_additive_s42 | [8.80, 11.07] | [8.79, 10.52] | [0.0332, 0.0436] |
| tf_pre_ls_s42 → tf_bpe_s42 | [1.15, 3.24] | [0.29, 1.69] | [0.0133, 0.0218] |

## 9 输出示例

选择固定索引0、42、137，并补充注意力相对基础GRU的BERTScore增益最大和最小样本；选择规则与全部文本见 `error_analysis.json`。

### 样本 0

- 源句：Ein Mann mit einem orangefarbenen Hut, der etwas anstarrt.
- 参考：a man in an orange hat starring at something.
- gru_base_s42：a man in an orange vest is using a hammer.（BERTScore F1=0.7759）
- gru_wide_fixed_s42：a man in a hat is using a hammer to cut.（BERTScore F1=0.7494）
- gru_additive_s42：a man in an orange hat is cooking something.（BERTScore F1=0.8620）
- tf_base_s42：a man in an orange hat <unk> something.（BERTScore F1=0.7822）
- tf_pre_ls_s42：a man in an orange hat <unk> something.（BERTScore F1=0.7822）
- tf_bpe_s42：a man in an orange hat looking at something.（BERTScore F1=0.9545）
- tf_large_bpe_s42：a man in an orange hat is suckling at something.（BERTScore F1=0.8435）

### 样本 42

- 源句：Leute sitzen in einem Zug.
- 参考：people sit inside a train.
- gru_base_s42：people are sitting in a train.（BERTScore F1=0.8893）
- gru_wide_fixed_s42：people are sitting in a train.（BERTScore F1=0.8893）
- gru_additive_s42：people are sitting in a train.（BERTScore F1=0.8893）
- tf_base_s42：people sitting on a train.（BERTScore F1=0.8837）
- tf_pre_ls_s42：people sitting on a train.（BERTScore F1=0.8837）
- tf_bpe_s42：people are sitting on a train.（BERTScore F1=0.8819）
- tf_large_bpe_s42：people sitting on a train.（BERTScore F1=0.8837）

### 样本 137

- 源句：Ein paar Bier-Zapfhähne in einer Bar mit Weihnachtsdekoration an der Decke.
- 参考：a bunch of beer pull tabs at a bar with christmas lights on the ceiling.
- gru_base_s42：a couple of students talking on a cellphone with their hands in the ceiling.（BERTScore F1=0.6006）
- gru_wide_fixed_s42：a couple is talking on a bar with a <unk> in the background.（BERTScore F1=0.6224）
- gru_additive_s42：a couple of a couple in a bar with a blanket on the ceiling.（BERTScore F1=0.7261）
- tf_base_s42：a couple <unk> at a bar with <unk> on the ceiling.（BERTScore F1=0.6580）
- tf_pre_ls_s42：a couple of <unk> at a bar with <unk> on the blanket.（BERTScore F1=0.5599）
- tf_bpe_s42：a couple of beer taphies are putting wooden decorations on the blanket.（BERTScore F1=0.6145）
- tf_large_bpe_s42：a couple of beer in a barricadia with christmas decorations on the ceiling.（BERTScore F1=0.8168）

### 样本 239

- 源句：Zwei Männer unterhalten sich auf dem Gehsteig während ein Auto vorbeifährt.
- 参考：two men stop to chat on the sidewalk as a car passes by.
- gru_base_s42：two men are standing on a sidewalk, while a man is standing on the sidewalk.（BERTScore F1=0.5504）
- gru_wide_fixed_s42：two men are talking to a man on the sidewalk while wearing a bike.（BERTScore F1=0.7308）
- gru_additive_s42：two men are talking on the sidewalk while a car passes by.（BERTScore F1=0.9370）
- tf_base_s42：two men are talking on the sidewalk while a car passes by.（BERTScore F1=0.9370）
- tf_pre_ls_s42：two men are talking on the sidewalk while a car passes by.（BERTScore F1=0.9370）
- tf_bpe_s42：two men are talking on the sidewalk while a car passes by.（BERTScore F1=0.9370）
- tf_large_bpe_s42：two men are talking on the sidewalk while a car passes by.（BERTScore F1=0.9370）

### 样本 283

- 源句：Ein Mann und zwei Frauen diskutieren und trinnken Weißwein
- 参考：one man and two women having a discussion over white wine
- gru_base_s42：a man and two women are having a discussion of beer.（BERTScore F1=0.8348）
- gru_wide_fixed_s42：a man and two women having a discussion and <unk>.（BERTScore F1=0.7205）
- gru_additive_s42：a man and two women are <unk> and <unk> <unk> <unk>.（BERTScore F1=0.4805）
- tf_base_s42：a man and two women are discussing and discussing <unk>.（BERTScore F1=0.6757）
- tf_pre_ls_s42：a man and two women having a discussion and <unk>.（BERTScore F1=0.7205）
- tf_bpe_s42：a man and two women are having a discussion and all white.（BERTScore F1=0.7578）
- tf_large_bpe_s42：a man and two women are having a discussion white and white.（BERTScore F1=0.7444）

## 10 文献与核验

源码的因果/填充不变性、小样本拟合及手写/官方Transformer等权重数值对齐已通过预检。指定BERTScore的课件例子复算为平均F1≈0.8792026，记录见 `bertscore_example_check.json`。

- Bahdanau, Cho, Bengio. Neural Machine Translation by Jointly Learning to Align and Translate. 2015. https://arxiv.org/abs/1409.0473
- Luong, Pham, Manning. Effective Approaches to Attention-based Neural Machine Translation. 2015. https://aclanthology.org/D15-1166/
- Vaswani et al.. Attention Is All You Need. 2017. https://arxiv.org/abs/1706.03762
- Sennrich, Haddow, Birch. Neural Machine Translation of Rare Words with Subword Units. 2016. https://aclanthology.org/P16-1162/
- Xiong et al.. On Layer Normalization in the Transformer Architecture. 2020. https://arxiv.org/abs/2002.04745
