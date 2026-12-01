# 实验三：CIFAR-10图像分类模型的设计与实现

使用 **PyTorch / torchvision** 完成CNN基线的训练、验证、测试与误差分析，并开展数据增强对照、随机初始化架构对比、ImageNet预训练微调和SE通道注意力消融，并通过Grad-CAM观察部分正确与错误预测的响应区域。

本次已有 **15组完整训练、1120条逐epoch记录、2组Grad-CAM可视化**；全部采用seed=42。其中表现最佳的模型是预训练ResNet50，最佳验证准确率为97.40%，对应测试准确率为97.44%。

## 1 实验文档

| 文件               | 路径                                        | 用途                                                             |
| ------------------ | ------------------------------------------- | ---------------------------------------------------------------- |
| 实验结果汇总       | `results/results.md`                      | 全部15组运行、配置、最佳轮次、每类指标、易混淆类别与原始记录索引 |
| 实验报告           | `report/report.md`、`report/report.pdf` | 原理、设计、结果分析、解释性观察与局限                           |
| 当代人工智能作业三 | `当代人工智能作业三.pdf`                  | 课程任务、评分与提交要求                                         |

## 2 实验文件结构

```text
Project3/
├── main.py                         train/eval/compare/summarize/gradcam入口
├── requirements.txt                训练与绘图依赖
├── README.md
├── src/
│   ├── data.py                     数据变换、分层划分、DataLoader与反归一化
│   ├── train.py                    单轮训练/验证、调度、早停与权重保存
│   ├── evaluate.py                 总/每类准确率、混淆矩阵与错误样本
│   ├── utils.py                    种子、设备、加权平均、日志和checkpoint
│   ├── visualize.py                曲线、混淆矩阵、误分类与对比图
│   ├── gradcam.py                  Grad-CAM计算与叠加图
│   └── models/
│       ├── __init__.py              注册表与统一构造入口
│       ├── baseline_cnn.py          CNN基线及SE版本
│       ├── attention.py             SE通道注意力
│       ├── resnet.py                CIFAR版ResNet18及SE版本
│       ├── vgg.py                   CIFAR版VGG16-BN
│       ├── mobilenet.py             CIFAR版MobileNetV2
│       ├── vit.py                   32×32输入的ViT-Small，随机初始化对照
│       └── pretrained.py            5种预训练模型与10类分类头
├── experiments/
│   ├── run_aug_comparison.sh        3种增强并行实验
│   ├── run_attention.sh             SE消融，复用1组历史基线
│   ├── run_pretrained_finetune.sh   5种预训练模型并行微调
│   ├── run_arch_comparison.sh       4种从零架构的顺序对比入口
│   ├── run_gradcam.sh               2个已有checkpoint的可视化
│   ├── build_report_figures.py      读取已有结果生成报告配图
│   ├── export_report.py             Markdown→HTML→PDF
│   └── requirements-report.txt      PDF导出依赖
├── data/                            CIFAR-10压缩包与解压数据
├── logs/                            终端输出与失败记录
├── results/
│   ├── results.md                   全部实验的结果汇总
│   ├── <run>/                       配置、历史、权重与测试产物
│   ├── *_comparison_<timestamp>/    分组summary.md与comparison.png
│   └── gradcam_<model>_<timestamp>/ 已有模型的Grad-CAM图
└── report/
    ├── report.md                    正式报告
    ├── report.pdf                   报告PDF
    └── figures/                     5幅报告配图
```

`main.py`组织流程，`src/`实现计算，Shell脚本批量调度，报告工具读取已有结果。train会依次执行：加载数据→构建模型→保存配置→逐轮训练与验证→保存历史与曲线→载入验证最优权重→测试并保存图表。

## 3 环境与安装

训练依赖PyTorch、torchvision、NumPy和Matplotlib，版本下限见 `requirements.txt`。在Project3目录下：

```bash
cd /mnt/afs/Contemporary-Artificial-Intelligence_26Fall/Project3
python -m pip install -r requirements.txt
python main.py --help
python main.py train --help
```

PyTorch和torchvision应相互兼容并与本机CUDA环境匹配，代码使用 `torch.amp.GradScaler("cuda")`等接口。

训练器支持CUDA + AMP，也支持CPU或关闭AMP时的全精度训练。首次获取CIFAR-10或预训练权重需要联网。

## 4 数据划分与训练配方

### 4.1 数据与增强

- 官方训练集50000张，按类别分层划分45000张训练、5000张验证；每类分别4500、500张。
- 官方测试集10000张，每类1000张，不用于参数更新或选择best.pt。
- 已完成运行均为seed=42、batch size=128、num_workers=8；训练shuffle，验证/测试不shuffle。
- 训练drop_last，每轮实际处理44928张；验证/测试保留不足一批的数据。
- 从零训练用CIFAR均值 `(0.4914, 0.4822, 0.4465)`、标准差 `(0.2470, 0.2435, 0.2616)`。
- `_pt`模型用ImageNet均值 `(0.485, 0.456, 0.406)`、标准差 `(0.229, 0.224, 0.225)`，本次输入224×224。归一化由模型名后缀选择，输入尺寸仍须显式指定。

| 增强         | 32×32训练图像                       | 224×224训练图像                                     |
| ------------ | ------------------------------------ | ---------------------------------------------------- |
| `none`     | ToTensor + Normalize                 | Resize + ToTensor + Normalize                        |
| `standard` | RandomCrop(32, padding=4) + 水平翻转 | RandomResizedCrop(224, scale=(0.64, 1.0)) + 水平翻转 |
| `strong`   | standard + RandomErasing             | standard + RandomErasing                             |

RandomErasing概率0.25、面积比例0.02–0.20，在ToTensor与Normalize之后执行。验证/测试不做随机增强，224输入使用固定Resize。两种尺寸的standard不是相同的空间变换。

### 4.2 模型配置

| 配置                | 随机初始化CNN类模型及SE | ViT-Small，100 / 300轮上限 | 预训练CNN，4组 | 预训练ViT-B/16 |
| ------------------- | ----------------------- | -------------------------- | -------------- | -------------- |
| 计划轮数上限        | 100                     | 100 / 300                  | 20             | 20             |
| 实际训练轮数        | 100                     | 87 / 133（均早停）         | 20             | 20             |
| 优化器              | SGD                     | AdamW                      | SGD            | AdamW          |
| 初始lr              | 0.1                     | 0.001                      | 0.01           | 0.0003         |
| weight decay        | 0.0005                  | 0.05                       | 0.0001         | 0.05           |
| momentum / Nesterov | 0.9 / 开启              | 不适用                     | 0.9 / 开启     | 不适用         |
| 标签平滑            | 0.1                     | 0.1                        | 0.1            | 0.1            |
| 学习率调度          | 余弦退火                | 余弦退火                   | 余弦退火       | 余弦退火       |
| 早停patience        | 20                      | 20 / 30                    | 10             | 10             |
| CUDA AMP            | 开启                    | 开启                       | 开启           | 开启           |

15组中13组完成计划轮数，两组从零训练的ViT-Small分别在第87、133轮触发早停。

seed同时控制划分与训练随机性（固定seed不保证逐位一致），cuDNN未启用严格确定性设置。

### 4.3 模型设计

CNN基线使用三个卷积块，每块为两次3×3 Conv-BatchNorm-ReLU，再接2×2最大池化与Dropout。通道依次64、128、256，空间尺寸32→16→8→4；分类头为Flatten→4096到512的线性层→BatchNorm-ReLU-Dropout→10类线性输出。三个块的Dropout依次0.2、0.3、0.4，分类头0.5，总参数约3.25M。训练交叉熵接收原始logits，测试预测再做softmax和argmax。

| 架构              | 本项目的实现                                                                                                                                                           |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CIFAR ResNet18    | 3×3、stride=1的stem，无初始最大池化；4个残差阶段各2个BasicBlock，全局平均池化后输出10类                                                                               |
| CIFAR VGG16-BN    | 按卷积/池化配置表构建，分类头使用全局池化与512维隐藏层；从零训练对照                                                                                                   |
| CIFAR MobileNetV2 | 使用torchvision结构，将首层stride改为1并替换10类分类头；从零训练对照                                                                                                   |
| ViT-Small         | 32×32输入、4×4 patch（64个patch token，另加分类token）、256维嵌入、6层pre-LN编码器、8头注意力、MLP宽度1024、Dropout 0.1，约4.77M参数；自定义变体，不是预训练ViT-B/16 |
| SE版本            | 全局平均池化→两层全连接→Sigmoid→逐通道缩放，隐藏宽度max(C/16, 8)；CNN在每块池化前加入，ResNet在残差分支相加前加入                                                   |
| 预训练模型        | 保留ImageNet骨干结构，替换对应分类头为10类；224输入，全参数微调                                                                                                        |

## 5 实验主要结果

<table>
  <thead>
    <tr><th colspan="2">分组</th><th>内容</th><th>独立训练数</th><th>结果入口</th></tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="2">数据增强</td><td>同一CNN的none/standard/strong</td><td>3</td>
      <td>增强组：<code>results/aug_comparison_20261118_131409/summary.md</code></td>
    </tr>
    <tr>
      <td colspan="2">SE注意力</td><td>CNN、ResNet18分别对比有无SE，复用standard CNN</td><td>3（另复用1组）</td>
      <td>注意力组：<code>results/attn_comparison_20261130_022025/summary.md</code></td>
    </tr>
    <tr>
      <td rowspan="2">随机初始化架构对比</td><td>CNN架构对比</td>
      <td>VGG16-BN、MobileNetV2从零训练，复用CNN与ResNet18</td><td>2（另复用2组）</td>
      <td>四架构汇总：<code>results/arch_comparison_final/summary.md</code></td>
    </tr>
    <tr>
      <td>Transformer从零训练</td><td>ViT-Small，100/300轮上限</td><td>2</td>
      <td><code>results/scratch_vit_small_100ep_20261130/</code>、<code>results/scratch_vit_small_300ep_20261130/</code></td>
    </tr>
    <tr>
      <td colspan="2">预训练微调</td><td>ResNet18/50、MobileNetV2、VGG16-BN、ViT-B/16</td><td>5</td>
      <td>预训练组：<code>results/pt_comparison_20261118_131133/summary.md</code></td>
    </tr>
    <tr>
      <td colspan="2">Grad-CAM</td><td>standard CNN、预训练ResNet50各6张正确+6张错误</td><td>0</td>
      <td>完整图与记录索引：<code>results/results.md</code></td>
    </tr>
  </tbody>
</table>

| 模型/配置                      |   最佳验证准确率 |       测试准确率 |
| ------------------------------ | ---------------: | ---------------: |
| CNN基线，无增强                |           92.24% |           91.57% |
| CNN基线，标准增强              |           93.56% |           93.15% |
| CNN基线，强增强                |           93.70% |           93.19% |
| CNN基线 + SE，标准增强         |           93.52% |           92.96% |
| ResNet18，从零训练             |           95.02% |           94.63% |
| ResNet18 + SE，从零训练        |           95.30% |           94.96% |
| VGG16-BN，从零训练             |           93.70% |           93.48% |
| MobileNetV2，从零训练          |           91.38% |           90.42% |
| ViT-Small，从零训练，100轮上限 |           76.52% |           75.68% |
| ViT-Small，从零训练，300轮上限 |           77.38% |           75.86% |
| 预训练MobileNetV2              |           95.88% |           95.49% |
| 预训练ResNet18                 |           96.80% |           96.09% |
| 预训练ResNet50                 | **97.40%** | **97.44%** |
| 预训练VGG16-BN                 |           96.26% |           95.47% |
| 预训练ViT-B/16                 |           97.08% |           96.99% |

标准增强比无增强提高1.58个百分点，强增强再提高0.04个百分点。CNN加SE下降0.19个百分点，ResNet18加SE提高0.33个百分点。猫狗是主要混淆方向。

## 6 运行与命令行接口

### 6.1 训练

```bash
CUDA_VISIBLE_DEVICES=0 python main.py train \
    --model baseline_cnn --aug standard --epochs 100 \
    --output results/manual_baseline_new

CUDA_VISIBLE_DEVICES=0 python main.py train \
    --model resnet50_pt --img_size 224 --aug standard --epochs 20 \
    --optimizer sgd --lr 0.01 --weight_decay 1e-4 --early_stop_patience 10 \
    --output results/manual_resnet50_pt_new

CUDA_VISIBLE_DEVICES=0 python main.py train \
    --model vit_b16_pt --img_size 224 --aug standard --epochs 20 \
    --optimizer adamw --lr 3e-4 --weight_decay 0.05 --early_stop_patience 10 \
    --output results/manual_vit_b16_pt_new
```

VGG16-BN、MobileNetV2及ViT-Small的从零训练命令：

```bash
CUDA_VISIBLE_DEVICES=0 python main.py train \
    --model vgg16 --img_size 32 --aug standard --epochs 100 \
    --batch_size 128 --optimizer sgd --lr 0.1 --weight_decay 5e-4 \
    --early_stop_patience 20 --seed 42 --num_workers 8 \
    --output results/manual_vgg16_scratch_new

CUDA_VISIBLE_DEVICES=0 python main.py train \
    --model mobilenet_v2 --img_size 32 --aug standard --epochs 100 \
    --batch_size 128 --optimizer sgd --lr 0.1 --weight_decay 5e-4 \
    --early_stop_patience 20 --seed 42 --num_workers 8 \
    --output results/manual_mobilenet_scratch_new

CUDA_VISIBLE_DEVICES=0 python main.py train \
    --model vit_small --img_size 32 --aug standard --epochs 100 \
    --batch_size 128 --optimizer adamw --lr 0.001 --weight_decay 0.05 \
    --early_stop_patience 20 --seed 42 --num_workers 8 \
    --output results/manual_vit_small_100ep_new

CUDA_VISIBLE_DEVICES=0 python main.py train \
    --model vit_small --img_size 32 --aug standard --epochs 300 \
    --batch_size 128 --optimizer adamw --lr 0.001 --weight_decay 0.05 \
    --early_stop_patience 30 --seed 42 --num_workers 8 \
    --output results/manual_vit_small_300ep_new
```

### 6.2 评估、汇总和Grad-CAM

```bash
CUDA_VISIBLE_DEVICES=0 python main.py eval \
    --model baseline_cnn \
    --checkpoint results/manual_baseline_new/checkpoints/best.pt

python main.py summarize \
    --runs results/aug_none_20261118_131409 \
           results/aug_standard_20261118_131409 \
           results/aug_strong_20261118_131409 \
    --output results/manual_aug_summary_new

CUDA_VISIBLE_DEVICES=0 python main.py gradcam \
    --model resnet50_pt \
    --checkpoint results/pt_resnet50_pt_20261118_131133/checkpoints/best.pt \
    --n_correct 6 --n_wrong 6 --output results/manual_gradcam_new
```

`eval`不训练，但会重写checkpoint所属运行目录的 `eval.json`、混淆矩阵与误分类图。`summarize`只读已有记录，输出新的 `summary.md`与 `comparison.png`。Grad-CAM计算梯度但不更新权重，默认选最高置信度的正确/错误样本，解释预测类别的响应。

| 子命令        | 是否训练     | 主要参数                                 |
| ------------- | ------------ | ---------------------------------------- |
| `train`     | 是           | 模型、训练配置、`--output`、`--gpus` |
| `compare`   | 是，依次训练 | `--models`、共同训练配置               |
| `eval`      | 否           | `--model`、`--checkpoint`            |
| `summarize` | 否           | `--runs`、`--output`                 |
| `gradcam`   | 否，计算梯度 | 模型、checkpoint、样本数、输出目录       |

主要训练参数为 `epochs`、`batch_size`、`lr`、`weight_decay`、`optimizer`、`aug`、`img_size`、`val_ratio`、`seed`、`num_workers`、`label_smoothing`、`early_stop_patience`，完整参数以help为准。布尔参数接受 `True` / `False`，不区分大小写。

### 6.3 GPU规则

共12个模型：`baseline_cnn`、`resnet18`、`vgg16`、`mobilenet_v2`、`vit_small`、`baseline_cnn_se`、`resnet18_se`、`resnet18_pt`、`resnet50_pt`、`vgg16_pt`、`mobilenet_v2_pt`、`vit_b16_pt`。`vgg16_pt`实际构建VGG16-BN；`vit_small`为面向32×32输入的自定义小型ViT；预训练微调更新全部参数，没有冻结骨干。

单卡通过 `CUDA_VISIBLE_DEVICES`选择设备，`--gpus 0`本身不会屏蔽物理GPU。多卡示例为 `CUDA_VISIBLE_DEVICES=0,1 python main.py train --model baseline_cnn --gpus all`，启用DataParallel而不是DDP；checkpoint原样保存state_dict，跨单卡/多卡加载可能需处理 `module.`前缀。

## 7 分组实验脚本

| 脚本                           | 调度与注意事项                                          |
| ------------------------------ | ------------------------------------------------------- |
| `run_aug_comparison.sh`      | 3种增强并行，完成后汇总                                 |
| `run_attention.sh`           | ResNet18、CNN-SE、ResNet18-SE并行，复用历史standard CNN |
| `run_pretrained_finetune.sh` | 5模型并行，ViT单独采用AdamW                             |
| `run_arch_comparison.sh`     | compare依次训练4种从零架构                              |
| `run_gradcam.sh`             | 读取2个固定历史best.pt并行出图                          |

```bash
bash experiments/run_aug_comparison.sh
bash experiments/run_attention.sh
bash experiments/run_pretrained_finetune.sh
bash experiments/run_arch_comparison.sh
bash experiments/run_gradcam.sh
```

脚本中的GPU编号（`GPUS=(...)`数组）按本机8卡环境设置，在其他机器上运行前需按实际设备修改。

## 8 产物与评估

| 单次运行文件                     | 内容                                                                                |
| -------------------------------- | ----------------------------------------------------------------------------------- |
| `config.json`                  | 模型名与训练配置                                                                    |
| `history.csv/json`             | epoch、train_loss、train_acc、val_loss、val_acc、lr                                 |
| `checkpoints/best.pt`          | 验证最优epoch、state_dict、val_acc与配置                                            |
| `checkpoints/last.pt`          | 结束轮的同类状态                                                                    |
| `eval.json`                    | overall_acc、per_class_acc、confusion_matrix、misclassified、top_confusions、n_test |
| `figures/curves.png`           | 训练/验证loss与accuracy                                                             |
| `figures/confusion_matrix.png` | 测试混淆矩阵                                                                        |
| `figures/misclassified.png`    | 最高置信度的最多25张错误样本                                                        |

混淆矩阵行是真实类别、列是预测类别；每类准确率按该行正确数/样本数计算，等价于该类召回率。测试集类均衡，因此总体准确率等于每类正确比例的均值。

lr在scheduler.step之后记录。训练指标在增强与train模式下累计，验证在固定预处理与eval模式下累计。loss包含标签平滑，取epoch均值绘图而不是单个batch。
