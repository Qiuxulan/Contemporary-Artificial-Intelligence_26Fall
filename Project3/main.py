"""Entry point — 当代人工智能作业三: CIFAR-10 image classification.

Usage:
  python main.py train   --model resnet18 [options]
  python main.py eval    --model resnet18 --checkpoint <path/to/best.pt>
  python main.py compare --models baseline_cnn resnet18 vgg16 mobilenet_v2 [options]
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from src.data import CLASSES, get_dataloaders
from src.evaluate import evaluate
from src.models import MODEL_REGISTRY, get_model
from src.train import train_model
from src.utils import get_device, load_checkpoint, set_seed
from src.visualize import (ensure_dir, plot_arch_comparison,
                           plot_confusion_matrix, plot_curves,
                           plot_misclassified)

# 默认训练配方：从零训练的基准配置，命令行参数可逐项覆盖
DEFAULT_CONFIG = dict(
    epochs=100, batch_size=128, lr=0.1, momentum=0.9, weight_decay=5e-4,
    label_smoothing=0.1, early_stop_patience=20, use_amp=True,
    val_ratio=0.1, seed=42, aug="standard", data_dir="./data", num_workers=8,
    img_size=32, optimizer="sgd",
)


def norm_of(model_name: str) -> str:
    """Pretrained backbones (_pt) expect ImageNet normalization."""
    # 按模型名后缀选择归一化统计量：_pt 用 ImageNet，其余用 CIFAR-10
    return "imagenet" if model_name.endswith("_pt") else "cifar"


def build_model(name: str, device: torch.device, gpus: str = "0") -> torch.nn.Module:
    model = get_model(name).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {name} | params: {n_params / 1e6:.2f}M")
    # gpus="all" 且有多卡时用 DataParallel 包装（单卡/默认不启用）
    # 本实验每个模型都是用单卡跑所以没用到
    if gpus == "all" and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
        print(f"using DataParallel on {torch.cuda.device_count()} GPUs")
    return model


def run_eval_and_figures(model, loaders, device, out_dir: str, norm: str = "cifar") -> dict:
    """Evaluate on the test set and produce all required figures/metrics."""
    results = evaluate(model, loaders["test"], device, CLASSES)
    fig_dir = ensure_dir(os.path.join(out_dir, "figures"))
    plot_confusion_matrix(results["confusion_matrix"], CLASSES,
                          os.path.join(fig_dir, "confusion_matrix.png"))
    plot_misclassified(results["misclassified"],
                       os.path.join(fig_dir, "misclassified.png"), norm=norm)

    # 写 eval.json：矩阵转 list、误分类样本剔除图像张量，保证可 JSON 序列化
    serializable = {k: v for k, v in results.items()
                    if k not in ("confusion_matrix", "misclassified")}
    serializable["confusion_matrix"] = results["confusion_matrix"].tolist()
    serializable["misclassified"] = [{k: v for k, v in m.items() if k != "image"}
                                     for m in results["misclassified"]]
    with open(os.path.join(out_dir, "eval.json"), "w") as f:
        json.dump(serializable, f, indent=2)

    # 终端打印总体/每类准确率和前 5 个易混淆方向
    print(f"\ntest overall accuracy: {results['overall_acc']:.4f}  (n={results['n_test']})")
    print("per-class accuracy:")
    for c, a in results["per_class_acc"].items():
        print(f"  {c:<12s} {a:.4f}")
    print("top confusions (true -> pred):")
    for item in results["top_confusions"][:5]:
        print(f"  {item['true']} -> {item['pred']}: {item['count']}")
    return results


def run_experiment(model_name: str, cfg: dict, gpus: str, run_dir: str) -> tuple:
    """Full pipeline for one architecture: train -> load best -> evaluate."""
    ensure_dir(run_dir)
    set_seed(cfg["seed"])
    device = get_device()

    loaders = get_dataloaders(cfg["data_dir"], cfg["batch_size"], cfg["val_ratio"],
                              cfg["seed"], cfg["aug"], cfg["num_workers"],
                              cfg["img_size"], norm_of(model_name))
    print(f"data: {len(loaders['train'].dataset)} train / "
          f"{len(loaders['val'].dataset)} val / {len(loaders['test'].dataset)} test")

    # 先保存配置再训练，保证 run 目录自包含、可复现
    model = build_model(model_name, device, gpus)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({"model": model_name, **cfg}, f, indent=2)

    best_val_acc, history = train_model(model, loaders, cfg, run_dir)
    ensure_dir(os.path.join(run_dir, "figures"))
    plot_curves(history, os.path.join(run_dir, "figures", "curves.png"), title=model_name)

    # evaluate the BEST checkpoint (by val accuracy), not the last one
    ckpt = load_checkpoint(os.path.join(run_dir, "checkpoints", "best.pt"), device)
    model.load_state_dict(ckpt["model"])
    results = run_eval_and_figures(model, loaders, device, run_dir, norm_of(model_name))
    results["best_val_acc"] = best_val_acc
    return history, results


def cmd_train(args):
    # 命令行显式给出的参数覆盖默认配方（未给的保持 None，不覆盖）
    cfg = {**DEFAULT_CONFIG, **{k: v for k, v in vars(args).items()
                                if k in DEFAULT_CONFIG and v is not None}}
    run_dir = args.output or os.path.join(
        "results", f"{args.model}_{time.strftime('%Y%m%d_%H%M%S')}")
    run_experiment(args.model, cfg, args.gpus, run_dir)
    print(f"\nall outputs saved to {run_dir}/")


def cmd_eval(args):
    # 重新评估已有 checkpoint：训练配置从 ckpt 里恢复，保证预处理与训练时一致
    cfg = DEFAULT_CONFIG
    device = get_device()
    ckpt = load_checkpoint(args.checkpoint, device)
    cfg.update({k: v for k, v in ckpt.get("config", {}).items() if k in cfg})
    loaders = get_dataloaders(cfg["data_dir"], cfg["batch_size"], cfg["val_ratio"],
                              cfg["seed"], cfg["aug"], cfg["num_workers"],
                              cfg["img_size"], norm_of(args.model))
    model = build_model(args.model, device, args.gpus)
    model.load_state_dict(ckpt["model"])
    # 输出写回 checkpoint 所属的运行目录（覆盖旧的 eval.json 和图）
    out_dir = os.path.dirname(os.path.dirname(args.checkpoint))
    run_eval_and_figures(model, loaders, device, out_dir, norm_of(args.model))


def cmd_compare(args):
    """Train several architectures with the same recipe and compare them."""
    cfg = {**DEFAULT_CONFIG, **{k: v for k, v in vars(args).items()
                                if k in DEFAULT_CONFIG and v is not None}}
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    histories, results = {}, {}
    for name in args.models:
        print(f"\n{'=' * 60}\n>>> architecture: {name}\n{'=' * 60}")
        run_dir = os.path.join("results", f"{name}_{timestamp}")
        histories[name], results[name] = run_experiment(name, cfg, args.gpus, run_dir)

    # 汇总：验证曲线对比图 + Markdown表格
    cmp_dir = ensure_dir(os.path.join("results", f"comparison_{timestamp}"))
    plot_arch_comparison(histories, results,
                         os.path.join(cmp_dir, "arch_comparison.png"))

    lines = ["# Architecture comparison (CIFAR-10)", "",
             "| model | params | best val acc | test acc | per-class min acc |",
             "|---|---|---|---|---|"]
    for name in args.models:
        params = sum(p.numel() for p in get_model(name).parameters()) / 1e6
        r = results[name]
        lines.append(f"| {name} | {params:.2f}M | {r['best_val_acc']:.4f} | "
                     f"{r['overall_acc']:.4f} | {min(r['per_class_acc'].values()):.4f} |")
    summary = "\n".join(lines)
    with open(os.path.join(cmp_dir, "summary.md"), "w") as f:
        f.write(summary + "\n")
    print(f"\n{summary}\n\ncomparison outputs saved to {cmp_dir}/")


def cmd_gradcam(args):
    """Visualize Grad-CAM heatmaps for test samples (correct + misclassified)."""
    from src.evaluate import predict_all
    from src.gradcam import GradCAM, find_last_conv, plot_gradcam

    # 加载 checkpoint 并恢复训练时的预处理配置
    device = get_device()
    ckpt = load_checkpoint(args.checkpoint, device)
    cfg = dict(DEFAULT_CONFIG)
    cfg.update({k: v for k, v in ckpt.get("config", {}).items() if k in cfg})
    norm = norm_of(args.model)

    loaders = get_dataloaders(cfg["data_dir"], cfg["batch_size"], cfg["val_ratio"],
                              cfg["seed"], cfg["aug"], cfg["num_workers"],
                              cfg["img_size"], norm)
    model = build_model(args.model, device, args.gpus)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # 定位最后一个卷积层作为 Grad-CAM 的目标层
    target = find_last_conv(model)
    cam = GradCAM(model, target)

    # 在整个测试集上预测一次，挑出置信度最高的 N 个正确样本和 N 个错误样本
    images, targets, preds, confs = predict_all(model, loaders["test"], device)
    correct = np.where((preds == targets).numpy())[0]
    wrong = np.where((preds != targets).numpy())[0]
    correct = correct[np.argsort(-confs.numpy()[correct])][:args.n_correct]
    wrong = wrong[np.argsort(-confs.numpy()[wrong])][:args.n_wrong]

    # 对每个选中样本计算热力图并收集画图条目
    items = []
    for idx in list(correct) + list(wrong):
        x = images[idx:idx + 1].to(device)
        heat, _ = cam(x)
        tag = "correct" if preds[idx] == targets[idx] else "WRONG"
        items.append({
            "image": images[idx], "cam": heat,
            "title": f"[{tag}] true: {CLASSES[targets[idx]]}\npred: {CLASSES[preds[idx]]} ({confs[idx]:.2f})",
        })

    out_dir = ensure_dir(args.output or os.path.join(
        "results", f"gradcam_{args.model}_{time.strftime('%Y%m%d_%H%M%S')}"))
    plot_gradcam(items, os.path.join(out_dir, "gradcam.png"), norm)
    print(f"Grad-CAM figure saved to {out_dir}/gradcam.png "
          f"({len(correct)} correct + {len(wrong)} misclassified, target layer: "
          f"{type(target).__name__})")


def cmd_summarize(args):
    """Aggregate results of finished runs into a table + comparison figure."""
    # 只读已有 run 目录的三个 JSON，不训练、不评估
    histories, results, rows = {}, {}, []
    for run_dir in sorted(args.runs):
        with open(os.path.join(run_dir, "config.json")) as f:
            cfg = json.load(f)
        with open(os.path.join(run_dir, "history.json")) as f:
            history = json.load(f)
        with open(os.path.join(run_dir, "eval.json")) as f:
            ev = json.load(f)
        name = os.path.basename(run_dir.rstrip("/"))
        histories[name], results[name] = history, ev
        # 旧版 eval.json 没有 best_val_acc 字段时，从训练历史里取最大值兜底
        best_val = ev.get("best_val_acc", max(r["val_acc"] for r in history))
        results[name]["best_val_acc"] = best_val
        rows.append((name, cfg["model"], cfg["aug"], cfg["img_size"],
                     len(history), best_val, ev["overall_acc"],
                     min(ev["per_class_acc"].values())))

    lines = ["# Experiment summary", "",
             "| run | model | aug | img_size | epochs | best val acc | test acc | min class acc |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) if not isinstance(x, float) else f"{x:.4f}"
                                       for x in r) + " |")
    summary = "\n".join(lines)
    print(summary)

    out_dir = ensure_dir(args.output or os.path.join(
        "results", f"summary_{time.strftime('%Y%m%d_%H%M%S')}"))
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(summary + "\n")
    plot_arch_comparison(histories, results,
                         os.path.join(out_dir, "comparison.png"))
    print(f"\nsummary saved to {out_dir}/")


def parse_bool(value):
    if value.lower() not in ("true", "false"):
        raise argparse.ArgumentTypeError("expected True or False")
    return value.lower() == "true"


def main():
    # argparse 子命令结构：每个子命令一个 cmd_* 函数，set_defaults(func=...) 绑定
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p, with_model=True):
        # train/compare 共用的参数：模型名 + 默认配方的每一项（类型自动继承）
        if with_model:
            p.add_argument("--model", default="baseline_cnn", choices=list(MODEL_REGISTRY))
        p.add_argument("--gpus", default="0", help="'0', '0,1' (via CUDA_VISIBLE_DEVICES) or 'all' for DataParallel")
        for k, v in DEFAULT_CONFIG.items():
            p.add_argument(f"--{k}", type=parse_bool if isinstance(v, bool) else type(v),
                           default=None, help=f"default: {v}")

    p_train = sub.add_parser("train", help="train one model and evaluate it")
    add_common(p_train)
    p_train.add_argument("--output", default=None, help="output dir (default: results/<model>_<ts>)")
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("eval", help="re-evaluate a trained checkpoint on the test set")
    p_eval.add_argument("--model", required=True, choices=list(MODEL_REGISTRY))
    p_eval.add_argument("--checkpoint", required=True)
    p_eval.add_argument("--gpus", default="0")
    p_eval.set_defaults(func=cmd_eval)

    p_cmp = sub.add_parser("compare", help="train & compare several architectures")
    p_cmp.add_argument("--models", nargs="+", default=list(MODEL_REGISTRY),
                       choices=list(MODEL_REGISTRY))
    add_common(p_cmp, with_model=False)
    p_cmp.set_defaults(func=cmd_compare)

    p_sum = sub.add_parser("summarize", help="aggregate finished runs into a summary")
    p_sum.add_argument("--runs", nargs="+", required=True, help="run directories")
    p_sum.add_argument("--output", default=None)
    p_sum.set_defaults(func=cmd_summarize)

    p_gc = sub.add_parser("gradcam", help="visualize Grad-CAM for a checkpoint")
    p_gc.add_argument("--model", required=True, choices=list(MODEL_REGISTRY))
    p_gc.add_argument("--checkpoint", required=True)
    p_gc.add_argument("--n_correct", type=int, default=6)
    p_gc.add_argument("--n_wrong", type=int, default=6)
    p_gc.add_argument("--gpus", default="0")
    p_gc.add_argument("--output", default=None)
    p_gc.set_defaults(func=cmd_gradcam)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
