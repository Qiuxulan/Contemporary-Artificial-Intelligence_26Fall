"""Training loop: SGD + momentum, cosine LR schedule, early stopping,
mixed precision (AMP), best-checkpoint tracking."""

import os
import time

import torch
import torch.nn as nn

from .utils import AverageMeter, HistoryLogger, save_checkpoint


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    """One pass over a loader. If optimizer is None, runs in eval mode."""
    training = optimizer is not None
    model.train() if training else model.eval()

    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, targets in loader:
            # 把数据从内存搬到 GPU 显存
            images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            # 混合精度环境，enabled=scaler is not None 训练时开了 AMP 就用半精度（float16）算，更快且省显存；验证时 scaler=None 退回全精度
            with torch.autocast("cuda", enabled=scaler is not None):
                logits = model(images)
                loss = criterion(logits, targets)

            if training:
                # set_to_none=True 比清成 0 更省内存
                optimizer.zero_grad(set_to_none=True)
                if scaler is None:
                    loss.backward()
                    optimizer.step()
                else:
                    scaler.scale(loss).backward()  # 缩放loss后反向传播
                    scaler.step(optimizer)  # 还原梯度并更新参数；溢出时跳过本次更新
                    scaler.update()  # 更新缩放倍数，不重试当前批次

            acc = (logits.argmax(1) == targets).float().mean().item()
            loss_meter.update(loss.item(), images.size(0))
            acc_meter.update(acc, images.size(0))
    return loss_meter.avg, acc_meter.avg


def train_model(model, loaders, cfg: dict, out_dir: str):
    """Train a model and return (best_val_acc, history records).

    cfg keys: epochs, lr, momentum, weight_decay, label_smoothing,
              early_stop_patience, use_amp
    """
    device = next(model.parameters()).device
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.0))  # 标签平滑 防止过拟合
    opt_name = cfg.get("optimizer", "sgd")
    # 两种优化器 SGD+动量、权重衰减；AdamW自适应步长
    if opt_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg["lr"],
                                    momentum=cfg.get("momentum", 0.9),
                                    weight_decay=cfg.get("weight_decay", 5e-4),
                                    nesterov=True)
    elif opt_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                      weight_decay=cfg.get("weight_decay", 5e-4))
    else:
        raise ValueError(f"unknown optimizer: {opt_name}")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR( # 余弦退火
        optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda") if cfg.get("use_amp", True) and device.type == "cuda" else None # 混合精度缩放器

    logger = HistoryLogger(out_dir)
    best_val_acc, best_epoch, epochs_no_improve = 0.0, -1, 0
    patience = cfg.get("early_stop_patience", 20)  # 连续patience个epoch验证准确率未提高时早停

    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, loaders["train"], criterion,
                                          device, optimizer, scaler) # 传了optimizer和scaler就判定为训练 否则是evaluation
        val_loss, val_acc = run_epoch(model, loaders["val"], criterion, device)
        scheduler.step()  # 一轮结束lr下降

        record = {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                  "val_loss": val_loss, "val_acc": val_acc,
                  "lr": optimizer.param_groups[0]["lr"]}
        logger.log(record)

        improved = val_acc > best_val_acc
        if improved:
            best_val_acc, best_epoch, epochs_no_improve = val_acc, epoch, 0
            save_checkpoint({"epoch": epoch, "model": model.state_dict(),
                             "val_acc": val_acc, "config": cfg},
                            os.path.join(out_dir, "checkpoints", "best.pt"))
        else:
            epochs_no_improve += 1

        print(f"[epoch {epoch:3d}/{cfg['epochs']}] "
              f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f} | "
              f"lr {record['lr']:.4f} | {time.time() - t0:.1f}s"
              + ("  *best*" if improved else ""))

        if epochs_no_improve >= patience:
            print(f"early stopping: no val improvement for {patience} epochs "
                  f"(best {best_val_acc:.4f} @ epoch {best_epoch})")
            break

    save_checkpoint({"epoch": epoch, "model": model.state_dict(),
                     "val_acc": val_acc, "config": cfg},
                    os.path.join(out_dir, "checkpoints", "last.pt"))
    return best_val_acc, logger.records
