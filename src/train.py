"""Training and evaluation for one fold."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .data import mixup, random_time_shift, spec_augment
from .model import AudioCNN, count_parameters


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_batches(idx: np.ndarray, batch_size: int, rng: np.random.Generator) -> list[np.ndarray]:
    order = rng.permutation(idx)
    return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]


def evaluate(model: nn.Module, X: np.ndarray, y: np.ndarray, batch_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size]).float()
            logits.append(model(xb).numpy())
    logits = np.concatenate(logits)
    return logits, logits.argmax(1)


def train_fold(X: np.ndarray, y: np.ndarray, train_idx: np.ndarray, val_idx: np.ndarray,
               epochs: int = 40, batch_size: int = 32, lr: float = 3e-3,
               weight_decay: float = 1e-4, augment: bool = True, seed: int = 0,
               n_classes: int = 50, verbose: bool = False,
               checkpoint_path=None) -> dict:
    """Train one model from scratch on train_idx and evaluate on val_idx.

    X and y are the full arrays; train_idx and val_idx are row indices into them.

    Returns a dict with the validation logits, predictions, per-epoch history
    and wall-clock training time. Nothing about the validation split is used
    for model selection: the last epoch is what gets scored, so the reported
    number is a single honest draw rather than a best-of-epochs pick.
    """
    set_seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(1)

    model = AudioCNN(n_classes=n_classes)
    n_params = count_parameters(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    y_onehot = np.eye(n_classes, dtype=np.float32)[y]
    history = []
    start_epoch = 1
    elapsed_before = 0.0  # wall time already spent on this fold in earlier sessions
    # Resume support: a fold takes longer than one session on a single CPU core,
    # so the state (weights, optimiser, schedule, RNG) is written after every
    # epoch and picked up again next time. Without this, a long run that is cut
    # short throws away every epoch it trained.
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        ckpt = torch.load(checkpoint_path, weights_only=False)
        if ckpt.get("epochs") == epochs and ckpt.get("seed") == seed:
            model.load_state_dict(ckpt["model"])
            opt.load_state_dict(ckpt["optimizer"])
            sched.load_state_dict(ckpt["scheduler"])
            rng.bit_generator.state = ckpt["rng"]
            history = ckpt["history"]
            start_epoch = ckpt["epoch"] + 1
            elapsed_before = float(ckpt.get("elapsed", 0.0))
            if verbose:
                print(f"    resuming from checkpoint at epoch {ckpt['epoch']}", flush=True)

    t0 = time.time()
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        epoch_loss, seen = 0.0, 0
        for batch in make_batches(train_idx, batch_size, rng):
            xb = X[batch].copy()
            if augment:
                for j in range(len(xb)):
                    xb[j] = spec_augment(random_time_shift(xb[j], rng), rng)
            xb_t = torch.from_numpy(xb).float()
            yb = y_onehot[batch]
            if augment and rng.random() < 0.5:
                mixed, soft = mixup(xb_t.numpy(), yb, rng)
                xb_t, yb_t = torch.from_numpy(mixed).float(), torch.from_numpy(soft)
            else:
                yb_t = torch.from_numpy(yb)
            opt.zero_grad()
            out = model(xb_t)
            loss = loss_fn(out, yb_t)
            loss.backward()
            opt.step()
            epoch_loss += float(loss.detach()) * len(batch)
            seen += len(batch)
        sched.step()
        if verbose and (epoch % 5 == 0 or epoch == epochs):
            _, pred = evaluate(model, X[val_idx], y[val_idx])
            acc = accuracy_score(y[val_idx], pred)
            print(f"    epoch {epoch:3d}  loss {epoch_loss / seen:.3f}  val_acc {acc:.4f}", flush=True)
        history.append({"epoch": epoch, "train_loss": epoch_loss / seen})
        if checkpoint_path is not None:
            torch.save({"epoch": epoch, "epochs": epochs, "seed": seed,
                        "model": model.state_dict(), "optimizer": opt.state_dict(),
                        "scheduler": sched.state_dict(), "rng": rng.bit_generator.state,
                        "elapsed": elapsed_before + (time.time() - t0),
                        "history": history}, checkpoint_path)
    train_seconds = elapsed_before + (time.time() - t0)

    logits, pred = evaluate(model, X[val_idx], y[val_idx])
    return {
        "logits": logits,
        "pred": pred,
        "y_true": y[val_idx],
        "history": history,
        "train_seconds": train_seconds,
        "n_parameters": n_params,
        "accuracy": float(accuracy_score(y[val_idx], pred)),
        "macro_f1": float(f1_score(y[val_idx], pred, average="macro", zero_division=0)),
        "confusion": confusion_matrix(y[val_idx], pred, labels=list(range(n_classes))),
    }
