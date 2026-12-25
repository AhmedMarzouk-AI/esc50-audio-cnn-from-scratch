"""Aggregate per-fold results into one metrics file.

Kept separate from the training script for two reasons: a long cross-validation
run can be resumed or summarised without retraining anything, and the aggregation
logic is the part a reader most wants to check (means, standard deviations,
per-class accuracy, top confusions) so it should be readable on its own.

Usage:
    python -m src.summary results/folds results/metrics.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data import CATEGORIES


def summarize(fold_dir: Path, out_path: Path, n_classes: int = 50,
              extra: dict | None = None) -> dict:
    """Read fold_*.json and confusion_*.npy, write metrics.json, return it."""
    fold_files = sorted(fold_dir.glob("fold_*.json"))
    if not fold_files:
        raise SystemExit(f"no fold results in {fold_dir}")
    folds = [json.loads(p.read_text()) for p in fold_files]
    folds.sort(key=lambda r: r["fold"])

    accs = np.array([f["accuracy"] for f in folds])
    f1s = np.array([f["macro_f1"] for f in folds])
    # A fold resumed from a checkpoint reports its accumulated time; a fold that
    # was recovered from a completed checkpoint may report 0, so it is excluded
    # from the timing average rather than dragging it down.
    times = np.array([f["train_seconds"] for f in folds if f["train_seconds"] > 0])

    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    for f in folds:
        path = fold_dir / f"confusion_{f['fold']}.npy"
        if path.exists():
            confusion += np.load(path)

    results = dict(extra or {})
    results["folds"] = folds
    results["summary"] = {
        "n_folds": len(folds),
        "cnn_accuracy_mean": float(accs.mean()),
        "cnn_accuracy_std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
        "cnn_macro_f1_mean": float(f1s.mean()),
        "cnn_macro_f1_std": float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0,
        "train_seconds_mean": float(times.mean()) if len(times) else None,
        "chance_accuracy": 1.0 / n_classes,
    }

    baselines: dict[str, list] = {}
    for f in folds:
        for kind, vals in f.get("baselines", {}).items():
            baselines.setdefault(kind, []).append({"fold": f["fold"], **vals})
    results["baselines"] = {
        kind: {
            "per_fold": rows,
            "accuracy_mean": float(np.mean([r["accuracy"] for r in rows])),
            "accuracy_std": float(np.std([r["accuracy"] for r in rows], ddof=1))
            if len(rows) > 1 else 0.0,
        }
        for kind, rows in baselines.items()
    }

    total = confusion.sum()
    per_class = {}
    for c in range(n_classes):
        support = int(confusion[c].sum())
        correct = int(confusion[c, c])
        per_class[CATEGORIES[c]] = {
            "accuracy": (correct / support) if support else None,
            "n": support,
        }
    results["per_class"] = per_class
    results["n_predictions"] = int(total)

    off = confusion.copy()
    np.fill_diagonal(off, 0)
    order = np.argsort(off.ravel())[::-1][:15]
    results["top_confusions"] = [
        {"true": CATEGORIES[i], "predicted": CATEGORIES[j], "count": int(off[i, j])}
        for idx in order
        for i, j in [np.unravel_index(idx, off.shape)]
        if off[i, j] > 0
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    import sys
    fold_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "results/folds")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "results/metrics.json")
    r = summarize(fold_dir, out)
    s = r["summary"]
    print(f"folds {s['n_folds']}: accuracy {s['cnn_accuracy_mean']:.4f} "
          f"+/- {s['cnn_accuracy_std']:.4f}, macro F1 {s['cnn_macro_f1_mean']:.4f}")
    for kind, v in r["baselines"].items():
        print(f"  {kind:9s} {v['accuracy_mean']:.4f}")
    print(f"wrote {out}")
