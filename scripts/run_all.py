"""End-to-end run: baselines + 5-fold cross-validated from-scratch CNN.

Every number that appears in the README is written by this script into
results/metrics.json. Run it with:

    python -m scripts.run_all --data-root data/ESC-50-master

The script is deterministic given --seed: same folds (the dataset's official
ones), same augmentation stream, same initialisation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import CATEGORIES, build_feature_cache, load_cache  # noqa: E402
from src.train import train_fold  # noqa: E402


def pooled_features(X: np.ndarray) -> np.ndarray:
    """Cheap clip-level features: mean, std and max over time for each mel band."""
    return np.concatenate([X.mean(axis=2), X.std(axis=2), X.max(axis=2)], axis=1)


def run_baseline(kind: str, Xtr, ytr, Xva, yva) -> dict:
    """Fit a non-neural baseline on pooled features and score it on the fold."""
    Ftr, Fva = pooled_features(Xtr), pooled_features(Xva)
    if kind == "majority":
        majority = np.bincount(ytr).argmax()
        pred = np.full(len(yva), majority)
    elif kind == "logreg":
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        clf.fit(Ftr, ytr)
        pred = clf.predict(Fva)
    elif kind == "knn":
        clf = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=10, metric="cosine"))
        clf.fit(Ftr, ytr)
        pred = clf.predict(Fva)
    else:
        raise ValueError(kind)
    return {
        "accuracy": float(accuracy_score(yva, pred)),
        "macro_f1": float(f1_score(yva, pred, average="macro", zero_division=0)),
        "pred": pred,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/ESC-50-master")
    ap.add_argument("--cache", default="data/logmel_cache.npz")
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/metrics.json")
    ap.add_argument("--figures", default="results")
    args = ap.parse_args()

    data_root = ROOT / args.data_root
    cache_path = ROOT / args.cache
    if not cache_path.exists():
        print("no feature cache, building it (this decodes 2000 wav files once)")
        build_feature_cache(data_root, cache_path)
    d = load_cache(cache_path)
    X, y, fold = d["X"], d["y"], d["fold"]
    print(f"loaded X{X.shape} y{y.shape} folds {sorted(set(fold.tolist()))}")

    # Sanity check: the labels must line up with the 50 category names.
    assert X.shape[0] == 2000, "expected 2000 clips"
    assert len(set(y.tolist())) == 50, "expected 50 classes"
    assert CATEGORIES[0] == "dog"

    results = {
        "dataset": "ESC-50 (Piczak 2015), 2000 clips, 50 classes, 5 official folds",
        "input": {"n_mels": int(X.shape[1]), "n_frames": int(X.shape[2]), "sample_rate": 22050},
        "epochs": args.epochs,
        "seed": args.seed,
        "folds": [],
        "baselines": {},
    }

    fold_ids = sorted(set(fold.tolist()))[:args.folds]
    confusion_total = np.zeros((50, 50), dtype=np.int64)
    fold_dir = ROOT / "results" / "folds"
    fold_dir.mkdir(parents=True, exist_ok=True)
    for f in fold_ids:
        va = np.where(fold == f)[0]
        tr = np.where(fold != f)[0]
        cached = fold_dir / f"fold_{f}.json"
        if cached.exists():
            row = json.loads(cached.read_text())
            print(f"\nfold {f}: already done (acc {row['accuracy']:.4f}), reusing")
            results["folds"].append(row)
            continue
        print(f"\nfold {f}: train {len(tr)} val {len(va)}")
        t0 = time.time()
        ckpt = fold_dir / f"ckpt_fold_{f}.pt"
        out = train_fold(X, y, tr, va, epochs=args.epochs, seed=args.seed + f,
                         n_classes=50, verbose=True, checkpoint_path=ckpt)
        print(f"fold {f}: acc {out['accuracy']:.4f} macroF1 {out['macro_f1']:.4f} "
              f"({out['train_seconds']:.0f}s, {out['n_parameters']:,} params)")
        results["folds"].append({
            "fold": f,
            "accuracy": out["accuracy"],
            "macro_f1": out["macro_f1"],
            "train_seconds": round(out["train_seconds"], 1),
            "n_parameters": out["n_parameters"],
        })
        confusion_total += out["confusion"]

        for kind in ("majority", "logreg", "knn"):
            base = run_baseline(kind, X[tr], y[tr], X[va], y[va])
            results["baselines"].setdefault(kind, []).append(
                {"fold": f, "accuracy": base["accuracy"], "macro_f1": base["macro_f1"]})
            print(f"   baseline {kind:9s} acc {base['accuracy']:.4f}")
        del t0

        # Checkpoint this fold so a long run that gets cut short resumes here.
        fold_baselines = {}
        for kind, rows in results["baselines"].items():
            if rows and rows[-1]["fold"] == f:
                fold_baselines[kind] = {"accuracy": rows[-1]["accuracy"],
                                        "macro_f1": rows[-1]["macro_f1"]}
        row = {"fold": f, "accuracy": out["accuracy"], "macro_f1": out["macro_f1"],
               "train_seconds": round(out["train_seconds"], 1),
               "n_parameters": out["n_parameters"], "baselines": fold_baselines}
        cached.write_text(json.dumps(row, indent=2))
        if ckpt.exists():
            ckpt.unlink()  # fold finished; the checkpoint has no further use
        np.save(fold_dir / f"confusion_{f}.npy", out["confusion"])

    # Aggregate through the same function the standalone summariser uses, so the
    # numbers cannot drift between the two paths.
    from src.summary import summarize
    results = summarize(fold_dir, ROOT / args.out, n_classes=50, extra={
        "dataset": results["dataset"], "input": results["input"],
        "epochs": results["epochs"], "seed": results["seed"]})
    confusion_all = np.zeros((50, 50), dtype=np.int64)
    for f in fold_ids:
        path = fold_dir / f"confusion_{f}.npy"
        if path.exists():
            confusion_all += np.load(path)
    np.save(ROOT / args.figures / "confusion_matrix.npy", confusion_all)

    print("\nsummary")
    s_ = results["summary"]
    print(f"CNN {s_['n_folds']}-fold accuracy {s_['cnn_accuracy_mean']:.4f} "
          f"+/- {s_['cnn_accuracy_std']:.4f}, macro F1 {s_['cnn_macro_f1_mean']:.4f}")
    for kind, v in results["baselines"].items():
        print(f"{kind:9s} {v['accuracy_mean']:.4f}")
    print(f"wrote {ROOT / args.out}")
    return

if __name__ == "__main__":
    main()
