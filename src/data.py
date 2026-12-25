"""ESC-50 dataset handling: metadata, fold splits, feature cache, augmentation."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .audio import N_MELS, fix_length, load_wav, log_mel

N_FRAMES = 108          # 5 s at 22.05 kHz, hop 1024 -> 108 frames
CATEGORIES = ["dog", "rooster", "pig", "cow", "frog", "cat", "hen", "insects", "sheep", "crow",
              "rain", "sea_waves", "crackling_fire", "crickets", "chirping_birds", "water_drops",
              "wind", "pouring_water", "toilet_flush", "thunderstorm", "crying_baby", "sneezing",
              "clapping", "breathing", "coughing", "footsteps", "laughing", "brushing_teeth",
              "snoring", "drinking_sipping", "door_wood_knock", "mouse_click", "keyboard_typing",
              "door_wood_creaks", "can_opening", "washing_machine", "vacuum_cleaner", "clock_alarm",
              "clock_tick", "glass_breaking", "helicopter", "chainsaw", "siren", "car_horn",
              "engine", "train", "church_bells", "airplane", "fireworks", "hand_saw"]


def read_metadata(root: Path) -> list[dict]:
    """Read esc50.csv into a list of dicts, one per clip (2000 clips)."""
    with open(root / "meta" / "esc50.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["fold"] = int(r["fold"])
        r["target"] = int(r["target"])
    return rows


def build_feature_cache(root: Path, cache_path: Path) -> None:
    """Decode every clip once and store log-mel spectrograms in a single .npz.

    The cache holds float32 arrays X (n_clips, n_mels, n_frames), y (n_clips,)
    and fold (n_clips,), so the training script never touches audio again.
    """
    rows = read_metadata(root)
    xs, ys, folds, names = [], [], [], []
    for i, r in enumerate(rows):
        signal, sr = load_wav(str(root / "audio" / r["filename"]))
        spec = log_mel(signal, sr=sr)
        xs.append(fix_length(spec, N_FRAMES))
        ys.append(r["target"])
        folds.append(r["fold"])
        names.append(r["filename"])
        if (i + 1) % 250 == 0:
            print(f"  featurised {i + 1}/{len(rows)} clips", flush=True)
    X = np.stack(xs).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, X=X, y=np.array(ys), fold=np.array(folds),
                        filename=np.array(names))
    print(f"wrote {cache_path} with X{X.shape}, {X.nbytes / 1e6:.1f} MB uncompressed")


def load_cache(cache_path: Path) -> dict:
    d = np.load(cache_path, allow_pickle=False)
    return {"X": d["X"], "y": d["y"], "fold": d["fold"], "filename": d["filename"]}


# ---------------------------------------------------------------- augmentation
# Two cheap, standard spectrogram augmentations. Both are applied to the
# training split only; validation data is never touched.

def random_time_shift(spec: np.ndarray, rng: np.random.Generator, max_shift: int = 12) -> np.ndarray:
    """Roll the clip in time and zero what wraps around (a cheap shift)."""
    shift = int(rng.integers(-max_shift, max_shift + 1))
    if shift == 0:
        return spec
    out = np.roll(spec, shift, axis=1)
    if shift > 0:
        out[:, :shift] = 0.0
    else:
        out[:, shift:] = 0.0
    return out


def spec_augment(spec: np.ndarray, rng: np.random.Generator, n_freq_masks: int = 2,
                 n_time_masks: int = 2, freq_width: int = 8, time_width: int = 12) -> np.ndarray:
    """SpecAugment: zero out a few frequency bands and time spans."""
    out = spec.copy()
    n_mels, n_frames = out.shape
    for _ in range(n_freq_masks):
        w = int(rng.integers(0, freq_width + 1))
        if w == 0:
            continue
        f0 = int(rng.integers(0, max(1, n_mels - w)))
        out[f0:f0 + w, :] = 0.0
    for _ in range(n_time_masks):
        w = int(rng.integers(0, time_width + 1))
        if w == 0:
            continue
        t0 = int(rng.integers(0, max(1, n_frames - w)))
        out[:, t0:t0 + w] = 0.0
    return out


def mixup(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, alpha: float = 0.2):
    """Mixup on spectrograms. Returns mixed inputs and soft targets."""
    lam = float(rng.beta(alpha, alpha))
    perm = rng.permutation(len(x))
    mixed = lam * x + (1.0 - lam) * x[perm]
    targets = lam * y + (1.0 - lam) * y[perm]
    return mixed, targets
