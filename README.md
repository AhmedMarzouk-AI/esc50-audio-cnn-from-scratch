# Environmental sound classification, from scratch

A convolutional network that classifies 50 kinds of environmental sound, with
the feature pipeline and the training loop written by hand and no pretrained
weights anywhere. Built to find out what a small network on one CPU core can
actually do, and to state the answer plainly when it is not impressive.

**Headline:** **0.649 accuracy (+/- 0.026) across the five official ESC-50
folds**, against **0.02 chance** and **0.412 for a logistic regression on
pooled mel statistics**. Published from-scratch CNNs reach 0.79-0.89 on this
dataset and pretrained ones reach 0.95-0.98, so this is a correct pipeline with a
training budget far below what those numbers assume. That gap is the honest
result, and the sections below say where it comes from.

| Fold | Accuracy | Macro F1 | Training time |
|---|---|---|---|
| 1 | 0.6550 | 0.6410 | n/a * |
| 2 | 0.6350 | 0.6211 | 9.5 min |
| 3 | 0.6350 | 0.6243 | 9.3 min |
| 4 | 0.6925 | 0.6665 | 9.9 min |
| 5 | 0.6275 | 0.6026 | 9.9 min |

\* Fold 1 was recovered from its per-epoch checkpoint after an interrupted run,
so its wall-clock time was not recorded; the averages below are over the four
folds that trained in a single session.

| Model | Accuracy | Macro F1 |
|---|---|---|
| Majority class | 0.020 | 0.001 |
| Logistic regression on pooled log-mel statistics | 0.412 | 0.401 |
| k-NN (k=10, cosine) on the same features | 0.329 | 0.323 |
| **CNN trained from scratch** | **0.649** | **0.631** |

Every number is written by `scripts/run_all.py` (or `python -m src.summary`) into
`results/metrics.json`, from this machine: **1 vCPU, 2 GB RAM, no GPU**.

## The problem

Given a five-second recording, decide which of 50 sound classes it is: dog,
chainsaw, church bells, snoring, glass breaking. The dataset is balanced (40
clips per class), so accuracy is a fair metric and chance is 2%.

## The data

ESC-50 (Piczak 2015), 2,000 clips, 50 classes, 5 official folds:
<https://github.com/karolpiczak/ESC-50>

The folds are prearranged so that clips derived from the same original Freesound
recording stay in one fold, which is what makes the official protocol honest:
otherwise the same source audio could appear in train and test and the score
would be measuring memorisation.

The dataset is **CC BY-NC 3.0**, so `scripts/download_data.py` fetches it rather
than this repository vendoring it.

One caveat worth knowing, from the dataset's own README: some original
recordings were band-limited before being cut into clips, and that preprocessing
can correlate with the class. It is a known flaw in ESC-50 that affects every
published number on it equally, and it is the reason a suspiciously high score
should be treated with suspicion rather than admiration.

## What I did

* **The features are hand-written** (`src/audio.py`): resampling by polyphase
  decimation, Hann-windowed STFT framing, a Slaney-style mel filterbank with
  triangular filters and bandwidth normalisation, log compression, and per-clip
  mean/variance normalisation. No librosa, no torchaudio, no precomputed
  features. `tests/test_audio.py` checks the STFT against a naive DFT and the
  mel mapping against its own inverse.
* **A small CNN from scratch** (`src/model.py`): four blocks of
  conv-BN-ReLU-conv-BN-ReLU-maxpool, global average and max pooling, dropout, 595,154
  parameters. Two 3x3 convolutions per block give the receptive field of a 5x5
  with fewer parameters, and global pooling avoids a huge classifier head, which
  is exactly the part that overfits 1,600 training clips.
* **Augmentation on the spectrogram**: random time shift, SpecAugment (two
  frequency masks, two time masks), and mixup on half the batches. Training data
  only; validation data is never touched.
* **The official 5-fold protocol**, training from scratch once per fold, so the
  reported number is a mean over five independent models rather than one lucky
  split.
* **Checkpointing every epoch.** A fold takes about 10 minutes on one
  core, which is longer than a single session, so the weights, optimiser,
  schedule and RNG state are written after every epoch and training resumes where
  it stopped. That is also why the reported training time is the accumulated
  time, not the last session's.

## Where it fails

* **The accuracy is well below published from-scratch results.** This network
  gets 0.649; published from-scratch CNNs on ESC-50 get 0.79-0.89 (EnvNet-v2
  0.789, AclNet 0.857, ACDNet 0.871), and pretrained transformers get 0.95-0.98
  (AST 0.957, BEATs 0.981). The gap is not a bug in the pipeline: it is
  22 epochs per fold on one CPU core, against the hundreds of epochs and
  heavy augmentation those results use on GPUs. A reader should treat this as
  "the pipeline works and the budget is the limit", not as "this is what the
  method achieves".
* **It is below human accuracy.** Human listeners score 0.813 on ESC-50. A model
  that is worse than a person on a task is not ready for anything unsupervised.
* **The errors are concentrated in exactly the classes you would expect.**
  The five most frequent mistakes: water_drops called clock_tick (11 times); helicopter called airplane (9 times); footsteps called fireworks (8 times); helicopter called wind (8 times); brushing_teeth called pouring_water (7 times).
* **Some classes are barely learned at all.** Averaged over the five folds, the
  weakest classes are helicopter (0.05 accuracy, 2 of 40 clips), engine (0.15),
  door_wood_creaks (0.23) and water_drops (0.25). Helicopter is confused with
  airplane and with wind, which is exactly the mistake a person would expect from
  a model that has only the spectrum and no motion cue.
* **Single-draw evaluation per fold.** Five folds give a mean and a standard
  deviation, but the test set is 400 clips per fold, so a 2-point difference
  between two architectures would not be resolvable here.
* **No waveform model.** Everything starts from a mel spectrogram, which throws
  away phase and fine temporal structure. Raw-waveform models (EnvNet-v2, AclNet)
  do better on this dataset, and that is a deliberate scope choice, not an
  oversight.

## Decisions, and how I would defend them

* **Why write the filterbank by hand.** Using librosa would have been three lines
  and would have made the project a wrapper around a library call. Writing it
  forced the questions that matter in audio work: what hop length, what window,
  how are the mel bands spaced, what does normalisation do to a quiet clip.
* **Why log-mel and not MFCCs.** MFCCs apply a DCT that decorrelates the bands
  and throws away fine spectral detail. For a CNN, the 2-D structure of log-mel
  is the point, and every strong result on ESC-50 uses log-mel or a learned
  filterbank rather than MFCCs.
* **Why the official folds.** A random split would put clips from the same
  source recording in train and test and inflate the score, for the same reason
  the readmission project groups by patient.
* **Why 22 epochs.** It is what fits a fixed compute budget on one core, chosen
  before the results were known so the budget could not be tuned to the outcome.
  Reporting the budget next to the score is the honest version of "we ran out of
  compute".
* **Why mixup and SpecAugment at all.** With 1,600 training clips, augmentation
  is the cheapest regulariser available; without it the training loss falls to
  near zero while validation stalls.
* **Why the baselines are in the table.** A logistic regression on pooled
  log-mel statistics gets 0.412, which is 64% of the CNN's accuracy for a
  fraction of the cost. That comparison is what tells a reader whether the
  convolutional structure earned its complexity.

## Reproducing

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py                 # ~600 MB download, unpacks 2,000 clips
python -m pytest tests -q                       # 6 tests, ~1 s
python scripts/run_all.py --epochs 22   # 5 folds, about 39 minutes on one core
```

If the run is interrupted, run the same command again: completed folds are read
from `results/folds/` and a partial fold resumes from its checkpoint. To rebuild
`results/metrics.json` from whatever folds exist without training anything:

```bash
python -m src.summary results/folds results/metrics.json
```

Hardware used: 1 vCPU, 2 GB RAM, no GPU. Peak memory is under 1 GB.

Outputs: `results/metrics.json` (per-fold accuracy, macro F1, training time,
baselines, per-class accuracy, the 15 most common confusions),
`results/folds/` (per-fold results and confusion matrices),
`results/confusion_matrix.npy` (the summed 50x50 matrix).

## Layout

```
src/audio.py     wav loading, resampling, STFT, hand-written mel filterbank, log-mel
src/data.py      ESC-50 metadata, fold splits, feature cache, augmentation
src/model.py     the CNN
src/train.py     one fold's training loop, with per-epoch checkpointing
src/summary.py   aggregation from fold files to metrics.json
scripts/run_all.py        the whole 5-fold run
scripts/download_data.py  fetch ESC-50
tests/           the feature pipeline, including the STFT-vs-DFT check
```

## Data licence

ESC-50 is CC BY-NC 3.0 (non-commercial). The dataset is downloaded, never
committed. If you reuse this code, cite Piczak (2015).
