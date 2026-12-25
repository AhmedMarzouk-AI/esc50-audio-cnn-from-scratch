"""Audio I/O and log-mel spectrogram extraction, written from scratch.

Only numpy and scipy are used here: no librosa, no torchaudio, no precomputed
features. The mel filterbank, the STFT framing and the resampling are all
explicit, because the point of this project is that the feature pipeline is
readable and testable rather than a black box.

Conventions (documented so the numbers in the README can be checked):
  - audio is mono, float32 in [-1, 1]
  - the model sees log-mel spectrograms: n_mels x frames, natural log of
    (power + eps), then per-clip mean/variance normalisation
"""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

SAMPLE_RATE = 22_050
N_FFT = 1024
HOP_LENGTH = 1024
N_MELS = 64
FMIN = 20.0
FMAX = 11_000.0
EPS = 1e-10


def load_wav(path: str) -> tuple[np.ndarray, int]:
    """Read a PCM wav file and return (mono float32 signal, sample rate)."""
    sr, data = wavfile.read(path)
    if data.ndim > 1:  # (frames, channels) -> mono
        data = data.mean(axis=1)
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    else:
        data = data.astype(np.float32)
    return data, sr


def resample(signal: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Polyphase resampling with the smallest integer ratio that is exact."""
    if sr_in == sr_out:
        return signal
    g = gcd(sr_in, sr_out)
    return resample_poly(signal, sr_out // g, sr_in // g).astype(np.float32)


def frame(signal: np.ndarray, frame_len: int, hop: int) -> np.ndarray:
    """Split a 1-D signal into overlapping frames, shape (n_frames, frame_len).

    The signal is padded with zeros at the end so that the final partial frame
    is kept. Centred framing (reflect padding of frame_len // 2) matches the
    usual convention and is what the reference check in tests/ compares to.
    """
    pad = frame_len // 2
    padded = np.pad(signal, (pad, pad), mode="reflect")
    n_frames = 1 + (len(padded) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n_frames)[:, None]
    return padded[idx]


def hz_to_mel(freq: np.ndarray | float) -> np.ndarray | float:
    """Slaney-style piecewise Hz -> mel mapping, as used by librosa by default."""
    freq = np.asarray(freq, dtype=np.float64)
    f_min, f_sp = 0.0, 200.0 / 3
    mels = (freq - f_min) / f_sp
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    if mels.ndim == 0:
        if freq >= min_log_hz:
            return min_log_mel + np.log(freq / min_log_hz) / logstep
        return mels
    log_t = freq >= min_log_hz
    mels = np.where(log_t, min_log_mel + np.log(np.maximum(freq, 1e-10) / min_log_hz) / logstep, mels)
    return mels


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    """Inverse of hz_to_mel."""
    mel = np.asarray(mel, dtype=np.float64)
    f_min, f_sp = 0.0, 200.0 / 3
    freqs = f_min + f_sp * mel
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    if mel.ndim == 0:
        if mel >= min_log_mel:
            return min_log_hz * np.exp(logstep * (mel - min_log_mel))
        return freqs
    log_t = mel >= min_log_mel
    return np.where(log_t, min_log_hz * np.exp(logstep * (mel - min_log_mel)), freqs)


def mel_filterbank(sr: int = SAMPLE_RATE, n_fft: int = N_FFT, n_mels: int = N_MELS,
                   fmin: float = FMIN, fmax: float = FMAX) -> np.ndarray:
    """Triangular mel filterbank, shape (n_mels, n_fft // 2 + 1).

    Each filter is a triangle over three consecutive mel-spaced points, with
    unit peak height. Rows are normalised by bandwidth (slaney norm) so that
    low-frequency bands are not over-weighted.
    """
    n_bins = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_bins)
    mel_pts = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    weights = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(n_mels):
        left, centre, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - left) / max(centre - left, EPS)
        down = (right - fft_freqs) / max(right - centre, EPS)
        tri = np.maximum(0.0, np.minimum(up, down))
        weights[m] = tri * (2.0 / max(right - left, EPS))
    return weights.astype(np.float32)


def stft_power(signal: np.ndarray, n_fft: int = N_FFT, hop: int = HOP_LENGTH) -> np.ndarray:
    """Hann-windowed power spectrogram, shape (n_fft // 2 + 1, n_frames)."""
    frames = frame(signal, n_fft, hop)
    window = np.hanning(n_fft).astype(np.float32)
    spec = np.fft.rfft(frames * window, n=n_fft, axis=1)
    return (np.abs(spec) ** 2).T.astype(np.float32)


def log_mel(signal: np.ndarray, sr: int = SAMPLE_RATE, n_fft: int = N_FFT,
            hop: int = HOP_LENGTH, n_mels: int = N_MELS, fmin: float = FMIN,
            fmax: float = FMAX, normalise: bool = True) -> np.ndarray:
    """Full pipeline: signal -> log-mel spectrogram of shape (n_mels, n_frames)."""
    signal = resample(signal, sr, SAMPLE_RATE) if sr != SAMPLE_RATE else signal
    power = stft_power(signal, n_fft, hop)
    fb = mel_filterbank(SAMPLE_RATE, n_fft, n_mels, fmin, fmax)
    mel = fb @ power
    out = np.log(mel + EPS).astype(np.float32)
    if normalise:
        out = (out - out.mean()) / (out.std() + 1e-5)
    return out


def fix_length(spec: np.ndarray, n_frames: int) -> np.ndarray:
    """Crop or zero-pad a spectrogram along time to exactly n_frames."""
    if spec.shape[1] >= n_frames:
        return spec[:, :n_frames]
    pad = n_frames - spec.shape[1]
    return np.pad(spec, ((0, 0), (0, pad)), mode="constant")
