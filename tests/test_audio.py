"""Tests for the hand-written feature pipeline.

These check the two things that would quietly break every number in the README:
a wrong mel mapping, and a framing bug that shifts the signal in time.
"""

import numpy as np
import pytest

from src.audio import (frame, hz_to_mel, log_mel, mel_filterbank, mel_to_hz,
                       resample, stft_power)


def test_mel_hz_roundtrip():
    freqs = np.array([0.0, 50.0, 440.0, 1000.0, 4000.0, 11000.0])
    assert np.allclose(mel_to_hz(hz_to_mel(freqs)), freqs, rtol=1e-9)


def test_filterbank_shape_and_nonneg():
    fb = mel_filterbank(sr=22050, n_fft=1024, n_mels=64)
    assert fb.shape == (64, 513)
    assert (fb >= 0).all()
    # Every filter must cover at least one FFT bin, otherwise a band is dead.
    assert (fb.sum(axis=1) > 0).all()


def test_stft_matches_naive_dft():
    rng = np.random.default_rng(0)
    signal = rng.standard_normal(4096).astype(np.float32)
    power = stft_power(signal, n_fft=256, hop=128)
    frames = frame(signal, 256, 128)
    naive = np.abs(np.fft.rfft(frames[3] * np.hanning(256))) ** 2
    assert np.allclose(power[:, 3], naive, rtol=1e-4, atol=1e-4)


def test_resample_halves_length():
    signal = np.random.default_rng(1).standard_normal(44100).astype(np.float32)
    out = resample(signal, 44100, 22050)
    assert abs(len(out) - 22050) <= 1


def test_log_mel_shape_and_normalisation():
    rng = np.random.default_rng(0)
    signal = (0.1 * rng.standard_normal(22050 * 5)).astype(np.float32)
    spec = log_mel(signal, sr=22050)
    assert spec.shape == (64, 108)
    assert abs(float(spec.mean())) < 1e-4  # per-clip mean/variance normalisation
    assert float(spec.std()) == pytest.approx(1.0, rel=1e-3)


def test_silence_is_handled_without_nan():
    """A silent clip must not produce NaN: the epsilon in log() exists for this."""
    spec = log_mel(np.zeros(22050 * 5, dtype=np.float32), sr=22050)
    assert np.isfinite(spec).all()
