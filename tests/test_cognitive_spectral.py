import mne
import numpy as np
import pytest

from phopymnehelper.analysis.computations.cognitive_spectral import (
    compute_cognitive_spectral_series,
    estimate_iaf_hz,
    fit_irasa_window,
    fit_specparam_window,
    resolve_posterior_channel_picks,
)
from phopymnehelper.analysis.computations.specific.cognitive_spectral_computation import CognitiveSpectralComputation


def _make_raw(ch_names, duration_sec=30.0, sfreq=128.0, alpha_hz=10.0, exponent=1.2):
    n = int(sfreq * duration_sec)
    t = np.arange(n) / sfreq
    pink = np.cumsum(np.random.randn(n)).astype(float)
    pink -= np.mean(pink)
    alpha = np.sin(2 * np.pi * alpha_hz * t)
    sig = pink + 0.5 * alpha
    data = np.stack([sig for _ in ch_names], axis=0)
    info = mne.create_info(ch_names=list(ch_names), sfreq=sfreq, ch_types=["eeg"] * len(ch_names))
    return mne.io.RawArray(data, info)


def test_resolve_posterior_channel_picks_epoc():
    raw = _make_raw(["AF3", "O1", "O2", "P7", "P8"])
    picks, names = resolve_posterior_channel_picks(raw)
    assert "O1" in names and "O2" in names
    assert picks.size >= 2


def test_irasa_and_iaf_on_synthetic():
    raw = _make_raw(["O1", "O2"])
    raw.filter(1.0, 40.0, verbose=False)
    sig = raw.get_data().mean(axis=0)
    sfreq = float(raw.info["sfreq"])
    freqs, fractal, periodic = fit_irasa_window(sig[: int(sfreq * 8)], sfreq)
    assert freqs.size > 0
    iaf = estimate_iaf_hz(freqs, periodic)
    assert np.isfinite(iaf)
    assert 7.0 <= iaf <= 14.0


def test_compute_cognitive_spectral_series_irasa_keys():
    raw = _make_raw(["O1", "O2", "P7", "P8"])
    result = compute_cognitive_spectral_series(raw, method="irasa", window_sec=2.0, step_sec=1.0, copy_raw=True)
    assert result["n_windows"] > 0
    assert result["method"] == "irasa"
    assert np.sum(np.isfinite(result["aperiodic_exponent"])) > 0
    assert "session_iaf_hz" in result
    assert "alpha_beta_ratio" in result


def test_compute_cognitive_spectral_series_specparam_keys():
    raw = _make_raw(["O1", "O2", "P7", "P8"])
    result = compute_cognitive_spectral_series(raw, method="specparam", window_sec=2.0, step_sec=1.0, copy_raw=True)
    assert result["n_windows"] > 0
    assert result["method"] == "specparam"
    assert np.sum(np.isfinite(result["aperiodic_exponent"])) > 0


def test_cognitive_spectral_dag_node_compute():
    raw = _make_raw(["O1", "O2"])
    from phopymnehelper.analysis.computations.protocol import RunContext, SessionFingerprint

    ctx = RunContext(session=SessionFingerprint(canonical_path="test", mtime=None, extra=()), raw=raw, extras={})
    node = CognitiveSpectralComputation()
    out = node.compute(ctx, {"window_sec": 2.0, "step_sec": 1.0, "method": "irasa"}, {})
    assert out["n_windows"] > 0