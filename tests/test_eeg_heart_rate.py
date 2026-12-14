"""Tests for EEG-approximated heart-rate recovery (ICA + QRS)."""

from __future__ import annotations

import numpy as np
import pytest

from phopymnehelper.analysis.computations.eeg_registry import EEGComputationRegistryHelper
from phopymnehelper.analysis.computations.protocol import DEFAULT_REGISTRY
from phopymnehelper.analysis.computations.specific.eeg_heart_rate import (
    HR_BPM_COLUMN,
    HR_SQI_COLUMN,
    EegHeartRateComputation,
)


def _synthetic_pulse_eeg(*, n_ch: int = 14, sfreq: float = 128.0, duration_s: float = 30.0, bpm: float = 72.0, rng_seed: int = 11) -> tuple[np.ndarray, np.ndarray, float]:
    """Build multi-channel EEG with a shared QRS-like pulse mixed into every channel."""
    rng = np.random.default_rng(rng_seed)
    n = int(round(duration_s * sfreq))
    t = np.arange(n, dtype=float) / float(sfreq)
    noise = rng.standard_normal((n_ch, n)) * 5e-6
    ibi = 60.0 / float(bpm)
    beat_times = np.arange(1.0, duration_s - 0.5, ibi)
    pulse = np.zeros(n, dtype=float)
    for bt in beat_times:
        i0 = int(round(bt * sfreq))
        # Triangular QRS-like spike (~80 ms)
        half = max(1, int(0.04 * sfreq))
        for k in range(-half, half + 1):
            idx = i0 + k
            if 0 <= idx < n:
                pulse[idx] += (1.0 - abs(k) / float(half)) * 80e-6
        ## END for k in range(-half, half + 1)...
    ## END for bt in beat_times...
    # Shared pulse with slight channel gains so ICA can separate it
    gains = 0.6 + 0.8 * rng.random(n_ch)
    data = noise + gains[:, None] * pulse[None, :]
    return data, t, float(bpm)


def test_registry_has_eeg_heart_rate_opt_in():
    from phopymnehelper.analysis.computations.eeg_registry import EEG_COMPUTATION_IDS_ORDERED

    EEGComputationRegistryHelper.ensure_default_eeg_registry()
    assert DEFAULT_REGISTRY.has("eeg_heart_rate")
    assert "eeg_heart_rate" not in EEG_COMPUTATION_IDS_ORDERED


def test_synthetic_pulse_recovers_bpm_near_truth():
    data, t, true_bpm = _synthetic_pulse_eeg(duration_s=40.0, bpm=72.0)
    result = EegHeartRateComputation.compute_eeg_heart_rate_from_samples(data, 128.0, t_unix=t, min_sqi=0.15, n_components=8)
    assert result["n_beats"] >= 10
    bpm = np.asarray(result[HR_BPM_COLUMN], dtype=float)
    assert bpm.size >= 10
    median_bpm = float(np.nanmedian(bpm))
    assert abs(median_bpm - true_bpm) < 8.0
    assert float(result["cardiac_ic_score"]) >= 0.15
    beat_iv = result["beat_intervals_df"]
    assert len(beat_iv) == int(result["n_beats"])
    assert "t_start" in beat_iv.columns
    assert HR_BPM_COLUMN in beat_iv.columns


def test_low_sqi_noise_returns_empty_beats():
    rng = np.random.default_rng(99)
    n_ch, n = 14, int(128 * 20)
    data = rng.standard_normal((n_ch, n)) * 1e-6
    t = np.arange(n, dtype=float) / 128.0
    result = EegHeartRateComputation.compute_eeg_heart_rate_from_samples(data, 128.0, t_unix=t, min_sqi=0.55, n_components=8)
    assert int(result["n_beats"]) == 0
    assert len(result["beat_intervals_df"]) == 0
    assert np.asarray(result[HR_BPM_COLUMN]).size == 0
    detailed = result["detailed_df"]
    assert len(detailed) == 0
    assert HR_BPM_COLUMN in detailed.columns
    assert HR_SQI_COLUMN in detailed.columns


def test_from_detailed_df_columns():
    data, t, _ = _synthetic_pulse_eeg(duration_s=25.0, bpm=80.0)
    ch_names = [f"Ch{i}" for i in range(data.shape[0])]
    df = { "t": t }
    for i, name in enumerate(ch_names):
        df[name] = data[i]
    ## END for i, name in enumerate(ch_names)...
    import pandas as pd
    detailed_in = pd.DataFrame(df)
    out = EegHeartRateComputation.compute_eeg_heart_rate_from_detailed_df(detailed_in, ch_names, 128.0, min_sqi=0.15, n_components=8)
    assert "t" in out.columns
    assert HR_BPM_COLUMN in out.columns
    if len(out) > 0:
        assert float(np.nanmedian(out[HR_BPM_COLUMN])) == pytest.approx(80.0, abs=10.0)
