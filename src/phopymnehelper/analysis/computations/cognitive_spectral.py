"""Longitudinal cognitive spectral metrics: aperiodic 1/f, IAF, alpha/beta, posterior alpha suppression.

IRASA (scipy-only) for live sliding analysis; specparam for offline batch fits.
Emotiv Epoc X posterior ROI: O1/O2/P7/P8.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import mne
import numpy as np
import pandas as pd
from scipy import signal

logger = logging.getLogger(__name__)

DEFAULT_WINDOW_SEC: float = 4.0
DEFAULT_STEP_SEC: float = 1.0
DEFAULT_BASELINE_SEC: float = 120.0
DEFAULT_L_FREQ: float = 1.0
DEFAULT_H_FREQ: float = 45.0
DEFAULT_FIT_FMIN: float = 2.0
DEFAULT_FIT_FMAX: float = 40.0
DEFAULT_IAF_FMIN: float = 7.0
DEFAULT_IAF_FMAX: float = 14.0
DEFAULT_FALLBACK_IAF_HZ: float = 10.0

_POSTERIOR_NAMES: Tuple[str, ...] = ("O1", "O2", "P7", "P8", "PZ", "Pz", "Oz", "OZ")
_POSTERIOR_FALLBACK: Tuple[str, ...] = ("P3", "P4", "T7", "T8")

DEFAULT_IRASA_HSET: Tuple[float, ...] = tuple(np.round(np.arange(1.1, 2.05, 0.05), 2))

COGNITIVE_SPECTRAL_SERIES_KEYS: Tuple[str, ...] = (
    "times",
    "aperiodic_exponent",
    "aperiodic_offset",
    "iaf_hz",
    "alpha_power",
    "beta_power",
    "alpha_beta_ratio",
    "posterior_alpha_suppression_db",
)


def resolve_posterior_channel_picks(raw: mne.io.BaseRaw) -> Tuple[np.ndarray, List[str]]:
    """Resolve posterior channel indices for Epoc X (O1/O2/P7/P8 preferred)."""
    name_to_idx = {ch: i for i, ch in enumerate(raw.ch_names)}
    bads = set(raw.info.get("bads") or [])
    picked: List[str] = []
    for ch in _POSTERIOR_NAMES:
        if ch in name_to_idx and ch not in bads and ch not in picked:
            picked.append(ch)
    ## END for ch in _POSTERIOR_NAMES....
    if len(picked) >= 1:
        idx = np.asarray([name_to_idx[ch] for ch in picked], dtype=int)
        return idx, picked
    for ch in _POSTERIOR_FALLBACK:
        if ch in name_to_idx and ch not in bads:
            return np.asarray([name_to_idx[ch]], dtype=int), [ch]
    ## END for ch in _POSTERIOR_FALLBACK....
    picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
    if picks.size > 0:
        names = [raw.ch_names[int(i)] for i in picks[-2:]]
        return picks[-2:], names
    raise ValueError(f"No usable posterior channels in raw (ch_names={list(raw.ch_names)})")


def iaf_anchored_bands(iaf_hz: float, *, beta_hi: float = 30.0) -> Dict[str, Tuple[float, float]]:
    """IAF-centered band edges (theta, alpha, beta)."""
    iaf = float(iaf_hz)
    if not np.isfinite(iaf):
        iaf = DEFAULT_FALLBACK_IAF_HZ
    return {
        "theta": (max(0.5, iaf - 6.0), max(1.0, iaf - 2.0)),
        "alpha": (max(1.0, iaf - 2.0), iaf + 2.0),
        "beta": (iaf + 2.0, beta_hi),
    }


def _welch_psd(sig: np.ndarray, sfreq: float, *, nperseg: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    n = int(sig.size)
    if n < 16:
        return np.array([], dtype=float), np.array([], dtype=float)
    if nperseg is None:
        nperseg = min(n, max(64, int(sfreq * 2)))
    freqs, psd = signal.welch(sig, fs=sfreq, nperseg=nperseg, detrend="linear")
    return freqs, np.asarray(psd, dtype=float)


def _trapz_band_power(freqs: np.ndarray, psd: np.ndarray, band: Tuple[float, float]) -> float:
    lo, hi = band
    mask = (freqs >= lo) & (freqs <= hi)
    if not np.any(mask):
        return float("nan")
    return float(np.trapezoid(psd[mask], freqs[mask]))


def estimate_iaf_hz(freqs: np.ndarray, psd: np.ndarray, *, fmin: float = DEFAULT_IAF_FMIN, fmax: float = DEFAULT_IAF_FMAX) -> float:
    """Peak frequency in the alpha band on a 1D PSD."""
    if freqs.size == 0 or psd.size == 0:
        return float("nan")
    mask = (freqs >= fmin) & (freqs <= fmax) & np.isfinite(psd)
    if not np.any(mask):
        return float("nan")
    f_sub = freqs[mask]
    p_sub = psd[mask]
    if p_sub.size == 0:
        return float("nan")
    return float(f_sub[int(np.argmax(p_sub))])


def log_log_aperiodic_params(freqs: np.ndarray, aperiodic_psd: np.ndarray, *, fmin: float = DEFAULT_FIT_FMIN, fmax: float = DEFAULT_FIT_FMAX) -> Tuple[float, float]:
    """Fit log10(power) = offset - exponent * log10(freq) (specparam fixed convention)."""
    mask = (freqs >= fmin) & (freqs <= fmax) & np.isfinite(aperiodic_psd) & (aperiodic_psd > 0)
    if int(np.sum(mask)) < 3:
        return float("nan"), float("nan")
    log_f = np.log10(freqs[mask])
    log_p = np.log10(aperiodic_psd[mask])
    slope, intercept = np.polyfit(log_f, log_p, 1)
    exponent = float(-slope)
    offset = float(intercept)
    return exponent, offset


def fit_irasa_window(sig: np.ndarray, sfreq: float, *, hset: Sequence[float] = DEFAULT_IRASA_HSET, welch_nperseg: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """IRASA median fractal spectrum; returns (freqs, fractal_psd, periodic_psd)."""
    freqs0, psd0 = _welch_psd(sig, sfreq, nperseg=welch_nperseg)
    if freqs0.size == 0:
        empty = np.array([], dtype=float)
        return empty, empty, empty
    scaled_rows: List[np.ndarray] = []
    for h in hset:
        nh = int(max(32, round(sig.size * float(h))))
        sig_h = signal.resample(sig, nh)
        freqs_h, psd_h = _welch_psd(sig_h, sfreq * float(h), nperseg=welch_nperseg)
        if freqs_h.size < 2:
            continue
        freq_back = freqs_h / float(h)
        psd_back = psd_h * float(h)
        interp = np.interp(freqs0, freq_back, psd_back, left=np.nan, right=np.nan)
        if np.any(np.isfinite(interp)):
            scaled_rows.append(interp)
    ## END for h in hset....
    if not scaled_rows:
        fractal = np.full_like(psd0, np.nan, dtype=float)
    else:
        stack = np.vstack(scaled_rows)
        fractal = np.nanmedian(stack, axis=0)
    periodic = psd0 - fractal
    periodic = np.maximum(periodic, 0.0)
    return freqs0, fractal, periodic


def fit_specparam_window(freqs: np.ndarray, psd: np.ndarray, *, fmin: float = DEFAULT_FIT_FMIN, fmax: float = DEFAULT_FIT_FMAX) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """specparam fit on mean PSD; returns exponent, offset, aperiodic_psd_linear, periodic_psd_linear on ``freqs``."""
    try:
        from specparam import SpectralModel
    except ImportError as exc:
        raise ImportError("specparam is required for method='specparam'; install with uv add specparam") from exc
    mask = (freqs >= fmin) & (freqs <= fmax) & np.isfinite(psd) & (psd > 0)
    if int(np.sum(mask)) < 5:
        nan = float("nan")
        return nan, nan, freqs, np.full_like(freqs, np.nan, dtype=float)
    fm = SpectralModel(aperiodic_mode="fixed", verbose=False)
    fm.fit(freqs[mask], psd[mask])
    ap_params = fm.get_params("aperiodic")
    if ap_params is None or len(ap_params) < 2:
        nan = float("nan")
        return nan, nan, freqs, np.full_like(freqs, np.nan, dtype=float)
    offset = float(ap_params[0])
    exponent = float(ap_params[1])
    fit_freqs = np.asarray(fm.data.freqs, dtype=float)
    ap_log = np.asarray(fm.results.model.get_component("aperiodic"), dtype=float)
    ps_log = np.asarray(fm.data.power_spectrum, dtype=float)
    ap_lin_fit = np.power(10.0, ap_log)
    periodic_lin_fit = np.maximum(np.power(10.0, ps_log) - ap_lin_fit, 0.0)
    aperiodic_full = np.full_like(freqs, np.nan, dtype=float)
    periodic_full = np.full_like(freqs, np.nan, dtype=float)
    for i, ff in enumerate(fit_freqs):
        idx = int(np.argmin(np.abs(freqs - ff)))
        aperiodic_full[idx] = ap_lin_fit[i]
        periodic_full[idx] = periodic_lin_fit[i]
    ## END for i, ff in enumerate(fit_freqs)....
    return exponent, offset, aperiodic_full, periodic_full


def _metrics_from_spectra(freqs: np.ndarray, aperiodic_psd: np.ndarray, periodic_psd: np.ndarray, *, session_iaf_hz: float, baseline_alpha_power: float, fit_fmin: float, fit_fmax: float) -> Dict[str, float]:
    exp, off = log_log_aperiodic_params(freqs, aperiodic_psd, fmin=fit_fmin, fmax=fit_fmax)
    iaf = estimate_iaf_hz(freqs, periodic_psd)
    if not np.isfinite(iaf):
        iaf = session_iaf_hz
    bands = iaf_anchored_bands(iaf)
    alpha_p = _trapz_band_power(freqs, periodic_psd, bands["alpha"])
    beta_p = _trapz_band_power(freqs, periodic_psd, bands["beta"])
    ratio = alpha_p / (beta_p + 1e-15) if np.isfinite(alpha_p) and np.isfinite(beta_p) else float("nan")
    if np.isfinite(baseline_alpha_power) and baseline_alpha_power > 0 and np.isfinite(alpha_p) and alpha_p > 0:
        sup_db = float(10.0 * np.log10(alpha_p / baseline_alpha_power))
    else:
        sup_db = float("nan")
    return {
        "aperiodic_exponent": float(exp),
        "aperiodic_offset": float(off),
        "iaf_hz": float(iaf),
        "alpha_power": float(alpha_p),
        "beta_power": float(beta_p),
        "alpha_beta_ratio": float(ratio),
        "posterior_alpha_suppression_db": sup_db,
    }


def _baseline_segment_indices(n_times: int, sfreq: float, raw: mne.io.BaseRaw, *, baseline_sec: float) -> Tuple[int, int]:
    """Return sample indices [i0, i1) for baseline alpha estimate."""
    annots = raw.annotations
    if annots is not None and len(annots) > 0:
        for k in range(len(annots)):
            desc = str(annots.description[k]).lower()
            if "eyes closed" in desc or "eyes open" in desc or desc in ("ec", "eo"):
                t0_a = float(annots.onset[k])
                dur = float(annots.duration[k])
                i0 = max(0, int(np.floor(t0_a * sfreq)))
                i1 = min(n_times, int(np.ceil((t0_a + dur) * sfreq)))
                if i1 - i0 >= int(sfreq * 10):
                    return i0, i1
        ## END for k in range(len(annots))....
    n_base = min(n_times, int(max(sfreq * 10, baseline_sec * sfreq)))
    return 0, n_base


def _session_baseline_iaf_alpha(sig: np.ndarray, sfreq: float, raw: mne.io.BaseRaw, *, baseline_sec: float, method: str) -> Tuple[float, float]:
    i0, i1 = _baseline_segment_indices(sig.size, sfreq, raw, baseline_sec=baseline_sec)
    base_sig = sig[i0:i1]
    if base_sig.size < int(sfreq * 5):
        return DEFAULT_FALLBACK_IAF_HZ, float("nan")
    if method == "specparam":
        freqs, psd = _welch_psd(base_sig, sfreq)
        if freqs.size == 0:
            return DEFAULT_FALLBACK_IAF_HZ, float("nan")
        _, _, _, periodic = fit_specparam_window(freqs, psd)
        iaf = estimate_iaf_hz(freqs, periodic)
        bands = iaf_anchored_bands(iaf if np.isfinite(iaf) else DEFAULT_FALLBACK_IAF_HZ)
        alpha_p = _trapz_band_power(freqs, periodic, bands["alpha"])
        return (float(iaf) if np.isfinite(iaf) else DEFAULT_FALLBACK_IAF_HZ, float(alpha_p))
    freqs, fractal, periodic = fit_irasa_window(base_sig, sfreq)
    iaf = estimate_iaf_hz(freqs, periodic)
    bands = iaf_anchored_bands(iaf if np.isfinite(iaf) else DEFAULT_FALLBACK_IAF_HZ)
    alpha_p = _trapz_band_power(freqs, periodic, bands["alpha"])
    return (float(iaf) if np.isfinite(iaf) else DEFAULT_FALLBACK_IAF_HZ, float(alpha_p))


def _empty_series_dict(*, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
    empty = np.array([], dtype=float)
    return dict(
        times=empty,
        aperiodic_exponent=empty,
        aperiodic_offset=empty,
        iaf_hz=empty,
        alpha_power=empty,
        beta_power=empty,
        alpha_beta_ratio=empty,
        posterior_alpha_suppression_db=empty,
        session_iaf_hz=float("nan"),
        baseline_alpha_power=float("nan"),
        method=method,
        n_windows=0,
        n_valid_windows=0,
        params=params,
        t0_unix=None,
        channel_names=[],
    )


def _window_metrics(sig: np.ndarray, sfreq: float, *, method: str, session_iaf_hz: float, baseline_alpha_power: float, fit_fmin: float, fit_fmax: float, welch_nperseg: Optional[int]) -> Dict[str, float]:
    if method == "specparam":
        freqs, psd = _welch_psd(sig, sfreq, nperseg=welch_nperseg)
        if freqs.size == 0:
            nan = float("nan")
            return {k: nan for k in ("aperiodic_exponent", "aperiodic_offset", "iaf_hz", "alpha_power", "beta_power", "alpha_beta_ratio", "posterior_alpha_suppression_db")}
        exp, off, aperiodic_psd, periodic = fit_specparam_window(freqs, psd, fmin=fit_fmin, fmax=fit_fmax)
        metrics = _metrics_from_spectra(freqs, aperiodic_psd, periodic, session_iaf_hz=session_iaf_hz, baseline_alpha_power=baseline_alpha_power, fit_fmin=fit_fmin, fit_fmax=fit_fmax)
        metrics["aperiodic_exponent"] = exp if np.isfinite(exp) else metrics["aperiodic_exponent"]
        metrics["aperiodic_offset"] = off if np.isfinite(off) else metrics["aperiodic_offset"]
        return metrics
    freqs, fractal, periodic = fit_irasa_window(sig, sfreq, welch_nperseg=welch_nperseg)
    if freqs.size == 0:
        nan = float("nan")
        return {k: nan for k in ("aperiodic_exponent", "aperiodic_offset", "iaf_hz", "alpha_power", "beta_power", "alpha_beta_ratio", "posterior_alpha_suppression_db")}
    return _metrics_from_spectra(freqs, fractal, periodic, session_iaf_hz=session_iaf_hz, baseline_alpha_power=baseline_alpha_power, fit_fmin=fit_fmin, fit_fmax=fit_fmax)


def compute_cognitive_spectral_series(
    raw_eeg: mne.io.BaseRaw,
    *,
    method: str = "irasa",
    window_sec: float = DEFAULT_WINDOW_SEC,
    step_sec: float = DEFAULT_STEP_SEC,
    baseline_sec: float = DEFAULT_BASELINE_SEC,
    l_freq: float = DEFAULT_L_FREQ,
    h_freq: Optional[float] = DEFAULT_H_FREQ,
    fit_fmin: float = DEFAULT_FIT_FMIN,
    fit_fmax: float = DEFAULT_FIT_FMAX,
    motion_df: Optional[pd.DataFrame] = None,
    total_accel_threshold: float = 0.5,
    minimum_motion_bad_duration: float = 0.05,
    meas_date: Any = None,
    use_autoreject: bool = False,
    autoreject_epoch_sec: float = 3.0,
    autoreject_kwargs: Optional[Mapping[str, Any]] = None,
    copy_raw: bool = True,
    channel_agg: str = "mean",
) -> Dict[str, Any]:
    """Sliding-window cognitive spectral metrics on posterior-mean EEG."""
    from phopymnehelper.analysis.computations.specific.bad_epochs import BadEpochsQCComputation
    from phopymnehelper.analysis.computations.specific.frontal_midline_theta import FrontalMidlineThetaComputation

    method_l = str(method).lower()
    if method_l not in ("irasa", "specparam"):
        raise ValueError("method must be 'irasa' or 'specparam'")
    if method_l == "specparam":
        try:
            import specparam  # noqa: F401
        except ImportError:
            warnings.warn(
                "specparam is not installed in this Python environment; cognitive_spectral will use IRASA instead. "
                "Sync PhoOfflineEEGAnalysis (specparam is listed in pyproject.toml) or run: uv pip install specparam",
                RuntimeWarning,
                stacklevel=2,
            )
            method_l = "irasa"
    if channel_agg not in ("mean", "median"):
        raise ValueError("channel_agg must be 'mean' or 'median'")
    if window_sec <= 0 or step_sec <= 0:
        raise ValueError("window_sec and step_sec must be positive")

    raw = raw_eeg.copy() if copy_raw else raw_eeg
    raw.load_data()
    nyq = 0.5 * float(raw.info["sfreq"])
    eff_h_freq = h_freq
    if eff_h_freq is not None and eff_h_freq >= nyq:
        eff_h_freq = max(float(l_freq) + 1.0, nyq - 1.0)
        warnings.warn(f"h_freq {h_freq} >= Nyquist ({nyq}); using {eff_h_freq}", RuntimeWarning, stacklevel=2)

    if motion_df is not None:
        from phopymnehelper.motion_data import MotionData

        md = meas_date if meas_date is not None else raw.info.get("meas_date")
        motion_annots, _ = MotionData.find_high_accel_periods(
            a_ds=motion_df,
            total_accel_threshold=total_accel_threshold,
            should_set_bad_period_annotations=False,
            minimum_bad_duration=minimum_motion_bad_duration,
            meas_date=md,
        )
        cur = raw.annotations
        raw.set_annotations(motion_annots if (cur is None or len(cur) == 0) else cur + motion_annots)

    picks, ch_names = resolve_posterior_channel_picks(raw)
    raw.filter(l_freq=l_freq, h_freq=eff_h_freq, picks=picks, verbose=False)

    ar_mask: Optional[np.ndarray] = (
        BadEpochsQCComputation.fit_autoreject_bad_sample_mask(raw, autoreject_epoch_sec=autoreject_epoch_sec, autoreject_kwargs=autoreject_kwargs)
        if use_autoreject
        else None
    )

    sfreq = float(raw.info["sfreq"])
    n_times = int(raw.n_times)
    motion_intervals = FrontalMidlineThetaComputation._motion_intervals_from_annotations(raw)
    sample_mask = FrontalMidlineThetaComputation._build_sample_bad_mask(n_times, sfreq, motion_intervals, ar_mask)

    block = raw.get_data(picks=picks)
    if channel_agg == "mean":
        sig = np.mean(block, axis=0)
    else:
        sig = np.median(block, axis=0)

    session_iaf_hz, baseline_alpha_power = _session_baseline_iaf_alpha(sig, sfreq, raw, baseline_sec=baseline_sec, method=method_l)

    win_n = max(16, int(window_sec * sfreq))
    step_n = max(1, int(step_sec * sfreq))
    welch_nperseg = min(win_n, max(64, int(sfreq * 2)))

    times_list: List[float] = []
    series: Dict[str, List[float]] = {k: [] for k in COGNITIVE_SPECTRAL_SERIES_KEYS if k != "times"}

    for start in range(0, n_times - win_n + 1, step_n):
        end = start + win_n
        center_t = (start + win_n / 2.0) / sfreq
        if bool(sample_mask[start:end].any()):
            row = {k: float("nan") for k in series.keys()}
        else:
            seg = sig[start:end]
            row = _window_metrics(
                seg,
                sfreq,
                method=method_l,
                session_iaf_hz=session_iaf_hz,
                baseline_alpha_power=baseline_alpha_power,
                fit_fmin=fit_fmin,
                fit_fmax=fit_fmax,
                welch_nperseg=welch_nperseg,
            )
        times_list.append(center_t)
        for k in series.keys():
            series[k].append(row[k])
    ## END for start in range(0, n_times - win_n + 1, step_n):....

    times_arr = np.asarray(times_list, dtype=float)
    out_series = {k: np.asarray(series[k], dtype=float) for k in series.keys()}
    n_valid = int(np.sum(np.isfinite(out_series["aperiodic_exponent"])))

    md = raw.info.get("meas_date")
    t0_unix: Optional[float] = None
    if md is not None:
        try:
            t0_unix = float(md.timestamp()) if hasattr(md, "timestamp") else float(md)
        except (TypeError, ValueError, OSError):
            t0_unix = None

    params = dict(
        method=method_l,
        window_sec=window_sec,
        step_sec=step_sec,
        baseline_sec=baseline_sec,
        l_freq=l_freq,
        h_freq=eff_h_freq,
        fit_fmin=fit_fmin,
        fit_fmax=fit_fmax,
        channel_agg=channel_agg,
        posterior_channels=list(ch_names),
        use_autoreject=use_autoreject,
        compute_engine=method_l,
    )

    return dict(
        times=times_arr,
        **out_series,
        session_iaf_hz=session_iaf_hz,
        baseline_alpha_power=baseline_alpha_power,
        method=method_l,
        n_windows=int(times_arr.size),
        n_valid_windows=n_valid,
        params=params,
        t0_unix=t0_unix,
        channel_names=list(ch_names),
    )


def compute_cognitive_spectral_from_detailed_df(
    df: pd.DataFrame,
    channel_names: Sequence[str],
    sfreq: float,
    *,
    t_col: str = "t",
    method: str = "irasa",
    viewport_t_min: Optional[float] = None,
    viewport_t_max: Optional[float] = None,
    window_sec: float = DEFAULT_WINDOW_SEC,
    step_sec: float = DEFAULT_STEP_SEC,
    baseline_sec: float = DEFAULT_BASELINE_SEC,
    fit_fmin: float = DEFAULT_FIT_FMIN,
    fit_fmax: float = DEFAULT_FIT_FMAX,
) -> pd.DataFrame:
    """Live/timeline adapter: posterior mean from ``detailed_df`` → metric columns."""
    cols = ["aperiodic_exponent", "iaf_hz", "alpha_beta_ratio", "posterior_alpha_suppression_db"]
    empty = pd.DataFrame({t_col: [], **{c: [] for c in cols}})
    if df is None or len(df) == 0 or t_col not in df.columns:
        return empty
    posterior = [c for c in channel_names if c in _POSTERIOR_NAMES and c in df.columns]
    if not posterior:
        posterior = [c for c in channel_names if c in df.columns]
    if not posterior:
        return empty

    df_sorted = df.sort_values(t_col).reset_index(drop=True)
    if viewport_t_min is not None:
        df_sorted = df_sorted[df_sorted[t_col] >= float(viewport_t_min)]
    if viewport_t_max is not None:
        df_sorted = df_sorted[df_sorted[t_col] <= float(viewport_t_max)]
    if len(df_sorted) < int(window_sec * sfreq):
        return empty

    sig = df_sorted[posterior].to_numpy(dtype=np.float64).mean(axis=1)
    # Build minimal raw for baseline annotation path (no annotations in live buffer).
    info = mne.create_info(ch_names=["Pz"], sfreq=sfreq, ch_types=["eeg"])
    raw_proxy = mne.io.RawArray(sig[np.newaxis, :], info, verbose=False)
    method_l = str(method).lower()
    session_iaf_hz, baseline_alpha_power = _session_baseline_iaf_alpha(sig, sfreq, raw_proxy, baseline_sec=baseline_sec, method=method_l)

    win_n = max(16, int(window_sec * sfreq))
    step_n = max(1, int(step_sec * sfreq))
    welch_nperseg = min(win_n, max(64, int(sfreq * 2)))
    t_unix = df_sorted[t_col].to_numpy(dtype=float)

    times_out: List[float] = []
    rows: Dict[str, List[float]] = {c: [] for c in cols}

    for start in range(0, sig.size - win_n + 1, step_n):
        end = start + win_n
        center_idx = start + win_n // 2
        seg = sig[start:end]
        mets = _window_metrics(
            seg,
            sfreq,
            method=method_l,
            session_iaf_hz=session_iaf_hz,
            baseline_alpha_power=baseline_alpha_power,
            fit_fmin=fit_fmin,
            fit_fmax=fit_fmax,
            welch_nperseg=welch_nperseg,
        )
        times_out.append(float(t_unix[center_idx]))
        for c in cols:
            rows[c].append(mets.get(c, float("nan")))
    ## END for start in range(0, sig.size - win_n + 1, step_n):....

    if not times_out:
        return empty
    out = pd.DataFrame({t_col: times_out})
    for c in cols:
        out[c] = rows[c]
    return out