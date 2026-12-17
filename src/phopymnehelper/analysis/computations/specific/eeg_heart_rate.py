"""EEG-approximated heart rate from cardiogenic ICA components.

Recovers approximate beat times and instantaneous BPM from multi-channel scalp EEG
(no ECG/PPG sensor) by selecting a cardiac independent component and running QRS
peak detection with physiological IBI gating.

Public surfaces:

- :class:`EegHeartRateComputation` -- DAG node and core algorithms
"""

from __future__ import annotations

import logging
import warnings
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple

import mne
import numpy as np
import pandas as pd
from scipy import signal as scipy_signal
from scipy.stats import kurtosis

from phopymnehelper.analysis.computations.protocol import ArtifactKind, RunContext
from phopymnehelper.analysis.computations.specific.ADHD_sleep_intrusions import ThetaDeltaSleepIntrusionComputation
from phopymnehelper.analysis.computations.specific.base import SpecificComputationBase

logger = logging.getLogger(__name__)

HR_BPM_COLUMN: str = "hr_bpm"
HR_SQI_COLUMN: str = "hr_sqi"
_FETCH_DETAIL_T_END_INCLUSIVE_EPS: float = 1e-3

EEG_HR_DEFAULT_BPM_MIN: float = 40.0
EEG_HR_DEFAULT_BPM_MAX: float = 200.0
EEG_HR_DEFAULT_IBI_MIN_S: float = 0.25  # 240 BPM hard ceiling (brMEGA constraint)
EEG_HR_DEFAULT_IBI_MAX_S: float = 3.0   # 20 BPM hard floor
EEG_HR_DEFAULT_MIN_SQI: float = 0.30
EEG_HR_DEFAULT_BEAT_MARKER_S: float = 0.06
EEG_HR_DEFAULT_ICA_N_COMPONENTS: int = 12
EEG_HR_DEFAULT_CHUNK_S: float = 90.0
EEG_HR_DEFAULT_CHUNK_OVERLAP_S: float = 5.0
EEG_HR_DEFAULT_BANDPASS: Tuple[float, float] = (1.0, 40.0)
EEG_HR_TRACK_Y_MIN: float = 40.0
EEG_HR_TRACK_Y_MAX: float = 180.0

HR_BPM_LINE_COLOR: str = "#2ec4b6"
HR_BPM_LINE_WIDTH: float = 1.5
HR_BPM_LINE_ALPHA: float = 0.85


class EegHeartRateComputation(SpecificComputationBase):
    computation_id: ClassVar[str] = "eeg_heart_rate"
    version: ClassVar[str] = "1"
    deps: ClassVar[Tuple[str, ...]] = ()
    artifact_kind: ClassVar[ArtifactKind] = ArtifactKind.stream


    @classmethod
    def _empty_beat_intervals_df(cls) -> pd.DataFrame:
        return pd.DataFrame({"t_start": pd.Series(dtype=float), "t_duration": pd.Series(dtype=float), "t_end": pd.Series(dtype=float), "ibi_s": pd.Series(dtype=float), HR_BPM_COLUMN: pd.Series(dtype=float), HR_SQI_COLUMN: pd.Series(dtype=float)})


    @classmethod
    def _empty_detailed_df(cls, *, t_col: str = "t") -> pd.DataFrame:
        return pd.DataFrame({t_col: pd.Series(dtype=float), HR_BPM_COLUMN: pd.Series(dtype=float), HR_SQI_COLUMN: pd.Series(dtype=float)})


    @classmethod
    def _empty_result(cls, *, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return dict(times=np.array([], dtype=float), hr_bpm=np.array([], dtype=float), hr_sqi=np.array([], dtype=float), beat_times=np.array([], dtype=float), beat_intervals_df=cls._empty_beat_intervals_df(), detailed_df=cls._empty_detailed_df(), params=params or {}, n_beats=0, cardiac_ic_index=None, cardiac_ic_score=0.0)


    @classmethod
    def _interval_row_unix_bounds(cls, iv: pd.Series) -> Tuple[float, float]:
        lo = ThetaDeltaSleepIntrusionComputation.interval_row_t_start_unix_seconds(iv)
        t_end = iv.get("t_end", None)
        if t_end is not None:
            hi = ThetaDeltaSleepIntrusionComputation.interval_row_t_start_unix_seconds(pd.Series({"t_start": t_end}))
        else:
            dur = iv.get("t_duration", 0.0)
            if hasattr(dur, "total_seconds"):
                dur = float(dur.total_seconds())
            else:
                dur = float(dur)
            hi = lo + dur
        return lo, hi


    @classmethod
    def _slice_detailed_df_for_interval(cls, detailed_df: Optional[pd.DataFrame], iv: pd.Series) -> pd.DataFrame:
        if detailed_df is None or len(detailed_df) == 0 or "t" not in detailed_df.columns:
            return pd.DataFrame()
        lo, hi = cls._interval_row_unix_bounds(iv)
        t = pd.to_numeric(detailed_df["t"], errors="coerce")
        mask = (t >= lo) & (t <= hi + _FETCH_DETAIL_T_END_INCLUSIVE_EPS)
        return detailed_df.loc[mask].copy()


    @classmethod
    def _series_overlaps_interval(cls, t_arr: np.ndarray, lo: float, hi: float) -> bool:
        if t_arr.size == 0:
            return False
        t_lo = float(np.nanmin(t_arr))
        t_hi = float(np.nanmax(t_arr))
        return t_hi >= lo - _FETCH_DETAIL_T_END_INCLUSIVE_EPS and t_lo <= hi + _FETCH_DETAIL_T_END_INCLUSIVE_EPS


    @classmethod
    def _bandpass_2d(cls, samples_2d: np.ndarray, sfreq: float, l_freq: float, h_freq: float) -> np.ndarray:
        data = np.asarray(samples_2d, dtype=np.float64)
        sf = float(sfreq)
        if sf <= 0.0 or data.size == 0:
            return data
        nyq = 0.5 * sf
        lo = max(float(l_freq) / nyq, 1e-6)
        hi = min(float(h_freq) / nyq, 0.999)
        if lo >= hi:
            return data
        b, a = scipy_signal.butter(3, [lo, hi], btype="band")
        out = np.empty_like(data)
        for i in range(data.shape[0]):
            ch = data[i]
            if not np.any(np.isfinite(ch)):
                out[i] = ch
                continue
            filled = np.nan_to_num(ch, nan=0.0, posinf=0.0, neginf=0.0)
            out[i] = scipy_signal.filtfilt(b, a, filled)
        ## END for i in range(data.shape[0])...
        return out


    @classmethod
    def _score_ic_as_cardiac(cls, ic_sig: np.ndarray, sfreq: float, *, bpm_min: float, bpm_max: float) -> float:
        """Score how ECG/BCG-like a 1D ICA component is in ``[0, 1]``."""
        sig = np.asarray(ic_sig, dtype=np.float64)
        sf = float(sfreq)
        if sig.size < int(sf * 3.0) or sf <= 0.0:
            return 0.0
        sig = sig - float(np.nanmean(sig))
        if not np.any(np.isfinite(sig)) or float(np.nanstd(sig)) < 1e-20:
            return 0.0
        f_lo = float(bpm_min) / 60.0
        f_hi = float(bpm_max) / 60.0
        nperseg = int(min(sig.size, max(int(sf * 4.0), 64)))
        freqs, pxx = scipy_signal.welch(np.nan_to_num(sig, nan=0.0), fs=sf, nperseg=nperseg)
        band = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(band):
            return 0.0
        peak_pow = float(np.max(pxx[band]))
        broad = (freqs >= 0.5) & (freqs <= min(40.0, 0.45 * sf))
        total_pow = float(np.sum(pxx[broad])) + 1e-20
        spectral_ratio = float(np.clip(peak_pow / total_pow * 8.0, 0.0, 1.0))
        # Autocorrelation peak within physiological lag range
        max_lag = int(min(sig.size - 1, sf * (60.0 / bpm_min)))
        min_lag = int(max(1, sf * (60.0 / bpm_max)))
        if max_lag <= min_lag + 1:
            ac_score = 0.0
        else:
            x = np.nan_to_num(sig, nan=0.0)
            x = x - np.mean(x)
            denom = float(np.dot(x, x)) + 1e-20
            ac = np.correlate(x, x, mode="full")
            ac = ac[ac.size // 2 :]
            ac = ac / denom
            window = ac[min_lag:max_lag + 1]
            ac_score = float(np.clip(np.max(window), 0.0, 1.0)) if window.size else 0.0
        try:
            kurt = float(kurtosis(np.nan_to_num(sig, nan=0.0), fisher=True, nan_policy="omit"))
        except Exception:
            kurt = 0.0
        kurt_score = float(np.clip((kurt - 1.0) / 6.0, 0.0, 1.0))
        return float(np.clip(0.50 * spectral_ratio + 0.35 * ac_score + 0.15 * kurt_score, 0.0, 1.0))


    @classmethod
    def _extract_cardiac_ic(cls, samples_2d: np.ndarray, sfreq: float, *, n_components: int, bpm_min: float, bpm_max: float, bandpass: Tuple[float, float], ch_names: Optional[Sequence[str]] = None) -> Tuple[Optional[np.ndarray], Optional[int], float]:
        """Return ``(cardiac_ic_1d, ic_index, score)`` or ``(None, None, 0.0)`` on failure."""
        data = np.asarray(samples_2d, dtype=np.float64)
        if data.ndim != 2:
            raise ValueError("samples_2d must be 2D (n_channels, n_samples)")
        n_ch, n_samp = data.shape
        sf = float(sfreq)
        if n_ch < 2 or n_samp < int(sf * 3.0) or sf <= 0.0:
            return None, None, 0.0
        filtered = cls._bandpass_2d(data, sf, float(bandpass[0]), float(bandpass[1]))
        names = list(ch_names) if ch_names is not None and len(ch_names) == n_ch else [f"EEG{i:02d}" for i in range(n_ch)]
        info = mne.create_info(ch_names=names, sfreq=sf, ch_types="eeg")
        raw = mne.io.RawArray(filtered, info, verbose=False)
        n_comp = int(max(2, min(int(n_components), n_ch)))
        try:
            ica = mne.preprocessing.ICA(n_components=n_comp, method="fastica", random_state=97, max_iter=500)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                warnings.simplefilter("ignore", UserWarning)
                ica.fit(raw, verbose=False)
            sources = ica.get_sources(raw).get_data()
        except Exception as ex:
            logger.debug("EEG-HR ICA failed: %s", ex)
            return None, None, 0.0
        best_idx: Optional[int] = None
        best_score = 0.0
        for i in range(sources.shape[0]):
            score = cls._score_ic_as_cardiac(sources[i], sf, bpm_min=bpm_min, bpm_max=bpm_max)
            if score > best_score:
                best_score = score
                best_idx = i
        ## END for i in range(sources.shape[0])...
        if best_idx is None or best_score <= 0.0:
            return None, None, 0.0
        return np.asarray(sources[best_idx], dtype=np.float64), int(best_idx), float(best_score)


    @classmethod
    def _normalize_qrs_polarity(cls, sig: np.ndarray) -> np.ndarray:
        """Flip so the dominant QRS-like peaks are positive (qrs_detector expects this)."""
        x = np.asarray(sig, dtype=np.float64)
        if x.size == 0:
            return x
        x = x - float(np.nanmean(x))
        pos = float(np.nanpercentile(np.abs(np.clip(x, 0.0, None)), 95))
        neg = float(np.nanpercentile(np.abs(np.clip(-x, 0.0, None)), 95))
        if neg > pos * 1.15:
            return -x
        return x


    @classmethod
    def _detect_beats_on_ic(cls, ic_sig: np.ndarray, sfreq: float) -> np.ndarray:
        """Return sample indices of accepted QRS-like peaks on a cardiac IC."""
        from mne.preprocessing.ecg import qrs_detector

        x = cls._normalize_qrs_polarity(ic_sig)
        if x.size < int(float(sfreq) * 2.0):
            return np.array([], dtype=int)
        try:
            peaks = qrs_detector(float(sfreq), x, thresh_value=0.6, levels=2.5, n_thresh=3, l_freq=5.0, h_freq=min(35.0, 0.45 * float(sfreq) - 1.0))
        except Exception as ex:
            logger.debug("EEG-HR qrs_detector failed: %s", ex)
            return np.array([], dtype=int)
        return np.asarray(peaks, dtype=int).ravel()


    @classmethod
    def _gate_beats_to_intervals(cls, beat_times: np.ndarray, *, sqi: float, ibi_min_s: float, ibi_max_s: float, beat_marker_s: float, min_sqi: float) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
        """Gate IBIs and return ``(beat_intervals_df, t_bpm, bpm, sqi_arr)``."""
        t_beats = np.asarray(beat_times, dtype=float)
        t_beats = t_beats[np.isfinite(t_beats)]
        t_beats = np.unique(np.sort(t_beats))
        if t_beats.size < 2 or float(sqi) < float(min_sqi):
            return cls._empty_beat_intervals_df(), np.array([], dtype=float), np.array([], dtype=float), np.array([], dtype=float)
        rows: List[Dict[str, float]] = []
        t_bpm: List[float] = []
        bpm_vals: List[float] = []
        sqi_vals: List[float] = []
        half = 0.5 * float(beat_marker_s)
        for i in range(1, t_beats.size):
            ibi = float(t_beats[i] - t_beats[i - 1])
            if ibi < float(ibi_min_s) or ibi > float(ibi_max_s):
                continue
            bpm = 60.0 / ibi
            t_i = float(t_beats[i])
            t_start = t_i - half
            t_end = t_i + half
            rows.append(dict(t_start=t_start, t_duration=float(beat_marker_s), t_end=t_end, ibi_s=ibi, hr_bpm=bpm, hr_sqi=float(sqi)))
            t_bpm.append(t_i)
            bpm_vals.append(bpm)
            sqi_vals.append(float(sqi))
        ## END for i in range(1, t_beats.size)...
        if not rows:
            return cls._empty_beat_intervals_df(), np.array([], dtype=float), np.array([], dtype=float), np.array([], dtype=float)
        return pd.DataFrame(rows), np.asarray(t_bpm, dtype=float), np.asarray(bpm_vals, dtype=float), np.asarray(sqi_vals, dtype=float)


    @classmethod
    def compute_eeg_heart_rate_from_samples(cls, samples_2d: np.ndarray, sfreq: float, t_unix: Optional[np.ndarray] = None, *, n_components: int = EEG_HR_DEFAULT_ICA_N_COMPONENTS, bpm_min: float = EEG_HR_DEFAULT_BPM_MIN, bpm_max: float = EEG_HR_DEFAULT_BPM_MAX, ibi_min_s: float = EEG_HR_DEFAULT_IBI_MIN_S, ibi_max_s: float = EEG_HR_DEFAULT_IBI_MAX_S, min_sqi: float = EEG_HR_DEFAULT_MIN_SQI, beat_marker_s: float = EEG_HR_DEFAULT_BEAT_MARKER_S, bandpass: Tuple[float, float] = EEG_HR_DEFAULT_BANDPASS, channel_names: Optional[Sequence[str]] = None, viewport_t_min: Optional[float] = None, viewport_t_max: Optional[float] = None) -> Dict[str, Any]:
        """Recover beats + BPM from ``(n_channels, n_samples)`` EEG in Volts.

        When ``t_unix`` is provided, beat/BPM times are absolute unix seconds; otherwise
        they are raw-relative seconds from sample 0.
        """
        data = np.asarray(samples_2d, dtype=np.float64)
        params = dict(n_components=int(n_components), bpm_min=float(bpm_min), bpm_max=float(bpm_max), ibi_min_s=float(ibi_min_s), ibi_max_s=float(ibi_max_s), min_sqi=float(min_sqi), beat_marker_s=float(beat_marker_s), bandpass=tuple(bandpass), sfreq=float(sfreq))
        if data.ndim != 2:
            raise ValueError("samples_2d must be 2D (n_channels, n_samples)")
        n_ch, n_samp = data.shape
        sf = float(sfreq)
        if sf <= 0.0 or n_ch == 0 or n_samp == 0:
            return cls._empty_result(params=params)
        if t_unix is not None:
            t_arr = np.asarray(t_unix, dtype=float)
            if t_arr.size != n_samp:
                raise ValueError(f"t_unix length ({t_arr.size}) must match n_samples ({n_samp})")
        else:
            t_arr = np.arange(n_samp, dtype=float) / sf

        # Optional viewport crop for live display (ICA still uses full window for stability)
        work = data
        work_t = t_arr
        if viewport_t_min is not None and viewport_t_max is not None:
            lo, hi = float(viewport_t_min), float(viewport_t_max)
            if lo > hi:
                lo, hi = hi, lo
            # Keep a margin around the viewport for beat context
            margin = 2.0
            mask = (t_arr >= lo - margin) & (t_arr <= hi + margin)
            if np.any(mask) and int(np.count_nonzero(mask)) >= int(sf * 3.0):
                work = data[:, mask]
                work_t = t_arr[mask]

        ic, ic_idx, score = cls._extract_cardiac_ic(work, sf, n_components=n_components, bpm_min=bpm_min, bpm_max=bpm_max, bandpass=bandpass, ch_names=channel_names)
        if ic is None or score < float(min_sqi):
            out = cls._empty_result(params=params)
            out["cardiac_ic_index"] = ic_idx
            out["cardiac_ic_score"] = float(score)
            return out
        peak_idx = cls._detect_beats_on_ic(ic, sf)
        if peak_idx.size == 0:
            out = cls._empty_result(params=params)
            out["cardiac_ic_index"] = ic_idx
            out["cardiac_ic_score"] = float(score)
            return out
        peak_idx = peak_idx[(peak_idx >= 0) & (peak_idx < work_t.size)]
        beat_times = work_t[peak_idx]
        if viewport_t_min is not None and viewport_t_max is not None:
            lo, hi = float(viewport_t_min), float(viewport_t_max)
            if lo > hi:
                lo, hi = hi, lo
            beat_times = beat_times[(beat_times >= lo) & (beat_times <= hi)]
        beat_iv, t_bpm, bpm, sqi_arr = cls._gate_beats_to_intervals(beat_times, sqi=score, ibi_min_s=ibi_min_s, ibi_max_s=ibi_max_s, beat_marker_s=beat_marker_s, min_sqi=min_sqi)
        detailed = pd.DataFrame({"t": t_bpm, HR_BPM_COLUMN: bpm, HR_SQI_COLUMN: sqi_arr}) if t_bpm.size else cls._empty_detailed_df()
        return dict(times=t_bpm, hr_bpm=bpm, hr_sqi=sqi_arr, beat_times=np.asarray(beat_times, dtype=float), beat_intervals_df=beat_iv, detailed_df=detailed, params=params, n_beats=int(len(beat_iv)), cardiac_ic_index=ic_idx, cardiac_ic_score=float(score))


    @classmethod
    def compute_eeg_heart_rate_from_detailed_df(cls, df: pd.DataFrame, channel_names: Sequence[str], sfreq: float, *, t_col: str = "t", viewport_t_min: Optional[float] = None, viewport_t_max: Optional[float] = None, **compute_kw: Any) -> pd.DataFrame:
        """Extract EEG channels from a timeline ``detailed_df`` and return ``t`` + ``hr_bpm`` (+ ``hr_sqi``)."""
        if df is None or len(df) == 0 or t_col not in df.columns:
            return cls._empty_detailed_df(t_col=t_col)
        available = [c for c in channel_names if c in df.columns]
        if not available:
            return cls._empty_detailed_df(t_col=t_col)
        df_sorted = df.sort_values(t_col).reset_index(drop=True)
        t_unix = df_sorted[t_col].to_numpy(dtype=float)
        samples_2d = df_sorted[available].to_numpy(dtype=np.float64).T
        result = cls.compute_eeg_heart_rate_from_samples(samples_2d, float(sfreq), t_unix=t_unix, channel_names=available, viewport_t_min=viewport_t_min, viewport_t_max=viewport_t_max, **compute_kw)
        detailed = result.get("detailed_df")
        if detailed is None or len(detailed) == 0:
            return cls._empty_detailed_df(t_col=t_col)
        out = detailed.rename(columns={"t": t_col}) if t_col != "t" else detailed.copy()
        return out


    @classmethod
    def compute_eeg_heart_rate_beats_from_detailed_df(cls, df: pd.DataFrame, channel_names: Sequence[str], sfreq: float, *, t_col: str = "t", viewport_t_min: Optional[float] = None, viewport_t_max: Optional[float] = None, **compute_kw: Any) -> Dict[str, Any]:
        """Full beat+BPM result from a timeline ``detailed_df`` (used by live track)."""
        if df is None or len(df) == 0 or t_col not in df.columns:
            return cls._empty_result()
        available = [c for c in channel_names if c in df.columns]
        if not available:
            return cls._empty_result()
        df_sorted = df.sort_values(t_col).reset_index(drop=True)
        t_unix = df_sorted[t_col].to_numpy(dtype=float)
        samples_2d = df_sorted[available].to_numpy(dtype=np.float64).T
        return cls.compute_eeg_heart_rate_from_samples(samples_2d, float(sfreq), t_unix=t_unix, channel_names=available, viewport_t_min=viewport_t_min, viewport_t_max=viewport_t_max, **compute_kw)


    @classmethod
    def compute_eeg_heart_rate_from_raw(cls, raw_eeg: mne.io.BaseRaw, *, picks: str = "eeg", channel_names: Optional[Sequence[str]] = None, copy_raw: bool = False, chunk_s: float = EEG_HR_DEFAULT_CHUNK_S, chunk_overlap_s: float = EEG_HR_DEFAULT_CHUNK_OVERLAP_S, **compute_kw: Any) -> Dict[str, Any]:
        """Compute EEG-approx HR for one continuous raw segment (chunked for long recordings)."""
        # from_raw accepts **compute_kw, so accepted_kwargs(from_raw) keeps global recipe keys such as mask_bad_annotated_times. Drop those before the strict samples call.
        compute_kw = cls.accepted_kwargs(cls.compute_eeg_heart_rate_from_samples, compute_kw)
        raw = raw_eeg.copy() if copy_raw else raw_eeg
        raw.load_data()
        picks_idx = mne.pick_types(raw.info, eeg=True) if picks == "eeg" else mne.pick_channels(raw.info["ch_names"], include=picks)
        if picks_idx.size == 0 and channel_names:
            available = [c for c in channel_names if c in raw.ch_names]
            if available:
                picks_idx = mne.pick_channels(raw.info["ch_names"], include=available)
        if picks_idx.size == 0:
            logger.warning("compute_eeg_heart_rate_from_raw: no EEG picks (ch_names=%s).", raw.ch_names[:8])
            return cls._empty_result(params=dict(compute_kw))
        # Keep full time base so beat times stay aligned with the timeline (do not omit annotated spans).
        data = raw.get_data(picks=picks_idx)
        sfreq = float(raw.info["sfreq"])
        ch_names = [raw.ch_names[i] for i in picks_idx]
        t_rel = np.asarray(raw.times, dtype=float)
        if t_rel.size != data.shape[1]:
            t_rel = float(raw.times[0]) + np.arange(data.shape[1], dtype=float) / sfreq
        duration = float(t_rel[-1] - t_rel[0]) if t_rel.size > 1 else 0.0
        chunk = float(chunk_s)
        overlap = float(chunk_overlap_s)
        if duration <= chunk + 1.0 or chunk <= 0.0:
            result = cls.compute_eeg_heart_rate_from_samples(data, sfreq, t_unix=t_rel, channel_names=ch_names, **compute_kw)
            if result.get("times") is not None and np.asarray(result["times"]).size:
                # Keep raw-relative times (caller may absolute-ize)
                pass
            return result

        # Chunked ICA+QRS; merge unique beats
        step = max(chunk - overlap, chunk * 0.5)
        all_beat_times: List[float] = []
        best_score = 0.0
        best_ic: Optional[int] = None
        last_params: Dict[str, Any] = {}
        t0 = float(t_rel[0])
        t_end = float(t_rel[-1])
        starts = np.arange(t0, t_end, step, dtype=float)
        for start in starts:
            stop = min(start + chunk, t_end)
            mask = (t_rel >= start) & (t_rel <= stop)
            if int(np.count_nonzero(mask)) < int(sfreq * 3.0):
                continue
            sub = cls.compute_eeg_heart_rate_from_samples(data[:, mask], sfreq, t_unix=t_rel[mask], channel_names=ch_names, **compute_kw)
            last_params = sub.get("params") or last_params
            score = float(sub.get("cardiac_ic_score", 0.0) or 0.0)
            if score >= best_score:
                best_score = score
                best_ic = sub.get("cardiac_ic_index")
            bt = np.asarray(sub.get("beat_times", []), dtype=float)
            if bt.size:
                all_beat_times.extend(bt.tolist())
        ## END for start in starts...
        if not all_beat_times:
            out = cls._empty_result(params=last_params or dict(compute_kw))
            out["cardiac_ic_index"] = best_ic
            out["cardiac_ic_score"] = best_score
            return out
        beat_times = np.unique(np.round(np.asarray(all_beat_times, dtype=float), 3))
        min_sqi = float(compute_kw.get("min_sqi", EEG_HR_DEFAULT_MIN_SQI))
        ibi_min_s = float(compute_kw.get("ibi_min_s", EEG_HR_DEFAULT_IBI_MIN_S))
        ibi_max_s = float(compute_kw.get("ibi_max_s", EEG_HR_DEFAULT_IBI_MAX_S))
        beat_marker_s = float(compute_kw.get("beat_marker_s", EEG_HR_DEFAULT_BEAT_MARKER_S))
        beat_iv, t_bpm, bpm, sqi_arr = cls._gate_beats_to_intervals(beat_times, sqi=best_score, ibi_min_s=ibi_min_s, ibi_max_s=ibi_max_s, beat_marker_s=beat_marker_s, min_sqi=min_sqi)
        detailed = pd.DataFrame({"t": t_bpm, HR_BPM_COLUMN: bpm, HR_SQI_COLUMN: sqi_arr}) if t_bpm.size else cls._empty_detailed_df()
        return dict(times=t_bpm, hr_bpm=bpm, hr_sqi=sqi_arr, beat_times=beat_times, beat_intervals_df=beat_iv, detailed_df=detailed, params=last_params or dict(compute_kw), n_beats=int(len(beat_iv)), cardiac_ic_index=best_ic, cardiac_ic_score=float(best_score))


    @classmethod
    def intervals_df_for_heart_rate_track(cls, eeg_ds: Any, result: Mapping[str, Any], *, log_prefix: str) -> pd.DataFrame:
        iv = getattr(eeg_ds, "intervals_df", None)
        if iv is None or len(iv) == 0:
            raise ValueError(f"{log_prefix}: eeg_ds.intervals_df is missing or empty")
        n_full = len(iv)
        n_merge = result.get("merged_n_segments")
        if isinstance(n_merge, int) and n_merge > 0 and n_merge < n_full:
            return iv.iloc[:n_merge].copy()
        return iv.copy()


    @classmethod
    def compute_eeg_heart_rate_merged_for_intervals(cls, raws: Sequence[mne.io.BaseRaw], intervals_df: pd.DataFrame, *, eeg_ds: Any = None, parent_detailed_df: Optional[pd.DataFrame] = None, channel_names: Optional[Sequence[str]] = None, **compute_kw: Any) -> Dict[str, Any]:
        """Run per-raw HR recovery and stitch absolute unix times."""
        if parent_detailed_df is None and eeg_ds is not None:
            parent_detailed_df = getattr(eeg_ds, "detailed_df", None)
        if channel_names is None and eeg_ds is not None:
            channel_names = getattr(eeg_ds, "channel_names", None)
        raw_kw = dict(compute_kw)
        if channel_names is not None:
            raw_kw.setdefault("channel_names", channel_names)
        n_iv = len(intervals_df)
        n_raw = len(raws)
        n = min(n_raw, n_iv)
        if n_raw != n_iv:
            logger.warning("eeg_heart_rate merge: raw count (%s) != interval count (%s); computing %s aligned segment(s).", n_raw, n_iv, n)
        if n == 0:
            raise ValueError("compute_eeg_heart_rate_merged_for_intervals: no raw/interval pairs (empty inputs).")
        all_t: List[np.ndarray] = []
        all_bpm: List[np.ndarray] = []
        all_sqi: List[np.ndarray] = []
        all_beat_rows: List[pd.DataFrame] = []
        best_score = 0.0
        best_ic: Optional[int] = None
        last_params: Optional[Dict[str, Any]] = None
        for i in range(n):
            raw = raws[i]
            iv = intervals_df.iloc[i]
            anchor = ThetaDeltaSleepIntrusionComputation.interval_row_t_start_unix_seconds(iv)
            raw_t0 = float(np.asarray(raw.times)[0]) if len(raw.times) > 0 else 0.0
            sub = cls.compute_eeg_heart_rate_from_raw(raw, **raw_kw)
            t_rel = np.asarray(sub["times"], dtype=float)
            bpm = np.asarray(sub[HR_BPM_COLUMN], dtype=float)
            sqi = np.asarray(sub[HR_SQI_COLUMN], dtype=float)
            t_abs = ThetaDeltaSleepIntrusionComputation.raw_relative_times_to_timeline_unix(t_rel, interval_t_start_unix=anchor, raw_times_first=raw_t0) if t_rel.size else t_rel
            if parent_detailed_df is not None and t_rel.size > 0:
                parent_slice = cls._slice_detailed_df_for_interval(parent_detailed_df, iv)
                if len(parent_slice) > 0:
                    p_t = pd.to_numeric(parent_slice["t"], errors="coerce")
                    parent_t0 = float(p_t.min())
                    parent_t1 = float(p_t.max())
                    if np.isfinite(parent_t0) and np.isfinite(parent_t1) and not cls._series_overlaps_interval(t_abs, parent_t0, parent_t1):
                        logger.warning("eeg_heart_rate merge: re-anchoring segment %s to parent detailed_df t0=%.3f.", i, parent_t0)
                        t_abs = ThetaDeltaSleepIntrusionComputation.raw_relative_times_to_timeline_unix(t_rel, interval_t_start_unix=parent_t0, raw_times_first=raw_t0)
            beat_iv = sub.get("beat_intervals_df")
            if beat_iv is not None and len(beat_iv) > 0:
                beat_rel_t = np.asarray(sub.get("beat_times", []), dtype=float)
                if beat_rel_t.size:
                    beat_abs = ThetaDeltaSleepIntrusionComputation.raw_relative_times_to_timeline_unix(beat_rel_t, interval_t_start_unix=anchor, raw_times_first=raw_t0)
                    # Rebuild intervals from absolute beat times using same SQI/gates
                    score = float(sub.get("cardiac_ic_score", 0.0) or 0.0)
                    rebuilt, _, _, _ = cls._gate_beats_to_intervals(beat_abs, sqi=score, ibi_min_s=float(raw_kw.get("ibi_min_s", EEG_HR_DEFAULT_IBI_MIN_S)), ibi_max_s=float(raw_kw.get("ibi_max_s", EEG_HR_DEFAULT_IBI_MAX_S)), beat_marker_s=float(raw_kw.get("beat_marker_s", EEG_HR_DEFAULT_BEAT_MARKER_S)), min_sqi=float(raw_kw.get("min_sqi", EEG_HR_DEFAULT_MIN_SQI)))
                    all_beat_rows.append(rebuilt)
            all_t.append(t_abs)
            all_bpm.append(bpm)
            all_sqi.append(sqi)
            score = float(sub.get("cardiac_ic_score", 0.0) or 0.0)
            if score >= best_score:
                best_score = score
                best_ic = sub.get("cardiac_ic_index")
            last_params = sub.get("params")
        ## END for i in range(n)...
        times_out = np.concatenate(all_t) if len(all_t) > 1 else (all_t[0] if all_t else np.array([], dtype=float))
        bpm_out = np.concatenate(all_bpm) if len(all_bpm) > 1 else (all_bpm[0] if all_bpm else np.array([], dtype=float))
        sqi_out = np.concatenate(all_sqi) if len(all_sqi) > 1 else (all_sqi[0] if all_sqi else np.array([], dtype=float))
        if all_beat_rows:
            beat_iv_out = pd.concat(all_beat_rows, ignore_index=True)
        else:
            beat_iv_out = cls._empty_beat_intervals_df()
        detailed = pd.DataFrame({"t": times_out, HR_BPM_COLUMN: bpm_out, HR_SQI_COLUMN: sqi_out}) if times_out.size else cls._empty_detailed_df()
        return dict(times=times_out, hr_bpm=bpm_out, hr_sqi=sqi_out, beat_intervals_df=beat_iv_out, detailed_df=detailed, params=last_params or {}, n_beats=int(len(beat_iv_out)), n_windows=int(times_out.size), times_are_absolute_unix=True, merged_n_segments=n, cardiac_ic_index=best_ic, cardiac_ic_score=float(best_score))


    def compute(self, ctx: RunContext, params: Mapping[str, Any], dep_outputs: Mapping[str, Any]) -> Any:
        if ctx.raw is None:
            raise ValueError("EegHeartRateComputation requires ctx.raw")
        return self.compute_eeg_heart_rate_from_raw(ctx.raw, **self.accepted_kwargs(self.compute_eeg_heart_rate_from_raw, params))


    @classmethod
    def _style_heart_rate_beat_intervals(cls, intervals_df: pd.DataFrame) -> pd.DataFrame:
        """Apply teal overview styling to beat marker interval rows."""
        import pyqtgraph as pg

        out = intervals_df.copy() if intervals_df is not None else cls._empty_beat_intervals_df()
        fill_color = pg.mkColor((0x1A, 0x5C, 0x55, int(round(0.85 * 255))))
        border_color = pg.mkColor((0x2E, 0xC4, 0xB6, int(round(0.95 * 255))))
        pen = pg.mkPen(border_color, width=1)
        brush = pg.mkBrush(fill_color)
        n = len(out)
        out["series_vertical_offset"] = float(EEG_HR_TRACK_Y_MIN)
        out["series_height"] = float(EEG_HR_TRACK_Y_MAX - EEG_HR_TRACK_Y_MIN)
        out["pen"] = [pen] * n
        out["brush"] = [brush] * n
        return out


    @classmethod
    def _style_heart_rate_bpm_line(cls) -> Dict[str, Any]:
        return dict(plot_pen_colors=[HR_BPM_LINE_COLOR], plot_pen_width=HR_BPM_LINE_WIDTH, plot_pen_alpha=HR_BPM_LINE_ALPHA)


    @classmethod
    def _apply_heart_rate_plot_y_range(cls, plot_item) -> None:
        plot_item.setYRange(float(EEG_HR_TRACK_Y_MIN), float(EEG_HR_TRACK_Y_MAX), padding=0.02)


    @classmethod
    def _result_to_detailed_df(cls, result: Mapping[str, Any], eeg_ds: Any, track_key: str, *, t0: Optional[float]) -> pd.DataFrame:
        if result.get("times_are_absolute_unix"):
            x_abs = np.asarray(result["times"], dtype=float)
        elif t0 is not None:
            x_abs = float(t0) + np.asarray(result["times"], dtype=float)
        else:
            ru = result.get("t0_unix")
            if ru is not None and np.isfinite(float(ru)):
                x_abs = float(ru) + np.asarray(result["times"], dtype=float)
            else:
                eu = getattr(eeg_ds, "earliest_unix_timestamp", None)
                if eu is None:
                    raise ValueError(f"{track_key}: cannot resolve t0 for heart-rate series")
                x_abs = float(eu) + np.asarray(result["times"], dtype=float)
        y = np.asarray(result[HR_BPM_COLUMN], dtype=float)
        sqi = np.asarray(result.get(HR_SQI_COLUMN, np.full_like(y, np.nan, dtype=float)), dtype=float)
        if sqi.size != y.size:
            sqi = np.full(y.size, float(result.get("cardiac_ic_score", np.nan)), dtype=float)
        return pd.DataFrame({"t": x_abs, HR_BPM_COLUMN: y, HR_SQI_COLUMN: sqi})


    @classmethod
    def _embed_heart_rate_track_on_timeline(cls, timeline, hr_ds, ref_name: str, *, dock_size: Tuple[int, int], title: str, left_label: str, show_left_axis: bool = True, show_bottom_axis: bool = False, show_title_label: bool = False) -> Tuple[Any, Any, Any]:
        from pypho_timeline.core.synchronized_plot_mode import SynchronizedPlotMode

        hr_widget, _root, hr_plot_item, _hr_dock = timeline.add_new_embedded_pyqtgraph_render_plot_widget(name=hr_ds.custom_datasource_name, dockSize=dock_size, dockAddLocationOpts=["bottom"], sync_mode=SynchronizedPlotMode.TO_GLOBAL_DATA)
        if ref_name in timeline.ui.matplotlib_view_widgets:
            ref_plot = timeline.ui.matplotlib_view_widgets[ref_name].getRootPlotItem()
            x0v, x1v = ref_plot.getViewBox().viewRange()[0]
            hr_plot_item.setXRange(x0v, x1v, padding=0)
        if show_bottom_axis:
            hr_plot_item.setLabel("bottom", "Time (unix s)")
            hr_plot_item.showAxis("bottom")
        else:
            hr_plot_item.hideAxis("bottom")
        if show_title_label:
            hr_plot_item.setTitle(title)
        else:
            hr_plot_item.setTitle(None)
        hr_plot_item.setLabel("left", left_label)
        cls._apply_heart_rate_plot_y_range(hr_plot_item)
        if show_left_axis:
            hr_plot_item.showAxis("left")
        else:
            hr_plot_item.hideAxis("left")
        timeline.add_track(hr_ds, name=hr_ds.custom_datasource_name, plot_item=hr_plot_item)
        hr_widget.optionsPanel = hr_widget.getOptionsPanel()
        if hasattr(_hr_dock, "updateWidgetsHaveOptionsPanel"):
            _hr_dock.updateWidgetsHaveOptionsPanel()
        return timeline.get_track_tuple(hr_ds.custom_datasource_name)


    @classmethod
    def _historical_heart_rate_parts_from_result(cls, result: Mapping[str, Any], eeg_ds: Any, track_key: str, *, t0: Optional[float]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Return ``(parent_intervals_df, bpm_detailed_df, styled_beat_intervals_df)``."""
        n_pts = int(result.get("n_windows", 0) or 0)
        if n_pts <= 0:
            n_pts = int(np.asarray(result.get("times", [])).size)
        detailed = cls._result_to_detailed_df(result, eeg_ds, track_key, t0=t0) if n_pts > 0 else cls._empty_detailed_df()
        parent_iv = cls.intervals_df_for_heart_rate_track(eeg_ds, result, log_prefix=track_key)
        beat_iv = result.get("beat_intervals_df")
        if beat_iv is None:
            beat_iv = cls._empty_beat_intervals_df()
        # Absolute-ize beat intervals if still raw-relative
        if (not result.get("times_are_absolute_unix")) and len(beat_iv) > 0 and "t_start" in beat_iv.columns:
            if t0 is not None:
                offset = float(t0)
            else:
                eu = getattr(eeg_ds, "earliest_unix_timestamp", None)
                if eu is None:
                    offset = 0.0
                else:
                    offset = float(eu)
            beat_iv = beat_iv.copy()
            beat_iv["t_start"] = beat_iv["t_start"].astype(float) + offset
            if "t_end" in beat_iv.columns:
                beat_iv["t_end"] = beat_iv["t_end"].astype(float) + offset
        beat_iv = cls._style_heart_rate_beat_intervals(beat_iv)
        return parent_iv, detailed, beat_iv


    @classmethod
    def apply_eeg_heart_rate_to_timeline(cls, timeline, result: Optional[Mapping[str, Any]] = None, *, eeg_name: str, eeg_ds: Any, t0: Optional[float] = None) -> Tuple[Any, Any, Any]:
        """Add or refresh the EEG-approx heart-rate track (BPM line + beat markers).

        For live LSL EEG, ``result`` may be omitted; a live child datasource recomputes per viewport.
        For historical EEG, pass ``result`` from :func:`compute_eeg_heart_rate_merged_for_intervals`.
        """
        from pypho_timeline.rendering.datasources.specific.eeg import HeartRateTrackDatasource, heart_rate_track_key_for_eeg_datasource
        from pypho_timeline.rendering.helpers.normalization import ChannelNormalizationMode

        if eeg_ds is None:
            raise ValueError("apply_eeg_heart_rate_to_timeline requires eeg_ds (got None)")
        if eeg_name is None:
            raise ValueError("apply_eeg_heart_rate_to_timeline requires eeg_name (got None)")

        track_key = heart_rate_track_key_for_eeg_datasource(eeg_ds)
        live_mode = False
        try:
            from pypho_timeline.rendering.datasources.specific.lsl import LiveEEGTrackDatasource, LiveHeartRateTrackDatasource
            live_mode = isinstance(eeg_ds, LiveEEGTrackDatasource)
        except ImportError:
            LiveHeartRateTrackDatasource = None  # type: ignore[misc, assignment]

        if track_key in timeline.track_renderers and hasattr(timeline, "track_is_fully_attached") and timeline.track_is_fully_attached(track_key):
            logger.info("%s: refreshing existing track.", track_key)
            hr_widget, hr_track, hr_ds = timeline.get_track_tuple(track_key)
            if live_mode and LiveHeartRateTrackDatasource is not None:
                hr_ds._source_eeg = eeg_ds  # type: ignore[attr-defined]
                if getattr(eeg_ds, "intervals_df", None) is not None:
                    hr_ds.intervals_df = eeg_ds.intervals_df.copy()
                    hr_ds._parent_intervals_df = eeg_ds.intervals_df.copy()
            elif result is not None:
                parent_iv, detailed, beat_iv = cls._historical_heart_rate_parts_from_result(result, eeg_ds, track_key, t0=t0)
                hr_ds.intervals_df = parent_iv
                hr_ds._parent_intervals_df = parent_iv.copy()
                hr_ds.detailed_df = detailed
                hr_ds.beat_intervals_df = beat_iv
            if hr_widget is not None and hasattr(hr_widget, "getRootPlotItem"):
                cls._apply_heart_rate_plot_y_range(hr_widget.getRootPlotItem())
            hr_ds.source_data_changed_signal.emit()
            return (hr_widget, hr_track, hr_ds)

        if hasattr(timeline, "teardown_orphaned_track"):
            timeline.teardown_orphaned_track(track_key)

        ref_name = eeg_ds.custom_datasource_name
        if live_mode and LiveHeartRateTrackDatasource is not None:
            logger.info("%s: creating live heart-rate track.", track_key)
            hr_ds = LiveHeartRateTrackDatasource(source_eeg=eeg_ds, parent=eeg_ds)
        else:
            if result is None:
                raise ValueError(f"{track_key}: historical apply requires result dict")
            parent_iv, detailed, beat_iv = cls._historical_heart_rate_parts_from_result(result, eeg_ds, track_key, t0=t0)
            n_beats = int(result.get("n_beats", len(beat_iv)) or 0)
            logger.info("%s: applying heart-rate track (n_beats=%s, sqi=%.3f).", track_key, n_beats, float(result.get("cardiac_ic_score", 0.0) or 0.0))
            hr_ds = HeartRateTrackDatasource(intervals_df=parent_iv, eeg_df=detailed, beat_intervals_df=beat_iv, parent_intervals_df=parent_iv, custom_datasource_name=track_key, max_points_per_second=16.0, enable_downsampling=True, channel_names=[HR_BPM_COLUMN], normalize=False, fallback_normalization_mode=ChannelNormalizationMode.NONE, lab_obj_dict=getattr(eeg_ds, "lab_obj_dict", None), raw_datasets_dict=getattr(eeg_ds, "raw_datasets_dict", None), **cls._style_heart_rate_bpm_line())

        return cls._embed_heart_rate_track_on_timeline(timeline, hr_ds, ref_name, dock_size=(500, 70), title="Heart rate (EEG≈)", left_label="EEG≈HR (BPM)", show_left_axis=True)


__all__ = [
    "EEG_HR_TRACK_Y_MAX",
    "EEG_HR_TRACK_Y_MIN",
    "HR_BPM_COLUMN",
    "HR_SQI_COLUMN",
    "EegHeartRateComputation",
]
