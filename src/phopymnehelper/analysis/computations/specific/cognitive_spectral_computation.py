"""DAG node for longitudinal cognitive spectral metrics (specparam offline default)."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, ClassVar, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

import mne
import numpy as np
import pandas as pd

from phopymnehelper.analysis.computations.cognitive_spectral import (
    COGNITIVE_SPECTRAL_SERIES_KEYS,
    compute_cognitive_spectral_series,
)
from phopymnehelper.analysis.computations.protocol import ArtifactKind, ComputationNode, RunContext
from phopymnehelper.analysis.computations.specific.ADHD_sleep_intrusions import ThetaDeltaSleepIntrusionComputation
from phopymnehelper.analysis.computations.specific.base import SpecificComputationBase
from phopymnehelper.analysis.computations.specific.frontal_midline_theta import FrontalMidlineThetaComputation

logger = logging.getLogger(__name__)

COGNITIVE_SPECTRAL_PARAM_KEYS: FrozenSet[str] = frozenset(
    {
        "method",
        "window_sec",
        "step_sec",
        "baseline_sec",
        "l_freq",
        "h_freq",
        "fit_fmin",
        "fit_fmax",
        "total_accel_threshold",
        "minimum_motion_bad_duration",
        "meas_date",
        "use_autoreject",
        "autoreject_epoch_sec",
        "autoreject_kwargs",
        "channel_agg",
        "copy_raw",
        "motion_df",
        "t0",
    }
)


class CognitiveSpectralComputation(SpecificComputationBase):
    computation_id: ClassVar[str] = "cognitive_spectral"
    version: ClassVar[str] = "1"
    deps: ClassVar[Tuple[str, ...]] = ()
    artifact_kind: ClassVar[ArtifactKind] = ArtifactKind.stream

    @classmethod
    def filter_cognitive_spectral_params(cls, params: Mapping[str, Any]) -> Dict[str, Any]:
        return {k: params[k] for k in COGNITIVE_SPECTRAL_PARAM_KEYS if k in params}

    @classmethod
    def cognitive_spectral_params_fingerprint(cls, params: Mapping[str, Any]) -> str:
        f = cls.filter_cognitive_spectral_params(params)
        if "motion_df" in f:
            f = dict(f)
            f["motion_df"] = f["motion_df"] is not None
        return json.dumps({k: f[k] for k in sorted(f.keys())}, sort_keys=True, default=str)

    @classmethod
    def _result_to_detailed_df(cls, result: Mapping[str, Any], eeg_ds: Any, track_key: str, *, t0: Optional[float] = None) -> pd.DataFrame:
        import polars as pl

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
                    raise ValueError(f"{track_key}: cannot resolve absolute times for cognitive spectral track")
                x_abs = float(eu) + np.asarray(result["times"], dtype=float)
        cols = {c: np.asarray(result[c], dtype=float) for c in COGNITIVE_SPECTRAL_SERIES_KEYS if c != "times"}
        return pl.DataFrame({"t": x_abs, **cols}).to_pandas()

    @classmethod
    def compute_cognitive_spectral_merged_for_intervals(cls, raws: Sequence[mne.io.BaseRaw], intervals_df: pd.DataFrame, *, motion_df: Optional[pd.DataFrame] = None, **compute_kw: Any) -> Dict[str, Any]:
        import polars as pl

        n_iv = len(intervals_df)
        n_raw = len(raws)
        n = min(n_raw, n_iv)
        if n_raw != n_iv:
            logger.warning("cognitive_spectral merge: raw count (%s) != interval count (%s); computing %s segment(s).", n_raw, n_iv, n)
        if n == 0:
            raise ValueError("compute_cognitive_spectral_merged_for_intervals: no raw/interval pairs")

        motion_pl = pl.from_pandas(motion_df) if motion_df is not None else None
        merge_kw = dict(compute_kw)
        merge_kw.setdefault("copy_raw", False)

        all_t: List[np.ndarray] = []
        value_lists: Dict[str, List[np.ndarray]] = {k: [] for k in COGNITIVE_SPECTRAL_SERIES_KEYS if k != "times"}
        last_params: Optional[Dict[str, Any]] = None
        session_iaf = float("nan")
        baseline_alpha = float("nan")
        ch_names: List[str] = []
        method = str(merge_kw.get("method", "specparam"))

        for i in range(n):
            seg_t0 = time.perf_counter()
            raw = raws[i]
            iv = intervals_df.iloc[i]
            anchor = ThetaDeltaSleepIntrusionComputation.interval_row_t_start_unix_seconds(iv)
            t_end_iv = anchor + float(iv["t_duration"])
            raw_t0 = float(np.asarray(raw.times)[0]) if len(raw.times) > 0 else 0.0
            segment_motion = FrontalMidlineThetaComputation._slice_motion_df_for_interval(motion_pl, t_lo=anchor, t_hi=t_end_iv) if motion_pl is not None else None
            sub = compute_cognitive_spectral_series(raw, motion_df=segment_motion, meas_date=raw.info.get("meas_date"), **merge_kw)
            t_rel = np.asarray(sub["times"], dtype=float)
            t_abs = ThetaDeltaSleepIntrusionComputation.raw_relative_times_to_timeline_unix(t_rel, interval_t_start_unix=anchor, raw_times_first=raw_t0)
            all_t.append(t_abs)
            for k in value_lists.keys():
                value_lists[k].append(np.asarray(sub[k], dtype=float))
            last_params = sub.get("params")
            session_iaf = float(sub.get("session_iaf_hz", session_iaf))
            baseline_alpha = float(sub.get("baseline_alpha_power", baseline_alpha))
            ch_names = list(sub.get("channel_names") or ch_names)
            method = str(sub.get("method", method))
            logger.info("cognitive_spectral segment %s/%s done in %.2fs (n_windows=%s).", i + 1, n, time.perf_counter() - seg_t0, t_rel.size)
        ## END for i in range(n):....

        times_out = np.concatenate(all_t) if len(all_t) > 1 else all_t[0]
        merged_vals = {k: (np.concatenate(value_lists[k]) if len(value_lists[k]) > 1 else value_lists[k][0]) for k in value_lists.keys()}
        n_valid = int(np.sum(np.isfinite(merged_vals["aperiodic_exponent"])))

        return dict(
            times=times_out,
            **merged_vals,
            session_iaf_hz=session_iaf,
            baseline_alpha_power=baseline_alpha,
            method=method,
            n_windows=len(times_out),
            n_valid_windows=n_valid,
            t0_unix=None,
            params=last_params or {},
            times_are_absolute_unix=True,
            merged_n_segments=n,
            channel_names=ch_names,
        )

    def to_computation_node(self) -> ComputationNode:
        return ComputationNode(id=self.computation_id, version=self.version, deps=self.deps, kind=self.artifact_kind, run=self.run_fn(), params_fingerprint=self.cognitive_spectral_params_fingerprint)

    def compute(self, ctx: RunContext, params: Mapping[str, Any], dep_outputs: Mapping[str, Any]) -> Any:
        if ctx.raw is None:
            raise ValueError("CognitiveSpectralComputation requires ctx.raw")
        kw = self.filter_cognitive_spectral_params(params)
        kw.pop("t0", None)
        kw.pop("motion_df", None)
        motion_df = params.get("motion_df")
        kw.setdefault("method", "specparam")
        return compute_cognitive_spectral_series(ctx.raw, motion_df=motion_df, **{k: v for k, v in kw.items() if k != "motion_df"})

    @classmethod
    def apply_cognitive_spectral_to_timeline(
        cls,
        timeline,
        result: Optional[Mapping[str, Any]] = None,
        *,
        eeg_name: str,
        eeg_ds: Any,
        t0: Optional[float] = None,
        show_left_axis: bool = True,
        show_bottom_axis: bool = False,
        **kwargs,
    ) -> Tuple[Any, Any, Any]:
        """Add or refresh per-EEG cognitive spectral track (live IRASA or historical specparam result)."""
        from pypho_timeline.core.synchronized_plot_mode import SynchronizedPlotMode
        from pypho_timeline.rendering.datasources.specific.eeg import (
            CognitiveSpectralDetailRenderer,
            CognitiveSpectralTrackDatasource,
            cognitive_spectral_track_key_for_eeg_datasource,
        )
        from phopymnehelper.analysis.computations.specific.ADHD_sleep_intrusions import ThetaDeltaSleepIntrusionComputation

        if eeg_ds is None:
            raise ValueError("apply_cognitive_spectral_to_timeline requires eeg_ds")
        if eeg_name is None:
            raise ValueError("apply_cognitive_spectral_to_timeline requires eeg_name")

        track_key = cognitive_spectral_track_key_for_eeg_datasource(eeg_ds)
        live_mode = False
        LiveCognitiveSpectralTrackDatasource = None
        try:
            from pypho_timeline.rendering.datasources.specific.lsl import LiveCognitiveSpectralTrackDatasource, LiveEEGTrackDatasource

            live_mode = isinstance(eeg_ds, LiveEEGTrackDatasource)
        except ImportError:
            LiveCognitiveSpectralTrackDatasource = None  # type: ignore[misc, assignment]

        channel_names = list(CognitiveSpectralDetailRenderer.DEFAULT_PLOT_COLUMNS)

        if track_key in timeline.track_renderers and hasattr(timeline, "track_is_fully_attached") and timeline.track_is_fully_attached(track_key):
            cog_widget, cog_track, cog_ds = timeline.get_track_tuple(track_key)
            if live_mode and LiveCognitiveSpectralTrackDatasource is not None:
                cog_ds._source_eeg = eeg_ds  # type: ignore[attr-defined]
                if getattr(eeg_ds, "intervals_df", None) is not None:
                    cog_ds.intervals_df = eeg_ds.intervals_df.copy()
            elif result is not None:
                detailed = cls._result_to_detailed_df(result, eeg_ds, track_key, t0=t0)
                iv = ThetaDeltaSleepIntrusionComputation.intervals_df_for_theta_delta_track(eeg_ds, result, log_prefix=track_key)
                cog_ds.intervals_df = iv
                cog_ds.detailed_df = detailed
            cog_ds.source_data_changed_signal.emit()
            return (cog_widget, cog_track, cog_ds)

        if hasattr(timeline, "teardown_orphaned_track"):
            timeline.teardown_orphaned_track(track_key)

        ref_name = eeg_ds.custom_datasource_name
        if live_mode and LiveCognitiveSpectralTrackDatasource is not None:
            logger.info("%s: creating live cognitive spectral track (IRASA).", track_key)
            cog_ds = LiveCognitiveSpectralTrackDatasource(source_eeg=eeg_ds, parent=eeg_ds)
        else:
            if result is None:
                raise ValueError(f"{track_key}: historical apply requires result dict")
            n_windows = int(result.get("n_windows", 0) or 0)
            if n_windows <= 0:
                raise ValueError(f"{track_key}: cognitive spectral computation produced no windows.")
            detailed = cls._result_to_detailed_df(result, eeg_ds, track_key, t0=t0)
            iv = ThetaDeltaSleepIntrusionComputation.intervals_df_for_theta_delta_track(eeg_ds, result, log_prefix=track_key)
            cog_ds = CognitiveSpectralTrackDatasource(
                intervals_df=iv,
                eeg_df=detailed,
                custom_datasource_name=track_key,
                max_points_per_second=32.0,
                enable_downsampling=True,
                channel_names=channel_names,
                normalize=False,
                lab_obj_dict=getattr(eeg_ds, "lab_obj_dict", None),
                raw_datasets_dict=getattr(eeg_ds, "raw_datasets_dict", None),
            )

        cog_widget, _root, cog_plot_item, _dock = timeline.add_new_embedded_pyqtgraph_render_plot_widget(
            name=cog_ds.custom_datasource_name,
            dockSize=(500, 72),
            dockAddLocationOpts=["bottom"],
            sync_mode=SynchronizedPlotMode.TO_GLOBAL_DATA,
        )
        if ref_name in timeline.ui.matplotlib_view_widgets:
            ref_plot = timeline.ui.matplotlib_view_widgets[ref_name].getRootPlotItem()
            x0v, x1v = ref_plot.getViewBox().viewRange()[0]
            cog_plot_item.setXRange(x0v, x1v, padding=0)
        CognitiveSpectralDetailRenderer.apply_plot_chrome(cog_plot_item)
        if show_bottom_axis:
            cog_plot_item.showAxis("bottom")
        else:
            cog_plot_item.hideAxis("bottom")
        if show_left_axis:
            cog_plot_item.showAxis("left")
        else:
            cog_plot_item.hideAxis("left")
        timeline.add_track(cog_ds, name=cog_ds.custom_datasource_name, plot_item=cog_plot_item)
        cog_widget, cog_track, cog_ds = timeline.get_track_tuple(cog_ds.custom_datasource_name)
        return (cog_widget, cog_track, cog_ds)


__all__ = [
    "COGNITIVE_SPECTRAL_PARAM_KEYS",
    "CognitiveSpectralComputation",
]