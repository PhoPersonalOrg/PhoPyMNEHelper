"""Heuristic "possible frustration" score from screen-interaction dynamics.

This is NOT a validated affect model. It flags periods where on-screen behaviour departs from the session's own baseline in ways commonly
associated with frustration in HCI literature (rapid window toggling, bursts of context switches, frantic high-change activity, and
sudden bursts right after idling). Each component is a session-normalized robust z-score (median/MAD), clipped to ``[0, z_cap]``:
- ``scene_burst``: ``scene_changes_per_min``
- ``toggle_rate``: ``toggles_per_min`` (A-B-A returns between the same screen states)
- ``change_burst``: ``mean_changed_frac * active_sec_frac`` (intensity of on-screen change)
- ``idle_burst``: ``activity_level`` for bins starting within ``idle_burst_lookback_sec`` after an idle/static-view interval ends, else 0
``score`` = weighted mean of components; contiguous bins with ``score >= threshold`` lasting >= ``min_dur_sec`` become
``possible_frustration`` intervals (interval ``score`` = peak bin score).
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from phopymnehelper.analysis.computations.protocol import ArtifactKind, RunContext
from phopymnehelper.analysis.computations.specific.screen_recording.activity_rate import SCREEN_ACTIVITY_RATE_ID
from phopymnehelper.analysis.computations.specific.screen_recording.base import ScreenRecordingComputationBase
from phopymnehelper.analysis.computations.specific.screen_recording.idle import SCREEN_IDLE_ID
from phopymnehelper.analysis.computations.specific.screen_recording.scene_changes import SCREEN_SCENE_CHANGES_ID

logger = logging.getLogger(__name__)

SCREEN_FRUSTRATION_ID = "screen_frustration_score"
FRUSTRATION_DISCLAIMER = "Heuristic estimate from screen-interaction dynamics relative to this session's baseline; not a validated measure of affect."


class ScreenFrustrationComputation(ScreenRecordingComputationBase):
    """Session-relative heuristic frustration score and ``possible_frustration`` intervals (see module docstring)."""

    computation_id: ClassVar[str] = SCREEN_FRUSTRATION_ID
    version: ClassVar[str] = "1"
    deps: ClassVar[Tuple[str, ...]] = (SCREEN_ACTIVITY_RATE_ID, SCREEN_SCENE_CHANGES_ID, SCREEN_IDLE_ID)
    artifact_kind: ClassVar[ArtifactKind] = ArtifactKind.object
    default_params: ClassVar[Dict[str, Any]] = dict(w_scene_burst=1.0, w_toggle=1.5, w_change_burst=0.75, w_idle_burst=0.5, threshold=1.5, min_dur_sec=20.0, idle_burst_lookback_sec=30.0, z_cap=6.0, min_baseline_bins=6)


    def compute(self, ctx: RunContext, params: Mapping[str, Any], dep_outputs: Mapping[str, Any]) -> Dict[str, Any]:
        activity = dep_outputs[SCREEN_ACTIVITY_RATE_ID]
        idle = dep_outputs.get(SCREEN_IDLE_ID, {}) or {}
        t0 = None
        bins_df = activity["bins_df"]
        if len(bins_df) > 0:
            t0 = float(bins_df["t"].iloc[0] - bins_df["t_rel"].iloc[0])
        return self.compute_frustration(bins_df, idle.get("intervals_df"), t0=t0, **self.resolve_params(params))


    @classmethod
    def compute_frustration(cls, bins_df: pd.DataFrame, idle_intervals_df: Optional[pd.DataFrame], t0: Optional[float] = None, w_scene_burst: float = 1.0, w_toggle: float = 1.5, w_change_burst: float = 0.75, w_idle_burst: float = 0.5, threshold: float = 1.5, min_dur_sec: float = 20.0, idle_burst_lookback_sec: float = 30.0, z_cap: float = 6.0, min_baseline_bins: int = 6) -> Dict[str, Any]:
        """Return ``dict(score_df, intervals_df, params, disclaimer)``."""
        params = dict(w_scene_burst=w_scene_burst, w_toggle=w_toggle, w_change_burst=w_change_burst, w_idle_burst=w_idle_burst, threshold=threshold, min_dur_sec=min_dur_sec, idle_burst_lookback_sec=idle_burst_lookback_sec, z_cap=z_cap, min_baseline_bins=min_baseline_bins)
        df = bins_df[bins_df["covered_sec"] > 0].copy().reset_index(drop=True) if len(bins_df) > 0 else bins_df.copy()
        comp_cols = ("scene_burst", "toggle_rate", "change_burst", "idle_burst")
        if len(df) == 0:
            score_df = pd.DataFrame(columns=["t", "t_rel", "t_start", "t_end", *comp_cols, *(f"z_{c}" for c in comp_cols), "score"])
            return dict(score_df=score_df, intervals_df=cls.make_intervals_df([], t0=t0), params=params, disclaimer=FRUSTRATION_DISCLAIMER)
        df["scene_burst"] = df["scene_changes_per_min"].astype(float)
        df["toggle_rate"] = df["toggles_per_min"].astype(float)
        df["change_burst"] = (df["mean_changed_frac"] * df["active_sec_frac"]).astype(float)
        idle_ends = np.array([], dtype=float)
        if idle_intervals_df is not None and len(idle_intervals_df) > 0:
            idle_ends = np.sort(idle_intervals_df.loc[idle_intervals_df["label"].isin(["idle", "static_view"]), "t_end"].to_numpy(dtype=float))
        bin_starts = df["t_start"].to_numpy(dtype=float)
        idx = np.searchsorted(idle_ends, bin_starts, side="right") - 1
        since_idle = np.where(idx >= 0, bin_starts - idle_ends[np.clip(idx, 0, None)] if idle_ends.size else np.inf, np.inf)
        df["idle_burst"] = np.where((since_idle >= 0) & (since_idle <= idle_burst_lookback_sec), df["activity_level"].astype(float), 0.0)
        weights = dict(scene_burst=w_scene_burst, toggle_rate=w_toggle, change_burst=w_change_burst, idle_burst=w_idle_burst)
        if len(df) < int(min_baseline_bins):
            logger.warning("Only %d covered activity bins (< min_baseline_bins=%d); frustration score set to 0", len(df), int(min_baseline_bins))
            for c in comp_cols:
                df[f"z_{c}"] = 0.0
            ## END for c in comp_cols...

        else:
            for c in comp_cols:
                df[f"z_{c}"] = np.clip(np.nan_to_num(cls.robust_zscore(df[c].to_numpy(dtype=float)), nan=0.0), 0.0, float(z_cap))
            ## END for c in comp_cols...

        w_total = float(sum(weights.values()))
        df["score"] = sum(weights[c] * df[f"z_{c}"] for c in comp_cols) / (w_total if w_total > 0 else 1.0)
        rows: List[Dict[str, Any]] = []
        above = (df["score"] >= float(threshold)).to_numpy(dtype=bool)
        for i0, i1 in cls.mask_runs(above):
            run = df.iloc[i0:i1 + 1]
            for a, b in cls.merge_intervals(list(zip(run["t_start"], run["t_end"]))):
                if (b - a) >= float(min_dur_sec):
                    sub = run[(run["t_start"] >= a) & (run["t_end"] <= b)]
                    rows.append(dict(t_start=a, t_end=b, label="possible_frustration", score=float(sub["score"].max()), video_file_path=None))
            ## END for a, b in cls.merge_intervals(...)...

        ## END for i0, i1 in cls.mask_runs(above)...

        keep_cols = ["t", "t_rel", "t_start", "t_end", *comp_cols, *(f"z_{c}" for c in comp_cols), "score"]
        return dict(score_df=df[keep_cols], intervals_df=cls.make_intervals_df(rows, t0=t0), params=params, disclaimer=FRUSTRATION_DISCLAIMER)


__all__ = ["SCREEN_FRUSTRATION_ID", "FRUSTRATION_DISCLAIMER", "ScreenFrustrationComputation"]
