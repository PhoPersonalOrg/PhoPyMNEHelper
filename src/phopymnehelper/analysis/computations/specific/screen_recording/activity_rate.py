"""Rolling screen-activity rates (sliding windows over the per-frame features and scene-change events).

Per bin (centre every ``bin_step_sec``, window ``window_sec`` wide):
- ``covered_sec``: recorded seconds inside the window (bins with no coverage get NaN metrics).
- ``active_sec_frac``: fraction of covered 1-second slots containing at least one changed frame (``changed_frac > change_eps``).
- ``mean_changed_frac``: mean ``changed_frac`` over active frames; ``cursor_only_frac``: share of active frames whose change bbox is
  cursor-sized (``bbox_area_frac <= cursor_max_bbox_frac``).
- ``scene_changes_per_min`` (window switch/open/close events) and ``toggles_per_min`` (A-B-A returns).
- ``activity_level`` in [0, 1] = ``w_active * active_sec_frac + (1 - w_active) * min(1, scene_changes_per_min / scene_rate_norm)``.
"""

from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from phopymnehelper.analysis.computations.protocol import ArtifactKind, RunContext
from phopymnehelper.analysis.computations.specific.screen_recording.base import SCREEN_FRAME_FEATURES_ID, ScreenRecordingComputationBase
from phopymnehelper.analysis.computations.specific.screen_recording.scene_changes import MAJOR_SCENE_EVENT_LABELS, SCREEN_SCENE_CHANGES_ID

SCREEN_ACTIVITY_RATE_ID = "screen_activity_rate"
ACTIVITY_BIN_COLUMNS: Tuple[str, ...] = ("t", "t_rel", "t_start", "t_end", "covered_sec", "active_sec_frac", "mean_changed_frac", "cursor_only_frac", "scene_changes_per_min", "toggles_per_min", "activity_level")


class ScreenActivityRateComputation(ScreenRecordingComputationBase):
    """Sliding-window activity metrics (see module docstring)."""

    computation_id: ClassVar[str] = SCREEN_ACTIVITY_RATE_ID
    version: ClassVar[str] = "1"
    deps: ClassVar[Tuple[str, ...]] = (SCREEN_FRAME_FEATURES_ID, SCREEN_SCENE_CHANGES_ID)
    artifact_kind: ClassVar[ArtifactKind] = ArtifactKind.summary
    default_params: ClassVar[Dict[str, Any]] = dict(bin_step_sec=10.0, window_sec=60.0, change_eps=0.0005, cursor_max_bbox_frac=0.01, scene_rate_norm=6.0, w_active=0.6)


    def compute(self, ctx: RunContext, params: Mapping[str, Any], dep_outputs: Mapping[str, Any]) -> Dict[str, Any]:
        feats = self.features_from_deps(dep_outputs)
        scenes = dep_outputs.get(SCREEN_SCENE_CHANGES_ID, {}) or {}
        return self.compute_activity_rate(feats["frames_df"], feats["files_df"], scenes.get("events_df"), t0=feats.get("t0"), **self.resolve_params(params))


    @classmethod
    def _coverage_in(cls, files_df: pd.DataFrame, a: float, b: float) -> float:
        starts = files_df["t_start"].to_numpy(dtype=float)
        ends = files_df["t_end"].to_numpy(dtype=float)
        return float(np.clip(np.minimum(ends, b) - np.maximum(starts, a), 0.0, None).sum())


    @classmethod
    def compute_activity_rate(cls, frames_df: pd.DataFrame, files_df: pd.DataFrame, events_df: Optional[pd.DataFrame], t0: Optional[float] = None, bin_step_sec: float = 10.0, window_sec: float = 60.0, change_eps: float = 0.0005, cursor_max_bbox_frac: float = 0.01, scene_rate_norm: float = 6.0, w_active: float = 0.6) -> Dict[str, Any]:
        """Return ``dict(bins_df, params)``."""
        params = dict(bin_step_sec=bin_step_sec, window_sec=window_sec, change_eps=change_eps, cursor_max_bbox_frac=cursor_max_bbox_frac, scene_rate_norm=scene_rate_norm, w_active=w_active)
        if files_df is None or len(files_df) == 0:
            return dict(bins_df=pd.DataFrame(columns=list(ACTIVITY_BIN_COLUMNS)), params=params)
        t_lo = float(files_df["t_start"].min())
        t_hi = float(files_df["t_end"].max())
        grid_offset = t_lo + bin_step_sec / 2.0
        center_parts: List[np.ndarray] = []
        for a_file in files_df.itertuples(index=False):
            k0 = np.floor((float(a_file.t_start) - grid_offset) / bin_step_sec)
            k1 = np.ceil((float(a_file.t_end) - grid_offset) / bin_step_sec)
            center_parts.append(grid_offset + np.arange(max(k0, 0.0), max(k1, k0 + 1.0)) * bin_step_sec)
        ## END for a_file in files_df.itertuples(index=False)...

        centers = np.unique(np.concatenate(center_parts)) if center_parts else np.array([t_lo])
        centers = centers[centers <= max(t_hi, t_lo + bin_step_sec / 2.0)]
        ff = frames_df.sort_values("t")
        ft = ff["t"].to_numpy(dtype=float)
        changed = np.nan_to_num(ff["changed_frac"].to_numpy(dtype=float), nan=0.0)
        area = np.nan_to_num(ff["bbox_area_frac"].to_numpy(dtype=float), nan=0.0)
        active = changed > change_eps
        act_t = ft[active]
        act_changed = changed[active]
        act_cursor = (area[active] <= cursor_max_bbox_frac).astype(float)
        act_seconds = np.unique(np.floor(act_t))
        cum_changed = np.concatenate([[0.0], np.cumsum(act_changed)])
        cum_cursor = np.concatenate([[0.0], np.cumsum(act_cursor)])
        if events_df is not None and len(events_df) > 0:
            major = events_df[events_df["label"].isin(MAJOR_SCENE_EVENT_LABELS)]
            ev_t = np.sort(major["t"].to_numpy(dtype=float))
            tog_t = np.sort(events_df.loc[events_df["is_toggle"].astype(bool), "t"].to_numpy(dtype=float)) if "is_toggle" in events_df.columns else np.array([])
        else:
            ev_t, tog_t = np.array([]), np.array([])
        rows: List[Dict[str, Any]] = []
        half = window_sec / 2.0
        for c in centers.tolist():
            a, b = c - half, c + half
            covered = cls._coverage_in(files_df, a, b)
            row: Dict[str, Any] = dict(t=c, t_start=c - bin_step_sec / 2.0, t_end=c + bin_step_sec / 2.0, covered_sec=covered)
            if covered <= 0:
                row.update(active_sec_frac=np.nan, mean_changed_frac=np.nan, cursor_only_frac=np.nan, scene_changes_per_min=np.nan, toggles_per_min=np.nan, activity_level=np.nan)
                rows.append(row)
                continue
            i0, i1 = np.searchsorted(act_t, a, side="left"), np.searchsorted(act_t, b, side="left")
            n_act = int(i1 - i0)
            n_sec = int(np.searchsorted(act_seconds, b, side="left") - np.searchsorted(act_seconds, np.floor(a), side="left"))
            covered_min = covered / 60.0
            n_ev = int(np.searchsorted(ev_t, b, side="left") - np.searchsorted(ev_t, a, side="left"))
            n_tog = int(np.searchsorted(tog_t, b, side="left") - np.searchsorted(tog_t, a, side="left"))
            active_sec_frac = float(min(1.0, n_sec / max(covered, 1.0)))
            scene_rate = n_ev / covered_min
            row.update(active_sec_frac=active_sec_frac, mean_changed_frac=float((cum_changed[i1] - cum_changed[i0]) / n_act) if n_act > 0 else 0.0, cursor_only_frac=float((cum_cursor[i1] - cum_cursor[i0]) / n_act) if n_act > 0 else 0.0, scene_changes_per_min=scene_rate, toggles_per_min=n_tog / covered_min)
            row["activity_level"] = float(np.clip(w_active * active_sec_frac + (1.0 - w_active) * min(1.0, scene_rate / max(scene_rate_norm, 1e-9)), 0.0, 1.0))
            rows.append(row)
        ## END for c in centers.tolist()...

        bins_df = pd.DataFrame(rows)
        bins_df["t_rel"] = bins_df["t"] - float(t0 if t0 is not None else t_lo)
        return dict(bins_df=bins_df[list(ACTIVITY_BIN_COLUMNS)], params=params)


__all__ = ["SCREEN_ACTIVITY_RATE_ID", "ACTIVITY_BIN_COLUMNS", "ScreenActivityRateComputation"]
