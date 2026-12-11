"""Idle / static-view / passive-media interval detection for screen recordings.

Heuristics (all thresholds are params):
- Quiet spans are the gaps between consecutive "active" frames (``changed_frac > change_eps``), including the span from file start to
  the first active frame and from the last active frame to file end. Because ddagrab writes no frames while the screen is unchanged,
  a long frame-timestamp gap is a quiet span automatically. Cursor movement counts as activity (``draw_mouse: true``).
- ``idle``: quiet span >= ``min_idle_sec``. ``static_view``: ``static_min_sec`` <= quiet span < ``min_idle_sec`` (likely reading).
- ``passive_media``: a run of active frames whose change bbox stays fixed (IoU >= ``media_bbox_iou``), is larger than a cursor, and
  keeps updating (gaps <= ``media_max_gap_sec``) for >= ``media_min_sec`` -- e.g. video playback without other interaction.
"""

from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from phopymnehelper.analysis.computations.protocol import ArtifactKind, RunContext
from phopymnehelper.analysis.computations.specific.screen_recording.base import SCREEN_FRAME_FEATURES_ID, ScreenRecordingComputationBase

SCREEN_IDLE_ID = "screen_idle"


class ScreenIdleComputation(ScreenRecordingComputationBase):
    """Detect ``idle``, ``static_view`` and ``passive_media`` intervals from per-frame features (see module docstring)."""

    computation_id: ClassVar[str] = SCREEN_IDLE_ID
    version: ClassVar[str] = "1"
    deps: ClassVar[Tuple[str, ...]] = (SCREEN_FRAME_FEATURES_ID,)
    artifact_kind: ClassVar[ArtifactKind] = ArtifactKind.object
    default_params: ClassVar[Dict[str, Any]] = dict(change_eps=0.0005, min_idle_sec=60.0, static_min_sec=10.0, media_min_area_frac=0.02, media_bbox_iou=0.8, media_max_gap_sec=2.0, media_min_sec=20.0)


    def compute(self, ctx: RunContext, params: Mapping[str, Any], dep_outputs: Mapping[str, Any]) -> Dict[str, Any]:
        feats = self.features_from_deps(dep_outputs)
        return self.compute_idle(feats["frames_df"], feats["files_df"], t0=feats.get("t0"), **self.resolve_params(params))


    @classmethod
    def bbox_iou(cls, a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
        ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
        ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0


    @classmethod
    def _media_runs(cls, file_frames: pd.DataFrame, active: np.ndarray, media_min_area_frac: float, media_bbox_iou: float, media_max_gap_sec: float, media_min_sec: float) -> List[Tuple[float, float, int]]:
        """Return ``(t_start, t_end, n_frames)`` for fixed-bbox continuous-change runs."""
        runs: List[Tuple[float, float, int]] = []
        t = file_frames["t"].to_numpy(dtype=float)
        area = file_frames["bbox_area_frac"].to_numpy(dtype=float)
        boxes = file_frames[["bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1"]].to_numpy(dtype=float)
        run_start: Optional[int] = None
        run_last: Optional[int] = None
        ref_box: Optional[Tuple[float, float, float, float]] = None

        def _close_run() -> None:
            if run_start is not None and run_last is not None and (t[run_last] - t[run_start]) >= media_min_sec:
                runs.append((float(t[run_start]), float(t[run_last]), int(run_last - run_start + 1)))

        for i in range(len(t)):
            is_candidate = bool(active[i]) and np.isfinite(area[i]) and area[i] >= media_min_area_frac and np.all(np.isfinite(boxes[i]))
            gap_ok = run_last is not None and (t[i] - t[run_last]) <= media_max_gap_sec
            if is_candidate and run_start is not None and gap_ok and cls.bbox_iou(tuple(boxes[i]), ref_box) >= media_bbox_iou:
                run_last = i
                continue
            if run_start is not None and (is_candidate or not gap_ok):
                _close_run()
                run_start, run_last, ref_box = None, None, None
            if is_candidate:
                run_start, run_last, ref_box = i, i, tuple(boxes[i])
        ## END for i in range(len(t))...

        _close_run()
        return runs


    @classmethod
    def compute_idle(cls, frames_df: pd.DataFrame, files_df: pd.DataFrame, t0: Optional[float] = None, change_eps: float = 0.0005, min_idle_sec: float = 60.0, static_min_sec: float = 10.0, media_min_area_frac: float = 0.02, media_bbox_iou: float = 0.8, media_max_gap_sec: float = 2.0, media_min_sec: float = 20.0) -> Dict[str, Any]:
        """Return ``dict(intervals_df, summary, params)``; ``intervals_df`` uses the standard interval columns plus ``file_idx``."""
        rows: List[Dict[str, Any]] = []
        for a_file in files_df.itertuples(index=False):
            file_frames = frames_df[frames_df["file_idx"] == a_file.file_idx].sort_values("t")
            changed = file_frames["changed_frac"].to_numpy(dtype=float)
            active = np.nan_to_num(changed, nan=0.0) > change_eps
            active_t = file_frames["t"].to_numpy(dtype=float)[active]
            media_runs = cls._media_runs(file_frames, active, media_min_area_frac, media_bbox_iou, media_max_gap_sec, media_min_sec) if len(file_frames) > 0 else []
            for (m0, m1, n) in media_runs:
                rows.append(dict(t_start=m0, t_end=m1, label="passive_media", score=float(m1 - m0), video_file_path=a_file.video_file_path, file_idx=int(a_file.file_idx), n_frames=n))
            ## END for (m0, m1, n) in media_runs...

            boundaries = np.concatenate([[float(a_file.t_start)], active_t, [float(a_file.t_end)]])
            for q0, q1 in zip(boundaries[:-1], boundaries[1:]):
                dur = float(q1 - q0)
                if dur >= min_idle_sec:
                    label = "idle"
                elif dur >= static_min_sec:
                    label = "static_view"
                else:
                    continue
                rows.append(dict(t_start=float(q0), t_end=float(q1), label=label, score=dur, video_file_path=a_file.video_file_path, file_idx=int(a_file.file_idx)))
            ## END for q0, q1 in zip(boundaries[:-1], boundaries[1:])...

        ## END for a_file in files_df.itertuples(index=False)...

        intervals_df = cls.make_intervals_df(rows, t0=t0)
        recorded_sec = float((files_df["t_end"] - files_df["t_start"]).sum()) if len(files_df) > 0 else 0.0
        summary: Dict[str, Any] = dict(recorded_sec=recorded_sec)
        for label in ("idle", "static_view", "passive_media"):
            total = float(intervals_df.loc[intervals_df["label"] == label, "t_duration"].sum()) if len(intervals_df) > 0 else 0.0
            summary[f"{label}_sec"] = total
            summary[f"{label}_frac"] = (total / recorded_sec) if recorded_sec > 0 else np.nan
        ## END for label in ("idle", "static_view", "passive_media")...

        params = dict(change_eps=change_eps, min_idle_sec=min_idle_sec, static_min_sec=static_min_sec, media_min_area_frac=media_min_area_frac, media_bbox_iou=media_bbox_iou, media_max_gap_sec=media_max_gap_sec, media_min_sec=media_min_sec)
        return dict(intervals_df=intervals_df, summary=summary, params=params)


__all__ = ["SCREEN_IDLE_ID", "ScreenIdleComputation"]
