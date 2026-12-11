"""Window open / close / switch event detection for screen recordings.

Algorithm:
1. Candidate transitions: ``content_score`` (PySceneDetect ContentDetector metric) exceeds an adaptive threshold -- the rolling median of
   the preceding ``adaptive_window`` frames plus ``adaptive_k`` x 1.4826 x MAD, floored at ``min_content_score`` (in the spirit of
   PySceneDetect's ``AdaptiveDetector``) -- and at least ``min_changed_frac`` of pixels changed. Consecutive candidates closer than
   ``min_event_gap_sec`` (e.g. open/close animations) collapse into one event.
2. Screen states: each event's settled frame (``settle_sec`` later, or just before the next event) is summarised by its 64-bit dHash and
   compared against a ring buffer of recently seen stable states (Hamming distance <= ``state_match_max_hamming``).
3. Labels: matches the current state -> ``minor_layout_change``; matches an earlier state -> ``window_close_or_return`` (closing a
   window or alt-tabbing back); new state with change bbox >= ``switch_min_bbox_frac`` -> ``window_switch``; new state whose change
   region is a well-filled rectangle (``bbox_fill`` >= ``open_min_fill``, area >= ``open_min_bbox_frac``) -> ``window_open``; else
   ``minor_layout_change``. ``is_toggle`` marks A-B-A returns to the state from two events ago (rapid back-and-forth).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from phopymnehelper.analysis.computations.protocol import ArtifactKind, RunContext
from phopymnehelper.analysis.computations.specific.screen_recording.base import SCREEN_FRAME_FEATURES_ID, ScreenRecordingComputationBase

SCREEN_SCENE_CHANGES_ID = "screen_scene_changes"
MAJOR_SCENE_EVENT_LABELS: Tuple[str, ...] = ("window_switch", "window_open", "window_close_or_return")


def _hamming64(a: int, b: int) -> int:
    return bin(int(a) ^ int(b)).count("1")


class ScreenSceneChangeComputation(ScreenRecordingComputationBase):
    """Detect window switch/open/close events and stable screen-state segments (see module docstring)."""

    computation_id: ClassVar[str] = SCREEN_SCENE_CHANGES_ID
    version: ClassVar[str] = "1"
    deps: ClassVar[Tuple[str, ...]] = (SCREEN_FRAME_FEATURES_ID,)
    artifact_kind: ClassVar[ArtifactKind] = ArtifactKind.object
    default_params: ClassVar[Dict[str, Any]] = dict(adaptive_window=15, adaptive_k=4.0, min_content_score=15.0, min_changed_frac=0.05, min_event_gap_sec=1.0, settle_sec=1.0, state_match_max_hamming=6, state_buffer_size=8, switch_min_bbox_frac=0.6, open_min_bbox_frac=0.05, open_min_fill=0.6)


    def compute(self, ctx: RunContext, params: Mapping[str, Any], dep_outputs: Mapping[str, Any]) -> Dict[str, Any]:
        feats = self.features_from_deps(dep_outputs)
        return self.compute_scene_changes(feats["frames_df"], feats["files_df"], t0=feats.get("t0"), **self.resolve_params(params))


    @classmethod
    def candidate_mask(cls, file_frames: pd.DataFrame, adaptive_window: int, adaptive_k: float, min_content_score: float, min_changed_frac: float) -> np.ndarray:
        score = file_frames["content_score"].astype(float)
        prior = score.shift(1)
        med = prior.rolling(int(adaptive_window), min_periods=3).median()
        mad = (prior - med).abs().rolling(int(adaptive_window), min_periods=3).median()
        thresh = (med + float(adaptive_k) * 1.4826 * mad).fillna(float(min_content_score)).clip(lower=float(min_content_score))
        changed = file_frames["changed_frac"].astype(float).fillna(0.0)
        return ((score >= thresh) & (changed >= float(min_changed_frac))).fillna(False).to_numpy(dtype=bool)


    @classmethod
    def compute_scene_changes(cls, frames_df: pd.DataFrame, files_df: pd.DataFrame, t0: Optional[float] = None, adaptive_window: int = 15, adaptive_k: float = 4.0, min_content_score: float = 15.0, min_changed_frac: float = 0.05, min_event_gap_sec: float = 1.0, settle_sec: float = 1.0, state_match_max_hamming: int = 6, state_buffer_size: int = 8, switch_min_bbox_frac: float = 0.6, open_min_bbox_frac: float = 0.05, open_min_fill: float = 0.6) -> Dict[str, Any]:
        """Return ``dict(events_df, states_df, params)``; events carry ``state_id``, ``prev_state_id``, ``is_toggle``, ``file_idx``."""
        event_rows: List[Dict[str, Any]] = []
        state_rows: List[Dict[str, Any]] = []
        next_state_id = 0
        for a_file in files_df.itertuples(index=False):
            ff = frames_df[frames_df["file_idx"] == a_file.file_idx].sort_values("t").reset_index(drop=True)
            if len(ff) == 0:
                continue
            t = ff["t"].to_numpy(dtype=float)
            hashes = ff["dhash"].to_numpy()
            cand = cls.candidate_mask(ff, adaptive_window, adaptive_k, min_content_score, min_changed_frac)
            event_idxs: List[int] = []
            for i in np.flatnonzero(cand).tolist():
                if event_idxs and (t[i] - t[event_idxs[-1]]) < min_event_gap_sec:
                    continue
                event_idxs.append(i)
            ## END for i in np.flatnonzero(cand).tolist()...

            buffer: "OrderedDict[int, int]" = OrderedDict()
            current_state = next_state_id
            next_state_id += 1
            buffer[current_state] = int(hashes[0])
            state_history: List[int] = [current_state]
            segment_start = float(a_file.t_start)
            for k, i in enumerate(event_idxs):
                next_event_i = event_idxs[k + 1] if (k + 1) < len(event_idxs) else len(ff)
                settle_i = int(np.searchsorted(t, t[i] + settle_sec, side="left"))
                settle_i = max(i, min(settle_i, next_event_i - 1, len(ff) - 1))
                new_hash = int(hashes[settle_i])
                d_current = _hamming64(new_hash, buffer[current_state]) if current_state in buffer else 64
                best_id, best_d = None, 65
                for sid, h in buffer.items():
                    if sid == current_state:
                        continue
                    d = _hamming64(new_hash, h)
                    if d < best_d:
                        best_id, best_d = sid, d
                ## END for sid, h in buffer.items()...

                row = ff.iloc[i]
                bbox_area = float(row["bbox_area_frac"]) if np.isfinite(row["bbox_area_frac"]) else 0.0
                bbox_fill = float(row["bbox_fill"]) if np.isfinite(row["bbox_fill"]) else 0.0
                prev_state = current_state
                if d_current <= state_match_max_hamming and (best_id is None or d_current <= best_d):
                    label, new_state, match_d = "minor_layout_change", current_state, d_current
                elif best_id is not None and best_d <= state_match_max_hamming:
                    label, new_state, match_d = "window_close_or_return", best_id, best_d
                else:
                    match_d = None
                    if bbox_area >= switch_min_bbox_frac:
                        label = "window_switch"
                    elif bbox_area >= open_min_bbox_frac and bbox_fill >= open_min_fill:
                        label = "window_open"
                    else:
                        label = "minor_layout_change"
                    if label == "minor_layout_change":
                        new_state = current_state
                    else:
                        new_state = next_state_id
                        next_state_id += 1
                is_toggle = bool(label == "window_close_or_return" and len(state_history) >= 2 and state_history[-2] == new_state)
                event_rows.append(dict(t=float(t[i]), label=label, score=float(row["content_score"]), video_file_path=a_file.video_file_path, file_idx=int(a_file.file_idx), state_id=int(new_state), prev_state_id=int(prev_state), is_toggle=is_toggle, changed_frac=float(row["changed_frac"]), bbox_area_frac=bbox_area, bbox_fill=bbox_fill, extra=dict(match_hamming=match_d, settle_t=float(t[settle_i]))))
                if new_state != current_state:
                    state_rows.append(dict(t_start=segment_start, t_end=float(t[i]), label=f"state_{current_state}", score=np.nan, video_file_path=a_file.video_file_path, file_idx=int(a_file.file_idx), state_id=int(current_state)))
                    segment_start = float(t[i])
                    current_state = new_state
                    state_history.append(new_state)
                buffer[new_state] = new_hash
                buffer.move_to_end(new_state)
                while len(buffer) > int(state_buffer_size):
                    buffer.popitem(last=False)
            ## END for k, i in enumerate(event_idxs)...

            state_rows.append(dict(t_start=segment_start, t_end=float(a_file.t_end), label=f"state_{current_state}", score=np.nan, video_file_path=a_file.video_file_path, file_idx=int(a_file.file_idx), state_id=int(current_state)))
        ## END for a_file in files_df.itertuples(index=False)...

        events_df = cls.make_events_df(event_rows, t0=t0)
        states_df = cls.make_intervals_df(state_rows, t0=t0)
        params = dict(adaptive_window=adaptive_window, adaptive_k=adaptive_k, min_content_score=min_content_score, min_changed_frac=min_changed_frac, min_event_gap_sec=min_event_gap_sec, settle_sec=settle_sec, state_match_max_hamming=state_match_max_hamming, state_buffer_size=state_buffer_size, switch_min_bbox_frac=switch_min_bbox_frac, open_min_bbox_frac=open_min_bbox_frac, open_min_fill=open_min_fill)
        return dict(events_df=events_df, states_df=states_df, params=params)


__all__ = ["SCREEN_SCENE_CHANGES_ID", "MAJOR_SCENE_EVENT_LABELS", "ScreenSceneChangeComputation"]
