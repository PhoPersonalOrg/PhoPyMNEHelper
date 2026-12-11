"""Shared base class, result-table builders, timezone handling, and session fingerprinting for screen-recording computations.

All screen-recording nodes receive their input videos through ``ctx.extras[SCREEN_VIDEOS_DF_EXTRAS_KEY]`` (a DataFrame with at least
``video_file_path`` and ``video_start_datetime``). Times in every output table are absolute Unix seconds (``t``, ``t_start``, ``t_end``)
plus session-relative seconds (``t_rel``, ``start_t_rel``, ``end_t_rel``) measured from the earliest video start (``t0``).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ClassVar, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from phopymnehelper.analysis.computations.protocol import ArtifactKind, ComputationNode, RunContext, SessionFingerprint
from phopymnehelper.analysis.computations.specific.base import SpecificComputationBase


SCREEN_VIDEOS_DF_EXTRAS_KEY = "screen_videos_df"
SCREEN_FRAME_FEATURES_ID = "screen_frame_features"
INTERVAL_COLUMNS: Tuple[str, ...] = ("t_start", "t_end", "t_duration", "start_t_rel", "end_t_rel", "label", "score", "video_file_path")
EVENT_COLUMNS: Tuple[str, ...] = ("t", "t_rel", "label", "score", "video_file_path", "extra")
_START_COLUMN_CANDIDATES: Tuple[str, ...] = ("video_start_datetime", "start_datetime", "recording_datetime")
_DURATION_COLUMN_CANDIDATES: Tuple[str, ...] = ("video_duration", "duration_sec")


def naive_local_to_utc(dt: Any) -> Optional[pd.Timestamp]:
    """Return a tz-aware UTC Timestamp; naive inputs are interpreted as system-local wall-clock time (DST-aware), matching recorder filenames."""
    if dt is None or (isinstance(dt, float) and np.isnan(dt)):
        return None
    ts = pd.Timestamp(dt)
    if pd.isna(ts):
        return None
    if ts.tzinfo is None:
        return pd.Timestamp(ts.to_pydatetime().astimezone(timezone.utc))
    return ts.tz_convert("UTC")


class ScreenRecordingSessionHelper:
    """Builds cache-stable session fingerprints for a set of screen-recording videos."""

    @classmethod
    def session_fingerprint_for_videos(cls, video_paths: Iterable[Union[str, Path]]) -> SessionFingerprint:
        """Fingerprint from sorted resolved paths plus each file's size and mtime, so the cache invalidates when any video changes."""
        parts: List[str] = []
        resolved: List[str] = []
        for a_path in video_paths:
            p = Path(a_path)
            canon = str(p.resolve())
            resolved.append(canon)
        ## END for a_path in video_paths...

        resolved = sorted(set(resolved))
        for canon in resolved:
            p = Path(canon)
            if p.exists():
                st = p.stat()
                parts.append(f"{canon}|{st.st_size}|{st.st_mtime}")
            else:
                parts.append(f"{canon}|missing")
        ## END for canon in resolved...

        digest = hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:20]
        first = resolved[0] if resolved else ""
        return SessionFingerprint(canonical_path=f"screen_recording|{digest}", mtime=None, extra=(("first_video", first), ("n_videos", str(len(resolved)))))


class ScreenRecordingComputationBase(SpecificComputationBase):
    """Base for screen-recording nodes: declares ``default_params`` and provides shared input/output helpers.

    Subclasses define ``computation_id``, ``version``, ``deps``, ``default_params`` and ``compute``. Only keys present in
    ``default_params`` affect the node's cache key, so unrelated global params do not invalidate cached results.
    """

    default_params: ClassVar[Dict[str, Any]] = {}
    tags: ClassVar[Tuple[str, ...]] = ("screen_recording",)


    @classmethod
    def resolve_params(cls, params: Mapping[str, Any]) -> Dict[str, Any]:
        """Merge *params* over ``default_params``, keeping only known keys."""
        out = dict(cls.default_params)
        for k, v in dict(params or {}).items():
            if k in out:
                out[k] = v
        ## END for k, v in dict(params or {}).items()...

        return out


    @classmethod
    def _params_fingerprint(cls, params: Mapping[str, Any]) -> str:
        return json.dumps(cls.resolve_params(params), sort_keys=True, default=str)


    def to_computation_node(self) -> ComputationNode:
        cls = type(self)
        return ComputationNode(id=cls.computation_id, version=cls.version, deps=cls.deps, kind=cls.artifact_kind, run=self.run_fn(), params_fingerprint=cls._params_fingerprint)


    @classmethod
    def normalize_videos_df(cls, videos_df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy with ``video_file_path``, tz-aware UTC ``video_start_datetime``, ``t_video_start`` (Unix s) and optional ``video_duration``, sorted by start."""
        if videos_df is None or len(videos_df) == 0:
            return pd.DataFrame(columns=["video_file_path", "video_start_datetime", "t_video_start", "video_duration"])
        df = videos_df.copy()
        if "video_file_path" not in df.columns:
            for alt in ("video_path", "path"):
                if alt in df.columns:
                    df["video_file_path"] = df[alt]
                    break
            ## END for alt in ("video_path", "path")...

        if "video_file_path" not in df.columns:
            raise KeyError(f"screen videos_df needs a 'video_file_path' column; got {list(df.columns)}")
        start_col = next((c for c in _START_COLUMN_CANDIDATES if c in df.columns), None)
        if start_col is None:
            raise KeyError(f"screen videos_df needs one of {_START_COLUMN_CANDIDATES}; got {list(df.columns)}")
        df["video_start_datetime"] = [naive_local_to_utc(v) for v in df[start_col]]
        df = df[df["video_start_datetime"].notna()].copy()
        df["t_video_start"] = [ts.timestamp() for ts in df["video_start_datetime"]]
        dur_col = next((c for c in _DURATION_COLUMN_CANDIDATES if c in df.columns), None)
        df["video_duration"] = pd.to_numeric(df[dur_col], errors="coerce") if dur_col is not None else np.nan
        df["video_file_path"] = df["video_file_path"].astype(str)
        return df.sort_values("t_video_start", kind="stable").reset_index(drop=True)


    @classmethod
    def videos_df_from_ctx(cls, ctx: RunContext) -> pd.DataFrame:
        raw_df = (ctx.extras or {}).get(SCREEN_VIDEOS_DF_EXTRAS_KEY, None)
        if raw_df is None:
            raise KeyError(f"RunContext.extras[{SCREEN_VIDEOS_DF_EXTRAS_KEY!r}] is required for screen-recording computations")
        return cls.normalize_videos_df(raw_df)


    @classmethod
    def features_from_deps(cls, dep_outputs: Mapping[str, Any]) -> Dict[str, Any]:
        """Return the ``screen_frame_features`` result dict (``frames_df``, ``files_df``, ``t0``)."""
        feats = dep_outputs.get(SCREEN_FRAME_FEATURES_ID, None)
        if feats is None:
            raise KeyError(f"{cls.__name__} requires dependency {SCREEN_FRAME_FEATURES_ID!r}")
        return feats


    @classmethod
    def make_intervals_df(cls, rows: Sequence[Mapping[str, Any]], t0: Optional[float] = None) -> pd.DataFrame:
        """Standard interval table; rows need ``t_start``/``t_end`` (Unix s). Extra keys become extra columns."""
        df = pd.DataFrame(list(rows))
        for col in INTERVAL_COLUMNS:
            if col not in df.columns:
                df[col] = pd.Series(dtype=object if col in ("label", "video_file_path") else float)
        ## END for col in INTERVAL_COLUMNS...

        if len(df) > 0:
            df["t_start"] = df["t_start"].astype(float)
            df["t_end"] = df["t_end"].astype(float)
            df["t_duration"] = df["t_end"] - df["t_start"]
            if t0 is not None:
                df["start_t_rel"] = df["t_start"] - float(t0)
                df["end_t_rel"] = df["t_end"] - float(t0)
            df = df.sort_values("t_start", kind="stable").reset_index(drop=True)
        ordered = list(INTERVAL_COLUMNS) + [c for c in df.columns if c not in INTERVAL_COLUMNS]
        return df[ordered]


    @classmethod
    def make_events_df(cls, rows: Sequence[Mapping[str, Any]], t0: Optional[float] = None) -> pd.DataFrame:
        """Standard instantaneous-event table; rows need ``t`` (Unix s). Extra keys become extra columns."""
        df = pd.DataFrame(list(rows))
        for col in EVENT_COLUMNS:
            if col not in df.columns:
                df[col] = pd.Series(dtype=object if col in ("label", "video_file_path", "extra") else float)
        ## END for col in EVENT_COLUMNS...

        if len(df) > 0:
            df["t"] = df["t"].astype(float)
            if t0 is not None:
                df["t_rel"] = df["t"] - float(t0)
            df = df.sort_values("t", kind="stable").reset_index(drop=True)
        ordered = list(EVENT_COLUMNS) + [c for c in df.columns if c not in EVENT_COLUMNS]
        return df[ordered]


    @classmethod
    def mask_runs(cls, mask: np.ndarray) -> List[Tuple[int, int]]:
        """Return inclusive ``(i_first, i_last)`` index pairs for each contiguous True run in *mask*."""
        m = np.asarray(mask, dtype=bool)
        if m.size == 0:
            return []
        padded = np.concatenate([[False], m, [False]])
        diff = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diff == 1)
        stops = np.flatnonzero(diff == -1) - 1
        return list(zip(starts.tolist(), stops.tolist()))


    @classmethod
    def merge_intervals(cls, pairs: Sequence[Tuple[float, float]], max_gap: float = 0.0) -> List[Tuple[float, float]]:
        """Merge overlapping (or within *max_gap*) ``(start, end)`` pairs."""
        if not pairs:
            return []
        srt = sorted((float(a), float(b)) for a, b in pairs)
        merged: List[List[float]] = [list(srt[0])]
        for a, b in srt[1:]:
            if a <= merged[-1][1] + max_gap:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        ## END for a, b in srt[1:]...

        return [(a, b) for a, b in merged]


    @classmethod
    def robust_zscore(cls, x: np.ndarray) -> np.ndarray:
        """Median/MAD z-score with std fallback when MAD is zero; NaNs propagate."""
        arr = np.asarray(x, dtype=float)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return np.full_like(arr, np.nan)
        med = float(np.median(finite))
        scale = 1.4826 * float(np.median(np.abs(finite - med)))
        if scale < 1e-9:
            scale = float(np.std(finite))
        if scale < 1e-9:
            return np.where(np.isfinite(arr), 0.0, np.nan)
        return (arr - med) / scale


__all__ = ["SCREEN_VIDEOS_DF_EXTRAS_KEY", "SCREEN_FRAME_FEATURES_ID", "INTERVAL_COLUMNS", "EVENT_COLUMNS", "naive_local_to_utc", "ScreenRecordingSessionHelper", "ScreenRecordingComputationBase"]
