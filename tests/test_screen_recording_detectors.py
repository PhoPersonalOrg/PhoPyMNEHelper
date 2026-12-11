"""Detector unit tests on synthetic per-frame feature tables (no video decoding required)."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from phopymnehelper.analysis.computations.specific.screen_recording import ScreenActivityRateComputation, ScreenFrustrationComputation, ScreenIdleComputation, ScreenRecordingComputationBase, ScreenSceneChangeComputation, naive_local_to_utc
from phopymnehelper.analysis.computations.specific.screen_recording.frame_features import FRAME_FEATURE_COLUMNS

T0 = 1_750_000_000.0
HASH_A = 0x0F0F0F0F0F0F0F0F
HASH_B = 0xF0F0F0F0F0F0F0F0


def _frames_df(times: Sequence[float], changed: Sequence[float], bbox_area: Optional[Sequence[float]] = None, content: Optional[Sequence[float]] = None, dhash: Optional[Sequence[int]] = None, boxes: Optional[Sequence[Sequence[float]]] = None, fill: Optional[Sequence[float]] = None, file_idx: int = 0) -> pd.DataFrame:
    n = len(times)
    t = T0 + np.asarray(times, dtype=float)
    df = pd.DataFrame({"t": t, "t_rel": t - T0, "t_in_file": t - T0, "dt_prev": np.concatenate([[np.nan], np.diff(t)]), "file_idx": file_idx, "is_first_in_file": [i == 0 for i in range(n)]})
    df["changed_frac"] = np.asarray(changed, dtype=float)
    df.loc[0, "changed_frac"] = np.nan
    df["mean_abs_diff"] = df["changed_frac"]
    bx = np.asarray(boxes if boxes is not None else [[0.0, 0.0, 0.01, 0.01]] * n, dtype=float)
    df["bbox_x0"], df["bbox_y0"], df["bbox_x1"], df["bbox_y1"] = bx[:, 0], bx[:, 1], bx[:, 2], bx[:, 3]
    df["bbox_area_frac"] = np.asarray(bbox_area if bbox_area is not None else [0.0001] * n, dtype=float)
    df["bbox_aspect"] = 1.0
    df["bbox_fill"] = np.asarray(fill if fill is not None else [1.0] * n, dtype=float)
    df["content_score"] = np.asarray(content if content is not None else [1.0] * n, dtype=float)
    df["hist_corr"] = 1.0
    df["dhash"] = np.asarray(dhash if dhash is not None else [HASH_A] * n, dtype=np.uint64)
    df["mean_luma"] = 0.5
    return df[list(FRAME_FEATURE_COLUMNS)]


def _files_df(t_end_rel: float, file_idx: int = 0) -> pd.DataFrame:
    return pd.DataFrame([dict(file_idx=file_idx, video_file_path="synthetic.mkv", t_start=T0, t_end=T0 + t_end_rel, duration_sec=t_end_rel, n_frames_sampled=0, decoder="synthetic", codec=None, width=None, height=None, analysis_width=None, analysis_height=None)])


def test_idle_detects_frame_gap_and_trailing_static_run():
    times = list(np.arange(0.0, 50.0, 0.25)) + list(np.arange(200.0, 210.0, 0.25)) + list(np.arange(210.0, 300.0, 5.0))
    changed = [0.002] * len(np.arange(0.0, 50.0, 0.25)) + [0.002] * len(np.arange(200.0, 210.0, 0.25)) + [0.0] * len(np.arange(210.0, 300.0, 5.0))
    res = ScreenIdleComputation.compute_idle(_frames_df(times, changed), _files_df(300.0), t0=T0)
    idle = res["intervals_df"]
    idle = idle[idle["label"] == "idle"]
    assert len(idle) == 2
    first, second = idle.iloc[0], idle.iloc[1]
    assert abs(first["start_t_rel"] - 49.75) < 1e-6 and abs(first["end_t_rel"] - 200.0) < 1e-6
    assert abs(second["end_t_rel"] - 300.0) < 1e-6 and second["start_t_rel"] < 210.0
    assert res["summary"]["idle_frac"] > 0.5


def test_idle_static_view_and_passive_media():
    times = list(np.arange(0.0, 10.0, 0.5)) + list(np.arange(30.0, 60.0, 0.25))
    n_media = len(np.arange(30.0, 60.0, 0.25))
    changed = [0.002] * 20 + [0.05] * n_media
    area = [0.0001] * 20 + [0.2] * n_media
    boxes = [[0.0, 0.0, 0.01, 0.01]] * 20 + [[0.2, 0.2, 0.6, 0.7]] * n_media
    res = ScreenIdleComputation.compute_idle(_frames_df(times, changed, bbox_area=area, boxes=boxes), _files_df(60.0), t0=T0)
    labels = res["intervals_df"]["label"].tolist()
    assert "static_view" in labels
    media = res["intervals_df"][res["intervals_df"]["label"] == "passive_media"]
    assert len(media) == 1 and media.iloc[0]["t_duration"] >= 20.0


def _toggle_frames() -> pd.DataFrame:
    """States A -> B -> A -> B -> A with a big full-screen change at t = 10, 20, 30, 40."""
    times = np.arange(0.0, 50.0, 0.25)
    state = np.where(((times >= 10) & (times < 20)) | ((times >= 30) & (times < 40)), 1, 0)
    dhash = [HASH_B if s else HASH_A for s in state]
    is_event = np.isin(times, [10.0, 20.0, 30.0, 40.0])
    content = np.where(is_event, 60.0, 1.0)
    changed = np.where(is_event, 0.9, 0.001)
    area = np.where(is_event, 1.0, 0.0001)
    return _frames_df(times, changed, bbox_area=area, content=content, dhash=dhash)


def test_scene_changes_classifies_switch_and_returns():
    res = ScreenSceneChangeComputation.compute_scene_changes(_toggle_frames(), _files_df(50.0), t0=T0)
    ev = res["events_df"]
    assert ev["t_rel"].round(2).tolist() == [10.0, 20.0, 30.0, 40.0]
    assert ev["label"].tolist() == ["window_switch", "window_close_or_return", "window_close_or_return", "window_close_or_return"]
    assert ev["is_toggle"].tolist() == [False, True, True, True]
    assert ev["state_id"].nunique() == 2
    assert len(res["states_df"]) == 5


def test_scene_changes_window_open_for_partial_rectangle():
    times = np.arange(0.0, 20.0, 0.25)
    is_event = times == 10.0
    df = _frames_df(times, np.where(is_event, 0.3, 0.001), bbox_area=np.where(is_event, 0.3, 0.0001), content=np.where(is_event, 40.0, 1.0), dhash=[HASH_B if t >= 10 else HASH_A for t in times], fill=np.where(is_event, 0.95, 1.0))
    ev = ScreenSceneChangeComputation.compute_scene_changes(df, _files_df(20.0), t0=T0)["events_df"]
    assert ev["label"].tolist() == ["window_open"]


def test_activity_rate_counts_scene_changes():
    frames = _toggle_frames()
    files = _files_df(50.0)
    events = ScreenSceneChangeComputation.compute_scene_changes(frames, files, t0=T0)["events_df"]
    bins = ScreenActivityRateComputation.compute_activity_rate(frames, files, events, t0=T0, bin_step_sec=10.0, window_sec=120.0)["bins_df"]
    assert len(bins) == 5
    assert np.allclose(bins["covered_sec"], 50.0)
    assert np.allclose(bins["scene_changes_per_min"], 4 / (50.0 / 60.0))
    assert bins["activity_level"].between(0.0, 1.0).all()


def test_frustration_flags_toggle_burst():
    n = 40
    centers = 5.0 + 10.0 * np.arange(n)
    scene = np.full(n, 1.0)
    toggles = np.zeros(n)
    scene[20:25] = 20.0
    toggles[20:25] = 10.0
    bins = pd.DataFrame({"t": T0 + centers, "t_rel": centers, "t_start": T0 + centers - 5.0, "t_end": T0 + centers + 5.0, "covered_sec": 60.0, "active_sec_frac": 0.5, "mean_changed_frac": 0.01, "cursor_only_frac": 0.5, "scene_changes_per_min": scene, "toggles_per_min": toggles, "activity_level": 0.5})
    res = ScreenFrustrationComputation.compute_frustration(bins, None, t0=T0)
    iv = res["intervals_df"]
    assert len(iv) == 1
    assert abs(iv.iloc[0]["start_t_rel"] - 200.0) < 1e-6 and abs(iv.iloc[0]["end_t_rel"] - 250.0) < 1e-6
    assert res["score_df"]["score"].iloc[:20].max() < 1.5


def test_resolve_params_ignores_unknown_keys_for_cache_stability():
    fp_a = ScreenIdleComputation._params_fingerprint(dict(min_idle_sec=60.0, unrelated=1))
    fp_b = ScreenIdleComputation._params_fingerprint(dict(min_idle_sec=60.0))
    assert fp_a == fp_b


def test_normalize_videos_df_localizes_naive_start():
    df = pd.DataFrame({"video_path": ["a.mkv"], "start_datetime": ["2026-06-22T18:56:18"], "duration_sec": [10.0]})
    norm = ScreenRecordingComputationBase.normalize_videos_df(df)
    expected = naive_local_to_utc(pd.Timestamp("2026-06-22T18:56:18"))
    assert norm.loc[0, "t_video_start"] == expected.timestamp()
    assert norm.loc[0, "video_duration"] == 10.0
