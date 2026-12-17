"""Per-frame change features for screen recordings; the single decoding pass that every screen detector depends on.

Feature definitions:
- ``changed_frac``: fraction of pixels whose grayscale absolute difference to the previous sampled frame exceeds ``pixel_diff_threshold``.
- ``bbox_*``: bounding box (fractions of frame size) of the changed pixels; ``bbox_fill`` = changed pixels / bbox area (rectangularity).
- ``content_score``: PySceneDetect ``ContentDetector`` frame score (weighted mean absolute HSV + optional edge difference).
- ``hist_corr``: correlation between consecutive 2-D hue/saturation histograms.
- ``dhash``: 64-bit difference hash (perceptual hash) of the frame, used to recognise previously seen screen states.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from phopymnehelper.analysis.computations.protocol import ArtifactKind, RunContext
from phopymnehelper.analysis.computations.specific.screen_recording.base import SCREEN_FRAME_FEATURES_ID, ScreenRecordingComputationBase
from phopymnehelper.analysis.computations.specific.screen_recording.frame_source import ScreenFrameSampler

logger = logging.getLogger(__name__)

FRAME_FEATURE_COLUMNS: Tuple[str, ...] = ("t", "t_rel", "t_in_file", "dt_prev", "file_idx", "is_first_in_file", "changed_frac", "mean_abs_diff", "bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1", "bbox_area_frac", "bbox_aspect", "bbox_fill", "content_score", "hist_corr", "dhash", "mean_luma")
FILE_COLUMNS: Tuple[str, ...] = ("file_idx", "video_file_path", "t_start", "t_end", "duration_sec", "n_frames_sampled", "decoder", "codec", "width", "height", "analysis_width", "analysis_height")


class ScreenFrameFeaturesComputation(ScreenRecordingComputationBase):
    """Decode each screen video once and emit one feature row per sampled frame (see module docstring)."""

    computation_id: ClassVar[str] = SCREEN_FRAME_FEATURES_ID
    version: ClassVar[str] = "1"
    deps: ClassVar[Tuple[str, ...]] = ()
    artifact_kind: ClassVar[ArtifactKind] = ArtifactKind.stream
    default_params: ClassVar[Dict[str, Any]] = dict(max_analysis_fps=4.0, analysis_width=480, pixel_diff_threshold=12, content_weights=(1.0, 1.0, 1.0, 0.0), hist_bins=32, prefer_pyav=True)


    def compute(self, ctx: RunContext, params: Mapping[str, Any], dep_outputs: Mapping[str, Any]) -> Dict[str, Any]:
        p = self.resolve_params(params)
        videos_df = self.videos_df_from_ctx(ctx)
        return self.compute_frame_features(videos_df, **p)


    @classmethod
    def dhash64(cls, gray: np.ndarray) -> int:
        """64-bit difference hash: 9x8 area-downscale, bit = pixel brighter than its right neighbour."""
        import cv2
        small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
        bits = (small[:, 1:] > small[:, :-1]).flatten()
        value = 0
        for b in bits:
            value = (value << 1) | int(b)
        ## END for b in bits...

        return value


    @classmethod
    def hamming64(cls, a: int, b: int) -> int:
        return bin(int(a) ^ int(b)).count("1")


    @classmethod
    def content_score(cls, hsv_a: np.ndarray, hsv_b: np.ndarray, gray_a: Optional[np.ndarray], gray_b: Optional[np.ndarray], weights: Tuple[float, float, float, float]) -> float:
        """PySceneDetect ContentDetector score: weighted mean of per-channel mean |dH|, |dS|, |dV| and optional dilated-Canny-edge difference."""
        w_h, w_s, w_v, w_e = [float(w) for w in weights]
        diffs = [float(np.mean(np.abs(hsv_a[..., c].astype(np.int16) - hsv_b[..., c].astype(np.int16)))) for c in range(3)]
        total = w_h * diffs[0] + w_s * diffs[1] + w_v * diffs[2]
        w_sum = w_h + w_s + w_v
        if w_e > 0 and gray_a is not None and gray_b is not None:
            import cv2
            kernel = np.ones((3, 3), np.uint8)
            e_a = cv2.dilate(cv2.Canny(gray_a, 100, 200), kernel)
            e_b = cv2.dilate(cv2.Canny(gray_b, 100, 200), kernel)
            total += w_e * float(np.mean(np.abs(e_a.astype(np.int16) - e_b.astype(np.int16))))
            w_sum += w_e
        return total / w_sum if w_sum > 0 else 0.0


    @classmethod
    def _hs_hist(cls, hsv: np.ndarray, bins: int) -> np.ndarray:
        import cv2
        hist = cv2.calcHist([hsv], [0, 1], None, [bins, bins], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
        return hist


    @classmethod
    def _frame_row(cls, gray: np.ndarray, hsv: np.ndarray, hist: np.ndarray, prev: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]], pixel_diff_threshold: int, content_weights: Tuple[float, float, float, float]) -> Dict[str, Any]:
        import cv2
        row: Dict[str, Any] = dict(dhash=np.uint64(cls.dhash64(gray)), mean_luma=float(gray.mean()) / 255.0)
        nan_keys = ("changed_frac", "mean_abs_diff", "bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1", "bbox_area_frac", "bbox_aspect", "bbox_fill", "content_score", "hist_corr")
        if prev is None:
            row.update({k: np.nan for k in nan_keys})
            return row
        prev_gray, prev_hsv, prev_hist = prev
        diff = cv2.absdiff(gray, prev_gray)
        mask = diff > int(pixel_diff_threshold)
        h, w = mask.shape
        n_changed = int(mask.sum())
        row["changed_frac"] = n_changed / float(h * w)
        row["mean_abs_diff"] = float(diff.mean()) / 255.0
        if n_changed > 0:
            rows_idx = np.flatnonzero(mask.any(axis=1))
            cols_idx = np.flatnonzero(mask.any(axis=0))
            y0, y1 = int(rows_idx[0]), int(rows_idx[-1]) + 1
            x0, x1 = int(cols_idx[0]), int(cols_idx[-1]) + 1
            bbox_area = float((x1 - x0) * (y1 - y0))
            row.update(bbox_x0=x0 / w, bbox_y0=y0 / h, bbox_x1=x1 / w, bbox_y1=y1 / h, bbox_area_frac=bbox_area / float(h * w), bbox_aspect=(x1 - x0) / float(y1 - y0), bbox_fill=n_changed / bbox_area)
        else:
            row.update(bbox_x0=np.nan, bbox_y0=np.nan, bbox_x1=np.nan, bbox_y1=np.nan, bbox_area_frac=0.0, bbox_aspect=np.nan, bbox_fill=np.nan)
        row["content_score"] = cls.content_score(hsv, prev_hsv, gray, prev_gray, content_weights)
        row["hist_corr"] = float(cv2.compareHist(hist, prev_hist, cv2.HISTCMP_CORREL))
        return row


    @classmethod
    def compute_frame_features(cls, videos_df: pd.DataFrame, max_analysis_fps: Optional[float] = 4.0, analysis_width: int = 480, pixel_diff_threshold: int = 12, content_weights: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 0.0), hist_bins: int = 32, prefer_pyav: bool = True) -> Dict[str, Any]:
        """Return ``dict(frames_df, files_df, t0, params)``; ``videos_df`` must already be normalized (see ``normalize_videos_df``)."""
        videos_df = cls.normalize_videos_df(videos_df) if "t_video_start" not in videos_df.columns else videos_df
        t0 = float(videos_df["t_video_start"].min()) if len(videos_df) > 0 else 0.0
        frame_rows: List[Dict[str, Any]] = []
        file_rows: List[Dict[str, Any]] = []
        for file_idx, a_video in enumerate(videos_df.itertuples(index=False)):
            video_path = str(a_video.video_file_path)
            t_file_start = float(a_video.t_video_start)
            sampler = ScreenFrameSampler(video_path, max_analysis_fps=max_analysis_fps, analysis_width=analysis_width, prefer_pyav=prefer_pyav)
            info = sampler.probe()
            prev: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
            prev_t: Optional[float] = None
            n_frames = 0
            last_t_in_file = 0.0
            try:
                for a_frame in sampler.iter_frames():
                    hist = cls._hs_hist(a_frame.hsv, int(hist_bins))
                    row = cls._frame_row(a_frame.gray, a_frame.hsv, hist, prev, pixel_diff_threshold, tuple(content_weights))
                    row.update(t=t_file_start + a_frame.t_rel, t_rel=t_file_start + a_frame.t_rel - t0, t_in_file=a_frame.t_rel, dt_prev=(a_frame.t_rel - prev_t) if prev_t is not None else np.nan, file_idx=file_idx, is_first_in_file=prev is None)
                    frame_rows.append(row)
                    prev = (a_frame.gray, a_frame.hsv, hist)
                    prev_t = a_frame.t_rel
                    last_t_in_file = a_frame.t_rel
                    n_frames += 1
                ## END for a_frame in sampler.iter_frames()...

            except Exception as exc:
                logger.warning("Screen frame feature extraction failed for %s after %d frames: %s", video_path, n_frames, exc)
            duration = info.get("duration_sec")
            if duration is None or not np.isfinite(duration) or duration <= 0:
                catalog_dur = getattr(a_video, "video_duration", np.nan)
                duration = float(catalog_dur) if catalog_dur is not None and np.isfinite(catalog_dur) and catalog_dur > 0 else last_t_in_file
            duration = max(float(duration), last_t_in_file)
            if n_frames == 0:
                logger.warning("No frames sampled from %s", video_path)
            aw, ah = sampler.analysis_size if sampler.analysis_size is not None else (None, None)
            file_rows.append(dict(file_idx=file_idx, video_file_path=video_path, t_start=t_file_start, t_end=t_file_start + duration, duration_sec=duration, n_frames_sampled=n_frames, decoder=sampler.decoder_used, codec=info.get("codec"), width=info.get("width"), height=info.get("height"), analysis_width=aw, analysis_height=ah))
        ## END for file_idx, a_video in enumerate(videos_df.itertuples(index=False))...

        frames_df = pd.DataFrame(frame_rows)
        for col in FRAME_FEATURE_COLUMNS:
            if col not in frames_df.columns:
                frames_df[col] = pd.Series(dtype=float)
        ## END for col in FRAME_FEATURE_COLUMNS...

        frames_df = frames_df[list(FRAME_FEATURE_COLUMNS)]
        if len(frames_df) > 0:
            frames_df["dhash"] = frames_df["dhash"].astype(np.uint64)
            frames_df["file_idx"] = frames_df["file_idx"].astype(int)
            frames_df["is_first_in_file"] = frames_df["is_first_in_file"].astype(bool)
        files_df = pd.DataFrame(file_rows, columns=list(FILE_COLUMNS))
        params = dict(max_analysis_fps=max_analysis_fps, analysis_width=analysis_width, pixel_diff_threshold=pixel_diff_threshold, content_weights=tuple(content_weights), hist_bins=hist_bins, prefer_pyav=prefer_pyav)
        return dict(frames_df=frames_df, files_df=files_df, t0=t0, params=params)


__all__ = ["FRAME_FEATURE_COLUMNS", "FILE_COLUMNS", "ScreenFrameFeaturesComputation"]
