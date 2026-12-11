"""Frame sampling for screen recordings using real presentation timestamps (PyAV), with an OpenCV fallback.

Desktop captures from ``continuous_video_recorder`` (ddagrab) are variable-frame-rate MKVs that emit no frames while the screen is
unchanged, so frame timestamps must come from the container (PyAV) rather than ``frame_index / fps`` (OpenCV's estimate).
Requires the optional ``screen`` extra: ``av`` and ``opencv-python``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SampledFrame:
    """One downscaled analysis frame; ``t_rel`` is seconds since the file's stream start."""

    t_rel: float
    gray: np.ndarray
    hsv: np.ndarray


class ScreenFrameSampler:
    """Iterate downscaled grayscale + HSV frames of one video, skipping frames closer than ``1 / max_analysis_fps`` apart.

    Usage:
        sampler = ScreenFrameSampler(r"H:/ScreenRecordings/2026-06-22_18-56-18_mon0.mkv", max_analysis_fps=4.0, analysis_width=480)
        info = sampler.probe()
        for a_frame in sampler.iter_frames():
            print(a_frame.t_rel, a_frame.gray.shape)
    """

    def __init__(self, video_path: Union[str, Path], max_analysis_fps: Optional[float] = 4.0, analysis_width: int = 480, prefer_pyav: bool = True) -> None:
        self.video_path = Path(video_path)
        self.max_analysis_fps = max_analysis_fps
        self.analysis_width = int(analysis_width)
        self.prefer_pyav = prefer_pyav
        self.decoder_used: Optional[str] = None
        self.source_size: Optional[Tuple[int, int]] = None
        self.analysis_size: Optional[Tuple[int, int]] = None


    def _analysis_dims(self, width: int, height: int) -> Tuple[int, int]:
        if width <= 0 or height <= 0:
            return (self.analysis_width, max(2, int(round(self.analysis_width * 9 / 16))))
        if width <= self.analysis_width:
            return (int(width), int(height))
        aw = int(self.analysis_width)
        ah = max(2, int(round(height * aw / float(width))))
        return (aw, ah - (ah % 2))


    @property
    def _min_dt(self) -> float:
        if self.max_analysis_fps is None or self.max_analysis_fps <= 0:
            return 0.0
        return 1.0 / float(self.max_analysis_fps)


    def probe(self) -> Dict[str, Any]:
        """Return ``duration_sec``, ``width``, ``height``, ``codec``, ``avg_fps`` (best effort; values may be None)."""
        try:
            import av
            with av.open(str(self.video_path)) as container:
                stream = container.streams.video[0]
                duration = None
                if stream.duration is not None and stream.time_base is not None:
                    duration = float(stream.duration * stream.time_base)
                elif container.duration is not None:
                    duration = float(container.duration) / 1_000_000.0
                avg_rate = float(stream.average_rate) if stream.average_rate else None
                return dict(duration_sec=duration, width=int(stream.codec_context.width), height=int(stream.codec_context.height), codec=str(stream.codec_context.name), avg_fps=avg_rate)
        except Exception as exc:
            logger.debug("PyAV probe failed for %s: %s", self.video_path, exc)
        try:
            import cv2
            cap = cv2.VideoCapture(str(self.video_path))
            if not cap.isOpened():
                return dict(duration_sec=None, width=None, height=None, codec=None, avg_fps=None)
            n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            fps = cap.get(cv2.CAP_PROP_FPS)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            return dict(duration_sec=(n / fps) if fps and fps > 0 else None, width=w, height=h, codec=None, avg_fps=fps or None)
        except Exception:
            return dict(duration_sec=None, width=None, height=None, codec=None, avg_fps=None)


    def iter_frames(self) -> Iterator[SampledFrame]:
        """Yield frames via PyAV; falls back to OpenCV only if PyAV fails before producing any frame."""
        n_yielded = 0
        if self.prefer_pyav:
            try:
                for a_frame in self._iter_pyav():
                    n_yielded += 1
                    yield a_frame
                ## END for a_frame in self._iter_pyav()...

                return
            except Exception as exc:
                if n_yielded > 0:
                    logger.warning("PyAV decoding stopped early for %s after %d frames: %s", self.video_path, n_yielded, exc)
                    return
                logger.warning("PyAV failed for %s (%s); falling back to OpenCV (timestamps may be estimated)", self.video_path, exc)
        yield from self._iter_cv2()


    def _to_sampled(self, bgr: np.ndarray, t_rel: float) -> SampledFrame:
        import cv2
        h, w = bgr.shape[:2]
        aw, ah = self.analysis_size if self.analysis_size is not None else (w, h)
        if (w, h) != (aw, ah):
            bgr = cv2.resize(bgr, (aw, ah), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        return SampledFrame(t_rel=float(t_rel), gray=gray, hsv=hsv)


    def _iter_pyav(self) -> Iterator[SampledFrame]:
        import av
        min_dt = self._min_dt
        with av.open(str(self.video_path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            cc = stream.codec_context
            self.source_size = (int(cc.width), int(cc.height))
            self.analysis_size = self._analysis_dims(int(cc.width), int(cc.height))
            self.decoder_used = f"pyav:{cc.name}"
            stream_start = 0.0
            if stream.start_time is not None and stream.time_base is not None:
                stream_start = float(stream.start_time * stream.time_base)
            elif container.start_time is not None:
                stream_start = float(container.start_time) / 1_000_000.0
            last_kept: Optional[float] = None
            aw, ah = self.analysis_size
            for frame in container.decode(stream):
                if frame.pts is not None and frame.time_base is not None:
                    t_abs = float(frame.pts * frame.time_base)
                elif frame.time is not None:
                    t_abs = float(frame.time)
                else:
                    continue
                t_rel = t_abs - stream_start
                if last_kept is not None and (t_rel - last_kept) < (min_dt - 1e-6):
                    continue
                last_kept = t_rel
                bgr = frame.reformat(width=aw, height=ah, format="bgr24").to_ndarray()
                yield self._to_sampled(bgr, t_rel)
            ## END for frame in container.decode(stream)...


    def _iter_cv2(self) -> Iterator[SampledFrame]:
        import cv2
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            logger.warning("OpenCV could not open %s; no frames sampled", self.video_path)
            return
        try:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.source_size = (w, h)
            self.analysis_size = self._analysis_dims(w, h)
            self.decoder_used = "cv2"
            min_dt = self._min_dt
            last_kept: Optional[float] = None
            while True:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                t_rel = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
                if last_kept is not None and (t_rel - last_kept) < (min_dt - 1e-6):
                    continue
                last_kept = t_rel
                yield self._to_sampled(bgr, t_rel)
        finally:
            cap.release()


__all__ = ["SampledFrame", "ScreenFrameSampler"]
