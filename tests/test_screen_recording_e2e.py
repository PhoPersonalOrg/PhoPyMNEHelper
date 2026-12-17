"""End-to-end screen-recording graph test on a tiny synthetic variable-frame-rate MKV (written with PyAV)."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import pytest

av = pytest.importorskip("av")
pytest.importorskip("cv2")

from phopymnehelper.analysis.computations.cache import DiskComputationCache
from phopymnehelper.analysis.computations.protocol import ComputationRegistry
from phopymnehelper.analysis.computations.specific.screen_recording import ScreenFrameSampler, ScreenRecordingRegistryHelper


def _background(w: int, h: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.stack([(xx * 255 // w), (yy * 255 // h), np.full_like(xx, 160)], axis=-1).astype(np.uint8)
    img[40:44, 20:300] = 30
    img[80:84, 20:200] = 30
    return img


def write_synthetic_screen_mkv(path: Path, w: int = 320, h: int = 240) -> List[Tuple[float, str]]:
    """Cursor wiggle 0-10 s, no frames 10-80 s (idle), window appears at 80 s, disappears at 85 s, frames until 90 s."""
    bg = _background(w, h)
    frames: List[Tuple[float, np.ndarray]] = []
    for k, t in enumerate(np.arange(0.0, 10.0, 0.25)):
        img = bg.copy()
        x = 100 + (k % 20) * 5
        img[150:158, x:x + 8] = 255
        frames.append((float(t), img))
    ## END for k, t in enumerate(np.arange(0.0, 10.0, 0.25))...

    window = bg.copy()
    window[30:200, 40:280] = (240, 240, 240)
    window[30:50, 40:280] = (200, 120, 40)
    for t in np.arange(80.0, 85.0, 0.5):
        frames.append((float(t), window.copy()))
    ## END for t in np.arange(80.0, 85.0, 0.5)...

    for t in np.arange(85.0, 90.01, 0.5):
        frames.append((float(t), bg.copy()))
    ## END for t in np.arange(85.0, 90.01, 0.5)...

    container = av.open(str(path), mode="w")
    stream = container.add_stream("mpeg4", rate=4)
    stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
    stream.codec_context.time_base = Fraction(1, 1000)
    stream.time_base = Fraction(1, 1000)
    stream.codec_context.bit_rate = 4_000_000
    stream.codec_context.options = {"qscale": "2"}
    for t, img in frames:
        frame = av.VideoFrame.from_ndarray(img, format="bgr24")
        frame.pts = int(round(t * 1000))
        frame.time_base = Fraction(1, 1000)
        for packet in stream.encode(frame):
            container.mux(packet)
        ## END for packet in stream.encode(frame)...

    ## END for t, img in frames...

    for packet in stream.encode():
        container.mux(packet)
    ## END for packet in stream.encode()...

    container.close()
    return [(t, "") for t, _ in frames]


@pytest.fixture(scope="module")
def synthetic_mkv(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("screen") / "2026-06-22_18-56-18_mon0.mkv"
    write_synthetic_screen_mkv(path)
    return path


def test_sampler_reads_real_vfr_timestamps(synthetic_mkv: Path):
    sampler = ScreenFrameSampler(synthetic_mkv, max_analysis_fps=4.0, analysis_width=160)
    ts = [f.t_rel for f in sampler.iter_frames()]
    assert sampler.decoder_used.startswith("pyav")
    assert len(ts) == 40 + 10 + 11
    gaps = np.diff(ts)
    assert gaps.max() == pytest.approx(70.25, abs=0.05)
    assert sampler.analysis_size == (160, 120)


def test_graph_end_to_end_with_cache(synthetic_mkv: Path, tmp_path: Path):
    videos_df = pd.DataFrame({"video_file_path": [str(synthetic_mkv)], "video_start_datetime": [pd.Timestamp("2026-06-22 18:56:18")]})
    registry = ComputationRegistry()
    cache = DiskComputationCache(tmp_path / "cache")
    params_by_node = {"screen_frame_features": dict(analysis_width=160)}
    results, meta = ScreenRecordingRegistryHelper.run_screen_recording_graph_with_provenance(videos_df, registry=registry, cache=cache, params_by_node=params_by_node)
    files_df = results["screen_frame_features"]["files_df"]
    assert files_df.iloc[0]["duration_sec"] == pytest.approx(90.0, abs=1.0)

    idle_df = results["screen_idle"]["intervals_df"]
    idle = idle_df[idle_df["label"] == "idle"]
    assert len(idle) == 1
    assert idle.iloc[0]["start_t_rel"] == pytest.approx(9.75, abs=0.3)
    assert idle.iloc[0]["end_t_rel"] == pytest.approx(80.0, abs=0.3)

    ev = results["screen_scene_changes"]["events_df"]
    major = ev[ev["label"] != "minor_layout_change"]
    assert major["label"].tolist() == ["window_open", "window_close_or_return"]
    assert major["t_rel"].tolist() == pytest.approx([80.0, 85.0], abs=0.05)

    assert len(results["screen_activity_rate"]["bins_df"]) > 0
    assert "score" in results["screen_frustration_score"]["score_df"].columns

    cached, meta2 = ScreenRecordingRegistryHelper.run_screen_recording_graph_with_provenance(videos_df, registry=registry, cache=cache, params_by_node=params_by_node)
    assert meta2["screen_frame_features"]["cache_key_hex"] == meta["screen_frame_features"]["cache_key_hex"]
    pd.testing.assert_frame_equal(cached["screen_idle"]["intervals_df"], idle_df)
