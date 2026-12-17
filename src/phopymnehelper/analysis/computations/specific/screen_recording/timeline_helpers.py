"""pyPhoTimeline interval-track rendering for screen-recording computation results (imports pyPhoTimeline lazily)."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import pandas as pd

from phopymnehelper.analysis.computations.specific.screen_recording.frustration import SCREEN_FRUSTRATION_ID
from phopymnehelper.analysis.computations.specific.screen_recording.idle import SCREEN_IDLE_ID
from phopymnehelper.analysis.computations.specific.screen_recording.scene_changes import SCREEN_SCENE_CHANGES_ID

SCREEN_IDLE_TRACK_NAME = "Screen: Idle"
SCREEN_WINDOW_EVENTS_TRACK_NAME = "Screen: Window events"
SCREEN_FRUSTRATION_TRACK_NAME = "Screen: Frustration"
SCREEN_LABEL_COLORS: Dict[str, str] = {"idle": "#9E9E9E", "static_view": "#90CAF9", "passive_media": "#CE93D8", "window_switch": "#FF6F00", "window_open": "#43A047", "window_close_or_return": "#E53935", "minor_layout_change": "#FFD54F", "possible_frustration": "#D50000"}


class ScreenRecordingTimelineHelpers:
    """Adds/refreshes screen-recording interval strips on a pyPhoTimeline ``SimpleTimelineWidget``-like *timeline*."""

    @classmethod
    def events_to_display_intervals(cls, events_df: pd.DataFrame, display_sec: float = 1.0) -> pd.DataFrame:
        """Give instantaneous events a fixed display width so they render as interval-strip ticks."""
        if events_df is None or len(events_df) == 0:
            return pd.DataFrame({"t_start": pd.Series(dtype=float), "t_duration": pd.Series(dtype=float), "t_end": pd.Series(dtype=float), "label": pd.Series(dtype=object)})
        out = pd.DataFrame({"t_start": events_df["t"].astype(float), "t_duration": float(display_sec), "label": events_df["label"].astype(str)})
        out["t_end"] = out["t_start"] + out["t_duration"]
        return out


    @classmethod
    def _apply_label_colors(cls, datasource: Any) -> None:
        import pyqtgraph as pg
        df = datasource.intervals_df
        if "label" not in df.columns or len(df) == 0:
            return
        pens, brushes = [], []
        for a_label in df["label"].astype(str):
            color = pg.mkColor(SCREEN_LABEL_COLORS.get(a_label, "#78909C"))
            color.setAlphaF(0.75)
            pens.append(pg.mkPen(color, width=1))
            brushes.append(pg.mkBrush(color))
        ## END for a_label in df["label"].astype(str)...

        df["pen"] = pens
        df["brush"] = brushes


    @classmethod
    def ensure_screen_interval_track(cls, timeline: Any, intervals_df: pd.DataFrame, track_name: str) -> None:
        """Add an :class:`IntervalProvidingTrackDatasource` strip named *track_name*, or refresh it in place if it already exists."""
        from datetime import datetime

        from pypho_timeline.core.synchronized_plot_mode import SynchronizedPlotMode
        from pypho_timeline.docking.dock_display_configs import CustomCyclicColorsDockDisplayConfig, NamedColorScheme
        from pypho_timeline.rendering.datasources.stream_to_datasources import default_dock_named_color_scheme_key
        from pypho_timeline.rendering.datasources.track_datasource import IntervalProvidingTrackDatasource
        from pypho_timeline.utils.datetime_helpers import datetime_to_unix_timestamp, float_to_datetime

        cols = [c for c in ("t_start", "t_duration", "t_end", "label", "score") if c in intervals_df.columns]
        track_df = intervals_df[cols].copy() if len(intervals_df) > 0 else pd.DataFrame({"t_start": pd.Series(dtype=float), "t_duration": pd.Series(dtype=float), "t_end": pd.Series(dtype=float)})
        new_ds = IntervalProvidingTrackDatasource(intervals_df=track_df, detailed_df=None, custom_datasource_name=track_name, max_points_per_second=1.0, enable_downsampling=False)
        cls._apply_label_colors(new_ds)

        if track_name not in timeline.track_renderers:
            _scheme_key = default_dock_named_color_scheme_key(track_name)
            display_config = CustomCyclicColorsDockDisplayConfig(named_color_scheme=NamedColorScheme[_scheme_key], showCloseButton=True, showCollapseButton=True, showGroupButton=False, corner_radius="0px")
            track_widget, _root_g, a_plot_item, a_dock = timeline.add_new_embedded_pyqtgraph_render_plot_widget(name=track_name, dockSize=(500, 20), dockAddLocationOpts=["bottom"], display_config=display_config, sync_mode=SynchronizedPlotMode.TO_GLOBAL_DATA)
            if isinstance(timeline.total_data_start_time, (datetime, pd.Timestamp)):
                a_plot_item.setXRange(datetime_to_unix_timestamp(timeline.total_data_start_time), datetime_to_unix_timestamp(timeline.total_data_end_time), padding=0)
            elif timeline.reference_datetime is not None:
                dt_start = float_to_datetime(timeline.total_data_start_time, timeline.reference_datetime)
                dt_end = float_to_datetime(timeline.total_data_end_time, timeline.reference_datetime)
                a_plot_item.setXRange(datetime_to_unix_timestamp(dt_start), datetime_to_unix_timestamp(dt_end), padding=0)
            else:
                a_plot_item.setXRange(timeline.total_data_start_time, timeline.total_data_end_time, padding=0)
            a_plot_item.setLabel("bottom", "")
            a_plot_item.setYRange(0, 1, padding=0)
            a_plot_item.setLabel("left", track_name)
            a_plot_item.hideAxis("left")
            timeline.add_track(new_ds, name=track_name, plot_item=a_plot_item)
            track_widget.optionsPanel = track_widget.getOptionsPanel()
            if hasattr(a_dock, "updateWidgetsHaveOptionsPanel"):
                a_dock.updateWidgetsHaveOptionsPanel()
            if hasattr(a_dock, "updateTitleBar"):
                a_dock.updateTitleBar()
            getattr(timeline, "_rebuild_timeline_overview_strip", lambda: None)()
            return

        extant_ds = timeline.track_datasources.get(track_name)
        tr = timeline.track_renderers.get(track_name)
        if extant_ds is not None and tr is not None and isinstance(extant_ds, IntervalProvidingTrackDatasource):
            extant_ds.intervals_df = new_ds.intervals_df.copy()
            tr.refresh_overview()


    @classmethod
    def apply_screen_results_to_timeline(cls, timeline: Any, results: Mapping[str, Any], event_display_sec: float = 1.0, include_static_view: bool = True) -> None:
        """Add idle/static/media, window-event and frustration strips for whichever results are present in *results* (graph outputs keyed by node id)."""
        idle = results.get(SCREEN_IDLE_ID)
        if idle is not None:
            idle_df = idle["intervals_df"]
            if not include_static_view and len(idle_df) > 0:
                idle_df = idle_df[idle_df["label"] != "static_view"]
            cls.ensure_screen_interval_track(timeline, idle_df, SCREEN_IDLE_TRACK_NAME)
        scenes = results.get(SCREEN_SCENE_CHANGES_ID)
        if scenes is not None:
            cls.ensure_screen_interval_track(timeline, cls.events_to_display_intervals(scenes["events_df"], display_sec=event_display_sec), SCREEN_WINDOW_EVENTS_TRACK_NAME)
        frustration = results.get(SCREEN_FRUSTRATION_ID)
        if frustration is not None:
            cls.ensure_screen_interval_track(timeline, frustration["intervals_df"], SCREEN_FRUSTRATION_TRACK_NAME)


__all__ = ["SCREEN_IDLE_TRACK_NAME", "SCREEN_WINDOW_EVENTS_TRACK_NAME", "SCREEN_FRUSTRATION_TRACK_NAME", "SCREEN_LABEL_COLORS", "ScreenRecordingTimelineHelpers"]
