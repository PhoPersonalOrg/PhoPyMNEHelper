"""Screen-recording (desktop capture) analyses: per-frame features plus idle, window-event, activity-rate and frustration detectors.

Separate from webcam/eye-camera analyses. Requires the optional ``screen`` extra (``av``, ``opencv-python``) only when decoding videos;
detectors operate on the cached feature tables. See ``registry.py`` for usage and for how to add a detector.
"""

from phopymnehelper.analysis.computations.specific.screen_recording.activity_rate import ACTIVITY_BIN_COLUMNS, SCREEN_ACTIVITY_RATE_ID, ScreenActivityRateComputation
from phopymnehelper.analysis.computations.specific.screen_recording.base import EVENT_COLUMNS, INTERVAL_COLUMNS, SCREEN_FRAME_FEATURES_ID, SCREEN_VIDEOS_DF_EXTRAS_KEY, ScreenRecordingComputationBase, ScreenRecordingSessionHelper, naive_local_to_utc
from phopymnehelper.analysis.computations.specific.screen_recording.frame_features import FILE_COLUMNS, FRAME_FEATURE_COLUMNS, ScreenFrameFeaturesComputation
from phopymnehelper.analysis.computations.specific.screen_recording.frame_source import SampledFrame, ScreenFrameSampler
from phopymnehelper.analysis.computations.specific.screen_recording.frustration import FRUSTRATION_DISCLAIMER, SCREEN_FRUSTRATION_ID, ScreenFrustrationComputation
from phopymnehelper.analysis.computations.specific.screen_recording.idle import SCREEN_IDLE_ID, ScreenIdleComputation
from phopymnehelper.analysis.computations.specific.screen_recording.registry import SCREEN_RECORDING_COMPUTATION_CLASSES, SCREEN_RECORDING_COMPUTATION_IDS_ORDERED, ScreenRecordingRegistryHelper
from phopymnehelper.analysis.computations.specific.screen_recording.scene_changes import MAJOR_SCENE_EVENT_LABELS, SCREEN_SCENE_CHANGES_ID, ScreenSceneChangeComputation
from phopymnehelper.analysis.computations.specific.screen_recording.timeline_helpers import SCREEN_FRUSTRATION_TRACK_NAME, SCREEN_IDLE_TRACK_NAME, SCREEN_LABEL_COLORS, SCREEN_WINDOW_EVENTS_TRACK_NAME, ScreenRecordingTimelineHelpers

__all__ = [
    "ACTIVITY_BIN_COLUMNS",
    "EVENT_COLUMNS",
    "FILE_COLUMNS",
    "FRAME_FEATURE_COLUMNS",
    "FRUSTRATION_DISCLAIMER",
    "INTERVAL_COLUMNS",
    "MAJOR_SCENE_EVENT_LABELS",
    "SCREEN_ACTIVITY_RATE_ID",
    "SCREEN_FRAME_FEATURES_ID",
    "SCREEN_FRUSTRATION_ID",
    "SCREEN_FRUSTRATION_TRACK_NAME",
    "SCREEN_IDLE_ID",
    "SCREEN_IDLE_TRACK_NAME",
    "SCREEN_LABEL_COLORS",
    "SCREEN_RECORDING_COMPUTATION_CLASSES",
    "SCREEN_RECORDING_COMPUTATION_IDS_ORDERED",
    "SCREEN_SCENE_CHANGES_ID",
    "SCREEN_VIDEOS_DF_EXTRAS_KEY",
    "SCREEN_WINDOW_EVENTS_TRACK_NAME",
    "SampledFrame",
    "ScreenActivityRateComputation",
    "ScreenFrameFeaturesComputation",
    "ScreenFrameSampler",
    "ScreenFrustrationComputation",
    "ScreenIdleComputation",
    "ScreenRecordingComputationBase",
    "ScreenRecordingRegistryHelper",
    "ScreenRecordingSessionHelper",
    "ScreenRecordingTimelineHelpers",
    "ScreenSceneChangeComputation",
    "naive_local_to_utc",
]
