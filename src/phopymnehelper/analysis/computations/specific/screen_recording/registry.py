"""Registration and graph execution for the screen-recording computation nodes (separate from the EEG registry).

Adding a detector: subclass ``ScreenRecordingComputationBase`` (declare ``computation_id``, ``version``, ``deps``, ``default_params``,
``compute``), then append the class to ``SCREEN_RECORDING_COMPUTATION_CLASSES``.

Usage:
    from phopymnehelper.analysis.computations.cache import DiskComputationCache
    from phopymnehelper.analysis.computations.specific.screen_recording import ScreenRecordingRegistryHelper

    videos_df = catalog_videos_df[catalog_videos_df['category'] == 'ScreenRecordings']  # needs video_path/video_file_path + start_datetime
    results = ScreenRecordingRegistryHelper.run_screen_recording_graph(videos_df, cache=DiskComputationCache(Path('output/screen_recording_cache')))
    idle_df = results['screen_idle']['intervals_df']
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Type

import pandas as pd

from phopymnehelper.analysis.computations.cache import DiskComputationCache
from phopymnehelper.analysis.computations.engine import GraphExecutor
from phopymnehelper.analysis.computations.protocol import DEFAULT_REGISTRY, ComputationNode, ComputationRegistry, RunContext, SessionFingerprint
from phopymnehelper.analysis.computations.specific.screen_recording.activity_rate import ScreenActivityRateComputation
from phopymnehelper.analysis.computations.specific.screen_recording.base import SCREEN_VIDEOS_DF_EXTRAS_KEY, ScreenRecordingComputationBase, ScreenRecordingSessionHelper
from phopymnehelper.analysis.computations.specific.screen_recording.frame_features import ScreenFrameFeaturesComputation
from phopymnehelper.analysis.computations.specific.screen_recording.frustration import ScreenFrustrationComputation
from phopymnehelper.analysis.computations.specific.screen_recording.idle import ScreenIdleComputation
from phopymnehelper.analysis.computations.specific.screen_recording.scene_changes import ScreenSceneChangeComputation

SCREEN_RECORDING_COMPUTATION_CLASSES: Tuple[Type[ScreenRecordingComputationBase], ...] = (ScreenFrameFeaturesComputation, ScreenIdleComputation, ScreenSceneChangeComputation, ScreenActivityRateComputation, ScreenFrustrationComputation)
SCREEN_RECORDING_COMPUTATION_IDS_ORDERED: Tuple[str, ...] = tuple(a_cls.computation_id for a_cls in SCREEN_RECORDING_COMPUTATION_CLASSES)

_SCREEN_NODES_REGISTERED = False


class ScreenRecordingRegistryHelper:
    """Registers screen-recording nodes and runs them through :class:`GraphExecutor` with chained disk caching."""

    @classmethod
    def _register_node_if_absent(cls, registry: ComputationRegistry, node: ComputationNode) -> None:
        if not registry.has(node.id):
            registry.register(node)


    @classmethod
    def register_screen_recording_nodes(cls, registry: ComputationRegistry) -> None:
        """Register every class in ``SCREEN_RECORDING_COMPUTATION_CLASSES`` on *registry* (idempotent)."""
        for a_cls in SCREEN_RECORDING_COMPUTATION_CLASSES:
            cls._register_node_if_absent(registry, a_cls().to_computation_node())
        ## END for a_cls in SCREEN_RECORDING_COMPUTATION_CLASSES...


    @classmethod
    def ensure_default_screen_registry(cls) -> ComputationRegistry:
        global _SCREEN_NODES_REGISTERED
        if not _SCREEN_NODES_REGISTERED:
            cls.register_screen_recording_nodes(DEFAULT_REGISTRY)
            _SCREEN_NODES_REGISTERED = True
        return DEFAULT_REGISTRY


    @classmethod
    def build_run_context(cls, videos_df: pd.DataFrame, session: Optional[SessionFingerprint] = None, extras: Optional[Mapping[str, Any]] = None) -> RunContext:
        """Normalize *videos_df* and wrap it in a :class:`RunContext` whose fingerprint covers every video's path, size and mtime."""
        norm_df = ScreenRecordingComputationBase.normalize_videos_df(videos_df)
        fp = session if session is not None else ScreenRecordingSessionHelper.session_fingerprint_for_videos(norm_df["video_file_path"].tolist())
        ctx_extras = dict(extras or {})
        ctx_extras[SCREEN_VIDEOS_DF_EXTRAS_KEY] = norm_df
        return RunContext(session=fp, raw=None, extras=ctx_extras)


    @classmethod
    def run_screen_recording_graph(cls, videos_df: pd.DataFrame, goals: Optional[Sequence[str]] = None, registry: Optional[ComputationRegistry] = None, cache: Optional[DiskComputationCache] = None, use_cache: bool = True, global_params: Optional[Mapping[str, Any]] = None, params_by_node: Optional[Mapping[str, Mapping[str, Any]]] = None, session: Optional[SessionFingerprint] = None, extras: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        out, _meta = cls.run_screen_recording_graph_with_provenance(videos_df, goals=goals, registry=registry, cache=cache, use_cache=use_cache, global_params=global_params, params_by_node=params_by_node, session=session, extras=extras)
        return out


    @classmethod
    def run_screen_recording_graph_with_provenance(cls, videos_df: pd.DataFrame, goals: Optional[Sequence[str]] = None, registry: Optional[ComputationRegistry] = None, cache: Optional[DiskComputationCache] = None, use_cache: bool = True, global_params: Optional[Mapping[str, Any]] = None, params_by_node: Optional[Mapping[str, Mapping[str, Any]]] = None, session: Optional[SessionFingerprint] = None, extras: Optional[Mapping[str, Any]] = None) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
        """Run the screen graph (default goals: all screen nodes) and return ``(outputs_by_goal, provenance_by_node)``."""
        reg = registry
        if reg is None:
            reg = cls.ensure_default_screen_registry()
        else:
            cls.register_screen_recording_nodes(reg)
        g = tuple(goals) if goals is not None else SCREEN_RECORDING_COMPUTATION_IDS_ORDERED
        ctx = cls.build_run_context(videos_df, session=session, extras=extras)
        ex = GraphExecutor(reg, cache)
        return ex.run_with_provenance(ctx, g, global_params=global_params, params_by_node=params_by_node, use_cache=use_cache and cache is not None, parallel=False)


__all__ = ["SCREEN_RECORDING_COMPUTATION_CLASSES", "SCREEN_RECORDING_COMPUTATION_IDS_ORDERED", "ScreenRecordingRegistryHelper"]
